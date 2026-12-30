# SPDX-License-Identifier: Apache-2.0
"""Stream native expert shards into the IxInfer W4A8 weight contract."""

import torch
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)

from vllm_iluvatar.config.ilu_compute import validate_moe_quant_method
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    get_moe_backend,
)
from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils
from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
    MoEComputeBindingMixin,
    pad_online_w4a8_config,
    validate_contiguous_expert_map,
    validate_w4a8_tn_min_experts,
)

_NATIVE_QUANT_METHODS = ("legacy", "humming", "mse")
_MSE_GRID_STEPS = 24
_MSE_REFINE_STEPS = 8
# Target elements per candidate tensor on CPU (processes at least 1 candidate).
_MSE_GRID_CHUNK_ELEMS = 16 * 1024 * 1024
# Upstream vLLM load_model() sets max_split_size_mb=20 (matching kLargeBuffer),
# preventing reuse of 20 MiB large-pool segments. Tile CUDA MSE <= 1 MiB.
_CUDA_SMALL_POOL_BYTES = 1024 * 1024
_CUDA_SMALL_POOL_FP32_ELEMS = _CUDA_SMALL_POOL_BYTES // 4


def _mse_step(
    u: torch.Tensor,
    peak_step: torch.Tensor,
    *,
    grid_chunk_elems: int | None = None,
) -> torch.Tensor:
    """Per-row log-grid + alternating least-squares L2-MSE INT4 step search.

    Matches ``ixformer.inference.functions.fp8_block_to_w4a8(..., quant_method="mse")``:
    rows are sign-flipped so the larger tail is negative (mapped to ``-8``) and
    unit-normalized so all search arithmetic stays well away from FP32 subnormals.
    """
    k = u.shape[-1]
    rms = (u.square().sum(dim=-1, keepdim=True) / max(k, 1)).sqrt()
    floor = torch.minimum(peak_step * 0.5, rms / 7.0).clamp_min(1e-6)
    ratio = (peak_step / floor).clamp_min(1.0)
    fracs = torch.arange(_MSE_GRID_STEPS - 1, dtype=torch.float32, device=u.device) / (
        _MSE_GRID_STEPS - 1
    )
    grid = floor.unsqueeze(0) * ratio.unsqueeze(0).pow(fracs[:, None, None])
    candidates = torch.cat(
        (grid, peak_step.unsqueeze(0), (peak_step * 1.125).unsqueeze(0)), dim=0
    )

    num_cands = candidates.shape[0]
    budget = _MSE_GRID_CHUNK_ELEMS if grid_chunk_elems is None else grid_chunk_elems
    chunk_size = max(1, min(num_cands, budget // max(u.numel(), 1)))
    best_step = peak_step.clone()
    best_err = torch.full(
        (u.shape[0], 1), float("inf"), dtype=torch.float32, device=u.device
    )
    u_exp = u.unsqueeze(0)
    for start in range(0, num_cands, chunk_size):
        cands = candidates[start : start + chunk_size]
        q = (u_exp / cands).round_().clamp_(-8.0, 7.0)
        errs = q.mul_(cands).sub_(u_exp).square_().sum(dim=-1, keepdim=True)
        if errs.shape[0] == 1:
            chunk_err = errs.squeeze(0)
            chunk_step = cands.squeeze(0)
        else:
            chunk_err, chunk_idx = errs.min(dim=0)
            chunk_step = cands.gather(0, chunk_idx.unsqueeze(0)).squeeze(0)
        improved = chunk_err < best_err
        best_step = torch.where(improved, chunk_step, best_step)
        best_err = torch.where(improved, chunk_err, best_err)

    step = best_step
    q = (u / step).round_().clamp_(-8.0, 7.0)
    for _ in range(_MSE_REFINE_STEPS):
        dot = (u * q).sum(dim=-1, keepdim=True)
        qq = q.square().sum(dim=-1, keepdim=True)
        candidate = dot / qq.clamp_min(1.0)
        valid_next = (qq > 0) & torch.isfinite(candidate) & (candidate > 0)
        next_step = torch.where(valid_next, candidate, step)
        if u.device.type == "cpu" and torch.equal(next_step, step):
            break
        q_next = (u / next_step).round_().clamp_(-8.0, 7.0)
        err_next = (q_next * next_step).sub_(u).square_().sum(dim=-1, keepdim=True)
        improved = err_next < best_err
        best_step = torch.where(improved, next_step, best_step)
        best_err = torch.where(improved, err_next, best_err)
        step = next_step
        q = q_next
    return best_step


def _quantize_signed_int4_rows(
    value: torch.Tensor,
    k_start: int,
    k_size: int,
    quant_method: str,
    *,
    grid_chunk_elems: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize FP32 ``[rows, full_k]`` rows using the humming/mse signed-peak contract.

    Flips channel sign when the positive tail dominates so the larger tail
    always maps onto INT4 code ``-8``, preserving full-K channel scales before
    slicing ``[k_start : k_start + k_size]`` and preserving non-finite scales.
    """
    abs_max = value.abs().amax(dim=1, keepdim=True)
    finite = torch.isfinite(abs_max)
    is_zero = abs_max == 0
    valid = finite & ~is_zero
    safe_abs = torch.where(valid, abs_max, torch.ones_like(abs_max))
    normalized = torch.where(valid, value / safe_abs, torch.zeros_like(value))
    pos = normalized.amax(dim=1, keepdim=True).clamp_min(0.0)
    neg = (-normalized.amin(dim=1, keepdim=True)).clamp_min(0.0)
    negative = pos > neg
    larger = torch.maximum(pos, neg)
    smaller = torch.minimum(pos, neg)
    peak_step = torch.maximum(larger / 8.0, smaller / 7.0)
    u = torch.where(negative, -normalized, normalized)
    if quant_method == "mse":
        safe_peak = torch.where(valid, peak_step, torch.ones_like(peak_step))
        best_step = _mse_step(u, safe_peak, grid_chunk_elems=grid_chunk_elems)
    else:
        best_step = peak_step
    step = torch.where(valid, best_step, torch.ones_like(best_step))
    u_local = u.narrow(1, k_start, k_size)
    q4 = (u_local / step).round().clamp_(-8.0, 7.0).to(torch.int8)
    q4 = torch.where(valid, q4, torch.zeros_like(q4))
    signed_step = torch.where(negative, -step, step) * safe_abs
    scale = torch.where(
        is_zero,
        torch.ones_like(signed_step),
        torch.where(finite, signed_step / 18.0, abs_max),
    )
    return q4, scale


def _pack_weight(
    weight,
    layout,
    k_start=0,
    k_size=None,
    *,
    padded_shape=None,
    quant_method: str = "legacy",
    work_device=None,
):
    if quant_method not in _NATIVE_QUANT_METHODS:
        raise ValueError(
            f"Unsupported native W4A8 quant_method={quant_method!r}; "
            f"supported: {_NATIVE_QUANT_METHODS}"
        )
    n, k = weight.shape
    k_size = k if k_size is None else k_size
    if quant_method == "legacy":
        value = weight.float()
        # w2's channel scale belongs to the full checkpoint K, including under TP.
        scale = value.abs().amax(dim=1, keepdim=True) / 127
        scale = torch.where(scale == 0, 1.0, scale)
        q8 = (value.narrow(1, k_start, k_size) / scale).round().clamp_(-127, 127)
        q4 = (q8 / 18).round().to(torch.int8)
    else:
        target_dev = (
            torch.device(work_device)
            if work_device is not None and quant_method == "mse"
            else weight.device
        )
        if quant_method == "mse" and target_dev.type == "cuda":
            tile_rows = max(
                1, min(n, _CUDA_SMALL_POOL_FP32_ELEMS // max(k, _MSE_GRID_STEPS + 1))
            )
            final_n, final_k = padded_shape if padded_shape is not None else (n, k_size)
            out_on_gpu = (
                final_n * final_k <= _CUDA_SMALL_POOL_BYTES
                and final_n * 4 <= _CUDA_SMALL_POOL_BYTES
            )
            out_dev = target_dev if out_on_gpu else torch.device("cpu")
            q4 = torch.empty((n, k_size), dtype=torch.int8, device=out_dev)
            scale = torch.empty((n, 1), dtype=torch.float32, device=out_dev)
            grid_budget = min(_MSE_GRID_CHUNK_ELEMS, _CUDA_SMALL_POOL_FP32_ELEMS)
            for row_start in range(0, n, tile_rows):
                row_count = min(tile_rows, n - row_start)
                tile_val = weight.narrow(0, row_start, row_count).to(
                    device=target_dev, dtype=torch.float32
                )
                tile_q4, tile_scale = _quantize_signed_int4_rows(
                    tile_val,
                    k_start,
                    k_size,
                    quant_method,
                    grid_chunk_elems=grid_budget,
                )
                q4.narrow(0, row_start, row_count).copy_(tile_q4)
                scale.narrow(0, row_start, row_count).copy_(tile_scale)
        else:
            q4, scale = _quantize_signed_int4_rows(
                weight.float(), k_start, k_size, quant_method
            )
    if padded_shape is not None and padded_shape != (n, k_size):
        padded_n, padded_k = padded_shape
        q4 = torch.nn.functional.pad(q4, (0, padded_k - k_size, 0, padded_n - n))
        scale = torch.nn.functional.pad(scale, (0, 0, 0, padded_n - n), value=1.0)
        n, k_size = padded_shape
    if layout == "NN":
        tiles = q4.T.reshape(k_size // 32, 2, 16, n // 32, 2, 16)
        q4 = tiles.permute(0, 4, 2, 3, 1, 5).reshape(k_size, n)
    pairs = q4.reshape(*q4.shape[:-1], -1, 32)
    packed = ((pairs[..., :16] & 15) | (pairs[..., 16:] << 4)).flatten(-2)
    # IxInfer applies the code multiplier in the kernel.
    return packed, scale.T


def _copy_into_param(target: torch.Tensor, src: torch.Tensor) -> None:
    """Copy packed weights into a CUDA parameter without >1 MiB staging buffers."""
    if (
        target.is_cuda
        and not target.is_contiguous()
        and not src.is_cuda
        and src.ndim == 2
        and src.nbytes > _CUDA_SMALL_POOL_BYTES
    ):
        row_bytes = max(src.shape[1] * src.element_size(), 1)
        chunk_rows = max(1, _CUDA_SMALL_POOL_BYTES // row_bytes)
        for row_start in range(0, src.shape[0], chunk_rows):
            row_count = min(chunk_rows, src.shape[0] - row_start)
            target.narrow(0, row_start, row_count).copy_(
                src.narrow(0, row_start, row_count)
            )
        return
    target.copy_(src)


class IluNativeToW4A8MoEMethod(MoEComputeBindingMixin, FusedMoEMethodBase):
    compute_source = "native W4A8 experts"

    def __init__(self, moe, selection, *, quant_method: str = "legacy"):
        super().__init__(moe)
        self.selection = selection
        backend = get_moe_backend(selection)
        format_id = backend.weight_specs[selection.layout].format_id
        self.quant_method = validate_moe_quant_method(
            "native BF16/FP16",
            format_id,
            quant_method,
            arch=selection.arch,
        )
        self._compute = self._runtime_weights = None
        self._loaded = set()

    def _compute_config(self, layer):
        config = super()._compute_config(layer)
        return pad_online_w4a8_config(
            config,
            layer.moe_config.intermediate_size_per_partition_unpadded,
            self.selection,
        )

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        if self.moe.has_bias or not self.moe.is_act_and_mul:
            raise ValueError("Native W4A8 requires gated experts without bias")
        if params_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("Native W4A8 requires BF16/FP16 expert weights")
        hidden = hidden_size
        unpadded = self.moe.intermediate_size_per_partition_unpadded
        intermediate = intermediate_size_per_partition if unpadded is None else unpadded
        compute = self._compute_config(layer)
        backend = get_moe_backend(self.selection)
        layout = self.selection.layout
        error = backend.support_error(compute, self.selection)
        if error is not None:
            raise ValueError(error)
        validate_w4a8_tn_min_experts(self.selection, layer, num_experts, self.moe)
        validate_contiguous_expert_map(backend, layer, num_experts, self.moe)
        spec = backend.weight_specs[layout]
        for group, n, k in (
            ("w13", 2 * compute.intermediate, compute.w13_k),
            ("w2", compute.w2_n, compute.w2_k),
        ):
            weight_shape, scale_shape = spec.shapes(num_experts, n, k)
            weight = torch.nn.Parameter(
                weight_utils.alloc_for_load(weight_shape, spec.weight_dtype),
                requires_grad=False,
            )
            scale = torch.nn.Parameter(
                weight_utils.alloc_for_load(scale_shape, spec.scale_dtype, scale=True),
                requires_grad=False,
            )
            scale.ilu_derived_at_load = True
            layer.register_parameter(f"{group}_weight", weight)
            layer.register_parameter(f"{group}_weight_scale", scale)
            weight.weight_loader = self._make_loader(
                layer, group, scale, hidden, intermediate, compute
            )
        self._num_experts = num_experts

    def _make_loader(self, layer, group, scale, hidden, intermediate, compute):
        layout = self.selection.layout
        tp = self.moe.moe_parallel_config.tp_size
        rank = self.moe.tp_rank

        def load(
            param, loaded_weight, weight_name, shard_id, expert_id, return_success=False
        ):
            local = layer._map_global_expert_id_to_local_expert_id(expert_id)
            if local < 0:
                return False if return_success else None
            if loaded_weight.dtype not in (torch.bfloat16, torch.float16):
                raise ValueError(f"{weight_name} must contain BF16/FP16 weights")
            is_gate_up = group == "w13"
            if is_gate_up:
                if shard_id not in ("w1", "w3") or loaded_weight.shape != (
                    intermediate * tp,
                    hidden,
                ):
                    raise ValueError(
                        f"Invalid gate/up expert shard {weight_name}: {loaded_weight.shape}"
                    )
                source = loaded_weight.narrow(0, rank * intermediate, intermediate)
                runtime_i = compute.intermediate
                offset = 0 if shard_id == "w1" else runtime_i
                target = param.data[local]
                if layout == "NN":
                    target = target.narrow(1, offset // 2, runtime_i // 2)
                else:
                    target = target.narrow(0, offset, runtime_i)
                target_scale = scale.data[local].narrow(1, offset, runtime_i)
                k_start, k_size = 0, hidden
                padded_shape = runtime_i, compute.w13_k
            else:
                if shard_id != "w2" or loaded_weight.shape != (
                    hidden,
                    intermediate * tp,
                ):
                    raise ValueError(
                        f"Invalid down expert shard {weight_name}: {loaded_weight.shape}"
                    )
                source = loaded_weight
                target, target_scale = param.data[local], scale.data[local]
                k_start, k_size = rank * intermediate, intermediate
                padded_shape = compute.w2_n, compute.w2_k
            # Keep legacy/humming on the checkpoint device; offload the iterative
            # MSE search to the target parameter device when available to bound
            # model load time without keeping extra persistent GPU state.
            packed, channel_scale = _pack_weight(
                source,
                layout,
                k_start,
                k_size,
                padded_shape=padded_shape,
                quant_method=self.quant_method,
                work_device=(
                    param.device
                    if self.quant_method == "mse" and param.device.type == "cuda"
                    else None
                ),
            )
            _copy_into_param(target, packed)
            target_scale.copy_(channel_scale)
            self._loaded.add((local, shard_id))
            return True if return_success else None

        return load

    def process_weights_after_loading(self, layer):
        def _check_shards() -> None:
            expected = 3 * self._num_experts
            if len(self._loaded) != expected:
                raise ValueError(
                    f"{layer.layer_name}: loaded {len(self._loaded)} of "
                    f"{expected} expert shards"
                )

        weight_utils.dummy_guard(_check_shards, *weight_utils.moe_scale_data(layer))
        self._bind_compute(layer)
        self._loaded.clear()
