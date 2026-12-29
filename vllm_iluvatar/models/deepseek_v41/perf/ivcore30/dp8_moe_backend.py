# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 DP8/EP8 prefill implementation of the IxMM FP4/FP8 expert backend.

The shared backend delegates to this module only after the model side registers it.
"""

import inspect

import ixformer.distributed as ixfd
import ixformer.inference.functions as ops
import torch
from vllm.logger import init_logger

from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    ROUTED_PACKED_TAG,
    MoEComputeBackend,
    MoEWeightSpec,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_compact_replay import (
    replay_gemm_rows,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv

logger = init_logger(__name__)

_DP8_SMALL_FALLBACK = dp8_getenv("DP8_T3_SMALL_FALLBACK", "0") == "1"
_DP8_VALID_ACTIVATION = dp8_getenv("DP8_VALID_ACTIVATION", "0") == "1"


# MiniMax-M3 stores gate and up as packed halves and names the activation after
# that layout; the ixformer op reads the same packing, so no interleave step
# stands between GEMM1 and it. Unlike ivcore11's INT8 counterpart it takes the
# three coefficients as arguments, so any checkpoint's values are runnable.
_SWIGLUOAI = "swigluoai_uninterleave"
_SWIGLUOAI_DEFAULTS = {"alpha": 1.702, "beta": 1.0}

# Above this many expanded rows the sort pays for itself: ixmm schedules heavy
# experts first, and the imbalance only matters once the GEMMs are large
# enough. The bound is the one the pre-backend MXFP4 path measured.
_SKIP_SORT_MAX_ROWS = 256

# Grouped-GEMM tiling for DeepSeek-V4.1's decode step. Mode 1 is a win only for
# that model's shape, so the guard is the shape itself rather than a model name.
_SWIGLUSTEP_ZERO_INVALID_SUPPORTED: bool | None = None


def _swiglustep_supports_zero_invalid() -> bool:
    global _SWIGLUSTEP_ZERO_INVALID_SUPPORTED
    if _SWIGLUSTEP_ZERO_INVALID_SUPPORTED is None:
        fn = getattr(ops, "swiglustep_dynamic_scaled_fp8", None)
        try:
            _SWIGLUSTEP_ZERO_INVALID_SUPPORTED = (
                fn is not None and "zero_invalid" in inspect.signature(fn).parameters
            )
        except (TypeError, ValueError):
            _SWIGLUSTEP_ZERO_INVALID_SUPPORTED = False
    return _SWIGLUSTEP_ZERO_INVALID_SUPPORTED


_V41_DECODE = {"max_rows": 768, "hidden": 5120, "top_k": 6}
_GLM54_DECODE = {"max_rows": 8192, "hidden": 6144, "top_k": 8}


_W2_STRIPS_MAP: dict[int, tuple[tuple[torch.Tensor, torch.Tensor, int, int], ...]] = {}
_COMM_CTX_CACHE: dict[tuple[torch.device, int], dict] = {}
_T3_CE_COMM_CACHE: dict[tuple[int, torch.device], object] = {}


def _w2_strip_gemm(
    *, a, scale_a, weight, scale_weight, group_layout, output, backend, mode
):
    """Run prepacked full-W2 column views with their original physical pitch."""
    if weight.is_contiguous() and scale_weight.is_contiguous():
        return ops.group_gemm_fp4(
            a=a,
            scale_a=scale_a,
            weight=weight,
            scale_weight=scale_weight,
            group_layout=group_layout,
            output=output,
            backend=backend,
            mode=mode,
        )
    # Match _group_gemm_fp4_ixmm's auto mode resolution: None -> 1 if m<=128 else 0.
    resolved_mode = (1 if a.shape[0] <= 128 else 0) if mode is None else mode
    if resolved_mode != 0:
        # The strided implementation is verified for the matrix path only.
        return ops.group_gemm_fp4(
            a=a,
            scale_a=scale_a,
            weight=weight.contiguous(),
            scale_weight=scale_weight.contiguous(),
            group_layout=group_layout,
            output=output,
            backend=backend,
            mode=resolved_mode,
        )
    if (
        backend != "ixmm"
        or weight.dtype != torch.uint8
        or weight.stride(-1) != 1
        or scale_weight.stride(-1) != 1
        or weight.stride(-2) != 5120
        or scale_weight.stride(-2) != 5120
    ):
        raise ValueError("Unsupported packed W2 strip layout")
    from ixmm.gemm.ix30_f4f8 import gemm_ix30_f4f8_group_bf16_v3

    if output is None:
        output = torch.empty(
            (a.shape[0], weight.shape[-1]), device=a.device, dtype=torch.bfloat16
        )
    gemm_ix30_f4f8_group_bf16_v3(
        a, scale_a, weight, scale_weight, group_layout, output, None, None, 0
    )
    return output


def register_w2_strips(weights, strips) -> None:
    _W2_STRIPS_MAP[id(weights)] = tuple(strips)


def get_w2_strips(weights):
    return _W2_STRIPS_MAP.get(id(weights))


def get_p1_comm_ctx(
    device: torch.device, max_strips: int = 4, priority: int = 0
) -> dict:
    key = (device, priority)
    ctx = _COMM_CTX_CACHE.get(key)
    if ctx is None:
        ctx = {
            "stream": torch.cuda.Stream(device=device, priority=priority),
            "ev_pack": torch.cuda.Event(enable_timing=False),
            "ev_ag": torch.cuda.Event(enable_timing=False),
            "ev_c": [torch.cuda.Event(enable_timing=False) for _ in range(max_strips)],
            "ev_rs": [torch.cuda.Event(enable_timing=False) for _ in range(max_strips)],
            "ev_c_h0": torch.cuda.Event(enable_timing=False),
            "ev_rs_h0": torch.cuda.Event(enable_timing=False),
            "ev_c_h0_s": [
                torch.cuda.Event(enable_timing=False) for _ in range(max_strips)
            ],
            "ev_rs_h0_s": [
                torch.cuda.Event(enable_timing=False) for _ in range(max_strips)
            ],
        }
        _COMM_CTX_CACHE[key] = ctx
    return ctx


def resolve_replay_rs_widths(
    t_glob: int, out_elem_sz: int, hidden: int = 5120
) -> tuple[int, ...]:
    """Select exact-protocol (>=4.5 MB/chunk) W2+RS strip widths for replay MoE."""
    spec = dp8_getenv("DP8_REPLAY_RS_STRIPS", "legacy").strip()
    if spec in ("", "auto"):
        if hidden == 5120 and t_glob * 2048 * out_elem_sz >= 8_000_000:
            return (2048, 3072)
        if hidden == 5120 and t_glob * 2560 * out_elem_sz >= 4_500_000:
            return (2560, 2560)
        return (hidden,)
    if spec == "legacy":
        if hidden == 5120 and t_glob * 2048 * out_elem_sz >= 4_500_000:
            return (2048, 3072)
        return (hidden,)
    widths = tuple(int(v) for v in spec.split(",") if v.strip())
    if not (1 <= len(widths) <= 4 and sum(widths) == hidden):
        raise ValueError(f"Invalid DP8_REPLAY_RS_STRIPS={spec!r} for hidden={hidden}")
    if len(widths) >= 2 and t_glob * min(widths) * out_elem_sz >= 4_500_000:
        return widths
    if hidden == 5120 and t_glob * 2048 * out_elem_sz >= 4_500_000:
        return (2048, 3072)
    return (hidden,)


_DTYPE_ITEMSIZE: dict[torch.dtype, int] = {
    torch.int8: 1,
    torch.uint8: 1,
    torch.float8_e4m3fn: 1,
    torch.bfloat16: 2,
    torch.float16: 2,
    torch.int32: 4,
    torch.float32: 4,
    torch.int64: 8,
    torch.float64: 8,
}


def _dtype_itemsize(dtype: torch.dtype) -> int:
    sz = _DTYPE_ITEMSIZE.get(dtype)
    if sz is not None:
        return sz
    sz = dtype.itemsize
    _DTYPE_ITEMSIZE[dtype] = sz
    return sz


def get_t3_ce_comm(dist_group, ep_comm, device: torch.device, max_chunk: int = 0):
    """Singleton Zero-SM 3-port 3D-Hypercube CE Pull AllGather communicator.

    Strictly follows CoreX 5.1.0 redlines:
      1. Warm up ixccl BEFORE opening CE IPC handles.
      2. Strictly <=3 singleton P2P DMA streams (W0, W1, N), Pull-only, 0 UBB hops.
      3. Automatic physical GPU topology mapping (handles Gray-code [0,1,3,2,4,5,7,6] & 8..15).
    """
    key = (id(dist_group), device)
    cached = _T3_CE_COMM_CACHE.get(key)
    if cached is not None:
        return cached if cached is not False else None

    cpu_pg = getattr(dist_group, "cpu_group", None)
    if getattr(dist_group, "world_size", 0) != 8 or cpu_pg is None:
        _T3_CE_COMM_CACHE[key] = False
        return None

    try:
        import atexit

        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.hypercube_ce_comm import (
            HypercubeCECommunicator,
        )

        # CoreX Redline #4: warm up ixccl on this group BEFORE opening CE IPC handles!
        dummy = torch.ones((1024,), dtype=torch.bfloat16, device=device)
        ixfd.all_reduce(dummy, group=ep_comm.ixfd_group, async_op=True)
        torch.cuda.synchronize(device)

        # Size AG IPC ring from DP8_T3_SPLIT_PCT (default 44% -> t0=3584, t1=4608 -> 365 MiB;
        # 50% -> t0=4096, t1=4096 -> 324 MiB).
        split_pct = int(dp8_getenv("DP8_T3_SPLIT_PCT", "44"))
        t0_est = max(1024, min(5120, ((8192 * split_pct // 100) // 256) * 256))
        t1_est = 8192 - t0_est
        max_half = max(4096, min(5120, max(t0_est, t1_est)))
        max_half = max(max_chunk, max_half)
        # Optional Zero-SM CE RS2 (4:4:1): size for widest N-split strip (default 2048).
        # 3 ring slots * 11 * max_half * 2048 * 2B ~= 660 MiB IPC; reserved during
        # profile_run so KV sizing accounts for it up front.
        use_rs2 = dp8_getenv("DP8_T3_CE_RS2", "0") == "1"
        replay_rs2 = dp8_getenv("DP8_REPLAY_CE_RS2", "0") == "1"
        max_strip_w = int(dp8_getenv("DP8_T3_RS2_MAX_WIDTH", "2048"))
        use_h1_fp32 = dp8_getenv("PREFILL_H1_RS2_FP32") == "1"
        hybrid = dp8_getenv("DP8_RS2_MIXED", "0")
        if use_rs2 or use_h1_fp32 or hybrid in ("last", "all"):
            max_rs2 = max_half * max_strip_w * (4 if use_h1_fp32 else 2)
        elif replay_rs2:
            max_rs2 = 1024 * max_strip_w * 2
        else:
            max_rs2 = 0
        comm = HypercubeCECommunicator(
            gloo_pg=cpu_pg,
            max_ag_shard_bytes=max_half * 5184,
            max_rs2_shard_bytes=max_rs2,
            max_a2a_rs_shard_bytes=0,
            ag_ring_slots=1
            if max_chunk == 16384 and dp8_getenv("DP8_LARGE_SINGLE") == "1"
            else 2,
            rs2_ring_slots=1 if hybrid == "last" else 3,
            shm_tag="dsv41_t3_ce_ag",
        )
        atexit.register(comm.close)
        _T3_CE_COMM_CACHE[key] = comm
        return comm
    except Exception:
        _T3_CE_COMM_CACHE[key] = False
        raise


class _CompactArena:
    """Persistent reusable byte storages per device to eliminate per-layer HBM churn."""

    _cache: dict[tuple, torch.Tensor] = {}
    _reuse_attention = dp8_getenv("DP8_FFN_ATTN_SCRATCH") == "1"

    @classmethod
    def get_storage(
        cls, device, tag: str, min_bytes: int, align: int = 16 * 1024 * 1024
    ) -> torch.Tensor:
        want = ((min_bytes + align - 1) // align) * align
        key = (device, tag)
        if cls._reuse_attention and tag in ("a", "b"):
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.ffn_attention_scratch import (
                take,
            )

            loan = take(device, tag, want)
            if loan is not None:
                cls._cache.pop(key, None)
                return loan
        buf = cls._cache.get(key)
        if buf is None or buf.numel() < want:
            cls._cache.pop(key, None)
            buf = torch.empty((want,), dtype=torch.uint8, device=device)
            cls._cache[key] = buf
        return buf

    @classmethod
    def clear_device(cls, device) -> None:
        for k in [k for k in cls._cache if k[0] == device]:
            cls._cache.pop(k, None)

    @staticmethod
    def view_at(
        buf: torch.Tensor, offset: int, shape: tuple[int, ...], dtype: torch.dtype
    ):
        align = 256
        off = ((offset + align - 1) // align) * align
        nbytes = 1
        for d in shape:
            nbytes *= d
        nbytes *= torch.tensor([], dtype=dtype).element_size()
        t = buf[off : off + nbytes].view(dtype).view(shape)
        return t, off + nbytes


class IxMMFP4FP8Backend(MoEComputeBackend):
    name = "ixmm_fp4fp8"
    priority = 10
    supported_layouts = {"ivcore30": ("fp4fp8",)}
    weight_specs = {
        "fp4fp8": MoEWeightSpec(
            "ixmm_fp4fp8", "fp4fp8", torch.uint8, scale_group_size=256, alignment=32
        )
    }
    activation_dtype = torch.float8_e4m3fn
    standard_layout_columns = 3
    requires_contiguous_experts = False
    prefer_hybrid_ep = False
    supported_batched_activations = ("silu", "swiglu", "swiglustep")
    supported_activations = ("silu", "swiglu", "swiglustep", _SWIGLUOAI)
    requires_activation_limit = False
    supports_prequantized_fp8 = True

    # [ILU override] MoEComputeBackend.standard_layout_width -- delta: a third
    # column means ``[start, end, expert_id]`` sorted by descending token
    # count; two means ``[start, end]`` in natural expert order, which skips
    # the sort kernel. Only a model that opted in may ask, and only for a
    # batch small enough that the scheduling gain cannot repay the sort.
    def standard_layout_width(self, rows, skip_sort):
        return 2 if skip_sort and rows <= _SKIP_SORT_MAX_ROWS else 3

    @classmethod
    def support_error(cls, config, selection):
        error = super().support_error(config, selection)
        if error is None and config.activation == _SWIGLUOAI and config.limit is None:
            # The other activations treat a missing limit as "no clamp"; this
            # one has no unclamped form.
            return f"{cls.name} requires a clamp limit for {_SWIGLUOAI}"
        return error

    @staticmethod
    def _decode_mode(rows, hidden, top_k):
        """Grouped-GEMM tile mode for this step, or ``None`` to auto-select."""
        from vllm_iluvatar import envs

        v41_matches = rows <= _V41_DECODE["max_rows"] and (hidden, top_k) == (
            _V41_DECODE["hidden"],
            _V41_DECODE["top_k"],
        )
        if envs.VLLM_ILU_V41_DECODE_MOE_MODE1 and v41_matches:
            return 1
        glm54_matches = rows <= _GLM54_DECODE["max_rows"] and (hidden, top_k) == (
            _GLM54_DECODE["hidden"],
            _GLM54_DECODE["top_k"],
        )
        if envs.VLLM_ILU_GLM_DECODE_MOE_MODE1 and glm54_matches:
            return 1
        return None

    def _activation_quant(self, intermediate, order, fp8_output=None):
        """GEMM1 output -> activation -> per-token FP8 for GEMM2."""
        if self.config.activation == _SWIGLUOAI:
            return ops.swigluoai_uninterleave_dynamic_scaled_fp8(
                intermediate,
                order,
                float(self.limit),
                **{
                    name: float(getattr(self.config, name) or default)
                    for name, default in _SWIGLUOAI_DEFAULTS.items()
                },
                fp8_output=fp8_output,
            )
        if self.config.activation == "swiglustep" or self.limit is None:
            # group_gemm_fp4 only reads active [start, end) rows where dst_to_src >= 0;
            # skipping dead-row zero fill avoids writing ~93.75% unused tail at EP=16.
            kwargs: dict[str, object] = {"fp8_output": fp8_output}
            if _swiglustep_supports_zero_invalid():
                kwargs["zero_invalid"] = False
            return ops.swiglustep_dynamic_scaled_fp8(
                intermediate,
                order,
                float(self.limit or 0.0),
                **kwargs,
            )
        return ops.swiglu_limit_dynamic_scaled_fp8(
            intermediate, order, float(self.limit), fp8_output=fp8_output
        )

    def gemm(self, weights, x, scale, prefix, layout, output=None, mode=None):
        w = getattr(weights, prefix + "_weight")
        if w is None and prefix == "w2":
            strips = get_w2_strips(weights)
            assert strips is not None, "Missing w2_weight and _w2_strips"
            if output is None:
                output = torch.empty(
                    (x.shape[0], self.config.w2_n),
                    device=x.device,
                    dtype=torch.bfloat16,
                )
            for w_s, s_s, off, width in strips:
                tmp = _w2_strip_gemm(
                    a=x,
                    scale_a=scale,
                    weight=w_s,
                    scale_weight=s_s,
                    group_layout=layout,
                    output=None,
                    backend="ixmm",
                    mode=mode,
                )
                output[:, off : off + width].copy_(tmp)
            return output
        return ops.group_gemm_fp4(
            a=x,
            scale_a=scale,
            weight=w,
            scale_weight=getattr(weights, prefix + "_weight_scale"),
            group_layout=layout,
            output=output,
            backend="ixmm",
            mode=mode,
        )

    @staticmethod
    def _w2_padded_k(weights) -> int:
        if weights.w2_weight is not None:
            return weights.w2_weight.shape[1] * 2
        strips = get_w2_strips(weights)
        assert strips is not None, "Missing both w2_weight and _w2_strips"
        return strips[0][0].shape[1] * 2

    def run_compact_nsplit_rs(
        self,
        *,
        gathered_fp8: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        weights,
        expert_map: torch.Tensor,
        workspace,
        comm_ctx: dict,
        ixfd_group,
        t_local: int,
        chunk_outputs=None,
        fixed_pct=0,
        worst_case_rows=False,
        combine_slot=None,
        bulk=False,
        full_first=False,
        bounded_pct=0,
        prefetched_layout=None,
        w13_parts=1,
        h0_mode="",
        prior_rs=None,
        last_rs2_comm=None,
        tiered=False,
        before_w2=None,
        before_rs=None,
        max_chunk=0,
        shared_fn=None,
        shared_tail: torch.Tensor | None = None,
        deferred_cb=None,
        output_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        """P1+P2+FastOps prefill path: fast layout/expand/SwiGLU + N-split W2 || RS + RS-tail deferred_cb."""
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_fast_ops
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_fast_ops import (
            moe_ep_group_layout_fast,
            moe_expand_input_fast,
            swiglu_fp8_devrows,
        )

        device = gathered_fp8.device
        t_glob = gathered_fp8.shape[0]
        topk = topk_ids.shape[-1]
        strips = get_w2_strips(weights)
        assert strips is not None

        compute_stream = torch.cuda.current_stream(device)
        comm_stream = comm_ctx["stream"]
        ev_c = comm_ctx["ev_c"]
        ev_rs = comm_ctx["ev_rs"]

        # This entry is selected only for the validated device-bounded DP8 path.
        assert dp8_fast_ops.compact_moe_enabled()
        numel = topk_ids.numel()
        rows = min(numel, max(65536, dp8_fast_ops.MOE_ROWS_CAP))
        if prefetched_layout is not None:
            inverse, order = prefetched_layout.inverse, prefetched_layout.order
            layout, total_rows_dev = prefetched_layout.layout, prefetched_layout.total
            rows = min(numel, prefetched_layout.acquire(compute_stream))
        else:
            inverse = dp8_fast_ops.get_scratch(
                device, "moe_s2d", (t_glob, topk), torch.int32
            )
            order = dp8_fast_ops.get_scratch(device, "moe_d2s", (numel,), torch.int32)
            layout = dp8_fast_ops.get_scratch(
                device, "moe_layout", (self.local_num_experts, 3), torch.int32
            )
            total_rows_dev = dp8_fast_ops.get_scratch(
                device, "moe_total_rows", (1,), torch.int32
            )
            layout_ws = dp8_fast_ops.get_scratch(
                device, "moe_layout_ws", (128 * self.local_num_experts,), torch.int32
            )

            def route():
                moe_ep_group_layout_fast(
                    topk_ids.contiguous(),
                    expert_map.contiguous(),
                    inverse,
                    order,
                    layout,
                    total_rows_dev,
                    layout_ws,
                    int(expert_map.numel()),
                    int(self.local_num_experts),
                    False,
                    numel if chunk_outputs is not None else rows,
                )

            route()
        pending = None

        if chunk_outputs is not None and prefetched_layout is None:
            # Bounds from actual device layout protect highly skewed routes.
            # Round the view for GEMM, without imposing a cap on valid rows.
            if fixed_pct:
                from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import fixed_rows

                rows = fixed_rows.capacity(t_local, topk, fixed_pct)
                total_rows_dev = fixed_rows.protect(
                    inverse, layout, total_rows_dev, rows, ixfd_group
                )
            elif bounded_pct:
                from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.bounded_rows import (
                    prepare,
                )

                rows = min(
                    numel,
                    max(256, ((t_local * topk * bounded_pct + 25599) // 25600) * 256),
                )
                pending = prepare(inverse, layout, total_rows_dev, rows)
            elif worst_case_rows or tiered:
                # Every route could target a local expert. Both the layout and
                # SwiGLU kernel use the device count to mask unwritten rows.
                rows = numel
            else:
                actual = int(total_rows_dev.item())
                if getattr(self, "_cq_row_origin", None) and t_local in (
                    7168,
                    8192,
                    9216,
                ):
                    observed_dir = dp8_getenv("DP8_FIXED_ROWS_TRACE_DIR")
                    if observed_dir:
                        layer, rank = self._cq_row_origin
                        cap = ((t_local * topk * 165 + 25599) // 25600) * 256
                        if actual > cap:
                            with open(
                                f"{observed_dir}/rank{rank}.jsonl", "a"
                            ) as report:
                                print(
                                    f'{{"layer":{layer},"tokens":{t_local},"actual":{actual},"cap":{cap}}}',
                                    file=report,
                                )

                rows = min(numel, max(256, (actual + 255) // 256 * 256))
        padded_k = DP8MoEExtension._w2_padded_k(weights)
        w13_k = self.config.w13_k
        w13_n = 2 * self.intermediate
        out_elem_sz = torch.tensor([], dtype=output_dtype).element_size()

        direct_mode = dp8_getenv("DP8_RS2_DIRECT") == "1" and last_rs2_comm is not None
        descending = direct_mode and dp8_getenv("DP8_T3_STRIP_ASC", "1") == "0"
        order_h1 = sorted(
            range(len(strips)), key=lambda i: strips[i][3], reverse=descending
        )
        direct_ids = (
            set(order_h1[-1:] if dp8_getenv("DP8_RS2_MIXED") == "last" else order_h1)
            if direct_mode
            else set()
        )
        combine_key = "p1_comb" if combine_slot is None else f"p1_comb_{combine_slot}"
        buf_comb = _CompactArena.get_storage(
            device,
            combine_key,
            max(t_glob, 8 * max_chunk)
            * sum(w for i, (_, _, _, w) in enumerate(strips) if i not in direct_ids)
            * out_elem_sz
            + 8192,
        )
        direct_gather = h0_mode == "gather"
        bulk = bulk or direct_gather
        if bulk or full_first:
            full, _ = _CompactArena.view_at(
                buf_comb, 0, (t_glob, self.hidden), output_dtype
            )
            reduced = dp8_fast_ops.get_scratch(
                device, "t3_bulk_rs", (t_local, self.hidden), output_dtype
            )
        if bulk and not full_first and not direct_gather:
            strip_temp = _CompactArena.get_storage(
                device,
                "p1_gather_temp",
                t_glob * max(w for _, _, _, w in strips) * out_elem_sz + 8192,
            )
        if chunk_outputs is None:
            buf_rs = _CompactArena.get_storage(
                device,
                "p1_rs",
                t_local * self.hidden * out_elem_sz + 8192,
                align=4 * 1024 * 1024,
            )

        comb_s = []
        rs_s = []
        c_off = 0
        r_off = 0
        for i, (_, _, offset, width) in enumerate(strips):
            if full_first or i in direct_ids:
                cs = None
            elif direct_gather:
                cs = full[:, offset : offset + width]
            elif bulk:
                cs, _ = _CompactArena.view_at(
                    strip_temp, 0, (t_glob, width), output_dtype
                )
            else:
                cs, c_off = _CompactArena.view_at(
                    buf_comb, c_off, (t_glob, width), output_dtype
                )
            if chunk_outputs is not None:
                rs = chunk_outputs[i]
            else:
                rs, r_off = _CompactArena.view_at(
                    buf_rs, r_off, (t_local, width), output_dtype
                )
            comb_s.append(cs)
            rs_s.append(rs)

        while True:
            reserve_rows = (
                max(rows, t_local * topk + 8192)
                if chunk_outputs is not None
                else max(rows, 65536)
            )
            reserve_a = reserve_rows * max(w13_k, padded_k, self.intermediate) + 4096
            reserve_b = (
                reserve_rows
                * max(
                    w13_n,
                    self.hidden if full_first else 0,
                    max(w for _, _, _, w in strips),
                )
                * out_elem_sz
                + 4096
            )
            reserve_s = reserve_rows * 4 + 4096
            if tiered:
                from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.tiered_arena import (
                    allocate,
                )

                # Reserve once at the largest configured subchunk. The device layout
                # masks unused rows. Every overflow address has independent storage.
                max_rows = max_chunk * 8 * topk
                hot_rows = min(
                    max_rows - 256, ((max_chunk * topk * 2 + 255) // 256) * 256
                )
                sizes = (
                    ("a", max(w13_k, padded_k, self.intermediate)),
                    ("b", max(w13_n, max(w for _, _, _, w in strips)) * out_elem_sz),
                )
                buf_a, buf_b = [
                    allocate(
                        device,
                        key,
                        max_rows * stride + 4096,
                        hot_rows * stride,
                        _CompactArena._cache,
                    )
                    for key, stride in sizes
                ]
            else:
                buf_a = _CompactArena.get_storage(device, "a", reserve_a)
                buf_b = _CompactArena.get_storage(device, "b", reserve_b)
            buf_s = _CompactArena.get_storage(device, "s", reserve_s, align=1024 * 1024)

            # 1. Expand packed FP8 input (1-warp early-exit skips ~45% dead tokens!)
            q, _ = _CompactArena.view_at(buf_a, 0, (rows, w13_k), self.activation_dtype)
            scale, _ = _CompactArena.view_at(buf_s, 0, (rows,), torch.float32)
            moe_expand_input_fast(
                gathered_fp8.view(torch.int8),
                inverse.view(t_glob, topk),
                q.view(torch.int8),
                scale,
                int(self.hidden),
                int(self.hidden),
            )

            # The H0 ring is already submitted. Give its chosen strip time
            # to finish before the H1 W13 kernel occupies the same SMs.
            if prior_rs is not None:
                compute_stream.wait_event(prior_rs)
            # 2. Full compact64k W13
            intermediate, _ = _CompactArena.view_at(
                buf_b, 0, (rows, w13_n), output_dtype
            )
            if w13_parts > 1:
                from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.small_schedule import (
                    small_schedule,
                )

                with small_schedule(w13_parts, "prefill_w13_parts"):
                    self.gemm(weights, q, scale, "w13", layout, intermediate, mode=0)
            else:
                self.gemm(weights, q, scale, "w13", layout, intermediate, mode=0)
            del q, scale

            # 3. Full compact64k SwiGLU + dynamic FP8 quant
            fp8_w = max(padded_k, self.intermediate)
            fp8_output, _ = _CompactArena.view_at(
                buf_a, 0, (rows, fp8_w), self.activation_dtype
            )
            act_scales, _ = _CompactArena.view_at(buf_s, 0, (rows,), torch.float32)
            order_slice = order[:rows]
            swiglu_fp8_devrows(
                intermediate,
                order_slice,
                total_rows_dev,
                fp8_output,
                act_scales,
                float(self.limit),
            )
            q2, s2 = fp8_output, act_scales
            del intermediate
            if q2.shape[-1] < padded_k:
                q2 = torch.nn.functional.pad(q2, (0, padded_k - q2.shape[-1]))

            if pending is None:
                break
            host, event = pending
            event.synchronize()
            actual = int(host[0])
            if actual <= rows:
                break
            # Reconstruct all indices before any gather, W2 or collective.
            # The provisional clipped computation is discarded in full.
            pending = None
            rows = min(numel, ((actual + 255) // 256) * 256)
            route()

        topk_w_f32 = topk_weights.float().contiguous()

        # 4. N-split W2 + Gather overlapped with ixccl Ring ReduceScatter on comm_stream.
        # Process narrowest strip first (e.g. 1280 -> 1792 -> 2048) to launch the first RS
        # sooner and overlap wider W2 strips behind in-flight communication.
        def launch_rs(i):
            ev_c[i].record(compute_stream)
            comm_stream.wait_event(ev_c[i])
            with torch.cuda.stream(comm_stream):
                ixfd.reduce_scatter_tensor(
                    rs_s[i], comb_s[i], group=ixfd_group, async_op=True
                )
            ev_rs[i].record(comm_stream)

        reduction = None
        if before_w2 is not None:
            before_w2()
        if last_rs2_comm is not None:
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.rs2_post import (
                Fp32StripReduction,
            )

            reduction = Fp32StripReduction(last_rs2_comm)
            compute_stream.wait_stream(comm_stream)
        if full_first:
            assert before_rs is not None and weights.w2_weight is not None
            wide, _ = _CompactArena.view_at(buf_b, 0, (rows, self.hidden), output_dtype)
            ops.group_gemm_fp4(
                a=q2,
                scale_a=s2,
                weight=weights.w2_weight,
                scale_weight=weights.w2_weight_scale,
                group_layout=layout,
                output=wide,
                backend="ixmm",
                mode=0,
            )
            ops.moe_gather_output_reduce_sum(
                wide,
                topk_w_f32,
                inverse,
                output=full,
                extra_residual=None,
                scaling_factor=self.output_scale,
            )
        for i in [] if full_first else order_h1:
            w_s, s_s, _, width = strips[i]
            g2_i, _ = _CompactArena.view_at(buf_b, 0, (rows, width), output_dtype)
            _w2_strip_gemm(
                a=q2,
                scale_a=s2,
                weight=w_s,
                scale_weight=s_s,
                group_layout=layout,
                output=g2_i,
                backend="ixmm",
                mode=0,
            )
            if i in direct_ids:
                compute_stream.wait_stream(comm_stream)
                comb_s[i] = reduction.input(i, rs_s[i])
            ops.moe_gather_output_reduce_sum(
                g2_i,
                topk_w_f32,
                inverse,
                output=comb_s[i],
                extra_residual=None,
                scaling_factor=self.output_scale,
            )
            if bulk and not direct_gather:
                off = strips[i][2]
                full[:, off : off + width].copy_(comb_s[i])
            elif reduction is not None and (
                dp8_getenv("DP8_RS2_MIXED") != "last" or i == order_h1[-1]
            ):
                compute_stream.wait_stream(comm_stream)
                reduction.launch(i, comb_s[i], rs_s[i], staged=i in direct_ids)
            elif before_rs is None:
                launch_rs(i)
        if reduction is not None:
            reduction.seal() if direct_mode else reduction.finish()
        if before_rs is not None:
            before_rs()
            if bulk or full_first:
                ev_c[0].record(compute_stream)
                comm_stream.wait_event(ev_c[0])
                with torch.cuda.stream(comm_stream):
                    ixfd.reduce_scatter_tensor(
                        reduced, full, group=ixfd_group, async_op=True
                    )
                    for i, (_, _, off, width) in enumerate(strips):
                        rs_s[i].copy_(reduced[:, off : off + width])
                        ev_rs[i].record(comm_stream)
            elif h0_mode == "group":
                from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.grouped_ring import (
                    group,
                )

                ev_c[0].record(compute_stream)
                comm_stream.wait_event(ev_c[0])
                with torch.cuda.stream(comm_stream):
                    with group():
                        for dst, src in zip(rs_s, comb_s):
                            ixfd.reduce_scatter_tensor(
                                dst, src, group=ixfd_group, async_op=True
                            )
                    for event in ev_rs[: len(strips)]:
                        event.record(comm_stream)
            else:
                for i in range(len(strips)):
                    launch_rs(i)

        del q2, s2

        # 5. Overlap second half of shared experts + deferred FFN mHC mixes with final RS tail!
        shared_out_tail = None
        if shared_fn is not None and shared_tail is not None:
            shared_out_tail = shared_fn(shared_tail)
        if deferred_cb is not None:
            deferred_cb()

        if direct_mode:
            reduction.finish()

        # 6. Join all RS strips before returning
        if chunk_outputs is None:
            for i in range(len(strips)):
                compute_stream.wait_event(ev_rs[i])

        return rs_s, shared_out_tail

    def run_t3_ce_2half_rs(
        self,
        *,
        g0_int8: torch.Tensor,
        ag1_handle,
        ce_comm,
        t0: int,
        t1: int,
        topk: int,
        weights,
        expert_map: torch.Tensor,
        comm_ctx: dict,
        ixfd_group,
        t_local: int,
        early_layouts=None,
        fixed_pct=0,
        shared_fn=None,
        shared_tail: torch.Tensor | None = None,
        deferred_cb=None,
        output_dtype: torch.dtype = torch.bfloat16,
        defer_h1_wait: bool = False,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        """T3 Zero-SM CE Hypercube 2-Half Pipeline:
          Stage 1: Half 0 (t0 tokens) full compute || Zero-SM CE AG(Half 1) (0 SMs -> 100% hidden!)
          Stage 2: 1-bulk ixccl RS(Half 0) || Half 1 (t1 tokens) unpack+layout+expand+W13+SwiGLU
          Stage 3: Half 1 N-split W2 || ixccl RS + tail (shared_tail + deferred_cb + H0 strip split)
        Returns exact FfnStripOutput-compatible `rs_s` (`[t_local, width_i]`) and `shared_out_tail`.
        """
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_fast_ops
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_fast_ops import (
            moe_ep_group_layout_fast,
            moe_expand_input_fast,
            swiglu_fp8_devrows,
        )

        self._last_t3_pending = None
        assert dp8_fast_ops.compact_moe_enabled()
        device = g0_int8.device
        t_glob = t_local * 8
        t_glob_0 = t0 * 8
        t_glob_1 = t1 * 8
        strips = get_w2_strips(weights)
        assert strips is not None
        has_full_w2 = (
            weights.w2_weight is not None and weights.w2_weight_scale is not None
        )

        compute_stream = torch.cuda.current_stream(device)
        comm_stream = comm_ctx["stream"]
        ev_c = comm_ctx["ev_c"]
        ev_rs = comm_ctx["ev_rs"]
        ev_c_h0 = comm_ctx["ev_c_h0"]
        ev_rs_h0 = comm_ctx["ev_rs_h0"]

        rows_full = min(t_glob * topk, max(65536, dp8_fast_ops.MOE_ROWS_CAP))
        rc0 = min(
            t_glob_0 * topk,
            max(57344, (rows_full * t0 + t_local - 1) // t_local + 8192),
        )
        rc1 = min(
            t_glob_1 * topk,
            max(57344, (rows_full * t1 + t_local - 1) // t_local + 8192),
        )

        if fixed_pct:
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import fixed_rows

            rc0 = fixed_rows.capacity(t0, topk, fixed_pct)
            rc1 = fixed_rows.capacity(t1, topk, fixed_pct)

        if early_layouts is not None and t_local == 4096:
            # Exact per-expert counts are already in flight. Reserve twice the
            # average routed load, and grow safely in use_early_layout on skew.
            rc0 = min(rc0, ((2 * t0 * topk + 255) // 256) * 256)
            rc1 = min(rc1, ((2 * t1 * topk + 255) // 256) * 256)

        # Reusable scratch buffers (sized for max chunk)
        max_tg = max(t_glob_0, t_glob_1)
        inverse_buf = dp8_fast_ops.get_scratch(
            device, "moe_s2d", (max_tg, topk), torch.int32
        )
        order_buf = dp8_fast_ops.get_scratch(
            device, "moe_d2s", (max_tg * topk,), torch.int32
        )
        layout = dp8_fast_ops.get_scratch(
            device, "moe_layout", (self.local_num_experts, 3), torch.int32
        )
        total_rows_dev = dp8_fast_ops.get_scratch(
            device, "moe_total_rows", (1,), torch.int32
        )
        layout_ws = dp8_fast_ops.get_scratch(
            device, "moe_layout_ws", (128 * self.local_num_experts,), torch.int32
        )

        padded_k = DP8MoEExtension._w2_padded_k(weights)
        w13_k = self.config.w13_k
        w13_n = 2 * self.intermediate
        out_elem_sz = torch.tensor([], dtype=output_dtype).element_size()
        max_strip_w = max(w for _, _, _, w in strips)

        # Combine arena:
        #   - has_full_w2: c0_full (t_glob_0 * H) + c1_s (t_glob_1 * H)
        #   - not has_full_w2 (P1_FREE_FULL_W2=1): c0_s (t_glob_0 * H) + c1_s (t_glob_1 * H)
        # Total == t_glob * H * out_elem_sz in both modes -> ZERO extra HBM vs p1_comb!
        bulk_h0 = (
            t_local >= 8192
            and dp8_getenv("DP8_16K_NATIVE_BULK") == "1"
            and not has_full_w2
            and dp8_getenv("DP8_T3_CE_RS2", "0") != "1"
        )
        direct_mode = dp8_getenv("DP8_RS2_DIRECT") == "1" and dp8_getenv(
            "DP8_RS2_MIXED"
        ) in ("all", "last")
        bulk_h1 = (
            (t_local >= 8192 or has_full_w2)
            and (bulk_h0 or has_full_w2)
            and dp8_getenv("DP8_16K_H1_BULK") == "1"
            and dp8_getenv("DP8_T3_CE_RS2", "0") != "1"
            and not direct_mode
            and dp8_getenv("PREFILL_H1_RS2_FP32") != "1"
            and dp8_getenv("DP8_RS2_MIXED", "0") not in ("last", "all")
        )
        strip_order_h1 = (
            sorted(range(len(strips)), key=lambda i: strips[i][3])
            if dp8_getenv("DP8_T3_STRIP_ASC", "1") == "1"
            else list(range(len(strips)))
        )
        direct_ids = (
            set(
                strip_order_h1[-1:]
                if dp8_getenv("DP8_RS2_MIXED") == "last"
                else strip_order_h1
            )
            if direct_mode
            else set()
        )
        retained = sum(
            w for j, (_, _, _, w) in enumerate(strips) if j not in direct_ids
        )
        buf_comb = _CompactArena.get_storage(
            device,
            "p1_comb",
            (t_glob_0 * self.hidden + t_glob_1 * retained) * out_elem_sz + 16384,
        )
        buf_rs = _CompactArena.get_storage(
            device,
            "p1_rs",
            t_local * self.hidden * out_elem_sz + 8192,
            align=4 * 1024 * 1024,
        )

        c0_full = None
        c1_full = None
        r0_full = None
        r1_full = None
        r_full = None
        c0_s = []
        c1_s = []
        rs_s = []
        c_off = 0
        r_off = 0
        if bulk_h1:
            c0_full, c_off = _CompactArena.view_at(
                buf_comb, 0, (t_glob_0, self.hidden), output_dtype
            )
            c0_s = [c0_full[:, off : off + width] for _, _, off, width in strips]
            c1_full, c_off = _CompactArena.view_at(
                buf_comb, c_off, (t_glob_1, self.hidden), output_dtype
            )
            c1_s = [c1_full[:, off : off + width] for _, _, off, width in strips]
            r_full, _ = _CompactArena.view_at(
                buf_rs, 0, (t_local, self.hidden), output_dtype
            )
            r0_full = r_full[:t0]
            r1_full = r_full[t0:]
            rs_s = [r_full]
        else:
            if has_full_w2 or bulk_h0:
                buf_rs_h0 = _CompactArena.get_storage(
                    device,
                    "t3_rs_h0",
                    t0 * self.hidden * out_elem_sz + 4096,
                    align=4 * 1024 * 1024,
                )
                c0_full, c_off = _CompactArena.view_at(
                    buf_comb, 0, (t_glob_0, self.hidden), output_dtype
                )
                r0_full, _ = _CompactArena.view_at(
                    buf_rs_h0, 0, (t0, self.hidden), output_dtype
                )
                if bulk_h0:
                    c0_s = [
                        c0_full[:, off : off + width] for _, _, off, width in strips
                    ]
            else:
                for _, _, _, width in strips:
                    c0_i, c_off = _CompactArena.view_at(
                        buf_comb, c_off, (t_glob_0, width), output_dtype
                    )
                    c0_s.append(c0_i)

            for i, (_, _, _, width) in enumerate(strips):
                c1_i = None
                if i not in direct_ids:
                    c1_i, c_off = _CompactArena.view_at(
                        buf_comb, c_off, (t_glob_1, width), output_dtype
                    )
                rs_i, r_off = _CompactArena.view_at(
                    buf_rs, r_off, (t_local, width), output_dtype
                )
                c1_s.append(c1_i)
                rs_s.append(rs_i)

        # Each half only runs up to max(rc0, rc1) rows (57344 at 50/50 = 2.33x skew headroom),
        # saving ~504 MiB vs reserving rows_full=98304!
        reserve_rows = max(rc0, rc1)
        reserve_a = reserve_rows * max(w13_k, padded_k, self.intermediate) + 4096
        reserve_b = (
            max(
                reserve_rows * max(w13_n, max_strip_w),
                reserve_rows * self.hidden if has_full_w2 else 0,
            )
            * out_elem_sz
            + 4096
        )
        reserve_s = reserve_rows * 4 + 4096
        buf_a = _CompactArena.get_storage(device, "a", reserve_a)
        buf_b = _CompactArena.get_storage(device, "b", reserve_b)
        buf_s = _CompactArena.get_storage(device, "s", reserve_s, align=1024 * 1024)

        expert_map_c = expert_map.contiguous()
        e_total = int(expert_map.numel())
        e_local = int(self.local_num_experts)
        fp8_w = max(padded_k, self.intermediate)

        def use_early_layout(prepared, tg):
            nonlocal buf_a, buf_b, buf_s
            rc = min(tg * topk, prepared.acquire(compute_stream))
            # Both W2 stages use the same layout argument. Their two small copies
            # follow the preceding stage on the compute stream.
            layout.copy_(prepared.layout)
            total_rows_dev.copy_(prepared.total)
            if rc > reserve_rows or (has_full_w2 and rc > rc0):
                buf_a = _CompactArena.get_storage(
                    device, "a", rc * max(w13_k, padded_k, self.intermediate) + 4096
                )
                buf_b = _CompactArena.get_storage(
                    device,
                    "b",
                    rc
                    * max(w13_n, self.hidden if has_full_w2 else max_strip_w)
                    * out_elem_sz
                    + 4096,
                )
                buf_s = _CompactArena.get_storage(
                    device, "s", rc * 4 + 4096, align=1024 * 1024
                )
            return prepared.weights, prepared.inverse, prepared.order, rc

        def _run_le_w13_swiglu(g_i8: torch.Tensor, tg: int, rc: int, prepared=None):
            nonlocal buf_a, buf_b, buf_s
            if prepared is not None:
                w_t, inv_c, ord_c, rc = use_early_layout(prepared, tg)
            else:
                w_t, ids_t = ops.moe_ep_unpack_fp8_routed_meta(
                    g_i8, int(self.hidden), topk
                )
                inv_c = inverse_buf[:tg]
                ord_c = order_buf[: tg * topk]
                moe_ep_group_layout_fast(
                    ids_t.contiguous(),
                    expert_map_c,
                    inv_c,
                    ord_c,
                    layout,
                    total_rows_dev,
                    layout_ws,
                    e_total,
                    e_local,
                    False,
                    tg * topk if t_local > 8192 else rc,
                )
            used_rows = total_rows_dev
            if fixed_pct:
                used_rows = fixed_rows.protect(
                    inv_c, layout, total_rows_dev, rc, ixfd_group
                )
            elif t_local > 8192 and prepared is None:
                rc = min(
                    tg * topk,
                    max(256, ((int(total_rows_dev.item()) + 255) // 256) * 256),
                )
                buf_a = _CompactArena.get_storage(
                    device, "a", rc * max(w13_k, padded_k, self.intermediate) + 4096
                )
                buf_b = _CompactArena.get_storage(
                    device,
                    "b",
                    rc
                    * max(w13_n, self.hidden if has_full_w2 else max_strip_w)
                    * out_elem_sz
                    + 4096,
                )
                buf_s = _CompactArena.get_storage(
                    device, "s", rc * 4 + 4096, align=1024 * 1024
                )
            q, _ = _CompactArena.view_at(buf_a, 0, (rc, w13_k), self.activation_dtype)
            scale, _ = _CompactArena.view_at(buf_s, 0, (rc,), torch.float32)
            moe_expand_input_fast(
                g_i8,
                inv_c,
                q.view(torch.int8),
                scale,
                int(self.hidden),
                int(self.hidden),
            )
            intermediate, _ = _CompactArena.view_at(buf_b, 0, (rc, w13_n), output_dtype)
            self.gemm(weights, q, scale, "w13", layout, intermediate, mode=0)
            fp8_output, _ = _CompactArena.view_at(
                buf_a, 0, (rc, fp8_w), self.activation_dtype
            )
            act_scales, _ = _CompactArena.view_at(buf_s, 0, (rc,), torch.float32)
            swiglu_fp8_devrows(
                intermediate,
                ord_c[:rc],
                used_rows,
                fp8_output,
                act_scales,
                float(self.limit),
            )
            q2 = fp8_output
            if q2.shape[-1] < padded_k:
                q2 = torch.nn.functional.pad(q2, (0, padded_k - q2.shape[-1]))
            return inv_c, w_t.float().contiguous(), q2, act_scales

        # === Stage 1: Half 0 full compute || Zero-SM CE AG(Half 1) (100% hidden!) ===
        inv0, w0_f32, q2_0, s2_0 = _run_le_w13_swiglu(
            g0_int8, t_glob_0, rc0, early_layouts[0] if early_layouts else None
        )
        rc0 = q2_0.shape[0]
        if has_full_w2:
            g2_0, _ = _CompactArena.view_at(buf_b, 0, (rc0, self.hidden), output_dtype)
            ops.group_gemm_fp4(
                a=q2_0,
                scale_a=s2_0,
                weight=weights.w2_weight,
                scale_weight=weights.w2_weight_scale,
                group_layout=layout,
                output=g2_0,
                backend="ixmm",
                mode=0,
            )
            ops.moe_gather_output_reduce_sum(
                g2_0,
                w0_f32,
                inv0,
                output=c0_full,
                extra_residual=None,
                scaling_factor=self.output_scale,
            )
            del q2_0, s2_0

            # Join Zero-SM CE AG(Half 1) BEFORE launching ixccl RS (0 CE DMA streams active!)
            g1_int8 = ce_comm.wait_ag_zero_copy(ag1_handle, stream=compute_stream)

            # === Stage 2: 1-bulk ixccl RS(Half 0) || Half 1 unpack+layout+expand+W13+SwiGLU ===
            ev_c_h0.record(compute_stream)
            comm_stream.wait_event(ev_c_h0)
            with torch.cuda.stream(comm_stream):
                ixfd.reduce_scatter_tensor(
                    r0_full, c0_full, group=ixfd_group, async_op=True
                )
            ev_rs_h0.record(comm_stream)
        else:
            # Zero-Extra-HBM mode (P1_FREE_FULL_W2=1).
            # Join AG1 first so CE DMA streams are idle before RS / RS2.
            g1_int8 = ce_comm.wait_ag_zero_copy(ag1_handle, stream=compute_stream)
            use_rs2 = bool(getattr(ce_comm, "has_rs2", False)) and (
                dp8_getenv("DP8_T3_CE_RS2", "0") == "1"
            )
            # RS2: widest-first strip order (2048->1792->1280) so Stage-1 of strip0
            # overlaps subsequent W2; ixccl path keeps T2-I ascending by default.
            if use_rs2:
                strip_order_h0 = list(range(len(strips)))
            else:
                strip_order_h0 = (
                    sorted(range(len(strips)), key=lambda idx: strips[idx][3])
                    if dp8_getenv("DP8_T3_STRIP_ASC", "1") == "1"
                    else list(range(len(strips)))
                )
            h0_defer_rs = (
                bulk_h0
                or (not use_rs2)
                and (dp8_getenv("DP8_T3_H0_DEFER_RS", "1") == "1")
            )
            h0_rs2_views = [None] * len(strips)
            h0_s1 = [None] * len(strips)
            h0_s2 = [None] * len(strips)
            if use_rs2:
                if len(strips) != 3:
                    raise ValueError(
                        f"RS2 freew2 path expects 3 N-split strips, got {len(strips)}"
                    )
                if ce_comm.rs2_ring_slots < len(strips):
                    raise ValueError(
                        "DP8_T3_CE_RS2=1 requires rs2_ring_slots >= "
                        f"{len(strips)}, got {ce_comm.rs2_ring_slots} "
                        "(incompatible with DP8_RS2_MIXED=last)"
                    )
                # Pipeline: W2[i] -> S1[i]; later strips' W2 hide S1; mid/S2 hide in Half1.
                for k, i in enumerate(strip_order_h0):
                    w_s, s_s, _, width = strips[i]
                    ce_comm.wait_rs2_slot_free(k, stream=compute_stream)
                    v = ce_comm.rs2_input_view(k, (t0, width), output_dtype)
                    h0_rs2_views[i] = v
                    g2_i, _ = _CompactArena.view_at(
                        buf_b, 0, (rc0, width), output_dtype
                    )
                    _w2_strip_gemm(
                        a=q2_0,
                        scale_a=s2_0,
                        weight=w_s,
                        scale_weight=s_s,
                        group_layout=layout,
                        output=g2_i,
                        backend="ixmm",
                        mode=0,
                    )
                    ops.moe_gather_output_reduce_sum(
                        g2_i,
                        w0_f32,
                        inv0,
                        output=v,
                        extra_residual=None,
                        scaling_factor=self.output_scale,
                    )
                    if k == 0:
                        h0_s1[i] = ce_comm.launch_rs2_stage1(
                            v, slot_idx=k, stream=compute_stream, input_is_staged=True
                        )
                del q2_0, s2_0
            else:
                ev_c_h0_s = comm_ctx["ev_c_h0_s"]
                ev_rs_h0_s = comm_ctx["ev_rs_h0_s"]
                for i in strip_order_h0:
                    w_s, s_s, _, width = strips[i]
                    g2_i, _ = _CompactArena.view_at(
                        buf_b, 0, (rc0, width), output_dtype
                    )
                    _w2_strip_gemm(
                        a=q2_0,
                        scale_a=s2_0,
                        weight=w_s,
                        scale_weight=s_s,
                        group_layout=layout,
                        output=g2_i,
                        backend="ixmm",
                        mode=0,
                    )
                    ops.moe_gather_output_reduce_sum(
                        g2_i,
                        w0_f32,
                        inv0,
                        output=c0_s[i],
                        extra_residual=None,
                        scaling_factor=self.output_scale,
                    )
                    if not h0_defer_rs:
                        ev_c_h0_s[i].record(compute_stream)
                        comm_stream.wait_event(ev_c_h0_s[i])
                        with torch.cuda.stream(comm_stream):
                            ixfd.reduce_scatter_tensor(
                                rs_s[i][:t0], c0_s[i], group=ixfd_group, async_op=True
                            )
                        ev_rs_h0_s[i].record(comm_stream)
                if h0_defer_rs:
                    ev_c_h0.record(compute_stream)
                    comm_stream.wait_event(ev_c_h0)
                    with torch.cuda.stream(comm_stream):
                        if bulk_h0:
                            ixfd.reduce_scatter_tensor(
                                r0_full, c0_full, group=ixfd_group, async_op=True
                            )
                        else:
                            for i in strip_order_h0:
                                ixfd.reduce_scatter_tensor(
                                    rs_s[i][:t0],
                                    c0_s[i],
                                    group=ixfd_group,
                                    async_op=True,
                                )
                    ev_rs_h0.record(comm_stream)
                del q2_0, s2_0

        use_rs2 = (
            bool(getattr(ce_comm, "has_rs2", False))
            and (dp8_getenv("DP8_T3_CE_RS2", "0") == "1")
            and (not has_full_w2)
        )

        if use_rs2:
            # Stage 2+ (shootout h1_rs2_strips==0): H0 uses Zero-SM CE RS2;
            # H1 strips still use ixccl RS, launched only after H0 RS2 fully drains
            # (CoreX redline: <=3 concurrent P2P DMA streams).
            assert len(strips) == 3, "RS2 freew2 path expects 3 N-split strips"
            i0 = strip_order_h0[0]
            i1 = strip_order_h0[1]
            i2 = strip_order_h0[2]

            # Half1 unpack+layout+expand (overlaps remaining S1 of H0_0).
            if early_layouts:
                w_t1, inv1, ord1, rc1 = use_early_layout(early_layouts[1], t_glob_1)
            else:
                w_t1, ids_t1 = ops.moe_ep_unpack_fp8_routed_meta(
                    g1_int8, int(self.hidden), topk
                )
                inv1 = inverse_buf[:t_glob_1]
                ord1 = order_buf[: t_glob_1 * topk]
                moe_ep_group_layout_fast(
                    ids_t1.contiguous(),
                    expert_map_c,
                    inv1,
                    ord1,
                    layout,
                    total_rows_dev,
                    layout_ws,
                    e_total,
                    e_local,
                    False,
                    rc1,
                )
            used1 = total_rows_dev
            if fixed_pct:
                used1 = fixed_rows.protect(
                    inv1, layout, total_rows_dev, rc1, ixfd_group
                )
            q1, _ = _CompactArena.view_at(buf_a, 0, (rc1, w13_k), self.activation_dtype)
            scale1, _ = _CompactArena.view_at(buf_s, 0, (rc1,), torch.float32)
            moe_expand_input_fast(
                g1_int8,
                inv1,
                q1.view(torch.int8),
                scale1,
                int(self.hidden),
                int(self.hidden),
            )
            w1_f32 = w_t1.float().contiguous()

            # Mid H0_0 (sum4 + S2 on N) + S1(H0_1) on W0+W1 — hidden by Half1 W13.
            h0_s2[i0] = ce_comm.run_rs2_mid_and_launch_stage2(
                h0_s1[i0], stream=compute_stream
            )
            h0_s1[i1] = ce_comm.launch_rs2_stage1(
                h0_rs2_views[i1],
                slot_idx=1,
                stream=compute_stream,
                input_is_staged=True,
            )
            intermediate, _ = _CompactArena.view_at(
                buf_b, 0, (rc1, w13_n), output_dtype
            )
            self.gemm(weights, q1, scale1, "w13", layout, intermediate, mode=0)

            # Finish H0_0 + mid H0_1 + S1(H0_2) — hidden by Half1 SwiGLU + W2[0].
            ce_comm.finish_rs2_stage2(h0_s2[i0], rs_s[i0][:t0], stream=compute_stream)
            h0_s2[i1] = ce_comm.run_rs2_mid_and_launch_stage2(
                h0_s1[i1], stream=compute_stream
            )
            h0_s1[i2] = ce_comm.launch_rs2_stage1(
                h0_rs2_views[i2],
                slot_idx=2,
                stream=compute_stream,
                input_is_staged=True,
            )
            fp8_output, _ = _CompactArena.view_at(
                buf_a, 0, (rc1, fp8_w), self.activation_dtype
            )
            act_scales, _ = _CompactArena.view_at(buf_s, 0, (rc1,), torch.float32)
            swiglu_fp8_devrows(
                intermediate,
                ord1[:rc1],
                used1,
                fp8_output,
                act_scales,
                float(self.limit),
            )
            q2_1 = fp8_output
            if q2_1.shape[-1] < padded_k:
                q2_1 = torch.nn.functional.pad(q2_1, (0, padded_k - q2_1.shape[-1]))
            s2_1 = act_scales

            # Half1 W2 widest-first; drain remaining H0 RS2 before any ixccl.
            strip_order_h1 = list(range(len(strips)))
            h1_c = [None] * len(strips)
            for k, i in enumerate(strip_order_h1):
                w_s, s_s, _, width = strips[i]
                g2_i, _ = _CompactArena.view_at(buf_b, 0, (rc1, width), output_dtype)
                _w2_strip_gemm(
                    a=q2_1,
                    scale_a=s2_1,
                    weight=w_s,
                    scale_weight=s_s,
                    group_layout=layout,
                    output=g2_i,
                    backend="ixmm",
                    mode=0,
                )
                ops.moe_gather_output_reduce_sum(
                    g2_i,
                    w1_f32,
                    inv1,
                    output=c1_s[i],
                    extra_residual=None,
                    scaling_factor=self.output_scale,
                )
                h1_c[i] = c1_s[i]
                if k == 0:
                    ce_comm.finish_rs2_stage2(
                        h0_s2[i1], rs_s[i1][:t0], stream=compute_stream
                    )
                    h0_s2[i2] = ce_comm.run_rs2_mid_and_launch_stage2(
                        h0_s1[i2], stream=compute_stream
                    )
                elif k == 1:
                    ce_comm.finish_rs2_stage2(
                        h0_s2[i2], rs_s[i2][:t0], stream=compute_stream
                    )
                    # H0 RS2 complete — launch ixccl for H1[0]+H1[1] || W2 H1[2].
                    for j in (strip_order_h1[0], strip_order_h1[1]):
                        ev_c[j].record(compute_stream)
                        comm_stream.wait_event(ev_c[j])
                        with torch.cuda.stream(comm_stream):
                            ixfd.reduce_scatter_tensor(
                                rs_s[j][t0:], h1_c[j], group=ixfd_group, async_op=True
                            )
                        ev_rs[j].record(comm_stream)
                else:
                    ev_c[i].record(compute_stream)
                    comm_stream.wait_event(ev_c[i])
                    with torch.cuda.stream(comm_stream):
                        ixfd.reduce_scatter_tensor(
                            rs_s[i][t0:], h1_c[i], group=ixfd_group, async_op=True
                        )
                    ev_rs[i].record(comm_stream)
            del q2_1, s2_1

            shared_out_tail = None
            if shared_fn is not None and shared_tail is not None:
                shared_out_tail = shared_fn(shared_tail)
            if deferred_cb is not None:
                deferred_cb()
            for i in range(len(strips)):
                compute_stream.wait_event(ev_rs[i])
            return rs_s, shared_out_tail

        inv1, w1_f32, q2_1, s2_1 = _run_le_w13_swiglu(
            g1_int8, t_glob_1, rc1, early_layouts[1] if early_layouts else None
        )
        rc1 = q2_1.shape[0]

        # === Stage 3: Half 1 N-split W2 || ixccl RS (or 1-bulk H1 RS when bulk_h1=True) ===
        if bulk_h1:
            if has_full_w2:
                g2_1, _ = _CompactArena.view_at(
                    buf_b, 0, (rc1, self.hidden), output_dtype
                )
                ops.group_gemm_fp4(
                    a=q2_1,
                    scale_a=s2_1,
                    weight=weights.w2_weight,
                    scale_weight=weights.w2_weight_scale,
                    group_layout=layout,
                    output=g2_1,
                    backend="ixmm",
                    mode=0,
                )
                ops.moe_gather_output_reduce_sum(
                    g2_1,
                    w1_f32,
                    inv1,
                    output=c1_full,
                    extra_residual=None,
                    scaling_factor=self.output_scale,
                )
            else:
                for i in strip_order_h1:
                    w_s, s_s, _, width = strips[i]
                    g2_i, _ = _CompactArena.view_at(
                        buf_b, 0, (rc1, width), output_dtype
                    )
                    _w2_strip_gemm(
                        a=q2_1,
                        scale_a=s2_1,
                        weight=w_s,
                        scale_weight=s_s,
                        group_layout=layout,
                        output=g2_i,
                        backend="ixmm",
                        mode=0,
                    )
                    ops.moe_gather_output_reduce_sum(
                        g2_i,
                        w1_f32,
                        inv1,
                        output=c1_s[i],
                        extra_residual=None,
                        scaling_factor=self.output_scale,
                    )
            ev_c[0].record(compute_stream)
            comm_stream.wait_event(ev_c[0])
            with torch.cuda.stream(comm_stream):
                ixfd.reduce_scatter_tensor(
                    r1_full, c1_full, group=ixfd_group, async_op=True
                )
            ev_rs[0].record(comm_stream)
            del q2_1, s2_1

            shared_out_tail = None
            if shared_fn is not None and shared_tail is not None:
                shared_out_tail = shared_fn(shared_tail)
            if deferred_cb is not None:
                deferred_cb()

            compute_stream.wait_event(ev_rs_h0)
            if defer_h1_wait:
                self._last_t3_pending = ((ev_rs[0],), t0, [r0_full], [r1_full])
            else:
                compute_stream.wait_event(ev_rs[0])
            return rs_s, shared_out_tail

        reduction = None
        if dp8_getenv("PREFILL_H1_RS2_FP32") == "1" or dp8_getenv("DP8_RS2_MIXED") in (
            "last",
            "all",
        ):
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.rs2_post import (
                Fp32StripReduction,
            )

            reduction = Fp32StripReduction(ce_comm)
            compute_stream.wait_stream(comm_stream)
        for i in strip_order_h1:
            w_s, s_s, _, width = strips[i]
            g2_i, _ = _CompactArena.view_at(buf_b, 0, (rc1, width), output_dtype)
            _w2_strip_gemm(
                a=q2_1,
                scale_a=s2_1,
                weight=w_s,
                scale_weight=s_s,
                group_layout=layout,
                output=g2_i,
                backend="ixmm",
                mode=0,
            )
            if i in direct_ids:
                compute_stream.wait_stream(comm_stream)
                c1_s[i] = reduction.input(i, rs_s[i][t0:])
            ops.moe_gather_output_reduce_sum(
                g2_i,
                w1_f32,
                inv1,
                output=c1_s[i],
                extra_residual=None,
                scaling_factor=self.output_scale,
            )
            if reduction is not None and (
                dp8_getenv("DP8_RS2_MIXED") != "last" or i == strip_order_h1[-1]
            ):
                compute_stream.wait_stream(comm_stream)
                reduction.launch(i, c1_s[i], rs_s[i][t0:], staged=i in direct_ids)
            else:
                ev_c[i].record(compute_stream)
                comm_stream.wait_event(ev_c[i])
                with torch.cuda.stream(comm_stream):
                    ixfd.reduce_scatter_tensor(
                        rs_s[i][t0:], c1_s[i], group=ixfd_group, async_op=True
                    )
                ev_rs[i].record(comm_stream)

        if reduction is not None:
            reduction.seal() if direct_mode else reduction.finish()
        del q2_1, s2_1

        # === Stage 3 Tail: overlap shared_tail + deferred_cb (+ H0 strip split if full W2) behind H1 RS ===
        shared_out_tail = None
        if shared_fn is not None and shared_tail is not None:
            shared_out_tail = shared_fn(shared_tail)
        if deferred_cb is not None:
            deferred_cb()

        if direct_mode:
            reduction.finish()

        if defer_h1_wait and bulk_h0 and reduction is None:
            compute_stream.wait_event(ev_rs_h0)
            self._last_t3_pending = (
                tuple(ev_rs[i] for i in range(len(strips))),
                t0,
                [r0_full],
                [s[t0:] for s in rs_s],
            )
            return rs_s, shared_out_tail

        if has_full_w2 or bulk_h0:
            compute_stream.wait_event(ev_rs_h0)
            for i, (_, _, off, width) in enumerate(strips):
                rs_s[i][:t0].copy_(r0_full[:, off : off + width])

        for i in range(len(strips)):
            compute_stream.wait_event(ev_rs[i])

        return rs_s, shared_out_tail

    def run_compact_replay(
        self,
        *,
        gathered_fp8: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        weights,
        expert_map: torch.Tensor,
        comm_ctx: dict,
        ixfd_group,
        tile: int,
        buf_comb: torch.Tensor,
        comb_offset: int,
        shared_fn=None,
        shared_tail: torch.Tensor | None = None,
        deferred_cb=None,
        output_dtype: torch.dtype = torch.bfloat16,
        ce_comm=None,
        raw_sizes: list[int] | None = None,
        rank: int = 0,
        shared_out_pre: torch.Tensor | None = None,
        defer_h1_wait: bool = False,
        trim_gemm: bool = False,
        shared_ready: torch.cuda.Event | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        """Single-pass zero-extra-HBM Compact EP MoE for L20-39 bounded replay.

        Reuses L0-19's already-allocated ``p1_comb``, ``p1_rs``, ``s``, and
        ``dp8_fast_ops`` scratch buffers with mathematically disjoint lifetimes:
          - Phase A: gathered_fp8 [0..comb_offset] -> q [comb_offset..]
          - Phase B: q [comb_offset..off_q] -> intermediate [off_q..]
          - Phase C: intermediate [off_q..] -> q2 [0..off_q2] (off_q2 < comb_offset + q)
          - Phase D: q2 [0..off_q2], comb_s [off_q2..off_c], g2_i [off_c..]
        Zero dynamic allocations, zero ``.item()`` host sync, zero overflow risk
        (``rows == numel``), and exact-arithmetic SwiGLU + collective overlap.
        """
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_fast_ops
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_fast_ops import (
            moe_ep_group_layout_fast,
            moe_expand_input_fast,
            swiglu_fp8_devrows,
            swiglu_limit_dynamic_scaled_fp8_valid_persistent,
        )

        device = gathered_fp8.device
        self._pending_xlayer_rs = None
        t_glob = gathered_fp8.shape[0]
        topk = topk_ids.shape[-1]
        numel = topk_ids.numel()
        rows = numel
        strips = get_w2_strips(weights)
        assert strips is not None

        compute_stream = torch.cuda.current_stream(device)
        comm_stream = comm_ctx["stream"]
        ev_c = comm_ctx["ev_c"]
        ev_rs = comm_ctx["ev_rs"]

        inverse = dp8_fast_ops.get_scratch(
            device, "moe_s2d", (t_glob, topk), torch.int32
        )
        order = dp8_fast_ops.get_scratch(device, "moe_d2s", (numel,), torch.int32)
        layout = dp8_fast_ops.get_scratch(
            device, "moe_layout", (self.local_num_experts, 3), torch.int32
        )
        total_rows_dev = dp8_fast_ops.get_scratch(
            device, "moe_total_rows", (1,), torch.int32
        )
        layout_ws = dp8_fast_ops.get_scratch(
            device, "moe_layout_ws", (128 * self.local_num_experts,), torch.int32
        )
        bcfg = getattr(self, "_dp8_replay_bcfg", None)
        if bcfg is None:
            exact_mode = int(dp8_getenv("DP8_REPLAY_EXACT_COLLECTIVE", "1"))
            want_devrows = dp8_getenv("DP8_REPLAY_DEVROWS", "0") == "1"
            w13_mode_env = dp8_getenv(
                "DP8_REPLAY_W13_MODE", dp8_getenv("DP8_REPLAY_GEMM_MODE", "")
            )
            w2_mode_env = dp8_getenv("DP8_REPLAY_W2_MODE", "")
            want_xlayer_rs = dp8_getenv("DP8_REPLAY_XLAYER_RS", "0") == "1"
            bcfg = (exact_mode, want_devrows, w13_mode_env, w2_mode_env, want_xlayer_rs)
            self._dp8_replay_bcfg = bcfg
        exact_mode, want_devrows, w13_mode_env, w2_mode_env, want_xlayer_rs = bcfg
        exact_collective = exact_mode >= 1
        use_devrows = (not exact_collective) or want_devrows
        _ids_c = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
        _emap_c = expert_map if expert_map.is_contiguous() else expert_map.contiguous()
        moe_ep_group_layout_fast(
            _ids_c,
            _emap_c,
            inverse,
            order,
            layout,
            total_rows_dev,
            layout_ws,
            int(expert_map.numel()),
            int(self.local_num_experts),
            not use_devrows,
            rows,
        )

        padded_k = self._w2_padded_k(weights)
        w13_k = self.config.w13_k
        w13_n = 2 * self.intermediate
        fp8_w = max(padded_k, self.intermediate)
        out_elem_sz = 2 if output_dtype in (torch.bfloat16, torch.float16) else 4
        auto_mode = self._decode_mode(rows, self.hidden, topk)
        w13_mode = int(w13_mode_env) if w13_mode_env not in ("", "0") else auto_mode
        w2_mode = int(w2_mode_env) if w2_mode_env not in ("", "0") else auto_mode

        buf_s = _CompactArena.get_storage(
            device, "s", rows * 4 + 4096, align=1024 * 1024
        )
        buf_rs = _CompactArena.get_storage(
            device,
            "p1_rs",
            tile * self.hidden * out_elem_sz + 8192,
            align=1024 * 1024,
        )

        # Phase A: Expand packed FP8 input (skips ~87.5% non-local routes!)
        q, off_q = _CompactArena.view_at(
            buf_comb, comb_offset, (rows, w13_k), self.activation_dtype
        )
        scale, _ = _CompactArena.view_at(buf_s, 0, (rows,), torch.float32)
        moe_expand_input_fast(
            gathered_fp8.view(torch.int8),
            inverse.view(t_glob, topk),
            q.view(torch.int8),
            scale,
            int(self.hidden),
            int(self.hidden),
        )

        # Phase B: Compact W13 GEMM
        intermediate, _ = _CompactArena.view_at(
            buf_comb, off_q, (rows, w13_n), output_dtype
        )
        # Keep the arena offsets, activation and gather at padded capacity.
        gemm_rows = rows
        if trim_gemm:
            gemm_rows = replay_gemm_rows(
                rows,
                raw_sizes,
                topk,
                decode_limit=_V41_DECODE["max_rows"],
                exact_mode=exact_mode,
                xlayer_rs=want_xlayer_rs,
                w13_mode=w13_mode,
                w2_mode=w2_mode,
            )
        if gemm_rows < rows:
            q, scale = q[:gemm_rows], scale[:gemm_rows]
        self.gemm(
            weights,
            q,
            scale,
            "w13",
            layout,
            intermediate[:gemm_rows] if gemm_rows < rows else intermediate,
            mode=w13_mode,
        )
        del q, scale

        # Phase C: Compact SwiGLU + dynamic FP8 quant
        # Guarantee zero overlap with `intermediate` (which starts at off_q >= comb_offset + rows * w13_k).
        assert rows * fp8_w <= off_q
        q2, off_q2 = _CompactArena.view_at(
            buf_comb, 0, (rows, fp8_w), self.activation_dtype
        )
        s2, _ = _CompactArena.view_at(buf_s, 0, (rows,), torch.float32)
        if not use_devrows:
            swiglu_limit_dynamic_scaled_fp8_valid_persistent(
                intermediate,
                order[:rows],
                float(self.limit),
                fp8_output=q2,
                output_scales=s2,
            )
        else:
            swiglu_fp8_devrows(
                intermediate,
                order[:rows],
                total_rows_dev,
                q2,
                s2,
                float(self.limit),
            )
        del intermediate
        if q2.shape[-1] < padded_k:
            q2 = torch.nn.functional.pad(q2, (0, padded_k - q2.shape[-1]))
        # The first consumer of the shared output is in the W2/gather stage.
        if shared_ready is not None:
            compute_stream.wait_event(shared_ready)
        _mid_ev = getattr(self, "_diag_mid_ev", None)
        if _mid_ev is not None:
            _mid_ev.record(compute_stream)

        # Phase D: W2 + Gather overlapped with async collective
        topk_w_f32 = (
            topk_weights
            if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
            else topk_weights.float().contiguous()
        )
        active_n_strips = None
        if exact_mode == 2:
            active_n_strips = strips
        elif exact_mode == 3 and not (defer_h1_wait and want_xlayer_rs):
            rs_widths = resolve_replay_rs_widths(t_glob, out_elem_sz, self.hidden)
            if (
                len(rs_widths) == len(strips)
                and tuple(s[3] for s in strips) == rs_widths
            ):
                active_n_strips = strips
                logger.info_once(
                    "DP8_REPLAY_3STRIP_CONTIG_ACTIVE widths=%s t_glob=%d",
                    rs_widths,
                    t_glob,
                )
            elif (
                len(rs_widths) >= 2
                and weights.w2_weight is not None
                and weights.w2_weight_scale is not None
            ):
                w2_full = weights.w2_weight
                s2_full = weights.w2_weight_scale
                dyn_strips = []
                col_off = 0
                for width in rs_widths:
                    dyn_strips.append(
                        (
                            w2_full[:, :, col_off : col_off + width],
                            s2_full[:, :, col_off : col_off + width],
                            col_off,
                            width,
                        )
                    )
                    col_off += width
                active_n_strips = dyn_strips
        if active_n_strips is not None:
            c_off = off_q2
            comb_s = []
            rs_s = []
            r_off = 0
            for _, _, _, width in active_n_strips:
                c_i, c_off = _CompactArena.view_at(
                    buf_comb, c_off, (t_glob, width), output_dtype
                )
                rs_i, r_off = _CompactArena.view_at(
                    buf_rs, r_off, (tile, width), output_dtype
                )
                comb_s.append(c_i)
                rs_s.append(rs_i)
            if gemm_rows < rows:
                q2, s2 = q2[:gemm_rows], s2[:gemm_rows]
            for i, (w_s, s_s, off, width) in enumerate(active_n_strips):
                g2_i, _ = _CompactArena.view_at(
                    buf_comb, c_off, (rows, width), output_dtype
                )
                _w2_strip_gemm(
                    a=q2,
                    scale_a=s2,
                    weight=w_s,
                    scale_weight=s_s,
                    group_layout=layout,
                    output=g2_i[:gemm_rows] if gemm_rows < rows else g2_i,
                    backend="ixmm",
                    mode=w2_mode,
                )
                ops.moe_gather_output_reduce_sum(
                    g2_i,
                    topk_w_f32,
                    inverse,
                    output=comb_s[i],
                    extra_residual=None,
                    scaling_factor=self.output_scale,
                )
                if shared_out_pre is not None:
                    n_pre = shared_out_pre.shape[0]
                    comb_s[i][rank * tile : rank * tile + n_pre].add_(
                        shared_out_pre[:, off : off + width]
                    )
                ev_c[i].record(compute_stream)
                comm_stream.wait_event(ev_c[i])
                with torch.cuda.stream(comm_stream):
                    ixfd.reduce_scatter_tensor(
                        rs_s[i], comb_s[i], group=ixfd_group, async_op=True
                    )
                ev_rs[i].record(comm_stream)
            del q2, s2
            shared_out_tail = None
            if shared_fn is not None and shared_tail is not None:
                shared_out_tail = shared_fn(shared_tail)
            if deferred_cb is not None:
                deferred_cb()
            for i in range(len(active_n_strips)):
                compute_stream.wait_event(ev_rs[i])
            return rs_s, shared_out_tail
        if (
            exact_mode == 3
            and len(strips) in (2, 3)
            and t_glob * strips[0][3] * out_elem_sz >= 4_500_000
        ):
            # 2-chunk [2048, 3072] exact overlapped RS: both chunks are >= 4 MB
            # so NCCL stays in the exact same RS protocol as 1-shot RS (800/800
            # bit-exact), while hiding RS(2048) (40% of RS) behind W2(3072)
            # (60% of W2) with zero extra HBM!
            w0_s, s0_s, _, w0 = strips[0]
            if len(strips) == 2:
                w1_s, s1_s, _, w1 = strips[1]
                w2_s = s2_s = None
                w1a = w1
                w1b = 0
            else:
                w1_s, s1_s, _, w1a = strips[1]
                w2_s, s2_s, _, w1b = strips[2]
                w1 = w1a + w1b
            comb_0, c_off = _CompactArena.view_at(
                buf_comb, off_q2, (t_glob, w0), output_dtype
            )
            comb_1, c_off = _CompactArena.view_at(
                buf_comb, c_off, (t_glob, w1), output_dtype
            )
            rs_0, r_off = _CompactArena.view_at(buf_rs, 0, (tile, w0), output_dtype)
            rs_1, _ = _CompactArena.view_at(buf_rs, r_off, (tile, w1), output_dtype)
            # Chunk 0: W2(2048) -> gather -> pre-RS shared -> launch RS(2048)
            g2_0, _ = _CompactArena.view_at(buf_comb, c_off, (rows, w0), output_dtype)
            _w2_strip_gemm(
                a=q2,
                scale_a=s2,
                weight=w0_s,
                scale_weight=s0_s,
                group_layout=layout,
                output=g2_0,
                backend="ixmm",
                mode=w2_mode,
            )
            ops.moe_gather_output_reduce_sum(
                g2_0,
                topk_w_f32,
                inverse,
                output=comb_0,
                extra_residual=None,
                scaling_factor=self.output_scale,
            )
            if shared_out_pre is not None:
                n_pre = shared_out_pre.shape[0]
                comb_0[rank * tile : rank * tile + n_pre].add_(shared_out_pre[:, :w0])
            ev_c[0].record(compute_stream)
            comm_stream.wait_event(ev_c[0])
            with torch.cuda.stream(comm_stream):
                ixfd.reduce_scatter_tensor(
                    rs_0, comb_0, group=ixfd_group, async_op=True
                )
            ev_rs[0].record(comm_stream)

            # Chunk 1: W2(3072) in 1 GEMM + 1 contiguous gather if 2-strip or full W2 view exists,
            # else W2(1792) + W2(1280) overlapped with RS(2048) -> RS(3072).
            if len(strips) == 2:
                w1_merged, s1_merged = w1_s, s1_s
            elif (
                weights.w2_weight is not None
                and weights.w2_weight_scale is not None
                and w0 + w1 <= weights.w2_weight.shape[-1]
            ):
                w1_merged = weights.w2_weight[:, :, w0 : w0 + w1]
                s1_merged = weights.w2_weight_scale[:, :, w0 : w0 + w1]
            else:
                w1_merged = s1_merged = None
            if w1_merged is not None:
                g2_1, _ = _CompactArena.view_at(
                    buf_comb, c_off, (rows, w1), output_dtype
                )
                _w2_strip_gemm(
                    a=q2,
                    scale_a=s2,
                    weight=w1_merged,
                    scale_weight=s1_merged,
                    group_layout=layout,
                    output=g2_1,
                    backend="ixmm",
                    mode=w2_mode,
                )
                ops.moe_gather_output_reduce_sum(
                    g2_1,
                    topk_w_f32,
                    inverse,
                    output=comb_1,
                    extra_residual=None,
                    scaling_factor=self.output_scale,
                )
            else:
                for ws_k, ss_k, dst_off, wk in (
                    (w1_s, s1_s, 0, w1a),
                    (w2_s, s2_s, w1a, w1b),
                ):
                    g2_k, _ = _CompactArena.view_at(
                        buf_comb, c_off, (rows, wk), output_dtype
                    )
                    _w2_strip_gemm(
                        a=q2,
                        scale_a=s2,
                        weight=ws_k,
                        scale_weight=ss_k,
                        group_layout=layout,
                        output=g2_k,
                        backend="ixmm",
                        mode=w2_mode,
                    )
                    ops.moe_gather_output_reduce_sum(
                        g2_k,
                        topk_w_f32,
                        inverse,
                        output=comb_1[:, dst_off : dst_off + wk],
                        extra_residual=None,
                        scaling_factor=self.output_scale,
                    )
            del q2, s2
            if shared_out_pre is not None:
                n_pre = shared_out_pre.shape[0]
                comb_1[rank * tile : rank * tile + n_pre].add_(
                    shared_out_pre[:, w0 : w0 + w1]
                )

            min_local = min(raw_sizes) if raw_sizes else tile
            t0 = int(dp8_getenv("DP8_REPLAY_XLAYER_T0", "0"))
            if t0 <= 0:
                t0 = 128 if tile >= 384 else 96
            do_xlayer_rs = (
                defer_h1_wait
                and dp8_getenv("DP8_REPLAY_XLAYER_RS", "1") == "1"
                and min_local > t0
                and tile - t0 >= 96
                and 8 * t0 * w1 * out_elem_sz >= 4_500_000
                and 8 * (tile - t0) * w1 * out_elem_sz >= 4_500_000
            )
            if do_xlayer_rs:
                comb_1_3d = comb_1.view(8, tile, w1)
                c1_h0, c_h1_off = _CompactArena.view_at(
                    buf_comb, c_off, (8, t0, w1), output_dtype
                )
                c1_h0.copy_(comb_1_3d[:, :t0, :])
                rs1_h0, r1_h1_off = _CompactArena.view_at(
                    buf_rs, r_off, (t0, w1), output_dtype
                )
                rs1_h1, _ = _CompactArena.view_at(
                    buf_rs, r1_h1_off, (tile - t0, w1), output_dtype
                )
                ev_c[1].record(compute_stream)
                comm_stream.wait_event(ev_c[1])
                with torch.cuda.stream(comm_stream):
                    ixfd.reduce_scatter_tensor(
                        rs1_h0, c1_h0.view(8 * t0, w1), group=ixfd_group, async_op=True
                    )
                ev_rs[0].record(comm_stream)

                c1_h1, _ = _CompactArena.view_at(
                    buf_comb, c_h1_off, (8, tile - t0, w1), output_dtype
                )
                c1_h1.copy_(comb_1_3d[:, t0:, :])
                ev_c[2].record(compute_stream)
                comm_stream.wait_event(ev_c[2])
                with torch.cuda.stream(comm_stream):
                    ixfd.reduce_scatter_tensor(
                        rs1_h1,
                        c1_h1.view(8 * (tile - t0), w1),
                        group=ixfd_group,
                        async_op=True,
                    )
                ev_rs[1].record(comm_stream)

                shared_out_tail = None
                if shared_fn is not None and shared_tail is not None:
                    shared_out_tail = shared_fn(shared_tail)
                if deferred_cb is not None:
                    deferred_cb()

                compute_stream.wait_event(ev_rs[0])
                self._pending_xlayer_rs = (
                    t0,
                    [rs_0[:t0], rs1_h0],
                    [rs_0[t0:], rs1_h1],
                    (ev_rs[1],),
                )
                return [rs_0, rs_1], shared_out_tail

            ev_c[1].record(compute_stream)
            comm_stream.wait_event(ev_c[1])
            with torch.cuda.stream(comm_stream):
                ixfd.reduce_scatter_tensor(
                    rs_1, comb_1, group=ixfd_group, async_op=True
                )
            ev_rs[1].record(comm_stream)

            shared_out_tail = None
            if shared_fn is not None and shared_tail is not None:
                shared_out_tail = shared_fn(shared_tail)
            if deferred_cb is not None:
                deferred_cb()

            compute_stream.wait_event(ev_rs[0])
            compute_stream.wait_event(ev_rs[1])
            return [rs_0, rs_1], shared_out_tail
        if exact_mode in (1, 3):
            comb_full, c_off = _CompactArena.view_at(
                buf_comb, off_q2, (t_glob, self.hidden), output_dtype
            )
            use_full_w2_exact = (
                (dp8_getenv("DP8_REPLAY_FULL_W2", "0") == "1" or exact_mode == 3)
                and weights.w2_weight is not None
                and weights.w2_weight_scale is not None
            )
            if use_full_w2_exact:
                g2_full, _ = _CompactArena.view_at(
                    buf_comb, c_off, (rows, self.hidden), output_dtype
                )
                self.gemm(weights, q2, s2, "w2", layout, g2_full, mode=w2_mode)
                ops.moe_gather_output_reduce_sum(
                    g2_full,
                    topk_w_f32,
                    inverse,
                    output=comb_full,
                    extra_residual=None,
                    scaling_factor=self.output_scale,
                )
                del g2_full
            else:
                for w_s, s_s, off, width in strips:
                    g2_i, _ = _CompactArena.view_at(
                        buf_comb, c_off, (rows, width), output_dtype
                    )
                    _w2_strip_gemm(
                        a=q2,
                        scale_a=s2,
                        weight=w_s,
                        scale_weight=s_s,
                        group_layout=layout,
                        output=g2_i,
                        backend="ixmm",
                        mode=w2_mode,
                    )
                    ops.moe_gather_output_reduce_sum(
                        g2_i,
                        topk_w_f32,
                        inverse,
                        output=comb_full[:, off : off + width],
                        extra_residual=None,
                        scaling_factor=self.output_scale,
                    )
            del q2, s2
            if shared_out_pre is not None:
                n_pre = shared_out_pre.shape[0]
                comb_full[rank * tile : rank * tile + n_pre].add_(shared_out_pre)
            rs_full, _ = _CompactArena.view_at(
                buf_rs, 0, (tile, self.hidden), output_dtype
            )
            ev_c[0].record(compute_stream)
            comm_stream.wait_event(ev_c[0])
            with torch.cuda.stream(comm_stream):
                ixfd.reduce_scatter_tensor(
                    rs_full, comb_full, group=ixfd_group, async_op=True
                )
            ev_rs[0].record(comm_stream)

            shared_out_tail = None
            if shared_fn is not None and shared_tail is not None:
                shared_out_tail = shared_fn(shared_tail)
            if deferred_cb is not None:
                deferred_cb()

            compute_stream.wait_event(ev_rs[0])
            return [rs_full], shared_out_tail
        use_ce_rs2 = (
            ce_comm is not None
            and bool(getattr(ce_comm, "has_rs2", False))
            and dp8_getenv("DP8_REPLAY_CE_RS2", "0") == "1"
            and len(strips) == 3
            and tile * max(s[3] for s in strips) * out_elem_sz <= ce_comm.rs2_shard_cap
        )
        if use_ce_rs2:
            rs_s = []
            r_off = 0
            for _, _, _, width in strips:
                rs, r_off = _CompactArena.view_at(
                    buf_rs, r_off, (tile, width), output_dtype
                )
                rs_s.append(rs)

            # Widest-first (2048 -> 1792 -> 1280) so S1[0] overlaps W2[1],
            # and S2[0]+S1[1] overlap W2[2] with 0 SM contention!
            order_rs2 = list(range(len(strips)))
            h_s1 = [None] * len(strips)
            h_s2 = [None] * len(strips)
            for k, i in enumerate(order_rs2):
                w_s, s_s, _, width = strips[i]
                ce_comm.wait_rs2_slot_free(k, stream=compute_stream)
                v = ce_comm.rs2_input_view(k, (tile, width), output_dtype)
                g2_i, _ = _CompactArena.view_at(
                    buf_comb, off_q2, (rows, width), output_dtype
                )
                _w2_strip_gemm(
                    a=q2,
                    scale_a=s2,
                    weight=w_s,
                    scale_weight=s_s,
                    group_layout=layout,
                    output=g2_i,
                    backend="ixmm",
                    mode=w2_mode,
                )
                ops.moe_gather_output_reduce_sum(
                    g2_i,
                    topk_w_f32,
                    inverse,
                    output=v,
                    extra_residual=None,
                    scaling_factor=self.output_scale,
                )
                if k > 0:
                    prev_i = order_rs2[k - 1]
                    h_s2[prev_i] = ce_comm.run_rs2_mid_and_launch_stage2(
                        h_s1[prev_i], stream=compute_stream
                    )
                h_s1[i] = ce_comm.launch_rs2_stage1(
                    v, slot_idx=k, stream=compute_stream, input_is_staged=True
                )

            del q2, s2
            i0, i1, i2 = order_rs2[0], order_rs2[1], order_rs2[2]
            ce_comm.finish_rs2_stage2(h_s2[i0], rs_s[i0], stream=compute_stream)

            shared_out_tail = None
            if shared_fn is not None and shared_tail is not None:
                shared_out_tail = shared_fn(shared_tail)
            if deferred_cb is not None:
                deferred_cb()

            h_s2[i2] = ce_comm.run_rs2_mid_and_launch_stage2(
                h_s1[i2], stream=compute_stream
            )
            ce_comm.finish_rs2_stage2(h_s2[i1], rs_s[i1], stream=compute_stream)
            ce_comm.finish_rs2_stage2(h_s2[i2], rs_s[i2], stream=compute_stream)
            return rs_s, shared_out_tail

        use_full_w2 = (
            dp8_getenv("DP8_REPLAY_FULL_W2", "0") == "1"
            and weights.w2_weight is not None
            and weights.w2_weight_scale is not None
        )
        if use_full_w2:
            comb_full, c_off = _CompactArena.view_at(
                buf_comb, off_q2, (t_glob, self.hidden), output_dtype
            )
            rs_full, _ = _CompactArena.view_at(
                buf_rs, 0, (tile, self.hidden), output_dtype
            )
            g2_full, _ = _CompactArena.view_at(
                buf_comb, c_off, (rows, self.hidden), output_dtype
            )
            ops.group_gemm_fp4(
                a=q2,
                scale_a=s2,
                weight=weights.w2_weight,
                scale_weight=weights.w2_weight_scale,
                group_layout=layout,
                output=g2_full,
                backend="ixmm",
                mode=w2_mode,
            )
            ops.moe_gather_output_reduce_sum(
                g2_full,
                topk_w_f32,
                inverse,
                output=comb_full,
                extra_residual=None,
                scaling_factor=self.output_scale,
            )
            ev_c[0].record(compute_stream)
            comm_stream.wait_event(ev_c[0])
            with torch.cuda.stream(comm_stream):
                ixfd.reduce_scatter_tensor(
                    rs_full, comb_full, group=ixfd_group, async_op=True
                )
            ev_rs[0].record(comm_stream)
            del q2, s2, g2_full

            shared_out_tail = None
            if shared_fn is not None and shared_tail is not None:
                shared_out_tail = shared_fn(shared_tail)
            if deferred_cb is not None:
                deferred_cb()

            compute_stream.wait_event(ev_rs[0])
            return [rs_full], shared_out_tail

        comb_s = []
        rs_s = []
        c_off = off_q2
        r_off = 0
        for _, _, _, width in strips:
            cs, c_off = _CompactArena.view_at(
                buf_comb, c_off, (t_glob, width), output_dtype
            )
            rs, r_off = _CompactArena.view_at(
                buf_rs, r_off, (tile, width), output_dtype
            )
            comb_s.append(cs)
            rs_s.append(rs)

        order_h1 = sorted(range(len(strips)), key=lambda i: strips[i][3])
        for i in order_h1:
            w_s, s_s, _, width = strips[i]
            g2_i, _ = _CompactArena.view_at(
                buf_comb, c_off, (rows, width), output_dtype
            )
            _w2_strip_gemm(
                a=q2,
                scale_a=s2,
                weight=w_s,
                scale_weight=s_s,
                group_layout=layout,
                output=g2_i,
                backend="ixmm",
                mode=w2_mode,
            )
            ops.moe_gather_output_reduce_sum(
                g2_i,
                topk_w_f32,
                inverse,
                output=comb_s[i],
                extra_residual=None,
                scaling_factor=self.output_scale,
            )
            ev_c[i].record(compute_stream)
            comm_stream.wait_event(ev_c[i])
            with torch.cuda.stream(comm_stream):
                ixfd.reduce_scatter_tensor(
                    rs_s[i], comb_s[i], group=ixfd_group, async_op=True
                )
            ev_rs[i].record(comm_stream)

        del q2, s2

        shared_out_tail = None
        if shared_fn is not None and shared_tail is not None:
            shared_out_tail = shared_fn(shared_tail)
        if deferred_cb is not None:
            deferred_cb()

        for i in range(len(strips)):
            compute_stream.wait_event(ev_rs[i])

        return rs_s, shared_out_tail

    def run_standard(
        self,
        x,
        weights,
        topk_weights,
        topk_ids,
        expert_map,
        *,
        workspace,
        output=None,
        residual=None,
        w13_gemm_mode=None,
        quantized_input=None,
    ):
        # Internal compute tiles only: no change to model chunk, global routing,
        # all-gather/reduce-scatter order, or per-token top-k reduction.
        # Bound the fallback W2 workspace to 480 MiB for 5120-wide Top6.
        # Uneven DP tails can otherwise request nearly 1 GiB after the
        # compact arena and KV cache have already occupied device memory.
        # A 2048-token tile limits the largest FP4 fallback W2 workspace to 120 MiB.
        block_tokens = 2048 if _DP8_SMALL_FALLBACK else 8192
        if (
            dp8_getenv("DP8_PREFILL_PACKED", "0") != "1"
            or self.name != "ixmm_fp4fp8"
            or expert_map is None
            or x.shape[0] <= block_tokens
        ):
            return DP8MoEExtension._run_standard_block(
                self,
                x,
                weights,
                topk_weights,
                topk_ids,
                expert_map,
                workspace=workspace,
                output=output,
                residual=residual,
                w13_gemm_mode=w13_gemm_mode,
                quantized_input=quantized_input,
            )
        output_dtype = workspace.spec.buffers["gemm2"][1]
        if output is None:
            output = torch.empty(
                (x.shape[0], self.hidden), device=x.device, dtype=output_dtype
            )
        mode = self._decode_mode(topk_ids.numel(), self.hidden, topk_ids.shape[-1])
        if mode is None:
            mode = int(topk_ids.numel() <= 128)
        for begin in range(0, x.shape[0], block_tokens):
            end = min(begin + block_tokens, x.shape[0])
            quantized = None
            if quantized_input is not None:
                source, scale = quantized_input[:2]
                quantized = (
                    source[begin:end],
                    scale if type(scale) is int else scale[begin:end],
                    *quantized_input[2:],
                )
            scratch = self.workspace_spec(
                (end - begin) * topk_ids.shape[-1], output_dtype
            ).allocate(x.device)
            DP8MoEExtension._run_standard_block(
                self,
                x[begin:end],
                weights,
                topk_weights[begin:end],
                topk_ids[begin:end],
                expert_map,
                workspace=scratch,
                output=output[begin:end],
                residual=None if residual is None else residual[begin:end],
                w13_gemm_mode=w13_gemm_mode,
                quantized_input=quantized,
                fixed_gemm_mode=mode,
            )
            del scratch
        return output

    def _run_standard_block(
        self,
        x,
        weights,
        topk_weights,
        topk_ids,
        expert_map,
        *,
        workspace,
        output=None,
        residual=None,
        w13_gemm_mode=None,
        quantized_input=None,
        fixed_gemm_mode=None,
    ):
        if x.shape[0] == 0:
            return self.empty_standard_output(x, output, residual)
        layout = workspace.get("layout")
        routed_packed = (
            quantized_input is not None
            and len(quantized_input) == 3
            and quantized_input[2] == ROUTED_PACKED_TAG
        )
        if routed_packed:
            source, source_scale, _ = quantized_input
            q = workspace.get("input")
            scale = workspace.get("input_scale").reshape(-1)
            logger.info_once(
                "IxMMFP4FP8Backend: using 2-kernel moe_ep_unpack_index_expand_fp8"
            )
            topk_weights, inverse, order, layout, q, scale = (
                ops.moe_ep_unpack_index_expand_fp8(
                    source.view(torch.int8),
                    source_scale,
                    topk_ids.shape[-1],
                    0,
                    self.local_num_experts,
                    expert_map=expert_map,
                    group_layout=layout,
                    topk_weights_out=topk_weights,
                    q_out=q,
                    scale_out=scale,
                )
            )
        else:
            inverse, order, layout = ops.moe_compute_token_index_ep_group_layout(
                topk_ids,
                0,
                self.local_num_experts,
                expert_map=expert_map,
                group_layout=layout,
            )
            if quantized_input is None:
                q, scale = ops.moe_expand_input_dynamic_scaled_fp8(
                    x, order, topk_ids.shape[-1]
                )
            elif type(quantized_input[1]) is int or (
                quantized_input[0].is_contiguous()
                and quantized_input[1].is_contiguous()
            ):
                # The native byte copy visits only local routes, preserving either
                # the routed packet's inline scale or separate gathered FP8 scales.
                source, source_scale = quantized_input[0], quantized_input[1]
                packed = type(source_scale) is int
                q = workspace.get("input")
                scale = workspace.get("input_scale").reshape(-1)
                if (
                    packed
                    and (source_scale % 16) == 0
                    and (source.shape[1] % 16) == 0
                    and hasattr(ops, "moe_ep_expand_packed_fp8_persistent")
                ):
                    logger.info_once(
                        "IxMMFP4FP8Backend: using moe_ep_expand_packed_fp8_persistent"
                    )
                    ops.moe_ep_expand_packed_fp8_persistent(
                        source.view(torch.int8),
                        order,
                        layout,
                        q,
                        scale,
                        source_scale,
                        topk_ids.shape[-1],
                    )
                else:
                    ops.moe_expand_input_ep(
                        hidden_states=source.view(torch.int8),
                        src_to_expert_row=inverse,
                        expand_tokens=topk_ids.numel(),
                        topk=topk_ids.shape[-1],
                        output=q.view(torch.int8),
                        output_scale=scale,
                        input_scale=None if packed else source_scale,
                        packed_scale_offset=source_scale if packed else None,
                    )
            else:
                from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fp8_packed_dispatch import (
                    expand_prequantized_input,
                )

                q, scale = expand_prequantized_input(
                    quantized_input[0], quantized_input[1], order, topk_ids.shape[-1]
                )
        mode = self._decode_mode(topk_ids.numel(), self.hidden, topk_ids.shape[-1])
        if fixed_gemm_mode is not None:
            mode = fixed_gemm_mode
        intermediate = workspace.get("gemm1")
        self.gemm(
            weights,
            q,
            scale,
            "w13",
            layout,
            intermediate,
            mode=w13_gemm_mode if w13_gemm_mode is not None else mode,
        )
        del q, scale
        workspace.release("input", "input_scale")
        padded_k = DP8MoEExtension._w2_padded_k(weights)
        # Only clamped SwiGLU accepts a wider output and zeroes its tail.
        # SwiGLUStep and SwiGLU-OAI require the exact logical output width.
        fp8_output = None
        if (
            padded_k > self.intermediate
            and self.limit is not None
            and self.config.activation not in ("swiglustep", _SWIGLUOAI)
        ):
            fp8_output = torch.empty(
                (intermediate.shape[0], padded_k),
                dtype=self.activation_dtype,
                device=intermediate.device,
            )
        if (
            _DP8_VALID_ACTIVATION
            and self.limit is not None
            and self.config.activation not in ("swiglustep", _SWIGLUOAI)
        ):
            # The grouped W2 and gather below consume only valid layout rows.
            # The general activation API retains its zero-filled invalid rows.
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_fast_ops import (
                swiglu_limit_dynamic_scaled_fp8_valid_persistent,
            )

            q, scale = swiglu_limit_dynamic_scaled_fp8_valid_persistent(
                intermediate, order, float(self.limit), fp8_output=fp8_output
            )
        else:
            q, scale = self._activation_quant(intermediate, order, fp8_output)
        del intermediate
        workspace.release("gemm1")
        if q.shape[-1] < padded_k:
            q = torch.nn.functional.pad(q, (0, padded_k - q.shape[-1]))
        out = workspace.get("gemm2")
        self.gemm(weights, q, scale, "w2", layout, out, mode=mode)
        del q, scale
        workspace.release("input", "input_scale")
        return ops.moe_gather_output_reduce_sum(
            out,
            topk_weights.float().contiguous(),
            inverse,
            output=output,
            extra_residual=residual,
            scaling_factor=self.output_scale,
        )

    def run_batched(self, x, weights, scale, counts, *, output, workspace):
        experts = self.local_num_experts
        x = x.reshape(-1, x.shape[-1])
        capacity = x.shape[0] // experts
        counts = counts.to(device=x.device, dtype=torch.int32).reshape(-1).contiguous()
        if x.dtype != torch.float8_e4m3fn:
            quant = workspace.get("input")
            scales = workspace.get("input_scale")
            x, scale = ops.dynamic_scaled_fp8_quant(quant, x, scales)
        elif scale is None:
            raise ValueError("FP8 dispatched activations require scales")
        layout = ops.moe_make_padded_dense_tokens_per_experts_fp8(
            expert_num_tokens=counts,
            max_num_tokens_per_expert=capacity,
            group_layout=workspace.get("layout"),
        )
        intermediate = workspace.get("gemm1")
        self.gemm(weights, x, scale.reshape(-1), "w13", layout, intermediate)
        q, scale = ops.moe_group_gemv_swiglu_quant_fp8(
            input=intermediate,
            expert_num_tokens=counts,
            max_num_tokens_per_expert=capacity,
            act_type="swiglustep"
            if self.config.activation == "swiglustep"
            else "swiglu",
            limit=self.limit,
        )
        del intermediate
        workspace.release("gemm1")
        padded_k = DP8MoEExtension._w2_padded_k(weights)
        if q.shape[-1] != padded_k:
            q = torch.nn.functional.pad(q, (0, padded_k - q.shape[-1]))
        self.gemm(
            weights,
            q,
            scale.reshape(-1),
            "w2",
            layout,
            output.reshape(-1, output.shape[-1]),
        )
        return output


class IxMMMXFP4FP8Backend(IxMMFP4FP8Backend):
    """Reuse FP8 routing and clamped SwiGLU with original per-32 MX scales."""

    name = "ixmm_mxfp4fp8"
    priority = 11
    supported_layouts = {"ivcore30": ("mxfp4fp8",)}
    weight_specs = {
        "mxfp4fp8": MoEWeightSpec(
            name,
            "mxfp4fp8",
            torch.uint8,
            torch.uint8,
            scale_group_size=32,
            alignment=64,
        )
    }

    @staticmethod
    def _decode_mode(rows, hidden, top_k):
        # Use ixformer's automatic per-32 tile selection based on total rows.
        return None

    def gemm(self, weights, x, scale, prefix, layout, output=None, mode=None):
        return ops.group_gemm_mxfp4_fp8(
            x,
            scale,
            getattr(weights, prefix + "_weight"),
            getattr(weights, prefix + "_weight_scale"),
            layout,
            output,
            backend="ixmm",
            mode=mode,
        )


class DP8MoEExtension:
    """Delegate shared-backend calls to the DP8 prefill implementation."""

    gemm = IxMMFP4FP8Backend.gemm
    standard_layout_width = IxMMFP4FP8Backend.standard_layout_width
    _w2_padded_k = IxMMFP4FP8Backend._w2_padded_k
    _run_standard_block = IxMMFP4FP8Backend._run_standard_block
    run_standard = IxMMFP4FP8Backend.run_standard
    run_batched = IxMMFP4FP8Backend.run_batched
    run_compact_nsplit_rs = IxMMFP4FP8Backend.run_compact_nsplit_rs
    run_compact_replay = IxMMFP4FP8Backend.run_compact_replay
    run_t3_ce_2half_rs = IxMMFP4FP8Backend.run_t3_ce_2half_rs


class DP8MXMoEExtension(DP8MoEExtension):
    """Keep the MXFP4 GEMM implementation of the shared MXFP4 backend."""

    gemm = IxMMMXFP4FP8Backend.gemm
