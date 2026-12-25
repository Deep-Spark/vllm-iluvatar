# SPDX-License-Identifier: Apache-2.0
"""GLM interleaved rotary embeddings, native FP8 indexer, and absorbed sparse MLA."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
import vllm.envs as envs
from torch import nn
from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    eager_break_during_capture,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_dcp_group, get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
    triton_filter_and_convert_dcp_index,
)
from vllm.v1.attention.ops.pcp import (
    maybe_gather_indexer_k,
    maybe_gather_mla_latent_cache_inputs,
)
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_util.arch import is_ivcore30
from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
    _e8m0_to_fp32,
    lookup_activation_prequant,
    register_activation_prequant,
    row_parallel_fp8_block_scaled_fp32,
    unregister_activation_prequant,
    uses_fp8_activation_prequant,
)
from vllm_iluvatar.model_executor.layers.sparse_attn_indexer import IluSparseAttnIndexer
from vllm_iluvatar.models.glm_moe_dsa.attention import (
    _GLM_DSA_FP8_E4M3_MAX,
    _GLM_DSA_FP8_ROW_BYTES,
    IluGlmMoeDsaIndexerCache,
    _gather_and_cache_packed_fp8_kv,
    _resolve_glm_dsa_fp8_kv_scale,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
    IluFlashMLASparseBackend,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    get_max_prefill_buffer_size,
)

from .kernels import (
    build_mrope_cos_sin_table,
    correct_dcp_out_for_reduce_scatter,
    correct_dcp_out_inplace,
    merge_banks_with_lse,
    neutralize_empty_rows,
    triton_glm_mrope,
    triton_indexer_k_int8_insert,
)
from .layout import build_glm_mrope_axis_map

logger = init_logger(__name__)

# FP8 indexer K-cache: 128 e4m3 bytes + 4-byte fp32 ue8m0 scale per token.
_INDEXER_FP8_SCALE_BYTES = 4
_GLM_DSA_INT8_ROW_BYTES = 624
_GLM_DSA_INT8_STRIDE_ALIGN = 2496  # lcm(624, 64) for BLNHC + INT8 paged_mqa
# Match IluFp8BlockScaledMMKernel's TN_V2 GEMV cutoff so M <= 16 keeps GEMV.
_PREQUANT_MIN_M = 17


def resolve_glm_loop_indexer_kv_dtype() -> str:
    """Resolve GLM-Loop indexer KV cache dtype: explicit env, else fp8 on ivcore30."""
    if ilu_envs.is_set("VLLM_ILU_INDEXER_KV_DTYPE"):
        dtype = ilu_envs.VLLM_ILU_INDEXER_KV_DTYPE
    elif is_ivcore30():
        dtype = "fp8"
    else:
        dtype = "bf16"
    if dtype not in ("bf16", "fp8", "int8"):
        raise ValueError(
            f"GLM-Loop supports VLLM_ILU_INDEXER_KV_DTYPE in ('fp8', 'bf16', 'int8'), got {dtype!r}"
        )
    return dtype


def unquantized_linear(layer, x):
    if not isinstance(x, tuple) and x.device.type == "cpu":
        return F.linear(x, layer.weight, layer.bias)
    result = layer(x)
    return result[0] if layer.return_bias else result


class GlmLoopRMSNorm(RMSNorm):
    """RMSNorm using native Iluvatar C++ fused_add_rms_norm / ixf_ops.rms_norm.

    Subclassing ``RMSNorm`` bypasses ``@RMSNorm.register_oot`` (``IluRMSNorm``),
    so calling ``super().forward`` would fall back to 7-kernel PyTorch FP32
    ``forward_native`` (~630鈥?225ms on prefill and ~23鈥?9ms per decode step!).
    """

    def forward(self, x, residual=None):
        if x.device.type == "cpu":
            if residual is not None:
                x = residual + x
            normed = F.rms_norm(x, (x.shape[-1],), self.weight, self.variance_epsilon)
            return normed if residual is None else (normed, x)
        if residual is None:
            import ixformer.inference.functions as ixf_ops

            if x.is_contiguous():
                return ixf_ops.rms_norm(
                    x,
                    self.weight.data,
                    float(self.variance_epsilon),
                )
            if x.ndim == 2 and x.stride(-1) == 1:
                out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
                return ixf_ops.rms_norm(
                    x,
                    self.weight.data,
                    float(self.variance_epsilon),
                    output=out,
                )
            return ixf_ops.rms_norm(
                x.contiguous(),
                self.weight.data,
                float(self.variance_epsilon),
            )
        from vllm_iluvatar.model_executor.layers.layernorm import fused_add_rms_norm

        return fused_add_rms_norm(
            x, residual, self.weight.data, float(self.variance_epsilon)
        )


class GlmLoopRotaryEmbedding(nn.Module):
    def __init__(self, config, max_position: int):
        super().__init__()
        dim = config.qk_rope_head_dim
        parameters = config.rope_parameters
        axes = build_glm_mrope_axis_map(parameters["mrope_section"])
        self.register_buffer(
            "axes", torch.tensor(axes, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "columns", torch.arange(len(axes), dtype=torch.long), persistent=False
        )
        inv_freq = 1.0 / parameters["rope_theta"] ** (
            torch.arange(0, dim, 2, dtype=torch.float32) / dim
        )
        angles = torch.arange(max_position, dtype=torch.float32)[:, None] * inv_freq
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        self._arange_cache: torch.Tensor | None = None

    def get_token_pos(self, tokens: int, device: torch.device) -> torch.Tensor:
        buf = self._arange_cache
        if buf is None or buf.device != device or buf.numel() < tokens:
            cap = max(tokens, 16384)
            buf = torch.arange(cap, dtype=torch.int64, device=device)
            self._arange_cache = buf
        return buf[:tokens]

    def forward(
        self, positions: torch.Tensor, *, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        if positions.is_cuda and dtype is not None:
            return build_mrope_cos_sin_table(
                self.cos, self.sin, positions, self.axes, dtype
            )
        if positions.ndim == 2:
            positions = positions.index_select(0, self.axes).T
            return self.cos[positions, self.columns], self.sin[positions, self.columns]
        return self.cos.index_select(0, positions), self.sin.index_select(0, positions)


def apply_glm_mrope(x: torch.Tensor, rope):
    if isinstance(rope, torch.Tensor) and x.is_cuda:
        return triton_glm_mrope(x, rope, inplace=False)
    cos, sin = (value.to(x.dtype).unsqueeze(1) for value in rope)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack(
        (even * cos - odd * sin, odd * cos + even * sin), dim=-1
    ).flatten(-2)


def build_window_indices(positions: torch.Tensor, offsets: torch.Tensor):
    indices = positions[:, None] + offsets
    lengths = (positions + 1).clamp(min=0, max=offsets.numel())
    return indices.clamp(min=-1).int(), lengths.int()


def sequence_positions(
    md, tokens: int, arange_buf: torch.Tensor | None = None
) -> torch.Tensor:
    requests = md.req_id_per_token[:tokens]
    ends = md.query_start_loc[requests + 1]
    if (
        arange_buf is not None
        and arange_buf.numel() >= tokens
        and arange_buf.device == requests.device
    ):
        rows = arange_buf[:tokens].to(md.seq_lens.dtype)
    else:
        rows = torch.arange(tokens, dtype=md.seq_lens.dtype, device=requests.device)
    return md.seq_lens[requests] - ends + rows


def _attend_torch(q, kv, indices, lengths, scale, value_width):
    if kv.shape[0] == 0 or indices.shape[1] == 0:
        return (
            q.new_zeros((*q.shape[:2], value_width)),
            q.new_full((q.shape[1], q.shape[0]), -torch.inf, dtype=torch.float32),
        )
    selected = kv[indices.clamp_min(0).long()].float()
    scores = torch.einsum("thd,tkd->thk", q.float(), selected) * scale
    valid = torch.arange(indices.shape[-1], device=indices.device) < lengths[:, None]
    scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
    lse = torch.logsumexp(scores, dim=-1)
    # Use a finite normalization base on empty rows.
    normalizer = torch.where(lengths[:, None] > 0, lse, 0)
    probability = (scores - normalizer[..., None]).exp()
    output = torch.einsum("thk,tkd->thd", probability, selected[..., :value_width])
    return output.to(q.dtype), (lse.T * math.log2(math.e)).contiguous()


_IXATTN_MIN_DRIVER_FREE_BYTES = 512 * 1024 * 1024
_IXATTN_MAX_GRID_Q = 65535
_IXATTN_SPARSE_OK: bool | None = None
_IXATTN_EXTRA_POOL_OK: bool | None = None
_NATIVE_DSA_EXTRA_POOL_OK: bool | None = None
_NATIVE_DSA_UNION_G4_OK: bool | None = None


def _ixattn_sparse_available() -> bool:
    """True when ivcore30 ``ixattn`` sparse MLA backend is available."""
    global _IXATTN_SPARSE_OK
    if _IXATTN_SPARSE_OK is None:
        if not is_ivcore30():
            _IXATTN_SPARSE_OK = False
        else:
            try:
                from ixformer.inference.ixattn_backend import ixattn_available

                _IXATTN_SPARSE_OK = bool(ixattn_available())
            except Exception:
                _IXATTN_SPARSE_OK = False
    return _IXATTN_SPARSE_OK


def _native_dsa_sparse_extra_pool_supported() -> bool:
    """True when ``ixformer`` native ``dsa_flash_mla_sparse_fwd_diff_kv`` supports dual-KV-pool."""
    global _NATIVE_DSA_EXTRA_POOL_OK
    if _NATIVE_DSA_EXTRA_POOL_OK is None:
        try:
            import inspect

            import ixformer.inference.functions as ixf_ops

            params = inspect.signature(
                ixf_ops.dsa_flash_mla_sparse_fwd_diff_kv
            ).parameters
            _NATIVE_DSA_EXTRA_POOL_OK = "extra_kv" in params and "return_lse" in params
        except Exception:
            _NATIVE_DSA_EXTRA_POOL_OK = False
    return _NATIVE_DSA_EXTRA_POOL_OK


def _native_dsa_sparse_union_g4_supported() -> bool:
    """True when ``ixformer`` ``dsa_flash_mla_sparse_fwd_diff_kv`` supports ``union_group_size``."""
    global _NATIVE_DSA_UNION_G4_OK
    if _NATIVE_DSA_UNION_G4_OK is None:
        try:
            import inspect

            import ixformer.inference.functions as ixf_ops

            params = inspect.signature(
                ixf_ops.dsa_flash_mla_sparse_fwd_diff_kv
            ).parameters
            _NATIVE_DSA_UNION_G4_OK = "union_group_size" in params
        except Exception:
            _NATIVE_DSA_UNION_G4_OK = False
    return _NATIVE_DSA_UNION_G4_OK


def _ixattn_extra_pool_supported() -> bool:
    """True when ``ixformer`` exposes dual-KV-pool ``extra_kv`` via ``ixattn``."""
    global _IXATTN_EXTRA_POOL_OK
    if _IXATTN_EXTRA_POOL_OK is None:
        try:
            import inspect

            import ixformer.inference.functions as ixf_ops
            from ixformer.inference.ixattn_backend import (
                ixattn_sparse_extra_pool_available,
            )

            _IXATTN_EXTRA_POOL_OK = (
                bool(ixattn_sparse_extra_pool_available())
                and "extra_kv"
                in inspect.signature(ixf_ops.flash_mla_sparse_fwd).parameters
            )
        except Exception:
            _IXATTN_EXTRA_POOL_OK = False
    return _IXATTN_EXTRA_POOL_OK


def _can_use_fused_dual_ixattn(
    q: torch.Tensor,
    kv_a: torch.Tensor,
    kv_b: torch.Tensor,
    scale: float,
    *,
    q_scale: torch.Tensor | None = None,
    kv_scale_a: torch.Tensor | None = None,
    kv_scale_b: torch.Tensor | None = None,
) -> bool:
    """True when both banks can run in one fused ``ixformer`` dual-KV-pool pass."""
    if not ilu_envs.VLLM_ILU_GLM_LOOP_FUSED_SWA or not _ixattn_extra_pool_supported():
        return False
    if not (q.is_cuda and kv_a.is_cuda and kv_b.is_cuda):
        return False
    if q.ndim != 3 or kv_a.ndim != 2 or kv_b.ndim != 2:
        return False
    _, h_q, row = q.shape
    if not _ixattn_sparse_available():
        kv_ok = (
            kv_a.shape[1] == 576
            and kv_b.shape[1] == 576
            and kv_a.dtype == q.dtype
            and kv_b.dtype == q.dtype
        ) or (
            kv_a.shape[1] == _GLM_DSA_INT8_ROW_BYTES
            and kv_b.shape[1] == _GLM_DSA_INT8_ROW_BYTES
            and kv_a.dtype == torch.uint8
            and kv_b.dtype == torch.uint8
        )
        return (
            h_q >= 1
            and row == 576
            and q.dtype in (torch.bfloat16, torch.float16)
            and kv_ok
            and q_scale is None
            and kv_scale_a is None
            and kv_scale_b is None
        )
    if (
        h_q not in (16, 32, 64)
        or row not in (576, _GLM_DSA_FP8_ROW_BYTES)
        or kv_a.shape[0] < 1
        or kv_b.shape[0] < 1
        or kv_a.shape[1] != row
        or kv_b.shape[1] != row
    ):
        return False
    fixed_scale = 1.0 / 16.0
    if abs(float(scale) - fixed_scale) > 1e-6 * fixed_scale:
        return False
    if row == 576:
        return (
            q.dtype == torch.bfloat16
            and kv_a.dtype == torch.bfloat16
            and kv_b.dtype == torch.bfloat16
            and q_scale is None
            and kv_scale_a is None
            and kv_scale_b is None
        )
    return (
        q.dtype in (torch.uint8, torch.float8_e4m3fn)
        and kv_a.dtype == q.dtype
        and kv_b.dtype == q.dtype
        and q_scale is not None
        and kv_scale_a is not None
    )


def ensure_driver_free_vram(
    device: torch.device,
    min_free_bytes: int,
    *,
    min_cached_unused_bytes: int = 256 * 1024 * 1024,
) -> None:
    """Release unused PyTorch cached segments when raw driver VRAM is tight.

    CoreX UMD allocates per-CTA local/spill memory for kernels with non-zero
    local memory directly from driver VRAM (outside PyTorch caching allocator).
    If PyTorch caches multi-GB prefill segments leaving raw driver free VRAM
    below the kernel's slab size, ixLaunchKernel silently drops the launch
    without reporting an error.
    """
    if torch.cuda.is_current_stream_capturing():
        return
    free_b, _ = torch.cuda.mem_get_info(device)
    if free_b < min_free_bytes:
        cached_unused = torch.cuda.memory_reserved(
            device
        ) - torch.cuda.memory_allocated(device)
        if cached_unused >= min_cached_unused_bytes:
            torch.cuda.empty_cache()


_ensure_driver_free_vram = ensure_driver_free_vram


def _build_compact_int8_block_map(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    *,
    skip_zero_blocks: bool = False,
) -> tuple[int, torch.Tensor | None, torch.Tensor | None]:
    """Build deduplicated active physical block IDs and remapped compact block table.

    Deduplicating shared prefix blocks across concurrent requests avoids
    redundant ``glm_dsa_dequant_paged_int8`` work and bounds BF16 scratch VRAM.
    """
    num_reqs = int(block_table.shape[0])
    max_bpr = int(block_table.shape[1])
    if num_reqs == 0 or max_bpr == 0:
        return 0, None, None
    req_n_blks = ((seq_lens[:num_reqs] + block_size - 1) // block_size).clamp(
        min=0, max=max_bpr
    )
    counts = req_n_blks.tolist()
    total_raw = sum(counts)
    if total_raw <= 0:
        return 0, None, None
    device = block_table.device
    compact_bt = torch.zeros((num_reqs, max_bpr), dtype=torch.int32, device=device)

    if not skip_zero_blocks:
        if num_reqs == 1:
            nb = counts[0]
            block_ids = block_table[0, :nb].contiguous()
            compact_bt[0, :nb] = torch.arange(nb, dtype=torch.int32, device=device)
            return nb, block_ids, compact_bt
        parts = [block_table[r, :nb] for r, nb in enumerate(counts) if nb > 0]
        raw_blocks = torch.cat(parts, dim=0)
        uniq_blocks, inverse = torch.unique(raw_blocks, return_inverse=True)
        inv_i32 = inverse.to(torch.int32)
        off = 0
        for r, nb in enumerate(counts):
            if nb > 0:
                compact_bt[r, :nb] = inv_i32[off : off + nb]
                off += nb
        return int(uniq_blocks.numel()), uniq_blocks.contiguous(), compact_bt

    # SWA path: skip unallocated/evicted block-0 entries and deduplicate across reqs.
    parts = []
    nz_list: list[tuple[int, torch.Tensor, int]] = []
    for r, nb in enumerate(counts):
        if nb <= 0:
            continue
        bt_row = block_table[r, :nb]
        nz = torch.nonzero(bt_row > 0, as_tuple=False).squeeze(-1)
        cnt = int(nz.numel())
        if cnt > 0:
            parts.append(bt_row.index_select(0, nz))
            nz_list.append((r, nz, cnt))
    if not parts:
        return 0, None, compact_bt
    if len(parts) == 1:
        r, nz, cnt = nz_list[0]
        compact_bt[r, nz] = torch.arange(cnt, dtype=torch.int32, device=device)
        return cnt, parts[0].contiguous(), compact_bt
    raw_blocks = torch.cat(parts, dim=0)
    uniq_blocks, inverse = torch.unique(raw_blocks, return_inverse=True)
    inv_i32 = inverse.to(torch.int32)
    off = 0
    for r, nz, cnt in nz_list:
        compact_bt[r, nz] = inv_i32[off : off + cnt]
        off += cnt
    return int(uniq_blocks.numel()), uniq_blocks.contiguous(), compact_bt


_INT8_PREFILL_BF16_SCRATCH: dict[torch.device, torch.Tensor] = {}


def _get_int8_prefill_bf16_scratch(
    device: torch.device, total_rows: int
) -> torch.Tensor:
    buf = _INT8_PREFILL_BF16_SCRATCH.get(device)
    if buf is None or buf.shape[0] < total_rows:
        if buf is not None:
            _INT8_PREFILL_BF16_SCRATCH.pop(device, None)
            del buf
        cap = ((max(total_rows, 8192) + 4095) // 4096) * 4096
        buf = torch.empty((cap, 576), dtype=torch.bfloat16, device=device)
        _INT8_PREFILL_BF16_SCRATCH[device] = buf
    return buf[:total_rows]


def _get_int8_prefill_compact(
    md,
    device: torch.device,
    *,
    num_reqs: int | None = None,
    skip_zero_blocks: bool = False,
):
    """Collect deduplicated active physical block IDs and compact block table.

    Deduplicating across requests eliminates redundant INT8->BF16 dequantization
    of shared prefix blocks and keeps BF16 scratch bounded + L2-friendly.
    """
    cache_key = (
        "_ilu_int8_prefill_compact_swa"
        if skip_zero_blocks
        else "_ilu_int8_prefill_compact"
    )
    cached = getattr(md, cache_key, None)
    if cached is not None:
        return cached

    bs = int(md.block_size)
    n_reqs = int(md.block_table.shape[0]) if num_reqs is None else int(num_reqs)
    max_bpr = int(md.block_table.shape[1])
    req_n_blks = ((md.seq_lens[:n_reqs] + bs - 1) // bs).clamp(min=0, max=max_bpr)
    counts = req_n_blks.tolist()

    if n_reqs == 1 and not skip_zero_blocks:
        nb = counts[0] if counts else 0
        if nb <= 0:
            cached = (0, None, None)
        else:
            block_ids = md.block_table[0, :nb].contiguous()
            compact_bt = torch.zeros((1, max_bpr), dtype=torch.int32, device=device)
            compact_bt[0, :nb] = torch.arange(nb, dtype=torch.int32, device=device)
            cached = (nb, block_ids, compact_bt)
        setattr(md, cache_key, cached)
        return cached

    parts: list[torch.Tensor] = []
    req_positions: list[tuple[int, torch.Tensor | int]] = []
    for r, nb in enumerate(counts):
        if nb <= 0:
            continue
        bt_row = md.block_table[r, :nb]
        if skip_zero_blocks:
            nz = torch.nonzero(bt_row > 0, as_tuple=False).squeeze(-1)
            if nz.numel() > 0:
                parts.append(bt_row.index_select(0, nz))
                req_positions.append((r, nz))
        else:
            parts.append(bt_row)
            req_positions.append((r, nb))

    if not parts:
        cached = (0, None, None)
        setattr(md, cache_key, cached)
        return cached

    compact_bt = torch.zeros((n_reqs, max_bpr), dtype=torch.int32, device=device)
    if len(parts) == 1:
        raw_ids = parts[0].contiguous()
        unique_ids = raw_ids
        inverse = torch.arange(raw_ids.numel(), dtype=torch.int32, device=device)
    else:
        raw_ids = torch.cat(parts, dim=0)
        unique_ids, inv = torch.unique(raw_ids, sorted=False, return_inverse=True)
        unique_ids = unique_ids.contiguous()
        inverse = inv.to(torch.int32)

    off = 0
    for r, pos in req_positions:
        if isinstance(pos, int):
            compact_bt[r, :pos] = inverse[off : off + pos]
            off += pos
        else:
            cnt = int(pos.numel())
            compact_bt[r, pos] = inverse[off : off + cnt]
            off += cnt

    cached = (int(unique_ids.numel()), unique_ids, compact_bt)
    setattr(md, cache_key, cached)
    return cached


def _get_int8_prefill_indices(
    source_md,
    compact_bt: torch.Tensor,
    topk_buf: torch.Tensor,
    tokens: int,
    bs: int,
    step: GlmLoopAttentionStep | None,
    *,
    need_all_full: bool = False,
):
    """Convert and cache compact-domain top-k indices per indexer anchor in step."""
    cache = step.int8_prefill_indices if step is not None else None
    offset = step.topk_offset if step is not None else 0
    buf_ver = step.topk_version(topk_buf) if step is not None else 0
    key = (id(source_md), id(topk_buf), buf_ver, offset, tokens)
    entry = cache.get(key) if cache is not None else None
    if entry is None:
        req_ids = source_md.req_id_per_token[:tokens]
        raw_idx = topk_buf[offset : offset + tokens]
        width = int(raw_idx.shape[1])
        indices, lengths = triton_convert_req_index_to_global_index(
            req_ids,
            compact_bt,
            raw_idx,
            BLOCK_SIZE=bs,
            BLOCK_STRIDE_ROWS=bs,
            NUM_TOPK_TOKENS=width,
            BLOCK_N=math.gcd(128, width),
            return_valid_counts=True,
        )
        all_full = bool(int(lengths.min().item()) >= width) if need_all_full else None
        entry = (indices, lengths, all_full)
        if cache is not None:
            cache[key] = entry
        return entry
    indices, lengths, all_full = entry
    if need_all_full and all_full is None:
        width = int(topk_buf.shape[1])
        all_full = bool(int(lengths.min().item()) >= width)
        entry = (indices, lengths, all_full)
        if cache is not None:
            cache[key] = entry
    return entry


def _run_ixattn_sparse(
    q: torch.Tensor,
    kv_rows: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor | None,
    scale: float,
    *,
    return_lse: bool,
    q_scale: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
    extra_kv_rows: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_lengths: torch.Tensor | None = None,
    extra_kv_scale: torch.Tensor | None = None,
    union_group_size: int = 1,
):
    s_q = q.shape[0]
    kv_3d = kv_rows.unsqueeze(1)
    extra_kv_3d = extra_kv_rows.unsqueeze(1) if extra_kv_rows is not None else None

    if not _ixattn_sparse_available():
        import ixformer.inference.functions as ixf_ops

        if (
            q.dtype in (torch.uint8, torch.float8_e4m3fn)
            or q.shape[-1] == _GLM_DSA_FP8_ROW_BYTES
            or q_scale is not None
            or kv_scale is not None
            or extra_kv_scale is not None
        ):
            raise NotImplementedError(
                "GLM-Loop 640B packed FP8 KV cache requires ivcore30 ixattn; "
                "use BF16 KV cache (--kv-cache-dtype auto) on ivcore11."
            )
        if (
            not return_lse
            and extra_kv_3d is None
            and kv_3d.dtype != torch.uint8
            and s_q >= 64
            and q.shape[1] >= 8
            and hasattr(ixf_ops, "sparse_flash_attn")
        ):
            indices_3d = indices.unsqueeze(1) if indices.dim() == 2 else indices
            return ixf_ops.sparse_flash_attn(
                q,
                kv_3d,
                indices_3d,
                float(scale),
                v_head_dim=512,
                topk_length=lengths,
            )
        extra_union = (
            {"union_group_size": union_group_size}
            if union_group_size > 1 and _native_dsa_sparse_union_g4_supported()
            else {}
        )
        return ixf_ops.dsa_flash_mla_sparse_fwd_diff_kv(
            q,
            kv_3d,
            indices,
            float(scale),
            d_v=512,
            topk_length=lengths,
            return_lse=return_lse,
            extra_kv=extra_kv_3d,
            extra_indices=extra_indices,
            extra_topk_length=extra_lengths,
            **extra_union,
        )

    import ixformer.inference.functions as ixf_ops

    if q.is_cuda and s_q >= 2048:
        ensure_driver_free_vram(q.device, _IXATTN_MIN_DRIVER_FREE_BYTES)

    max_q_chunk = ilu_envs.VLLM_ILU_IXATTN_MAX_Q_CHUNK
    chunk = (
        min(max_q_chunk, _IXATTN_MAX_GRID_Q) if max_q_chunk > 0 else _IXATTN_MAX_GRID_Q
    )
    extra_kwargs = (
        {
            "extra_kv": extra_kv_3d,
            "extra_indices": extra_indices,
            "extra_topk_length": extra_lengths,
            "extra_kv_scale": extra_kv_scale,
        }
        if extra_kv_3d is not None
        else {}
    )
    if not (q.is_cuda and s_q > chunk):
        return ixf_ops.flash_mla_sparse_fwd(
            q,
            kv_3d,
            indices,
            scale,
            backend="ixattn",
            kpool=1,
            return_lse=return_lse,
            topk_length=lengths,
            q_scale=q_scale,
            kv_scale=kv_scale,
            **extra_kwargs,
        )

    # Chunk along query rows (bit-exact, row-independent) so sparseMla's
    # CoreX UMD per-CTA local-memory slab stays <= 32 MiB instead of 128+ MiB.
    is_fp8 = (
        q.dtype in (torch.uint8, torch.float8_e4m3fn)
        or q.shape[-1] == _GLM_DSA_FP8_ROW_BYTES
    )
    out_dtype = torch.bfloat16 if is_fp8 else q.dtype
    out = torch.empty((s_q, q.shape[1], 512), device=q.device, dtype=out_dtype)
    lse_chunks = [] if return_lse else None
    for start in range(0, s_q, chunk):
        end = min(start + chunk, s_q)
        chunk_extra = (
            {
                "extra_kv": extra_kv_3d,
                "extra_indices": extra_indices[start:end],
                "extra_topk_length": (
                    extra_lengths[start:end] if extra_lengths is not None else None
                ),
                "extra_kv_scale": extra_kv_scale,
            }
            if extra_kv_3d is not None
            else {}
        )
        ret = ixf_ops.flash_mla_sparse_fwd(
            q[start:end],
            kv_3d,
            indices[start:end],
            scale,
            backend="ixattn",
            kpool=1,
            return_lse=return_lse,
            topk_length=lengths[start:end] if lengths is not None else None,
            output=out[start:end],
            q_scale=q_scale[start:end] if q_scale is not None else None,
            kv_scale=kv_scale,
            **chunk_extra,
        )
        if return_lse:
            lse_chunks.append(ret[1])
    if return_lse:
        return out, torch.cat(lse_chunks, dim=1)
    return out


def _attend_ixattn(
    q,
    kv_rows,
    indices,
    lengths,
    scale,
    *,
    return_lse,
    q_scale=None,
    kv_scale=None,
    union_group_size: int = 1,
):
    return _run_ixattn_sparse(
        q,
        kv_rows,
        indices,
        lengths,
        scale,
        return_lse=return_lse,
        q_scale=q_scale,
        kv_scale=kv_scale,
        union_group_size=union_group_size,
    )


def _attend_ixattn_dual(
    q: torch.Tensor,
    kv_rows_a: torch.Tensor,
    indices_a: torch.Tensor,
    lengths_a: torch.Tensor | None,
    kv_rows_b: torch.Tensor,
    indices_b: torch.Tensor,
    lengths_b: torch.Tensor | None,
    scale: float,
    *,
    return_lse: bool = False,
    q_scale: torch.Tensor | None = None,
    kv_scale_a: torch.Tensor | None = None,
    kv_scale_b: torch.Tensor | None = None,
    union_group_size: int = 1,
):
    """Fused dual-KV-pool sparse MLA via ``ixformer`` ``flash_mla_sparse_fwd_ixattn``."""
    return _run_ixattn_sparse(
        q,
        kv_rows_a,
        indices_a,
        lengths_a,
        scale,
        return_lse=return_lse,
        q_scale=q_scale,
        kv_scale=kv_scale_a,
        extra_kv_rows=kv_rows_b,
        extra_indices=indices_b,
        extra_lengths=lengths_b,
        extra_kv_scale=kv_scale_b,
        union_group_size=union_group_size,
    )


def _maybe_neutralize_empty_rows(
    out: torch.Tensor, lse: torch.Tensor, lengths: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Skip redundant empty-row neutralization on ivcore11 native DSA kernels.

    ``ixformer`` ``dsa_flash_mla_sparse_fwd_diff_kv`` (MH Split-K, small-K SWA-128,
    TC, Union-G4/G6) guarantees exact ``out=0`` and ``lse=-inf`` whenever
    ``topk_length[t] <= 0`` (with ``attn_sink=None``). Keeping the Triton kernel
    only for the ivcore30 ``ixattn`` backend avoids 139 redundant launches/step.
    """
    if not _ixattn_sparse_available():
        return out, lse
    return neutralize_empty_rows(out, lse, lengths)


def merge_banks(out_a, lse_a, out_b, lse_b, *, inplace: bool = False):
    if out_a.is_cuda:
        out_merged, _ = merge_banks_with_lse(
            out_a, lse_a, out_b, lse_b, inplace=inplace, need_lse=False
        )
        return out_merged

    maximum = torch.maximum(lse_a, lse_b)
    base = maximum.masked_fill(maximum == -torch.inf, 0)
    a = (lse_a - base).exp2().T.unsqueeze(-1)
    b = (lse_b - base).exp2().T.unsqueeze(-1)
    denom = (a + b).clamp_min(torch.finfo(torch.float32).tiny)
    return ((out_a.float() * a + out_b.float() * b) / denom).to(out_a.dtype)


def _padded_head_count(heads: int) -> int:
    if heads in (16, 32, 64):
        return heads
    return next(size for size in (16, 32, 64) if size >= heads)


def _pad_query_heads(q):
    heads = q.size(1)
    target = _padded_head_count(heads)
    if target == heads:
        return q
    return F.pad(q, (0, 0, 0, target - heads))


class GlmLoopIndexedMLABackend(IluFlashMLASparseBackend):
    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @classmethod
    def supports_dcp(cls) -> bool:
        return True


def _indexer_reference_basis(rotated, remainder):
    # The reference lays out the even and odd rotary channels in separate
    # halves before rounding the orthonormal basis transform back to BF16.
    x = torch.cat((rotated[..., ::2], rotated[..., 1::2], remainder), dim=-1)
    width = x.size(-1)
    values = x.float()
    stride = 1
    while stride < width:
        left, right = values.reshape(*x.shape[:-1], -1, 2, stride).unbind(-2)
        values = torch.stack((left + right, left - right), dim=-2).reshape_as(x)
        stride *= 2
    return (values * width**-0.5).to(x.dtype)


class GlmLoopIndexerCache(IluGlmMoeDsaIndexerCache):
    """GLM-Loop indexer K-cache with DCP sharding (132B FP8 or 256B BF16)."""

    def get_kv_cache_spec(self, vllm_config):
        # FP8 grouped indexer cache [blocks, 64, 132] uint8 indexes blocks via
        # stride(0) directly and never calls flat_kv_row_view, so it requires
        # zero BLNHC row-stride alignment padding.
        align = (
            None if self.dtype == torch.uint8 else self.head_dim * self.dtype.itemsize
        )
        use_swa_cache = bool(
            getattr(vllm_config.model_config.hf_text_config, "loop_kv_cache_swa", False)
        )
        dcp_sharded = (
            vllm_config.parallel_config.decode_context_parallel_size > 1
            or use_swa_cache
        )
        return MLAAttentionSpec(
            block_size=self.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.head_dim,
            dtype=self.dtype,
            dcp_sharded=dcp_sharded,
            block_stride_alignment=align,
        )


def _swap_halves_rows_inplace(tensor: torch.Tensor, *, group_rows: int) -> None:
    """Swap [0:half] <-> [half:group_rows] along dim 0 within each group."""
    half = group_rows // 2
    assert tensor.shape[0] % group_rows == 0
    view = tensor.view(-1, 2, half, *tensor.shape[1:])
    swapped = torch.cat((view[:, 1], view[:, 0]), dim=1).reshape_as(tensor).contiguous()
    tensor.copy_(swapped)


class GlmLoopIndexer(nn.Module):
    def __init__(self, vllm_config, config, buffer, prefix, *, quant_prefix=None):
        super().__init__()
        self.width = config.index_head_dim
        self.heads = config.index_n_heads
        self.rope_dim = config.qk_rope_head_dim
        self.topk = config.index_topk
        self.topk_indices = buffer
        self.softmax_scale = self.width**-0.5
        self.head_scale = self.heads**-0.5
        qprefix = quant_prefix or prefix
        quant_config = vllm_config.quant_config
        self.wq_b = ReplicatedLinear(
            config.q_lora_rank,
            self.width * self.heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{qprefix}.wq_b",
        )
        self.wk = ReplicatedLinear(
            config.hidden_size,
            self.width,
            bias=False,
            quant_config=quant_config,
            prefix=f"{qprefix}.wk",
        )
        self.weights_proj = ReplicatedLinear(
            config.hidden_size,
            self.heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{qprefix}.weights_proj",
        )
        self.k_norm = nn.LayerNorm(self.width, eps=1e-6)

        self.indexer_kv_dtype = resolve_glm_loop_indexer_kv_dtype()
        self.use_fp8_indexer = (
            self.indexer_kv_dtype == "fp8" and self.width == 128 and self.rope_dim == 64
        )
        self.use_int8_indexer = (
            self.indexer_kv_dtype == "int8"
            and self.width == 128
            and self.rope_dim == 64
        )
        if self.use_fp8_indexer:
            k_cache_dim = self.width + _INDEXER_FP8_SCALE_BYTES
            k_cache_dtype = torch.uint8
            scale_fmt = "ue8m0"
        elif self.use_int8_indexer:
            k_cache_dim = self.width + _INDEXER_FP8_SCALE_BYTES
            k_cache_dtype = torch.uint8
            scale_fmt = "None"
        else:
            k_cache_dim = self.width
            k_cache_dtype = torch.bfloat16
            scale_fmt = "None"

        self.k_cache = GlmLoopIndexerCache(
            k_cache_dim, k_cache_dtype, f"{prefix}.k_cache", vllm_config.cache_config
        )
        self.indexer_op = IluSparseAttnIndexer(
            self.k_cache,
            128,
            scale_fmt,
            self.topk,
            self.width,
            vllm_config.model_config.max_model_len,
            get_max_prefill_buffer_size(vllm_config),
            buffer,
        )
        self._swapped_params: set[str] = set()
        self._indexer_weights_prepared = False
        self._k_norm_w_fp32: torch.Tensor | None = None
        self._k_norm_b_fp32: torch.Tensor | None = None
        self._k_norm_w_bf16: torch.Tensor | None = None
        self._k_norm_b_bf16: torch.Tensor | None = None
        self._wk_wp_weight: torch.Tensor | None = None

    @property
    def _tail_rope_swapped(self) -> bool:
        required = {"wq_b.weight", "wk.weight", "k_norm.weight"}
        if self.k_norm.bias is not None:
            required.add("k_norm.bias")
        return required.issubset(self._swapped_params)

    def invalidate_weight_caches(self, loaded_suffixes: set[str]) -> None:
        """Reset per-parameter swap flags and derived caches for reloaded indexer params."""
        self._swapped_params.difference_update(loaded_suffixes)
        if any(s.startswith("wq_b.") for s in loaded_suffixes):
            self._indexer_weights_prepared = False
        if any(s.startswith("wk.") for s in loaded_suffixes):
            self._wk_wp_weight = None
            self._indexer_weights_prepared = False
        if any(s.startswith("k_norm.") for s in loaded_suffixes):
            self._k_norm_w_fp32 = None
            self._k_norm_b_fp32 = None
            self._k_norm_w_bf16 = None
            self._k_norm_b_bf16 = None
            self._indexer_weights_prepared = False
        if any(s.startswith("weights_proj.") for s in loaded_suffixes):
            self._wk_wp_weight = None
            self._indexer_weights_prepared = False

    def prepare_indexer_weights(self) -> None:
        """Permute [0:64] <-> [64:128] once at load time to unlock tail-RoPE FP8 kernels.

        The indexer dot product ``q_h * k`` and LayerNorm + ue8m0 FP8 quant are
        strictly invariant under a shared channel permutation on Q, K, and
        k_norm. Moving GLM-5.4's leading 64 RoPE channels to the tail 64 lets
        all CUDA layers use ``fused_indexer_q_rope_quant`` and
        ``hy4_indexer_k_norm_rope_fp8_insert`` with zero runtime transpose.
        """
        if self._indexer_weights_prepared:
            return
        if not self.use_fp8_indexer or not self.k_norm.weight.is_cuda:
            return
        if self.width != 128 or self.rope_dim != 64:
            return
        projs = (("wq_b", self.wq_b), ("wk", self.wk))
        for name, proj in projs:
            needs_check = f"{name}.weight" not in self._swapped_params or any(
                getattr(proj, attr, None) is not None
                and f"{name}.{attr}" not in self._swapped_params
                for attr in ("weight_scale_inv", "weight_scale")
            )
            if not needs_check:
                continue
            w = getattr(proj, "weight", None)
            if w is None or not w.is_floating_point():
                raise NotImplementedError(
                    "GlmLoopIndexer FP8 tail-RoPE requires floating-point/FP8 weights "
                    f"(got {getattr(w, 'dtype', None)})"
                )
            for scale_attr in ("weight_scale_inv", "weight_scale"):
                s = getattr(proj, scale_attr, None)
                if s is not None and s.dim() == 2:
                    n_blocks = (
                        s.shape[1]
                        if getattr(proj, "_ilu_block_scale_kn_transposed", False)
                        else s.shape[0]
                    )
                    if n_blocks != math.ceil(w.shape[0] / self.width):
                        raise ValueError(
                            "GlmLoopIndexer tail-RoPE swap requires 128-row block scales "
                            f"for weight {tuple(w.shape)}, got scale {tuple(s.shape)}"
                        )

        with torch.no_grad():
            for name, proj in projs:
                w_key = f"{name}.weight"
                if w_key not in self._swapped_params:
                    _swap_halves_rows_inplace(proj.weight.data, group_rows=self.width)
                    self._swapped_params.add(w_key)
                for scale_attr in ("weight_scale_inv", "weight_scale"):
                    s_key = f"{name}.{scale_attr}"
                    s = getattr(proj, scale_attr, None)
                    if (
                        s is not None
                        and s.dim() == 1
                        and s.shape[0] == proj.weight.shape[0]
                        and s_key not in self._swapped_params
                    ):
                        _swap_halves_rows_inplace(s.data, group_rows=self.width)
                        self._swapped_params.add(s_key)
                    # Note: 2D [N/128, K/128] block scales span the full 128-dim
                    # head and are already invariant under the [0:64]<->[64:128] swap.
            if "k_norm.weight" not in self._swapped_params:
                _swap_halves_rows_inplace(
                    self.k_norm.weight.data, group_rows=self.width
                )
                self._swapped_params.add("k_norm.weight")
            if (
                self.k_norm.bias is not None
                and "k_norm.bias" not in self._swapped_params
            ):
                _swap_halves_rows_inplace(self.k_norm.bias.data, group_rows=self.width)
                self._swapped_params.add("k_norm.bias")

        self._k_norm_w_fp32 = self.k_norm.weight.detach().float().contiguous()
        self._k_norm_b_fp32 = self.k_norm.bias.detach().float().contiguous()
        self._k_norm_w_bf16 = (
            self.k_norm.weight.detach().to(torch.bfloat16).contiguous()
        )
        self._k_norm_b_bf16 = self.k_norm.bias.detach().to(torch.bfloat16).contiguous()

        # Fuse wk (128) + weights_proj (64) into one BF16 [192, K] GEMM so
        # ixmm gemm_f16 (PR #311) computes both in a single call (~11.7us)
        # without re-quantizing hidden for FP8 wk. Skip in native 2D block-FP8
        # accuracy verifier mode.
        self._wk_wp_weight = None
        self._swapped_params: set[str] = set()
        self._indexer_weights_prepared = False
        if (
            ilu_envs.VLLM_ILU_FUSE_INDEXER_WK_WP
            and not ilu_envs.VLLM_ILU_FP8_BLOCK_SCALED_NATIVE
            and getattr(self.wk, "bias", None) is None
            and getattr(self.weights_proj, "bias", None) is None
            and self.weights_proj.weight.dtype == torch.bfloat16
            and self.weights_proj.weight.is_cuda
        ):
            wk_w = self.wk.weight.data
            wk_bf16 = None
            if wk_w.dtype == torch.bfloat16:
                wk_bf16 = wk_w
            elif wk_w.dtype == _FP8_DTYPE:
                wk_s = getattr(self.wk, "weight_scale_inv", None)
                if wk_s is None:
                    wk_s = getattr(self.wk, "weight_scale", None)
                if (
                    wk_s is not None
                    and wk_s.dim() == 1
                    and int(wk_s.shape[0]) == int(wk_w.shape[0])
                ):
                    wk_bf16 = (wk_w.float() * wk_s.data.float().unsqueeze(1)).to(
                        torch.bfloat16
                    )
            if (
                wk_bf16 is not None
                and int(wk_bf16.shape[0]) == self.width
                and int(self.weights_proj.weight.shape[0]) == self.heads
                and int(wk_bf16.shape[1]) == int(self.weights_proj.weight.shape[1])
            ):
                self._wk_wp_weight = torch.cat(
                    (wk_bf16, self.weights_proj.weight.data), dim=0
                ).contiguous()

        self._indexer_weights_prepared = True

    def _forward_cuda_fp8(
        self, hidden: torch.Tensor, qr: torch.Tensor, step: GlmLoopAttentionStep
    ) -> None:
        import ixformer.inference.functions as ixf_ops

        if not self._tail_rope_swapped:
            self.prepare_indexer_weights()

        q = unquantized_linear(self.wq_b, qr).view(-1, self.heads, self.width)
        if (
            self._wk_wp_weight is not None
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
        ):
            wk_wp = ixf_ops.linear(hidden, self._wk_wp_weight)
            k, weights_raw = wk_wp.split((self.width, self.heads), dim=-1)
        else:
            k = unquantized_linear(self.wk, hidden)
            weights_raw = ixf_ops.linear(hidden, self.weights_proj.weight)

        cos_sin = step.cos_sin_fp32 if step.cos_sin_fp32 is not None else step.cos_sin
        token_pos = step.token_pos
        assert cos_sin is not None and token_pos is not None

        q_fp8, weights = ixf_ops.fused_indexer_q_rope_quant(
            q,
            token_pos,
            cos_sin,
            weights_raw,
            self.softmax_scale,
            self.head_scale,
            self.rope_dim,
        )

        metadata = get_forward_context().attn_metadata
        md = metadata.get(self.k_cache.prefix) if isinstance(metadata, dict) else None
        if md is None or self.k_cache.kv_cache.numel() == 0:
            return

        slots = md.slot_mapping.flatten()
        use_pcp = md.pcp_world_size > 1
        replicated_slots = use_pcp and slots.numel() <= k.shape[0]
        if not use_pcp or replicated_slots:
            n = min(slots.numel(), k.shape[0], token_pos.numel())
            if n > 0:
                ixf_ops.hy4_indexer_k_norm_rope_fp8_insert(
                    k[:n],
                    self._k_norm_w_fp32,
                    self._k_norm_b_fp32,
                    token_pos[:n],
                    cos_sin,
                    self.k_cache.kv_cache,
                    slots[:n].to(torch.int64)
                    if slots.dtype != torch.int64
                    else slots[:n],
                    float(self.k_norm.eps),
                )
        else:
            # PCP > 1 prefill/mixed: norm + tail-RoPE locally, gather across PCP,
            # then scatter-quantize into grouped 132B FP8 K-cache.
            local_n = slots.numel() // md.pcp_world_size
            k_loc = ixf_ops.layer_norm(
                k[:local_n],
                [self.width],
                self._k_norm_w_bf16,
                self._k_norm_b_bf16,
                float(self.k_norm.eps),
            )
            k_pe = k_loc[:, self.width - self.rope_dim :].unsqueeze(1)
            triton_glm_mrope(k_pe, cos_sin[:local_n], inplace=True)
            k_gath, slots_gath = maybe_gather_indexer_k(
                k_loc, slots, md.num_decode_tokens, True
            )
            ixf_ops.hy4_indexer_k_fp8_insert(
                k_gath.contiguous(),
                self.k_cache.kv_cache,
                slots_gath.to(torch.int64)
                if slots_gath.dtype != torch.int64
                else slots_gath,
            )

        self._call_indexer_op(
            hidden,
            q_fp8,
            k,
            weights,
            step,
            skip_k_cache_insert=True,
        )

    def _forward_cuda_bf16(
        self, hidden: torch.Tensor, qr: torch.Tensor, step: GlmLoopAttentionStep
    ) -> None:
        import ixformer.inference.functions as ixf_ops

        q = unquantized_linear(self.wq_b, qr).view(-1, self.heads, self.width)
        weights_precomputed = None
        if (
            self._wk_wp_weight is not None
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
        ):
            wk_wp = ixf_ops.linear(hidden, self._wk_wp_weight)
            k, weights_precomputed = wk_wp.split((self.width, self.heads), dim=-1)
        else:
            k = unquantized_linear(self.wk, hidden)
        cos_sin = step.cos_sin_fp32 if step.cos_sin_fp32 is not None else step.cos_sin
        metadata = get_forward_context().attn_metadata
        md = metadata.get(self.k_cache.prefix) if isinstance(metadata, dict) else None
        can_fused_idx = (
            hidden.is_cuda
            and cos_sin is not None
            and step.token_pos is not None
            and self.width == 128
            and self.rope_dim == 64
            and md is not None
            and md.pcp_world_size == 1
            and self.k_cache.kv_cache.numel() > 0
            and hasattr(ixf_ops, "glm_dsa_indexer_q_rope_weights")
            and hasattr(ixf_ops, "glm_dsa_indexer_k_norm_rope_cache")
        )
        if can_fused_idx:
            logger.info_once("GLM-Loop BF16 indexer fused 2-kernel prepare active")
            if self._k_norm_w_fp32 is None:
                self._k_norm_w_fp32 = self.k_norm.weight.detach().float().contiguous()
                self._k_norm_b_fp32 = self.k_norm.bias.detach().float().contiguous()
            tok_pos = step.token_pos[: q.shape[0]]
            if weights_precomputed is not None:
                weights = ixf_ops.glm_dsa_indexer_q_rope_weights(
                    q,
                    weights_precomputed,
                    tok_pos,
                    cos_sin,
                    softmax_scale=1.0,
                    head_scale=1.0,
                )
            else:
                w_raw = ixf_ops.linear(hidden, self.weights_proj.weight)
                weights = ixf_ops.glm_dsa_indexer_q_rope_weights(
                    q,
                    w_raw,
                    tok_pos,
                    cos_sin,
                    softmax_scale=self.softmax_scale,
                    head_scale=self.head_scale,
                )
            slots = md.slot_mapping.flatten()
            n_k = min(slots.numel(), k.shape[0], tok_pos.numel())
            if n_k > 0:
                slots_i64 = (
                    slots[:n_k].to(torch.int64)
                    if slots.dtype != torch.int64
                    else slots[:n_k]
                )
                ixf_ops.glm_dsa_indexer_k_norm_rope_cache(
                    k[:n_k],
                    self._k_norm_w_fp32,
                    self._k_norm_b_fp32,
                    tok_pos[:n_k],
                    cos_sin,
                    self.k_cache.kv_cache,
                    slots_i64,
                    eps=float(self.k_norm.eps),
                )
            skip_insert = True
        else:
            if self._k_norm_w_bf16 is None or self._k_norm_w_bf16.dtype != k.dtype:
                self._k_norm_w_bf16 = (
                    self.k_norm.weight.detach().to(k.dtype).contiguous()
                )
                self._k_norm_b_bf16 = self.k_norm.bias.detach().to(k.dtype).contiguous()
            if k.device.type == "cuda":
                k = ixf_ops.layer_norm(
                    k.contiguous(),
                    [self.width],
                    self._k_norm_w_bf16,
                    self._k_norm_b_bf16,
                    float(self.k_norm.eps),
                )
            else:
                k = F.layer_norm(
                    k.float(),
                    (self.width,),
                    self.k_norm.weight.float(),
                    self.k_norm.bias.float(),
                    self.k_norm.eps,
                ).to(k.dtype)
            if cos_sin is not None and k.device.type == "cuda":
                triton_glm_mrope(q[:, :, : self.rope_dim], cos_sin, inplace=True)
                triton_glm_mrope(
                    k[:, : self.rope_dim].unsqueeze(1), cos_sin, inplace=True
                )
            else:
                q_pe, q_rest = q.split((self.rope_dim, self.width - self.rope_dim), -1)
                k_pe, k_rest = k.split((self.rope_dim, self.width - self.rope_dim), -1)
                q = torch.cat((apply_glm_mrope(q_pe, step.rope), q_rest), -1)
                k = torch.cat(
                    (apply_glm_mrope(k_pe[:, None], step.rope).squeeze(1), k_rest), -1
                )

            if weights_precomputed is not None:
                weights = weights_precomputed.clone(
                    memory_format=torch.contiguous_format
                )
            else:
                if hidden.device.type == "cuda":
                    w_raw = ixf_ops.linear(hidden, self.weights_proj.weight)
                else:
                    w_raw = F.linear(
                        hidden.float(), self.weights_proj.weight.float()
                    ).to(hidden.dtype)
                weights = (w_raw * (self.head_scale * self.softmax_scale)).contiguous()

            replicated_slots = (
                md is not None
                and md.pcp_world_size > 1
                and md.slot_mapping.numel() <= k.shape[0]
            )
            if replicated_slots:
                slots = md.slot_mapping.flatten()
                ops.indexer_k_cache(k[: slots.numel()], self.k_cache.kv_cache, slots)
            skip_insert = replicated_slots

        self._call_indexer_op(
            hidden,
            q,
            k,
            weights,
            step,
            skip_k_cache_insert=skip_insert,
        )

    def _forward_cuda_int8(self, hidden, qr, step: GlmLoopAttentionStep):
        """1-kernel fused INT8 Indexer prepare + ivcore11 INT8 paged_mqa_logits."""
        import ixformer.inference.functions as ixf_ops

        q = unquantized_linear(self.wq_b, qr).view(-1, self.heads, self.width)
        weights_prescaled = False
        if self._wk_wp_weight is not None and hidden.dtype == torch.bfloat16:
            kw = torch.matmul(hidden, self._wk_wp_weight.t())
            k = kw[:, : self.width]
            w_raw = kw[:, self.width :]
            weights_prescaled = True
        else:
            k = unquantized_linear(self.wk, hidden)
            w_raw = ixf_ops.linear(hidden, self.weights_proj.weight)

        cos_sin = step.cos_sin_fp32 if step.cos_sin_fp32 is not None else step.cos_sin
        tok_pos = step.token_pos[: q.shape[0]]
        metadata = get_forward_context().attn_metadata
        md = metadata.get(self.k_cache.prefix) if isinstance(metadata, dict) else None
        if self._k_norm_w_fp32 is None or self._k_norm_w_fp32.device != k.device:
            self._k_norm_w_fp32 = self.k_norm.weight.detach().float().contiguous()
            self._k_norm_b_fp32 = self.k_norm.bias.detach().float().contiguous()

        q_int8, weights_fp32 = ixf_ops.glm_dsa_indexer_q_rope_int8_weights(
            q,
            w_raw,
            tok_pos,
            cos_sin,
            softmax_scale=1.0 if weights_prescaled else self.softmax_scale,
            head_scale=1.0 if weights_prescaled else self.head_scale,
        )
        if md is not None and self.k_cache.kv_cache.numel() > 0:
            slots = md.slot_mapping.flatten()
            use_pcp = md.pcp_world_size > 1
            replicated_slots = use_pcp and slots.numel() <= k.shape[0]
            if not use_pcp or replicated_slots:
                n_k = min(slots.numel(), k.shape[0], tok_pos.numel())
                if n_k > 0:
                    slots_i64 = (
                        slots[:n_k].to(torch.int64)
                        if slots.dtype != torch.int64
                        else slots[:n_k]
                    )
                    ixf_ops.glm_dsa_indexer_k_norm_rope_int8_cache(
                        k[:n_k],
                        self._k_norm_w_fp32,
                        self._k_norm_b_fp32,
                        tok_pos[:n_k],
                        cos_sin,
                        self.k_cache.kv_cache,
                        slots_i64,
                        eps=float(self.k_norm.eps),
                    )
            else:
                # PCP > 1 prefill/mixed: norm + prefix M-RoPE locally, gather
                # across PCP, then quantize-insert into 132B page-grouped INT8 K-cache.
                local_n = min(k.shape[0], slots.numel() // md.pcp_world_size)
                if local_n > 0:
                    if (
                        self._k_norm_w_bf16 is None
                        or self._k_norm_w_bf16.dtype != k.dtype
                        or self._k_norm_w_bf16.device != k.device
                    ):
                        self._k_norm_w_bf16 = (
                            self.k_norm.weight.detach().to(k.dtype).contiguous()
                        )
                        self._k_norm_b_bf16 = (
                            self.k_norm.bias.detach().to(k.dtype).contiguous()
                        )
                    k_loc = ixf_ops.layer_norm(
                        k[:local_n].contiguous(),
                        [self.width],
                        self._k_norm_w_bf16,
                        self._k_norm_b_bf16,
                        float(self.k_norm.eps),
                    )
                    triton_glm_mrope(
                        k_loc[:, : self.rope_dim].unsqueeze(1),
                        cos_sin[:local_n],
                        inplace=True,
                    )
                    k_gath, slots_gath = maybe_gather_indexer_k(
                        k_loc, slots, md.num_decode_tokens, True
                    )
                    triton_indexer_k_int8_insert(
                        k_gath, self.k_cache.kv_cache, slots_gath
                    )
        logger.info_once(
            "GLM-Loop ivcore11 INT8 Indexer K-Cache active (132 B/tok, fused prepare)"
        )
        self._call_indexer_op(
            hidden,
            q_int8,
            None,
            weights_fp32,
            step,
            skip_k_cache_insert=True,
        )

    def _call_indexer_op(
        self,
        hidden: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor | None,
        weights: torch.Tensor,
        step: GlmLoopAttentionStep,
        *,
        skip_k_cache_insert: bool = True,
    ) -> None:
        offset = step.topk_offset
        if offset == 0:
            self.indexer_op(
                hidden,
                q,
                k,
                weights,
                skip_k_cache_insert=skip_k_cache_insert,
            )
            return
        orig_buf = self.indexer_op.topk_indices_buffer
        self.indexer_op.topk_indices_buffer = orig_buf[
            offset : offset + hidden.shape[0]
        ]
        try:
            self.indexer_op(
                hidden,
                q,
                k,
                weights,
                skip_k_cache_insert=skip_k_cache_insert,
            )
        finally:
            self.indexer_op.topk_indices_buffer = orig_buf

    def forward(self, hidden, qr, step_or_rope):
        if hidden.is_cuda:
            step = (
                step_or_rope
                if isinstance(step_or_rope, GlmLoopAttentionStep)
                else GlmLoopAttentionStep(step_or_rope)
            )
            if self.use_fp8_indexer:
                self._forward_cuda_fp8(hidden, qr, step)
            elif self.use_int8_indexer:
                self._forward_cuda_int8(hidden, qr, step)
            else:
                self._forward_cuda_bf16(hidden, qr, step)
            return

        rope = (
            step_or_rope.rope
            if isinstance(step_or_rope, GlmLoopAttentionStep)
            else step_or_rope
        )
        q = unquantized_linear(self.wq_b, qr).view(-1, self.heads, self.width)
        k = unquantized_linear(self.wk, hidden)
        k = F.layer_norm(
            k.float(),
            (self.width,),
            self.k_norm.weight.float(),
            self.k_norm.bias.float(),
            self.k_norm.eps,
        ).to(k.dtype)
        q_pe, q_rest = q.split((self.rope_dim, self.width - self.rope_dim), -1)
        k_pe, k_rest = k.split((self.rope_dim, self.width - self.rope_dim), -1)
        q_rot = apply_glm_mrope(q_pe, rope)
        k_rot = apply_glm_mrope(k_pe[:, None], rope).squeeze(1)
        weights = (
            F.linear(hidden.float(), self.weights_proj.weight.float()) * self.head_scale
        )
        q = _indexer_reference_basis(q_rot, q_rest)
        k = _indexer_reference_basis(k_rot, k_rest)
        scores = torch.einsum("thd,kd->thk", q.float(), k.float()) * self.softmax_scale
        scores = (scores.relu() * weights.unsqueeze(-1)).sum(dim=1)
        tokens = hidden.shape[0]
        rows = torch.arange(tokens, device=hidden.device)
        scores = scores.masked_fill(rows[None, :] > rows[:, None], -torch.inf)
        count = min(self.topk, tokens)
        topk = scores.topk(count).indices.int()
        topk.masked_fill_(topk > rows[:, None], -1)
        self.topk_indices[:tokens].fill_(-1)
        self.topk_indices[:tokens, :count].copy_(topk)


class GlmLoopAttentionStep:
    """Forward-scoped rotary, token-position, and paged-index state."""

    def __init__(
        self,
        rope,
        *,
        cos_sin: torch.Tensor | None = None,
        cos_sin_fp32: torch.Tensor | None = None,
        token_pos: torch.Tensor | None = None,
        topk_offset: int = 0,
    ):
        self.rope = rope
        self.cos_sin = cos_sin
        self.cos_sin_fp32 = cos_sin_fp32
        self.token_pos = token_pos
        self.topk_offset = topk_offset
        self.cpu_latents = {}
        self.window_indices = {}
        self.indices = {}
        self.pcp_req_all = {}
        self.int8_prefill_indices = {}
        self.int8_dual_prefill_indices = {}
        self.topk_versions: dict[int, int] = {}

    def topk_version(self, buf: torch.Tensor) -> int:
        return self.topk_versions.get(id(buf), 0)

    def invalidate_topk_buffer(self, buf: torch.Tensor) -> None:
        buf_id = id(buf)
        self.topk_versions[buf_id] = self.topk_versions.get(buf_id, 0) + 1
        self.indices.pop(buf_id, None)
        for key in [k for k in self.int8_prefill_indices if k[1] == buf_id]:
            self.int8_prefill_indices.pop(key, None)
        for key in [
            k
            for k in self.int8_dual_prefill_indices
            if len(k) >= 3 and k[0] != "win" and k[2] == buf_id
        ]:
            self.int8_dual_prefill_indices.pop(key, None)


def _global_indices(
    md,
    indices: torch.Tensor,
    block_stride_rows: int,
    *,
    req_id_per_token: torch.Tensor | None = None,
    dcp_world_size_override: int | None = None,
):
    width = indices.shape[1]
    req_ids = (
        req_id_per_token
        if req_id_per_token is not None
        else md.req_id_per_token[: indices.shape[0]]
    )
    dcp_ws = (
        dcp_world_size_override
        if dcp_world_size_override is not None
        else getattr(md, "dcp_world_size", 1)
    )
    if dcp_ws > 1:
        out_idx, out_lens = triton_filter_and_convert_dcp_index(
            req_ids,
            md.block_table,
            indices,
            dcp_size=dcp_ws,
            dcp_rank=md.dcp_rank,
            cp_kv_cache_interleave_size=md.cp_kv_cache_interleave_size,
            BLOCK_SIZE=md.block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=width,
            BLOCK_N=math.gcd(128, width),
            return_valid_counts=True,
            compact_valid_to_front=True,
        )
        # Compact trailing -1 columns on eager/prefill ivcore11 calls so the
        # dense-width Tensor-Core sparse MLA kernel skips empty DCP slots.
        if (
            out_idx.numel() > 0
            and not _ixattn_sparse_available()
            and out_idx.shape[0] >= 64
            and not torch.cuda.is_current_stream_capturing()
        ):
            max_valid = int(out_lens.max().item())
            compact_w = (
                min(width, 64)
                if max_valid == 0
                else min(width, ((max_valid + 63) // 64) * 64)
            )
            if compact_w < width:
                out_idx = out_idx[:, :compact_w].contiguous()
        return out_idx, out_lens
    return triton_convert_req_index_to_global_index(
        req_ids,
        md.block_table,
        indices,
        BLOCK_SIZE=md.block_size,
        BLOCK_STRIDE_ROWS=block_stride_rows,
        NUM_TOPK_TOKENS=width,
        BLOCK_N=math.gcd(128, width),
        return_valid_counts=True,
    )


_GLM_DSA_PREPARE_STRIDED_OK: bool | None = None


def _glm_dsa_prepare_supports_strided() -> bool:
    global _GLM_DSA_PREPARE_STRIDED_OK
    if _GLM_DSA_PREPARE_STRIDED_OK is not None:
        return _GLM_DSA_PREPARE_STRIDED_OK
    try:
        import ixformer.inference.functions as ixf_ops

        dev = torch.device("meta")
        q_nope = torch.empty((1, 16, 512), dtype=torch.bfloat16, device=dev)
        q_pe = torch.empty((1, 16, 64), dtype=torch.bfloat16, device=dev)
        k_pe = torch.empty((1, 64), dtype=torch.bfloat16, device=dev)
        raw_c = torch.empty((1, 512), dtype=torch.bfloat16, device=dev)
        rms_w = torch.empty((512,), dtype=torch.bfloat16, device=dev)
        # Strided BLNHC view: [2 blocks, 2 layers, 64, 640][:, 0]
        kv_strided = torch.empty((2, 2, 64, 640), dtype=torch.uint8, device=dev)[:, 0]
        slots = torch.empty((1,), dtype=torch.int64, device=dev)
        pos = torch.empty((1,), dtype=torch.int64, device=dev)
        cos_sin = torch.empty((2, 64), dtype=torch.bfloat16, device=dev)
        k_scale = torch.empty((1,), dtype=torch.float32, device=dev)
        ixf_ops.glm_dsa_prepare(
            q_nope,
            q_pe,
            k_pe,
            raw_c,
            rms_w,
            kv_strided,
            slots,
            pos,
            cos_sin,
            k_scale,
            eps=1e-5,
        )
        _GLM_DSA_PREPARE_STRIDED_OK = True
    except Exception:
        _GLM_DSA_PREPARE_STRIDED_OK = False
    return _GLM_DSA_PREPARE_STRIDED_OK


def _pack_fp8_query(q_nope: torch.Tensor, q_pe: torch.Tensor):
    import ixformer.inference.functions as ixf_ops

    tokens, heads, _ = q_nope.shape
    q_heads = _padded_head_count(heads)
    q_packed = q_nope.new_empty(
        (tokens, q_heads, _GLM_DSA_FP8_ROW_BYTES), dtype=torch.uint8
    )
    q_scale = torch.empty((tokens, q_heads), dtype=torch.float32, device=q_nope.device)
    ixf_ops.glm_dsa_fp8_q_pack(q_nope, q_pe, q_packed, q_scale)
    return q_packed, q_scale


def _pad_rows_dim0(
    t: torch.Tensor, target_rows: int, pad_value: float | int = 0
) -> torch.Tensor:
    if t.shape[0] == target_rows:
        return t.contiguous()
    pad = (0, 0) * (t.ndim - 1) + (0, target_rows - t.shape[0])
    return F.pad(t, pad, value=pad_value).contiguous()


class GlmLoopSparseMLA(nn.Module, AttentionLayerBase):
    supports_dcp = True
    _fp8_kv_scale_calibration_enabled: bool = True

    def __init__(self, vllm_config, config, prefix, topk_indices):
        super().__init__()
        self.prefix = prefix
        self.topk_indices = topk_indices
        self.cache_config = vllm_config.cache_config
        self.rank = config.kv_lora_rank
        self.head_size = self.rank + config.qk_rope_head_dim
        self._loop_kv_cache_swa = bool(getattr(config, "loop_kv_cache_swa", False))
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        self._mtp_num_spec = int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0)
        self.scale = (config.qk_nope_head_dim + config.qk_rope_head_dim) ** -0.5
        self.kv_cache = torch.empty(0)

        cache_dtype = (
            self.cache_config.cache_dtype
            if self.cache_config is not None
            and self.cache_config.cache_dtype not in (None, "")
            else "auto"
        )
        if cache_dtype == "fp8_ds_mla":
            raise ValueError(
                "GlmLoopSparseMLA uses GLM DSA 640-byte packed FP8 KV; "
                "pass --kv-cache-dtype fp8 instead of fp8_ds_mla."
            )
        self.use_fp8_kv = cache_dtype in ("fp8", "fp8_e4m3", "fp8_glm_dsa")
        self.use_int8_kv = not self.use_fp8_kv and (
            cache_dtype == "int8_per_token_head" or ilu_envs.VLLM_ILU_GLM_DSA_INT8_KV
        )
        init_scale = 1.0
        self._fp8_kv_scale_frozen = False
        self._fp8_kv_scale_calibration_enabled = True
        self._fp8_kv_scale_source = ""
        if self.use_fp8_kv:
            # Never fall back '.mtp_block.' to a plain virtual layer key on looped
            # models where virtual layer indices overlap MTP physical indices.
            resolved, source = _resolve_glm_dsa_fp8_kv_scale(
                prefix, allow_mtp_fallback=False
            )
            self._fp8_kv_scale_source = source
            if resolved is not None:
                init_scale = resolved
                self._fp8_kv_scale_frozen = True
                logger.info(
                    "GLM-Loop fp8 KV scale for %s = %.8g (%s)",
                    prefix,
                    init_scale,
                    source,
                )
        self.register_buffer(
            "_k_scale",
            torch.full((1,), init_scale, dtype=torch.float32),
            persistent=False,
        )
        vllm_config.compilation_config.static_forward_context[prefix] = self

    def get_attn_backend(self):
        return GlmLoopIndexedMLABackend

    def get_kv_cache_spec(self, vllm_config):
        model_config = getattr(vllm_config, "model_config", None)
        hf_text_config = getattr(model_config, "hf_text_config", None)
        use_swa_cache = bool(
            getattr(hf_text_config, "loop_kv_cache_swa", self._loop_kv_cache_swa)
        )
        parallel_config = getattr(vllm_config, "parallel_config", None)
        dcp_size = int(getattr(parallel_config, "decode_context_parallel_size", 1))
        dcp_sharded = self.supports_dcp and (dcp_size > 1 or use_swa_cache)
        if self.use_fp8_kv:
            return MLAAttentionSpec(
                block_size=self.cache_config.block_size,
                num_kv_heads=1,
                head_size=_GLM_DSA_FP8_ROW_BYTES,
                dtype=torch.uint8,
                cache_dtype_str="fp8",
                dcp_sharded=dcp_sharded,
                block_stride_alignment=_GLM_DSA_FP8_ROW_BYTES,
            )
        if self.use_int8_kv:
            return MLAAttentionSpec(
                block_size=self.cache_config.block_size,
                num_kv_heads=1,
                head_size=_GLM_DSA_INT8_ROW_BYTES,
                dtype=torch.uint8,
                cache_dtype_str="auto",
                dcp_sharded=dcp_sharded,
                block_stride_alignment=_GLM_DSA_INT8_STRIDE_ALIGN,
            )
        return MLAAttentionSpec(
            block_size=self.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.head_size,
            dtype=torch.bfloat16,
            dcp_sharded=dcp_sharded,
            block_stride_alignment=self.head_size * 2,
        )

    def bind_kv_cache(self, kv_cache):
        self.kv_cache = kv_cache.squeeze(1) if kv_cache.ndim == 4 else kv_cache

    def _maybe_init_fp8_kv_scale(
        self,
        kv_c: torch.Tensor,
        slot_mapping: torch.Tensor | None = None,
        dcp_world_size: int = 1,
    ) -> None:
        if (
            not self._fp8_kv_scale_calibration_enabled
            or self._fp8_kv_scale_frozen
            or kv_c.numel() == 0
        ):
            return
        if kv_c.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        abs_kv = kv_c.detach().float().abs()
        if slot_mapping is not None:
            abs_kv = abs_kv.masked_fill(slot_mapping.reshape(-1, 1) < 0, 0.0)
        amax_t = abs_kv.amax().reshape(1)
        if dcp_world_size > 1:
            dist.all_reduce(
                amax_t, op=dist.ReduceOp.MAX, group=get_dcp_group().device_group
            )
        amax = float(amax_t.item())
        if not math.isfinite(amax) or amax <= 0.0:
            return
        scale = amax / _GLM_DSA_FP8_E4M3_MAX
        self._k_scale.fill_(scale)
        self._fp8_kv_scale_frozen = True
        logger.info(
            "GLM-Loop fp8 KV scale for %s frozen online = %.8g (amax/448)",
            self.prefix,
            scale,
        )

    def _can_fused_fp8_prepare(
        self,
        md,
        q_nope: torch.Tensor,
        kv_rms_weight: torch.Tensor | None,
        step: GlmLoopAttentionStep,
    ) -> bool:
        return (
            self.use_fp8_kv
            and self._fp8_kv_scale_frozen
            and kv_rms_weight is not None
            and md.pcp_world_size == 1
            and step.cos_sin is not None
            and step.token_pos is not None
            and q_nope.dtype == torch.bfloat16
            and q_nope.shape[1] in (16, 32, 64)
            and self.kv_cache.numel() > 0
            and md.block_size == 64
        )

    def _insert_and_pack_local(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        raw_or_norm_c: torch.Tensor,
        pe: torch.Tensor,
        md,
        step: GlmLoopAttentionStep,
        *,
        kv_rms_weight: torch.Tensor | None = None,
        kv_rms_eps: float = 1e-5,
        apply_rope: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        """Insert KV and (when fused FP8 is active) pack local-head Q in 1鈥? kernels.

        Returns ``(q_packed_local, q_scale_local, q_pe_rotated)``.
        When ``q_packed_local is None``, caller packs/uses ``(q_nope, q_pe_rotated)``.
        """
        import ixformer.inference.functions as ixf_ops

        tokens = md.num_actual_tokens
        slots = md.slot_mapping.flatten()
        if (
            apply_rope
            and self._can_fused_fp8_prepare(md, q_nope[:tokens], kv_rms_weight, step)
            and tokens > 0
        ):
            slots_i64 = slots[:tokens]
            if slots_i64.dtype != torch.int64:
                slots_i64 = slots_i64.to(torch.int64)
            tok_pos = step.token_pos[:tokens]
            cos_sin = step.cos_sin
            q_nope_act = q_nope[:tokens]
            q_pe_act = q_pe[:tokens]
            k_pe_act = pe[:tokens]
            raw_c_act = raw_or_norm_c[:tokens]

            # 1-kernel path for contiguous (LBNHC) and strided (BLNHC) kv_cache.
            kv_1k_ok = (
                tokens <= 65535
                and ilu_envs.VLLM_ILU_GLM_LOOP_1K_PREPARE
                and self.kv_cache.ndim == 3
                and self.kv_cache.stride(2) == 1
                and self.kv_cache.stride(1) == _GLM_DSA_FP8_ROW_BYTES
                and self.kv_cache.stride(0) >= 64 * _GLM_DSA_FP8_ROW_BYTES
                and self.kv_cache.stride(0) % 2 == 0
                and (
                    self.kv_cache.is_contiguous() or _glm_dsa_prepare_supports_strided()
                )
            )
            if kv_1k_ok:
                k_pe_2d = k_pe_act.squeeze(1) if k_pe_act.ndim == 3 else k_pe_act
                if not q_nope_act.is_contiguous():
                    q_nope_act = q_nope_act.contiguous()
                logger.info_once("GLM-Loop decode 1-kernel glm_dsa_prepare path active")
                q_packed_loc, q_scale_loc = ixf_ops.glm_dsa_prepare(
                    q_nope_act,
                    q_pe_act,
                    k_pe_2d,
                    raw_c_act,
                    kv_rms_weight,
                    self.kv_cache,
                    slots_i64,
                    tok_pos,
                    cos_sin,
                    self._k_scale,
                    eps=float(kv_rms_eps),
                )
                return q_packed_loc, q_scale_loc, q_pe_act

            # 2-kernel native C++ path for strided BLNHC kv_cache:
            # fused_glm_dsa_rmsnorm_rope_fp8_kv_insert accepts strided stride(0).
            k_pe_3d = k_pe_act.unsqueeze(1) if k_pe_act.ndim == 2 else k_pe_act
            ixf_ops.fused_glm_dsa_rmsnorm_rope_fp8_kv_insert(
                q_pe_act,
                k_pe_3d,
                raw_c_act,
                kv_rms_weight,
                float(kv_rms_eps),
                self.kv_cache,
                slots_i64,
                tok_pos,
                cos_sin,
                self._k_scale,
                md.block_size,
            )
            q_packed_loc, q_scale_loc = _pack_fp8_query(q_nope_act, q_pe_act)
            return q_packed_loc, q_scale_loc, q_pe_act

        # Fast 1-kernel BF16 path (ivcore11, PCP == 1): fuses RMSNorm + interleaved RoPE + KV insert + Q concat.
        if (
            not self.use_fp8_kv
            and apply_rope
            and md.pcp_world_size == 1
            and q_nope.is_cuda
            and q_nope.dtype == torch.bfloat16
            and self.kv_cache.ndim == 3
            and (
                (
                    not self.use_int8_kv
                    and self.kv_cache.dtype == torch.bfloat16
                    and self.kv_cache.size(2) == 576
                )
                or (
                    self.use_int8_kv
                    and self.kv_cache.dtype == torch.uint8
                    and self.kv_cache.size(2) == _GLM_DSA_INT8_ROW_BYTES
                )
            )
            and self.kv_cache.stride(2) == 1
            and step.token_pos is not None
            and (step.cos_sin_fp32 is not None or step.cos_sin is not None)
            and hasattr(ixf_ops, "glm_dsa_prepare_bf16")
        ):
            slots = md.slot_mapping.flatten()
            if slots.numel() >= tokens and tokens > 0:
                slots_i64 = slots[:tokens]
                if slots_i64.dtype != torch.int64:
                    slots_i64 = slots_i64.to(torch.int64)
                rope_cs = (
                    step.cos_sin_fp32 if step.cos_sin_fp32 is not None else step.cos_sin
                )
                tok_pos = step.token_pos[:tokens]
                q_nope_act = q_nope[:tokens]
                if q_nope_act.stride(2) != 1:
                    q_nope_act = q_nope_act.contiguous()
                q_pe_act = q_pe[:tokens]
                if q_pe_act.stride(2) != 1:
                    q_pe_act = q_pe_act.contiguous()
                k_pe_2d = pe[:tokens].squeeze(1) if pe.ndim == 3 else pe[:tokens]
                if k_pe_2d.stride(1) != 1:
                    k_pe_2d = k_pe_2d.contiguous()
                raw_c_act = raw_or_norm_c[:tokens]
                if raw_c_act.stride(1) != 1:
                    raw_c_act = raw_c_act.contiguous()
                if self.use_int8_kv and hasattr(ixf_ops, "glm_dsa_prepare_int8"):
                    logger.info_once(
                        "GLM-Loop ivcore11 1-kernel glm_dsa_prepare_int8 active (624 B/tok)"
                    )
                    q_cat = ixf_ops.glm_dsa_prepare_int8(
                        q_nope_act,
                        q_pe_act,
                        k_pe_2d,
                        raw_c_act,
                        kv_rms_weight,
                        self.kv_cache,
                        slots_i64,
                        tok_pos,
                        rope_cs,
                        eps=float(kv_rms_eps),
                    )
                    return q_cat, None, q_pe_act
                logger.info_once(
                    "GLM-Loop ivcore11 1-kernel glm_dsa_prepare_bf16 active"
                )
                q_cat = ixf_ops.glm_dsa_prepare_bf16(
                    q_nope_act,
                    q_pe_act,
                    k_pe_2d,
                    raw_c_act,
                    kv_rms_weight,
                    self.kv_cache,
                    slots_i64,
                    tok_pos,
                    rope_cs,
                    eps=float(kv_rms_eps),
                )
                return q_cat, None, q_pe_act

        # General path (PCP > 1, BF16 KV, unfrozen scale, or direct caller with pre-rotated inputs).
        c = (
            ixf_ops.rms_norm(
                raw_or_norm_c.contiguous(), kv_rms_weight, float(kv_rms_eps)
            )
            if kv_rms_weight is not None
            else raw_or_norm_c
        )
        pe_3d = pe.unsqueeze(1) if pe.ndim == 2 else pe
        if apply_rope:
            rope_cs = (
                step.cos_sin_fp32 if step.cos_sin_fp32 is not None else step.cos_sin
            )
            if rope_cs is not None:
                q_pe_rot = triton_glm_mrope(q_pe, rope_cs, inplace=False)
                pe_rot = triton_glm_mrope(pe_3d, rope_cs, inplace=False)
            else:
                q_pe_rot = apply_glm_mrope(q_pe, step.rope)
                pe_rot = apply_glm_mrope(pe_3d, step.rope)
        else:
            q_pe_rot = q_pe
            pe_rot = pe_3d
        self._insert(c, pe_rot, md)
        return None, None, q_pe_rot[:tokens]

    def _insert(self, c, pe, md):
        slots = md.slot_mapping.flatten()
        use_pcp = md.pcp_world_size > 1
        local_extent = slots.numel()
        if use_pcp and local_extent > c.shape[0]:
            local_extent //= md.pcp_world_size
        if (
            self.use_fp8_kv
            and use_pcp
            and self._fp8_kv_scale_frozen
            and md.num_decode_tokens < local_extent
        ):
            _gather_and_cache_packed_fp8_kv(
                c[:local_extent],
                pe[:local_extent],
                self.kv_cache,
                slots,
                self._k_scale,
                md.pcp_world_size,
                md.num_decode_tokens,
            )
            return
        c, pe, slots = maybe_gather_mla_latent_cache_inputs(
            c[:local_extent],
            pe[:local_extent],
            slots,
            md.num_decode_tokens,
            use_pcp,
        )
        if not slots.numel():
            return
        if self.use_fp8_kv:
            import ixformer.inference.functions as ixf_ops

            self._maybe_init_fp8_kv_scale(c, slots, getattr(md, "dcp_world_size", 1))
            ixf_ops.glm_dsa_fp8_kv_insert(
                c, pe, self.kv_cache, slots, self._k_scale, md.block_size
            )
        elif self.use_int8_kv:
            import ixformer.inference.functions as ixf_ops

            pe_2d = pe.squeeze(1) if pe.ndim == 3 else pe
            slots_i64 = slots.to(torch.int64) if slots.dtype != torch.int64 else slots
            ixf_ops.glm_dsa_quant_insert_int8(
                c.contiguous(), pe_2d.contiguous(), self.kv_cache, slots_i64
            )
        else:
            ops.concat_and_cache_mla(
                c, pe, self.kv_cache, slots, kv_cache_dtype="auto", scale=self._k_scale
            )

    def _prefix_indices(self, md, tokens, step, block_stride_rows):
        by_metadata = step.indices.setdefault(id(self.topk_indices), {})
        offset = step.topk_offset
        key = (id(md), block_stride_rows, getattr(md, "dcp_world_size", 1), offset)
        if key not in by_metadata:
            by_metadata[key] = _global_indices(
                md, self.topk_indices[offset : offset + tokens], block_stride_rows
            )
        return by_metadata[key]

    def _prepare_local_query(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        q_packed_local: torch.Tensor | None,
        q_scale_local: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.use_fp8_kv:
            if q_packed_local is not None:
                return q_packed_local, q_scale_local
            return _pack_fp8_query(q_nope, q_pe)
        q_cat = (
            q_packed_local
            if q_packed_local is not None
            else torch.cat((q_nope, q_pe), dim=-1)
        )
        if _ixattn_sparse_available():
            q_cat = _pad_query_heads(q_cat)
        return q_cat, None

    def _gather_dcp_heads_query(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        dcp_size: int,
        q_packed_local: torch.Tensor | None,
        q_scale_local: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor, torch.Tensor | None, int, torch.Tensor | None, torch.Tensor | None
    ]:
        """Gather heads across DCP ranks (PCP == 1 case). Also returns local packed Q."""
        h_local = q_nope.shape[1]
        dcp_group = get_dcp_group()
        h_all = h_local * dcp_size
        if self.use_fp8_kv:
            if h_local in (16, 32, 64):
                if q_packed_local is None:
                    q_packed_local, q_scale_local = _pack_fp8_query(q_nope, q_pe)
                q_in = dcp_group.all_gather(q_packed_local, dim=1)
                q_scale = dcp_group.all_gather(q_scale_local, dim=1)
                return q_in, q_scale, h_all, q_packed_local, q_scale_local
            q_nope_all = dcp_group.all_gather(q_nope, dim=1)
            q_pe_all = dcp_group.all_gather(q_pe, dim=1)
            q_in, q_scale = _pack_fp8_query(q_nope_all, q_pe_all)
            return q_in, q_scale, h_all, None, None

        q_cat = (
            q_packed_local
            if q_packed_local is not None
            else torch.cat((q_nope, q_pe), dim=-1)
        )
        q_all = dcp_group.all_gather(q_cat, dim=1)
        if _ixattn_sparse_available():
            return (
                _pad_query_heads(q_all),
                None,
                h_all,
                _pad_query_heads(q_cat),
                None,
            )
        return q_all, None, h_all, q_cat, None

    def _attend_prefix_pcp_dcp(
        self,
        q_loc: torch.Tensor,
        q_scale_loc: torch.Tensor | None,
        h_local: int,
        tokens: int,
        source_md,
        kv_rows: torch.Tensor,
        stride: int,
        kv_scale: torch.Tensor | None,
        step: GlmLoopAttentionStep,
        *,
        return_lse: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Prefix Bank attention under PCP > 1 and 1 < DCP <= PCP.

        Every rank in ``dcp_group`` shares the same TP heads ``h_local`` and
        holds a disjoint 1/DCP shard of KV. Decode tokens are replicated across
        ``dcp_group`` (reduced via ``all_reduce``); prefill tokens are sharded
        across ``dcp_group`` and exchanged via ``all_gather(dim=0)`` +
        ``reduce_scatter(dim=0)`` (~160 MB at 16K chunk, zero 1M KV gather).
        """
        dcp_group = get_dcp_group()
        dcp_size = source_md.dcp_world_size
        dcp_rank = source_md.dcp_rank
        num_dec = min(source_md.num_decode_tokens, tokens)
        num_pref = tokens - num_dec

        out_parts: list[torch.Tensor] = []
        lse_parts: list[torch.Tensor] = []

        if num_dec > 0:
            idx_d, len_d = _global_indices(
                source_md,
                self.topk_indices[:num_dec],
                stride,
                req_id_per_token=source_md.req_id_per_token[:num_dec],
            )
            out_d, lse_d = _attend_ixattn(
                q_loc[:num_dec],
                kv_rows,
                idx_d,
                len_d,
                self.scale,
                return_lse=True,
                q_scale=q_scale_loc[:num_dec] if q_scale_loc is not None else None,
                kv_scale=kv_scale,
                union_group_size=self._decode_union_group_size(source_md, num_dec),
            )
            out_d, lse_d = _maybe_neutralize_empty_rows(
                out_d[:, :h_local], lse_d[:h_local], len_d
            )
            lses_d = dcp_group.all_gather(lse_d.contiguous(), dim=0).view(
                dcp_size, h_local, num_dec
            )
            out_d, lse_merged_d = correct_dcp_out_inplace(out_d, lses_d, dcp_rank)
            out_d = dcp_group.all_reduce(out_d)
            out_parts.append(out_d)
            if return_lse:
                lse_parts.append(lse_merged_d)

        if source_md.num_prefills > 0:
            # Uniform padded prefill length across all PCP/DCP ranks.
            local_slot_cap = source_md.slot_mapping.numel() // source_md.pcp_world_size
            t_pad = max(1, local_slot_cap - num_dec)
            q_p = _pad_rows_dim0(q_loc[num_dec:tokens], t_pad, 0)
            q_p_all = dcp_group.all_gather(q_p, dim=0)
            qs_p_all = (
                dcp_group.all_gather(
                    _pad_rows_dim0(q_scale_loc[num_dec:tokens], t_pad, 1.0), dim=0
                )
                if q_scale_loc is not None
                else None
            )
            idx_cache = step.indices.setdefault(id(self.topk_indices), {})
            idx_key = (id(source_md), stride, dcp_size, "pcp_prefill", num_dec, t_pad)
            if idx_key not in idx_cache:
                tk_p = _pad_rows_dim0(self.topk_indices[num_dec:tokens], t_pad, -1)
                tk_all = dcp_group.all_gather(tk_p, dim=0)
                req_key = (id(source_md), num_dec, t_pad)
                req_all = step.pcp_req_all.get(req_key)
                if req_all is None:
                    req_p = _pad_rows_dim0(
                        source_md.req_id_per_token[num_dec:tokens], t_pad, 0
                    )
                    req_all = dcp_group.all_gather(req_p, dim=0)
                    step.pcp_req_all[req_key] = req_all
                idx_cache[idx_key] = _global_indices(
                    source_md, tk_all, stride, req_id_per_token=req_all
                )
            idx_p, len_p = idx_cache[idx_key]
            out_p, lse_p = _attend_ixattn(
                q_p_all,
                kv_rows,
                idx_p,
                len_p,
                self.scale,
                return_lse=True,
                q_scale=qs_p_all,
                kv_scale=kv_scale,
            )
            n_all = dcp_size * t_pad
            out_p, lse_p = _maybe_neutralize_empty_rows(
                out_p[:, :h_local], lse_p[:h_local], len_p
            )
            lses_p = dcp_group.all_gather(lse_p.contiguous(), dim=0).view(
                dcp_size, h_local, n_all
            )
            out_p, lse_merged_p = correct_dcp_out_inplace(out_p, lses_p, dcp_rank)
            out_p_local = dcp_group.reduce_scatter(out_p, dim=0)[:num_pref]
            if num_pref > 0:
                out_parts.append(out_p_local)
                if return_lse:
                    s = dcp_rank * t_pad
                    lse_parts.append(lse_merged_p[:, s : s + num_pref].contiguous())

        if not out_parts:
            empty_o = q_loc.new_zeros((0, h_local, self.rank), dtype=torch.bfloat16)
            empty_l = (
                torch.empty((h_local, 0), dtype=torch.float32, device=q_loc.device)
                if return_lse
                else None
            )
            return empty_o, empty_l
        out_cat = out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=0)
        lse_cat = (
            None
            if not return_lse
            else (lse_parts[0] if len(lse_parts) == 1 else torch.cat(lse_parts, dim=1))
        )
        return out_cat, lse_cat

    def _forward_cuda(
        self,
        q_nope,
        q_pe,
        c,
        pe,
        md,
        metadata,
        step,
        *,
        kv_rms_weight=None,
        kv_rms_eps=1e-5,
        apply_rope=False,
    ):
        total_tokens = q_nope.shape[0]
        h_local = q_nope.shape[1]
        tokens = md.num_actual_tokens

        q_packed_loc, q_scale_loc, q_pe_rot = self._insert_and_pack_local(
            q_nope,
            q_pe,
            c,
            pe,
            md,
            step,
            kv_rms_weight=kv_rms_weight,
            kv_rms_eps=kv_rms_eps,
            apply_rope=apply_rope,
        )

        dcp_size = getattr(md, "dcp_world_size", 1)
        pcp_size = getattr(md, "pcp_world_size", 1)
        if tokens == 0 and not (pcp_size > 1 and dcp_size > 1 and md.num_prefills > 0):
            return q_nope.new_zeros((total_tokens, h_local, self.rank))

        if pcp_size > 1 and dcp_size > pcp_size:
            raise NotImplementedError(
                f"GlmLoop PCP+DCP requires dcp_size <= pcp_size (got pcp={pcp_size}, dcp={dcp_size})"
            )

        kv_scale = self._k_scale if self.use_fp8_kv else None
        kv_rows, stride = flat_kv_row_view(self.kv_cache, md.block_size)

        if dcp_size > 1 and pcp_size > 1:
            q_loc, qs_loc = self._prepare_local_query(
                q_nope[:tokens], q_pe_rot, q_packed_loc, q_scale_loc
            )
            out, _ = self._attend_prefix_pcp_dcp(
                q_loc,
                qs_loc,
                h_local,
                tokens,
                md,
                kv_rows,
                stride,
                kv_scale,
                step,
                return_lse=False,
            )
            return _pad_output(out, total_tokens)

        if dcp_size > 1:
            q_in, q_scale, h_valid, _, _ = self._gather_dcp_heads_query(
                q_nope[:tokens], q_pe_rot, dcp_size, q_packed_loc, q_scale_loc
            )
            indices, lengths = self._prefix_indices(md, tokens, step, stride)
            out, lse = _attend_ixattn(
                q_in,
                kv_rows,
                indices,
                lengths,
                self.scale,
                return_lse=True,
                q_scale=q_scale,
                kv_scale=kv_scale,
                union_group_size=self._decode_union_group_size(md, tokens),
            )
            out, lse = _maybe_neutralize_empty_rows(
                out[:, :h_valid], lse[:h_valid], lengths
            )
            dcp_group = get_dcp_group()
            lses = dcp_group.all_gather(lse.contiguous(), dim=0).view(
                dcp_size, h_valid, tokens
            )
            out_rs, _ = correct_dcp_out_for_reduce_scatter(
                out, lses, md.dcp_rank, h_local, need_lse=False
            )
            out = dcp_group.reduce_scatter(out_rs, dim=0).squeeze(0)
            return _pad_output(out, total_tokens)

        q_in, q_scale = self._prepare_local_query(
            q_nope[:tokens], q_pe_rot, q_packed_loc, q_scale_loc
        )
        if (
            self.use_int8_kv
            and not _ixattn_sparse_available()
            and tokens >= 64
            and h_local >= 8
            and self.kv_cache.ndim == 3
            and not torch.cuda.is_current_stream_capturing()
        ):
            import ixformer.inference.functions as _ixf_sfa

            # Prefer paged block dequant + BF16 sparse_flash_attn as primary prefill
            # path: per-block FP32-scale dequant amortizes across all s_q query tiles
            # (1.37x-1.59x faster than inline FP32-scale dequant in sparse_flash_attn_int8_kv
            # for prefill chunks s_q >= 256). Keep sparse_flash_attn_int8_kv as zero-scratch
            # fallback when dequant + BF16 sparse_flash_attn is unavailable.
            if hasattr(_ixf_sfa, "sparse_flash_attn") and hasattr(
                _ixf_sfa, "glm_dsa_dequant_paged_int8"
            ):
                out = self._attend_int8_prefill_sfa(q_in, md, tokens, h_local, step)
                return _pad_output(out[:, :h_local], total_tokens)
            if (
                hasattr(_ixf_sfa, "sparse_flash_attn_int8_kv")
                and q_in.dtype == torch.bfloat16
                and kv_rows.dtype == torch.uint8
                and kv_rows.shape[-1] == _GLM_DSA_INT8_ROW_BYTES
            ):
                indices, lengths = self._prefix_indices(md, tokens, step, stride)
                logger.info_once(
                    "GLM-Loop ivcore11 fused direct-read INT8 KV sparse_flash_attn_int8_kv active for prefill"
                )
                out = _ixf_sfa.sparse_flash_attn_int8_kv(
                    q_in,
                    kv_rows.unsqueeze(1),
                    indices.unsqueeze(1),
                    float(self.scale),
                    topk_length=lengths,
                )
                return _pad_output(out[:, :h_local], total_tokens)
        indices, lengths = self._prefix_indices(md, tokens, step, stride)
        out = _attend_ixattn(
            q_in,
            kv_rows,
            indices,
            lengths,
            self.scale,
            return_lse=False,
            q_scale=q_scale,
            kv_scale=kv_scale,
            union_group_size=self._decode_union_group_size(md, tokens),
        )
        return _pad_output(out[:, :h_local], total_tokens)

    def _attend_int8_prefill_sfa(
        self,
        q_in: torch.Tensor,
        md,
        tokens: int,
        h_local: int,
        step: GlmLoopAttentionStep | None = None,
    ) -> torch.Tensor:
        import ixformer.inference.functions as ixf_ops

        bs = int(md.block_size)
        total_blocks, block_ids, compact_bt = _get_int8_prefill_compact(
            md, q_in.device, skip_zero_blocks=False
        )
        if total_blocks <= 0:
            return q_in.new_zeros((tokens, h_local, self.rank))
        total_rows = total_blocks * bs
        kv_bf16 = _get_int8_prefill_bf16_scratch(q_in.device, total_rows).view(
            total_rows, 1, 576
        )
        ixf_ops.glm_dsa_dequant_paged_int8(self.kv_cache, block_ids, out=kv_bf16)
        indices, lengths, _ = _get_int8_prefill_indices(
            md, compact_bt, self.topk_indices, tokens, bs, step, need_all_full=False
        )
        logger.info_once(
            "GLM-Loop ivcore11 INT8 paged-dequant + sparse_flash_attn active for prefill"
        )
        return ixf_ops.sparse_flash_attn(
            q_in,
            kv_bf16,
            indices.unsqueeze(1),
            float(self.scale),
            v_head_dim=512,
            topk_length=lengths,
        )

    def _decode_union_group_size(self, md, tokens: int) -> int:
        if self._mtp_num_spec == 5:
            if _ixattn_sparse_available():
                return 1
            g6_mode = ilu_envs.VLLM_ILU_GLM_LOOP_UNION_G6
            if g6_mode in ("0", "off", "false", "no"):
                return 1
            group = 6
            min_reqs = 1
        elif self._mtp_num_spec == 3:
            mode = ilu_envs.VLLM_ILU_GLM_LOOP_UNION_G4
            if mode in ("0", "off", "false", "no"):
                return 1
            # On 16-SM ivcore11 GPUs, union_group_size=4 launches 1 CTA per request
            # group: bs=2 under-fills SMs (+0.7..+7.1 ms), while bs>=3 wins by
            # -2.3..-6.8 ms at realistic <=5% MTP top-k divergence.
            group = 4
            min_reqs = 2 if mode in ("1", "on", "true", "yes") else 3
        else:
            return 1

        if (
            md.num_prefills > 0
            or tokens < min_reqs * group
            or (tokens % group) != 0
            or md.num_decode_tokens != tokens
        ):
            return 1
        ctx = get_forward_context()
        bd = getattr(ctx, "batch_descriptor", None)
        if bd is not None and getattr(bd, "uniform", False):
            bd_reqs = getattr(bd, "num_reqs", None)
            if bd_reqs is not None:
                if bd_reqs >= min_reqs and bd_reqs * group == tokens:
                    logger.info_once(
                        "GLM-Loop Union-G%d MTP-shared sparse MLA active (group=%d, min_reqs=%d)",
                        group,
                        group,
                        min_reqs,
                    )
                    return group
                return 1
            return group
        num_reqs = getattr(md, "num_decodes", None)
        if num_reqs is None and getattr(md, "seq_lens", None) is not None:
            num_reqs = int(md.seq_lens.shape[0])
        if num_reqs is not None and num_reqs >= min_reqs and num_reqs * group == tokens:
            logger.info_once(
                "GLM-Loop Union-G%d MTP-shared sparse MLA active (group=%d, min_reqs=%d)",
                group,
                group,
                min_reqs,
            )
            return group
        return 1

    def _forward_cpu(self, q, latent, step):
        step.cpu_latents[self.prefix] = latent
        indices = self.topk_indices[: q.shape[0]]
        lengths = (indices >= 0).sum(dim=1)
        return _attend_torch(q, latent, indices, lengths, self.scale, self.rank)[0]

    def forward(
        self,
        q,
        c,
        pe,
        step,
        *,
        q_pe=None,
        kv_rms_weight=None,
        kv_rms_eps: float = 1e-5,
        apply_rope: bool = False,
    ):
        if q.device.type == "cpu":
            if kv_rms_weight is not None:
                c = F.rms_norm(c, (c.shape[-1],), kv_rms_weight, kv_rms_eps)
            pe_3d = pe.unsqueeze(1) if pe.ndim == 2 else pe
            if apply_rope:
                if q_pe is not None:
                    q_pe = apply_glm_mrope(q_pe, step.rope)
                pe_3d = apply_glm_mrope(pe_3d, step.rope)
            q_full = q if q_pe is None else torch.cat((q, q_pe), dim=-1)
            return self._forward_cpu(
                q_full, torch.cat((c, pe_3d.squeeze(1)), dim=-1), step
            )
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict) or self.prefix not in metadata:
            return q.new_zeros((*q.shape[:2], self.rank))
        if q_pe is None:
            q_nope, q_pe = q.split((self.rank, q.shape[-1] - self.rank), dim=-1)
        else:
            q_nope = q
        return self._forward_cuda(
            q_nope,
            q_pe,
            c,
            pe,
            metadata[self.prefix],
            metadata,
            step,
            kv_rms_weight=kv_rms_weight,
            kv_rms_eps=kv_rms_eps,
            apply_rope=apply_rope,
        )


def _pad_output(out, tokens):
    if out.shape[0] == tokens:
        return out
    return F.pad(out, (0, 0, 0, 0, 0, tokens - out.shape[0]))


class GlmLoopLaterCycleSparseMLA(GlmLoopSparseMLA):
    supports_dcp = False

    def __init__(self, vllm_config, config, prefix, source):
        super().__init__(vllm_config, config, prefix, source.topk_indices)
        # The source owns its KV registration. Avoid registering it as a child.
        self.source = (source,)
        self.cache_window = config.loop_swa_window if config.loop_kv_cache_swa else None
        self.register_buffer(
            "window_offsets",
            -torch.arange(config.loop_swa_window, dtype=torch.int32),
            persistent=False,
        )

    def get_kv_cache_spec(self, vllm_config):
        if self.cache_window is None:
            return super().get_kv_cache_spec(vllm_config)
        if self.use_fp8_kv:
            return SlidingWindowMLASpec(
                block_size=self.cache_config.block_size,
                num_kv_heads=1,
                head_size=_GLM_DSA_FP8_ROW_BYTES,
                dtype=torch.uint8,
                sliding_window=self.cache_window,
                cache_dtype_str="fp8",
                dcp_sharded=False,
                block_stride_alignment=_GLM_DSA_FP8_ROW_BYTES,
            )
        if self.use_int8_kv:
            return SlidingWindowMLASpec(
                block_size=self.cache_config.block_size,
                num_kv_heads=1,
                head_size=_GLM_DSA_INT8_ROW_BYTES,
                dtype=torch.uint8,
                sliding_window=self.cache_window,
                cache_dtype_str="auto",
                dcp_sharded=False,
                block_stride_alignment=_GLM_DSA_INT8_STRIDE_ALIGN,
            )
        return SlidingWindowMLASpec(
            block_size=self.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.head_size,
            dtype=torch.bfloat16,
            sliding_window=self.cache_window,
            dcp_sharded=False,
            block_stride_alignment=self.head_size * 2,
        )

    def _attend_int8_dual_prefill_sfa(
        self,
        q_in: torch.Tensor,
        source: GlmLoopSparseMLA,
        source_md,
        md,
        tokens: int,
        h_local: int,
        step: GlmLoopAttentionStep,
    ) -> torch.Tensor | None:
        """Dequantize deduplicated Bank-A (prefix) + Bank-B (SWA) INT8 blocks and run single sparse_flash_attn."""
        import ixformer.inference.functions as ixf_ops

        bs = int(source_md.block_size)
        if int(md.block_size) != bs:
            return None
        total_blocks_a, block_ids_a, compact_bt_a = _get_int8_prefill_compact(
            source_md, q_in.device, skip_zero_blocks=False
        )
        if total_blocks_a <= 0:
            return None

        indices_a, lengths_a, all_full_a = _get_int8_prefill_indices(
            source_md,
            compact_bt_a,
            source.topk_indices,
            tokens,
            bs,
            step,
            need_all_full=True,
        )
        # Concatenate only when every query row has a full Bank-A top-k (no -1 interior gaps)
        if not all_full_a:
            return None

        # Collect deduplicated active Bank-B (SWA) physical blocks (cached per step on md)
        num_reqs = int(source_md.block_table.shape[0])
        total_blocks_b, block_ids_b, compact_bt_b = _get_int8_prefill_compact(
            md,
            q_in.device,
            num_reqs=num_reqs,
            skip_zero_blocks=self.cache_window is not None,
        )
        rows_a = total_blocks_a * bs
        rows_b = total_blocks_b * bs
        kv_ab = _get_int8_prefill_bf16_scratch(q_in.device, rows_a + rows_b).view(
            rows_a + rows_b, 1, 576
        )
        ixf_ops.glm_dsa_dequant_paged_int8(
            source.kv_cache, block_ids_a, out=kv_ab[:rows_a]
        )
        if total_blocks_b > 0:
            ixf_ops.glm_dsa_dequant_paged_int8(
                self.kv_cache, block_ids_b, out=kv_ab[rows_a:]
            )

        win_len = int(self.window_offsets.numel())
        dual_key = (
            id(source_md),
            id(md),
            id(source.topk_indices),
            step.topk_version(source.topk_indices),
            step.topk_offset,
            tokens,
            rows_a,
            win_len,
        )
        dual_cached = step.int8_dual_prefill_indices.get(dual_key)
        if dual_cached is None:
            win_key = ("win", id(md), step.topk_offset, tokens, rows_a, win_len)
            win_cached = step.int8_dual_prefill_indices.get(win_key)
            if win_cached is None:
                window, _ = build_window_indices(
                    sequence_positions(md, tokens, step.token_pos), self.window_offsets
                )
                width_b = int(window.shape[1])
                indices_b, lengths_b = triton_convert_req_index_to_global_index(
                    md.req_id_per_token[:tokens],
                    compact_bt_b,
                    window,
                    BLOCK_SIZE=bs,
                    BLOCK_STRIDE_ROWS=bs,
                    NUM_TOPK_TOKENS=width_b,
                    BLOCK_N=math.gcd(128, width_b),
                    return_valid_counts=True,
                )
                indices_b_shifted = torch.where(
                    indices_b >= 0, indices_b + rows_a, indices_b
                )
                win_cached = (indices_b_shifted, lengths_b)
                step.int8_dual_prefill_indices[win_key] = win_cached
            indices_b_shifted, lengths_b = win_cached
            indices_ab = torch.cat([indices_a, indices_b_shifted], dim=-1)
            lengths_ab = lengths_a + lengths_b
            dual_cached = (indices_ab, lengths_ab)
            step.int8_dual_prefill_indices[dual_key] = dual_cached
        indices_ab, lengths_ab = dual_cached

        logger.info_once(
            "GLM-Loop ivcore11 Cycle-1 INT8 dual paged-dequant + sparse_flash_attn active for prefill"
        )
        return ixf_ops.sparse_flash_attn(
            q_in,
            kv_ab,
            indices_ab.unsqueeze(1),
            float(self.scale),
            v_head_dim=512,
            topk_length=lengths_ab,
        )

    def _window_indices(
        self, md, tokens: int, step: GlmLoopAttentionStep, stride_b: int
    ):
        key = (id(md), stride_b)
        if key not in step.window_indices:
            window, _ = build_window_indices(
                sequence_positions(md, tokens, step.token_pos), self.window_offsets
            )
            step.window_indices[key] = _global_indices(
                md, window, stride_b, dcp_world_size_override=1
            )
        return step.window_indices[key]

    def _forward_cuda(
        self,
        q_nope,
        q_pe,
        c,
        pe,
        md,
        metadata,
        step,
        *,
        kv_rms_weight=None,
        kv_rms_eps=1e-5,
        apply_rope=False,
    ):
        total_tokens = q_nope.shape[0]
        h_local = q_nope.shape[1]
        tokens = md.num_actual_tokens

        q_packed_loc, q_scale_loc, q_pe_rot = self._insert_and_pack_local(
            q_nope,
            q_pe,
            c,
            pe,
            md,
            step,
            kv_rms_weight=kv_rms_weight,
            kv_rms_eps=kv_rms_eps,
            apply_rope=apply_rope,
        )

        (source,) = self.source
        source_md = metadata[source.prefix]
        dcp_size = getattr(source_md, "dcp_world_size", 1)
        pcp_size = getattr(source_md, "pcp_world_size", 1)

        if tokens == 0 and not (
            pcp_size > 1 and dcp_size > 1 and source_md.num_prefills > 0
        ):
            return q_nope.new_zeros((total_tokens, h_local, self.rank))

        if pcp_size > 1 and dcp_size > pcp_size:
            raise NotImplementedError(
                f"GlmLoop PCP+DCP requires dcp_size <= pcp_size (got pcp={pcp_size}, dcp={dcp_size})"
            )

        kv_a, stride_a = flat_kv_row_view(source.kv_cache, source_md.block_size)
        kv_scale_a = source._k_scale if self.use_fp8_kv else None
        kv_scale_b = self._k_scale if self.use_fp8_kv else None

        # --- Fast path (dcp_size == 1): single fused dual-KV-pool pass via ixattn ---
        if dcp_size == 1:
            if tokens == 0:
                return q_nope.new_zeros((total_tokens, h_local, self.rank))
            q_loc, qs_loc = self._prepare_local_query(
                q_nope[:tokens], q_pe_rot, q_packed_loc, q_scale_loc
            )
            if (
                self.use_int8_kv
                and not _ixattn_sparse_available()
                and tokens >= 64
                and h_local >= 8
                and source.kv_cache.ndim == 3
                and self.kv_cache.ndim == 3
                and not torch.cuda.is_current_stream_capturing()
            ):
                import ixformer.inference.functions as _ixf_sfa

                # Prefer dual-bank paged dequant + BF16 sparse_flash_attn when Bank-A
                # prefix is full (1.33x-1.51x faster on s_q >= 512); fall back to fused
                # dual-bank sparse_flash_attn_int8_kv for partial-prefix chunks (when
                # _attend_int8_dual_prefill_sfa returns None) or when dequant is absent.
                if hasattr(_ixf_sfa, "sparse_flash_attn") and hasattr(
                    _ixf_sfa, "glm_dsa_dequant_paged_int8"
                ):
                    out_sfa = self._attend_int8_dual_prefill_sfa(
                        q_loc, source, source_md, md, tokens, h_local, step
                    )
                    if out_sfa is not None:
                        return _pad_output(out_sfa[:, :h_local], total_tokens)
                if (
                    hasattr(_ixf_sfa, "sparse_flash_attn_int8_kv")
                    and q_loc.dtype == torch.bfloat16
                    and kv_a.dtype == torch.uint8
                    and kv_a.shape[-1] == _GLM_DSA_INT8_ROW_BYTES
                ):
                    kv_b, stride_b = flat_kv_row_view(self.kv_cache, md.block_size)
                    if (
                        kv_b.dtype == torch.uint8
                        and kv_b.shape[-1] == _GLM_DSA_INT8_ROW_BYTES
                    ):
                        indices_a, lengths_a = source._prefix_indices(
                            source_md, tokens, step, stride_a
                        )
                        indices_b, lengths_b = self._window_indices(
                            md, tokens, step, stride_b
                        )
                        logger.info_once(
                            "GLM-Loop ivcore11 Cycle-1 fused direct-read dual-bank sparse_flash_attn_int8_kv active for prefill"
                        )
                        out_sfa = _ixf_sfa.sparse_flash_attn_int8_kv(
                            q_loc,
                            kv_a.unsqueeze(1),
                            indices_a.unsqueeze(1),
                            float(self.scale),
                            topk_length=lengths_a,
                            extra_kv=kv_b.unsqueeze(1),
                            extra_indices=indices_b.unsqueeze(1),
                            extra_topk_length=lengths_b,
                        )
                        return _pad_output(out_sfa[:, :h_local], total_tokens)
            kv_b, stride_b = flat_kv_row_view(self.kv_cache, md.block_size)
            if _can_use_fused_dual_ixattn(
                q_loc,
                kv_a,
                kv_b,
                self.scale,
                q_scale=qs_loc,
                kv_scale_a=kv_scale_a,
                kv_scale_b=kv_scale_b,
            ):
                indices_a, lengths_a = source._prefix_indices(
                    source_md, tokens, step, stride_a
                )
                indices_b, lengths_b = self._window_indices(md, tokens, step, stride_b)
                logger.info_once(
                    "GLM-Loop later-cycle fused dual-bank SWA active (ixattn extra_kv)"
                )
                out = _attend_ixattn_dual(
                    q_loc,
                    kv_a,
                    indices_a,
                    lengths_a,
                    kv_b,
                    indices_b,
                    lengths_b,
                    self.scale,
                    q_scale=qs_loc,
                    kv_scale_a=kv_scale_a,
                    kv_scale_b=kv_scale_b,
                    union_group_size=self._decode_union_group_size(source_md, tokens),
                )
                return _pad_output(out[:, :h_local], total_tokens)

            indices_a, lengths_a = source._prefix_indices(
                source_md, tokens, step, stride_a
            )
            out_prefix, lse_prefix = _attend_ixattn(
                q_loc,
                kv_a,
                indices_a,
                lengths_a,
                self.scale,
                return_lse=True,
                q_scale=qs_loc,
                kv_scale=kv_scale_a,
                union_group_size=self._decode_union_group_size(source_md, tokens),
            )
            out_prefix, lse_prefix = _maybe_neutralize_empty_rows(
                out_prefix[:, :h_local], lse_prefix[:h_local], lengths_a
            )

            indices_b, lengths_b = self._window_indices(md, tokens, step, stride_b)
            out_b, lse_b = _attend_ixattn(
                q_loc,
                kv_b,
                indices_b,
                lengths_b,
                self.scale,
                return_lse=True,
                q_scale=qs_loc,
                kv_scale=kv_scale_b,
            )
            out_b, lse_b = _maybe_neutralize_empty_rows(
                out_b[:, :h_local], lse_b[:h_local], lengths_b
            )
            out = merge_banks(out_prefix, lse_prefix, out_b, lse_b)
            return _pad_output(out, total_tokens)

        # --- Bank A: Prefix Bank (reuses Cycle 0 KV cache, DCP-sharded) ---
        if pcp_size > 1:
            q_loc, qs_loc = self._prepare_local_query(
                q_nope[:tokens], q_pe_rot, q_packed_loc, q_scale_loc
            )
            out_prefix, lse_prefix = self._attend_prefix_pcp_dcp(
                q_loc,
                qs_loc,
                h_local,
                tokens,
                source_md,
                kv_a,
                stride_a,
                kv_scale_a,
                step,
                return_lse=True,
            )
        else:
            q_in, q_scale, h_valid, q_loc, qs_loc = self._gather_dcp_heads_query(
                q_nope[:tokens], q_pe_rot, dcp_size, q_packed_loc, q_scale_loc
            )
            indices_a, lengths_a = source._prefix_indices(
                source_md, tokens, step, stride_a
            )
            out_a, lse_a = _attend_ixattn(
                q_in,
                kv_a,
                indices_a,
                lengths_a,
                self.scale,
                return_lse=True,
                q_scale=q_scale,
                kv_scale=kv_scale_a,
                union_group_size=self._decode_union_group_size(source_md, tokens),
            )
            out_a, lse_a = _maybe_neutralize_empty_rows(
                out_a[:, :h_valid], lse_a[:h_valid], lengths_a
            )
            dcp_group = get_dcp_group()
            dcp_rank = source_md.dcp_rank
            lses = dcp_group.all_gather(lse_a.contiguous(), dim=0).view(
                dcp_size, h_valid, tokens
            )
            out_rs, lse_prefix = correct_dcp_out_for_reduce_scatter(
                out_a, lses, dcp_rank, h_local, need_lse=True
            )
            out_prefix = dcp_group.reduce_scatter(out_rs, dim=0).squeeze(0)
            if q_loc is None:
                q_loc, qs_loc = self._prepare_local_query(
                    q_nope[:tokens], q_pe_rot, None, None
                )

        if tokens == 0:
            return q_nope.new_zeros((total_tokens, h_local, self.rank))

        # --- Bank B: Local Balanced SWA Window Bank (h_local heads on every rank!) ---
        kv_b, stride_b = flat_kv_row_view(self.kv_cache, md.block_size)
        indices_b, lengths_b = self._window_indices(md, tokens, step, stride_b)
        out_b, lse_b = _attend_ixattn(
            q_loc,
            kv_b,
            indices_b,
            lengths_b,
            self.scale,
            return_lse=True,
            q_scale=qs_loc,
            kv_scale=kv_scale_b,
        )
        out_b, lse_b = _maybe_neutralize_empty_rows(
            out_b[:, :h_local], lse_b[:h_local], lengths_b
        )
        out = merge_banks(out_prefix, lse_prefix, out_b, lse_b, inplace=True)
        return _pad_output(out, total_tokens)

    def _forward_cpu(self, q, latent, step):
        (source,) = self.source
        indices_a = self.topk_indices[: q.shape[0]]
        lengths_a = (indices_a >= 0).sum(dim=1)
        indices_b, lengths_b = build_window_indices(
            torch.arange(q.shape[0], device=q.device), self.window_offsets
        )
        out_a, lse_a = _attend_torch(
            q,
            step.cpu_latents[source.prefix],
            indices_a,
            lengths_a,
            self.scale,
            self.rank,
        )
        out_b, lse_b = _attend_torch(
            q, latent, indices_b, lengths_b, self.scale, self.rank
        )
        return merge_banks(out_a, lse_a, out_b, lse_b)


_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = float(torch.finfo(_FP8_DTYPE).max)


def _dequantize_kv_b_block_fp8(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
) -> torch.Tensor:
    n, k = weight.shape
    block_n, block_k = int(block_size[0]), int(block_size[1])
    if scale.shape[0] != math.ceil(n / block_n) or scale.shape[1] != math.ceil(
        k / block_k
    ):
        raise ValueError(
            f"kv_b_proj block scale {tuple(scale.shape)} incompatible with "
            f"weight {tuple(weight.shape)} and block_size={block_size}"
        )
    scale_f32 = (
        _e8m0_to_fp32(scale)
        if scale.dtype in (torch.float8_e8m0fnu, torch.uint8)
        else scale.float()
    )
    row_idx = torch.arange(n, device=weight.device) // block_n
    col_idx = torch.arange(k, device=weight.device) // block_k
    return weight.float() * scale_f32[row_idx[:, None], col_idx[None, :]]


class GlmLoopAttention(nn.Module):
    def __init__(
        self,
        vllm_config,
        config,
        prefix,
        buffer,
        *,
        full_indexer,
        source=None,
        quant_prefix=None,
    ):
        super().__init__()
        self.nope = config.qk_nope_head_dim
        self.rope = config.qk_rope_head_dim
        self.value = config.v_head_dim
        self.q_rank = config.q_lora_rank
        self.kv_rank = config.kv_lora_rank
        self.heads = (
            config.num_attention_heads // get_tensor_model_parallel_world_size()
        )
        self._fp8_qa_prequant_ok: bool | None = None
        self._fp8_h_prequant_ok: bool | None = None
        self._int8_qa_prequant_ok: bool | None = None
        self.skip_topk: bool = False
        self.topk_indices_buffer = buffer

        if source is not None:
            self.fused_qkv_a_proj = source.fused_qkv_a_proj
            self.q_a_layernorm = source.q_a_layernorm
            self.kv_a_layernorm = source.kv_a_layernorm
            self.q_b_proj = source.q_b_proj
            self.kv_b_proj = source.kv_b_proj
            self.o_proj = source.o_proj
            self.indexer = None
            self.attn = GlmLoopLaterCycleSparseMLA(
                vllm_config, config, f"{prefix}.attn", source.attn
            )
            return

        hidden = config.hidden_size
        qprefix = quant_prefix or prefix
        quant_config = vllm_config.quant_config
        self.fused_qkv_a_proj = MergedColumnParallelLinear(
            hidden,
            [self.q_rank, self.kv_rank + self.rope],
            bias=False,
            disable_tp=True,
            quant_config=quant_config,
            prefix=f"{qprefix}.fused_qkv_a_proj",
        )
        self.q_a_layernorm = GlmLoopRMSNorm(self.q_rank, eps=config.rms_norm_eps)
        self.kv_a_layernorm = GlmLoopRMSNorm(self.kv_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_rank,
            config.num_attention_heads * (self.nope + self.rope),
            bias=False,
            quant_config=quant_config,
            prefix=f"{qprefix}.q_b_proj",
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_rank,
            config.num_attention_heads * (self.nope + self.value),
            bias=False,
            quant_config=quant_config,
            prefix=f"{qprefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.value,
            hidden,
            bias=False,
            quant_config=quant_config,
            prefix=f"{qprefix}.o_proj",
        )
        self.indexer = (
            GlmLoopIndexer(
                vllm_config,
                config,
                buffer,
                f"{prefix}.indexer",
                quant_prefix=f"{qprefix}.indexer",
            )
            if full_indexer
            else None
        )
        self.attn = GlmLoopSparseMLA(vllm_config, config, f"{prefix}.attn", buffer)

    def prepare_indexer_weights(self):
        if self.indexer is not None:
            self.indexer.prepare_indexer_weights()

    def prepare_absorbed_weights(self):
        self.prepare_indexer_weights()
        proj = self.kv_b_proj
        if hasattr(proj, "W_UK_T") or hasattr(proj, "W_UK_FP8"):
            return
        raw_weight = proj.weight.detach()
        if raw_weight.dtype == _FP8_DTYPE:
            scale = getattr(proj, "weight_scale_inv", None)
            if scale is None:
                scale = getattr(proj, "weight_scale", None)
            if scale is None:
                raise RuntimeError(
                    "FP8 kv_b_proj missing weight_scale_inv/weight_scale"
                )
            scale_t = scale.detach()
            if (
                scale_t.dim() == 1
                and raw_weight.is_cuda
                and envs.VLLM_ILU_GLM_DSA_FP8_ABSORB_UP
            ):
                import ixformer.inference.functions as ixf_ops

                w = raw_weight.view(self.heads, self.nope + self.value, self.kv_rank)
                s = scale_t.float().view(self.heads, self.nope + self.value)
                w_uv = w[:, self.nope :, :].contiguous()
                w_uv_s = ixf_ops.alloc_readsafe_scale(
                    self.heads, self.value, device=w.device
                )
                w_uv_s.copy_(s[:, self.nope :])
                wk = w[:, : self.nope, :].float() * s[:, : self.nope].unsqueeze(-1)
                wk = wk.transpose(1, 2).contiguous()
                ks = (wk.abs().amax(dim=-1) / _FP8_MAX).clamp_min(1e-12)
                w_uk = (
                    (wk / ks.unsqueeze(-1)).clamp_(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE)
                ).contiguous()
                w_uk_s = ixf_ops.alloc_readsafe_scale(
                    self.heads, self.kv_rank, device=w.device
                )
                w_uk_s.copy_(ks)
                proj.register_buffer("W_UK_FP8", w_uk, persistent=False)
                proj.register_buffer("W_UK_S", w_uk_s, persistent=False)
                proj.register_buffer("W_UV_FP8", w_uv, persistent=False)
                proj.register_buffer("W_UV_S", w_uv_s, persistent=False)
                logger.info_once(
                    "GLM-Loop DSA absorbed up-proj: fp8 (W_UK %s, W_UV %s)",
                    tuple(w_uk.shape),
                    tuple(w_uv.shape),
                )
            else:
                if scale_t.dim() == 2:
                    if getattr(proj, "_ilu_block_scale_kn_transposed", False):
                        scale_t = scale_t.t()
                    block_size = tuple(
                        getattr(proj, "weight_block_size", None) or (128, 128)
                    )
                    wd = _dequantize_kv_b_block_fp8(
                        raw_weight, scale_t, block_size=block_size
                    ).to(torch.bfloat16)
                else:
                    wd = (raw_weight.float() * scale_t.float().unsqueeze(-1)).to(
                        torch.bfloat16
                    )
                weight = wd.reshape(self.heads, self.nope + self.value, self.kv_rank)
                key, value = weight.split((self.nope, self.value), dim=1)
                proj.register_buffer(
                    "W_UK_T",
                    key.clone(memory_format=torch.contiguous_format),
                    persistent=False,
                )
                proj.register_buffer(
                    "W_UV",
                    value.transpose(1, 2).clone(memory_format=torch.contiguous_format),
                    persistent=False,
                )
            del proj.weight
            for scale_attr in ("weight_scale_inv", "weight_scale"):
                if hasattr(proj, scale_attr):
                    delattr(proj, scale_attr)
            return

        if raw_weight.dtype == torch.int8:
            # On ivcore11, IluFp8LinearMethod (w8a8_int8) stores quantized INT8
            # weights transposed as [K, N] with per-channel scales along N.
            scale = getattr(proj, "weight_scale", None)
            if scale is None:
                scale = getattr(proj, "weight_scale_inv", None)
            if scale is None:
                raise RuntimeError(
                    "INT8 kv_b_proj missing weight_scale/weight_scale_inv"
                )
            expected_nk = (self.heads * (self.nope + self.value), self.kv_rank)
            w_nk = raw_weight.t()
            if tuple(w_nk.shape) != expected_nk:
                if tuple(raw_weight.shape) == expected_nk:
                    w_nk = raw_weight
                else:
                    raise ValueError(
                        f"INT8 kv_b_proj weight shape {tuple(raw_weight.shape)} "
                        f"does not match expected {expected_nk} (or transposed)"
                    )
            scale_t = scale.detach().float().reshape(-1)
            if scale_t.numel() != expected_nk[0]:
                raise ValueError(
                    f"INT8 kv_b_proj expected per-channel scale of {expected_nk[0]} "
                    f"elements, got {scale_t.numel()}"
                )
            wd = (w_nk.float() * scale_t.unsqueeze(-1)).to(torch.bfloat16)
            weight = wd.reshape(self.heads, self.nope + self.value, self.kv_rank)
            key, value = weight.split((self.nope, self.value), dim=1)
            proj.register_buffer(
                "W_UK_T",
                key.clone(memory_format=torch.contiguous_format),
                persistent=False,
            )
            proj.register_buffer(
                "W_UV",
                value.transpose(1, 2).clone(memory_format=torch.contiguous_format),
                persistent=False,
            )
            logger.info_once(
                "GLM-Loop DSA absorbed up-proj: bf16 dequantized from w8a8_int8 "
                "(W_UK_T %s, W_UV %s)",
                tuple(proj.W_UK_T.shape),
                tuple(proj.W_UV.shape),
            )
            del proj.weight
            for scale_attr in ("weight_scale_inv", "weight_scale"):
                if hasattr(proj, scale_attr):
                    delattr(proj, scale_attr)
            return

        if not raw_weight.is_floating_point():
            raise NotImplementedError(
                "GlmLoopAttention.prepare_absorbed_weights does not support "
                f"non-floating-point kv_b_proj weights (dtype={raw_weight.dtype}); "
                "use FP8, INT8, or BF16/FP16 linear weights for kv_b_proj"
            )
        weight = raw_weight.reshape(self.heads, self.nope + self.value, self.kv_rank)
        key, value = weight.split((self.nope, self.value), dim=1)
        proj.register_buffer(
            "W_UK_T", key.clone(memory_format=torch.contiguous_format), persistent=False
        )
        proj.register_buffer(
            "W_UV",
            value.transpose(1, 2).clone(memory_format=torch.contiguous_format),
            persistent=False,
        )
        del proj.weight

    def _check_prequant_caps(self) -> None:
        if self._fp8_qa_prequant_ok is not None:
            return
        if ilu_envs.VLLM_ILU_FP8_BLOCK_SCALED_NATIVE:
            self._fp8_qa_prequant_ok = False
            self._fp8_h_prequant_ok = False
            self._int8_qa_prequant_ok = False
            return
        iv30 = is_ivcore30()
        # Only enable placeholder-view FP8 prequant when every downstream
        # consumer actually reads ``_PREQUANT_LOCAL`` (excludes e.g.
        # ``--linear-backend emulation`` whose weights may still be e4m3).
        self._fp8_qa_prequant_ok = (
            iv30
            and uses_fp8_activation_prequant(self.q_b_proj)
            and (
                self.indexer is None or uses_fp8_activation_prequant(self.indexer.wq_b)
            )
        )
        self._fp8_h_prequant_ok = (
            iv30
            and uses_fp8_activation_prequant(self.fused_qkv_a_proj)
            and self.indexer is not None
            and uses_fp8_activation_prequant(self.indexer.wk)
        )
        qb_int8 = (
            getattr(getattr(self.q_b_proj, "weight", None), "dtype", None) == torch.int8
        )
        wqb_int8 = (
            self.indexer is None
            or getattr(getattr(self.indexer.wq_b, "weight", None), "dtype", None)
            == torch.int8
        )
        self._int8_qa_prequant_ok = (not iv30) and qb_int8 and wqb_int8

    @staticmethod
    def _can_use_fused_kv_up(x: torch.Tensor, w: torch.Tensor) -> bool:
        return (
            ilu_envs.VLLM_ILU_GLM_DSA_FUSED_KV_UP
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and 1 <= x.shape[0] <= 48
            and x.stride(2) == 1
            and (x.stride(0) & 7) == 0
            and (x.stride(1) & 7) == 0
            and (x.shape[2] & 63) == 0
            and x.shape[2] <= 512
            and (w.shape[1] & 15) == 0
            and is_ivcore30()
        )

    def _k_up_proj(self, q_nope: torch.Tensor) -> torch.Tensor:
        proj = self.kv_b_proj
        if hasattr(proj, "W_UK_FP8"):
            import ixformer.inference.functions as ixf_ops

            if self._can_use_fused_kv_up(q_nope, proj.W_UK_FP8) and hasattr(
                ixf_ops, "hy4_kv_up_gate"
            ):
                logger.info_once("GLM-Loop DSA fused hy4_kv_up_gate active (T<=48)")
                return ixf_ops.hy4_kv_up_gate(q_nope, proj.W_UK_FP8, proj.W_UK_S)
            a, a_s = ixf_ops.fp8_grouped_per_token_quant(q_nope, self.heads)
            return ixf_ops.fp8_per_channel_einsum(a, proj.W_UK_FP8, a_s, proj.W_UK_S)
        # Write directly into token-major contiguous layout (zero copy downstream).
        out = q_nope.new_empty((q_nope.shape[0], self.heads, self.kv_rank))
        torch.bmm(q_nope.transpose(0, 1), proj.W_UK_T, out=out.transpose(0, 1))
        return out

    def _v_up_proj(self, latent: torch.Tensor) -> torch.Tensor:
        proj = self.kv_b_proj
        if hasattr(proj, "W_UV_FP8"):
            import ixformer.inference.functions as ixf_ops

            if self._can_use_fused_kv_up(latent, proj.W_UV_FP8) and hasattr(
                ixf_ops, "hy4_kv_up_gate"
            ):
                logger.info_once(
                    "GLM-Loop DSA fused hy4_kv_up_gate V_UP active (T<=48)"
                )
                return ixf_ops.hy4_kv_up_gate(latent, proj.W_UV_FP8, proj.W_UV_S)
            a, a_s = ixf_ops.fp8_grouped_per_token_quant(latent, self.heads)
            return ixf_ops.fp8_per_channel_einsum(a, proj.W_UV_FP8, a_s, proj.W_UV_S)
        # Write directly into token-major contiguous [T, H, V] (zero copy for o_proj!).
        out = latent.new_empty((latent.shape[0], self.heads, self.value))
        torch.bmm(latent.transpose(0, 1), proj.W_UV, out=out.transpose(0, 1))
        return out

    @eager_break_during_capture
    def _indexer_and_attn_eager(
        self,
        hidden: torch.Tensor,
        qr_in: torch.Tensor,
        q_nope: torch.Tensor,
        c_raw: torch.Tensor,
        pe: torch.Tensor,
        q_pe: torch.Tensor,
        cos_sin: torch.Tensor | None,
        cos_sin_fp32: torch.Tensor | None,
        token_pos: torch.Tensor | None,
        latent_out: torch.Tensor,
    ) -> None:
        """Run indexer and sparse MLA in one eager break under PIECEWISE CUDA graphs."""
        local_step = GlmLoopAttentionStep(
            cos_sin,
            cos_sin=cos_sin,
            cos_sin_fp32=cos_sin_fp32,
            token_pos=token_pos,
        )
        if self.indexer is not None and not self.skip_topk:
            self.indexer(hidden, qr_in, local_step)
            local_step.invalidate_topk_buffer(self.indexer.topk_indices)
        res = self.attn(
            q_nope,
            c_raw,
            pe,
            local_step,
            q_pe=q_pe,
            kv_rms_weight=self.kv_a_layernorm.weight,
            kv_rms_eps=float(self.kv_a_layernorm.variance_epsilon),
            apply_rope=True,
        )
        latent_out.copy_(res)

    def forward(self, hidden, step):
        tokens = hidden.shape[0]
        use_cuda = hidden.is_cuda
        if use_cuda:
            self._check_prequant_caps()

        cap = BreakableCUDAGraphCapture.current()
        use_breakable_break = (
            cap is not None
            and cap._capturing
            and not getattr(cap, "_ilu_loop_break_only", False)
            and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
        )
        # Under PIECEWISE breakable capture, ``self.indexer`` executes inside
        # ``_indexer_and_attn_eager`` after the ``finally`` block unregisters
        # prequant entries — and on CUDA graph replay Python registration never
        # re-runs. Materialize real ``q_a_layernorm(qr_raw)`` into ``qr_in``
        # instead of passing an un-normed ``qr_key`` placeholder view.
        run_indexer_in_eager_break = (
            use_breakable_break and self.indexer is not None and not self.skip_topk
        )

        h_registered = False
        qr_key = None
        try:
            if (
                use_cuda
                and self._fp8_h_prequant_ok
                and not run_indexer_in_eager_break
                and tokens >= _PREQUANT_MIN_M
                and hidden.is_contiguous()
                and hidden.dtype == torch.bfloat16
                and lookup_activation_prequant(hidden) is None
            ):
                import ixformer.inference.functions as ixf_ops

                h_fp8, h_scale = ixf_ops.fp8_per_token_dynamic_scaled(hidden)
                register_activation_prequant(hidden, h_fp8, h_scale)
                h_registered = True

            qkv = unquantized_linear(self.fused_qkv_a_proj, hidden)
            qr_raw, c_raw, pe = qkv.split((self.q_rank, self.kv_rank, self.rope), -1)

            if (
                use_cuda
                and self._fp8_qa_prequant_ok
                and not run_indexer_in_eager_break
                and tokens >= 1
                and qr_raw.dtype == torch.bfloat16
                and qr_raw.stride(-1) == 1
            ):
                import ixformer.inference.functions as ixf_ops

                qr_fp8, qr_scale = ixf_ops.fp8_per_token_dynamic_scaled(
                    qr_raw,
                    rms_weight=self.q_a_layernorm.weight,
                    rms_eps=float(self.q_a_layernorm.variance_epsilon),
                )
                qr_key = qkv.view(-1)[: tokens * self.q_rank].view(tokens, self.q_rank)
                register_activation_prequant(qr_key, qr_fp8, qr_scale)
                qr_in = qr_key
            elif (
                use_cuda
                and self._int8_qa_prequant_ok
                and tokens >= 1
                and qr_raw.dtype == torch.bfloat16
                and (self.q_rank % 8) == 0
            ):
                import ixformer.inference.functions as ixf_ops

                qr_int8, qr_norm, _, qr_scale = ixf_ops.residual_rmsnorm_with_quant(
                    qr_raw,
                    self.q_a_layernorm.weight.data,
                    residual=None,
                    eps=float(self.q_a_layernorm.variance_epsilon),
                    return_normed=True,
                )
                qr_key = qr_norm
                register_activation_prequant(qr_key, qr_int8, qr_scale)
                qr_in = qr_norm
            else:
                qr_in = self.q_a_layernorm(qr_raw)
                if (
                    use_cuda
                    and self.indexer is not None
                    and not self.skip_topk
                    and self._fp8_qa_prequant_ok
                    and 1 <= tokens < _PREQUANT_MIN_M
                    and qr_in.is_contiguous()
                    and qr_in.dtype == torch.bfloat16
                    and (self.q_rank % 64) == 0
                ):
                    import ixformer.inference.functions as ixf_ops

            q = unquantized_linear(self.q_b_proj, qr_in).view(
                tokens, self.heads, self.nope + self.rope
            )
            q_nope, q_pe = q.split((self.nope, self.rope), -1)

            if (
                not use_breakable_break
                and self.indexer is not None
                and not self.skip_topk
            ):
                self.indexer(hidden, qr_in, step)
                step.invalidate_topk_buffer(self.indexer.topk_indices)
        finally:
            if qr_key is not None:
                unregister_activation_prequant(qr_key)
            if h_registered:
                unregister_activation_prequant(hidden)

        q_nope = self._k_up_proj(q_nope)

        if use_breakable_break:
            latent = q_nope.new_empty((tokens, self.heads, self.kv_rank))
            self._indexer_and_attn_eager(
                hidden,
                qr_in,
                q_nope,
                c_raw,
                pe,
                q_pe,
                step.cos_sin,
                step.cos_sin_fp32,
                step.token_pos,
                latent,
            )
        else:
            latent = self.attn(
                q_nope,
                c_raw,
                pe,
                step,
                q_pe=q_pe,
                kv_rms_weight=self.kv_a_layernorm.weight,
                kv_rms_eps=float(self.kv_a_layernorm.variance_epsilon),
                apply_rope=True,
            )

        output = self._v_up_proj(latent)

        o_in = output.reshape(tokens, self.heads * self.value)
        out = row_parallel_fp8_block_scaled_fp32(
            self.o_proj, o_in, out_dtype=output.dtype
        )
        if out is None:
            out = unquantized_linear(self.o_proj, o_in)
        return out
