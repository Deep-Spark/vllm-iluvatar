# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash compressed MLA KV cache (i4g32 / i8g64) support.

Unlike DeepSeek-V4.1, GLM-5.3-Flash has 12 independent MLA layers (11 main +
1 MTP) with zero cross-layer KV sharing, NoPE latents (``qk_rope_head_dim=0``,
``kv_lora_rank=512``), ``index_kpool=4``, and 34 hybrid KDA (Mamba) layers.

Accordingly, this module:
  * writes compressed KV pages directly via ``ixformer`` ``quantize_paged_kv``,
  * reads via ``global_pool_indices(..., expand=False)`` + ``quantized_sparse_mla(..., kpool=4)``
    (with automatic fallback to ``expand=True`` on legacy ``ixformer`` builds),
    using fused on-the-fly in-register/SMEM dequantization (no BF16 restore
    workspace materialization),
  * computes exact hybrid KDA vs compressed-MLA ``block_size`` lower bounds so
    D-side attention blocks avoid Mamba page-alignment padding waste.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from math import ceil, lcm
from types import MethodType
from typing import TYPE_CHECKING, Any

import ixformer.inference.functions as ixfops
import torch
import vllm.envs as vllm_envs
from vllm.logger import init_logger
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.models.glm5next.state_layout import is_glm5next_config
from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
    IluFlashMLASparseBackend,
)
from vllm_iluvatar.v1.worker.gpu.compressed_kv_policy import (
    CompressedKVPolicy,
    raw_generic_compressed_kv_format_name,
    register_compressed_kv_policy,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheSpec

logger = init_logger(__name__)

_GLM5NEXT_MODEL_TYPES = ("glm5_next", "glm5_next_text")
_FAST_HEAD_MULTIPLE = 32
_PREFILL_DEQUANT_MIN_TOKENS = 64
_PREFILL_DEQUANT_SUPPORTED_HEADS = (16, 32, 64)


def _prefill_dequant_enabled() -> bool:
    return bool(ilu_envs.VLLM_ILU_GLM5_COMPRESSED_PREFILL_DEQUANT)


def _decode_kpool4_enabled() -> bool:
    return bool(ilu_envs.VLLM_ILU_GLM5_COMPRESSED_DECODE_KPOOL4)


_QMLA_KPOOL_CHECKED_FN: Any = None
_QMLA_KPOOL_SUPPORTED: bool = False


def _quantized_sparse_mla_supports_kpool(fn: Any) -> bool:
    global _QMLA_KPOOL_CHECKED_FN, _QMLA_KPOOL_SUPPORTED
    if fn is not _QMLA_KPOOL_CHECKED_FN:
        try:
            _QMLA_KPOOL_SUPPORTED = "kpool" in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            _QMLA_KPOOL_SUPPORTED = False
        _QMLA_KPOOL_CHECKED_FN = fn
    return _QMLA_KPOOL_SUPPORTED


def is_glm5next_compressed_model(vllm_config: Any) -> bool:
    """Match GLM-5.3-Flash by architectures or HF model_type."""
    if vllm_config is None:
        return False
    if is_glm5next_config(vllm_config):
        return True
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return False
    hf = getattr(model_config, "hf_text_config", None)
    if hf is None:
        hf = getattr(model_config, "hf_config", None)
    hf = getattr(hf, "text_config", hf)
    model_type = getattr(hf, "model_type", None)
    return isinstance(model_type, str) and model_type in _GLM5NEXT_MODEL_TYPES


def _glm5next_compressed_mla_unmet_reason(vllm_config: Any) -> str | None:
    model_config = getattr(vllm_config, "model_config", None)
    if getattr(model_config, "dtype", None) != torch.bfloat16:
        return (
            f"requires model dtype=bfloat16, got {getattr(model_config, 'dtype', None)}"
        )
    cache_config = getattr(vllm_config, "cache_config", None)
    cache_dtype = getattr(cache_config, "cache_dtype", "auto")
    if cache_dtype not in ("auto", "bfloat16"):
        return f"requires --kv-cache-dtype auto/bfloat16, got {cache_dtype!r}"
    attn_config = getattr(vllm_config, "attention_config", None)
    if getattr(attn_config, "hisparse_config", None) is not None:
        return "does not support HiSparse"
    if (
        vllm_envs.VLLM_ILU_FLASH_ATTN_QUANT_TYPE
        or vllm_envs.VLLM_ILU_MLA_ATTN_QUANT_TYPE
    ):
        return "cannot be combined with legacy VLLM_ILU_*_QUANT_TYPE"
    from vllm_iluvatar.models.glm5next.attention import (
        glm5next_fp8_attn_enabled_for_config,
    )

    if glm5next_fp8_attn_enabled_for_config(vllm_config):
        return "cannot be combined with GLM5Next FP8 MLA"

    hf_text = getattr(model_config, "hf_text_config", None)
    if hf_text is None:
        hf_text = getattr(model_config, "hf_config", None)
    hf_text = getattr(hf_text, "text_config", hf_text)
    if (
        getattr(hf_text, "qk_rope_head_dim", None) != 0
        or getattr(hf_text, "kv_lora_rank", None) != 512
        or getattr(hf_text, "index_kpool", None) != 4
        or getattr(hf_text, "index_topk", None) is None
    ):
        return (
            "requires NoPE sparse MLA (qk_rope_head_dim=0, kv_lora_rank=512, "
            "index_kpool=4, index_topk!=None)"
        )
    return None


def glm5next_main_kv_format():
    """Resolve GLM-5.3-Flash compressed KV format from the generic env var only."""
    value = raw_generic_compressed_kv_format_name()
    if value == "none":
        return None
    from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_format import (
        resolve_quant_format,
    )

    return resolve_quant_format(value)


def glm5next_compressed_mla_enabled_for_config(
    vllm_config: Any,
    *,
    strict: bool = False,
) -> bool:
    """Single-source-of-truth config predicate for GLM-5.3-Flash i4g32/i8g64 MLA."""
    if not is_glm5next_compressed_model(vllm_config):
        return False
    fmt = glm5next_main_kv_format()
    if fmt is None:
        return False
    reason = _glm5next_compressed_mla_unmet_reason(vllm_config)
    if reason is not None:
        if strict:
            raise ValueError(
                f"GLM5Next compressed MLA KV ({fmt.name}) is unavailable: {reason}"
            )
        return False
    return True


@dataclass(frozen=True)
class Glm5NextHybridSizing:
    """Exact byte-level hybrid sizing summary for GLM-5.3-Flash compressed KV.

    Upstream ``_get_kv_cache_groups_glm5_next`` aliases each KDA/Mamba layer's
    state page 1-to-1 onto a single MLA layer's page, so every logical block
    must satisfy ``block_size * mla_bytes_per_token >= single_kda_bytes``.
    """

    align_unit: int
    min_block_size: int
    single_kda_bytes: int
    mla_bytes_per_token: int
    num_mla_layers: int

    def fits_mamba_page(self, block_size: int) -> bool:
        return block_size * self.mla_bytes_per_token >= self.single_kda_bytes

    def mamba_padding_ratio(self, block_size: int) -> float:
        mla_page = block_size * self.mla_bytes_per_token
        if mla_page <= self.single_kda_bytes or self.single_kda_bytes <= 0:
            return 0.0
        return (mla_page - self.single_kda_bytes) / self.single_kda_bytes


def _count_glm5next_mla_layers(vllm_config: Any) -> int:
    model_config = getattr(vllm_config, "model_config", None)
    hf = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    hf = getattr(hf, "text_config", hf)
    num_layers = int(getattr(hf, "num_hidden_layers", 0) or 0)
    is_kda_fn = getattr(hf, "is_kda_layer", None)
    if callable(is_kda_fn) and num_layers > 0:
        mla_layers = sum(1 for i in range(num_layers) if not is_kda_fn(i))
    else:
        layer_types = getattr(hf, "layer_types", None)
        if layer_types:
            mla_layers = sum(
                1 for kind in layer_types if kind not in ("linear_attention", "kda")
            )
        else:
            full_interval = int(getattr(hf, "full_attention_interval", 4) or 4)
            mla_layers = num_layers // full_interval if num_layers > 0 else 0

    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if spec_cfg is not None and getattr(spec_cfg, "method", None) == "mtp":
        num_mtp = int(getattr(hf, "num_nextn_predict_layers", 1) or 0)
        mla_layers += max(num_mtp, 0)
    return mla_layers


def _estimate_single_kda_layer_bytes(vllm_config: Any) -> int | None:
    """Compute exact per-slot byte size of one KDA/Mamba layer on this TP rank."""
    model_config = getattr(vllm_config, "model_config", None)
    cache_config = getattr(vllm_config, "cache_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if model_config is None or cache_config is None:
        return None
    if not getattr(model_config, "is_hybrid", True):
        return None

    # First try the exact same ModelRegistry + MambaSpec calculation used by
    # vLLM's Platform.update_block_size_for_backend and _get_kv_cache_groups_glm5_next.
    arch = getattr(model_config, "architecture", None)
    if arch:
        try:
            from vllm.model_executor.models.registry import ModelRegistry
            from vllm.v1.kv_cache_interface import MambaSpec

            model_cls, _ = ModelRegistry.resolve_model_cls(
                arch,
                model_config=model_config,
            )
            if hasattr(model_cls, "get_mamba_specs_from_config"):
                specs = model_cls.get_mamba_specs_from_config(vllm_config)
                if specs:
                    return int(max(spec.real_page_size_bytes for spec in specs))
            if hasattr(model_cls, "get_mamba_state_shape_from_config") and hasattr(
                model_cls, "get_mamba_state_dtype_from_config"
            ):
                spec = MambaSpec(
                    shapes=model_cls.get_mamba_state_shape_from_config(vllm_config),
                    dtypes=model_cls.get_mamba_state_dtype_from_config(vllm_config),
                    block_size=-1,
                )
                return int(spec.real_page_size_bytes)
        except Exception:
            pass

    # Fallback formula for unit tests / lightweight mock configs.
    try:
        from vllm.model_executor.layers.mamba.mamba_utils import (
            MambaStateDtypeCalculator,
        )

        dtypes = MambaStateDtypeCalculator.kda_state_dtype(
            model_config.dtype,
            getattr(cache_config, "mamba_cache_dtype", "auto"),
            getattr(cache_config, "mamba_ssm_cache_dtype", "auto"),
        )
        conv_elem = dtypes[0].itemsize
        ssm_elem = dtypes[1].itemsize
    except Exception:
        ssm_str = str(getattr(cache_config, "mamba_ssm_cache_dtype", "auto")).lower()
        conv_elem = 2
        ssm_elem = 2 if ssm_str in ("bfloat16", "float16", "bf16", "fp16") else 4

    hf = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    hf = getattr(hf, "text_config", hf)
    tp = max(int(getattr(parallel_config, "tensor_parallel_size", 1) or 1), 1)
    num_heads = int(
        getattr(hf, "linear_num_key_heads", None)
        or getattr(hf, "num_attention_heads", 0)
        or 0
    )
    head_dim = int(
        getattr(hf, "linear_key_head_dim", None)
        or getattr(hf, "linear_value_head_dim", None)
        or 128
    )
    conv_kernel = int(getattr(hf, "linear_conv_kernel_dim", None) or 4)
    if num_heads <= 0 or num_heads % tp != 0:
        return None
    local_heads = num_heads // tp
    conv_channels = 3 * local_heads * head_dim
    conv_history = max(conv_kernel - 1, 1)
    conv_bytes = conv_channels * conv_history * conv_elem
    ssm_bytes = local_heads * head_dim * head_dim * ssm_elem
    return int(conv_bytes + ssm_bytes)


def compute_glm5next_compressed_hybrid_sizing(
    vllm_config: Any,
    fmt: Any,
    *,
    indexer_align: int = 1,
) -> Glm5NextHybridSizing | None:
    """Compute minimum valid ``block_size`` for GLM-5.3-Flash compressed KV.

    ``_get_kv_cache_groups_glm5_next`` aliases each Mamba/KDA layer 1-to-1 onto
    one MLA layer's page, requiring ``block_size * fmt.payload_bytes(head_dim)
    >= single_kda_bytes`` while keeping ``block_size`` a multiple of
    ``lcm(fmt.rows_per_page(head_dim), indexer_align)``.
    """
    model_config = getattr(vllm_config, "model_config", None)
    hf = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    hf = getattr(hf, "text_config", hf)
    head_dim = int(getattr(hf, "kv_lora_rank", 512) or 512)
    rows_per_page = int(fmt.rows_per_page(head_dim))
    align_unit = lcm(rows_per_page, max(int(indexer_align or 1), 1))

    num_mla = _count_glm5next_mla_layers(vllm_config)
    single_kda = _estimate_single_kda_layer_bytes(vllm_config)
    if num_mla <= 0 or single_kda is None or single_kda <= 0:
        return None

    mla_payload_per_tok = int(fmt.payload_bytes(head_dim))
    if mla_payload_per_tok <= 0:
        return None

    raw_min = ceil(single_kda / mla_payload_per_tok)
    min_block_size = ceil(raw_min / align_unit) * align_unit
    return Glm5NextHybridSizing(
        align_unit=align_unit,
        min_block_size=min_block_size,
        single_kda_bytes=single_kda,
        mla_bytes_per_token=mla_payload_per_tok,
        num_mla_layers=num_mla,
    )


class Glm5NextCompressedMLABackend(IluFlashMLASparseBackend):
    """Compressed NoPE MLA backend negotiating 256-row (i4g32) or 128-row (i8g64) pages."""

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        storage = getattr(kv_cache_spec, "storage_block_size", None)
        if isinstance(storage, int) and storage > 0:
            return [storage]
        fmt = glm5next_main_kv_format()
        if fmt is not None:
            return [fmt.rows_per_page(512)]
        return [64]


def _compressed_mla_scratch(
    device: torch.device,
    capacity: int,
    num_heads: int,
    kv_lora_rank: int,
) -> dict[str, torch.Tensor]:
    """Fixed-address empty SWA placeholders and output buffer shared across layers."""

    def allocate() -> dict[str, torch.Tensor]:
        bufs: dict[str, torch.Tensor] = {
            # Empty SWA placeholders: swa_topk=0 skips SWA kernels cleanly while
            # keeping aligned fixed device addresses for CUDA Graph replay.
            "dummy_swa_cache": torch.zeros(
                (1, 64, 1, kv_lora_rank),
                dtype=torch.bfloat16,
                device=device,
            ),
            "dummy_swa_indices": torch.empty(
                (capacity, 1, 0),
                dtype=torch.int32,
                device=device,
            ),
            "dummy_swa_lens": torch.zeros(
                (capacity,),
                dtype=torch.int32,
                device=device,
            ),
            # quantized_sparse_mla forbids output aliasing q.
            "attn_out": torch.empty(
                (capacity, num_heads, kv_lora_rank),
                dtype=torch.bfloat16,
                device=device,
            ),
        }
        # TP4 on GLM-5.3-Flash has 16 local heads, which misses quantized_sparse_mla's
        # heads % 32 == 0 fast path. Zero-pad Q to 32 heads to stay on plan.fast.
        if num_heads % _FAST_HEAD_MULTIPLE != 0:
            padded_heads = ceil(num_heads / _FAST_HEAD_MULTIPLE) * _FAST_HEAD_MULTIPLE
            bufs["q_pad"] = torch.zeros(
                (capacity, padded_heads, kv_lora_rank),
                dtype=torch.bfloat16,
                device=device,
            )
            bufs["out_pad"] = torch.empty(
                (capacity, padded_heads, kv_lora_rank),
                dtype=torch.bfloat16,
                device=device,
            )
        return bufs

    return current_workspace_manager().get_persistent_resource(
        ("glm5next_compressed_mla", device, capacity, num_heads, kv_lora_rank),
        allocate,
    )


def _compressed_mla_get_kv_cache_spec(
    self, vllm_config: VllmConfig
) -> MLAAttentionSpec:
    """Return packed uint8 MLA spec paired with a compact FP16 scale sideplane."""
    fmt = self.compressed_kv_format
    rows = fmt.rows_per_page(self.head_size)
    return MLAAttentionSpec(
        block_size=vllm_config.cache_config.block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=self.head_size,
        dtype=torch.uint8,
        state_content_bytes=fmt.payload_bytes(self.head_size),
        cache_dtype_str=fmt.name,
        storage_block_size=rows,
        is_index_group_leader=self.indexer is not None,
        non_causal_multi_token_decode=self.non_causal_multi_token_decode,
    )


def _mask_active_block_table(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    max_logical_block: int,
) -> torch.Tensor:
    """Clamp block_table and mask out tail columns beyond each request's seq_len.

    vLLM's block_table may contain stale or pre-allocated non-zero block IDs past
    ceil(seq_len / block_size). Replacing those unused tail slots with each row's
    first active block avoids dequantizing dead blocks and guarantees that
    unique(bt_valid).numel() <= sum_r ceil(seq_lens[r] / block_size).
    """
    bt_clamped = block_table.clamp(min=0, max=max_logical_block)
    num_cols = bt_clamped.shape[1]
    if num_cols <= 1:
        return bt_clamped
    req_active_blks = ((seq_lens + (block_size - 1)) // block_size).clamp(
        min=1, max=num_cols
    )
    col_idx = torch.arange(
        num_cols, device=bt_clamped.device, dtype=req_active_blks.dtype
    )
    valid_mask = col_idx.unsqueeze(0) < req_active_blks.unsqueeze(1)
    return torch.where(valid_mask, bt_clamped, bt_clamped[:, :1])


def _run_active_block_group(
    q: torch.Tensor,
    pool_ids: torch.Tensor,
    req_id_per_token: torch.Tensor,
    bt_valid: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_size: int,
    cache_view: torch.Tensor,
    scales_view: torch.Tensor,
    fmt: Any,
    softmax_scale: float,
    kv_lora_rank: int,
    deq_arena: torch.Tensor,
    slot_arena: torch.Tensor,
    block_offsets: torch.Tensor,
    out: torch.Tensor,
    *,
    precomputed_unique: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Dequantize active physical blocks into contiguous BF16 and run kpool=4 MLA."""
    from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_cache import (
        dequantize_paged_kv,
    )
    from ixformer.inference.functions.models.glm5next import global_pool_indices

    if precomputed_unique is not None:
        uniq_blks, inv = precomputed_unique
    else:
        uniq_blks, inv = torch.unique(bt_valid, return_inverse=True)
    num_uniq = int(uniq_blks.numel())
    local_bt = inv.to(torch.int32)

    num_rows = num_uniq * block_size
    slots = slot_arena[:num_rows]
    torch.add(
        uniq_blks.to(torch.int64).unsqueeze(1) * block_size,
        block_offsets,
        out=slots.view(num_uniq, block_size),
    )
    dst = deq_arena[:num_rows]
    dequantize_paged_kv(cache_view, scales_view, slots, dst, format=fmt)

    phys_pools, topk_lens = global_pool_indices(
        pool_ids,
        req_id_per_token,
        local_bt,
        seq_lens,
        query_start_loc,
        block_size,
        expand=False,
    )
    ixfops.flash_mla_sparse_fwd(
        q=q,
        kv=dst.view(-1, 1, kv_lora_rank),
        indices=phys_pools.view(q.shape[0], 1, -1),
        sm_scale=softmax_scale,
        topk_length=topk_lens,
        output=out,
        kpool=4,
    )


def _try_active_block_prefill_mqa(
    self,
    q: torch.Tensor,
    pool_ids: torch.Tensor,
    cache_view: torch.Tensor,
    scales_view: torch.Tensor,
    attn_metadata,
    fmt: Any,
    ws: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Run active-block BF16 dequant + native kpool=4 flash_mla_sparse_fwd on prefill.

    Returns True if executed, or False to fall back to fused inline quantized_sparse_mla.
    """
    num_tokens = q.shape[0]
    if (
        not _prefill_dequant_enabled()
        or attn_metadata.num_prefills <= 0
        or num_tokens < _PREFILL_DEQUANT_MIN_TOKENS
        or self.num_heads not in _PREFILL_DEQUANT_SUPPORTED_HEADS
        or self.kv_lora_rank != 512
        or torch.cuda.is_current_stream_capturing()
    ):
        return False

    block_size = int(attn_metadata.block_size)
    num_reqs = int(attn_metadata.num_reqs)
    max_seq_len = int(attn_metadata.max_seq_len)
    if block_size <= 0 or num_reqs <= 0 or max_seq_len <= 0:
        return False

    rows_per_page = fmt.rows_per_page(self.kv_lora_rank)
    total_phys_rows = cache_view.shape[0] * rows_per_page
    if total_phys_rows < block_size:
        return False
    max_logical_block = (total_phys_rows // block_size) - 1

    # Partition caller workspace into aligned BF16 row arena + int64 slot arena.
    row_bytes = self.kv_lora_rank * 2
    slot_bytes = 8
    per_block_bytes = block_size * (row_bytes + slot_bytes)
    usable_bytes = ws.numel() - 512
    max_arena_blocks = usable_bytes // per_block_bytes
    max_active_blocks = min(
        ceil(max_seq_len / block_size),
        int(attn_metadata.block_table.shape[1]),
    )
    if max_arena_blocks < max_active_blocks or max_active_blocks <= 0:
        return False

    deq_bytes = max_arena_blocks * block_size * row_bytes
    deq_end = ((deq_bytes + 255) // 256) * 256
    slot_bytes_total = max_arena_blocks * block_size * slot_bytes
    if deq_end + slot_bytes_total > ws.numel():
        max_arena_blocks -= 1
        if max_arena_blocks < max_active_blocks:
            return False
        deq_bytes = max_arena_blocks * block_size * row_bytes
        deq_end = ((deq_bytes + 255) // 256) * 256
        slot_bytes_total = max_arena_blocks * block_size * slot_bytes

    deq_arena = ws[:deq_bytes].view(torch.bfloat16).view(-1, self.kv_lora_rank)
    slot_arena = ws[deq_end : deq_end + slot_bytes_total].view(torch.int64)

    scratch = self._compressed_mla_scratch
    block_offsets = scratch.get("block_offsets")
    if block_offsets is None or block_offsets.shape[1] != block_size:
        block_offsets = torch.arange(
            block_size, dtype=torch.int64, device=q.device
        ).unsqueeze(0)
        scratch["block_offsets"] = block_offsets

    seq_lens = attn_metadata.seq_lens[:num_reqs]
    bt_active = attn_metadata.block_table[:num_reqs, :max_active_blocks]
    bt_masked = _mask_active_block_table(
        bt_active, seq_lens, block_size, max_logical_block
    )
    # Fast path: entire batch fits inside workspace without request splitting.
    # Upper-bound check avoids extra work when num_reqs * max_active_blocks <= max_arena_blocks;
    # otherwise compute unique blocks once and reuse them when the deduplicated batch fits.
    precomputed_unique: tuple[torch.Tensor, torch.Tensor] | None = None
    if num_reqs * max_active_blocks <= max_arena_blocks:
        fits_single = True
    else:
        uniq_blks, inv = torch.unique(bt_masked, return_inverse=True)
        fits_single = int(uniq_blks.numel()) <= max_arena_blocks
        if fits_single:
            precomputed_unique = (uniq_blks, inv)

    if fits_single:
        _run_active_block_group(
            q,
            pool_ids,
            attn_metadata.req_id_per_token[:num_tokens],
            bt_masked,
            seq_lens,
            attn_metadata.query_start_loc[: num_reqs + 1],
            block_size,
            cache_view,
            scales_view,
            fmt,
            self.softmax_scale,
            self.kv_lora_rank,
            deq_arena,
            slot_arena,
            block_offsets,
            out,
            precomputed_unique=precomputed_unique,
        )
        return True

    # Overflow path: split requests into contiguous groups each bounded by max_arena_blocks.
    seq_lens_cpu = seq_lens.tolist()
    qsl_cpu_attr = getattr(attn_metadata, "query_start_loc_cpu", None)
    q_starts_tensor = (
        qsl_cpu_attr
        if qsl_cpu_attr is not None
        else attn_metadata.query_start_loc.cpu()
    )
    q_starts_cpu = q_starts_tensor[: num_reqs + 1].tolist()

    r_start = 0
    while r_start < num_reqs:
        budget = max_arena_blocks
        acc_blks = 0
        r_end = r_start
        grp_max_blks = 1
        while r_end < num_reqs:
            r_blks = min(
                max(ceil(int(seq_lens_cpu[r_end]) / block_size), 1),
                max_active_blocks,
            )
            if r_end > r_start and acc_blks + r_blks > budget:
                break
            acc_blks += r_blks
            if r_blks > grp_max_blks:
                grp_max_blks = r_blks
            r_end += 1

        tok_s = int(q_starts_cpu[r_start])
        tok_e = min(int(q_starts_cpu[r_end]), num_tokens)
        if tok_e > tok_s:
            _run_active_block_group(
                q[tok_s:tok_e],
                pool_ids[tok_s:tok_e],
                attn_metadata.req_id_per_token[tok_s:tok_e] - r_start,
                bt_masked[r_start:r_end, :grp_max_blks],
                seq_lens[r_start:r_end],
                attn_metadata.query_start_loc[r_start : r_end + 1] - tok_s,
                block_size,
                cache_view,
                scales_view,
                fmt,
                self.softmax_scale,
                self.kv_lora_rank,
                deq_arena,
                slot_arena,
                block_offsets,
                out[tok_s:tok_e],
            )
        r_start = r_end
    return True


def _compressed_mla_forward_mqa(
    self,
    q: torch.Tensor,
    kv_c_and_k_pe_cache: torch.Tensor,
    attn_metadata,
    layer,
    kv_cache_scale: torch.Tensor | None = None,
    *,
    backend: str | None = None,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse MLA with active-block prefill dequant (kpool=4) or fused decode dequant."""
    del kv_cache_scale, backend, positions
    num_tokens = q.shape[0]
    if num_tokens == 0:
        return q

    from ixformer.inference.functions.models.deepseek_v41.mla_sparse.common.quantized_sparse_mla import (
        quantized_sparse_mla,
    )
    from ixformer.inference.functions.models.glm5next import global_pool_indices

    fmt = layer.compressed_kv_format
    scales = layer.kv_cache_scales
    workspace_pool = layer.compressed_kv_workspace
    if scales is None or workspace_pool is None:
        raise RuntimeError(
            "GLM5Next compressed MLA layer is missing bound kv_cache_scales "
            "or compressed_kv_workspace"
        )

    assert self.topk_indices_buffer is not None
    selected_pools = attn_metadata.topk_tokens // 4
    pool_ids = self.topk_indices_buffer[:num_tokens, :selected_pools]

    rows_per_page = fmt.rows_per_page(self.kv_lora_rank)
    payload_cols = fmt.payload_bytes(self.kv_lora_rank)
    scale_groups = fmt.scale_groups(self.kv_lora_rank)
    cache_view = kv_c_and_k_pe_cache.view(torch.uint8).view(
        -1, rows_per_page, payload_cols
    )
    scales_view = scales.view(-1, rows_per_page, scale_groups)

    scratch = self._compressed_mla_scratch
    if num_tokens > scratch["attn_out"].shape[0]:
        raise RuntimeError(
            f"GLM5Next compressed MLA staging holds {scratch['attn_out'].shape[0]} "
            f"tokens, got {num_tokens}"
        )

    with workspace_pool.read_scope() as ws:
        out_direct = scratch["attn_out"][:num_tokens]
        if _try_active_block_prefill_mqa(
            self,
            q,
            pool_ids,
            cache_view,
            scales_view,
            attn_metadata,
            fmt,
            ws,
            out_direct,
        ):
            return out_direct

        use_kpool4 = (
            _decode_kpool4_enabled()
            and rows_per_page % 4 == 0
            and _quantized_sparse_mla_supports_kpool(quantized_sparse_mla)
        )
        phys_rows, topk_lens = global_pool_indices(
            pool_ids,
            attn_metadata.req_id_per_token,
            attn_metadata.block_table,
            attn_metadata.seq_lens,
            attn_metadata.query_start_loc,
            attn_metadata.block_size,
            expand=not use_kpool4,
        )

        swa_cache = scratch["dummy_swa_cache"]
        swa_indices = scratch["dummy_swa_indices"][:num_tokens]
        swa_lens = scratch["dummy_swa_lens"][:num_tokens]
        comp_indices = phys_rows.view(num_tokens, 1, -1)

        use_head_pad = "q_pad" in scratch
        if use_head_pad:
            q_in = scratch["q_pad"][:num_tokens]
            q_in[:, : self.num_heads, :].copy_(q)
            out_full = scratch["out_pad"][:num_tokens]
        else:
            q_in = q
            out_full = out_direct

        qmla_kwargs: dict[str, Any] = {
            "format": fmt,
            "output": out_full.unsqueeze(1),
            "workspace": ws,
        }
        if use_kpool4:
            qmla_kwargs["kpool"] = 4

        quantized_sparse_mla(
            q_in.unsqueeze(1),
            swa_cache,
            swa_indices,
            swa_lens,
            cache_view,
            scales_view,
            comp_indices,
            topk_lens,
            self.softmax_scale,
            **qmla_kwargs,
        )

    if use_head_pad:
        out = scratch["attn_out"][:num_tokens]
        out.copy_(out_full[:, : self.num_heads, :])
        return out
    return out_full


def _compressed_mla_forward_full(
    self,
    layer,
    q: torch.Tensor,
    k_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata,
    output: torch.Tensor,
    positions: torch.Tensor | None = None,
    kv_cache_scale: list[torch.Tensor] | None = None,
    *,
    backend: str | None = None,
) -> torch.Tensor:
    """NoPE sparse MLA forward writing i4g32/i8g64 pages and running fused MLA."""
    del k_pe, kv_cache_scale
    if attn_metadata is None:
        num_toks = q.shape[0]
        _ = torch.empty(
            (num_toks, self.num_heads, self.kv_lora_rank),
            device=k_c_normed.device,
            dtype=k_c_normed.dtype,
        )
        _ = torch.empty((num_toks, 2176), device=k_c_normed.device, dtype=torch.int32)
        return torch.empty(
            output.shape[0],
            self.v_head_dim * self.num_heads,
            device=q.device,
            dtype=q.dtype,
        )

    num_actual_toks = attn_metadata.num_actual_tokens
    if num_actual_toks < output.shape[0]:
        output[num_actual_toks:].zero_()
    if num_actual_toks > 0:
        q_act = q[:num_actual_toks]
        k_act = k_c_normed[:num_actual_toks]
        ql_nope = q_act.new_empty((num_actual_toks, self.num_heads, self.kv_lora_rank))
        self._k_up_proj(q_act, out=ql_nope)

        if kv_cache.numel() > 0:
            from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_cache import (
                quantize_paged_kv,
            )

            fmt = layer.compressed_kv_format
            scales = layer.kv_cache_scales
            if scales is None:
                raise RuntimeError(
                    "GLM5Next compressed MLA write requires bound kv_cache_scales"
                )
            rows_per_page = fmt.rows_per_page(self.kv_lora_rank)
            payload_cols = fmt.payload_bytes(self.kv_lora_rank)
            scale_groups = fmt.scale_groups(self.kv_lora_rank)
            cache_view = kv_cache.view(torch.uint8).view(
                -1, rows_per_page, payload_cols
            )
            scales_view = scales.view(-1, rows_per_page, scale_groups)

            raw_slots = attn_metadata.slot_mapping.flatten()[:num_actual_toks]
            if raw_slots.dtype != torch.int64:
                raw_slots = raw_slots.to(torch.int64)
            # Protect all kernel pages belonging to logical null block 0.
            logical_block_rows = int(layer._compressed_cache_config.block_size)
            safe_slots = torch.where(raw_slots >= logical_block_rows, raw_slots, -1)
            quantize_paged_kv(
                k_act,
                safe_slots,
                cache_view,
                scales_view,
                format=fmt,
            )

        attn_out = self.forward_mqa(
            ql_nope,
            kv_cache,
            attn_metadata,
            layer,
            backend=backend,
            positions=positions,
        )
        output_view = output.view(-1, self.num_heads, self.v_head_dim)
        self._v_up_proj(attn_out, out=output_view[:num_actual_toks])
    return output.view(output.shape[0], self.v_head_dim * self.num_heads)


def install_glm5next_compressed_mla(layer, vllm_config: VllmConfig, fmt: Any) -> None:
    """Attach compressed KV spec, backend, and fused forward hooks to one MLA layer."""
    impl = layer.impl
    if (
        layer.head_size != 512
        or layer.kv_lora_rank != 512
        or getattr(impl, "qk_rope_head_dim", 0) != 0
    ):
        raise ValueError(
            "GLM5Next compressed MLA requires NoPE head_size=kv_lora_rank=512, "
            f"got head_size={layer.head_size}, kv_lora_rank={layer.kv_lora_rank}, "
            f"qk_rope_head_dim={getattr(impl, 'qk_rope_head_dim', None)}"
        )
    if impl._indexer is not None and not getattr(
        impl._indexer, "compact_pool_indices", False
    ):
        raise ValueError(
            "GLM5Next compressed MLA requires compact_pool_indices=True on kpool=4 indexer"
        )

    logger.info_once(
        "GLM5Next compressed MLA installed: format=%s, heads=%d, page_rows=%d",
        fmt.name,
        impl.num_heads,
        fmt.rows_per_page(layer.head_size),
    )

    if layer.attn_backend is IluFlashMLASparseBackend:
        layer.attn_backend = Glm5NextCompressedMLABackend

    layer.compressed_kv_format = fmt
    layer.kv_cache_scales = None
    layer.compressed_kv_workspace = None
    layer._compressed_cache_config = vllm_config.cache_config
    layer.kv_cache_dtype = fmt.name
    impl.kv_cache_dtype = fmt.name

    device = torch.device(
        vllm_config.device_config.device_type, torch.cuda.current_device()
    )
    impl._compressed_mla_scratch = _compressed_mla_scratch(
        device,
        vllm_config.scheduler_config.max_num_batched_tokens,
        impl.num_heads,
        impl.kv_lora_rank,
    )

    layer.get_kv_cache_spec = MethodType(_compressed_mla_get_kv_cache_spec, layer)
    impl.forward_full = MethodType(_compressed_mla_forward_full, impl)
    impl.forward_mqa = MethodType(_compressed_mla_forward_mqa, impl)


def _validate_glm5next_compressed_kv_worker(vllm_config: Any) -> None:
    glm5next_compressed_mla_enabled_for_config(vllm_config, strict=True)


register_compressed_kv_policy(
    CompressedKVPolicy(
        name="glm5next",
        matches=is_glm5next_compressed_model,
        raw_format_name=lambda _cfg: raw_generic_compressed_kv_format_name(),
        resolve_format=lambda _cfg: glm5next_main_kv_format(),
        compact_scales=True,
        validate_worker=_validate_glm5next_compressed_kv_worker,
        retained_mapper_bytes=lambda _cfg: 0,
    )
)
