# SPDX-License-Identifier: Apache-2.0
"""Iluvatar Flash Attention backend metadata.
Corresponds to: vllm/v1/attention/backends/flash_attn.py
Baseline: v0.31.0 (db9527a468)
Why: Iluvatar optimized flash attention kernels.
How: Reuse the official ``FLASH_ATTN`` enum member via platform backend
     registration.
Scope: always enabled if a model contains Attention Module.
Remove: No.
"""

import copy
import os
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

import ixformer.inference.functions as ixf_ops
import numpy as np
import torch
import vllm.envs as envs
from ixformer.contrib.vllm_flash_attn import (
    flash_attn_varlen_func,
    flash_attn_varlen_int8_func,
    flash_attn_with_kvcache,
    merge_attn_states,
)
from ixformer.inference.functions import flash_attn_unpad_with_kvcache_fp8
from vllm import _custom_ops as ops  # type: ignore[import]
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_dcp_world_size_and_rank,
)
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.fa_utils import is_flash_attn_varlen_func_available
from vllm.v1.attention.backends.utils import (
    get_dcp_local_seq_lens,
    split_decodes_and_prefills,
)
from vllm.v1.attention.ops.dcp import cp_lse_ag_out_rs, dcp_a2a_lse_reduce
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    CrossAttentionSpec,
    KVCacheSpec,
    KVQuantMode,
    SlidingWindowSpec,
    iter_layer_specs,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_iluvatar.ilu_util.arch import is_ivcore30
from vllm_iluvatar.v1.attention.ilu_static_quant import (
    FP8StaticQuantManager,
    StaticQuantManager,
    load_static_fp8_qkv_scales,
)

logger = init_logger(__name__)


@dataclass
class _PrefillKVScratch:
    stream: torch.cuda.Stream
    key: torch.Tensor
    value: torch.Tensor


_PREFILL_KV_GATHER_SCRATCH: dict[torch.device, _PrefillKVScratch] = {}
_PREFILL_KV_GATHER_MIN_QUERY_HEADS = 3072 * 12
_PREFILL_KV_GATHER_MAX_TOKENS = 131072
_PREFILL_KV_GATHER_MAX_TOKEN_HEADS = 524288


def _prefill_kv_scratch(
    device: torch.device, rows: int, heads: int
) -> _PrefillKVScratch | None:
    """Reuse buffers only on the stream that enqueues gather and attention."""
    stream = torch.cuda.current_stream(device)
    scratch = _PREFILL_KV_GATHER_SCRATCH.get(device)
    if scratch is not None:
        if scratch.stream != stream:
            return None
        if scratch.key.shape[0] >= rows and scratch.key.shape[1] == heads:
            return scratch
        # Drop both references before growing. Work on this stream is ordered.
        del _PREFILL_KV_GATHER_SCRATCH[device]
        del scratch

    capacity = min(
        cdiv(rows, 4096) * 4096,
        _PREFILL_KV_GATHER_MAX_TOKENS,
        _PREFILL_KV_GATHER_MAX_TOKEN_HEADS // heads,
    )
    shape = (capacity, heads, 256)
    # Check the entire new K/V pair only on allocation. The allocator may
    # still be holding the smaller blocks, or another caller may hold a view.
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if 2 * capacity * heads * 256 * torch.bfloat16.itemsize > free_bytes:
        return None
    try:
        key = torch.empty(shape, dtype=torch.bfloat16, device=device)
        value = torch.empty_like(key)
    except torch.cuda.OutOfMemoryError:
        # Free memory can change after the check. Do not publish a partial pair.
        return None
    scratch = _PrefillKVScratch(stream, key, value)
    _PREFILL_KV_GATHER_SCRATCH[device] = scratch
    return scratch


def _maybe_gather_paged_kv_for_prefill(
    *,
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool,
    alibi_slopes: torch.Tensor | None,
    sinks: torch.Tensor | None,
    window_size: tuple[int, int] | list[int] | None,
    block_table: torch.Tensor | None,
    softcap: float | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Gather paged BF16 D=256 KV into contiguous varlen buffers on ivcore30.

    Returns ``(k_varlen, v_varlen)`` when every safety and profitability guard
    matches, or ``None`` to fall back to the paged ``flash_attn_varlen_func``.
    """
    if (
        block_table is None
        or cu_seqlens_k is None
        or not causal
        or alibi_slopes is not None
        or sinks is not None
        or softcap not in (0.0, None)
        or window_size not in ((-1, -1), [-1, -1], None)
        or not is_ivcore30()
        or not callable(getattr(ixf_ops, "gather_paged_kv", None))
    ):
        return None

    max_q = int(max_seqlen_q)
    max_k = int(max_seqlen_k)
    if max_q < 1024 or max_k < 4096:
        return None

    if (
        q.ndim != 3
        or not q.is_cuda
        or q.dtype != torch.bfloat16
        or key_cache.ndim != 4
        or value_cache.shape != key_cache.shape
        or key_cache.device != q.device
        or value_cache.device != q.device
        or key_cache.dtype != torch.bfloat16
        or value_cache.dtype != torch.bfloat16
        or key_cache.shape[3] != 256
        or q.shape[2] != 256
    ):
        return None

    if torch.cuda.is_current_stream_capturing():
        return None

    if not (2 <= cu_seqlens_q.numel() <= 9):
        return None
    batch_sz = int(cu_seqlens_q.numel()) - 1

    if (
        cu_seqlens_k.ndim != 1
        or cu_seqlens_k.numel() != batch_sz + 1
        or cu_seqlens_k.dtype != torch.int32
        or not cu_seqlens_k.is_contiguous()
        or cu_seqlens_k.device != q.device
        or (cu_seqlens_k.data_ptr() & 3) != 0
    ):
        return None

    if (
        block_table.ndim != 2
        or block_table.shape[0] < batch_sz
        or block_table.dtype != torch.int32
        or not block_table.is_contiguous()
        or block_table.device != q.device
        or (block_table.data_ptr() & 3) != 0
    ):
        return None

    hq = int(q.shape[1])
    hkv = int(key_cache.shape[1])
    block_size = int(key_cache.shape[2])
    if hkv <= 0 or (hq % hkv) != 0 or block_size <= 0 or (block_size % 32) != 0:
        return None
    g = hq // hkv
    # Aggregating across the batch avoids dispatching on a padded maximum.
    # At 12 query heads the extra gather pays off from ~3K query rows.
    if (g & (g - 1)) == 0 or q.shape[0] * hq < _PREFILL_KV_GATHER_MIN_QUERY_HEADS:
        return None

    need_kv = batch_sz * max_k
    if (
        need_kv <= 0
        or need_kv > _PREFILL_KV_GATHER_MAX_TOKENS
        or need_kv * hkv > _PREFILL_KV_GATHER_MAX_TOKEN_HEADS
    ):
        return None

    if (
        (key_cache.data_ptr() & 15) != 0
        or (value_cache.data_ptr() & 15) != 0
        or key_cache.stride(3) != 1
        or value_cache.stride(3) != 1
        or any(s < 0 or (s & 7) != 0 for s in key_cache.stride()[:3])
        or any(s < 0 or (s & 7) != 0 for s in value_cache.stride()[:3])
    ):
        return None

    scratch = _prefill_kv_scratch(q.device, need_kv, hkv)
    if scratch is None:
        return None
    k_out = scratch.key[:need_kv]
    v_out = scratch.value[:need_kv]
    bt = block_table[:batch_sz]
    ixf_ops.gather_paged_kv(
        key_cache,
        value_cache,
        bt,
        cu_seqlens_k,
        max_k,
        k_out=k_out,
        v_out=v_out,
    )
    return k_out, v_out


def _is_dflash_family(speculative_config) -> bool:
    """DSpark inherits the DFlash speculator's draft attention behavior."""
    return getattr(speculative_config, "method", None) in ("dflash", "dspark")


def _infer_is_prefilling(
    common_attn_metadata: CommonAttentionMetadata,
) -> torch.Tensor:
    """Infer prefill phase when a caller drops ``is_prefilling``.

    Non-causal PrefixLM disables chunked prefill and prefix caching, so a
    fresh prompt has no prior KV context (``seq_len <= query_len``) while a
    decode or verification row has prior context (``seq_len > query_len``).
    """
    inferred = torch.zeros(common_attn_metadata.num_reqs, dtype=torch.bool)
    seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
    if seq_lens_cpu is None:
        return inferred
    query_lens_cpu = (
        common_attn_metadata.query_start_loc_cpu[1:]
        - common_attn_metadata.query_start_loc_cpu[:-1]
    )
    n = min(len(inferred), len(query_lens_cpu), len(seq_lens_cpu))
    inferred[:n] = (query_lens_cpu[:n] > 0) & (seq_lens_cpu[:n] <= query_lens_cpu[:n])
    return inferred


def _split_attention_batch(
    common_attn_metadata: CommonAttentionMetadata,
    decode_threshold: int,
    require_uniform: bool,
    route_non_causal: bool = False,
    treat_short_extends_as_decodes: bool = True,
) -> tuple[int, int, int, int]:
    """Send non-causal DFlash-family draft queries to the paged-varlen path.

    Other ``causal=False`` producers, such as cached cross attention, keep the
    regular decode/prefill split and its graph-stable decode metadata.
    Non-causal PrefixLM specs pass ``treat_short_extends_as_decodes=False`` and
    ``require_uniform=False`` under multi-token decode so short prompts
    (``is_prefilling=True``) stay on the non-causal prefill path while
    multi-token speculative verification (``is_prefilling=False``), including
    non-uniform draft lengths, stays on the causal decode path.
    """
    if route_non_causal and common_attn_metadata.causal is False:
        return (
            0,
            common_attn_metadata.num_reqs,
            0,
            common_attn_metadata.num_actual_tokens,
        )
    if not treat_short_extends_as_decodes:
        is_prefilling = common_attn_metadata.is_prefilling
        if is_prefilling is None:
            common_attn_metadata = common_attn_metadata.replace(
                is_prefilling=_infer_is_prefilling(common_attn_metadata)
            )
        elif len(is_prefilling) < common_attn_metadata.num_reqs:
            padded = torch.zeros(
                common_attn_metadata.num_reqs,
                dtype=torch.bool,
                device=is_prefilling.device,
            )
            padded[: len(is_prefilling)] = is_prefilling
            common_attn_metadata = common_attn_metadata.replace(is_prefilling=padded)
    return split_decodes_and_prefills(
        common_attn_metadata,
        decode_threshold=decode_threshold,
        require_uniform=require_uniform,
        treat_short_extends_as_decodes=treat_short_extends_as_decodes,
    )


def _maybe_symmetrize_window(
    window: tuple[int, int] | None,
    causal: bool,
) -> tuple[int, int] | None:
    """Make a causal sliding window ``(w, 0)`` symmetric ``(w, w)`` when attention
    is non-causal, so bidirectional queries attend in both directions. Leaves
    full-attention ``(-1, -1)`` and already-symmetric windows untouched.
    """
    if window is not None and window[0] >= 0 and window[1] == 0 and causal is False:
        return (window[0], window[0])
    return window


_PAGED_ATTENTION_MTP_MAX_QUERY_LEN = 8


def _needs_varlen_decode(
    head_size: int,
    num_queries_per_kv: int,
    max_query_len: int,
    alibi_slopes: torch.Tensor | None,
    logits_soft_cap: float,
    sinks: torch.Tensor | None = None,
    uniform_query_len: bool = True,
) -> bool:
    """Use paged varlen when cuInfer's kvcache/MTP decode kernels cannot run.

    ``head_size >= 512`` is outside cuInfer's kvcache coverage, and
    ``paged_attention_mtp`` (``cuInferPageAttentionV7``) only supports
    uniform multi-token queries with ``max_query_len <= 8``,
    ``num_queries_per_kv * max_query_len > 4``, and no attention sinks.
    """
    if head_size >= 512:
        return True
    if max_query_len <= 1:
        return False
    # Keep ALiBi and logit softcap on paged_attention_mtp so it rejects them.
    # Varlen softcap is applied after the output, and V300 IxAttn varlen does
    # not support ALiBi.
    if alibi_slopes is not None or logits_soft_cap:
        return False
    return (
        not uniform_query_len
        or max_query_len > _PAGED_ATTENTION_MTP_MAX_QUERY_LEN
        or num_queries_per_kv * max_query_len <= 4
        or sinks is not None
    )


def get_flash_attn_version(
    requires_alibi: bool = False,
    head_size: int | None = None,
    head_size_v: int | None = None,
    has_sinks: bool = False,
) -> int | None:
    return None


def flash_attn_supports_sinks() -> bool:
    return True


class QueryLenSupport(Enum):
    """Defines the level of query length support for an attention backend's
    decode pipeline.

    - SINGLE_ONLY: Decode pipeline only supports single-token queries
                   (query_len=1)
    - UNIFORM: Decode pipeline supports uniform multi-token queries
               (all requests must have same query_len > 1)
    - VARLEN: Decode pipeline supports variable-length queries
              (mixed query lengths in same batch)
    """

    SINGLE_ONLY = "single_only"
    UNIFORM = "uniform"
    VARLEN = "varlen"


class IluFlashAttentionBackend(AttentionBackend):
    accept_output_buffer: bool = True
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
    ]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...] | None:
        return (KVCacheLayout.LBHNC,)

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: "KVCacheSpec | None" = None,
    ) -> list[int | MultipleOf]:
        # cuinferFmhaFwdFunc (and the int8 page variant) reject a kernel page
        # outside 16..256 or not a multiple of 16 (CUINFER_STATUS_BAD_PARAM).
        # Hybrid alignment may raise the *manager* block above that (Qwen3-Next
        # GDN page match, e.g. 576). MultipleOf(16) would then adopt 576 as the
        # kernel page and flash_attn_unpad_with_kvcache fails the check.
        # select_common_block_size keeps the manager block and picks the
        # largest divisor in this list (576 -> 64).
        del kv_cache_spec  # select_common_block_size does not pass the spec.
        return [16, 32, 64, 128, 256]

    forward_includes_kv_cache_update: bool = True

    @staticmethod
    def get_name() -> str:
        return "FLASH_ATTN"

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER_DECODER,
        )

    @classmethod
    def supports_per_head_quant_scales(cls) -> bool:
        return False

    @staticmethod
    def get_impl_cls() -> type["IluFlashAttentionImpl"]:
        return IluFlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["IluFlashAttentionMetadataBuilder"]:
        return IluFlashAttentionMetadataBuilder

    @staticmethod
    def get_fp8_dtype_for_flashattn(kv_cache_dtype: str) -> torch.dtype:
        if kv_cache_dtype in ("fp8", "fp8_e4m3"):
            return torch.float8_e4m3fn
        else:
            raise ValueError(f"Unrecognized FP8 dtype: {kv_cache_dtype}")

    SUPPORTED_HEAD_SIZES = (64, 96, 128, 160, 192, 256, 512)

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in cls.SUPPORTED_HEAD_SIZES

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        if kv_cache_dtype is None:
            return True
        return kv_cache_dtype in cls.supported_kv_cache_dtypes

    @classmethod
    def supports_sink(cls) -> bool:
        if not is_flash_attn_varlen_func_available():
            return False
        return flash_attn_supports_sinks()

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability >= DeviceCapability(8, 0)

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if has_sink and device_capability < DeviceCapability(9, 0):
            return "sink not supported on compute capability < 9.0"
        return None


@dataclass
class IluFlashAttentionPrefillMetadata:
    block_table: torch.Tensor
    query_start_loc: torch.Tensor
    key_start_loc: torch.Tensor
    max_query_len: int
    max_seq_len: int | None = None
    dcp_cu_seqlens_k: torch.Tensor | None = None
    max_dcp_context_kv_len: int | None = None


@dataclass
class IluFlashAttentionDecodeMetadata:
    block_table: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    max_query_len: int
    max_decode_seq_len: int
    use_graph: bool
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    uniform_query_len: bool = True


@dataclass
class IluFlashAttentionMetadata:
    num_actual_tokens: int
    max_query_len: int
    query_start_loc: torch.Tensor
    key_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor

    num_decodes: int
    num_decode_tokens: int
    num_prefills: int

    use_cascade: bool
    common_prefix_len: int
    cu_prefix_query_lens: torch.Tensor | None
    prefix_kv_lens: torch.Tensor | None
    suffix_kv_lens: torch.Tensor | None
    cu_prefix_kv_lens: torch.Tensor | None
    cu_suffix_kv_lens: torch.Tensor | None

    max_dcp_context_kv_len: int | None = None
    dcp_context_kv_lens: torch.Tensor | None = None
    dcp_cu_seqlens_k: torch.Tensor | None = None

    scheduler_metadata: torch.Tensor | None = None
    prefix_scheduler_metadata: torch.Tensor | None = None
    max_num_splits: int = 0

    prefill: IluFlashAttentionPrefillMetadata | None = None
    decode: IluFlashAttentionDecodeMetadata | None = None

    causal: bool = True


@triton.jit
def _compact_swa_block_table_kernel(
    src,
    dst,
    seq_lens,
    query_start_loc,
    local_seq_lens,
    SRC_STRIDE: tl.constexpr,
    SRC_WIDTH: tl.constexpr,
    DST_STRIDE: tl.constexpr,
    DST_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    k_len = tl.load(seq_lens + row)
    q_len = tl.load(query_start_loc + row + 1) - tl.load(query_start_loc + row)
    first_key = tl.maximum(0, k_len - q_len - (WINDOW_SIZE - 1))
    first_page = first_key // PAGE_SIZE
    col = tl.arange(0, BLOCK_SIZE)
    page = first_page + col
    live = (q_len > 0) & (page * PAGE_SIZE < k_len)
    block_ids = tl.load(
        src + row * SRC_STRIDE + page,
        mask=(col < DST_WIDTH) & (page < SRC_WIDTH) & live,
        other=0,
    )
    tl.store(dst + row * DST_STRIDE + col, block_ids, mask=col < DST_WIDTH)
    tl.store(
        local_seq_lens + row, tl.where(q_len > 0, k_len - first_page * PAGE_SIZE, 0)
    )


def _swa_block_table_width(
    window_size: int, max_query_len: int, block_size: int
) -> int:
    # The union of the query windows has window_size + max_query_len - 1
    # tokens. Rebasing at a page boundary may keep up to one partial page.
    return cdiv(window_size + max_query_len - 1 + block_size - 1, block_size)


def _compact_swa_block_table(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    compact_table: torch.Tensor,
    block_size: int,
    window_size: int,
) -> torch.Tensor:
    """Exclude fully masked pages and preserve the Q-to-K position offset."""
    local_seq_lens = torch.empty_like(seq_lens)
    width = compact_table.shape[1]
    _compact_swa_block_table_kernel[(seq_lens.numel(),)](
        block_table,
        compact_table,
        seq_lens,
        query_start_loc,
        local_seq_lens,
        block_table.stride(0),
        block_table.shape[1],
        compact_table.stride(0),
        width,
        block_size,
        window_size,
        triton.next_power_of_2(width),
        num_warps=1 if width <= 128 else 4,
    )
    return local_seq_lens


class IluFlashAttentionMetadataBuilder(
    AttentionMetadataBuilder[IluFlashAttentionMetadata]
):
    query_len_support: ClassVar[QueryLenSupport] = QueryLenSupport.UNIFORM
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    supports_update_block_table: bool = True
    reorder_batch_threshold: ClassVar[int] = 1

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: "VllmConfig",
        kv_cache_spec: "AttentionSpec",
    ) -> AttentionCGSupport:
        # V1 dispatches FULL decode CUDA graphs by shape without checking
        # is_prefilling, so a short PrefixLM prompt can replay a captured
        # multi-token causal decode graph with stale cu_seqlens_k.
        if not getattr(vllm_config, "use_v2_model_runner", True) and any(
            getattr(spec, "non_causal", False)
            for spec in iter_layer_specs(kv_cache_spec)
        ):
            return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return cls._cudagraph_support

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.model_config = vllm_config.model_config
        self.parallel_config = vllm_config.parallel_config
        self.cache_config = vllm_config.cache_config
        self.compilation_config = vllm_config.compilation_config
        self.attention_config = vllm_config.attention_config

        self.num_heads_q = self.model_config.get_num_attention_heads(
            self.parallel_config
        )
        self.num_heads_kv = self.model_config.get_num_kv_heads(self.parallel_config)
        self.kv_cache_dtype = kv_cache_spec.dtype
        self.headdim = self.model_config.get_head_size()
        self.block_size = kv_cache_spec.block_size

        self.max_num_splits = 0

        dcp_enabled = (
            getattr(kv_cache_spec, "dcp_sharded", True)
            and self.parallel_config.decode_context_parallel_size > 1
        )
        self.dcp_world_size, self.dcp_rank = get_dcp_world_size_and_rank(dcp_enabled)

        self.cp_kv_cache_interleave_size = (
            self.parallel_config.cp_kv_cache_interleave_size
        )

        self.use_full_cuda_graph = (
            self.compilation_config.cudagraph_mode.has_full_cudagraphs()
        )
        self.max_cudagraph_size = self.compilation_config.max_cudagraph_capture_size
        self.has_spec = (
            self.vllm_config.speculative_config is not None
            and self.vllm_config.speculative_config.num_speculative_tokens is not None
        )
        # Align decode/prefill split threshold with speculative decode query length
        # when backend supports treating spec requests as decode.
        supports_spec_decode = self.query_len_support != QueryLenSupport.SINGLE_ONLY
        self._init_reorder_batch_threshold(
            self.reorder_batch_threshold, supports_spec_decode
        )

        max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.decode_cu_seqlens_q = torch.arange(
            vllm_config.scheduler_config.max_num_seqs + 1,
            dtype=torch.int32,
            device=self.device,
        )
        self.decode_cu_seqlens_k = torch.zeros(
            vllm_config.scheduler_config.max_num_seqs + 1,
            dtype=torch.int32,
            device=self.device,
        )
        # DFlash/DFlash2/DSpark non-causal draft attention uses the paged-varlen
        # path even during decode. Metadata is staged outside the draft FULL
        # graph, so its q/k offsets must keep stable addresses across
        # rebuilds/replay. V2 sets use_non_causal on the draft's attention
        # config only.
        dflash_family = _is_dflash_family(
            vllm_config.speculative_config
        ) and not isinstance(kv_cache_spec, CrossAttentionSpec)
        non_causal_draft = dflash_family and getattr(
            self.attention_config, "use_non_causal", False
        )
        # V1 builds draft metadata with the target's builder and config.
        self._route_non_causal = bool(non_causal_draft) or (
            dflash_family and not getattr(vllm_config, "use_v2_model_runner", True)
        )
        # PrefixLM layers (e.g. PrefillPrefixLMAttention) tag their KV cache
        # spec with non_causal=True and force causal=False on every build.
        # Under multi-token decode, split by is_prefilling without requiring
        # uniform query lengths so short prompts stay on non-causal prefill
        # while all verification requests stay on causal decode.
        self._is_prefix_lm = any(
            getattr(spec, "non_causal", False)
            for spec in iter_layer_specs(kv_cache_spec)
        )
        self.dflash_prefill_buffers = (
            {
                "q": torch.zeros_like(self.decode_cu_seqlens_q),
                "k": torch.zeros_like(self.decode_cu_seqlens_k),
            }
            if non_causal_draft
            else None
        )
        self._fp8_swa_window = None
        if (
            isinstance(kv_cache_spec, SlidingWindowSpec)
            and kv_cache_spec.kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
            and self.dcp_world_size == 1
        ):
            self._fp8_swa_window = kv_cache_spec.sliding_window
            width = _swa_block_table_width(
                self._fp8_swa_window, self.reorder_batch_threshold, self.block_size
            )
            self._fp8_swa_decode_table = torch.empty(
                (max_num_reqs, width), dtype=torch.int32, device=self.device
            )
            # A compact table depends on the source block IDs, so reusing
            # another group's metadata through update_block_table is unsafe.
            self.supports_update_block_table = False
        if self.dcp_world_size > 1:
            self._dcp_context_kv_lens = torch.zeros(
                max_num_reqs,
                dtype=torch.int32,
                device=self.device,
            )
            self._dcp_cu_seqlens_k = torch.zeros(
                max_num_reqs + 1,
                dtype=torch.int32,
                device=self.device,
            )

    def build_for_drafting(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        draft_index: int,
    ) -> IluFlashAttentionMetadata:
        if self._is_prefix_lm and (
            draft_index > 0 or common_attn_metadata.is_prefilling is None
        ):
            is_prefilling = (
                torch.zeros(common_attn_metadata.num_reqs, dtype=torch.bool)
                if draft_index > 0
                else _infer_is_prefilling(common_attn_metadata)
            )
            common_attn_metadata = common_attn_metadata.replace(
                is_prefilling=is_prefilling
            )
        return super().build_for_drafting(common_attn_metadata, draft_index)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> IluFlashAttentionMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        max_query_len = common_attn_metadata.max_query_len
        max_seq_len = common_attn_metadata.max_seq_len
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table_tensor = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping
        causal = common_attn_metadata.causal

        key_start_loc = torch.zeros(num_reqs + 1, dtype=torch.int32, device=self.device)
        torch.cumsum(seq_lens[:num_reqs], dim=0, out=key_start_loc[1:])

        prefix_lm_multi_token = self._is_prefix_lm and self.reorder_batch_threshold > 1
        (
            num_decodes,
            num_prefills,
            num_decode_tokens,
            num_prefill_tokens,
        ) = _split_attention_batch(
            common_attn_metadata,
            decode_threshold=self.reorder_batch_threshold,
            require_uniform=(
                not prefix_lm_multi_token
                and self.query_len_support != QueryLenSupport.VARLEN
            ),
            route_non_causal=self._route_non_causal,
            treat_short_extends_as_decodes=not prefix_lm_multi_token,
        )
        assert num_decodes + num_prefills == num_reqs
        assert num_decode_tokens + num_prefill_tokens == num_actual_tokens

        max_num_splits = 0

        use_cascade = common_prefix_len > 0
        max_dcp_context_kv_len = 0
        dcp_context_kv_lens = None
        dcp_cu_seqlens_k = None

        cu_prefix_query_lens = None
        prefix_kv_lens = None
        suffix_kv_lens = None
        prefix_scheduler_metadata = None
        cu_prefix_kv_lens = None
        cu_suffix_kv_lens = None
        scheduler_metadata = None

        if self.dcp_world_size > 1:
            query_kv_lens = query_start_loc[1:] - query_start_loc[:-1]
            local_context_kv_lens = get_dcp_local_seq_lens(
                seq_lens - query_kv_lens,
                self.dcp_world_size,
                self.dcp_rank,
                self.cp_kv_cache_interleave_size,
            )
            self._dcp_context_kv_lens[:num_reqs] = local_context_kv_lens
            self._dcp_context_kv_lens[num_reqs:] = 0
            dcp_context_kv_lens = self._dcp_context_kv_lens[:num_reqs]

            self._dcp_cu_seqlens_k[0] = 0
            torch.cumsum(
                dcp_context_kv_lens,
                dim=0,
                dtype=torch.int32,
                out=self._dcp_cu_seqlens_k[1 : num_reqs + 1],
            )
            dcp_cu_seqlens_k = self._dcp_cu_seqlens_k[: num_reqs + 1]

            num_partitions = self.dcp_world_size * self.cp_kv_cache_interleave_size
            max_dcp_context_kv_len = (
                (max_seq_len + num_partitions - 1) // num_partitions
            ) * self.cp_kv_cache_interleave_size
        elif use_cascade:
            cu_prefix_query_lens = torch.tensor(
                [0, num_actual_tokens],
                dtype=torch.int32,
                device=self.device,
            )
            prefix_kv_lens = torch.tensor(
                [common_prefix_len], dtype=torch.int32, device=self.device
            )
            suffix_kv_lens = seq_lens[:num_reqs] - common_prefix_len
            cu_prefix_kv_lens = torch.tensor(
                [0, common_prefix_len],
                dtype=torch.int32,
                device=self.device,
            )
            cu_suffix_kv_lens = torch.zeros(
                num_reqs + 1, dtype=torch.int32, device=self.device
            )
            torch.cumsum(suffix_kv_lens, dim=0, out=cu_suffix_kv_lens[1:])

        prefill_metadata = None
        decode_metadata = None
        fp8_swa_window = self._fp8_swa_window

        if num_prefills > 0:
            prefill_table = block_table_tensor[num_decodes:]
            if self.dflash_prefill_buffers is not None:
                prefill_q = self.dflash_prefill_buffers["q"][: num_prefills + 1]
                prefill_k = self.dflash_prefill_buffers["k"][: num_prefills + 1]
                torch.sub(
                    query_start_loc[num_decodes:], num_decode_tokens, out=prefill_q
                )
                torch.sub(
                    key_start_loc[num_decodes:],
                    key_start_loc[num_decodes],
                    out=prefill_k,
                )
            else:
                prefill_q = query_start_loc[num_decodes:] - num_decode_tokens
                prefill_k = key_start_loc[num_decodes:] - key_start_loc[num_decodes]
            prefill_max_k = None
            if fp8_swa_window is not None:
                width = _swa_block_table_width(
                    fp8_swa_window, max_query_len, self.block_size
                )
                if (
                    self.dflash_prefill_buffers is not None
                    and num_decodes == 0
                    and width <= self._fp8_swa_decode_table.shape[1]
                ):
                    # No decode rows in this batch use the decode table, so it
                    # can back the non-causal draft's graph-replayed table.
                    compact_table = self._fp8_swa_decode_table[:num_prefills]
                    width = compact_table.shape[1]
                else:
                    compact_table = prefill_table.new_empty((num_prefills, width))
                prefill_lens = _compact_swa_block_table(
                    prefill_table,
                    seq_lens[num_decodes:],
                    prefill_q,
                    compact_table,
                    self.block_size,
                    fp8_swa_window,
                )
                prefill_k[1:] = prefill_lens.cumsum(0, dtype=torch.int32)
                prefill_table = compact_table
                prefill_max_k = width * self.block_size
            prefill_dcp_cu_seqlens_k = None
            prefill_max_dcp_context_kv_len = None
            if self.dcp_world_size > 1:
                prefill_has_dcp_context = True
                if common_attn_metadata.seq_lens_cpu_upper_bound is not None:
                    prefill_q_cpu = (
                        common_attn_metadata.query_start_loc_cpu[
                            num_decodes + 1 : num_reqs + 1
                        ]
                        - common_attn_metadata.query_start_loc_cpu[num_decodes:num_reqs]
                    )
                    prefill_ctx_cpu = (
                        common_attn_metadata.seq_lens_cpu_upper_bound[
                            num_decodes:num_reqs
                        ]
                        - prefill_q_cpu
                    )
                    prefill_has_dcp_context = bool((prefill_ctx_cpu > 0).any())
                if prefill_has_dcp_context:
                    assert dcp_cu_seqlens_k is not None
                    prefill_dcp_cu_seqlens_k = (
                        dcp_cu_seqlens_k[num_decodes:] - dcp_cu_seqlens_k[num_decodes]
                        if num_decodes > 0
                        else dcp_cu_seqlens_k
                    )
                    prefill_max_dcp_context_kv_len = max_dcp_context_kv_len
                else:
                    prefill_max_dcp_context_kv_len = 0
            prefill_metadata = IluFlashAttentionPrefillMetadata(
                block_table=prefill_table,
                query_start_loc=prefill_q,
                key_start_loc=prefill_k,
                max_query_len=max_query_len,
                max_seq_len=prefill_max_k,
                dcp_cu_seqlens_k=prefill_dcp_cu_seqlens_k,
                max_dcp_context_kv_len=prefill_max_dcp_context_kv_len,
            )

        if num_decodes > 0:
            decode_query_start_loc = query_start_loc[: num_decodes + 1]
            decode_query_lens = decode_query_start_loc[1:] - decode_query_start_loc[:-1]
            decode_seq_lens = seq_lens[:num_decodes]
            decode_table = block_table_tensor[:num_decodes]
            decode_cu_seqlens_q = self.decode_cu_seqlens_q[: num_decodes + 1]
            if self.has_spec:
                decode_cu_seqlens_q[1:] = decode_query_lens.cumsum(0)
            decode_cu_seqlens_k = self.decode_cu_seqlens_k[: num_decodes + 1]
            flash_seq_lens = decode_seq_lens
            if fp8_swa_window is not None:
                # The score mask does not stop ixattn's value tile load.
                # Recycled pages can contain NaN when read as FP8, and the
                # masked probability multiplied by that value is still NaN.
                compact_table = self._fp8_swa_decode_table[:num_decodes]
                flash_seq_lens = _compact_swa_block_table(
                    decode_table,
                    decode_seq_lens,
                    decode_query_start_loc,
                    compact_table,
                    self.block_size,
                    fp8_swa_window,
                )
                decode_table = compact_table
            decode_cu_seqlens_k[1:] = flash_seq_lens.cumsum(0)
            use_graph = (
                self.use_full_cuda_graph
                and self.max_cudagraph_size is not None
                and num_actual_tokens <= self.max_cudagraph_size
            )
            # In full CUDA graph mode, max_context_len is a Python scalar baked at
            # capture time. Use the paged KV capacity as a fixed upper bound so
            # replay does not truncate the KV context.
            if fp8_swa_window is not None:
                max_decode_seq_len = decode_table.shape[1] * self.block_size
            elif use_graph:
                max_decode_seq_len = block_table_tensor.shape[1] * self.block_size
            else:
                # This scalar sizes the kernel's work; exact per-row lengths
                # remain on device. Async speculative decoding may supply only
                # an upper bound, which is sufficient here and avoids a D2H sync.
                seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
                max_decode_seq_len = (
                    int(seq_lens_cpu[:num_decodes].max())
                    if seq_lens_cpu is not None
                    else max_seq_len
                )
            # Use only the decode prefix: a mixed batch's max_query_len can
            # describe a much longer prefill. CPU query offsets include padding.
            decode_query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[
                : num_decodes + 1
            ]
            decode_query_lens_cpu = (
                decode_query_start_loc_cpu[1:] - decode_query_start_loc_cpu[:-1]
            )
            max_decode_query_len = int(decode_query_lens_cpu.max())
            uniform_query_len = max_decode_query_len <= 1 or bool(
                (
                    (decode_query_lens_cpu == decode_query_lens_cpu[0])
                    | (decode_query_lens_cpu == 0)
                ).all()
            )
            decode_metadata = IluFlashAttentionDecodeMetadata(
                block_table=decode_table,
                query_start_loc=decode_query_start_loc,
                seq_lens=decode_seq_lens,
                max_query_len=max_decode_query_len,
                max_decode_seq_len=max_decode_seq_len,
                use_graph=use_graph,
                cu_seqlens_q=decode_cu_seqlens_q,
                cu_seqlens_k=decode_cu_seqlens_k,
                uniform_query_len=uniform_query_len,
            )

        attn_metadata = IluFlashAttentionMetadata(
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            query_start_loc=query_start_loc,
            key_start_loc=key_start_loc,
            max_seq_len=max_seq_len,
            seq_lens=seq_lens,
            block_table=block_table_tensor,
            slot_mapping=slot_mapping,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            max_dcp_context_kv_len=max_dcp_context_kv_len,
            dcp_context_kv_lens=dcp_context_kv_lens,
            dcp_cu_seqlens_k=dcp_cu_seqlens_k,
            use_cascade=use_cascade,
            common_prefix_len=common_prefix_len,
            scheduler_metadata=scheduler_metadata,
            cu_prefix_query_lens=cu_prefix_query_lens,
            prefix_kv_lens=prefix_kv_lens,
            suffix_kv_lens=suffix_kv_lens,
            cu_prefix_kv_lens=cu_prefix_kv_lens,
            cu_suffix_kv_lens=cu_suffix_kv_lens,
            prefix_scheduler_metadata=prefix_scheduler_metadata,
            max_num_splits=max_num_splits,
            prefill=prefill_metadata,
            decode=decode_metadata,
            causal=causal,
        )
        return attn_metadata

    def update_block_table(
        self,
        metadata: IluFlashAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> IluFlashAttentionMetadata:
        new_metadata = copy.copy(metadata)
        new_metadata.block_table = blk_table
        new_metadata.slot_mapping = slot_mapping
        if new_metadata.decode is not None:
            new_decode = copy.copy(new_metadata.decode)
            new_decode.block_table = blk_table[: new_metadata.num_decodes]
            new_metadata.decode = new_decode
        if new_metadata.prefill is not None:
            new_prefill = copy.copy(new_metadata.prefill)
            new_prefill.block_table = blk_table[new_metadata.num_decodes :]
            new_metadata.prefill = new_prefill
        return new_metadata

    def use_cascade_attention(self, *args, **kwargs) -> bool:
        return use_cascade_attention(*args, **kwargs)


class IluFlashAttentionImpl(AttentionImpl):
    can_return_lse_for_decode: bool = True
    supports_ilu_external_fp8_scales: bool = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type == AttentionType.ENCODER_ONLY:
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        self.is_fp8 = kv_cache_dtype in ("fp8", "fp8_e4m3")
        if logits_soft_cap is None:
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.attn_type = attn_type
        self.vllm_flash_attn_version = get_flash_attn_version(
            requires_alibi=alibi_slopes is not None,
            head_size=head_size,
        )
        logger.info_once(
            "Using IluFlashAttention (ixformer backend), FA version %s",
            self.vllm_flash_attn_version,
            scope="local",
        )
        self.batch_invariant_enabled = envs.VLLM_BATCH_INVARIANT

        self.sinks = sinks
        if self.sinks is not None:
            assert flash_attn_supports_sinks(), (
                "Sinks are only supported in FlashAttention 3"
            )
            assert self.sinks.shape[0] == num_heads

        # FP8 Q is quantized below after the calibrated per-layer scale is
        # loaded. Letting Attention quantize it first would use its default
        # checkpoint scale before this backend can bind the calibration value.
        self.supports_quant_query_input = False
        self.supports_per_head_quant_scales = (
            self.vllm_flash_attn_version >= 3
            if self.vllm_flash_attn_version is not None
            else False
        )
        supported_quant_types = {"", "KVINT8", "KINT8"}
        attn_quant_type = envs.VLLM_ILU_FLASH_ATTN_QUANT_TYPE
        assert attn_quant_type in supported_quant_types, (
            "VLLM_ILU_FLASH_ATTN_QUANT_TYPE only supports '', 'KVINT8', "
            f"or 'KINT8', but got {attn_quant_type!r}"
        )
        self.is_post_quant = False
        fp8_scale_path = envs.VLLM_ILU_FLASH_ATTN_FP8_SCALE_PATH
        v_scale_path = envs.VLLM_ILU_FLASH_ATTN_V_SCALE_PATH
        self.post_quant_qkv_path = fp8_scale_path or None
        self.post_quant_kv_int8_path = v_scale_path or None
        if self.is_fp8:
            assert attn_quant_type == "", (
                "FP8 attention must not set VLLM_ILU_FLASH_ATTN_QUANT_TYPE"
            )
            assert not v_scale_path, (
                "FP8 inference must not set VLLM_ILU_FLASH_ATTN_V_SCALE_PATH"
            )
            if fp8_scale_path and not os.path.isfile(fp8_scale_path):
                raise ValueError(
                    "FP8 inference requires "
                    "VLLM_ILU_FLASH_ATTN_FP8_SCALE_PATH to reference an "
                    "existing calibrated scale file"
                )
            self.quant_type = "FP8"
        elif attn_quant_type == "":
            assert not (fp8_scale_path and v_scale_path), (
                "VLLM_ILU_FLASH_ATTN_FP8_SCALE_PATH and "
                "VLLM_ILU_FLASH_ATTN_V_SCALE_PATH are mutually exclusive "
                "during post quantization"
            )
            if fp8_scale_path:
                assert not os.path.exists(fp8_scale_path), (
                    "FP8 post-quant scale path must not already exist"
                )
                self.quant_type = "FP8"
                self.is_post_quant = True
            elif v_scale_path:
                assert not os.path.exists(v_scale_path), (
                    "KV post-quant scale path must not already exist"
                )
                self.quant_type = ""
                self.is_post_quant = True
            else:
                self.quant_type = ""
        else:
            self.quant_type = attn_quant_type
            if self.quant_type == "KVINT8":
                assert not fp8_scale_path, (
                    "KVINT8 inference must not set VLLM_ILU_FLASH_ATTN_FP8_SCALE_PATH"
                )
                assert v_scale_path and os.path.isfile(v_scale_path), (
                    "KVINT8 inference requires an existing "
                    "VLLM_ILU_FLASH_ATTN_V_SCALE_PATH"
                )
        self.forward = {
            "": self._forward_unquantized
            if not self.is_post_quant
            else self._forward_unquantized_with_int8_post_quant,
            "KVINT8": self._forward_kv_int8,
            "KINT8": self._forward_k_int8,
            "FP8": self._forward_unquantized_with_fp8_post_quant
            if self.is_post_quant
            else self._forward_fp8,
        }[self.quant_type]

        logger.info_once(
            "IluFlashAttention quant dispatch: "
            "VLLM_ILU_FLASH_ATTN_QUANT_TYPE=%r -> quant_type=%r -> forward=%s",
            envs.VLLM_ILU_FLASH_ATTN_QUANT_TYPE,
            self.quant_type,
            getattr(self.forward, "__func__", self.forward).__name__,
            scope="local",
        )

        vllm_config = get_current_vllm_config_or_none()
        dcp_a2a = (
            vllm_config is not None
            and vllm_config.parallel_config.decode_context_parallel_size > 1
            and vllm_config.parallel_config.dcp_comm_backend == "a2a"
        )
        # for static quant.
        hf_config = vllm_config.model_config.hf_config
        try_get_kv_head_nums = ["num_key_value_heads", "num_attention_groups"]
        self.total_num_kv_heads = None
        if hasattr(hf_config, "text_config"):
            hf_config = hf_config.text_config
        for name in try_get_kv_head_nums:
            if (num_kv_heads := getattr(hf_config, name, None)) is not None:
                self.total_num_kv_heads = num_kv_heads
                break
        if self.is_post_quant and self.quant_type == "":
            if self.total_num_kv_heads is None:
                self.total_num_kv_heads = envs.VLLM_ILU_FLASH_ATTN_TOTAL_KV_HEADS
            assert self.total_num_kv_heads > 0, (
                f"The total kv heads(config.json) must > 0, but get {self.total_num_kv_heads}"
            )
        self.dcp_combine = dcp_a2a_lse_reduce if dcp_a2a else cp_lse_ag_out_rs

    @staticmethod
    def _fp8_dequant_scale(tensor: torch.Tensor) -> torch.Tensor:
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        return (
            (tensor.detach().abs().amax().float() / fp8_max)
            .clamp_min(torch.finfo(torch.float32).tiny)
            .reshape(1)
        )

    @staticmethod
    def _layer_scale_id(layer: torch.nn.Module) -> str:
        layer_idx = extract_layer_index(layer.layer_name)
        return f"mtp.{layer_idx}" if "mtp" in layer.layer_name else str(layer_idx)

    def process_weights_after_loading(
        self,
        act_dtype: torch.dtype,
        *,
        layer: torch.nn.Module | None = None,
    ) -> bool:
        """Load externally calibrated FP8 scales into an Attention layer.

        Official checkpoint scales are processed earlier by KVCacheMethod. This
        hook only overrides them when the Iluvatar FP8 scale path is configured.
        """
        del act_dtype
        scale_path = envs.VLLM_ILU_FLASH_ATTN_FP8_SCALE_PATH
        if not scale_path or layer is None or not self.is_fp8:
            return False

        q_scale, k_scale, v_scale = load_static_fp8_qkv_scales(
            self._layer_scale_id(layer),
            layer._q_scale.device,
        )
        q_scale = q_scale.view(layer._q_scale.shape)
        k_scale = k_scale.view(layer._k_scale.shape)
        v_scale = v_scale.view(layer._v_scale.shape)
        layer._q_scale.copy_(q_scale)
        layer._k_scale.copy_(k_scale)
        layer._v_scale.copy_(v_scale)
        layer._q_scale_float = q_scale.item()
        layer._k_scale_float = k_scale.item()
        layer._v_scale_float = v_scale.item()
        layer._k_scale_cpu.fill_(layer._k_scale_float)
        layer._v_scale_cpu.fill_(layer._v_scale_float)
        layer.calculate_kv_scales = False

        return True

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: IluFlashAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        return self._forward_unquantized(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
            backend=backend,
        )

    def _maybe_forward_encoder(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: IluFlashAttentionMetadata,
        output: torch.Tensor,
        *,
        backend: str | None = None,
    ) -> torch.Tensor | None:
        if attn_metadata is None:
            return output.fill_(0)

        num_actual_tokens = attn_metadata.num_actual_tokens
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            return self._forward_encoder_attention(
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
                attn_metadata,
                layer,
                backend=backend,
            )
        return None

    def _forward_cascade(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        attn_metadata: IluFlashAttentionMetadata,
        output: torch.Tensor,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        num_actual_tokens = attn_metadata.num_actual_tokens
        cascade_attention(
            output[:num_actual_tokens],
            query[:num_actual_tokens],
            key_cache,
            value_cache,
            cu_query_lens=attn_metadata.query_start_loc,
            max_query_len=attn_metadata.max_query_len,
            cu_prefix_query_lens=attn_metadata.cu_prefix_query_lens,
            cu_prefix_kv_lens=attn_metadata.cu_prefix_kv_lens,
            cu_suffix_kv_lens=attn_metadata.cu_suffix_kv_lens,
            max_kv_len=attn_metadata.max_seq_len,
            softmax_scale=self.scale,
            alibi_slopes=self.alibi_slopes,
            sliding_window=self.sliding_window,
            logits_soft_cap=self.logits_soft_cap,
            block_table=attn_metadata.block_table,
            common_prefix_len=attn_metadata.common_prefix_len,
            s_aux=self.sinks,
            backend=backend,
        )
        return output

    def _forward_unquantized(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: IluFlashAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("fused output quantization is not yet supported")
        early_output = self._maybe_forward_encoder(
            layer,
            query,
            key,
            value,
            attn_metadata,
            output,
            backend=backend,
        )
        if early_output is not None:
            return early_output

        key_cache = kv_cache[..., : self.head_size]
        value_cache = kv_cache[..., self.head_size :]
        if is_quantized_kv_cache(self.kv_cache_dtype):
            dtype = IluFlashAttentionBackend.get_fp8_dtype_for_flashattn(
                self.kv_cache_dtype
            )
            key_cache = key_cache.view(dtype)
            value_cache = value_cache.view(dtype)

        if attn_metadata.use_cascade:
            return self._forward_cascade(
                query,
                key_cache,
                value_cache,
                attn_metadata,
                output,
                backend=backend,
            )

        num_actual_tokens = attn_metadata.num_actual_tokens
        num_decode_tokens = attn_metadata.num_decode_tokens
        prefill_output = output[num_decode_tokens:]
        decode_output = output[:num_decode_tokens]

        if (
            self.kv_sharing_target_layer_name is None
            and key is not None
            and value is not None
        ):
            ops.reshape_and_cache_flash(
                key,
                value,
                key_cache,
                value_cache,
                attn_metadata.slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
            )

        if attn_metadata.num_prefills > 0 and attn_metadata.prefill is not None:
            prefill_q = query[num_decode_tokens:num_actual_tokens]
            prefill_out_slice = prefill_output[: prefill_q.shape[0]]
            window = _maybe_symmetrize_window(self.sliding_window, attn_metadata.causal)
            sliding_window_size = list(window) if window is not None else (-1, -1)
            if self.dcp_world_size > 1:
                # Cached cross attention passes key=value=None; only DCP needs
                # the incoming K/V here.
                self._forward_prefill_with_dcp(
                    prefill_q,
                    key[num_decode_tokens:num_actual_tokens],
                    value[num_decode_tokens:num_actual_tokens],
                    prefill_out_slice,
                    attn_metadata,
                    key_cache=key_cache,
                    value_cache=value_cache,
                    backend=backend,
                )
            else:
                prefill_max_k = (
                    attn_metadata.prefill.max_seq_len or attn_metadata.max_seq_len
                )
                kv_gathered = _maybe_gather_paged_kv_for_prefill(
                    q=prefill_q,
                    key_cache=key_cache,
                    value_cache=value_cache,
                    cu_seqlens_q=attn_metadata.prefill.query_start_loc,
                    cu_seqlens_k=attn_metadata.prefill.key_start_loc,
                    max_seqlen_q=attn_metadata.prefill.max_query_len,
                    max_seqlen_k=prefill_max_k,
                    causal=attn_metadata.causal,
                    alibi_slopes=self.alibi_slopes,
                    sinks=self.sinks,
                    window_size=sliding_window_size,
                    block_table=attn_metadata.prefill.block_table,
                    softcap=self.logits_soft_cap,
                )
                if kv_gathered is not None:
                    k_varlen, v_varlen = kv_gathered
                    flash_attn_varlen_func(
                        q=prefill_q,
                        k=k_varlen,
                        v=v_varlen,
                        out=prefill_out_slice,
                        cu_seqlens_q=attn_metadata.prefill.query_start_loc,
                        cu_seqlens_k=attn_metadata.prefill.key_start_loc,
                        max_seqlen_q=attn_metadata.prefill.max_query_len,
                        max_seqlen_k=attn_metadata.max_seq_len,
                        softmax_scale=self.scale,
                        causal=attn_metadata.causal,
                        alibi_slopes=self.alibi_slopes,
                        sinks=self.sinks,
                        window_size=sliding_window_size,
                        block_table=None,
                        softcap=self.logits_soft_cap,
                        backend=backend,
                    )
                else:
                    flash_attn_varlen_func(
                        q=prefill_q,
                        k=key_cache,
                        v=value_cache,
                        out=prefill_out_slice,
                        cu_seqlens_q=attn_metadata.prefill.query_start_loc,
                        cu_seqlens_k=attn_metadata.prefill.key_start_loc,
                        max_seqlen_q=attn_metadata.prefill.max_query_len,
                        max_seqlen_k=attn_metadata.max_seq_len,
                        softmax_scale=self.scale,
                        causal=attn_metadata.causal,
                        alibi_slopes=self.alibi_slopes,
                        sinks=self.sinks,
                        window_size=sliding_window_size,
                        block_table=attn_metadata.prefill.block_table,
                        softcap=self.logits_soft_cap,
                        backend=backend,
                    )

        if attn_metadata.num_decodes > 0 and attn_metadata.decode is not None:
            if self.dcp_world_size > 1:
                self._forward_with_dcp(
                    query[:num_decode_tokens],
                    key[:num_decode_tokens],
                    value[:num_decode_tokens],
                    key_cache,
                    value_cache,
                    decode_output,
                    attn_metadata,
                    backend=backend,
                )
            else:
                decode_q = query[:num_decode_tokens]
                # Multi-query SWA reads current device metadata, including graph
                # padding. Unsupported or unprofitable shapes keep the backend.
                if (
                    getattr(layer, "_ilu_step5_native_decode", False)
                    and self.head_size == 192
                    and decode_q.dtype == torch.bfloat16
                    and key_cache.dtype == torch.bfloat16
                    and key_cache.shape[2] == 16
                    and key_cache.stride(3) == 1
                    and key_cache.stride(2) in (192, 384)
                    and key_cache.stride(1) == 16 * key_cache.stride(2)
                    and key_cache.stride(0) == key_cache.shape[1] * key_cache.stride(1)
                    and decode_q.shape[1] // key_cache.shape[1] in (8, 16)
                    and decode_q.is_contiguous()
                    and decode_output.is_contiguous()
                    and all(
                        x.data_ptr() % 16 == 0
                        for x in (decode_q, key_cache, value_cache, decode_output)
                    )
                    and 1 < attn_metadata.decode.max_query_len <= 4
                    and decode_q.shape[0] * key_cache.shape[1] <= 64
                    and attn_metadata.decode.max_decode_seq_len > 128
                    and self.alibi_slopes is None
                    and self.sinks is None
                    and not self.logits_soft_cap
                    and self.sliding_window == (511, 0)
                ):
                    from ixformer.inference.functions.models.step5.attention.float.multi_query_swa import (
                        multi_query_swa,
                    )

                    multi_query_swa(
                        decode_q,
                        key_cache,
                        value_cache,
                        attn_metadata.decode.block_table,
                        attn_metadata.decode.seq_lens,
                        attn_metadata.decode.query_start_loc,
                        attn_metadata.decode.max_decode_seq_len,
                        self.scale,
                        decode_output,
                    )
                elif (
                    getattr(layer, "_ilu_step5_native_decode", False)
                    and self.head_size == 192
                    and decode_q.dtype == torch.bfloat16
                    and key_cache.dtype == torch.bfloat16
                    and key_cache.shape[2] == 16
                    and key_cache.stride(3) == 1
                    and key_cache.stride(2) in (192, 384)
                    and key_cache.stride(1) == 16 * key_cache.stride(2)
                    and key_cache.stride(0) == key_cache.shape[1] * key_cache.stride(1)
                    and decode_q.shape[1] // key_cache.shape[1] in (8, 16)
                    and decode_q.is_contiguous()
                    and decode_output.is_contiguous()
                    and all(
                        x.data_ptr() % 16 == 0
                        for x in (decode_q, key_cache, value_cache, decode_output)
                    )
                    and attn_metadata.decode.max_query_len == 1
                    and decode_q.shape[0] == attn_metadata.decode.seq_lens.shape[0]
                    and self.alibi_slopes is None
                    and self.sinks is None
                    and not self.logits_soft_cap
                    and self.sliding_window in (None, (-1, -1), (511, 0))
                ):
                    from ixformer.inference.functions.models.step5.attention.float.paged_decode import (
                        paged_decode,
                    )

                    paged_decode(
                        decode_q,
                        key_cache,
                        value_cache,
                        attn_metadata.decode.block_table,
                        attn_metadata.decode.seq_lens,
                        attn_metadata.decode.max_decode_seq_len,
                        -1 if self.sliding_window in (None, (-1, -1)) else 511,
                        self.scale,
                        decode_output,
                    )
                # Shapes outside cuInfer's kvcache/MTP decode coverage (such as
                # head_size >= 512 or DFlash block_size=16 verification with
                # max_query_len > 8) stay on paged varlen. The community
                # interleaved LBHNC layout (token stride == 2 * head_size) is
                # supported natively by the installed ixinfer build.
                elif _needs_varlen_decode(
                    head_size=self.head_size,
                    num_queries_per_kv=self.num_queries_per_kv,
                    max_query_len=attn_metadata.decode.max_query_len,
                    alibi_slopes=self.alibi_slopes,
                    logits_soft_cap=self.logits_soft_cap,
                    sinks=self.sinks,
                    uniform_query_len=attn_metadata.decode.uniform_query_len,
                ):
                    sliding_window_size = (
                        list(self.sliding_window)
                        if self.sliding_window is not None
                        else (-1, -1)
                    )
                    flash_attn_varlen_func(
                        q=decode_q,
                        k=key_cache,
                        v=value_cache,
                        out=decode_output,
                        cu_seqlens_q=attn_metadata.decode.cu_seqlens_q,
                        cu_seqlens_k=attn_metadata.decode.cu_seqlens_k,
                        max_seqlen_q=attn_metadata.decode.max_query_len,
                        max_seqlen_k=attn_metadata.decode.max_decode_seq_len,
                        softmax_scale=self.scale,
                        causal=True,
                        alibi_slopes=self.alibi_slopes,
                        sinks=self.sinks,
                        window_size=sliding_window_size,
                        block_table=attn_metadata.decode.block_table,
                        softcap=self.logits_soft_cap,
                        backend=backend,
                    )
                else:
                    flash_attn_with_kvcache(
                        q=decode_q.unsqueeze(1),
                        k_cache=key_cache,
                        v_cache=value_cache,
                        block_table=attn_metadata.decode.block_table,
                        cache_seqlens=attn_metadata.decode.seq_lens,
                        max_query_len=attn_metadata.decode.max_query_len,
                        cu_query_lens=attn_metadata.decode.query_start_loc,
                        softmax_scale=self.scale,
                        causal=True,
                        window_size=self.sliding_window,
                        alibi_slopes=self.alibi_slopes,
                        softcap=self.logits_soft_cap,
                        sinks=self.sinks,
                        out=decode_output.unsqueeze(1),
                        use_cuda_graph=attn_metadata.decode.use_graph,
                        max_context_len=attn_metadata.decode.max_decode_seq_len,
                    )
        return output

    def _forward_unquantized_with_int8_post_quant(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: IluFlashAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        if (quant_manager := getattr(layer, "quant_manager", None)) is None:
            layer_idx = extract_layer_index(layer.layer_name)
            if "mtp" in layer.layer_name:
                layer_idx = f"mtp.{layer_idx}"
            else:
                layer_idx = f"{layer_idx}"
            quant_manager = StaticQuantManager(
                self.total_num_kv_heads,
                layer_id=layer_idx,
                shape=(layer.num_kv_heads, layer.head_size_v),
                dtype=torch.float32,
                file_save_path=self.post_quant_kv_int8_path,
            )
            layer.quant_manager = quant_manager
        output = self._forward_unquantized(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
            backend=backend,
        )

        _, value_scale = ixf_ops.scaled_int8_quant_for_attn(
            value, 0, transpose_scale=False
        )
        quant_manager.update_data(value_scale)
        return output

    def _forward_unquantized_with_fp8_post_quant(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: IluFlashAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        """Run regular attention and collect static FP8 Q/K/V scales."""
        result = self._forward_unquantized(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
            backend=backend,
        )
        if attn_metadata is None or key is None or value is None:
            return result

        quant_manager = getattr(layer, "fp8_quant_manager", None)
        if quant_manager is None:
            quant_manager = FP8StaticQuantManager(
                layer_id=self._layer_scale_id(layer),
                file_save_path=self.post_quant_qkv_path,
                device=query.device,
            )
            layer.fp8_quant_manager = quant_manager

        num_actual_tokens = attn_metadata.num_actual_tokens
        qkv_scales = torch.cat(
            (
                self._fp8_dequant_scale(query[:num_actual_tokens]),
                self._fp8_dequant_scale(key[:num_actual_tokens]),
                self._fp8_dequant_scale(value[:num_actual_tokens]),
            )
        )
        quant_manager.update_data(qkv_scales)
        return result

    def _forward_fp8(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: IluFlashAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        """Static per-tensor FP8 Q/K/V attention."""
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("fused output quantization is not yet supported")
        early_output = self._maybe_forward_encoder(
            layer,
            query,
            key,
            value,
            attn_metadata,
            output,
            backend=backend,
        )
        if early_output is not None:
            return early_output
        if attn_metadata.use_cascade:
            raise NotImplementedError("Cascade attention is not supported with FP8")
        if self.pcp_world_size > 1:
            raise NotImplementedError("PCP attention is not supported with FP8")
        if self.dcp_world_size > 1:
            raise NotImplementedError("DCP attention is not supported with FP8")
        if self.alibi_slopes is not None:
            raise NotImplementedError("ALiBi is not supported with FP8 attention")
        if self.logits_soft_cap:
            raise NotImplementedError("Logits soft cap is not supported with FP8")
        if self.sinks is not None:
            raise NotImplementedError("Attention sinks are not supported with FP8")

        query_scale = layer._q_scale.reshape(1)
        key_scale = layer._k_scale.reshape(1)
        value_scale = layer._v_scale.reshape(1)

        num_actual_tokens = attn_metadata.num_actual_tokens
        num_decode_tokens = attn_metadata.num_decode_tokens
        fp8_dtype = IluFlashAttentionBackend.get_fp8_dtype_for_flashattn(
            self.kv_cache_dtype
        )
        fp8_query = torch.empty(query.shape, dtype=fp8_dtype, device=query.device)
        torch.ops._C.static_scaled_fp8_quant(fp8_query, query, query_scale)

        key_cache = kv_cache[..., : self.head_size]
        value_cache = kv_cache[..., self.head_size :]
        key_cache = key_cache.view(fp8_dtype)
        value_cache = value_cache.view(fp8_dtype)
        if (
            self.kv_sharing_target_layer_name is None
            and key is not None
            and value is not None
        ):
            torch.ops._C.reshape_and_cache_fp8(
                key,
                value,
                key_cache,
                value_cache,
                attn_metadata.slot_mapping,
                self.kv_cache_dtype,
                key_scale,
                value_scale,
            )

        sliding_window_size = (
            list(self.sliding_window) if self.sliding_window is not None else [-1, -1]
        )
        if attn_metadata.num_prefills > 0 and attn_metadata.prefill is not None:
            prefill_q = fp8_query[num_decode_tokens:num_actual_tokens]
            prefill_window = _maybe_symmetrize_window(
                self.sliding_window, attn_metadata.causal
            )
            prefill_window_size = (
                list(prefill_window) if prefill_window is not None else [-1, -1]
            )
            flash_attn_unpad_with_kvcache_fp8(
                q=prefill_q,
                key_cache=key_cache,
                value_cache=value_cache,
                q_scale=query_scale,
                k_scale=key_scale,
                v_scale=value_scale,
                block_table=attn_metadata.prefill.block_table,
                cu_seqlens_q=attn_metadata.prefill.query_start_loc,
                cu_seqlens_k=attn_metadata.prefill.key_start_loc,
                max_seqlen_q=attn_metadata.prefill.max_query_len,
                max_seqlen_k=(
                    attn_metadata.prefill.max_seq_len or attn_metadata.max_seq_len
                ),
                is_causal=attn_metadata.causal,
                atten_scale=self.scale,
                out=output[num_decode_tokens : num_decode_tokens + prefill_q.shape[0]],
                window_left=prefill_window_size[0],
                window_right=prefill_window_size[1],
                output_dtype=query.dtype,
                backend=backend,
            )

        if attn_metadata.num_decodes > 0 and attn_metadata.decode is not None:
            decode_q = fp8_query[:num_decode_tokens]
            flash_attn_unpad_with_kvcache_fp8(
                q=decode_q,
                key_cache=key_cache,
                value_cache=value_cache,
                q_scale=query_scale,
                k_scale=key_scale,
                v_scale=value_scale,
                block_table=attn_metadata.decode.block_table,
                cu_seqlens_q=attn_metadata.decode.cu_seqlens_q,
                cu_seqlens_k=attn_metadata.decode.cu_seqlens_k,
                max_seqlen_q=attn_metadata.decode.max_query_len,
                max_seqlen_k=attn_metadata.decode.max_decode_seq_len,
                is_causal=True,
                atten_scale=self.scale,
                out=output[:num_decode_tokens],
                window_left=sliding_window_size[0],
                window_right=sliding_window_size[1],
                output_dtype=query.dtype,
                backend=backend,
            )
        return output

    def _forward_kv_int8(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: IluFlashAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("fused output quantization is not yet supported")
        early_output = self._maybe_forward_encoder(
            layer,
            query,
            key,
            value,
            attn_metadata,
            output,
            backend=backend,
        )
        if early_output is not None:
            return early_output
        if attn_metadata.use_cascade:
            raise NotImplementedError("Cascade attention is not supported with KVINT8")
        if self.dcp_world_size > 1:
            raise NotImplementedError("DCP attention is not supported with KVINT8")
        kv_scale_cache = getattr(layer, "kv_cache_scale", None)
        assert kv_scale_cache is not None

        num_decode_tokens = attn_metadata.num_decode_tokens
        decode_only = attn_metadata.num_decodes > 0 and attn_metadata.num_prefills == 0
        prefill_output = output[num_decode_tokens:]
        decode_output = output[:num_decode_tokens]

        # KVINT8 (Option 2): K lives alone in the V2 backing buffer as a dense
        # contiguous [B, H, N, head_size] int8 view (the kv_cache arg), matching
        # the ILU int8 kernels' fixed-dense stride assumption. V is a separate
        # dense int8 buffer per layer (kv_scale_cache[1]); K-scale is the
        # per-token float32 buffer kv_scale_cache[0]; V-scale is the static
        # per-head float32 buffer kv_scale_cache[2]. Nothing is split out of
        # kv_cache anymore.
        i8_key_cache = kv_cache
        i8_value_cache = kv_scale_cache[1]
        key_scale_cache = kv_scale_cache[0]
        value_scale_cache = kv_scale_cache[2]
        num_blocks, num_kv_heads, block_size, head_size = i8_key_cache.shape
        assert (
            key_scale_cache.shape
            == (
                num_blocks,
                num_kv_heads,
                block_size,
            )
            and key_scale_cache.dtype == torch.float32
        ), (
            f"key_scale_cache.shape {key_scale_cache.shape} != "
            f"{(num_blocks, num_kv_heads, block_size)} or "
            f"key_scale_cache.dtype {key_scale_cache.dtype} != torch.float32"
        )
        assert (
            value_scale_cache.shape
            == (
                num_kv_heads,
                head_size,
            )
            and value_scale_cache.dtype == torch.float32
        ), (
            f"value_scale_cache.shape {value_scale_cache.shape} != "
            f"{(num_kv_heads, head_size)} or "
            f"value_scale_cache.dtype {value_scale_cache.dtype} != torch.float32"
        )

        int8_query, query_scale = ixf_ops.scaled_int8_quant_for_attn(
            query, 2, transpose_scale=not decode_only
        )
        i8_key, key_scale = ixf_ops.scaled_int8_quant_for_attn(
            key, 2, transpose_scale=False
        )
        i8_value, _value_scale = ixf_ops.scaled_int8_quant_for_attn(
            value, 0, transpose_scale=False, scale=value_scale_cache
        )

        fuse_kv_save = (
            decode_only
            and attn_metadata.decode is not None
            and attn_metadata.decode.max_query_len <= 1
        )
        if (
            self.kv_sharing_target_layer_name is None
            and key is not None
            and value is not None
            and (attn_metadata.num_prefills > 0 or (decode_only and not fuse_kv_save))
        ):
            torch.ops._C.reshape_and_cache_with_scale(
                i8_key,
                i8_value,
                key_scale,
                i8_key_cache,
                i8_value_cache,
                key_scale_cache,
                attn_metadata.slot_mapping,
            )

        if attn_metadata.num_prefills > 0 and attn_metadata.prefill is not None:
            prefill_q = query[num_decode_tokens : attn_metadata.num_actual_tokens]
            window = _maybe_symmetrize_window(self.sliding_window, attn_metadata.causal)
            sliding_window_size = list(window) if window is not None else (-1, -1)
            flash_attn_varlen_int8_func(
                q=int8_query[num_decode_tokens:],
                k=i8_key_cache,
                v=i8_value_cache,
                q_scale=query_scale[:, num_decode_tokens:],
                k_scale=key_scale_cache,
                v_scale=value_scale_cache,
                cu_seqlens_q=attn_metadata.prefill.query_start_loc,
                cu_seqlens_k=attn_metadata.prefill.key_start_loc,
                max_seqlen_q=attn_metadata.prefill.max_query_len,
                max_seqlen_k=attn_metadata.max_seq_len,
                softmax_scale=self.scale,
                causal=attn_metadata.causal,
                window_size=sliding_window_size,
                alibi_slopes=self.alibi_slopes,
                softcap=self.logits_soft_cap,
                out=prefill_output[: prefill_q.shape[0]],
                block_table=attn_metadata.prefill.block_table,
                output_dtype=query.dtype,
            )

        if attn_metadata.num_decodes > 0 and attn_metadata.decode is not None:
            para_dict = dict(
                output=decode_output,
                query=int8_query[:num_decode_tokens],
                key_cache=i8_key_cache,
                query_scale=query_scale[:num_decode_tokens]
                if decode_only
                else query_scale[:, :num_decode_tokens].t().contiguous(),
                key_scale_cache=key_scale_cache,
                num_kv_heads=self.num_kv_heads,
                scale=self.scale,
                block_tables=attn_metadata.decode.block_table,
                context_lens=attn_metadata.decode.seq_lens,
                block_size=i8_key_cache.shape[-2],
                softcap=self.logits_soft_cap,
                alibi_slopes=self.alibi_slopes,
                causal=True,
                window_left=self.sliding_window[0],
                window_right=self.sliding_window[1],
                use_cuda_graph=attn_metadata.decode.use_graph if decode_only else False,
                max_context_len=attn_metadata.decode.max_decode_seq_len,
                value_cache=i8_value_cache,
                value_scale_cache=value_scale_cache,
                backend=backend,
            )
            if fuse_kv_save:
                para_dict.update(
                    dict(
                        save_key=i8_key[:num_decode_tokens],
                        save_value=i8_value[:num_decode_tokens],
                        save_key_scale=key_scale[:num_decode_tokens],
                    )
                )
            # MTP / speculative decode (max_query_len > 1) must go to the
            # dedicated mtp op; paged_attention_int8 has no max_query_len /
            # cu_query_lens params, so they are only passed to the mtp one.
            if attn_metadata.decode.max_query_len > 1:
                ixf_ops.paged_attention_mtp_int8(
                    **para_dict,
                    max_query_len=attn_metadata.decode.max_query_len,
                    cu_query_lens=attn_metadata.decode.query_start_loc,
                )
            else:
                ixf_ops.paged_attention_int8(**para_dict)
        return output

    def _forward_k_int8(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: IluFlashAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("fused output quantization is not yet supported")
        early_output = self._maybe_forward_encoder(
            layer,
            query,
            key,
            value,
            attn_metadata,
            output,
            backend=backend,
        )
        if early_output is not None:
            return early_output
        if attn_metadata.use_cascade:
            raise NotImplementedError("Cascade attention is not supported with KINT8")
        if self.dcp_world_size > 1:
            raise NotImplementedError("DCP attention is not supported with KINT8")

        kv_scale_cache = getattr(layer, "kv_cache_scale", None)
        assert kv_scale_cache is not None

        num_decode_tokens = attn_metadata.num_decode_tokens
        decode_only = attn_metadata.num_decodes > 0 and attn_metadata.num_prefills == 0
        prefill_output = output[num_decode_tokens:]
        decode_output = output[:num_decode_tokens]

        # KINT8 (Option 2): K lives alone in the V2 backing buffer as a
        # dense contiguous [B, H, N, head_size] int8 view (the kv_cache
        # arg), matching the ILU KINT8 kernels' fixed-dense stride assumption.
        # V is a separate dense bf16 buffer allocated per layer and stored on
        # the layer as kv_cache_scale[1]; K-scale is kv_cache_scale[0]. Nothing
        # is split out of kv_cache anymore.
        i8_key_cache = kv_cache
        value_cache = kv_scale_cache[1]
        key_scale_cache = kv_scale_cache[0]

        int8_query, query_scale = ixf_ops.scaled_int8_quant_for_attn(
            query, 2, transpose_scale=not decode_only
        )
        i8_key, key_scale = ixf_ops.scaled_int8_quant_for_attn(
            key, 2, transpose_scale=False
        )

        fuse_kv_save = (
            decode_only
            and attn_metadata.decode is not None
            and attn_metadata.decode.max_query_len <= 1
        )
        if (
            self.kv_sharing_target_layer_name is None
            and key is not None
            and value is not None
            and (attn_metadata.num_prefills > 0 or (decode_only and not fuse_kv_save))
        ):
            torch.ops._C.reshape_and_cache_mix(
                i8_key,
                value,
                key_scale,
                i8_key_cache,
                value_cache,
                key_scale_cache,
                attn_metadata.slot_mapping,
            )

        if attn_metadata.num_prefills > 0 and attn_metadata.prefill is not None:
            prefill_q = query[num_decode_tokens : attn_metadata.num_actual_tokens]
            window = _maybe_symmetrize_window(self.sliding_window, attn_metadata.causal)
            sliding_window_size = list(window) if window is not None else (-1, -1)
            flash_attn_varlen_int8_func(
                q=int8_query[num_decode_tokens:],
                k=i8_key_cache,
                v=value_cache,
                q_scale=query_scale[:, num_decode_tokens:],
                k_scale=key_scale_cache,
                v_scale=None,
                cu_seqlens_q=attn_metadata.prefill.query_start_loc,
                cu_seqlens_k=attn_metadata.prefill.key_start_loc,
                max_seqlen_q=attn_metadata.prefill.max_query_len,
                max_seqlen_k=attn_metadata.max_seq_len,
                softmax_scale=self.scale,
                causal=attn_metadata.causal,
                window_size=sliding_window_size,
                alibi_slopes=self.alibi_slopes,
                softcap=self.logits_soft_cap,
                out=prefill_output[: prefill_q.shape[0]],
                block_table=attn_metadata.prefill.block_table,
                output_dtype=query.dtype,
            )

        if attn_metadata.num_decodes > 0 and attn_metadata.decode is not None:
            para_dict = dict(
                output=decode_output,
                query=int8_query[:num_decode_tokens],
                key_cache=i8_key_cache,
                query_scale=query_scale[:num_decode_tokens]
                if decode_only
                else query_scale[:, :num_decode_tokens].t().contiguous(),
                key_scale_cache=key_scale_cache,
                num_kv_heads=self.num_kv_heads,
                scale=self.scale,
                block_tables=attn_metadata.decode.block_table,
                context_lens=attn_metadata.decode.seq_lens,
                block_size=i8_key_cache.shape[-2],
                softcap=self.logits_soft_cap,
                alibi_slopes=self.alibi_slopes,
                causal=True,
                window_left=self.sliding_window[0],
                window_right=self.sliding_window[1],
                use_cuda_graph=attn_metadata.decode.use_graph if decode_only else False,
                max_context_len=attn_metadata.decode.max_decode_seq_len,
                value_cache=value_cache,
                backend=backend,
            )
            if fuse_kv_save:
                para_dict.update(
                    dict(
                        save_key=i8_key[:num_decode_tokens],
                        save_value=value[:num_decode_tokens].contiguous(),
                        save_key_scale=key_scale[:num_decode_tokens],
                    )
                )
            # MTP / speculative decode (max_query_len > 1) must go to the
            # dedicated mtp op; paged_attention_mix has no max_query_len /
            # cu_query_lens params, so they are only passed to the mtp one.
            if attn_metadata.decode.max_query_len > 1:
                ixf_ops.paged_attention_mtp_mix(
                    **para_dict,
                    max_query_len=attn_metadata.decode.max_query_len,
                    cu_query_lens=attn_metadata.decode.query_start_loc,
                )
            else:
                ixf_ops.paged_attention_mix(**para_dict)
        return output

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.attn_type in (
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER,
        ):
            return
        if self.kv_sharing_target_layer_name is not None:
            return

        quant_type = getattr(self, "quant_type", "")
        if quant_type == "KVINT8":
            kv_scale_cache = getattr(layer, "kv_cache_scale", None)
            assert kv_scale_cache is not None
            key_scale_cache = kv_scale_cache[0]
            i8_value_cache = kv_scale_cache[1]
            value_scale_cache = kv_scale_cache[2]
            i8_key, key_scale = ixf_ops.scaled_int8_quant_for_attn(
                key, 2, transpose_scale=False
            )
            i8_value, _ = ixf_ops.scaled_int8_quant_for_attn(
                value, 0, transpose_scale=False, scale=value_scale_cache
            )
            torch.ops._C.reshape_and_cache_with_scale(
                i8_key,
                i8_value,
                key_scale,
                kv_cache,
                i8_value_cache,
                key_scale_cache,
                slot_mapping,
            )
            return
        if quant_type == "KINT8":
            kv_scale_cache = getattr(layer, "kv_cache_scale", None)
            assert kv_scale_cache is not None
            key_scale_cache = kv_scale_cache[0]
            value_cache = kv_scale_cache[1]
            i8_key, key_scale = ixf_ops.scaled_int8_quant_for_attn(
                key, 2, transpose_scale=False
            )
            torch.ops._C.reshape_and_cache_mix(
                i8_key,
                value,
                key_scale,
                kv_cache,
                value_cache,
                key_scale_cache,
                slot_mapping,
            )
            return

        # vLLM 0.31 binds the same packed [P,Hkv,B,K|V] view used by
        # forward(). DFlash/DSpark precompute context through this standalone
        # entry point; slice the interleaved LBHNC view into K and V.
        key_cache = kv_cache[..., : self.head_size]
        value_cache = kv_cache[..., self.head_size :]
        if self.is_fp8:
            dtype = IluFlashAttentionBackend.get_fp8_dtype_for_flashattn(
                self.kv_cache_dtype
            )
            torch.ops._C.reshape_and_cache_fp8(
                key,
                value,
                key_cache.view(dtype),
                value_cache.view(dtype),
                slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale.reshape(1),
                layer._v_scale.reshape(1),
            )
        else:
            ops.reshape_and_cache_flash(
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
            )

    def _forward_dcp_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
        block_table: torch.Tensor,
        dcp_cu_seqlens_k: torch.Tensor,
        max_dcp_context_kv_len: int,
        query_causal: bool,
        *,
        backend: str | None = None,
    ) -> None:
        """DCP two-phase attention: context from paged KV + new Q/K/V, then merge."""
        query = query.contiguous()
        query_across_dcp = get_dcp_group().all_gather(query, dim=1)
        sliding_window_size = (
            list(self.sliding_window) if self.sliding_window is not None else None
        )

        # dcp_cu_seqlens_k is prepared in metadata build() so this forward path
        # only reads it. Writing cu_seqlens_k inside a captured CUDA graph and
        # then consuming it in flash_attn_varlen_func can hang on replay.
        # Do not pass sinks to the gathered context phase: query_across_dcp has
        # num_heads * dcp_world_size heads (whereas self.sinks has num_heads),
        # and applying sinks only once on the local query phase below keeps the
        # merged softmax denominator exact after dcp_combine + merge_attn_states.
        fa_kwargs: dict = dict(
            q=query_across_dcp,
            k=key_cache,
            v=value_cache,
            out=None,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=dcp_cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_dcp_context_kv_len,
            softmax_scale=self.scale,
            sinks=None,
            causal=False,
            alibi_slopes=self.alibi_slopes,
            window_size=sliding_window_size,
            block_table=block_table,
            softcap=self.logits_soft_cap,
            return_softmax_lse=True,
            backend=backend,
        )
        context_attn_out, context_lse = flash_attn_varlen_func(**fa_kwargs)

        context_attn_out_cor, context_lse_cor = self.dcp_combine(
            context_attn_out,
            context_lse.transpose(0, 1),
            get_dcp_group(),
            return_lse=True,
        )
        context_lse_cor = context_lse_cor.transpose(0, 1).contiguous().to(torch.float32)

        query_window = _maybe_symmetrize_window(self.sliding_window, query_causal)
        query_window_size = list(query_window) if query_window is not None else None
        query_fa_kwargs: dict = dict(
            q=query,
            k=key,
            v=value,
            out=None,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_q,
            softmax_scale=self.scale,
            sinks=self.sinks,
            causal=query_causal,
            alibi_slopes=self.alibi_slopes,
            window_size=query_window_size,
            softcap=self.logits_soft_cap,
            return_softmax_lse=True,
            backend=backend,
        )
        query_attn_out, query_lse = flash_attn_varlen_func(**query_fa_kwargs)
        query_lse = query_lse.to(torch.float32)
        assert context_attn_out_cor.shape == query_attn_out.shape
        assert context_lse_cor.shape == query_lse.shape
        merge_attn_states(
            context_attn_out_cor,
            context_lse_cor,
            query_attn_out,
            query_lse,
            output,
        )

    def _forward_prefill_dcp_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
        query_causal: bool,
        *,
        backend: str | None = None,
    ) -> None:
        query = query.contiguous()
        window = _maybe_symmetrize_window(self.sliding_window, query_causal)
        sliding_window_size = list(window) if window is not None else None
        query_fa_kwargs: dict = dict(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_q,
            softmax_scale=self.scale,
            sinks=self.sinks,
            causal=query_causal,
            alibi_slopes=self.alibi_slopes,
            window_size=sliding_window_size,
            softcap=self.logits_soft_cap,
            return_softmax_lse=False,
            backend=backend,
        )
        flash_attn_varlen_func(**query_fa_kwargs)

    def _forward_prefill_with_dcp(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: IluFlashAttentionMetadata,
        *,
        key_cache: torch.Tensor | None = None,
        value_cache: torch.Tensor | None = None,
        backend: str | None = None,
    ) -> None:
        assert attn_metadata.prefill is not None
        prefill_meta = attn_metadata.prefill
        prefill_max_dcp_k = (
            prefill_meta.max_dcp_context_kv_len
            if prefill_meta.max_dcp_context_kv_len is not None
            else (attn_metadata.max_dcp_context_kv_len or 0)
        )
        if (
            prefill_max_dcp_k > 0
            and key_cache is not None
            and value_cache is not None
            and (
                prefill_meta.dcp_cu_seqlens_k is not None
                or attn_metadata.dcp_cu_seqlens_k is not None
            )
        ):
            prefill_dcp_cu_k = prefill_meta.dcp_cu_seqlens_k
            if prefill_dcp_cu_k is None:
                assert attn_metadata.dcp_cu_seqlens_k is not None
                num_decodes = attn_metadata.num_decodes
                raw = attn_metadata.dcp_cu_seqlens_k[num_decodes:]
                prefill_dcp_cu_k = raw - raw[0] if num_decodes > 0 else raw
            self._forward_dcp_attention(
                query,
                key,
                value,
                key_cache,
                value_cache,
                output,
                cu_seqlens_q=prefill_meta.query_start_loc,
                max_seqlen_q=prefill_meta.max_query_len,
                block_table=prefill_meta.block_table,
                dcp_cu_seqlens_k=prefill_dcp_cu_k,
                max_dcp_context_kv_len=prefill_max_dcp_k,
                query_causal=attn_metadata.causal,
                backend=backend,
            )
            return
        self._forward_prefill_dcp_attention(
            query,
            key,
            value,
            output,
            cu_seqlens_q=prefill_meta.query_start_loc,
            max_seqlen_q=prefill_meta.max_query_len,
            query_causal=attn_metadata.causal,
            backend=backend,
        )

    def _forward_with_dcp(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: IluFlashAttentionMetadata,
        *,
        backend: str | None = None,
    ) -> None:
        assert attn_metadata.decode is not None
        decode_meta = attn_metadata.decode
        num_decodes = attn_metadata.num_decodes
        assert attn_metadata.dcp_cu_seqlens_k is not None
        assert attn_metadata.max_dcp_context_kv_len is not None
        self._forward_dcp_attention(
            query,
            key,
            value,
            key_cache,
            value_cache,
            output,
            cu_seqlens_q=decode_meta.cu_seqlens_q,
            max_seqlen_q=decode_meta.max_query_len,
            block_table=decode_meta.block_table,
            dcp_cu_seqlens_k=attn_metadata.dcp_cu_seqlens_k[: num_decodes + 1],
            max_dcp_context_kv_len=attn_metadata.max_dcp_context_kv_len,
            query_causal=True,
            backend=backend,
        )

    def _forward_encoder_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: IluFlashAttentionMetadata,
        layer: torch.nn.Module,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        """Forward pass for encoder attention without KV cache."""
        if is_quantized_kv_cache(self.kv_cache_dtype):
            raise NotImplementedError(
                "quantization is not supported for encoder attention"
            )

        cu_seqlens_q = attn_metadata.query_start_loc
        cu_seqlens_k = attn_metadata.query_start_loc
        max_seqlen_q = attn_metadata.max_query_len
        max_seqlen_k = attn_metadata.max_query_len

        sliding_window_size = (
            list(self.sliding_window) if self.sliding_window is not None else None
        )
        flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.scale,
            causal=False,
            alibi_slopes=self.alibi_slopes,
            window_size=sliding_window_size,
            softcap=self.logits_soft_cap,
            backend=backend,
        )

        return output


def use_cascade_attention(
    common_prefix_len: int,
    query_lens: np.ndarray,
    num_query_heads: int,
    num_kv_heads: int,
    use_alibi: bool,
    use_sliding_window: bool,
    use_local_attention: bool,
    num_sms: int,
    dcp_world_size: int,
) -> bool:
    if common_prefix_len < 256:
        return False
    if use_alibi or use_sliding_window or use_local_attention:
        return False
    num_reqs = len(query_lens)
    if num_reqs < 8:
        return False
    if dcp_world_size > 1:
        return False

    num_queries_per_kv = num_query_heads // num_kv_heads
    use_flash_decoding = (
        num_queries_per_kv > 1
        and not use_sliding_window
        and not use_alibi
        and np.all(query_lens == 1)
    )
    if not use_flash_decoding:
        return True

    num_tokens = num_reqs
    q_tile_size = 128
    kv_tile_size = 128
    num_prefix_tiles = cdiv(common_prefix_len, kv_tile_size)

    cascade_ctas = num_query_heads * cdiv(num_tokens, q_tile_size)
    cascade_waves = cdiv(cascade_ctas, num_sms)
    cascade_time = cascade_waves * num_prefix_tiles

    flash_decoding_ctas = (
        num_reqs * num_kv_heads * cdiv(num_queries_per_kv, q_tile_size)
    )
    flash_decoding_ctas *= num_prefix_tiles
    flash_decoding_time = cdiv(flash_decoding_ctas, num_sms)

    return cascade_time < flash_decoding_time


def cascade_attention(
    output: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cu_query_lens: torch.Tensor,
    max_query_len: int,
    cu_prefix_query_lens: torch.Tensor,
    cu_prefix_kv_lens: torch.Tensor,
    cu_suffix_kv_lens: torch.Tensor,
    max_kv_len: int,
    softmax_scale: float,
    alibi_slopes: torch.Tensor | None,
    sliding_window: tuple[int, int],
    logits_soft_cap: float,
    block_table: torch.Tensor,
    common_prefix_len: int,
    s_aux: torch.Tensor | None = None,
    *,
    backend: str | None = None,
) -> torch.Tensor:
    assert alibi_slopes is None, "Cascade attention does not support ALiBi."
    assert sliding_window == (
        -1,
        -1,
    ), "Cascade attention does not support sliding window."

    num_tokens = query.shape[0]
    block_size = key_cache.shape[-2]
    assert common_prefix_len % block_size == 0
    num_common_kv_blocks = common_prefix_len // block_size
    assert num_common_kv_blocks > 0

    prefix_output, prefix_lse = flash_attn_varlen_func(
        q=query,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=cu_prefix_query_lens,
        cu_seqlens_k=cu_prefix_kv_lens,
        max_seqlen_q=num_tokens,
        max_seqlen_k=common_prefix_len,
        softmax_scale=softmax_scale,
        causal=False,
        window_size=list(sliding_window),
        block_table=block_table[:1],
        softcap=logits_soft_cap,
        return_softmax_lse=True,
        backend=backend,
    )

    suffix_output, suffix_lse = flash_attn_varlen_func(
        q=query,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=cu_query_lens,
        cu_seqlens_k=cu_suffix_kv_lens,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len - common_prefix_len,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=list(sliding_window),
        block_table=block_table[:, num_common_kv_blocks:],
        softcap=logits_soft_cap,
        return_softmax_lse=True,
        backend=backend,
    )

    merge_attn_states(prefix_output, prefix_lse, suffix_output, suffix_lse, output)
