"""DeepSeek-V4.1 FlashMLA sparse backend, metadata, and metadata builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import ixformer.inference.functions as ixf_shared_ops
import torch
import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec

from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
    is_quantized_main_spec,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_sparse_swa import (
    _LAYER_TYPE_C4A as _PARENT_LAYER_TYPE_C4A,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_sparse_swa import (
    _LAYER_TYPE_C128A as _PARENT_LAYER_TYPE_C128A,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_sparse_swa import (
    _LAYER_TYPE_SWAONLY as _PARENT_LAYER_TYPE_SWAONLY,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_sparse_swa import (
    IluDeepseekSparseSWABackend,
    build_dspark_noncausal_swa_indices,
)

from ..sparse_mla import (
    IluDeepseekV41SparseSWAMetadataBuilder as _BaseIluDeepseekV41SparseSWAMetadataBuilder,
)
from ..sparse_mla import (
    _spec_compress_ratio,
    _spec_compressed_block_size,
)
from .config import compressed_format


class IluDeepseekV41SparseSWAMetadataBuilder(
    _BaseIluDeepseekV41SparseSWAMetadataBuilder
):
    """perf_150 SWA metadata builder adding batched pre-masked slot preparation."""

    def _build_with_prepared_valid_tokens(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        *,
        replay_start: torch.Tensor | None,
        is_valid_token: torch.Tensor,
    ) -> DeepseekSparseSWAMetadata:
        seq_lens = common_attn_metadata.seq_lens
        seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
        query_start_loc = common_attn_metadata.query_start_loc
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
        block_table = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping

        (num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens) = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.decode_threshold,
                treat_short_extends_as_decodes=True,
            )
        )

        token_to_req_indices = common_attn_metadata.token_to_req_indices(
            self.token_to_req_indices
        )

        if replay_start is None:
            replay_start = self.no_replay_start
        elif replay_start.shape[0] < seq_lens.shape[0]:
            self._replay_start_buffer.zero_()
            self._replay_start_buffer[: replay_start.shape[0]].copy_(replay_start)
            replay_start = self._replay_start_buffer

        decode_swa_indices = self.decode_swa_indices
        if num_decode_tokens > 0:
            self.decode_swa_lens[num_decode_tokens:] = 0
            if not common_attn_metadata.causal:
                assert self.is_dspark, (
                    "Non-causal DeepseekV4 SWA is only supported for the DSpark "
                    "speculation mode, but causal=False was set without DSpark."
                )
                decode_swa_indices = self.decode_swa_indices_noncausal
                if seq_lens.is_cuda and hasattr(
                    ixf_shared_ops, "ds4_compute_dspark_noncausal_swa_indices_and_lens"
                ):
                    ixf_shared_ops.ds4_compute_dspark_noncausal_swa_indices_and_lens(
                        swa_indices=decode_swa_indices,
                        swa_lens=self.decode_swa_lens,
                        window_size=self.window_size,
                        index_width=self.noncausal_index_width,
                        query_start_loc=query_start_loc,
                        seq_lens=seq_lens,
                        token_to_req_indices=token_to_req_indices,
                        is_valid_token=is_valid_token,
                        block_table=block_table,
                        block_size=self.block_size,
                        num_decode_tokens=num_decode_tokens,
                    )
                else:
                    build_dspark_noncausal_swa_indices(
                        seq_lens=seq_lens,
                        query_start_loc=query_start_loc,
                        block_table=block_table,
                        is_valid_token=is_valid_token,
                        block_size=self.block_size,
                        window_size=self.window_size,
                        index_width=self.noncausal_index_width,
                        num_decode_tokens=num_decode_tokens,
                        device=self.device,
                        out_indices=decode_swa_indices,
                        out_lens=self.decode_swa_lens,
                    )
            else:
                self._compute_swa_decode_indices_and_lens(
                    swa_indices=self.decode_swa_indices,
                    swa_lens=self.decode_swa_lens,
                    window_size=self.window_size,
                    query_start_loc=query_start_loc,
                    seq_lens=seq_lens,
                    token_to_req_indices=token_to_req_indices,
                    is_valid_token=is_valid_token,
                    block_table=block_table,
                    block_size=self.block_size,
                    num_decode_tokens=num_decode_tokens,
                    replay_start=replay_start,
                )

        deepseek_v4_fields = self._build_ilu_deepseek_v4_metadata(
            num_decodes,
            num_prefills,
            seq_lens,
            seq_lens_cpu,
            query_start_loc,
            query_start_loc_cpu,
            block_table,
            replay_start,
        )

        tile_sched = self.build_tile_scheduler(num_decode_tokens)

        metadata = DeepseekSparseSWAMetadata(
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            block_table=block_table,
            slot_mapping=slot_mapping,
            is_valid_token=is_valid_token,
            token_to_req_indices=token_to_req_indices,
            decode_swa_indices=decode_swa_indices[:num_decode_tokens],
            decode_swa_lens=self.decode_swa_lens[:num_decode_tokens],
            prefill_swa_indices=(
                self.prefill_swa_indices[:num_prefill_tokens]
                if num_prefill_tokens > 0
                else None
            ),
            prefill_swa_lens=(
                self.prefill_swa_lens[:num_prefill_tokens]
                if num_prefill_tokens > 0
                else None
            ),
            replay_start=replay_start,
            block_size=self.block_size,
            num_decodes=num_decodes,
            num_prefills=num_prefills,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=num_prefill_tokens,
            tile_sched_swaonly=tile_sched[_PARENT_LAYER_TYPE_SWAONLY],
            tile_sched_c4a=tile_sched[_PARENT_LAYER_TYPE_C4A],
            tile_sched_c128a=tile_sched[_PARENT_LAYER_TYPE_C128A],
            **deepseek_v4_fields,  # type: ignore[arg-type]
        )
        if envs.VLLM_ILU_DS4_PREFILL_OPT:
            self._populate_prefill_opt_fields(
                metadata,
                num_decodes,
                num_prefills,
                seq_lens,
                query_start_loc,
                query_start_loc_cpu,
                block_table,
            )

        if envs.VLLM_ILU_DS4_PREFILL_AS_DECODE:
            self._populate_prefill_swa_as_decode(metadata)

        return metadata

    def build(
        self,
        common_prefix_len,
        common_attn_metadata,
        fast_build=False,
        replay_start: torch.Tensor | None = None,
        prepared_swa_slots: bool = False,
    ):
        if not prepared_swa_slots:
            return super().build(
                common_prefix_len,
                common_attn_metadata,
                fast_build,
                replay_start=replay_start,
            )
        cm = common_attn_metadata
        slots = self._valid_slots[: cm.slot_mapping.numel()]
        cm.slot_mapping = slots
        causal = cm.causal
        try:
            metadata = self._build_with_prepared_valid_tokens(
                cm,
                replay_start=replay_start,
                is_valid_token=self.is_valid_token[: slots.numel()],
            )
        finally:
            cm.causal = causal
        metadata.causal = causal
        if causal and not envs.VLLM_ILU_DS4_PREFILL_AS_DECODE:
            self._populate_prefill_swa_as_decode(metadata)
        return metadata


class IluDeepseekSparseSWAFlashMLAMetadataBuilder(
    IluDeepseekV41SparseSWAMetadataBuilder
):
    """SWA metadata for the FlashMLA decode path, which allows varlen decode."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS


class IluDeepseekSparseSWAFlashMLABackend(IluDeepseekSparseSWABackend):
    @staticmethod
    def get_builder_cls() -> type[IluDeepseekSparseSWAFlashMLAMetadataBuilder]:
        return IluDeepseekSparseSWAFlashMLAMetadataBuilder


@dataclass
class IluDeepseekV4FlashMLAMetadata(AttentionMetadata):
    num_reqs: int
    max_query_len: int
    max_seq_len: int

    num_actual_tokens: int  # Number of tokens excluding padding.
    query_start_loc: torch.Tensor
    slot_mapping: torch.Tensor

    block_table: torch.Tensor
    req_id_per_token: torch.Tensor
    block_size: int
    topk_tokens: int
    compressed_kv_format: Any = None


class IluDeepseekV4SparseMLAMetadataBuilder(
    AttentionMetadataBuilder[IluDeepseekV4FlashMLAMetadata]
):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.model_config = vllm_config.model_config
        # Classify single-token queries (plus num_speculative_tokens via
        # supports_spec_as_decode=True) as decodes; longer queries go to prefill.
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        self.topk_tokens = self.model_config.hf_config.index_topk

        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.req_id_per_token_buffer = torch.zeros(
            (max_num_batched_tokens,), dtype=torch.int32, device=device
        )

        self.compress_ratio = _spec_compress_ratio(self.kv_cache_spec)
        self.compressed_kv_format = (
            compressed_format() if is_quantized_main_spec(kv_cache_spec) else None
        )
        if self.compressed_kv_format is not None:
            expected_rows = self.compressed_kv_format.rows_per_page(512)
            if (
                _spec_compressed_block_size(kv_cache_spec, self.compress_ratio)
                != expected_rows
            ):
                raise ValueError(
                    "Compressed KV metadata cannot split a physical payload page"
                )
        # Only kv-source layers own a compressed cache, and v4.1 compresses at
        # ratio 1 or 2.
        if self.compress_ratio not in (1, 2):
            raise ValueError(
                "DeepSeek V4.1 compressed-KV caches use compress_ratio 1 or 2; "
                f"got {self.compress_ratio}."
            )

        # Pre-allocate compressed slot mapping buffer for CUDA graph address
        # stability when compress_ratio > 1.
        self.compressed_slot_mapping_buffer = torch.full(
            (max_num_batched_tokens,), -1, dtype=torch.int64, device=device
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> IluDeepseekV4FlashMLAMetadata:
        cm = common_attn_metadata
        req_id_per_token = cm.token_to_req_indices(self.req_id_per_token_buffer)

        slot_mapping = cm.slot_mapping
        if self.compress_ratio > 1:
            slot_mapping = get_compressed_slot_mapping(
                cm.num_actual_tokens,
                cm.slot_mapping,
                cm.query_start_loc,
                cm.seq_lens,
                (
                    cm.block_table_tensor
                    if getattr(self, "compressed_kv_format", None) is not None
                    else cm.block_table_tensor.clamp(min=0)
                ),
                _spec_compressed_block_size(self.kv_cache_spec, self.compress_ratio),
                self.compress_ratio,
                out=self.compressed_slot_mapping_buffer,
            )

        valid_slots = self.compressed_slot_mapping_buffer[: cm.slot_mapping.numel()]
        if self.compress_ratio == 1:
            valid_slots.copy_(slot_mapping)
        valid_slots.masked_fill_(
            valid_slots
            < _spec_compressed_block_size(self.kv_cache_spec, self.compress_ratio),
            -1,
        )
        slot_mapping = valid_slots

        return IluDeepseekV4FlashMLAMetadata(
            num_reqs=cm.num_reqs,
            max_query_len=cm.max_query_len,
            max_seq_len=cm.max_seq_len,
            num_actual_tokens=cm.num_actual_tokens,
            query_start_loc=cm.query_start_loc,
            slot_mapping=slot_mapping,
            block_table=cm.block_table_tensor,
            req_id_per_token=req_id_per_token,
            block_size=self.kv_cache_spec.block_size,
            topk_tokens=self.topk_tokens,
            compressed_kv_format=self.compressed_kv_format,
        )


class IluDeepseekV4FlashMLAMetadataBuilder(IluDeepseekV4SparseMLAMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS


class IluDeepseekV4SparseMLABackend(AttentionBackend):
    """DeepSeek-V4.1 sparse-MLA backend base.

    Subclasses ``AttentionBackend`` directly (not the V3.2
    ``FlashMLASparseBackend``): DeepSeek-V4.1 runs its own attention layer
    (``IluDeepseekV41Attention``), so it does not reuse the V3.2 builder or
    impl, and only needs to declare its own metadata builder, KV-cache
    layout, and the sparse-MLA capability flags.
    """

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["bfloat16"]

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int]:
        del kv_cache_spec
        rows = compressed_format().rows_per_page(512)
        return [rows, rows * 2]

    @staticmethod
    def get_builder_cls() -> type[IluDeepseekV4SparseMLAMetadataBuilder]:
        return IluDeepseekV4SparseMLAMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type[Any]:
        raise NotImplementedError(
            "IluDeepseekV4SparseMLABackend has no separate impl class; "
            "DeepSeek-V4.1 attention runs through IluDeepseekV41Attention."
        )

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # DeepSeek V4 layout: 448 NoPE + 64 RoPE = 512.
        return [512]

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return True

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        assert num_kv_heads == 1
        return (num_blocks, block_size, head_size)


class IluDeepseekV4FlashMLABackend(IluDeepseekV4SparseMLABackend):
    @staticmethod
    def get_name() -> str:
        return "FLASHMLA_SPARSE_DSV41"

    @staticmethod
    def get_builder_cls() -> type[IluDeepseekV4FlashMLAMetadataBuilder]:
        return IluDeepseekV4FlashMLAMetadataBuilder
