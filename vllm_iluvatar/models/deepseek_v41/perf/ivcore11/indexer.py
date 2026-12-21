# SPDX-License-Identifier: Apache-2.0
"""INT8 indexer metadata with the same compressed-page view as the shared worker."""

import os
from dataclasses import replace

import torch
from vllm import envs
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping
from vllm.v1.attention.backends.utils import split_decodes_and_prefills

from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV32IndexerMetadata,
    IluDeepseekV32IndexerPrefillMetadata,
    _indexer_page_size,
    split_indexer_prefill_chunks,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV41IndexerBackend as MainIndexerBackend,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV41IndexerMetadataBuilder as MainIndexerMetadataBuilder,
)

from .config import is_producer, resolve_indexer_role_backend

_DEFAULT_UPSTREAM_MAX_LOGITS_MB = 512
_IVCORE11_PRODUCER_DEFAULT_MAX_LOGITS_MB = 32
_IVCORE11_DEFAULT_MAX_LOGITS_MB = 64


def _resolve_prefill_max_logits_bytes(vllm_config: Any) -> int:
    configured = int(envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB)
    explicit_env = bool(os.environ.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "").strip())
    if explicit_env or configured != _DEFAULT_UPSTREAM_MAX_LOGITS_MB:
        return configured * 1024 * 1024
    # On 32 GiB BI-V150 PP1/PP3 stages, unconfigured upstream 512 MiB (or
    # 188-192 MiB BF16 logits buffers) exceeds the 44-78 MiB free VRAM headroom
    # and triggers XID 47 OOM during warmup or long C48 prefill.
    cap_mb = (
        _IVCORE11_PRODUCER_DEFAULT_MAX_LOGITS_MB
        if is_producer(vllm_config)
        else _IVCORE11_DEFAULT_MAX_LOGITS_MB
    )
    return cap_mb * 1024 * 1024


class IluDeepseekV41IndexerMetadataBuilder(MainIndexerMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device, **kwargs):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device, **kwargs)
        self._fuse_decode_metadata = bool(layer_names) and (
            resolve_indexer_role_backend(
                vllm_config, layer_names[0], vllm_config.model_config.hf_config
            )
            == "decode_indexer_501"
        )

    def _build_v41_fused_decode_metadata(
        self, common_attn_metadata, num_decodes, num_decode_tokens
    ):
        decode_metadata = self._build_fused_decode_metadata(
            common_attn_metadata, num_decodes, num_decode_tokens
        )
        decode_qsl_cpu = (
            common_attn_metadata.query_start_loc_cpu[: num_decodes + 1]
            - common_attn_metadata.query_start_loc_cpu[0]
        )
        decode_lens_cpu = torch.diff(decode_qsl_cpu)
        num_real_decode_tokens = int(decode_qsl_cpu[-1].item())
        max_q_len = int(decode_lens_cpu.max().item())
        nonzero_lens = decode_lens_cpu[decode_lens_cpu > 0]
        next_n = self.num_speculative_tokens + 1
        use_native = not self.use_flattening and max_q_len == next_n
        flatten = not use_native and max_q_len > 1
        if flatten and decode_metadata.decode_is_uniform:
            decode_metadata.decode_lens = decode_metadata.decode_lens[
                :num_real_decode_tokens
            ]
        if self.compress_ratio == 1:
            decode_metadata.seq_lens = common_attn_metadata.seq_lens[:num_decodes]
        decode_metadata.score_q_is_complete = (
            num_real_decode_tokens == num_decode_tokens
        )
        if (
            max_q_len in self.uniform_score_offsets
            and num_decode_tokens == num_decodes * max_q_len
            and not decode_metadata.requires_padding
            and int(decode_qsl_cpu[nonzero_lens.numel()]) == num_real_decode_tokens
        ):
            decode_metadata.uniform_score_q = self.uniform_score_offsets[max_q_len][
                : num_decodes + 1
            ]
        return decode_metadata

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> IluDeepseekV32IndexerMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_tokens = common_attn_metadata.num_actual_tokens

        # When the indexer cache is compressed (V4 ``compress_ratio > 1``)
        # ``common_attn_metadata.slot_mapping`` is the **uncompressed** slot
        # mapping prepared by the model runner. Override it with a compressed
        # version so the ``DeepseekCompressor`` (and any downstream consumer)
        # writes/reads at compressed-domain offsets matching the K-cache
        # layout.  CUDA-graph stability is preserved by reusing
        # ``self.compressed_slot_mapping_buffer``.
        indexer_block_table = common_attn_metadata.block_table_tensor
        if self.compress_ratio > 1:
            kernel_block_size = self.kernel_block_size
            storage_tokens = _indexer_page_size(self.kv_cache_spec, self.compress_ratio)
            if kernel_block_size is not None and storage_tokens > kernel_block_size:
                if storage_tokens % kernel_block_size:
                    raise ValueError(
                        "Indexer storage pages must contain whole kernel pages"
                    )
                factor = storage_tokens // kernel_block_size
                assert self._storage_block_table_buffer is not None
                assert indexer_block_table.shape[1] == self._kernel_block_table_width
                assert num_reqs <= self._storage_block_table_buffer.shape[0]
                indexer_block_table = self._storage_block_table_buffer[:num_reqs]
                torch.div(
                    common_attn_metadata.block_table_tensor[:num_reqs, ::factor],
                    factor,
                    rounding_mode="floor",
                    out=indexer_block_table,
                )
            padded_num_tokens = common_attn_metadata.slot_mapping.shape[0]
            get_compressed_slot_mapping(
                common_attn_metadata.num_actual_tokens,
                common_attn_metadata.slot_mapping,
                common_attn_metadata.query_start_loc,
                common_attn_metadata.seq_lens,
                indexer_block_table.clamp(min=0),
                self.kv_cache_spec.num_states,
                self.compress_ratio,
                out=self.compressed_slot_mapping_buffer,
            )
            # Expose the full CUDA-graph padded length (padding rows stay -1).
            slot_mapping = self.compressed_slot_mapping_buffer[:padded_num_tokens]
        else:
            slot_mapping = common_attn_metadata.slot_mapping

        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.reorder_batch_threshold,
                require_uniform=not self.use_flattening,
                treat_short_extends_as_decodes=self.pcp_world_size == 1,
            )
        )

        assert num_decodes + num_prefills == num_reqs
        assert num_decode_tokens + num_prefill_tokens == num_tokens

        prefill_metadata = None
        if num_prefills > 0:
            prefill_query_lens_cpu = torch.diff(
                query_start_loc_cpu[num_decodes : num_decodes + num_prefills + 1]
            )
            max_logits_bytes = _resolve_prefill_max_logits_bytes(self.vllm_config)
            # Upper bound is exact for prefill rows (the `[num_decodes:]`
            # slice below).
            assert common_attn_metadata.seq_lens_cpu_upper_bound is not None
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            # Logits width is compressed-domain for V4; budget M*N with
            # uncompressed N over-splits and inflates kernel launch count.
            compressed_seq_lens_cpu = (
                seq_lens_cpu // self.compress_ratio
                if self.compress_ratio > 1
                else seq_lens_cpu
            )
            # Split-INT8 indexer scores into BF16 logits (2 bytes/elem), with
            # both dsv41_kernels and ixformer padding row stride to 32 columns.
            chunk_specs = split_indexer_prefill_chunks(
                compressed_seq_lens_cpu[num_decodes:],
                prefill_query_lens_cpu,
                self.max_prefill_buffer_size,
                max_logits_bytes,
                request_offset=num_decodes,
                logits_elem_bytes=2,
                logits_width_align=32,
            )
            chunks = [
                self.build_one_prefill_chunk(
                    req_slice,
                    query_slice,
                    query_start_loc_cpu,
                    seq_lens_cpu,
                    indexer_block_table,
                    skip_kv_gather=query_slice.start > 0,
                )
                for req_slice, query_slice in chunk_specs
            ]
            prefill_metadata = IluDeepseekV32IndexerPrefillMetadata(
                chunks=chunks,
            )

        decode_metadata = None
        if (
            self._fuse_decode_metadata
            and not num_prefills
            and 0 < num_decodes <= 8
            and 0 < num_decode_tokens <= 64
            and self.compress_ratio in (1, 2)
        ):
            decode_metadata = self._build_v41_fused_decode_metadata(
                replace(common_attn_metadata, block_table_tensor=indexer_block_table),
                num_decodes,
                num_decode_tokens,
            )
        elif num_decodes > 0:
            torch.diff(
                common_attn_metadata.query_start_loc[: num_decodes + 1],
                out=self.decode_lens_buffer[:num_decodes],
            )
            decode_lens = self.decode_lens_buffer[:num_decodes]
            self.per_req_decode_lens_buffer[:num_decodes].copy_(
                self.decode_lens_buffer[:num_decodes]
            )
            decode_lens_cpu = torch.diff(
                common_attn_metadata.query_start_loc_cpu[: num_decodes + 1]
            )

            seq_lens = common_attn_metadata.seq_lens[:num_decodes]
            block_table = common_attn_metadata.block_table_tensor[:num_decodes, ...]

            max_decode_len = int(decode_lens_cpu.max().item())
            next_n = 1 + self.num_speculative_tokens
            use_native = not self.use_flattening and max_decode_len == next_n

            seq_lens, block_table, decode_lens, batch_size, requires_padding = (
                self._prepare_decode_tensors(
                    seq_lens=seq_lens,
                    block_table=block_table,
                    decode_lens=decode_lens,
                    decode_lens_cpu=decode_lens_cpu,
                    query_start_loc=common_attn_metadata.query_start_loc[:num_decodes],
                    num_decodes=num_decodes,
                    num_decode_tokens=num_decode_tokens,
                    use_native=use_native,
                    next_n=next_n,
                    max_decode_len=max_decode_len,
                )
            )

            # Leave the runner's kernel-page metadata unchanged for MLA/tail
            # consumers. Indexer decode reads the same table as its writer and
            # prefill, with no second mapping or decode-only allocation.
            indexer_common_metadata = replace(
                common_attn_metadata, block_table_tensor=indexer_block_table
            )
            decode_metadata = self.build_decode_metadata(
                indexer_common_metadata, num_decodes, decode_lens, num_decode_tokens
            )
        attn_metadata = IluDeepseekV32IndexerMetadata(
            seq_lens=common_attn_metadata.seq_lens,
            num_reqs=common_attn_metadata.num_reqs,
            max_query_len=common_attn_metadata.max_query_len,
            max_seq_len=common_attn_metadata.max_seq_len,
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            query_start_loc=common_attn_metadata.query_start_loc,
            slot_mapping=slot_mapping,
            head_dim=128,
            block_table=indexer_block_table,
            token_to_req_indices=common_attn_metadata.token_to_req_indices(
                self.req_id_per_token_buffer
            ),
            num_states=int(self.kv_cache_spec.num_states),
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            prefill=prefill_metadata,
            decode=decode_metadata,
            pcp_world_size=self.pcp_world_size,
        )

        return attn_metadata


class IluDeepseekV41IndexerBackend(MainIndexerBackend):
    @staticmethod
    def get_builder_cls():
        return IluDeepseekV41IndexerMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [64]


class IluDeepseekV41IndexerRatio2Backend(IluDeepseekV41IndexerBackend):
    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [128]


def indexer_backend_cls(compress_ratio):
    return (
        IluDeepseekV41IndexerRatio2Backend
        if compress_ratio == 2
        else IluDeepseekV41IndexerBackend
    )
