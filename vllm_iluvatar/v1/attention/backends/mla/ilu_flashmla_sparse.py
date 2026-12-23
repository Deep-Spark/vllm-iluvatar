# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import ixformer.inference.functions as ixf_ops
import ixformer.inference.functions as ixfops
import numpy as np
import torch
import vllm.envs as envs
from ixformer.inference.functions.models.glm5next import global_pool_indices
from vllm import _custom_ops as ops
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_dcp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import (
    MLACommonMetadata,
    get_mla_dims,
)
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SharedTopkIndicesBuffer,
    SparseMLACommonImpl,
    SparseMLACommonMetadataBuilder,
    SparseMLAPrefillMetadata,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionLayer,
    AttentionMetadata,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.compressor_utils import (
    get_compressed_slot_mapping,
)
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.hisparse.runtime import build_hisparse_prefill_staging_plan
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

# The fixed ixAttn sparse MLA kernel maps Q rows to grid.y.
_IXATTN_POOL4_MAX_QUERY_ROWS = 65535


def validate_ixattn_pool4_query_rows(
    rows: int, *, name: str = "Q rows per step"
) -> None:
    if rows > _IXATTN_POOL4_MAX_QUERY_ROWS:
        raise ValueError(
            f"CQ ixAttn pool4 requires {name} <= {_IXATTN_POOL4_MAX_QUERY_ROWS}, "
            f"got {rows}. Lower max_num_batched_tokens and use chunked prefill."
        )


if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    from vllm.model_executor.models.deepseek_v2 import Indexer
    from vllm.v1.kv_cache_interface import KVCacheSpec


"""
NOTE: FlashMLA Sparse uses an fp8 cache with the following format

In the "FP8 with scale" format, each token's KV cache is 656 Bytes,
structured as:
-   **First 512 bytes:** The "quantized NoPE" part, containing 512
    `float8_e4m3` values.
-   **Next 16 bytes:** Scale factors, containing 4 `float32` values.
    The first `float32` is the scale for the first 128 `float8_e4m3` values,
    the second for the next 128, and so on.
-   **Last 128 bytes:** The "RoPE" part, containing 64 `bfloat16` values. This
    part is not quantized for accuracy.
"""


class IluFlashMLASparseBackend(AttentionBackend):
    @classmethod
    def supports_pcp(cls) -> bool:
        # SparseMLACommonImpl advertises PCP, but the plugin V4 cache path
        # does not implement its gather contract. GLM overrides this below.
        return False

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8_ds_mla",
        "fp8",  # alias for fp8_ds_mla
    ]

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: "KVCacheSpec | None" = None,
    ) -> list[int | MultipleOf]:
        return [64]

    @staticmethod
    def get_name() -> str:
        return "FLASHMLA_SPARSE"

    @staticmethod
    def get_builder_cls() -> type["IluFlashMLASparseMetadataBuilder"]:
        return IluFlashMLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["IluFlashMLASparseImpl"]:
        return IluFlashMLASparseImpl

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # 576: bf16 latent (kv_lora + rope). 640: GLM DSA fp8 packed row
        # (512 e4m3 bytes + 64 bf16 RoPE values as uint8).
        return [576, 640]

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major in [9, 10]


@dataclass
class IluFlashMLASparseMetadata(AttentionMetadata):
    num_reqs: int
    max_query_len: int
    max_seq_len: int

    # Decode/prefill split of the (already reordered) batch. Consumed by the
    # MoE decode dispatch (``_is_only_decode``) to pick the GEMV path.
    num_decodes: int
    num_prefills: int

    num_actual_tokens: int  # Number of tokens excluding padding.
    query_start_loc: torch.Tensor
    query_start_loc_cpu: torch.Tensor | None
    seq_lens: torch.Tensor
    slot_mapping: torch.Tensor

    block_table: torch.Tensor
    req_id_per_token: torch.Tensor
    # Community MLAAttention also reads these. Ilu SparseMLA stays on the MQA
    # kernel; under HiSparse ``prefill`` is upstream ``SparseMLAPrefillMetadata``
    # with ``host_staging_plan`` filled and ``prefill_backend=None`` (no dense MHA).
    num_decode_tokens: int = 0
    prefill_max_seq_len: int = 0
    prefill: SparseMLAPrefillMetadata | None = None
    block_size: int = 64
    topk_tokens: int = 2048
    # DeepSeek-V4: compress_ratio carried per-group (4 / 128). Defaults to 1 so the
    # legacy V3.2 path (no compressor) keeps the same metadata shape.
    compress_ratio: int = 1

    # Pre-computed C128A topk metadata (only populated when compress_ratio == 128).
    # Decode rows: paged global slot ids + per-token valid lengths.
    c128a_global_decode_topk_indices: torch.Tensor | None = None
    c128a_decode_topk_lens: torch.Tensor | None = None
    # Prefill rows: local indices [0, n-1, -1, ...] consumed by
    # ds4_combine_topk_swa_indices.
    c128a_prefill_topk_indices: torch.Tensor | None = None

    # fp8-only (dormant for W4A8, stays None): merged all-token global-paged
    # C128A top-k, i.e. decode-global rows concatenated with globalized prefill
    # rows over ``[0:num_actual_tokens]``. Populated once per step by
    # ``IluDeepseekV4Fp8FlashMLASparseMetadataBuilder`` (方案 A) so the fp8
    # ``forward_mqa`` reads the ready-to-use extra top-k directly instead of
    # re-globalizing/merging per C128 layer. Both are views of fixed-address
    # builder buffers for CUDA-graph capture/replay.
    c128a_global_topk_indices: torch.Tensor | None = None  # [num_actual, W] int32
    c128a_topk_lens: torch.Tensor | None = None  # [num_actual] int32
    pcp_world_size: int = 1
    dcp_world_size: int = 1
    dcp_rank: int = 0
    cp_kv_cache_interleave_size: int = 1


_C128A_TOPK_ALIGNMENT = 128


class IluFlashMLASparseMetadataBuilder(
    SparseMLACommonMetadataBuilder[IluFlashMLASparseMetadata]
):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        self.vllm_config = vllm_config
        self.layer_names = layer_names
        self.kv_cache_spec = kv_cache_spec
        self.model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        self.pcp_world_size = parallel_config.prefill_context_parallel_size
        self.cp_kv_cache_interleave_size = parallel_config.cp_kv_cache_interleave_size
        dcp_size = parallel_config.decode_context_parallel_size
        if dcp_size > 1 and getattr(kv_cache_spec, "dcp_sharded", True):
            try:
                dcp_group = get_dcp_group()
                self.dcp_world_size = dcp_group.world_size
                self.dcp_rank = dcp_group.rank_in_group
            except AssertionError:
                self.dcp_world_size = 1
                self.dcp_rank = 0
        else:
            self.dcp_world_size = 1
            self.dcp_rank = 0
        self.device = device

        # Treat requests with query length <= 1 as decodes to match the
        # DeepGEMM indexer constraint (fp8_paged_mqa_logits only supports next_n <= 2)
        self._init_reorder_batch_threshold(
            1,
            supports_spec_as_decode=True,
            supports_dcp_with_varlen=(self.cp_kv_cache_interleave_size == 1),
        )

        self.num_heads = self.model_config.get_num_attention_heads(parallel_config)
        self.mla_dims = get_mla_dims(self.model_config)
        self.topk_tokens = vllm_config.model_config.hf_text_config.index_topk
        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        # Shape: [max_num_seqs], all elements = topk_tokens (constant for full-CG)
        self.topk_tokens_tensor = torch.full(
            (max_num_seqs,), self.topk_tokens, device=device, dtype=torch.int32
        )
        # Shape: [max_num_seqs], all elements = max_model_len
        self.max_model_len_tensor = torch.full(
            (max_num_seqs,),
            self.model_config.max_model_len,
            device=device,
            dtype=torch.int32,
        )
        # this is ignored by `flash_mla_with_kvcache` if indices not None
        self.dummy_block_table = torch.empty(
            (max_num_seqs, 1), dtype=torch.int32, device=self.device
        )

        # Zero-initialised so the CUDA-graph padding tail stays zero without a
        # full-buffer fill on every step; only ``[:num_tokens]`` is rewritten.
        self.req_id_per_token_buffer = torch.zeros(
            (max_num_batched_tokens,),
            dtype=torch.int32,
            device=device,
        )
        # Pinned staging for the above. Uploading straight from the numpy
        # result would copy from pageable memory, which blocks the host until
        # the previous step's CUDA graph has drained.
        #
        # Round-robin over one buffer per in-flight step, matching
        # UvaBufferPool: the upload is non_blocking and we keep these buffers
        # alive, so nothing stops the host from reaching the next build before
        # the GPU has run the previous copy. Reusing a single buffer lets that
        # write land in the copy the GPU has not read yet.
        self._req_id_per_token_depth = max(2, vllm_config.max_concurrent_batches)
        self._req_id_per_token_hosts = [
            torch.zeros(
                (max_num_batched_tokens,),
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self._req_id_per_token_depth)
        ]
        self._req_id_per_token_nps = [t.numpy() for t in self._req_id_per_token_hosts]
        self._req_id_per_token_slot = 0

        # DeepSeek-V4 detection: hf_config carries compress_ratios for V4.
        hf_config = vllm_config.model_config.hf_text_config
        self.is_deepseek_v4 = (
            hasattr(hf_config, "compress_ratios")
            and len(getattr(hf_config, "compress_ratios", []) or []) > 0
        )
        self.compress_ratio = 1
        if self.is_deepseek_v4 and hasattr(self.kv_cache_spec, "tokens_per_state"):
            self.compress_ratio = self.kv_cache_spec.tokens_per_state

        # Pre-allocate compressed slot mapping buffer for CUDA graph address
        # stability when this group needs compression (compress_ratio > 1).
        if self.compress_ratio > 1:
            self.compressed_slot_mapping_buffer = torch.empty(
                max_num_batched_tokens,
                dtype=torch.int64,
                device=self.device,
            )

        # Pre-allocate C128A topk buffers (only this group needs them).
        if self.compress_ratio == 128:
            # Pad to B_TOPK alignment (128 covers h_q in {64, 128}). Padded slots
            # stay -1 and decode_lens caps them via topk_length so the extra
            # columns are no-op.
            c128a_max_compressed = cdiv(
                self.model_config.max_model_len, self.compress_ratio
            )
            c128a_max_compressed = (
                cdiv(c128a_max_compressed, _C128A_TOPK_ALIGNMENT)
                * _C128A_TOPK_ALIGNMENT
            )
            self.c128a_max_compressed = c128a_max_compressed
            self.c128a_global_decode_buffer = torch.empty(
                (max_num_batched_tokens, c128a_max_compressed),
                dtype=torch.int32,
                device=self.device,
            )
            self.c128a_decode_lens_buffer = torch.empty(
                max_num_batched_tokens,
                dtype=torch.int32,
                device=self.device,
            )
            self.c128a_prefill_buffer = torch.empty(
                (max_num_batched_tokens, c128a_max_compressed),
                dtype=torch.int32,
                device=self.device,
            )

        self.supports_draft_decode_metadata_update = (
            self.compress_ratio == 1
            and self.dcp_world_size == 1
            and self.pcp_world_size == 1
            and not self.is_deepseek_v4
        )

    def update_draft_decode_metadata(
        self, _metadata: IluFlashMLASparseMetadata
    ) -> None:
        pass

    def _build_c128a_metadata(
        self,
        cm: CommonAttentionMetadata,
        req_id_per_token: torch.Tensor,
        num_decodes: int,
        num_decode_tokens: int,
        num_prefill_tokens: int,
    ) -> dict[str, torch.Tensor | None]:
        """Pre-compute C128A topk metadata (decode + prefill in a single launch)."""
        num_total = num_decode_tokens + num_prefill_tokens
        if num_total == 0:
            return {}

        assert cm.positions is not None, (
            "positions is required for C128A metadata build"
        )
        # ixformer requires positions / slot_mapping / token_to_req to share
        # the same leading dimension (= num_total). CUDA-graph capture may
        # allocate longer tensors; always slice to the active token count.
        assert cm.slot_mapping.shape[0] >= num_total, (
            f"C128A slot_mapping length {cm.slot_mapping.shape[0]} < "
            f"num_total={num_total}"
        )
        assert req_id_per_token.shape[0] >= num_total, (
            f"C128A req_id_per_token length {req_id_per_token.shape[0]} < "
            f"num_total={num_total}"
        )

        # Compressed-domain block size used by the kernel for paged lookup.
        # ``self.kv_cache_spec.block_size`` is the per-group kernel-aligned block
        # size (V4 main MLA: 256), so the compressed page size is 256/128 = 2.
        block_size = self.kv_cache_spec.block_size // self.compress_ratio

        positions_int32 = cm.positions[:num_total]
        if positions_int32.dtype != torch.int32:
            positions_int32 = positions_int32.to(torch.int32)

        global_decode, decode_lens, prefill_local = ixfops.build_c128a_topk_metadata(
            positions_int32,
            self.compress_ratio,
            num_decode_tokens,
            req_id_per_token[:num_total],
            cm.block_table_tensor[:num_decodes],
            block_size,
            cm.slot_mapping[:num_total],
            self.c128a_global_decode_buffer,
            self.c128a_decode_lens_buffer,
            self.c128a_prefill_buffer,
            max_compressed_tokens=self.c128a_max_compressed,
        )

        result: dict[str, torch.Tensor | None] = {}
        if num_decode_tokens > 0:
            result["c128a_global_decode_topk_indices"] = global_decode.view(
                num_decode_tokens, 1, -1
            )
            result["c128a_decode_topk_lens"] = decode_lens
        if num_prefill_tokens > 0:
            result["c128a_prefill_topk_indices"] = prefill_local
        return result

    def _stage_req_id_per_token(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> torch.Tensor:
        """Upload this step's token -> request index map.

        Staging rotates over one pinned buffer per in-flight step. The upload is
        non-blocking and these buffers outlive the step, so a single shared
        buffer would let the next build's host write land in a copy the GPU has
        not executed yet.
        """
        num_tokens = common_attn_metadata.num_actual_tokens
        starts = np.asarray(common_attn_metadata.query_start_loc_cpu, dtype=np.int32)
        seg_lengths = np.diff(starts)
        req_id_per_token = np.repeat(
            np.arange(seg_lengths.shape[0], dtype=np.int32), seg_lengths
        )
        num_real = req_id_per_token.shape[0]

        self._req_id_per_token_slot = (
            self._req_id_per_token_slot + 1
        ) % self._req_id_per_token_depth
        host = self._req_id_per_token_hosts[self._req_id_per_token_slot]
        host_np = self._req_id_per_token_nps[self._req_id_per_token_slot]
        host_np[:num_real] = req_id_per_token
        # Zero-fill the cudagraph padding tail.
        host_np[num_real:num_tokens] = 0
        self.req_id_per_token_buffer[:num_tokens].copy_(
            host[:num_tokens], non_blocking=True
        )
        return self.req_id_per_token_buffer[:num_tokens]

    def _build_req_id_per_token(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> torch.Tensor:
        """Build from device boundaries without reusing an in-flight host source."""
        num_tokens = common_attn_metadata.num_actual_tokens
        result = self.req_id_per_token_buffer[:num_tokens]
        if num_tokens == 0:
            return result
        request_ids = common_attn_metadata.token_to_req_indices(
            self.req_id_per_token_buffer
        )
        # Other attention groups may have populated the common mapping cache.
        # Keep this builder's captured input address regardless of cache reuse.
        if request_ids.data_ptr() != result.data_ptr():
            result.copy_(request_ids)
        return result

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> IluFlashMLASparseMetadata:
        cm = common_attn_metadata
        if (
            type(self)._stage_req_id_per_token
            is IluFlashMLASparseMetadataBuilder._stage_req_id_per_token
            and getattr(torch, "corex_arch", None) == "ivcore30"
        ):
            req_id_per_token = self._build_req_id_per_token(cm)
        else:
            req_id_per_token = self._stage_req_id_per_token(cm)

        # V4 main MLA: convert raw token slot_mapping to compressed-domain so
        # ``DeepseekCompressor._fused_kernel`` writes to the right cache slot.
        slot_mapping = cm.slot_mapping
        if self.compress_ratio > 1:
            slot_mapping = get_compressed_slot_mapping(
                cm.num_actual_tokens,
                cm.slot_mapping,
                cm.query_start_loc,
                cm.seq_lens,
                cm.block_table_tensor.clamp(min=0),
                self.kv_cache_spec.num_states,
                self.compress_ratio,
                out=self.compressed_slot_mapping_buffer,
            )

        # Match SWA's decode split (no `require_uniform=True`) so the per-token
        # output rows line up with `q` in `_forward_decode` / `_forward_prefill`.
        (
            num_decodes,
            num_prefills,
            num_decode_tokens,
            num_prefill_tokens,
        ) = split_decodes_and_prefills(
            cm,
            decode_threshold=self.reorder_batch_threshold or 1,
            treat_short_extends_as_decodes=self.pcp_world_size == 1,
        )

        c128a_fields: dict[str, torch.Tensor | None] = {}
        if self.is_deepseek_v4 and self.compress_ratio == 128:
            c128a_fields = self._build_c128a_metadata(
                cm,
                req_id_per_token,
                num_decodes=num_decodes,
                num_decode_tokens=num_decode_tokens,
                num_prefill_tokens=num_prefill_tokens,
            )

        prefill_meta: SparseMLAPrefillMetadata | None = None
        if (
            num_prefills > 0
            and self.vllm_config.attention_config.hisparse_config is not None
        ):
            # Align with SparseMLACommonMetadataBuilder + upstream #68967:
            # emit SparseMLAPrefillMetadata for HiSparse even without a dense
            # prefill backend (Ilu stays on SPARSE_MQA).
            seq_lens_cpu = cm.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None, (
                "HiSparse prefill staging needs seq_lens_cpu_upper_bound"
            )
            block_size = self.kv_cache_spec.block_size
            block_table = cm.block_table_tensor[num_decodes:]
            prefill_seq_lens_cpu = seq_lens_cpu[
                num_decodes : num_decodes + num_prefills
            ]
            staging_block_capacity = int(
                ((prefill_seq_lens_cpu + block_size - 1) // block_size).sum().item()
            )
            staging_plan = build_hisparse_prefill_staging_plan(
                block_table,
                cm.seq_lens[num_decodes:],
                block_size,
                staging_block_capacity,
            )
            (
                prefill_query_start_loc,
                prefill_max_query_len,
                prefill_query_lens_cpu,
            ) = self._build_prefill_fields(cm, num_decodes, num_prefills)
            assert prefill_query_start_loc is not None
            prefill_meta = SparseMLAPrefillMetadata(
                block_table=block_table,
                query_start_loc=prefill_query_start_loc,
                max_query_len=prefill_max_query_len,
                query_lens_cpu=prefill_query_lens_cpu,
                chunked_context=None,
                q_data_type=self.model_config.dtype,
                output_dtype=self.model_config.dtype,
                prefill_backend=None,
                use_dense_mha=False,
                topk_mask_workspace=None,
                host_staging_plan=staging_plan,
            )

        metadata = IluFlashMLASparseMetadata(
            num_reqs=cm.num_reqs,
            max_query_len=cm.max_query_len,
            max_seq_len=cm.max_seq_len,
            num_decodes=num_decodes,
            num_prefills=num_prefills,
            num_decode_tokens=num_decode_tokens,
            # Batch max rather than the prefill-only max: a safe upper bound for
            # the one comparison the community layer makes with it.
            prefill_max_seq_len=cm.max_seq_len,
            num_actual_tokens=cm.num_actual_tokens,
            query_start_loc=cm.query_start_loc,
            query_start_loc_cpu=cm.query_start_loc_cpu,
            seq_lens=cm.seq_lens,
            slot_mapping=slot_mapping,
            block_table=cm.block_table_tensor,
            req_id_per_token=req_id_per_token,
            block_size=self.kv_cache_spec.block_size,
            topk_tokens=self.topk_tokens,
            compress_ratio=self.compress_ratio,
            pcp_world_size=self.pcp_world_size,
            dcp_world_size=self.dcp_world_size,
            dcp_rank=self.dcp_rank,
            cp_kv_cache_interleave_size=self.cp_kv_cache_interleave_size,
            prefill=prefill_meta,
            **c128a_fields,
        )

        return metadata


class IluFlashMLASparseImpl(
    SparseMLACommonImpl[IluFlashMLASparseMetadata], SharedTopkIndicesBuffer
):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        # MLA Specific Arguments
        topk_indices_buffer: torch.Tensor | None = None,
        indexer: "Indexer | None" = None,
        **mla_args,
    ) -> None:
        index_group_builder = mla_args.pop("index_group_builder", None)
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_lora_rank: int = mla_args["kv_lora_rank"]
        self.qk_nope_head_dim = mla_args["qk_nope_head_dim"]
        self.qk_rope_head_dim = mla_args["qk_rope_head_dim"]
        self.qk_head_dim = mla_args["qk_head_dim"]
        self.v_head_dim = mla_args["v_head_dim"]
        self.kv_b_proj = mla_args["kv_b_proj"]
        # Keep the indexer, not just the buffer the base class snapshots from it:
        # under MTP+PP the indexer swaps its buffer between the target and draft
        # passes, so forward_mqa has to re-read it rather than use the snapshot.
        self._indexer = indexer
        self.softmax_scale = scale
        self.init_topk_indices_buffer(indexer, topk_indices_buffer)
        self.index_group = None
        self.index_group_index = 0
        if index_group_builder is not None:
            self.index_group, self.index_group_index = (
                index_group_builder.register_layer(
                    indexer is not None,
                    get_current_vllm_config(),
                    head_size=self.head_size,
                    kv_cache_dtype=self.kv_cache_dtype,
                )
            )
        # Prefill BF16 kernel requires 64 on Hopper, 128 on Blackwell
        self.prefill_padding = (
            128 if current_platform.is_device_capability_family(100) else 64
        )

        vllm_config = get_current_vllm_config()
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.use_int8_mla = envs.VLLM_ILU_MLA_ATTN_QUANT_TYPE == "INT8"
        self.mr_int8_plan = None
        self.mr_int8_sparse_mla = None
        self.mr_int8_get_workspace = None
        self.use_mr_int8_pool4_decode = False
        self._mr_int8_dp_size = 1
        self._glm_int8_scale = None
        self.use_pool4_decode = envs.VLLM_ILU_GLM5NEXT_MLA_POOL4_DECODE
        self.use_ixattn_kpool4 = (
            torch.corex_arch == "ivcore30"
            and getattr(indexer, "index_kpool", None) == 4
            and getattr(indexer, "compact_pool_indices", False)
        )
        self.use_ixattn_compact_pools = self.use_ixattn_kpool4 and bool(
            getattr(indexer, "compact_pool_indices", False)
        )
        self._reuse_ixattn_pool_indices = False
        if self.use_ixattn_kpool4:
            validate_ixattn_pool4_query_rows(max_tokens, name="max_num_batched_tokens")

        (self.q_concat_buffer,) = current_workspace_manager().get_simultaneous(
            ((max_tokens, num_heads, head_size), torch.bfloat16),
        )
        if self.use_ixattn_kpool4:
            from ixformer.inference.ixattn_backend import ixattn_available

            if (
                torch.corex_arch != "ivcore30"
                or not ixattn_available()
                or self.use_int8_mla
                or kv_cache_dtype not in ("auto", "bfloat16")
                or self.kv_lora_rank != 512
                or abs(self.softmax_scale - 1 / 16) > 1e-7
                or self.qk_rope_head_dim != 0
                or num_heads not in (16, 32, 64)
            ):
                raise ValueError(
                    "ixattn pool4 requires CQ BF16 MLA, latent=512, "
                    "scale=1/16, no RoPE, and 16/32/64 local heads"
                )
            token_buffer = self.topk_indices_buffer
            assert token_buffer is not None
            required_pools = (
                token_buffer.shape[1] + 1
                if self.use_ixattn_compact_pools
                else (token_buffer.shape[1] + 3) // 4
            )
            pool_columns = max(64, (required_pools + 63) // 64 * 64)
            self._ixattn_pool_starts = torch.empty(
                (max_tokens, 1, pool_columns),
                dtype=torch.int32,
                device=self.q_concat_buffer.device,
            )
            self._ixattn_token_counts = torch.empty(
                max_tokens,
                dtype=torch.int32,
                device=self.q_concat_buffer.device,
            )
            topk_hint = pool_columns * 4
            self._ixattn_decode_plans = [(0, 0)] + [
                ixfops.flash_mla_sparse_fwd_ixattn_workspace_size(
                    t, num_heads, topk_hint
                )
                for t in range(1, max_tokens + 1)
            ]
            scratch_bytes = max(size for size, _ in self._ixattn_decode_plans)
            self._ixattn_decode_workspace = (
                current_workspace_manager().get_persistent(
                    ("glm5next_ixattn_pool4", num_heads, max_tokens, topk_hint),
                    (scratch_bytes,),
                    torch.uint8,
                )
                if scratch_bytes
                else None
            )
            logger.info_once(
                "GLM5Next sparse MLA: ixattn kpool4, compact logical pools=%s; "
                "scratch capacity %d bytes",
                self.use_ixattn_compact_pools,
                scratch_bytes,
            )
        self.W_UK_T: torch.Tensor | None = None
        self.W_UV: torch.Tensor | None = None

    def _ixattn_physical_pool_rows(self, rows, topk_indices, attn_metadata, positions):
        if self._reuse_ixattn_pool_indices:
            # The MTP lifecycle compacts these together once after its first
            # pass. Later draft positions must not change the selected tail.
            pool_starts = self._ixattn_reuse_starts[:rows]
            token_counts = self._ixattn_reuse_counts[:rows]
        else:
            pool_starts = self._ixattn_pool_starts[:rows]
            token_counts = self._ixattn_token_counts[:rows]
            if self.use_ixattn_compact_pools:
                assert positions is not None
                ixfops.pool_indices_to_ixattn_kpool4(
                    topk_indices,
                    positions[:rows],
                    attn_metadata.req_id_per_token[:rows],
                    attn_metadata.block_table,
                    attn_metadata.block_size,
                    pool_starts,
                    token_counts,
                    row_slots=attn_metadata.slot_mapping.flatten()[:rows],
                )
            else:
                ixfops.indexer_to_ixattn_kpool4(
                    topk_indices,
                    attn_metadata.req_id_per_token[:rows],
                    attn_metadata.block_table,
                    attn_metadata.block_size,
                    pool_starts,
                    token_counts,
                )
        return pool_starts, token_counts

    def configure_mtp_pool_reuse(self, max_num_reqs: int) -> bool:
        """Own a disjoint, stable destination for the MTP decode graphs."""
        if not self.use_ixattn_compact_pools:
            return False
        assert max_num_reqs <= self._ixattn_pool_starts.shape[0]
        self._ixattn_reuse_max_reqs = max_num_reqs
        # Graph padding may exceed max_num_reqs. Those extra rows are always
        # empty; only the request-capacity prefix needs clearing per proposal.
        self._ixattn_reuse_starts = torch.full_like(self._ixattn_pool_starts, -1)
        self._ixattn_reuse_counts = torch.zeros_like(self._ixattn_token_counts)
        logger.info_once("GLM5Next MTP: reusing physical pool indices and token counts")
        return True

    def compact_mtp_pool_indices(self, slot_ids: torch.Tensor) -> None:
        capacity = self._ixattn_reuse_max_reqs
        ixfops.gather_kpool4_rows(
            self._ixattn_pool_starts,
            self._ixattn_token_counts,
            slot_ids,
            self._ixattn_reuse_starts[:capacity],
            self._ixattn_reuse_counts[:capacity],
        )

    def _prepare_bf16_up_proj_weights(self, act_dtype: torch.dtype) -> None:
        if self.W_UK_T is not None and self.W_UV is not None:
            return
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            get_and_maybe_dequant_weights,
        )

        kv_b_proj_weight = get_and_maybe_dequant_weights(
            self.kv_b_proj, out_dtype=act_dtype
        ).T
        assert kv_b_proj_weight.shape == (
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
        ), (
            f"{kv_b_proj_weight.shape=}, {self.kv_lora_rank=}, "
            f"{self.num_heads=}, {self.qk_nope_head_dim=}, {self.v_head_dim=}"
        )
        kv_b_proj_weight = kv_b_proj_weight.view(
            self.kv_lora_rank,
            self.num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        W_UK, W_UV = kv_b_proj_weight.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        self.W_UK_T = W_UK.permute(1, 2, 0).contiguous()
        self.W_UV = W_UV.transpose(0, 1).contiguous()

    def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
        self._prepare_bf16_up_proj_weights(act_dtype)

    def _k_up_proj(
        self, q_nope: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        self._prepare_bf16_up_proj_weights(q_nope.dtype)
        # q_nope: (B, N, P), self.W_UK_T: (N, P, L)
        q_t = q_nope.transpose(0, 1)  # (N, B, P)
        if out is not None:
            torch.bmm(q_t, self.W_UK_T, out=out.transpose(0, 1))
            return out
        ql = torch.bmm(q_t, self.W_UK_T)  # (N, B, L)
        return ql.transpose(0, 1)  # (B, N, L)

    def _v_up_proj(
        self, x: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        self._prepare_bf16_up_proj_weights(x.dtype)
        # x: (B, N, L), self.W_UV: (N, L, V)
        x_t = x.view(-1, self.num_heads, self.kv_lora_rank).transpose(0, 1)
        if out is None:
            out = torch.empty(
                x_t.shape[1],
                self.num_heads,
                self.v_head_dim,
                device=x.device,
                dtype=x.dtype,
            )
        torch.bmm(x_t, self.W_UV, out=out.transpose(0, 1))
        return out

    def forward_full(
        self,
        layer: "MLAAttention",
        q: torch.Tensor,
        k_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: MLACommonMetadata,
        output: torch.Tensor,
        positions: torch.Tensor | None = None,
        kv_cache_scale: list[torch.Tensor] | None = None,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        """Iluvatar-optimized forward_impl aligned with v0.17.0.

        Key differences from the default path:
        - Rotary embedding is applied inside (not in the wrapper)
        - KV cache write is done inside (not in forward())
        - Prefill uses ixf_ops.mla_rope for fused rope
        - Decode uses ixf_ops.flash_mla_with_kvcache_fused
        """
        if attn_metadata is None:
            _ = torch.empty(
                (
                    q.shape[0],
                    self.num_heads,
                    self.kv_lora_rank + self.qk_rope_head_dim,
                ),
                device=k_c_normed.device,
                dtype=k_c_normed.dtype,
            )
            output = torch.empty(
                output.shape[0],
                self.v_head_dim * self.num_heads,
                device=q.device,
                dtype=q.dtype,
            )
            return output

        if self.dcp_world_size == -1:
            self.dcp_world_size = get_dcp_group().world_size

        num_actual_toks = attn_metadata.num_actual_tokens
        # Inputs and outputs may be padded for CUDA graphs
        k_pe = k_pe.unsqueeze(1)
        q = q[:num_actual_toks, ...]
        k_c_normed = k_c_normed[:num_actual_toks, ...]
        k_pe = k_pe[:num_actual_toks, ...]
        positions = positions[:num_actual_toks, ...]
        num_mqa_tokens = q.size(0)
        if num_mqa_tokens < output.shape[0]:
            output[num_mqa_tokens:].zero_()
        if kv_cache_scale:
            kv_cache_scale = kv_cache_scale[0]
        if num_mqa_tokens > 0:
            q = q[:num_mqa_tokens]
            q_nope, q_pe = q.split(
                [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
            )
            if layer.rotary_emb is not None:
                q_pe, k_pe = layer.rotary_emb(positions[:num_actual_toks], q_pe, k_pe)

            if self.qk_rope_head_dim == 0:
                q = q.new_empty((num_mqa_tokens, self.num_heads, self.kv_lora_rank))
                self._k_up_proj(q_nope, out=q)
            else:
                q_nope = self._k_up_proj(q_nope)
                q_nope = q_nope.view(-1, self.num_heads, self.kv_lora_rank)
                q = torch.cat([q_nope, q_pe], dim=-1)
            if getattr(layer, "hisparse_cache", None) is not None:
                if (
                    self.use_int8_mla
                    or self.mr_int8_sparse_mla is not None
                    or kv_cache.dtype != torch.bfloat16
                ):
                    raise NotImplementedError("Iluvatar HiSparse MLA requires BF16 KV")
                layer.prepare_kv_cache_update(attn_metadata)
                layer.update_kv_cache(
                    k_c_normed,
                    k_pe,
                    kv_cache,
                    attn_metadata.slot_mapping.flatten(),
                    attn_metadata,
                    self.kv_cache_dtype,
                    layer._k_scale,
                )
                layer.hisparse_cache.finish_kv_update()
                attn_out = self._forward_hisparse_bf16(
                    q, kv_cache, attn_metadata, backend
                )
            else:
                if kv_cache.numel() > 0:
                    if self.mr_int8_sparse_mla is not None:
                        from ixformer.inference.functions.ops.kv_cache.int8.paged_writers import (
                            store_mla_int8_paged_cache,
                        )

                        slots = attn_metadata.slot_mapping.flatten()
                        fixed_scale = None
                        plan = self.mr_int8_plan
                        if plan is not None and plan.scale_mode != "dynamic":
                            if self._glm_int8_scale is None:
                                raise RuntimeError(
                                    "GLM INT8 scale was not bound after loading weights"
                                )
                            if attn_metadata.num_prefills:
                                prefill = slice(attn_metadata.num_decode_tokens, None)
                                self._glm_int8_scale.prepare_prefill(
                                    k_c_normed[prefill], slots[prefill]
                                )
                            fixed_scale = self._glm_int8_scale.value
                        store_mla_int8_paged_cache(
                            k_c_normed, kv_cache, slots, fixed_scale=fixed_scale
                        )
                    elif self.use_int8_mla:
                        # block_num, block_size, 2 = kv_cache_scale.shape
                        nope_scale_cache, rope_scale_cache = kv_cache_scale.unbind(2)
                        nope_scale_cache = nope_scale_cache.unsqueeze(-1)
                        rope_scale_cache = rope_scale_cache.unsqueeze(-1)
                        nope_i8, nope_scale = ixf_ops.scaled_int8_quant_for_attn(
                            k_c_normed.unsqueeze(1), 2
                        )
                        rope_i8, rope_scale = ixf_ops.scaled_int8_quant_for_attn(
                            k_pe, 2
                        )
                        kv_i8 = torch.cat([nope_i8, rope_i8], dim=-1).squeeze(1)
                        kv_cache_scale = (nope_scale_cache, rope_scale_cache)
                        ixf_ops.concat_and_cache_dsa_int8(
                            kv_i8,
                            nope_scale,
                            rope_scale,
                            kv_cache,
                            nope_scale_cache,
                            rope_scale_cache,
                            attn_metadata.slot_mapping.flatten(),
                        )
                    else:
                        ixf_ops.concat_and_cache_mla(
                            k_c_normed,
                            k_pe,
                            kv_cache,
                            attn_metadata.slot_mapping.flatten(),
                            kv_cache_dtype=self.kv_cache_dtype,
                            scale=layer._k_scale,
                        )
                attn_out = self.forward_mqa(
                    q,
                    kv_cache,
                    attn_metadata,
                    self,
                    kv_cache_scale,
                    **(
                        {"positions": positions}
                        if self.use_ixattn_compact_pools
                        else {}
                    ),
                    **({"backend": backend} if backend is not None else {}),
                )
            output_view = output.view(-1, self.num_heads, self.v_head_dim)
            self._v_up_proj(attn_out, out=output_view[:num_actual_toks])

        return output.view(output.shape[0], self.v_head_dim * self.num_heads)

    def _forward_mr_int8_kv(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: IluFlashMLASparseMetadata,
    ) -> torch.Tensor:
        from vllm_iluvatar.v1.attention.paged_int8 import borrow_workspace_tensors

        assert self.mr_int8_sparse_mla is not None
        assert self.mr_int8_get_workspace is not None
        if attn_metadata.block_size != cache.size(1):
            raise ValueError("GLM MR INT8 KV block table and physical pages disagree")
        use_pool4 = (
            getattr(self, "use_mr_int8_pool4_decode", False)
            and getattr(self._indexer, "compact_pool_indices", False)
            and q.shape[1] in (32, 64)
            and q.shape[-1] == cache.shape[-1] == 512
            and attn_metadata.block_size >= 4
            and attn_metadata.block_size % 4 == 0
        )
        slots, lengths = global_pool_indices(
            topk_indices[:, : attn_metadata.topk_tokens // 4],
            attn_metadata.req_id_per_token,
            attn_metadata.block_table,
            attn_metadata.seq_lens,
            attn_metadata.query_start_loc,
            attn_metadata.block_size,
            expand=not use_pool4,
        )
        query = q.unsqueeze(1)
        if not query.is_contiguous():
            query = query.contiguous()
        output = torch.empty_like(query)
        ind = slots.unsqueeze(1)
        if ind.dtype != torch.int32 or not ind.is_contiguous():
            ind = ind.to(dtype=torch.int32, memory_format=torch.contiguous_format)
        lens = lengths.reshape(-1)
        if lens.dtype != torch.int32 or not lens.is_contiguous():
            lens = lens.to(dtype=torch.int32, memory_format=torch.contiguous_format)
        kpool = 4 if use_pool4 else 1
        compute_mode = getattr(self, "mr_int8_compute_mode", "default")
        args = (query, cache, ind, lens, output, self.softmax_scale)
        if compute_mode != "default":
            workspace_bytes = self.mr_int8_get_workspace(
                *args, kpool=kpool, compute_mode=compute_mode
            )
            workspace = (
                borrow_workspace_tensors(
                    ((workspace_bytes,), torch.uint8), device=q.device
                )[0]
                if workspace_bytes
                else None
            )
            self.mr_int8_sparse_mla(
                *args, workspace=workspace, kpool=kpool, compute_mode=compute_mode
            )
        else:
            workspace_bytes = self.mr_int8_get_workspace(*args, kpool=kpool)
            workspace = (
                borrow_workspace_tensors(
                    ((workspace_bytes,), torch.uint8), device=q.device
                )[0]
                if workspace_bytes
                else None
            )
            self.mr_int8_sparse_mla(*args, workspace=workspace, kpool=kpool)
        return output.squeeze(1)

    def record_logical_topk_ready(self) -> None:
        if self.index_group is not None:
            self.index_group.set_logical_topk_ready(self.index_group_index)

    def _forward_hisparse_bf16(self, q, host_cache, metadata, backend):
        return self._forward_hisparse(
            q, host_cache, metadata, backend, self._bf16_flash_mla_kernel
        )

    def _forward_hisparse(self, q, host_cache, metadata, backend, attend):
        from .hisparse_helper import (
            hisparse_decode_kv_and_topk,
            hisparse_prefill_kv_and_topk,
        )

        group = self.index_group
        assert isinstance(group, HiSparseMLAIndexGroup)
        layer_index = self.index_group_index
        logical = self.topk_indices_buffer[: q.shape[0]]
        decode_rows = min(metadata.num_decode_tokens, q.shape[0])
        parts = []
        if decode_rows:
            kv, indices, lengths = hisparse_decode_kv_and_topk(
                group, layer_index, logical[:decode_rows], metadata
            )
            parts.append(attend(q[:decode_rows], kv, indices, lengths, backend=backend))
        if decode_rows < q.shape[0]:
            kv, indices, lengths = hisparse_prefill_kv_and_topk(
                group,
                layer_index,
                logical[decode_rows:],
                metadata,
                host_kv=host_cache,
                layer_cache=group.cache(layer_index),
                num_decode_tokens=decode_rows,
            )
            parts.append(attend(q[decode_rows:], kv, indices, lengths, backend=backend))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def _forward_bf16_kv(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: IluFlashMLASparseMetadata,
        *,
        backend: str | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_ixattn_kpool4:
            rows = q.shape[0]
            if rows == 0:
                return torch.empty_like(q)
            validate_ixattn_pool4_query_rows(rows)
            if not kv_c_and_k_pe_cache.is_contiguous():
                raise ValueError("ixattn pool4 requires a contiguous latent KV cache")
            pool_starts, token_counts = self._ixattn_physical_pool_rows(
                rows, topk_indices, attn_metadata, positions
            )
            _, num_splits = self._ixattn_decode_plans[rows]
            return ixfops.flash_mla_sparse_fwd(
                q=q,
                kv=kv_c_and_k_pe_cache.view(-1, 1, q.shape[-1]),
                indices=pool_starts,
                topk_length=token_counts,
                sm_scale=self.softmax_scale,
                kpool=4,
                backend="ixattn",
                workspace=self._ixattn_decode_workspace if num_splits > 1 else None,
                num_splits=num_splits,
            )

        compact_pools = bool(getattr(self._indexer, "compact_pool_indices", False))
        pool_prefill = (
            compact_pools
            and attn_metadata.num_prefills > 0
            and q.shape[1] in (16, 32, 64)
            and q.shape[-1] == 512
            and kv_c_and_k_pe_cache.shape[-1] == 512
        )
        pool_decode = (
            compact_pools
            and self.use_pool4_decode
            and attn_metadata.num_prefills == 0
            and q.shape[1] in (32, 64)
            and q.shape[-1] == 512
            and kv_c_and_k_pe_cache.shape[-1] == 512
        )
        if compact_pools:
            selected_pools = attn_metadata.topk_tokens // 4
            topk_indices, topk_lens = global_pool_indices(
                topk_indices[:, :selected_pools],
                attn_metadata.req_id_per_token,
                attn_metadata.block_table,
                attn_metadata.seq_lens,
                attn_metadata.query_start_loc,
                attn_metadata.block_size,
                expand=not (pool_prefill or pool_decode),
            )
        else:
            topk_indices, topk_lens = ixf_ops.global_topk_indices_and_lens(
                topk_indices,
                attn_metadata.req_id_per_token,
                attn_metadata.block_table,
                attn_metadata.block_size,
                None,
                None,
                1,
                0,
                False,
            )

        if (
            attn_metadata.num_prefills == 0
            and not pool_decode
            and q.shape[-1] == 512
            and kv_c_and_k_pe_cache.shape[-1] == 512
        ):
            page_size = attn_metadata.block_size
            return ixfops.flash_mla_sparse_with_kvcache(
                q.unsqueeze(1),
                kv_c_and_k_pe_cache.view(-1, page_size, 1, 512),
                topk_indices.view(q.shape[0], 1, -1),
                topk_lens,
                self.softmax_scale,
                **({"backend": backend} if backend is not None else {}),
            ).squeeze(1)

        return self._bf16_flash_mla_kernel(
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            topk_lens,
            kpool=4 if pool_prefill or pool_decode else 1,
            **({"backend": backend} if backend is not None else {}),
        )

    @staticmethod
    def flash_mla_sparse_prefill(
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        sm_scale: float,
        d_v: int = 512,
        *,
        backend: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sparse attention prefill kernel

        Args:
        - q: [s_q, h_q, d_qk], bfloat16
        - kv: [s_kv, h_kv, d_qk], bfloat16
        - indices: [s_q, h_kv, topk], int32.
            Invalid indices should be set to -1 or numbers >= s_kv
        - sm_scale: float
        - d_v: The dimension of value vectors. Can only be 512

        Returns:
        - (output, max_logits, lse)
            About the definition of output,
            max_logits and lse, please refer to README.md
        - output: [s_q, h_q, d_v], bfloat16
        - max_logits:  [s_q, h_q], float
        - lse: [s_q, h_q], float, 2-based log-sum-exp
        """
        results = ops.sparse_prefill_fwd(q, kv, indices, sm_scale, d_v, backend=backend)
        return results

    def _bf16_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_lens: torch.Tensor | None = None,
        kpool: int = 1,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        num_tokens = q.shape[0]
        kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.view(
            -1, 1, kv_c_and_k_pe_cache.shape[-1]
        )

        if kv_c_and_k_pe_cache.shape[-1] == 576:
            if self.num_heads % self.prefill_padding != 0:
                assert self.prefill_padding % self.num_heads == 0
                logger.warning_once(
                    f"Padding num_heads from {self.num_heads} to "
                    f"{self.prefill_padding} for BF16 sparse prefill kernel"
                )
                q_padded = q.new_empty((q.shape[0], self.prefill_padding, q.shape[2]))
                q_padded[:, : self.num_heads, :] = q
                q = q_padded
            topk_indices = topk_indices.view(num_tokens, 1, -1)
            output = self.flash_mla_sparse_prefill(
                q,
                kv_c_and_k_pe_cache,
                topk_indices,
                self.softmax_scale,
                backend=backend,
            )
            output = output[:, : self.num_heads, :]
        else:
            output = ixfops.flash_mla_sparse_fwd(
                q=q,
                kv=kv_c_and_k_pe_cache.view(-1, 1, q.shape[-1]),
                indices=topk_indices.view(num_tokens, 1, -1),
                sm_scale=self.softmax_scale,
                topk_length=topk_lens,
                kpool=kpool,
                **({"backend": backend} if backend is not None else {}),
            )
        return output

    def _forward_int8_kv(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: IluFlashMLASparseMetadata,
        kv_cache_scale: torch.Tensor,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        # Convert per-request indices to global slots (decode) or workspace
        # offsets (prefill).
        topk_indices = triton_convert_req_index_to_global_index(
            attn_metadata.req_id_per_token,
            attn_metadata.block_table,
            topk_indices,
            BLOCK_SIZE=attn_metadata.block_size,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
        )

        return self._int8_flash_mla_kernel(
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            kv_cache_scale,
            backend=backend,
        )

    def _int8_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        kv_cache_scale: torch.Tensor,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        num_tokens = q.shape[0]
        topk_indices = topk_indices.view(num_tokens, 1, -1)
        kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.reshape(
            -1, 1, kv_c_and_k_pe_cache.shape[-1]
        )
        nope_scale_cache, rope_scale_cache = kv_cache_scale
        nope_scale_cache = nope_scale_cache.reshape(-1, 1)
        rope_scale_cache = rope_scale_cache.reshape(-1, 1)
        i8_q, q_scale = ixf_ops.scaled_int8_quant_for_attn(
            q,
            2,
            transpose_scale=False,
        )
        return ixf_ops.sparse_flash_attn_int8(
            i8_q,
            kv_c_and_k_pe_cache,
            kv_c_and_k_pe_cache[..., :512],
            q_scale,
            nope_scale_cache,
            rope_scale_cache,
            topk_indices,
            self.softmax_scale,
            output_dtype=q.dtype,
            backend=backend,
        )

    def setup_projections(
        self,
        layer: "MLAAttention",
        act_dtype: torch.dtype,
    ) -> bool:
        return False

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: IluFlashMLASparseMetadata,
        layer: AttentionLayer,
        kv_cache_scale: torch.Tensor | None = None,
        *,
        backend: str | None = None,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # NOTE(lucas): for the sparse FlashMLA kernels the kernels want to use
        # MQA 576/512 approach for both prefill and decode
        if isinstance(self.index_group, HiSparseMLAIndexGroup):
            # HYV4 owns the HiSparse read path on HYV4FlashMLASparseImpl.
            # Hitting this base impl means host pool rows would be indexed as
            # if they were on-device (wrong addresses / silent corruption).
            raise NotImplementedError(
                "IluFlashMLASparseImpl has no HiSparse read path "
                "(swap_in / host staging). Use a HiSparse-capable sparse MLA "
                "backend (e.g. HYV4FlashMLASparse* with learnable_sink)."
            )

        # Concatenate q if it's a tuple (ql_nope, q_pe)
        if isinstance(q, tuple):
            ql_nope, q_pe = q
            q = self.q_concat_buffer[: ql_nope.shape[0]]
            ops.concat_mla_q(ql_nope, q_pe, q)

        num_actual_toks = q.shape[0]

        # Get topk indices
        assert self.topk_indices_buffer is not None
        topk_indices = self.topk_indices_buffer[:num_actual_toks]

        if self.mr_int8_sparse_mla is not None:
            return self._forward_mr_int8_kv(
                q, kv_c_and_k_pe_cache, topk_indices, attn_metadata
            )
        if self.use_int8_mla:
            attn_out = self._forward_int8_kv(
                q,
                kv_c_and_k_pe_cache,
                topk_indices,
                attn_metadata,
                kv_cache_scale,
                backend=backend,
            )
        else:
            attn_out = self._forward_bf16_kv(
                q,
                kv_c_and_k_pe_cache,
                topk_indices,
                attn_metadata,
                **({"positions": positions} if self.use_ixattn_compact_pools else {}),
                **({"backend": backend} if backend is not None else {}),
            )

        return attn_out


# ---------------------------------------------------------------------------
# DeepSeek-V4 (ilu W4A8) FlashMLA sparse backend
# ---------------------------------------------------------------------------
# V4 与 V3.2 在 FlashMLA sparse 路径上共享 metadata/builder/impl，区别仅在：
#   - backend 名称（用于 attention layer 选择）
#   - 我们禁用 fp8_ds_mla（W4A8 模型 KV cache 走 bf16）
#   - kernel block size 与 KV cache spec 对齐
# 通过派生在文件末尾追加，原 V3.2 路径完全不受影响。


class IluDeepseekV4FlashMLASparseBackend(IluFlashMLASparseBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8_ds_mla",
        "fp8",
    ]

    @staticmethod
    def get_name() -> str:
        return "FLASHMLA_SPARSE_DSV4"

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: "KVCacheSpec | None" = None,
    ) -> list[int | MultipleOf]:
        return [256]
