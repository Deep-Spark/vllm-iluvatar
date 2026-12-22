# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 attention for W4A8 and MXFP8."""

from __future__ import annotations

import ixformer.inference.functions as ixf_ops
import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import set_default_quant_scales
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.linear import (
    MinimaxM3QKVParallelLinearWithIndexer,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.utils.torch_utils import (
    direct_register_custom_op,
    kv_cache_dtype_str_to_dtype,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheSpec,
    get_kv_quant_mode,
)

from vllm_iluvatar.models.minimax_m3.indexer import (
    SUPPORTED_INDEXER_KV_DTYPES,
    MiniMaxM3IndexerIxformerImpl,
)
from vllm_iluvatar.models.minimax_m3.sparse_attention import (
    SUPPORTED_KV_CACHE_DTYPES,
    SUPPORTED_KV_CACHE_TORCH_DTYPES,
    MiniMaxM3SparseBackend,
    MiniMaxM3SparseIxformerImpl,
)


def fused_minimax_m3_qknorm_rope_kv_insert(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    rotary_dim: int,
    eps: float,
    index_q_norm_weight: torch.Tensor | None = None,
    index_k_norm_weight: torch.Tensor | None = None,
    num_index_heads: int = 0,
    slot_mapping: torch.Tensor | None = None,
    index_slot_mapping: torch.Tensor | None = None,
    kv_cache: torch.Tensor | None = None,
    index_cache: torch.Tensor | None = None,
    block_size: int = 0,
    q_out: torch.Tensor | None = None,
    index_q_out: torch.Tensor | None = None,
    kv_cache_dtype: str = "auto",
) -> None:
    """Per-head Gemma QK-norm + partial RoPE, optional K/V-split NHD insert.

    Community's same-named op writes a packed KV layout; ixformer here assumes
    this plugin's split NHD cache. Not registered on ``vllm._custom_ops``.
    """
    if kv_cache_dtype not in ("auto", "bfloat16", "fp16", "float16"):
        raise NotImplementedError(
            f"ixformer M3 fused insert does not support {kv_cache_dtype} KV cache"
        )
    ixf_ops.fused_minimax_m3_qknorm_rope_kv_insert(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        num_heads,
        num_kv_heads,
        rotary_dim,
        eps,
        index_q_norm_weight,
        index_k_norm_weight,
        num_index_heads,
        slot_mapping,
        index_slot_mapping,
        kv_cache,
        index_cache,
        block_size,
        q_out,
        index_q_out,
        kv_cache_dtype,
    )


class MiniMAXGemmaRMSNorm(nn.Module):
    """Gemma-style RMSNorm implemented by ixformer."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        result = ixf_ops.gemma_rms_norm(
            input=x,
            weight=self.weight,
            eps=self.variance_epsilon,
            residual=residual,
        )
        return result


def _require_unquantized_m3_caches(
    kv_cache_dtype: str,
    kv_cache_torch_dtype: torch.dtype,
    indexer_kv_dtype: str,
) -> None:
    """ixformer M3 sparse + indexer kernels are BF16-only.

    Checks the *resolved* torch dtype rather than only the ``--kv-cache-dtype``
    string: ``"auto"`` follows ``--dtype``, so a float16 model would otherwise
    pass a string-only guard and fail much later inside the kernel. The
    accepted sets come from the backend / indexer modules so this guard cannot
    disagree with what those kernels actually run.
    """
    if kv_cache_dtype not in ("auto", *SUPPORTED_KV_CACHE_DTYPES):
        raise NotImplementedError(
            "Iluvatar MiniMax-M3 sparse attention requires kv_cache_dtype in "
            f"{('auto', *SUPPORTED_KV_CACHE_DTYPES)}, got {kv_cache_dtype!r}."
        )
    if kv_cache_torch_dtype not in SUPPORTED_KV_CACHE_TORCH_DTYPES:
        raise NotImplementedError(
            "Iluvatar MiniMax-M3 sparse attention requires a KV cache in "
            f"{sorted(str(d) for d in SUPPORTED_KV_CACHE_TORCH_DTYPES)}; "
            f"kv_cache_dtype={kv_cache_dtype!r} resolved to "
            f"{kv_cache_torch_dtype}."
        )
    if indexer_kv_dtype not in SUPPORTED_INDEXER_KV_DTYPES:
        raise NotImplementedError(
            "Iluvatar MiniMax-M3 indexer requires indexer_kv_dtype in "
            f"{SUPPORTED_INDEXER_KV_DTYPES}, got {indexer_kv_dtype!r}."
        )


class MiniMaxM3Attention(nn.Module):
    """Dense attention with per-head QK norm and partial RoPE."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        cache_config: CacheConfig | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        tp_size = get_tensor_model_parallel_world_size()

        self.total_num_heads = config.num_attention_heads
        if self.total_num_heads % tp_size != 0:
            raise ValueError(
                f"num_attention_heads={self.total_num_heads} must be "
                f"divisible by tensor_parallel_size={tp_size}"
            )
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size != 0:
                raise ValueError(
                    f"num_key_value_heads={self.total_num_kv_heads} must be "
                    f"divisible by tensor_parallel_size={tp_size}"
                )
        elif tp_size % self.total_num_kv_heads != 0:
            raise ValueError(
                f"tensor_parallel_size={tp_size} must be divisible by "
                f"num_key_value_heads={self.total_num_kv_heads}"
            )
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        # reduce_results=False: the attention all-reduce is fused with the
        # following post_attention_layernorm (GemmaRMSNorm) in the decoder layer
        # via model._fused_allreduce_gemma_rms_norm.
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # Per-head QK norm (qk_norm_type == "per_head", use_gemma_norm == True).
        self.q_norm = MiniMAXGemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = MiniMAXGemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # Partial RoPE: rotary_dim == head_dim * partial_rotary_factor.
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters={
                "rope_theta": config.rope_theta,
                "partial_rotary_factor": config.partial_rotary_factor,
            },
        )

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        # Fused per-head Gemma QK-norm + partial NeoX RoPE. Writes Q/K back
        # into ``qkv`` in place (ixformer fused op contract).
        fused_minimax_m3_qknorm_rope_kv_insert(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            self.rotary_emb.cos_sin_cache,
            positions,
            self.num_heads,
            self.num_kv_heads,
            self.rotary_emb.rotary_dim,
            self.q_norm.variance_epsilon,
        )
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class MiniMaxM3SparseAttention(nn.Module, AttentionLayerBase):
    """Sparse attention with BF16 KV."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        cache_config: CacheConfig | None = None,
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        tp_size = get_tensor_model_parallel_world_size()

        self.total_num_heads = config.num_attention_heads
        if self.total_num_heads % tp_size != 0:
            raise ValueError(
                f"num_attention_heads={self.total_num_heads} must be "
                f"divisible by tensor_parallel_size={tp_size}"
            )
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size != 0:
                raise ValueError(
                    f"num_key_value_heads={self.total_num_kv_heads} must be "
                    f"divisible by tensor_parallel_size={tp_size}"
                )
        elif tp_size % self.total_num_kv_heads != 0:
            raise ValueError(
                f"tensor_parallel_size={tp_size} must be divisible by "
                f"num_key_value_heads={self.total_num_kv_heads}"
            )
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        # Sparse "index" branch dims. index_q has the same head count as the KV
        # heads (sparse_num_index_heads == num_key_value_heads), so it shards
        # identically -- including replication when tp_size > num_key_value_heads.
        sparse_cfg = config.sparse_attention_config
        self.total_idx_heads = sparse_cfg["sparse_num_index_heads"]
        if self.total_idx_heads != self.total_num_kv_heads:
            raise ValueError(
                "MiniMax-M3 fused QKV+index projection requires "
                f"sparse_num_index_heads={self.total_idx_heads} == "
                f"num_key_value_heads={self.total_num_kv_heads}"
            )
        self.num_idx_heads = self.num_kv_heads
        self.idx_head_dim = sparse_cfg["sparse_index_dim"]
        self.index_q_size = self.num_idx_heads * self.idx_head_dim

        # Single fused projection: q, k, v, index_q, index_k in one GEMM.
        # q/k/v/index_q/index_k are pre-quantized INT8 checkpoint shards and
        # loaded directly into the fused W8A8 projection.
        self.qkv_proj = MinimaxM3QKVParallelLinearWithIndexer(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            self.total_idx_heads,
            self.idx_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        # reduce_results=False: the attention all-reduce is fused with the
        # following post_attention_layernorm (GemmaRMSNorm) in the decoder layer
        # via model._fused_allreduce_gemma_rms_norm.
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # Per-head QK norm (qk_norm_type == "per_head", use_gemma_norm == True).
        self.q_norm = MiniMAXGemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = MiniMAXGemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # Partial RoPE: rotary_dim == head_dim * partial_rotary_factor.
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters={
                "rope_theta": config.rope_theta,
                "partial_rotary_factor": config.partial_rotary_factor,
            },
        )

        self.index_q_norm = MiniMAXGemmaRMSNorm(
            self.idx_head_dim, eps=config.rms_norm_eps
        )
        self.index_k_norm = MiniMAXGemmaRMSNorm(
            self.idx_head_dim, eps=config.rms_norm_eps
        )

        # Attention-backend wiring.
        vllm_config = get_current_vllm_config()
        self.layer_name = f"{prefix}.attn"
        self.kv_cache_dtype = (
            cache_config.cache_dtype if cache_config is not None else "auto"
        )
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, vllm_config.model_config
        )
        self.calculate_kv_scales = False
        set_default_quant_scales(self, register_buffer=True)
        # Indexer side-cache dtype, mirroring --kv-cache-dtype for the main
        # cache (--attention-config '{"indexer_kv_dtype": ...}'). Resolve
        # "auto" to the only dtype the ILU native index kernels support.
        self.indexer_kv_dtype = vllm_config.attention_config.resolve_indexer_kv_dtype(
            "bf16"
        )
        _require_unquantized_m3_caches(
            self.kv_cache_dtype,
            self.kv_cache_torch_dtype,
            self.indexer_kv_dtype,
        )

        if topk_indices_buffer is None:
            raise ValueError(
                "MiniMax-M3 sparse attention requires a shared topk_indices_buffer"
            )
        self.topk_indices_buffer = topk_indices_buffer
        # Indexer (top-k selection) and main attention are separate impls; both
        # are ixformer, so there is nothing to select. impl is AttentionImplBase
        # (broader than the AttentionImpl that AttentionLayerBase annotates).
        self.attn_backend = MiniMaxM3SparseBackend
        self.impl = MiniMaxM3SparseIxformerImpl(  # type: ignore[assignment]
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            kv_cache_dtype=self.kv_cache_dtype,
            topk_blocks=sparse_cfg["sparse_topk_blocks"],
            sparse_block_size=sparse_cfg["sparse_block_size"],
        )
        # Self-contained nn.Module: owns its side cache. Unlike community, there
        # is nothing to select here -- ixformer is the only indexer kernel.
        self.indexer = MiniMaxM3IndexerIxformerImpl(
            num_kv_heads=self.num_kv_heads,
            scale=self.scaling,
            topk_blocks=sparse_cfg["sparse_topk_blocks"],
            sparse_block_size=sparse_cfg["sparse_block_size"],
            num_index_heads=self.num_idx_heads,
            index_head_dim=self.idx_head_dim,
            prefix=self.layer_name,
            init_blocks=sparse_cfg.get("sparse_init_block", 0),
            local_blocks=sparse_cfg.get("sparse_local_block", 0),
            score_type=sparse_cfg.get("sparse_score_type", "max"),
            cache_config=cache_config,
            indexer_kv_dtype=self.indexer_kv_dtype,
            topk_indices_buffer=topk_indices_buffer,
        )

        # Register the main K/V cache so the KV-cache manager allocates it.
        compilation_config = vllm_config.compilation_config
        if self.layer_name in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        compilation_config.static_forward_context[self.layer_name] = self
        self.kv_cache = torch.tensor([])  # replaced by bind_kv_cache
        self.sparse_block_size = sparse_cfg["sparse_block_size"]

    def get_attn_backend(self) -> type[MiniMaxM3SparseBackend]:
        return self.attn_backend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        # Main GQA K/V cache. Page size must equal sparse block size.
        block_size = vllm_config.cache_config.block_size
        if block_size != self.sparse_block_size:
            raise ValueError(
                f"MiniMax-M3 requires cache block_size == "
                f"sparse_block_size ({self.sparse_block_size}), got {block_size}. "
                f"Start the engine with --block-size {self.sparse_block_size}."
            )
        return FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Sparse attention forward (aligned with Ilu DeepSeek-V4).

        1. ``qkv = qkv_proj(hidden_states)``.
        2. ``attn_out = empty(T, q_size)`` like DSV4's ``o``; the custom op
           writes fused insert + indexer + sparse attend into it.
        3. ``o_proj(attn_out)`` (outside the custom op, same as V4 ``wo_*``).
        """
        qkv, _ = self.qkv_proj(hidden_states)
        num_tokens = qkv.shape[0]
        attn_out = qkv.new_empty((num_tokens, self.q_size))
        torch.ops.vllm.ilu_minimax_m3_sparse_attention(
            qkv,
            positions,
            attn_out,
            self.layer_name,
        )
        proj_out, _ = self.o_proj(attn_out)
        return proj_out

    def attention_impl(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """Fused insert + indexer + sparse attend; writes into ``out``.

        ``q`` / ``index_q`` are per-call ``empty`` (same as DSV4 ``o``). Dummy
        / profiling still allocates them, reserves TCU scratch, zeros ``out``,
        and returns — fused insert needs a bound NHD KV cache.
        """
        num_tokens = qkv.shape[0]
        q = qkv.new_empty((num_tokens, self.q_size))
        index_q = qkv.new_empty((num_tokens, self.index_q_size))

        fwd_ctx = get_forward_context()
        attn_metadata = fwd_ctx.attn_metadata
        if self.kv_cache.numel() == 0 or not isinstance(attn_metadata, dict):
            self.impl.reserve_prefill_workspace(num_tokens)
            out.zero_()
            return

        fwd_slot_mapping = fwd_ctx.slot_mapping
        if (
            not isinstance(fwd_slot_mapping, dict)
            or self.layer_name not in fwd_slot_mapping
        ):
            raise RuntimeError(
                "MiniMax-M3 sparse attention is missing slot_mapping for "
                f"{self.layer_name!r} after KV cache bind"
            )
        main_slot_mapping = fwd_slot_mapping[self.layer_name]
        index_slot_mapping = fwd_slot_mapping[self.indexer.index_cache.prefix]

        cos_sin_cache = self.rotary_emb.cos_sin_cache
        rotary_dim = self.rotary_emb.rotary_dim
        eps = self.q_norm.variance_epsilon

        # Main KV cache is the community v0.31.0 (db9527a468) 4-D
        # [B, H, block, head_size+head_size_v] layout (K/V packed in the last
        # dim).
        if self.kv_cache.dim() != 4:
            raise RuntimeError(
                f"Unexpected main KV cache rank {self.kv_cache.dim()}, "
                f"shape={tuple(self.kv_cache.shape)} (expected 4-D "
                "[B, H, block, head_size+head_size_v])"
            )
        if self.kv_cache.shape[2] != self.sparse_block_size:
            raise RuntimeError(
                f"Main KV cache shape {tuple(self.kv_cache.shape)} block dim "
                f"{self.kv_cache.shape[2]} != sparse_block_size "
                f"{self.sparse_block_size}"
            )
        page_size = int(self.kv_cache.shape[2])

        fused_minimax_m3_qknorm_rope_kv_insert(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            cos_sin_cache,
            positions,
            self.num_heads,
            self.num_kv_heads,
            rotary_dim,
            eps,
            self.index_q_norm.weight,
            self.index_k_norm.weight,
            self.num_idx_heads,
            main_slot_mapping,
            index_slot_mapping,
            self.kv_cache,
            self.indexer.index_cache.kv_cache,
            page_size,
            q,
            index_q,
            self.kv_cache_dtype,
        )

        self.indexer(index_q)
        self.impl.forward(self, q, self.kv_cache, out)


# ---------------------------------------------------------------------------
# Custom op: vllm::ilu_minimax_m3_sparse_attention
# ---------------------------------------------------------------------------
# Ilu-fork analogue of ``vllm::ilu_deepseek_v4_attention``. Opaque boundary for
# fused insert + indexer + sparse attend so torch.compile / Dynamo see a single
# mutating op. Layer lookup via ``forward_context.no_compile_layers`` (filled
# from ``compilation_config.static_forward_context`` in ``__init__``).
#
# ``mutates_args`` lists ``out`` (attend) and ``qkv`` (fused QK-norm/RoPE
# writes Q/K/index_q/index_k in place in the packed row, and also copies
# Q / index_q into separate temps).


def ilu_minimax_m3_sparse_attention(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
    layer_name: str,
) -> None:
    """Custom-op trampoline for the Ilu MiniMax-M3 sparse attention path."""
    forward_context = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self.attention_impl(qkv, positions, out)


def ilu_minimax_m3_sparse_attention_fake(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
    layer_name: str,
) -> None:
    """Fake/meta impl: ``out`` and ``qkv`` are in ``mutates_args``."""
    return None


direct_register_custom_op(
    op_name="ilu_minimax_m3_sparse_attention",
    op_func=ilu_minimax_m3_sparse_attention,
    mutates_args=["out", "qkv"],
    fake_impl=ilu_minimax_m3_sparse_attention_fake,
)
