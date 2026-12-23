# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Iluvatar MLA attention compatibility layer.

Corresponds to: vllm/model_executor/layers/attention/mla_attention.py

Target   : ``MLAAttention`` instances created by the plugin MLA wrapper.
Baseline : v0.31.0 (db9527a468)
Why      : Iluvatar MLA backends apply rope/cache updates inside the backend
           ``forward_full`` path and need speculative-decode decode rows expanded
           to token granularity. Keep those deltas out of community vLLM.
How      : instance-level method binding for ``MLAAttention``. Community
           behavior is used when the ILU full-forward/projection hooks are
           absent.
Scope    : Iluvatar ``FLASHMLA`` / sparse MLA plugin backends only.
Remove   : when upstream exposes backend-owned rope/cache-update hooks and
           token-level speculative MLA decode metadata.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from types import MethodType
from typing import TYPE_CHECKING

import torch
import vllm.envs as envs
import vllm.model_executor.layers.attention.mla_attention as _mla
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    from vllm_iluvatar.config.ilu_kv import KvPlan

logger = init_logger(__name__)


_COMMUNITY_FORWARD = _mla.MLAAttention.forward
_COMMUNITY_PROCESS_WEIGHTS_AFTER_LOADING = (
    _mla.MLAAttention.process_weights_after_loading
)


def wrap_determine_chunked_prefill_workspace_size(
    community_func: Callable[[VllmConfig], int],
) -> Callable[[VllmConfig], int]:
    """Cap workspace rows at ``VLLM_ILU_MLA_CHUNKED_PREFILL_MAX_WS_SIZE``."""

    def determine_chunked_prefill_workspace_size(vllm_config: VllmConfig) -> int:
        original_size = community_func(vllm_config)
        max_ws = envs.VLLM_ILU_MLA_CHUNKED_PREFILL_MAX_WS_SIZE
        if max_ws > 0:
            return min(original_size, max_ws)
        return original_size

    return determine_chunked_prefill_workspace_size


def install_ilu_mla_attention_overrides(
    layer: MLAAttention,
    rotary_emb: torch.nn.Module | None,
) -> None:
    """Install Iluvatar-only MLA hooks on a single community MLAAttention."""
    layer.rotary_emb = rotary_emb
    layer.use_int8_mla = envs.VLLM_ILU_MLA_ATTN_QUANT_TYPE == "INT8"
    if layer.use_int8_mla and not hasattr(layer, "kv_cache_scale"):
        layer.kv_cache_scale = torch.tensor([])
    layer.forward = MethodType(_ilu_mla_attention_forward, layer)
    layer.process_weights_after_loading = MethodType(
        _ilu_process_weights_after_loading,
        layer,
    )


def install_glm_mr_int8_kv(
    layer: MLAAttention,
    vllm_config: VllmConfig,
    plan: KvPlan | None = None,
) -> None:
    """Bind GLM-5.3 516B packed INT8 MLA KV cache and lazy L2 sparse decoder."""
    from ixformer.inference.functions.ops.attn.flash_mla_sparse.int8.flash_mla_sparse_with_int8_kvcache import (
        flash_mla_sparse_with_int8_kvcache,
        flash_mla_sparse_with_int8_kvcache_workspace_size,
    )

    from vllm_iluvatar.config.ilu_kv import get_int8_kv_plan
    from vllm_iluvatar.ilu_util.arch import is_ivcore11
    from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
        IluFlashMLASparseImpl,
    )
    from vllm_iluvatar.v1.attention.paged_int8 import has_ixattn_capability

    if plan is None:
        plan = get_int8_kv_plan(vllm_config)
    if plan is None:
        raise ValueError("GLM MR INT8 KV requires an active KvPlan")

    impl = layer.impl
    if (
        not is_ivcore11()
        or not isinstance(impl, IluFlashMLASparseImpl)
        or layer.qk_rope_head_dim != 0
        or layer.kv_lora_rank != 512
        or vllm_config.model_config.dtype != torch.bfloat16
        or layer.kv_cache_dtype not in ("auto", "bfloat16")
        or layer.use_int8_mla
        or not getattr(impl._indexer, "compact_pool_indices", False)
        or vllm_config.parallel_config.decode_context_parallel_size != 1
        or vllm_config.parallel_config.prefill_context_parallel_size != 1
        or vllm_config.kv_transfer_config is not None
    ):
        raise ValueError(
            "GLM MR INT8 KV requires local BF16-Q NoPE KPool MLA on ivcore11"
        )
    if not has_ixattn_capability("decode_sparse_mla_mr_int8"):
        raise RuntimeError(
            "GLM INT8 MLA requires IxFormer capability 'decode_sparse_mla_mr_int8'"
        )
    if plan.pool4 and not has_ixattn_capability("decode_sparse_mla_mr_int8_pool4"):
        raise RuntimeError(
            "GLM INT8 MLA with pool4=True requires IxFormer capability "
            "'decode_sparse_mla_mr_int8_pool4'"
        )
    requested_compute_mode = plan.option("compute_mode", "auto")
    has_s8_mma = has_ixattn_capability("decode_sparse_mla_mr_int8_s8_mma")
    if requested_compute_mode == "s8_mma":
        if not has_s8_mma:
            raise RuntimeError(
                "GLM INT8 MLA with compute_mode='s8_mma' requires IxFormer "
                "capability 'decode_sparse_mla_mr_int8_s8_mma'"
            )
        resolved_compute_mode = "s8_mma"
    elif requested_compute_mode == "mode_a":
        resolved_compute_mode = "default"
    else:
        resolved_compute_mode = "s8_mma" if has_s8_mma else "default"

    impl.mr_int8_plan = plan
    impl.mr_int8_sparse_mla = flash_mla_sparse_with_int8_kvcache
    impl.mr_int8_get_workspace = flash_mla_sparse_with_int8_kvcache_workspace_size
    impl.mr_int8_compute_mode = resolved_compute_mode
    impl.use_mr_int8_pool4_decode = bool(plan.pool4)
    impl._mr_int8_dp_size = int(
        getattr(vllm_config.parallel_config, "data_parallel_size", 1) or 1
    )
    layer.get_kv_cache_spec = MethodType(_glm_mr_int8_kv_cache_spec, layer)
    layer.bind_kv_cache = MethodType(_bind_glm_mr_int8_kv_cache, layer)
    logger.info_once(
        "GLM MR INT8 KV enabled: 512-byte rows with FP32 row scales "
        "(scale_mode=%s, pool4=%s, compute_mode=%s)",
        plan.scale_mode,
        plan.pool4,
        resolved_compute_mode,
    )


def _glm_mr_int8_kv_cache_spec(self: MLAAttention, vllm_config: VllmConfig):
    from vllm_iluvatar.v1.attention.paged_int8 import (
        MR_INT8_GLM_MLA,
        MR_INT8_GLM_MLA_BYTES,
    )

    spec = _mla.MLAAttention.get_kv_cache_spec(self, vllm_config)
    return replace(
        spec,
        dtype=torch.int8,
        cache_dtype_str=MR_INT8_GLM_MLA,
        state_content_bytes=MR_INT8_GLM_MLA_BYTES,
        storage_block_size=64,
    )


def _bind_glm_mr_int8_kv_cache(self: MLAAttention, kv_cache: torch.Tensor) -> None:
    from vllm_iluvatar.v1.attention.paged_int8 import packed_kv_view

    self.kv_cache = packed_kv_view(kv_cache, 512)
    if self.kv_cache.size(1) != 64:
        raise ValueError("GLM MR INT8 KV requires 64-token physical pages")


def _ilu_mla_attention_forward(
    self: MLAAttention,
    q: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    position: torch.Tensor | None = None,
    output_shape: torch.Size | None = None,
    q_dcp_replicated: torch.Tensor | None = None,
) -> torch.Tensor:
    forward_full = getattr(self.impl, "forward_full", None)
    if not callable(forward_full):
        if self.rotary_emb is not None:
            assert position is not None
            q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
                position, q[..., self.qk_nope_head_dim :], k_pe
            )
        return _COMMUNITY_FORWARD(
            self,
            q,
            kv_c_normed,
            k_pe,
            output_shape=output_shape,
            q_dcp_replicated=q_dcp_replicated,
        )

    assert position is not None, (
        "Iluvatar MLA forward_full requires positions: "
        "falling back to community MLAAttention.forward is not supported for "
        f"{self.impl.__class__.__name__}."
    )
    assert q_dcp_replicated is None, (
        "q_dcp_replicated is not supported by the Iluvatar MLA full-forward path"
    )
    attn_metadata = _get_mla_attn_metadata(self.layer_name)
    output = torch.empty(
        output_shape if output_shape is not None else q.shape,
        dtype=q.dtype,
        device=q.device,
    )
    kv_cache_scale = (
        self.kv_cache_scale if getattr(self, "use_int8_mla", False) else None
    )
    return forward_full(
        self,
        q,
        kv_c_normed,
        k_pe,
        self.kv_cache,
        attn_metadata,
        output,
        position,
        kv_cache_scale,
    )


def _get_mla_attn_metadata(layer_name: str):
    forward_context: _mla.ForwardContext = _mla.get_forward_context()
    attn_metadata_raw = forward_context.attn_metadata
    if isinstance(attn_metadata_raw, dict):
        return attn_metadata_raw[layer_name]
    if isinstance(attn_metadata_raw, list):
        # list[dict[str, AttentionMetadata]]: used in speculative decoding where
        # [0] is the base-model metadata dict.
        return attn_metadata_raw[0][layer_name]
    return attn_metadata_raw


def _ilu_process_weights_after_loading(
    self: MLAAttention,
    act_dtype: torch.dtype,
) -> None:
    plan = getattr(self.impl, "mr_int8_plan", None)
    if plan is not None and plan.scale_mode != "dynamic":
        from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

        from vllm_iluvatar.models.glm5next.int8_scale import GlmInt8Scale

        assert plan.scale_path is not None
        parameter = next(self.kv_b_proj.parameters())
        self.impl._glm_int8_scale = GlmInt8Scale(
            plan.scale_mode,
            plan.scale_path,
            self.layer_name,
            get_tensor_model_parallel_rank(),
            parameter.device,
            observe=plan.observe,
            dp_size=self.impl._mr_int8_dp_size,
        )

    setup_projections = getattr(self.impl, "setup_projections", None)
    if callable(setup_projections) and setup_projections(self, act_dtype) is True:
        return

    _COMMUNITY_PROCESS_WEIGHTS_AFTER_LOADING(self, act_dtype)
    if getattr(self, "rotary_emb", None) is not None:
        if hasattr(self, "W_UV"):
            self.impl.W_UV = self.W_UV
        if hasattr(self, "W_UK_T"):
            self.impl.W_UK_T = self.W_UK_T
