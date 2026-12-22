# SPDX-License-Identifier: Apache-2.0
"""Corresponds to: vllm/model_executor/models/qwen3_5.py

Iluvatar OOT Qwen3.5 models:
  1. Optimize ``Qwen3NextAttention._project_qkv_gate`` with fused q/k RMSNorm,
     RoPE, and output-gate kernels.
  2. On ``ivcore30`` dense FP8 models (``Qwen3_5ForConditionalGeneration``),
     fuse ``Residual + GemmaRMSNorm + dynamic FP8 quant`` and
     ``SwiGLU + dynamic FP8 quant`` via ``ixformer`` and feed the pre-quantized
     activations directly into ``ilu_fp8_block_scaled_mm`` for ``M > 16``
     (leaving small-M decode on the ``TN_V2`` fused GEMV path).

Target   : vllm.model_executor.models.qwen3_5.
           Qwen3_5ForConditionalGeneration and
           Qwen3_5MoeForConditionalGeneration (arches with the same names)
Baseline : v0.31.0 (db9527a468)
Why      : replaces Torch q/k norm+RoPE+gate and splits of GemmaRMSNorm /
           SwiGLU + FP8 quantization with fused Iluvatar kernels.
How      : ModelRegistry.register_model points both arches at the subclasses
           below; each subclass inherits the community model unchanged and,
           after ``super().__init__()``, swaps ``self_attn.__class__`` (both
           dense and MoE) and dense decoder-layer / MLP classes (dense only,
           ``ivcore30`` only) while preserving all weights and state.
Scope    : Qwen3.5 dense and MoE models on the Iluvatar platform.
Remove   : when community Qwen3.5 uses equivalent fused kernels.

Registration: ``register_model()`` below is invoked by
``vllm_iluvatar.ilu_register.apply_oot_registrations`` during register_general.
"""

from __future__ import annotations

import functools
import inspect

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP as _Qwen2MoeMLP
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5DecoderLayer as _Qwen3_5DecoderLayer,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration as _Qwen3_5ForConditionalGeneration,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5MoeForConditionalGeneration as _Qwen3_5MoeForConditionalGeneration,
)
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextAttention as _Qwen3NextAttention,
)

from vllm_iluvatar.ilu_util.arch import is_ivcore30
from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
    register_activation_prequant,
    unregister_activation_prequant,
    uses_fp8_activation_prequant,
)

# Minimum batch size where plain FP8 GEMM + prequant beats small-M TN_V2 GEMV.
_MIN_PREQUANT_TOKENS = 17
_MAX_FUSED_NORM_HIDDEN = 16384
_MAX_FUSED_SWIGLU_HIDDEN = 16384


@functools.lru_cache(maxsize=1)
def _ixf_supports_gemma_rms_norm_fp8() -> bool:
    """True iff ixformer exposes fused_add_rms_norm_fp8_quant(..., add_unit_offset=)."""
    try:
        import ixformer.inference.functions as ixf_ops
    except ImportError:
        return False
    fn = getattr(ixf_ops, "fused_add_rms_norm_fp8_quant", None)
    if not callable(fn):
        return False
    try:
        return "add_unit_offset" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


@functools.lru_cache(maxsize=1)
def _ixf_supports_swiglu_fp8() -> bool:
    """True iff ixformer exposes activation_dynamic_scaled_fp8."""
    try:
        import ixformer.inference.functions as ixf_ops
    except ImportError:
        return False
    return callable(getattr(ixf_ops, "activation_dynamic_scaled_fp8", None))


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True if two contiguous tensors on the same device share any bytes."""
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a0 = a.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b0 = b.data_ptr()
    b1 = b0 + b.numel() * b.element_size()
    return a0 < b1 and b0 < a1


def _can_use_fused_gemma_norm_fp8(
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    norm_mod: torch.nn.Module | None,
) -> bool:
    """Validate shape, dtype, contiguity, alignment, and non-overlap contracts."""
    if norm_mod is None:
        return False
    weight = getattr(norm_mod, "weight", None)
    if weight is None or not hasattr(norm_mod, "variance_epsilon"):
        return False
    if (
        hidden_states.ndim != 2
        or not hidden_states.is_cuda
        or not hidden_states.is_contiguous()
        or hidden_states.dtype != torch.bfloat16
    ):
        return False
    num_tokens, hidden_size = hidden_states.shape
    if (
        num_tokens < _MIN_PREQUANT_TOKENS
        or hidden_size <= 0
        or hidden_size > _MAX_FUSED_NORM_HIDDEN
        or (hidden_size & 7) != 0
        or (hidden_states.data_ptr() & 15) != 0
    ):
        return False
    if (
        weight.ndim != 1
        or weight.shape[0] != hidden_size
        or weight.dtype != hidden_states.dtype
        or weight.device != hidden_states.device
        or not weight.is_contiguous()
        or (weight.data_ptr() & 15) != 0
        or _tensors_overlap(hidden_states, weight)
    ):
        return False
    return residual is None or (
        residual.shape == hidden_states.shape
        and residual.dtype == hidden_states.dtype
        and residual.device == hidden_states.device
        and residual.is_contiguous()
        and (residual.data_ptr() & 15) == 0
        and not _tensors_overlap(hidden_states, residual)
        and not _tensors_overlap(residual, weight)
    )


class Qwen3NextAttention(_Qwen3NextAttention):
    """Qwen3NextAttention with fused q/k RMSNorm with rope gate."""

    def _project_qkv_gate(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.use_fused_qk_norm_rope_gate:
            q_gate, k, v = qkv.split(
                [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
            )
            pos = positions[0] if positions.ndim == 2 else positions

            q, k, gate = torch.ops._C.fused_qk_rmsnorm_rope_gate(
                q_gate,
                k,
                self.q_norm.weight,
                self.k_norm.weight,
                self.rotary_emb.cos_sin_cache,
                pos,
                self.q_norm.variance_epsilon,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.rotary_emb.rotary_dim,
            )
            return q, k, v, gate

        if self.attn_output_gate:
            q_gate, k, v = qkv.split(
                [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
            )

            q, k, gate = torch.ops._C.fused_qk_rmsnorm_gate(
                q_gate,
                k,
                self.q_norm.weight,
                self.k_norm.weight,
                self.q_norm.variance_epsilon,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
            )
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            gate = None
            q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(
                -1, self.num_heads * self.head_dim
            )
            k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(
                -1, self.num_kv_heads * self.head_dim
            )

        q, k = self.rotary_emb(positions, q, k)
        return q, k, v, gate


class Qwen3_5DenseFp8DecoderLayer(_Qwen3_5DecoderLayer):
    """Dense Qwen3.5 decoder layer fusing GemmaRMSNorm + FP8 prequant on ivcore30."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            not is_ivcore30()
            or not _ixf_supports_gemma_rms_norm_fp8()
            or self.use_attn_reduce_scatter_for_moe
            or self.layer_type not in ("linear_attention", "full_attention")
        ):
            return super().forward(hidden_states, residual, positions, **kwargs)

        import ixformer.inference.functions as ixf_ops

        is_lin = self.layer_type == "linear_attention"
        attn_proj = (
            getattr(self.linear_attn, "in_proj_qkvz", None)
            if is_lin
            else getattr(self.self_attn, "qkv_proj", None)
        )
        attn_can_fuse = (
            attn_proj is not None
            and uses_fp8_activation_prequant(attn_proj)
            and _can_use_fused_gemma_norm_fp8(
                hidden_states, residual, self.input_layernorm
            )
        )

        # 1. Input LayerNorm + Attention (norm_out is always valid BF16 so mixed
        # BF16/FP8 projections like linear_attn.in_proj_ba read it seamlessly).
        if attn_can_fuse:
            norm_out, residual_out, a_fp8, a_scale = (
                ixf_ops.fused_add_rms_norm_fp8_quant(
                    hidden_states,
                    self.input_layernorm.weight,
                    float(self.input_layernorm.variance_epsilon),
                    residual=residual,
                    add_unit_offset=True,
                )
            )
            residual = hidden_states if residual_out is None else residual_out
            register_activation_prequant(norm_out, a_fp8, a_scale)
            try:
                if is_lin:
                    hidden_states = self.linear_attn(hidden_states=norm_out)
                else:
                    hidden_states = self.self_attn(
                        hidden_states=norm_out,
                        positions=positions,
                    )
            finally:
                unregister_activation_prequant(norm_out)
        else:
            if residual is None:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
            else:
                hidden_states, residual = self.input_layernorm(hidden_states, residual)
            if is_lin:
                hidden_states = self.linear_attn(hidden_states=hidden_states)
            else:
                hidden_states = self.self_attn(
                    hidden_states=hidden_states,
                    positions=positions,
                )

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (
                    self.attn_layer_scale.to(hidden_states.dtype)[0] + 1
                )
            else:
                hidden_states = hidden_states * (
                    self.attn_layer_scale.to(hidden_states.dtype) + 1
                )

        # 2. Post-Attention LayerNorm + Dense MLP
        mlp_gu = getattr(self.mlp, "gate_up_proj", None)
        mlp_can_fuse = (
            mlp_gu is not None
            and getattr(self.mlp, "expert_gate", None) is None
            and uses_fp8_activation_prequant(mlp_gu)
            and _can_use_fused_gemma_norm_fp8(
                hidden_states, residual, self.post_attention_layernorm
            )
        )
        if mlp_can_fuse:
            norm_out2, residual_out2, a_fp8_2, a_scale_2 = (
                ixf_ops.fused_add_rms_norm_fp8_quant(
                    hidden_states,
                    self.post_attention_layernorm.weight,
                    float(self.post_attention_layernorm.variance_epsilon),
                    residual=residual,
                    add_unit_offset=True,
                )
            )
            residual = hidden_states if residual_out2 is None else residual_out2
            register_activation_prequant(norm_out2, a_fp8_2, a_scale_2)
            try:
                hidden_states = self.mlp(norm_out2)
            finally:
                unregister_activation_prequant(norm_out2)
        else:
            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual
            )
            hidden_states = self.mlp(hidden_states)

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (
                    self.ffn_layer_scale.to(hidden_states.dtype)[0] + 1
                )
            else:
                assert len(hidden_states.shape) == len(self.ffn_layer_scale.shape), (
                    f"shape must be the same {len(hidden_states.shape)}, "
                    f"{len(self.ffn_layer_scale.shape)}"
                )
                hidden_states = hidden_states * (
                    self.ffn_layer_scale.to(hidden_states.dtype) + 1
                )

        return hidden_states, residual


class Qwen3_5DenseFp8MLP(_Qwen2MoeMLP):
    """Dense Qwen3.5 MLP fusing SwiGLU + FP8 prequant for down_proj on ivcore30."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        if (
            self.expert_gate is None
            and is_ivcore30()
            and _ixf_supports_swiglu_fp8()
            and gate_up.ndim == 2
            and gate_up.is_cuda
            and gate_up.is_contiguous()
            and gate_up.dtype == torch.bfloat16
            and gate_up.shape[0] >= _MIN_PREQUANT_TOKENS
            and (gate_up.shape[1] & 15) == 0
            and 0 < (gate_up.shape[1] // 2) <= _MAX_FUSED_SWIGLU_HIDDEN
            and (gate_up.data_ptr() & 15) == 0
            and uses_fp8_activation_prequant(self.down_proj)
        ):
            import ixformer.inference.functions as ixf_ops

            tokens, two_inter = gate_up.shape
            inter = two_inter // 2
            q_act, s_act = ixf_ops.activation_dynamic_scaled_fp8(
                gate_up, act_type="swiglu"
            )
            act_key = gate_up.view(-1)[: tokens * inter].view(tokens, inter)
            register_activation_prequant(act_key, q_act, s_act)
            try:
                out, _ = self.down_proj(act_key)
                return out
            finally:
                unregister_activation_prequant(act_key)

        out = self.act_fn(gate_up)
        out, _ = self.down_proj(out)
        if self.expert_gate is not None:
            out = torch.nn.functional.sigmoid(self.expert_gate(x)[0]) * out
        return out


def qwen35_attention_fusion(model) -> None:
    """Swap each decoder layer's ``self_attn`` to the fused subclass.

    ``__class__`` reassignment preserves all weights / state and only changes the
    resolved ``forward``.  See Qwen3NextAttention._project_qkv_gate for details.
    """
    for layer in model.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        if attn.__class__.__name__ == "Qwen3NextAttention":
            attn.__class__ = Qwen3NextAttention


def qwen35_dense_fp8_fusion(model) -> None:
    """Swap dense Qwen3.5 decoder layers and MLPs to ivcore30 FP8-fused subclasses.

    Only applies to dense ``Qwen3_5DecoderLayer`` / ``Qwen2MoeMLP`` instances on
    ``ivcore30``; MoE models and ``ivcore11`` remain untouched.
    """
    if not is_ivcore30():
        return
    for layer in model.layers:
        if layer.__class__.__name__ == "Qwen3_5DecoderLayer":
            layer.__class__ = Qwen3_5DenseFp8DecoderLayer
        mlp = getattr(layer, "mlp", None)
        if (
            mlp is not None
            and mlp.__class__.__name__ == "Qwen2MoeMLP"
            and getattr(mlp, "expert_gate", None) is None
        ):
            mlp.__class__ = Qwen3_5DenseFp8MLP


class Qwen3_5ForConditionalGeneration(_Qwen3_5ForConditionalGeneration):
    """Qwen3_5 dense model wired for Iluvatar fused attention and ivcore30 FP8 ops."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        qwen35_attention_fusion(self.language_model.model)
        qwen35_dense_fp8_fusion(self.language_model.model)


class Qwen3_5MoeForConditionalGeneration(_Qwen3_5MoeForConditionalGeneration):
    """Qwen3_5 moe model wired for Iluvatar fused q/k norm attention."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        qwen35_attention_fusion(self.language_model.model)


def register_model() -> None:
    """Model registration hook: point the Qwen3.5 arches at the Iluvatar classes."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "Qwen3_5ForConditionalGeneration",
        "vllm_iluvatar.model_executor.models.qwen3_5:Qwen3_5ForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "Qwen3_5MoeForConditionalGeneration",
        "vllm_iluvatar.model_executor.models.qwen3_5:Qwen3_5MoeForConditionalGeneration",
    )
