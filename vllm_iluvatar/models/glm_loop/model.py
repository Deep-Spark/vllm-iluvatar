# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 loop execution and physical checkpoint loading."""

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fused_moe.layer import (
    FusedMoEFactory,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import MixtureOfExperts, SupportsMRoPE
from vllm.model_executor.models.utils import AutoWeightsLoader, maybe_prefix
from vllm.sequence import IntermediateTensors

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_util.arch import is_ivcore30
from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
    register_activation_prequant,
    register_moe_post_ln_pack,
    row_parallel_fp8_block_scaled_fp32,
    unregister_activation_prequant,
    unregister_moe_post_ln_pack,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
    set_max_num_seqs_from_config,
)

from .attention import (
    GlmLoopAttention,
    GlmLoopAttentionStep,
    GlmLoopRMSNorm,
    GlmLoopRotaryEmbedding,
    ensure_driver_free_vram,
    unquantized_linear,
)
from .kernels import GlmLoopStepProfiler, enter_region_fused
from .layout import GlmLoopLayout, remap_glm_loop_weight_name

logger = init_logger(__name__)


def _has_per_channel_fp8_weight(proj) -> bool:
    if ilu_envs.VLLM_ILU_FP8_BLOCK_SCALED_NATIVE:
        return False
    w = getattr(proj, "weight", None)
    if w is None or w.dtype != torch.float8_e4m3fn:
        return False
    s = getattr(proj, "weight_scale_inv", None)
    if s is None:
        s = getattr(proj, "weight_scale", None)
    return s is not None and s.dim() == 1 and int(s.shape[0]) == int(w.shape[0])


class GlmLoopMLP(nn.Module):
    def __init__(
        self,
        hidden_size,
        intermediate_size,
        *,
        reduce_results: bool = True,
        quant_config=None,
        prefix: str = "",
    ):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj" if prefix else "",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj" if prefix else "",
        )
        self.act_fn = SiluAndMul()

    def forward(self, hidden):
        gate_up = unquantized_linear(self.gate_up_proj, hidden)
        fp32_red = hidden.is_cuda and ilu_envs.VLLM_ILU_TP16_FP32_REDUCE
        if (
            hidden.is_cuda
            and not fp32_red
            and ilu_envs.VLLM_ILU_GLM_FUSED_MLP_SWIGLU_FP8
            and is_ivcore30()
            and gate_up.dtype == torch.bfloat16
            and gate_up.is_contiguous()
            and gate_up.ndim == 2
            and gate_up.shape[0] > 0
            and (gate_up.shape[1] % 16) == 0
            and (gate_up.shape[1] // 2) <= 16384
            and _has_per_channel_fp8_weight(self.down_proj)
        ):
            import ixformer.inference.functions as ixf_ops

            logger.info_once(
                "GlmLoopMLP: using fused activation_dynamic_scaled_fp8(swiglu) + down_proj prequant"
            )
            tokens = gate_up.shape[0]
            inter = gate_up.shape[1] // 2
            q_act, s_act = ixf_ops.activation_dynamic_scaled_fp8(
                gate_up, act_type="swiglu"
            )
            act_key = gate_up.view(-1)[: tokens * inter].view(tokens, inter)
            register_activation_prequant(act_key, q_act, s_act)
            try:
                return unquantized_linear(self.down_proj, act_key)
            finally:
                unregister_activation_prequant(act_key)

        if hidden.device.type == "cpu":
            gate, up = gate_up.chunk(2, dim=-1)
            activated = F.silu(gate) * up
        elif fp32_red:
            gate, up = gate_up.chunk(2, dim=-1)
            activated = (F.silu(gate.float()) * up.float()).to(gate_up.dtype)
        else:
            activated = self.act_fn(gate_up)
        out = row_parallel_fp8_block_scaled_fp32(
            self.down_proj, activated, out_dtype=hidden.dtype
        )
        if out is not None:
            return out
        return unquantized_linear(self.down_proj, activated)


class GlmLoopMoE(nn.Module):
    def __init__(self, vllm_config, config, prefix, *, quant_prefix=None):
        super().__init__()
        qprefix = quant_prefix or prefix
        self.gate = GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix=f"{prefix}.gate",
        )
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )
        self.shared_experts = (
            GlmLoopMLP(
                config.hidden_size,
                config.moe_intermediate_size * config.n_shared_experts,
                reduce_results=False,
                quant_config=vllm_config.quant_config,
                prefix=f"{qprefix}.shared_experts",
            )
            if config.n_shared_experts
            else None
        )
        self.experts = FusedMoEFactory(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            use_grouped_topk=config.n_group > 1,
            num_expert_group=config.n_group,
            topk_group=config.topk_group,
            quant_config=vllm_config.quant_config,
            prefix=f"{qprefix}.experts",
            scoring_func=config.scoring_func,
            routed_scaling_factor=config.routed_scaling_factor,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            router_logits_dtype=torch.float32,
            gate=self.gate,
            shared_experts=self.shared_experts,
        )
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.routed_scaling_factor

    def forward(self, hidden):
        if hidden.device.type == "cpu":
            return self._forward_cpu(hidden)
        out = self.experts(hidden_states=hidden, router_logits=hidden)
        return out if out.dtype == hidden.dtype else out.to(hidden.dtype)

    def _forward_cpu(self, hidden):
        # The reference CPU path uses the same loaded, unquantized expert weights.
        scores = F.linear(hidden.float(), self.gate.weight.float()).sigmoid()
        selected = (
            (scores + self.gate.e_score_correction_bias)
            .topk(self.top_k, dim=-1)
            .indices
        )
        scales = scores.gather(1, selected)
        scales = scales / (scales.sum(dim=-1, keepdim=True) + 1e-20)
        experts = self.experts.routed_experts
        gate_up = torch.einsum("th,tkih->tki", hidden, experts.w13_weight[selected])
        gate, up = gate_up.chunk(2, dim=-1)
        routed = torch.einsum(
            "tki,tkhi->tkh", F.silu(gate) * up, experts.w2_weight[selected]
        )
        routed = (routed.float() * scales.unsqueeze(-1)).sum(
            dim=1
        ) * self.routed_scaling_factor
        if self.shared_experts is not None:
            routed = routed.to(hidden.dtype) + self.shared_experts(hidden)
        return routed.to(hidden.dtype)


class GlmLoopDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config,
        config,
        prefix,
        buffer,
        *,
        full_indexer,
        physical,
        quant_prefix=None,
    ):
        super().__init__()
        qprefix = quant_prefix or prefix
        self.self_attn = GlmLoopAttention(
            vllm_config,
            config,
            f"{prefix}.self_attn",
            buffer,
            full_indexer=full_indexer,
            quant_prefix=f"{qprefix}.self_attn",
        )
        self.input_layernorm = GlmLoopRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = GlmLoopRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.is_moe = physical >= config.first_k_dense_replace
        self.mlp = (
            GlmLoopMLP(
                config.hidden_size,
                config.intermediate_size,
                quant_config=vllm_config.quant_config,
                prefix=f"{qprefix}.mlp",
            )
            if not self.is_moe
            else GlmLoopMoE(
                vllm_config,
                config,
                f"{prefix}.mlp",
                quant_prefix=f"{qprefix}.mlp",
            )
        )

    def forward(self, hidden, residual, step, extra_add=None):
        prof = step.profiler
        ev = prof.start() if prof is not None else None
        h_fp8_registered = False
        h_prequant_refs = None
        if (
            hidden.is_cuda
            and ilu_envs.VLLM_ILU_GLM_FUSED_INPUT_LN_FP8
            and is_ivcore30()
            and hidden.dtype == torch.bfloat16
            and hidden.ndim == 2
            and hidden.shape[0] > 0
            and hidden.is_contiguous()
            and (hidden.shape[1] % 8) == 0
            and (
                residual is None
                or (
                    residual.is_contiguous()
                    and residual.dtype == torch.bfloat16
                    and residual.shape == hidden.shape
                )
            )
            and (
                extra_add is None
                or (
                    extra_add.is_contiguous()
                    and extra_add.dtype == torch.bfloat16
                    and extra_add.shape == hidden.shape
                )
            )
            and _has_per_channel_fp8_weight(self.self_attn.fused_qkv_a_proj)
        ):
            import ixformer.inference.functions as ixf_ops

            logger.info_once(
                "GlmLoopDecoderLayer: using fused_add_rms_norm_fp8_quant (extra_add=%s)",
                extra_add is not None,
            )

            if residual is None:
                if extra_add is not None:
                    hidden = hidden + extra_add
                    extra_add = None
                residual = hidden
                norm_out = torch.empty_like(hidden)
                hidden, _, h_fp8, h_scale = ixf_ops.fused_add_rms_norm_fp8_quant(
                    hidden,
                    self.input_layernorm.weight.data,
                    float(self.input_layernorm.variance_epsilon),
                    residual=None,
                    extra_add=None,
                    norm_out=norm_out,
                )
            else:
                hidden, residual, h_fp8, h_scale = ixf_ops.fused_add_rms_norm_fp8_quant(
                    hidden,
                    self.input_layernorm.weight.data,
                    float(self.input_layernorm.variance_epsilon),
                    residual=residual,
                    extra_add=extra_add,
                    norm_out=hidden,
                )
            register_activation_prequant(hidden, h_fp8, h_scale)
            h_fp8_registered = True
            h_prequant_refs = (hidden, h_fp8, h_scale)
        else:
            if extra_add is not None:
                hidden = hidden + extra_add
            if residual is None:
                residual = hidden
                hidden = self.input_layernorm(hidden)
            else:
                hidden, residual = self.input_layernorm(hidden, residual)
        if prof is not None:
            prof.stop("norms_and_gates", ev)

        try:
            hidden = self.self_attn(hidden, step)
        finally:
            if h_fp8_registered:
                unregister_activation_prequant(h_prequant_refs[0])
                del h_prequant_refs

        ev2 = prof.start() if prof is not None else None
        moe_pack_registered = False
        moe_pack_refs = None
        if (
            self.is_moe
            and hidden.is_cuda
            and residual is not None
            and hidden.dtype == torch.bfloat16
            and residual.dtype == torch.bfloat16
            and hidden.ndim == 2
            and 1 <= hidden.shape[0] <= 64
            and hidden.is_contiguous()
            and residual.is_contiguous()
            and residual.shape == hidden.shape
            and (hidden.shape[1] % 16) == 0
            and is_ivcore30()
            and ilu_envs.VLLM_ILU_GLM_FUSED_POST_LN_PACK
        ):
            import ixformer.inference.functions as ixf_ops

            if hasattr(ixf_ops, "moe_ep_pack_fp8_meta_only") and hasattr(
                ixf_ops, "fused_add_rms_norm_fp8_quant"
            ):

                top_k = int(getattr(self.mlp, "top_k", 8))
                h_dim = int(hidden.shape[1])
                pack_row_bytes = ((h_dim + 16 + 8 * top_k + 63) // 64) * 64
                pack_local = torch.empty(
                    (int(hidden.shape[0]), pack_row_bytes),
                    dtype=torch.int8,
                    device=hidden.device,
                )
                hidden, residual, q_sh, s_sh = ixf_ops.fused_add_rms_norm_fp8_quant(
                    hidden,
                    self.post_attention_layernorm.weight.data,
                    float(self.post_attention_layernorm.variance_epsilon),
                    residual=residual,
                    extra_add=None,
                    norm_out=hidden,
                    pack_out=pack_local,
                )
                register_moe_post_ln_pack(hidden, pack_local, q_sh, s_sh)
                moe_pack_registered = True
                moe_pack_refs = (hidden, pack_local, q_sh, s_sh)
                logger.info_once(
                    "GlmLoopDecoderLayer: fused post_attention_layernorm + FP8 pack_local + shared_prequant active"
                )
        if not moe_pack_registered:
            hidden, residual = self.post_attention_layernorm(hidden, residual)
        if prof is not None:
            prof.stop("norms_and_gates", ev2)

        ev3 = prof.start() if prof is not None else None
        try:
            hidden = self.mlp(hidden)
        finally:
            if moe_pack_registered:
                unregister_moe_post_ln_pack(moe_pack_refs[0])
                del moe_pack_refs
        if prof is not None:
            prof.stop("moe_total" if self.is_moe else "mlp_dense", ev3)
        return hidden, residual


class GlmLoopLaterCycleDecoderLayer(GlmLoopDecoderLayer):
    def __init__(self, vllm_config, config, prefix, source):
        nn.Module.__init__(self)
        self.input_layernorm = source.input_layernorm
        self.post_attention_layernorm = source.post_attention_layernorm
        self.mlp = source.mlp
        self.is_moe = source.is_moe
        self.self_attn = GlmLoopAttention(
            vllm_config,
            config,
            f"{prefix}.self_attn",
            None,
            full_indexer=False,
            source=source.self_attn,
        )


@dataclass
class GlmLoopRegionState:
    cycle_input: torch.Tensor | None = None
    beta: torch.Tensor | None = None


def _enter_region(hidden, residual, state, gate):
    if hidden.is_cuda:
        need_gate = gate is not None
        out, cyc_out, norm_out = enter_region_fused(
            hidden,
            residual,
            state.cycle_input,
            state.beta,
            need_gate=need_gate,
        )
        if need_gate:
            state.beta = torch.sigmoid(gate(norm_out))
            state.cycle_input = cyc_out
        return out

    if residual is not None:
        hidden = hidden + residual
    if state.cycle_input is not None:
        hidden = state.cycle_input + state.beta * (hidden - state.cycle_input)
    if gate is not None:
        state.beta = torch.sigmoid(gate(F.rms_norm(hidden, (hidden.size(-1),))))
        state.cycle_input = hidden.clone()
    return hidden


def _allocate_topk(vllm_config, config, device):
    return torch.full(
        (vllm_config.scheduler_config.max_num_batched_tokens, config.index_topk),
        -1,
        dtype=torch.int32,
        device=device,
    )


class GlmLoopModel(nn.Module):
    def __init__(self, vllm_config, prefix):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.layout = layout = GlmLoopLayout.from_config(config)
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        self.norm = GlmLoopRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = GlmLoopRotaryEmbedding(
            config, vllm_config.model_config.max_model_len
        )
        self.loop_damp_gates = nn.ModuleList(
            nn.Linear(config.hidden_size, 1) for _ in range(layout.cycles)
        )
        self._profiler = (
            GlmLoopStepProfiler() if ilu_envs.VLLM_ILU_GLM_LOOP_PROFILE else None
        )

        anchors = layout.index_anchors(config.indexer_types)
        retained = set(anchors[layout.first_loop_end : layout.first_coda_slot])
        device = self.embed_tokens.weight.device
        common_buffer = _allocate_topk(vllm_config, config, device)
        retained_buffers = {
            anchor: _allocate_topk(vllm_config, config, device)
            for anchor in sorted(retained)
        }
        self.layers = nn.ModuleList()
        for slot, anchor in enumerate(anchors):
            physical = layout.slot_to_physical(slot)
            layer_prefix = f"{prefix}.layers.{slot}"
            if layout.first_loop_end <= slot < layout.first_coda_slot:
                layer = GlmLoopLaterCycleDecoderLayer(
                    vllm_config, config, layer_prefix, self.layers[physical]
                )
            else:
                layer = GlmLoopDecoderLayer(
                    vllm_config,
                    config,
                    layer_prefix,
                    retained_buffers.get(anchor, common_buffer),
                    full_indexer=(slot == anchor),
                    physical=physical,
                    quant_prefix=f"{prefix}.layers.{physical}",
                )
            self.layers.append(layer)

    def _make_step(
        self, positions: torch.Tensor, hidden: torch.Tensor, prof: GlmLoopStepProfiler | None
    ) -> GlmLoopAttentionStep:
        if hidden.is_cuda:
            cos_sin = self.rotary_emb(positions, dtype=hidden.dtype)
            cos_sin_fp32 = (
                self.rotary_emb(positions, dtype=torch.float32)
                if ilu_envs.VLLM_ILU_TP16_FP32_REDUCE
                else None
            )
            token_pos = self.rotary_emb.get_token_pos(hidden.shape[0], hidden.device)
            return GlmLoopAttentionStep(
                cos_sin,
                cos_sin=cos_sin,
                cos_sin_fp32=cos_sin_fp32,
                token_pos=token_pos,
                profiler=prof,
            )
        return GlmLoopAttentionStep(self.rotary_emb(positions), profiler=prof)

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        prof = self._profiler
        num_tokens = (
            input_ids.shape[0] if inputs_embeds is None else inputs_embeds.shape[0]
        )
        _dev_t = input_ids if inputs_embeds is None else inputs_embeds
        if num_tokens >= 2048 and _dev_t.is_cuda:
            ensure_driver_free_vram(
                _dev_t.device,
                1024 * 1024 * 1024,
                min_cached_unused_bytes=512 * 1024 * 1024,
            )
        if prof is not None and not prof.begin_step(num_tokens):
            prof = None

        ev_emb = prof.start() if prof is not None else None
        hidden = (
            self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        )
        residual = None
        step = self._make_step(positions, hidden, prof)
        if prof is not None:
            prof.stop("embed_and_rope", ev_emb)

        state = GlmLoopRegionState()
        pending_extra = None
        num_slots = len(self.layers)
        for slot, layer in enumerate(self.layers):
            if (region := self.layout.region_boundary_index(slot)) is not None:
                if pending_extra is not None:
                    hidden = hidden + pending_extra
                    pending_extra = None
                ev_r = prof.start() if prof is not None else None
                gate = (
                    self.loop_damp_gates[region]
                    if region < self.layout.cycles
                    else None
                )
                hidden = _enter_region(hidden, residual, state, gate)
                residual = None
                if prof is not None:
                    prof.stop("norms_and_gates", ev_r)
            defer_shared = (
                layer.is_moe
                and hidden.is_cuda
                and hidden.dtype == torch.bfloat16
                and (slot + 1) < num_slots
                and self.layout.region_boundary_index(slot + 1) is None
            )
            moe_runner = getattr(layer.mlp, "experts", None) if defer_shared else None
            can_defer = moe_runner is not None and hasattr(
                moe_runner, "begin_deferred_shared_add"
            )
            if can_defer:
                moe_runner.begin_deferred_shared_add()
            try:
                hidden, residual = layer(hidden, residual, step, extra_add=pending_extra)
            finally:
                pending_extra = (
                    moe_runner.end_deferred_shared_add() if can_defer else None
                )

        if pending_extra is not None:
            hidden = hidden + pending_extra
            pending_extra = None

        ev_end = prof.start() if prof is not None else None
        if self.layout.first_coda_slot == self.layout.effective_layers:
            hidden = _enter_region(hidden, residual, state, None)
            out = self.norm(hidden)
        else:
            out = self.norm(hidden, residual)[0]
        if prof is not None:
            prof.stop("norms_and_gates", ev_end)
            prof.end_step()
        return out

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return load_decoder_weights(self, weights, self.config.n_routed_experts)


_PACKED = {
    "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}


def load_decoder_weights(module, weights, num_experts):
    params = dict(module.named_parameters())
    expert_mapping = {
        weight_part.removeprefix("experts.").removesuffix("."): (
            param_part,
            expert_id,
            shard_id,
        )
        for param_part, weight_part, expert_id, shard_id in fused_moe_make_expert_params_mapping(
            module, "gate_proj", "down_proj", "up_proj", num_experts
        )
    }
    loaded = set()

    def load_expert(prefix, key, suffix, tensor):
        param_part, expert_id, shard_id = expert_mapping[key]
        mapped = f"{prefix}.mlp.{param_part}{suffix}"
        param = params[mapped]
        if param.weight_loader(
            param,
            tensor,
            mapped,
            shard_id=shard_id,
            expert_id=expert_id,
            return_success=True,
        ):
            loaded.add(mapped)

    for name, value in weights:
        if name.endswith("rotary_emb.inv_freq"):
            continue
        if name in params:
            parameter = params[name]
            getattr(parameter, "weight_loader", default_weight_loader)(parameter, value)
            loaded.add(name)
            continue

        expert_prefix, sep, expert_name = name.partition(".mlp.experts.")
        if sep:
            projection, _, suffix = expert_name.partition(".")
            if projection == "gate_up_proj":
                suffix = suffix or "weight"
                param_part = expert_mapping["0.gate_proj"][0]
                dim = getattr(
                    params[f"{expert_prefix}.mlp.{param_part}{suffix}"], "shard_dim", 0
                )
                for expert_id, expert in enumerate(value):
                    gate, up = expert.chunk(2, dim=dim)
                    load_expert(expert_prefix, f"{expert_id}.gate_proj", suffix, gate)
                    load_expert(expert_prefix, f"{expert_id}.up_proj", suffix, up)
            elif projection == "down_proj":
                for expert_id, expert in enumerate(value):
                    load_expert(
                        expert_prefix,
                        f"{expert_id}.down_proj",
                        suffix or "weight",
                        expert,
                    )
            else:
                key, _, suffix = expert_name.rpartition(".")
                load_expert(expert_prefix, key, suffix, value)
            continue

        prefix, shard, suffix = name.rsplit(".", 2)
        for packed, source_names in _PACKED.items():
            if shard in source_names:
                mapped = f"{prefix}.{packed}.{suffix}"
                param = params[mapped]
                param.weight_loader(param, value, source_names.index(shard))
                loaded.add(mapped)
                break
        else:
            raise KeyError(name)
    return loaded


def _compute_logits(processor, lm_head, hidden_states):
    if hidden_states.device.type == "cpu":
        return F.linear(hidden_states, lm_head.weight)[..., : processor.vocab_size]
    return processor(lm_head, hidden_states)


class GlmLoopTextMRoPE(SupportsMRoPE):
    def get_model_state_cls(self):
        from .model_state import GlmLoopModelState

        return GlmLoopModelState

    def get_mrope_input_positions(self, input_tokens, mm_features):
        return torch.arange(len(input_tokens), dtype=torch.long).expand(3, -1), 0


class GlmLoopMoEModel(MixtureOfExperts):
    def _set_moe_parameters(self, config, layers):
        self.expert_weights = []
        self.moe_layers = layers
        self.num_moe_layers = len(layers)
        self.num_expert_groups = config.n_group
        self.num_logical_experts = self.num_routed_experts = config.n_routed_experts
        self.num_shared_experts = config.n_shared_experts or 0
        experts = layers[0].routed_experts if layers else None
        self.num_physical_experts = experts.global_num_experts if experts else 0
        self.num_local_physical_experts = experts.local_num_experts if experts else 0
        self.num_redundant_experts = (
            self.num_physical_experts - self.num_logical_experts if layers else 0
        )

    def update_physical_experts_metadata(
        self, num_physical_experts, num_local_physical_experts
    ):
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.moe_layers:
            layer.routed_experts.global_num_experts = num_physical_experts
            layer.update_expert_map()


def set_glm_loop_moe_layers(model, layers):
    unique = dict.fromkeys(
        layer.mlp for layer in layers if isinstance(layer.mlp, GlmLoopMoE)
    )
    for mlp in unique:
        routed = getattr(mlp.experts, "routed_experts", None)
        if routed is not None:
            routed._ilu_v41_skip_sort_supported = True
    model._set_moe_parameters(model.config, [mlp.experts for mlp in unique])


class GlmLoopForCausalLM(nn.Module, GlmLoopTextMRoPE, GlmLoopMoEModel):
    packed_modules_mapping = _PACKED

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        set_max_num_seqs_from_config(vllm_config)
        self.config = vllm_config.model_config.hf_text_config
        self.model = GlmLoopModel(vllm_config, maybe_prefix(prefix, "model"))
        set_glm_loop_moe_layers(self, self.model.layers)
        self.lm_head = ParallelLMHead(self.config.vocab_size, self.config.hidden_size)
        self.logits_processor = LogitsProcessor(self.config.vocab_size)

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states):
        return _compute_logits(self.logits_processor, self.lm_head, hidden_states)

    def process_weights_after_loading(self):
        for layer in self.model.layers:
            layer.self_attn.prepare_absorbed_weights()

    def get_expert_mapping(self):
        return fused_moe_make_expert_params_mapping(
            self, "gate_proj", "down_proj", "up_proj", self.config.n_routed_experts
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def remapped():
            for name, value in weights:
                name = name.replace("model.language_model.", "model.", 1)
                name = name.replace(
                    ".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj."
                )
                name = remap_glm_loop_weight_name(name, self.model.layout)
                if name is not None:
                    yield name, value

        return AutoWeightsLoader(self).load_weights(remapped())


def register_model():
    from vllm import ModelRegistry

    ModelRegistry.register_model("GlmLoopForCausalLM", GlmLoopForCausalLM)
