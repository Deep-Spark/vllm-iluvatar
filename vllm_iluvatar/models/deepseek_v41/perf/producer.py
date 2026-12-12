# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 TG300 Push-PD producer, including PP intermediate ownership."""

from functools import partial

import torch
from ixformer.inference.functions.models import deepseek_v41 as ixfops
from vllm import envs
from vllm.sequence import IntermediateTensors

from vllm_iluvatar import envs as ilu_envs

from ..attention import (
    IluDeepseekV41Attention,
    IluDeepseekV41IndexerCache,
    indexer_kv_dtype,
)
from ..engram import EngramEmbedding
from ..model import IluDeepseekV41DecoderLayer, IluDeepseekV41Model, IluDeepseekV41MoE
from .prefill import load_kernels
from .prefill_indexer import ProducerIndexerBackend, score_prefill


def _fmha(ops, *args, backend):
    if not ops.maybe_prefill_fmha(*args):
        ixfops.fmhadsa(*args, backend=backend)


def _qwrite(
    ops, q, cache, kv, slots, positions, cos_sin, *, kv_scale, q_fp8, q_scale, backend
):
    if not ops.maybe_prefill_qwrite(
        q, kv, cache, kv_scale, slots, positions, cos_sin, q_fp8, q_scale
    ):
        ixfops.qkv_rope_fp8_pt_insert(
            q,
            cache,
            kv,
            slots,
            positions,
            cos_sin,
            kv_scale=kv_scale,
            q_fp8=q_fp8,
            q_scale=q_scale,
            backend=backend,
        )


def _lookup(ops, *args):
    if not ops.maybe_prefill_engram_lookup(*args):
        ixfops.engram_lookup_out(*args)


class ProducerDecoderLayer(IluDeepseekV41DecoderLayer):
    prefill_mhc = None

    def _prepare_attn_mhc(self, x, residual, post_mix, res_mix, pre_mix, valid_prefix):
        has_active_engram = self.engram is not None and self.engram._rows is not None
        want_attn_fp8 = self.attn.fused_wqa_wkv.weight.dtype == torch.float8_e4m3fn
        fused_attn_mhc = None
        if (
            self.prefill_mhc is not None
            and residual is not None
            and not has_active_engram
            and valid_prefix is None
            and self.hc_mult == 4
            and self.attn_norm is not None
        ):
            fused_attn_mhc = self.prefill_mhc(
                x,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                self._hc_weights("attn", self.hc_attn_fn, x.dtype),
                self.hc_attn_scale,
                self.hc_attn_base,
                self.attn_norm.weight,
                norm_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
                post_mult=self.hc_post_alpha,
                sinkhorn_iters=self.hc_sinkhorn_iters,
                want_fp8=want_attn_fp8 and bool(envs.VLLM_ILU_V41_FUSE_FP8_NORM),
            )
        if fused_attn_mhc is not None:
            return fused_attn_mhc
        return super()._prepare_attn_mhc(
            x, residual, post_mix, res_mix, pre_mix, valid_prefix
        )

    def _prepare_ffn_mhc(
        self,
        h,
        residual,
        attn_post,
        attn_comb,
        attn_pre,
        reuse_ffn_quant,
        valid_prefix,
        ffn_rows,
    ):
        fused_ffn_mhc = None
        if (
            self.prefill_mhc is not None
            and not self._fuse_attn_allreduce_post
            and not reuse_ffn_quant
            and valid_prefix is None
            and ffn_rows is None
            and self.hc_mult == 4
            and self.ffn_norm is not None
        ):
            fused_ffn_mhc = self.prefill_mhc(
                h,
                residual,
                attn_post,
                attn_comb,
                attn_pre,
                self._hc_weights("ffn", self.hc_ffn_fn, h.dtype),
                self.hc_ffn_scale,
                self.hc_ffn_base,
                self.ffn_norm.weight,
                norm_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
                post_mult=self.hc_post_alpha,
                sinkhorn_iters=self.hc_sinkhorn_iters,
                want_fp8=False,
            )
        if fused_ffn_mhc is not None:
            return fused_ffn_mhc
        return super()._prepare_ffn_mhc(
            h,
            residual,
            attn_post,
            attn_comb,
            attn_pre,
            reuse_ffn_quant,
            valid_prefix,
            ffn_rows,
        )


class ProducerModel(IluDeepseekV41Model):
    decoder_layer_cls = ProducerDecoderLayer

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.eager_pp_exchange = bool(
            vllm_config.parallel_config.pipeline_parallel_size > 1
            and ilu_envs.VLLM_ILU_EAGER_PP_EXCHANGE_IVCORE30
        )
        ops = load_kernels(torch.device("cuda", torch.cuda.current_device()))
        if ops is None:
            return
        for module in self.modules():
            if isinstance(module, ProducerDecoderLayer) and ops.mhc_active():
                module.prefill_mhc = ops.maybe_prefill_mhc_post_pre
            elif isinstance(module, IluDeepseekV41Attention):
                if ops.fmha_active():
                    module.prefill_fmha = partial(_fmha, ops)
                if ops.qwrite_active():
                    module.prefill_qwrite = partial(_qwrite, ops)
            elif isinstance(module, EngramEmbedding) and ops.engram_active():
                module.prefill_lookup = partial(_lookup, ops)
            elif (
                isinstance(module, IluDeepseekV41IndexerCache)
                and ops.indexer_active()
                and indexer_kv_dtype() == "fp8"
            ):
                module.prefill_backend = ProducerIndexerBackend
                module.prefill_score = partial(score_prefill, ops)
            elif isinstance(module, IluDeepseekV41MoE) and ops.moe_b1_active():
                experts = getattr(module.experts, "routed_experts", module.experts)
                experts.prefill_expand_fp8 = ops.maybe_prefill_moe_expand_fp8

    def _forward(self, *args, **kwargs):
        output = super()._forward(*args, **kwargs)
        if self.eager_pp_exchange and isinstance(output, IntermediateTensors):
            tensors = output.tensors
            # Wire order matches make_empty_intermediate_tensors. Reusable
            # buffers must outlive the asynchronous send without being rewritten.
            ordered = {
                key: tensors[key]
                for key in ("hidden_states", "pre_mix", "input_ids")
                if key in tensors
            }
            ordered.update(tensors)
            for key in (
                "input_ids",
                "main_kv",
                "main_kv_scales",
                "indexer_kv",
                "topk",
                "candidates",
            ):
                if key in ordered:
                    ordered[key] = ordered[key].clone()
            return IntermediateTensors(ordered)
        return output
