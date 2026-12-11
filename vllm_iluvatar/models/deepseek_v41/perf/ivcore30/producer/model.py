# SPDX-License-Identifier: Apache-2.0
"""A producer owns its kernels, caches, and PP send buffers."""

import torch
from vllm.sequence import IntermediateTensors

from ....attention import IluDeepseekV41Attention
from ....engram import EngramEmbedding
from ....model import IluDeepseekV41ForCausalLM, IluDeepseekV41Model, IluDeepseekV41MoE
from ..prefill import eager_requested, load_kernels
from .attention import bind_attention
from .decoder import ProducerDecoderLayer
from .engram import bind_lookup
from .moe import bind_moe
from .quantization import producer_config


class ProducerModel(IluDeepseekV41Model):
    decoder_layer_cls = ProducerDecoderLayer

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=producer_config(vllm_config), prefix=prefix)
        self.eager_pp_exchange = eager_requested(vllm_config)
        ops = load_kernels(torch.device("cuda", torch.cuda.current_device()))
        if ops is None:
            return
        for module in self.modules():
            if isinstance(module, ProducerDecoderLayer) and ops.mhc_active():
                module.prefill_mhc = ops.maybe_prefill_mhc_post_pre
            elif isinstance(module, IluDeepseekV41Attention):
                bind_attention(module, ops)
            elif isinstance(module, EngramEmbedding) and ops.engram_active():
                bind_lookup(module, ops)
            elif isinstance(module, IluDeepseekV41MoE) and ops.moe_b1_active():
                bind_moe(module.experts, ops)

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


class ProducerTextModel(IluDeepseekV41ForCausalLM):
    model_cls = ProducerModel
