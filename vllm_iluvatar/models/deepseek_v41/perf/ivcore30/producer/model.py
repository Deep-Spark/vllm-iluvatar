# SPDX-License-Identifier: Apache-2.0
"""A producer owns its kernels, caches, and PP send buffers."""

import torch
from vllm.sequence import IntermediateTensors

from ....attention import IluDeepseekV41Attention
from ....engram import EngramEmbedding
from ....model import IluDeepseekV41ForCausalLM, IluDeepseekV41Model, IluDeepseekV41MoE
from .. import settings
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
        self._pp_send_slots: list[dict[str, torch.Tensor]] = [{}, {}, {}, {}]
        self._pp_send_idx = 0
        ops = load_kernels(torch.device("cuda", torch.cuda.current_device()))
        w2_v2 = settings.VLLM_ILU_W4A8_PREFILL_W2_V2
        adaptive = w2_v2 and settings.VLLM_ILU_DSV41_PREFILL_ADAPTIVE_GEMM
        if ops is None and not w2_v2:
            return
        for module in self.modules():
            if isinstance(module, IluDeepseekV41MoE):
                kernels = ops if ops is not None and ops.moe_b1_active() else None
                if kernels is not None or w2_v2:
                    bind_moe(module.experts, kernels, w2_v2=w2_v2, adaptive=adaptive)
            elif ops is None:
                continue
            elif isinstance(module, ProducerDecoderLayer) and ops.mhc_active():
                module.prefill_mhc = ops.maybe_prefill_mhc_post_pre
            elif isinstance(module, IluDeepseekV41Attention):
                bind_attention(module, ops)
            elif isinstance(module, EngramEmbedding) and ops.engram_active():
                bind_lookup(module, ops)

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
            slots = getattr(self, "_pp_send_slots", None)
            if slots is None:
                slots = [{}, {}, {}, {}]
                self._pp_send_slots = slots
                self._pp_send_idx = 0
            slot = slots[self._pp_send_idx]
            self._pp_send_idx = (self._pp_send_idx + 1) & 3
            for key in (
                "input_ids",
                "main_kv",
                "main_kv_scales",
                "indexer_kv",
                "topk",
                "candidates",
            ):
                if key in ordered:
                    src = ordered[key]
                    buf = slot.get(key)
                    if (
                        buf is None
                        or buf.shape != src.shape
                        or buf.dtype != src.dtype
                        or buf.device != src.device
                    ):
                        buf = torch.empty_like(src)
                        slot[key] = buf
                    buf.copy_(src)
                    ordered[key] = buf
            return IntermediateTensors(ordered)
        return output


class ProducerTextModel(IluDeepseekV41ForCausalLM):
    model_cls = ProducerModel
