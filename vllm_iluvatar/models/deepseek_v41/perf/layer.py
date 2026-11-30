"""CQ fused residual update, mHC pre-mix and RMSNorm for V4.1 layers."""

import os

import torch
from dsv41_kernels import (
    make_mega_mhc_workspace,
    mega_mhc,
    mega_mhc_add,
    mega_mhc_add_aux,
)

from .attention import CQAttention
from .decoder import CQDecoderForward
from .moe import CQMoERunner


def prepare_cq_layer_weights(layers) -> None:
    for layer in layers:
        attn_prep = getattr(getattr(layer, "attn", None), "prepare_cq_weights", None)
        if callable(attn_prep):
            attn_prep()
        ffn = getattr(layer, "ffn", None)
        sh_prep = getattr(
            getattr(ffn, "shared_experts", None), "prepare_cq_weights", None
        )
        if callable(sh_prep):
            sh_prep()


class CQDecoderLayer(CQDecoderForward):
    _attention_cls = CQAttention
    _moe_runner_cls = CQMoERunner
    supports_deferred_expert_sum = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mhc_workspaces = {}

    @staticmethod
    def prepare_owner_mailboxes(config, layers):
        """Allocate peer communication buffers for the model before graph capture."""
        from dsv41_kernels.owner import OwnerMailbox
        from vllm.config.compilation import CUDAGraphMode
        from vllm.distributed import get_dp_group, get_ep_group
        from vllm.distributed.parallel_state import in_the_same_node_as
        from vllm.logger import init_logger

        if (
            config.parallel_config.use_ubatching
            or config.compilation_config.cudagraph_mode
            != CUDAGraphMode.FULL_DECODE_ONLY
            or len(layers) != 40
            or any(
                not isinstance(getattr(layer.ffn, "experts", None), CQMoERunner)
                for layer in layers
            )
        ):
            return
        dp_size = config.parallel_config.data_parallel_size
        if os.environ.get("DSV41_EP_P2P_ALL2ALL") == "1" and dp_size in (8, 16):
            try:
                from dsv41_kernels import ep_p2p, online_eplb

                ep_p2p.get_ep_p2p_context(get_dp_group(), 384 // dp_size, 6)
                if dp_size == 16:
                    online_eplb.init_eplb_buffers(get_dp_group())
            except ImportError:
                pass
            return
        if dp_size != 8:
            return
        group = get_dp_group().cpu_group
        if not all(in_the_same_node_as(group)):
            return
        device = torch.device("cuda", torch.cuda.current_device())
        pool, reason = OwnerMailbox.try_create(
            group, device, get_ep_group().rank_in_group
        )
        logger = init_logger(__name__)
        if pool is None:
            logger.info(
                "V4.1 CQ using BF16 ReduceScatter for small decode graphs: %s", reason
            )
            return
        for layer in layers:
            layer.ffn.experts.owner_mailbox = pool
            layer.ffn.experts.owner_bank = layer.layer_id % 2
            layer.ffn.experts.owner_last_layer = layer.layer_id == len(layers) - 1
        logger.info("V4.1 CQ EP8 owner mailboxes ready for small target decode graphs")

    def _prepare_attention(self, x, residual, post_mix, res_mix, pre_mix, valid_prefix):
        shared, routed = x if isinstance(x, tuple) else (None, x)
        if (
            residual is None
            and self.layer_id == 0
            and post_mix is None
            and res_mix is None
            and valid_prefix is None
            and shared is None
            and routed.is_cuda
            and routed.dtype == torch.bfloat16
            and 0 < routed.size(0) <= 256
            and routed.shape[1:] == (4, 5120)
            and routed.is_contiguous()
            and pre_mix.shape == (routed.size(0), 4)
            and pre_mix.dtype == torch.float32
            and pre_mix.is_contiguous()
            and pre_mix.device == routed.device
            and (self.engram is None or self.engram._rows is None)
            and self.attn._accepts_query_i8(routed.device)
        ):
            # On entry the embedding is already a four-stream residual. An
            # identity post preserves it while the regular fused pre computes
            # the new mixes, normalized input and per-row quantization.
            inputs = self._identity_post(routed)
            result = self._fused_mhc(
                "attn", inputs[0], routed, inputs[1], inputs[2], pre_mix, True
            )
            if result is not None:
                return result
        # Engram consumes the updated residual between the post and pre stages.
        if (
            residual is not None
            and (self.engram is None or self.engram._rows is None)
            and self.attn.fused_wqa_wkv.weight.dtype != torch.float8_e4m3fn
        ):
            quantize = (
                valid_prefix is None
                and 0 < routed.shape[0] <= 256
                and self.attn._accepts_query_i8(routed.device)
            )
            result = self._fused_mhc(
                "attn", routed, residual, post_mix, res_mix, pre_mix, quantize, shared
            )
            if result is not None:
                return result
        combined = routed if shared is None else shared + routed
        return super()._prepare_attention(
            combined, residual, post_mix, res_mix, pre_mix, valid_prefix
        )

    def _identity_post(self, residual):
        key = (
            "identity_post",
            residual.device,
            torch.cuda.current_stream(residual.device).cuda_stream,
        )
        if key not in self._mhc_workspaces:
            zero = residual.new_zeros((256, 5120))
            post = residual.new_zeros((256, 4), dtype=torch.float32)
            comb = residual.new_zeros((256, 4, 4), dtype=torch.float32)
            comb.diagonal(dim1=1, dim2=2).fill_(1)
            self._mhc_workspaces[key] = zero, post, comb
        return tuple(t[: residual.size(0)] for t in self._mhc_workspaces[key])

    def prepare_attention_with_aux(self, inputs, residual, post_mix, res_mix, pre_mix):
        shared, routed = inputs
        if (
            self.engram is not None
            or residual is None
            or self.attn.fused_wqa_wkv.weight.dtype == torch.float8_e4m3fn
            or not self.attn._accepts_query_i8(routed.device)
        ):
            return None
        aux = torch.empty_like(routed)
        result = self._fused_mhc(
            "attn", routed, residual, post_mix, res_mix, pre_mix, True, shared, aux
        )
        return None if result is None else (result, aux)

    def _prepare_ffn(
        self, h, residual, attn_post, attn_comb, attn_pre, reuse_ffn_quant
    ):
        result = self._fused_mhc(
            "ffn", h, residual, attn_post, attn_comb, attn_pre, reuse_ffn_quant
        )
        if result is not None:
            return result
        return super()._prepare_ffn(
            h, residual, attn_post, attn_comb, attn_pre, reuse_ffn_quant
        )

    def _fused_mhc(
        self,
        name,
        h,
        residual,
        prev_post,
        prev_comb,
        prev_pre,
        quantize,
        shared=None,
        aux=None,
    ):
        rows = h.size(0)
        norm = getattr(self, name + "_norm").weight
        if not (
            h.is_cuda
            and 0 < rows <= 256
            and h.shape == (rows, 5120)
            and h.dtype == norm.dtype == torch.bfloat16
            and all(
                t is not None and t.is_contiguous() and t.data_ptr() % 4 == 0
                for t in (h, residual, prev_post, prev_comb, prev_pre)
            )
        ):
            return None
        if shared is not None and not (
            shared.device == h.device
            and shared.dtype == h.dtype
            and shared.shape == h.shape
            and shared.is_contiguous()
            and shared.data_ptr() % 4 == 0
        ):
            return None

        # AddInputs always uses 26 partials, including for quantized attention.
        single_input_quant = quantize and shared is None
        key = (
            h.device,
            torch.cuda.current_stream(h.device).cuda_stream,
            single_input_quant,
        )
        if key not in self._mhc_workspaces:
            self._mhc_workspaces[key] = make_mega_mhc_workspace(
                256, h.device, quantize=single_input_quant
            )
        partials, counters = self._mhc_workspaces[key]
        fn = self._hc_fn_io_cache.get(name)
        if fn is None:
            fn = getattr(self, f"hc_{name}_fn").to(h.dtype).contiguous()
            self._hc_fn_io_cache[name] = fn
        updated = torch.empty_like(residual)
        normed = torch.empty_like(h)
        pre, post, comb = (
            torch.empty_like(t) for t in (prev_pre, prev_post, prev_comb)
        )
        quant = torch.empty_like(h, dtype=torch.int8) if quantize else None
        scale = h.new_empty((rows, 1), dtype=torch.float32) if quantize else None
        args = (
            residual,
            prev_post,
            prev_comb,
            prev_pre,
            fn,
            getattr(self, f"hc_{name}_scale"),
            getattr(self, f"hc_{name}_base"),
            norm,
            updated,
            normed,
            pre,
            post,
            comb,
            partials[:rows],
            counters[:rows],
            self.rms_norm_eps,
            quant,
            scale,
        )
        if aux is not None:
            mega_mhc_add_aux(shared, h, *args, aux)
        elif shared is not None:
            mega_mhc_add(shared, h, *args)
        else:
            mega_mhc(h, *args)
        return updated, post, comb, normed, pre, quant, scale
