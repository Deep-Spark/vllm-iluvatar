# SPDX-License-Identifier: Apache-2.0
"""Large producer batches may fuse each mHC post with the following pre."""

import torch
from vllm import envs
from vllm.forward_context import get_forward_context

from ....model import (
    IluDeepseekV41DecoderLayer,
    clear_activation_prequant,
    mhc,
    register_activation_prequant,
)


def _has_prefix():
    try:
        return (
            get_forward_context().additional_kwargs.get("prefix_decode_tokens")
            is not None
        )
    except AssertionError:
        return False


class ProducerDecoderLayer(IluDeepseekV41DecoderLayer):
    prefill_mhc = None

    def _prepare(self, side, x, residual, post, comb, pre):
        fn = getattr(self, f"hc_{side}_fn")
        scale = getattr(self, f"hc_{side}_scale")
        base = getattr(self, f"hc_{side}_base")
        norm = getattr(self, f"{side}_norm")
        want_fp8 = (
            side == "attn"
            and self.attn.fused_wqa_wkv.weight.dtype == torch.float8_e4m3fn
        )
        active_engram = (
            side == "attn" and self.engram is not None and self.engram._rows is not None
        )
        if residual is not None and not active_engram and norm is not None:
            result = self.prefill_mhc(
                x,
                residual,
                post,
                comb,
                pre,
                self._hc_weights(side, fn, x.dtype),
                scale,
                base,
                norm.weight,
                norm_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
                post_mult=self.hc_post_alpha,
                sinkhorn_iters=self.hc_sinkhorn_iters,
                want_fp8=want_fp8 and bool(envs.VLLM_ILU_V41_FUSE_FP8_NORM),
            )
            if result is not None:
                return result
        if residual is None:
            residual, sqrsum = x, None
        else:
            residual, sqrsum = mhc.hc_post_sqrsum(x, residual, post, comb)
        if active_engram:
            residual, sqrsum = self.engram(
                residual, self.engram._hash_ids, self.engram._token_mask
            )
        return residual, *self._hc_pre_mixes(
            residual, side, fn, scale, base, pre, sqrsum, norm, want_fp8=want_fp8
        )

    def forward(
        self,
        x,
        positions,
        input_ids,
        pre_mix,
        post_mix=None,
        res_mix=None,
        residual=None,
        *,
        ffn_rows=None,
        cache_only=False,
    ):
        # Preserve the original prefix, replay, TP reduction, tail FFN and
        # prequantized paths. The tensor facade accepts at least 256 rows.
        if (
            self.prefill_mhc is None
            or x.shape[0] < 256
            or self.hc_mult != 4
            or self._fuse_attn_allreduce_post
            or ffn_rows is not None
            or getattr(self.ffn, "reuse_norm_quant", False)
            or _has_prefix()
        ):
            return super().forward(
                x,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                ffn_rows=ffn_rows,
                cache_only=cache_only,
            )
        residual, post, comb, h, pre, fp8, scale = self._prepare(
            "attn", x, residual, post_mix, res_mix, pre_mix
        )
        skip = cache_only or self.producer_kv_only
        if fp8 is not None:
            register_activation_prequant(h, fp8, scale)
        try:
            h = self.attn(positions, h, None, cache_only=skip)
        finally:
            if fp8 is not None:
                clear_activation_prequant()
        if skip:
            return h, residual, post, comb, pre
        residual, post, comb, h, pre, _, _ = self._prepare(
            "ffn", h, residual, post, comb, pre
        )
        return self.ffn(h, input_ids), residual, post, comb, pre
