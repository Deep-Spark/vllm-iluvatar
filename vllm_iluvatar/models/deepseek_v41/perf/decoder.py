# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from vllm_iluvatar.models.deepseek_v41.model import (
    _DECODE_EP_BACKEND,
    FusedMoEFactory,
    GateLinear,
    IluDeepseekV4Fp8MLP,
    IluDeepseekV41DecoderLayer,
    IluDeepseekV41MoE,
    IluEngram,
    PPMissingLayer,
    RMSNorm,
    VllmConfig,
    _allreduce_mhc_post_supported,
    clear_activation_prequant,
    envs,
    extract_layer_index,
    get_forward_context,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    logger,
    mhc,
    nn,
    producer_kv_only_layer,
    register_activation_prequant,
    torch,
)


class CQMoE(IluDeepseekV41MoE):
    def __init__(
        self, vllm_config: VllmConfig, prefix: str = "", *, runner_cls=None
    ) -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config
        tp_size = get_tensor_model_parallel_world_size()

        self.gate = GateLinear(
            input_size=config.hidden_size,
            output_size=config.n_routed_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        self.gate.tid2eid = None
        self.gate.e_score_correction_bias = None
        self.gate.bias_vl = None
        if getattr(config, "topk_method", None) == "noaux_tc":
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )
        from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID

        self.image_sentinel_lo = 0
        if getattr(config, "vision_n_layers", 0) > 0:
            # Vision checkpoints route image sentinel tokens with bias_vl
            # instead of e_score_correction_bias. Created on every MoE layer.
            self.gate.bias_vl = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )
            self.image_sentinel_lo = IMAGE_SENTINEL_BASE_ID

        if config.n_shared_experts is None:
            self.shared_experts = None
        else:
            shared_mlp_cls = getattr(runner_cls, "shared_mlp_cls", IluDeepseekV4Fp8MLP)
            self.shared_experts = shared_mlp_cls(
                hidden_size=config.hidden_size,
                intermediate_size=(
                    config.moe_intermediate_size * config.n_shared_experts
                ),
                hidden_act=config.hidden_act,
                swiglu_limit=config.swiglu_limit,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )

        from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.nn_moe import (
            IluW4A8NNMoEMethod,
        )
        from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.schemes import (
            IluCompressedTensorsW8A8Int8,
        )

        if self.shared_experts is not None and isinstance(
            getattr(self.shared_experts.down_proj, "scheme", None),
            IluCompressedTensorsW8A8Int8,
        ):
            self.shared_experts.act_fn.enable_fuse_quant()

        eplb_config = parallel_config.eplb_config
        n_physical_experts = config.n_routed_experts + eplb_config.num_redundant_experts
        if n_physical_experts % tp_size != 0:
            raise ValueError(
                f"n_physical_experts={n_physical_experts} must be divisible "
                f"by tp_size={tp_size}"
            )
        self.experts = FusedMoEFactory(
            runner_cls=runner_cls,
            routed_experts_cls=getattr(runner_cls, "routed_experts_cls", None),
            shared_experts=self.shared_experts,
            gate=self.gate,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=getattr(config, "scoring_func", "sqrtsoftplus"),
            routed_scaling_factor=getattr(config, "routed_scaling_factor", 1.0),
            e_score_correction_bias=self.gate.e_score_correction_bias,
            hash_indices_table=None,
            bias_vl=self.gate.bias_vl,
            image_sentinel_lo=self.image_sentinel_lo,
            swiglu_limit=config.swiglu_limit,
            router_logits_dtype=torch.float32,
            enable_eplb=parallel_config.enable_eplb,
            num_redundant_experts=eplb_config.num_redundant_experts,
        )
        # DP ranks jointly form the expert-parallel group.  The generic
        # FusedMoE runner alone does not dispatch/combine activations across
        # that group on Iluvatar; the platform mixin owns that collective.
        self.init_ep()
        routed_experts = getattr(self.experts, "routed_experts", None)
        if routed_experts is not None:
            routed_experts._ilu_v41_skip_sort_supported = True
        quant = self.experts._quant_method
        quant = getattr(quant, "old_quant_method", quant)
        parallel = self.experts.moe_config.moe_parallel_config
        self._use_moe_runner = (
            isinstance(quant, IluW4A8NNMoEMethod)
            and _DECODE_EP_BACKEND is None
            and parallel.all2all_backend
            in ("allgather_reducescatter", "ag-rs", "ag_rs")
        )
        self.reuse_norm_quant = (
            self._use_moe_runner
            and envs.VLLM_ILU_FUSE_NORM_QUANT
            and (
                self.shared_experts is None
                or isinstance(
                    getattr(self.shared_experts.gate_up_proj, "scheme", None),
                    IluCompressedTensorsW8A8Int8,
                )
            )
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        *,
        defer_expert_sum: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.gate.bias_vl is not None and input_ids is None:
            raise ValueError("DeepSeek V4.1 vision MoE routing requires input_ids.")
        router_input = (
            hidden_states[-1] if isinstance(hidden_states, tuple) else hidden_states
        )
        shape = router_input.shape
        if not self._use_moe_runner and self._should_use_forward_dp_ep():
            return self.forward_dp_ep(hidden_states, input_ids).view(shape)
        options = (
            {"return_uncombined_outputs": True}
            if defer_expert_sum and self._use_moe_runner
            else {}
        )
        output = self.experts(
            hidden_states=hidden_states,
            router_logits=router_input,
            input_ids=input_ids,
            **options,
        )
        if isinstance(output, tuple):
            shared, routed = output
            return shared.view(shape), routed.view(shape)
        return output.view(shape)


class CQDecoderForward(IluDeepseekV41DecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        *,
        is_kv_forwarder: bool = False,
        is_kv_sender: bool = False,
        kv_source_override: int | None = None,
    ) -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        self.layer_id = extract_layer_index(prefix)
        self.producer_kv_only = producer_kv_only_layer(vllm_config) == self.layer_id
        tp_size = get_tensor_model_parallel_world_size()
        self._fuse_attn_allreduce_post = _allreduce_mhc_post_supported(config, tp_size)
        self.attn = self._attention_cls(
            vllm_config,
            prefix=f"{prefix}.attn",
            topk_indices_buffer=topk_indices_buffer,
            is_kv_forwarder=is_kv_forwarder,
            is_kv_sender=is_kv_sender,
            kv_source_override=kv_source_override,
            defer_o_proj_reduce=self._fuse_attn_allreduce_post,
        )
        self.ffn = (
            PPMissingLayer()
            if self.producer_kv_only
            else CQMoE(
                vllm_config, prefix=f"{prefix}.ffn", runner_cls=self._moe_runner_cls
            )
        )
        if self.producer_kv_only:
            logger.info(
                "DeepSeek V4.1 PD terminal layer %s runs cache writes only; "
                "index selection, attention output and FFN are skipped; "
                "FFN weights are not allocated",
                self.layer_id,
            )
        self.attn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.ffn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)

        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.hc_post_alpha = 2.0
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * self.hidden_size
        self.hc_attn_fn = nn.Parameter(
            torch.empty((mix_hc, hc_dim), dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_fn = nn.Parameter(
            torch.empty((mix_hc, hc_dim), dtype=torch.float32), requires_grad=False
        )
        self.hc_attn_base = nn.Parameter(
            torch.empty(mix_hc, dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_base = nn.Parameter(
            torch.empty(mix_hc, dtype=torch.float32), requires_grad=False
        )
        self.hc_attn_scale = nn.Parameter(
            torch.empty(3, dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.empty(3, dtype=torch.float32), requires_grad=False
        )
        # Set by IluDeepseekV41Model for the engram layers only.
        self.engram: IluEngram | None = None
        self._hc_fn_io_cache: dict[str, torch.Tensor] = {}

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor | None = None,
        res_mix: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        *,
        ffn_rows: tuple[int, ...] | None = None,
        defer_expert_sum: bool = False,
        prepared_attention=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(x, residual, post_mix, res_mix, ffn_pre)``; FFN post is delayed."""
        try:
            valid_prefix = get_forward_context().additional_kwargs.get(
                "prefix_decode_tokens"
            )
        except AssertionError:
            valid_prefix = None
        if prepared_attention is None:
            prepared_attention = self._prepare_attention(
                x, residual, post_mix, res_mix, pre_mix, valid_prefix
            )
        residual, attn_post, attn_comb, h, attn_pre, h_fp8, h_scale = prepared_attention
        query_kwargs = {}
        if h_fp8 is not None and h_fp8.dtype == torch.int8:
            query_kwargs["query_i8"] = (h_fp8, h_scale, h.dtype)
            h_fp8 = None
        if getattr(self, "producer_kv_only", False):
            # Only a discarded producer token consumes this placeholder. Keep
            # the delayed-post contract so PP/sampling/connector completion is
            # unchanged, without executing the terminal layer's FFN. Padded
            # ranks still skip cache writes for rows that have no local request.
            if valid_prefix is None:
                if h_fp8 is not None:
                    register_activation_prequant(h, h_fp8, h_scale)
                try:
                    h = self.attn(positions, h, None, cache_only=True, **query_kwargs)
                finally:
                    if h_fp8 is not None:
                        clear_activation_prequant()
            elif valid_prefix:
                h[:valid_prefix].copy_(
                    self.attn(
                        positions[:valid_prefix],
                        h[:valid_prefix],
                        None,
                        cache_only=True,
                    )
                )
            return h, residual, attn_post, attn_comb, attn_pre
        # The fused_wqa_wkv fp8 GEMM reads this exact normed ``h``; hand it the
        # per-token quant the pre-norm kernel already produced so it skips its own.
        if valid_prefix is None:
            if h_fp8 is not None:
                register_activation_prequant(h, h_fp8, h_scale)
            try:
                h = self.attn(positions, h, None, **query_kwargs)
            finally:
                if h_fp8 is not None:
                    clear_activation_prequant()
        else:
            # Padded ranks still participate in MoE collectives, but never issue
            # attention/cache writes for rows that have no local request.
            if valid_prefix:
                h[:valid_prefix].copy_(
                    self.attn(positions[:valid_prefix], h[:valid_prefix], None)
                )
            h[valid_prefix:].zero_()
        reuse_ffn_quant = (
            getattr(self.ffn, "reuse_norm_quant", False) and ffn_rows is None
        )
        residual, ffn_post, ffn_comb, h, ffn_pre, h_quant, h_scale = self._prepare_ffn(
            h, residual, attn_post, attn_comb, attn_pre, reuse_ffn_quant
        )
        if defer_expert_sum and reuse_ffn_quant and valid_prefix is None:
            h = self.ffn((h_quant, h_scale, h), input_ids, defer_expert_sum=True)
        elif ffn_rows is None:
            h = self.ffn((h_quant, h_scale, h) if reuse_ffn_quant else h, input_ids)
        else:
            h = self._forward_tail_ffn(h, input_ids, ffn_rows)
        return h, residual, ffn_post, ffn_comb, ffn_pre

    def _prepare_attention(self, x, residual, post_mix, res_mix, pre_mix, valid_prefix):
        # Each post hands the pre that follows it the sum of squares of the
        # residual it just wrote, so the pre can stream instead of reducing it
        # again. sqrsum stays None wherever that chain is broken: the first
        # layer has no post, and engram rewrites the residual after one.
        sqrsum = None
        if residual is None:
            residual = x
        else:
            residual, sqrsum = mhc.hc_post_sqrsum(x, residual, post_mix, res_mix)

        if self.engram is not None and self.engram._rows is not None:
            if valid_prefix is None:
                residual, sqrsum = self.engram(
                    residual, self.engram._hash_ids, self.engram._token_mask
                )
            elif valid_prefix:
                mask = self.engram._token_mask
                prefix_residual, _ = self.engram(
                    residual[:valid_prefix],
                    self.engram._hash_ids[:valid_prefix],
                    mask[:valid_prefix] if mask is not None else None,
                )
                residual[:valid_prefix].copy_(prefix_residual)
                sqrsum = None
            else:
                sqrsum = None

        attn_post, attn_comb, h, attn_pre, h_fp8, h_scale = self._hc_pre_mixes(
            residual,
            "attn",
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            pre_mix,
            sqrsum,
            self.attn_norm,
            want_fp8=self.attn.fused_wqa_wkv.weight.dtype == torch.float8_e4m3fn,
        )
        return residual, attn_post, attn_comb, h, attn_pre, h_fp8, h_scale

    def _prepare_ffn(
        self, h, residual, attn_post, attn_comb, attn_pre, reuse_ffn_quant
    ):
        if self._fuse_attn_allreduce_post:
            residual, attn_sqrsum = mhc.allreduce_hc_post(
                h,
                residual,
                attn_post,
                attn_comb,
                group=get_tp_group().device_group,
            )
        else:
            residual, attn_sqrsum = mhc.hc_post_sqrsum(
                h, residual, attn_post, attn_comb
            )

        mixes = self._hc_pre_mixes(
            residual,
            "ffn",
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            attn_pre,
            attn_sqrsum,
            self.ffn_norm,
            want_int8=reuse_ffn_quant,
        )
        return (residual, *mixes)
