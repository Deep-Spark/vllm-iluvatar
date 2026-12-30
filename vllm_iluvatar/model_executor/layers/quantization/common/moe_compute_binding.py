# SPDX-License-Identifier: Apache-2.0
"""The lifecycle every converted routed-expert source shares after loading.

Backend selection, compute binding, communication adapters and ``apply`` do not
depend on the checkpoint format: once a Method has produced ``MoEWeights`` in
the selected backend's contract, everything downstream is identical. The source
formats differ only in how they reach that point, so they carry this mixin and
implement ``create_weights`` / ``process_weights_after_loading`` themselves.

``compute_source`` names the source in selection errors.
"""

from dataclasses import replace

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoEActivationFormat,
    FusedMoEMethodBase,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.config import mxfp4_w4a8_moe_quant_config

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.model_executor.layers.fused_moe import local_expert_range
from vllm_iluvatar.model_executor.layers.fused_moe.activation import swiglustep_limit
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    ROUTED_PACKED_TAG as ROUTED_PACKED_TAG,
)

logger = init_logger(__name__)

_IXMM_FP4_GROUP = 256


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def pad_ixmm_fp4fp8_config(config):
    """Pad ix30 FP4 runtime dims without widening N more than the converter needs.

    ``nvfp4_to_fp4fp8`` and BF16 ``preprocess_weight_for_ixmm`` need N and K on
    256. Gate/up halves share the intermediate width, so N alignment is
    ``intermediate % 128 == 0``. W2 K is padded independently to 256: MiniMax
    TP8 stays at logical intermediate 384 / w13 N 768 and only pads w2 K to
    512. Hidden stays logical; GEMM K/N use the 256-aligned runtime widths.
    """
    hidden = _align_up(config.hidden, _IXMM_FP4_GROUP)
    half = _align_up(config.intermediate, _IXMM_FP4_GROUP // 2)
    w2_k = _align_up(half, _IXMM_FP4_GROUP)
    return replace(
        config,
        intermediate=half,
        w13_k_padded=None if hidden == config.hidden else hidden,
        w2_n_padded=None if hidden == config.hidden else hidden,
        w2_k_padded=None if w2_k == half else w2_k,
    )


def pad_ixmm_fp4fp8_k_config(config):
    """MXFP4 ix30 only needs K on 256; keep the logical N / intermediate."""
    w2_k = _align_up(config.intermediate, _IXMM_FP4_GROUP)
    return replace(
        config,
        w2_k_padded=None if w2_k == config.intermediate else w2_k,
    )


def pad_ixmm_mxfp4fp8_k_config(config, alignment=64):
    """``ixmm_mxfp4fp8`` GEMM needs K on ``alignment``; keep logical N / intermediate."""
    w2_k = _align_up(config.intermediate, alignment)
    return replace(
        config,
        w2_k_padded=None if w2_k == config.intermediate else w2_k,
    )


def shrink_ll_max_tokens_to_decode(prepare_finalize):
    """Size the batched expert layout for decode instead of prefill.

    The community all2all factory builds DeepEP LL with
    ``moe_config.max_num_tokens`` -- the prefill bound
    (``max_num_batched_tokens``). When LL only carries decode (a
    ``VLLM_ILU_DECODE_EP_BACKEND`` override on top of a non-LL configured
    backend) the real bound is the uniform decode batch, which is also what the
    NVSHMEM buffer in ``ilu_fused_moe_ep`` is built for. The batched layout
    holds ``max_tokens_per_rank * num_dispatchers`` rows per expert, so keeping
    the prefill bound costs GiBs of workspace and output per captured graph.
    """
    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
        _DECODE_EP_BACKEND,
        _decode_ll_max_tokens_per_rank,
    )

    if _DECODE_EP_BACKEND != "deepep_low_latency":
        return

    current = getattr(prepare_finalize, "max_tokens_per_rank", None)
    decode_max = _decode_ll_max_tokens_per_rank()
    if current is None or decode_max >= current:
        return

    prepare_finalize.max_tokens_per_rank = decode_max
    logger.info_once(
        "Sized DeepEP LL batched experts for decode: max_tokens_per_rank "
        "%d -> %d, matching the NVSHMEM dispatch buffer.",
        current,
        decode_max,
    )


def get_ilu_output_scale(layer):
    """The runner-side output scale, ``1.0`` unless a kernel opted in.

    ``IluMoERunner`` writes ``_ilu_output_scale`` from the runner's
    ``routed_scaling_factor`` (pinned to ``1.0`` unless
    ``apply_routed_scale_to_output`` is set). Do **not** use
    ``layer.routed_scaling_factor``; the router already folded that into
    ``topk_weights``.
    """
    return getattr(layer, "_ilu_output_scale", 1.0)


def decode_skip_sort(layer) -> bool:
    """Whether this step may route without sorting experts by token count.

    Opt-in per model (DeepSeek-V4.1 sets ``_ilu_v41_skip_sort_supported`` on
    its routed experts) and per deployment, and only for a step that carries
    no prefill: the sort exists to schedule heavy experts first, which is
    worth its kernel only once the GEMMs are large. The backend applies its
    own row bound on top; this answers the question the layer owns.
    """
    from vllm_iluvatar import envs

    if not (
        getattr(layer, "_ilu_v41_skip_sort_supported", False)
        and envs.VLLM_ILU_V41_MOE_SKIP_SORT
    ):
        return False
    from vllm.forward_context import get_forward_context

    ctx = get_forward_context()
    if ctx.dp_metadata is not None:
        return ctx.dp_metadata.all_ranks_decode_only
    metadata = ctx.attn_metadata
    if not isinstance(metadata, dict) or not metadata:
        return False
    return all(
        getattr(value, "num_prefill_tokens", None) == 0
        and getattr(value, "num_decode_tokens", 0) > 0
        for value in metadata.values()
    )


def pad_online_w4a8_config(config, unpadded, selection):
    """Compute the selected W4A8 runtime layout for a streaming checkpoint."""
    if selection.name == "ixmm_w4a8":
        from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 import (
            IxMMW4A8Backend,
        )

        return IxMMW4A8Backend.padded_config(config)
    if selection.name != "ixinfer_w4a8":
        return config

    from dataclasses import replace

    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.layout import (
        compute_w4a8_moe_layout,
    )

    logical_width = config.intermediate if unpadded is None else unpadded
    layout = selection.layout
    # Online IxInfer W4A8 uses per-channel scales (group_size=-1), whose
    # kernels accept K >= 64 (NN) and K >= 128 (TN) without padding up to 256.
    w13, w2 = compute_w4a8_moe_layout(
        layout, config.hidden, logical_width, group_size=-1
    )
    if layout == "TN":
        # Pad the two gate/up halves equally when the fused N needs alignment.
        return replace(
            config,
            intermediate=w13.pad_n // 2,
            w2_k_padded=w2.pad_k,
            w13_k_padded=w13.pad_k,
            w2_n_padded=w2.pad_n,
        )

    # Keep W13 N aligned to 128 (each half to 64) without inflating W13 beyond
    # W13's own alignment if W2 K ever differs.
    runtime_intermediate = w13.pad_n // 2
    return replace(
        config,
        intermediate=runtime_intermediate,
        w2_k_padded=w2.pad_k if w2.pad_k != runtime_intermediate else None,
        w13_k_padded=w13.pad_k,
        w2_n_padded=w2.pad_n,
    )


def _positive_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def resolve_ep_expert_counts(
    layer,
    local_num_experts: int,
    moe_config=None,
) -> tuple[int, int, bool]:
    """Return ``(global_num_experts, ep_size, has_ep)`` consistently across EP ranks."""
    cfg = getattr(layer, "moe_config", None) or moe_config
    ep_size = _positive_int(getattr(cfg, "ep_size", None))
    if ep_size is None:
        ep_size = _positive_int(getattr(moe_config, "ep_size", None))
    effective_ep_size = ep_size if ep_size is not None else 1

    expert_map = getattr(layer, "expert_map", None)
    has_ep = effective_ep_size > 1 or expert_map is not None

    global_num_experts = _positive_int(getattr(layer, "global_num_experts", None))
    if global_num_experts is None and expert_map is not None:
        global_num_experts = int(expert_map.numel())
    if global_num_experts is None:
        global_num_experts = _positive_int(getattr(cfg, "num_experts", None))
    if global_num_experts is None:
        global_num_experts = _positive_int(getattr(moe_config, "num_experts", None))
    if global_num_experts is None:
        global_num_experts = local_num_experts * effective_ep_size

    return global_num_experts, effective_ep_size, has_ep


def validate_non_empty_ep_shards(
    global_num_experts: int,
    ep_size: int,
    local_num_experts: int,
    *,
    context: str,
) -> None:
    """Reject EP topologies that leave any rank with zero local experts.

    IxFormer's ``moe_compute_token_index_ep`` (``moe.cpp:864``) rejects empty
    ``[start, end)`` ranges, and weight repacking fails on 0-expert tensors.
    Fail consistently across all EP ranks before allocating weights.
    """
    if local_num_experts <= 0 or global_num_experts < ep_size:
        raise ValueError(
            f"{context} EP requires at least 1 expert per EP rank "
            f"(got global_num_experts={global_num_experts}, "
            f"ep_size={ep_size}, local_num_experts={local_num_experts})."
        )


def validate_contiguous_expert_map(
    backend,
    layer,
    local_num_experts: int,
    moe_config=None,
) -> None:
    """Reject non-contiguous or empty EP shards for range-routed compute backends.

    Backends with ``requires_contiguous_experts=False`` (such as IxMM FP4FP8)
    consume ``expert_map`` directly and remain unrestricted.
    """
    if not backend.requires_contiguous_experts:
        return
    expert_map = getattr(layer, "expert_map", None)
    if expert_map is None:
        return
    placement = getattr(layer, "expert_placement_strategy", "linear")
    if placement != "linear":
        raise ValueError(
            f"W4A8 compute requires contiguous linear expert placement, "
            f"got {placement!r}"
        )
    global_num_experts, effective_ep_size, has_ep = resolve_ep_expert_counts(
        layer, local_num_experts, moe_config
    )
    if has_ep:
        validate_non_empty_ep_shards(
            global_num_experts,
            effective_ep_size,
            local_num_experts,
            context="W4A8 compute",
        )
    cfg = getattr(layer, "moe_config", None) or moe_config
    ep_rank = getattr(cfg, "ep_rank", None)
    if not (isinstance(ep_rank, int) and not isinstance(ep_rank, bool)):
        ep_rank = getattr(moe_config, "ep_rank", 0)
    ep_size = _positive_int(getattr(cfg, "ep_size", None))
    if ep_size is None:
        ep_size = _positive_int(getattr(moe_config, "ep_size", None))
    start, end = local_expert_range(
        int(expert_map.numel()),
        local_num_experts,
        ep_rank,
        ep_size,
    )
    if end - start != local_num_experts:
        raise ValueError("W4A8 compute requires contiguous expert placement")
    expected = torch.full_like(expert_map, -1)
    expected[start:end] = torch.arange(
        local_num_experts, device=expected.device, dtype=expected.dtype
    )
    if not torch.equal(expert_map, expected):
        raise ValueError("W4A8 compute requires contiguous expert placement")


def validate_w4a8_tn_min_experts(
    selection,
    layer,
    local_num_experts: int,
    moe_config=None,
) -> None:
    """Reject W4A8 TN when any EP rank would hold fewer than 2 experts.

    IxFormer's ``moe_w4a8_group_gemm`` enforces ``format == 0`` (NN) whenever
    ``weights.size(0) == 1``. Evaluate the group-wide minimum across all EP
    ranks so every rank makes the same decision before allocating weights.
    """
    if selection is None or selection.layout != "TN":
        return
    global_num_experts, effective_ep_size, has_ep = resolve_ep_expert_counts(
        layer, local_num_experts, moe_config
    )
    if not has_ep:
        return
    validate_non_empty_ep_shards(
        global_num_experts,
        effective_ep_size,
        local_num_experts,
        context=f"W4A8 TN layout ({selection.name})",
    )
    if local_num_experts < 2 or global_num_experts < 2 * effective_ep_size:
        raise ValueError(
            f"W4A8 TN layout ({selection.name}) requires at least 2 experts "
            f"per EP rank (got global_num_experts={global_num_experts}, "
            f"ep_size={effective_ep_size}, "
            f"local_num_experts={local_num_experts}); use an NN layout instead."
        )


class MoEComputeBindingMixin:
    """Select a backend, bind the converted weights, run them."""

    compute_source = "routed experts"

    @property
    def is_monolithic(self):
        return False

    @property
    def supports_eplb(self):
        return False

    @property
    def supports_packed_int8_prefill(self) -> bool:
        if self._compute is None or not self._compute.supports_packed_int8_prefill:
            return False
        # Use the group-wide expert count for the TN single-expert limit so
        # every EP rank makes the same collective decision.
        return (
            self._compute.selection.layout == "NN"
            or self.moe.num_experts >= 2 * self.moe.ep_size
        )

    @property
    def supports_packed_int8_decode(self) -> bool:
        return self._compute is not None and bool(
            getattr(self._compute, "supports_packed_int8_decode", False)
        )

    def can_use_packed_int8_decode(
        self, layer: torch.nn.Module, hidden_size: int
    ) -> bool:
        """Layer-level eligibility check for ``IluMoERunner`` packed INT8 decode."""
        return self.supports_packed_int8_decode and self._compute.hidden == hidden_size

    @property
    def supports_prequantized_input(self) -> bool:
        if self._compute is None or not self._compute.supports_prequantized_int8:
            return False
        return (
            self._compute.selection.layout == "NN"
            or self.moe.num_experts >= 2 * self.moe.ep_size
        )

    @property
    def supports_packed_int8_input(self) -> bool:
        return self.supports_prequantized_input

    def _select_compute(self):
        if self.selection is None:
            from vllm_iluvatar.config.ilu_compute import (
                moe_compute_options,
                select_four_bit_expert_compute,
                validate_moe_quant_method,
            )
            from vllm_iluvatar.ilu_util.arch import cuda_arch
            from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
                get_moe_backend,
            )

            options = moe_compute_options(source=self.compute_source)
            device_arch = cuda_arch()
            selection = select_four_bit_expert_compute(
                device_arch,
                options.get("mode", "auto"),
                source=self.compute_source,
            )
            quant_method = options.get("quant_method", "legacy")
            weight_spec = get_moe_backend(selection).weight_specs[selection.layout]
            validate_moe_quant_method(
                self.compute_source,
                weight_spec.format_id,
                quant_method,
                arch=device_arch if self.compute_source != "MXFP4" else None,
            )
            self.selection = selection
            self.quant_method = quant_method
        return self.selection

    def padded_compute_config(self, config, unpadded):
        """Pad runtime dims for the selected backend.

        W4A8 uses ``pad_online_w4a8_config``. Other backends use
        ``backend.padded_config``. MXFP4 ix30 overrides the latter because
        ``mxfp4_to_fp4fp8`` only needs K on 256.
        """
        selection = self._select_compute()
        if selection.name in ("ixinfer_w4a8", "ixmm_w4a8"):
            return pad_online_w4a8_config(config, unpadded, selection)
        from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
            get_moe_backend,
        )

        return get_moe_backend(selection).padded_config(config)

    def _compute_config(self, layer):
        from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
            MoEComputeConfig,
        )

        activation = getattr(layer.activation, "value", layer.activation)
        limit = getattr(layer, "swiglu_limit", None)
        if activation == "swiglustep":
            limit = swiglustep_limit(limit)
        return MoEComputeConfig(
            hidden=layer.moe_config.hidden_dim,
            intermediate=layer.moe_config.intermediate_size_per_partition,
            local_num_experts=layer.local_num_experts,
            global_num_experts=layer.global_num_experts,
            ep_rank=layer.moe_config.ep_rank,
            ep_size=getattr(layer.moe_config, "ep_size", None),
            activation=activation,
            limit=limit,
            output_scale=float(get_ilu_output_scale(layer)),
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            alpha=getattr(layer, "swiglu_alpha", None),
            beta=getattr(layer, "swiglu_beta", None),
            quantize_before_expand=getattr(layer, "ilu_quantize_before_expand", False),
        )

    def _bind_compute(self, layer, weights=None):
        from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
            MoEWeights,
            make_moe_compute,
        )

        if self._compute is not None:
            raise RuntimeError(f"{self.compute_source} compute has already been bound")
        compute = make_moe_compute(self._compute_config(layer), self._select_compute())
        if weights is None:
            weights = MoEWeights.from_layer(layer, compute.weight_spec)
        compute.validate_weights(weights)
        prepare_weights = getattr(compute, "prepare_runtime_weights", None)
        if prepare_weights is not None:
            weights = prepare_weights(layer, weights)
        self._runtime_weights, self._compute = weights, compute
        layer._ilu_mxfp4_ixmm = self.selection.name == "ixmm_fp4fp8"

    @property
    def supports_decode_packed_int8_routed_dispatch(self) -> bool:
        return (
            self._compute is not None
            and self._compute.name == "ixmm_w4a8"
            and self._compute.selection.arch == "ivcore30"
            and self._compute.config.w13_k == self._compute.hidden
        )

    def maybe_make_prepare_finalize(self, routing_tables=None):
        return FusedMoEMethodBase.maybe_make_prepare_finalize(self, routing_tables)

    def get_fused_moe_quant_config(self, layer):
        if self._select_compute().name in ("ixmm_fp4fp8", "ixmm_mxfp4fp8"):
            return mxfp4_w4a8_moe_quant_config(
                w1_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
                gemm1_clamp_limit=self._compute_config(layer).limit,
            )
        return FusedMoEQuantConfig.make(
            torch.int8,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            per_act_token_quant=True,
            weight_dtype="int4",
        )

    def select_gemm_impl(self, prepare_finalize, layer):
        from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_experts import (
            bind_compute_experts,
        )

        if self._compute is None:
            raise RuntimeError(
                f"{self.compute_source} weights must be finalized before "
                "binding communication"
            )
        compute, weights = self._compute, self._runtime_weights
        if (
            prepare_finalize.activation_format
            == FusedMoEActivationFormat.BatchedExperts
        ):
            shrink_ll_max_tokens_to_decode(prepare_finalize)
            if (
                compute.selection.arch == "ivcore11"
                and weights.spec.format_id == "ixmm_w4a8_nn"
            ):
                # MR's IxMM NN backend only consumes Standard activations.
                # NVSM produces expert-major activations. The IxInfer v2 batched
                # adapter uses the same packed codes with a different scale unit.
                from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
                    MoEComputeSelection,
                    MoEWeights,
                    make_moe_compute,
                )

                compute = make_moe_compute(
                    compute.config,
                    MoEComputeSelection("ixinfer_w4a8", "NN", "ivcore11"),
                )
                # All batched bindings must see scale updates at the same addresses.
                converted = getattr(layer, "_ilu_ixmm_ll_nvsm_weights", None)
                divisor = compute.weight_spec.code_multiplier
                weights = MoEWeights(
                    compute.weight_spec,
                    weights.w13_weight,
                    torch.div(
                        weights.w13_weight_scale,
                        divisor,
                        out=converted.w13_weight_scale
                        if converted is not None
                        else None,
                    ),
                    weights.w2_weight,
                    torch.div(
                        weights.w2_weight_scale,
                        divisor,
                        out=converted.w2_weight_scale
                        if converted is not None
                        else None,
                    ),
                )
                compute.validate_weights(weights)
                layer._ilu_ixmm_ll_nvsm_weights = weights
        return bind_compute_experts(
            compute,
            weights,
            self.moe,
            self.moe_quant_config,
            prepare_finalize,
            layer,
        )

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
        if self._compute is None:
            raise RuntimeError(f"{self.compute_source} weights have not been finalized")
        compute_kwargs = {}
        if isinstance(x, tuple) and (
            len(x) not in (3, 4) or not isinstance(x[0], torch.Tensor)
        ):
            raise ValueError(
                "Prequantized input must be (tensor, scale, output_dtype[, tag])"
            )
        output_dtype = x.dtype if isinstance(x, torch.Tensor) else x[2]
        routed_packed_tag = x[3] if isinstance(x, tuple) and len(x) == 4 else None
        if isinstance(x, tuple):
            q, scale = x[0], x[1]
            packed = type(scale) is int
            packed_int8_routed = (
                packed
                and q.dtype == torch.int8
                and (
                    self._compute.supports_packed_int8_prefill
                    or getattr(self._compute, "supports_packed_int8_decode", False)
                )
            )
            valid_dtype = (
                packed_int8_routed
                or (
                    q.dtype == torch.float8_e4m3fn
                    and self._compute.supports_prequantized_fp8
                )
                or (q.dtype == torch.int8 and self._compute.supports_prequantized_int8)
            )
            if (
                not valid_dtype
                or q.ndim != 2
                or output_dtype not in (torch.float16, torch.bfloat16)
            ):
                raise ValueError(
                    "Selected compute cannot consume this prequantized input"
                )
            if packed:
                if (
                    scale != self._compute.hidden
                    or q.shape[1] < scale + 4
                    or not q.is_contiguous()
                    or (packed_int8_routed and q.shape[1] % 16 != 0)
                ):
                    raise ValueError("Invalid inline activation scale")
            elif (
                q.shape[1] != self._compute.hidden
                or scale.dtype != torch.float32
                or scale.device != q.device
                or scale.numel() != q.shape[0]
            ):
                raise ValueError("Prequantized input requires one FP32 scale per token")
            else:
                scale = scale.reshape(-1)
            x = q
            compute_kwargs["quantized_input"] = (
                (q, scale, routed_packed_tag)
                if routed_packed_tag is not None
                else (q, scale)
            )
            compute_kwargs["output"] = torch.empty(
                (q.shape[0], self._compute.hidden), device=q.device, dtype=output_dtype
            )
        elif (
            self.compute_source == "MXFP4"
            and layer.expert_map is None
            and self._compute.supports_prequantized_fp8
            and ilu_envs.VLLM_ILU_MXFP4_MOE_PREQUANT
        ):
            from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
                _lookup_activation_prequant,
            )

            compute_kwargs["quantized_input"] = _lookup_activation_prequant(x)
        residual = shared_experts_input
        if residual is not None and residual.shape[0] != x.shape[0]:
            residual = None
        # Preserve the measured Step5 W13 tile choice without selecting a
        # different weight format, quantization lifecycle or compute backend.
        mode = (
            1
            if getattr(layer, "_ilu_step5_native_activation", False)
            and ilu_envs.VLLM_ILU_STEP5_FP4_SMALL_TILES
            and topk_ids.shape[1] == 8
            and 16 < topk_ids.shape[0] <= 64
            else None
        )
        workspace = self._compute.workspace_spec(
            topk_ids.numel(), output_dtype, skip_sort=decode_skip_sort(layer)
        ).allocate(x.device)
        return self._compute.run_standard(
            x,
            self._runtime_weights,
            topk_weights,
            topk_ids,
            layer.expert_map,
            workspace=workspace,
            residual=residual,
            w13_gemm_mode=mode,
            **compute_kwargs,
        )
