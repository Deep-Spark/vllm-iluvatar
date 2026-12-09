# SPDX-License-Identifier: Apache-2.0

# EP implementation notes:
# 1. Simplified MoE EP flow: enabled by this file by default, centered on
#    Dispatch -> MoE -> Combine.
# 2. DeepEP backend flows:
#    2.1. HT: enabled by all2all_backend=deepep_high_throughput and uses
#         Scatter -> Dispatch -> MoE -> Combine -> All Gather.
#    2.2. LL: enabled by all2all_backend=deepep_low_latency, or by decode
#         override below, and uses the same flow.
#         Scatter -> Dispatch -> MoE -> Combine -> All Gather.
#    2.3. VLLM_ILU_DEEPEP_USE_SCATTER applies to both HT and LL. It defaults to
#         enabled and uses TP scatter before Dispatch to avoid redundant
#         Dispatch communication when TP is enabled. Set it to 0 to disable.
#    2.4. VLLM_ILU_LL_FUSED_AG_AR is LL-only. It defaults to enabled, but only
#         takes effect with VLLM_ILU_DISABLE_DEEPEP=1; set it to 0 to disable
#         fused AG/AR.
# 3. Decode EP override: disabled by default. Set
#    VLLM_ILU_DECODE_EP_BACKEND to deepep_low_latency to use LL for decode
#    while prefill keeps the
#    configured all2all_backend.
# 4. Decode override safety: always gated by all-DP-ranks decode-only metadata,
#    and does not have a separate switch. This keeps DP ranks on the same
#    collective communication path.


from contextlib import nullcontext
from types import MethodType

import ixformer.distributed as ixfd
import torch
from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import (
    get_dp_group,
    get_ep_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger

from vllm_iluvatar.envs import moe_decode_impl
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_moe_padding import (
    _gathered_router_padding,
)
from vllm_iluvatar.model_executor.layers.fused_moe.prepare_finalize.ilu_deepep_ll import (
    VLLM_ILU_DEEPEP_USE_SCATTER,
    VLLM_ILU_LL_FUSED_AG_AR,
    nvsm_dispatch_quant_kwargs,
)

logger = init_logger("vllm." + __name__)

_DS4_DECODE_EP_BACKEND = envs.VLLM_ILU_DECODE_EP_BACKEND
_USE_FUSED_MOE = envs.VLLM_ILU_MOE_EP_LL_MOE_ALGO == "FUSED"
_MAX_NUM_SEQS: int | None = None


def set_max_num_seqs(max_num_seqs: int) -> None:
    """Cache the Hybrid-EP decode token budget for when VllmConfig is absent.

    Callers that care about speculative decode should pass
    ``_decode_max_tokens_per_rank_from_config(vllm_config)`` (already includes
    ``max_num_seqs * (1 + num_speculative_tokens)``), not the bare scheduler
    ``max_num_seqs``. CUDA graph capture may clear the thread-local config.
    """
    global _MAX_NUM_SEQS
    if max_num_seqs <= 0:
        raise ValueError("max_num_seqs must be positive")
    _MAX_NUM_SEQS = max_num_seqs


def _decode_max_tokens_per_rank_from_config(vllm_config) -> int:
    # Uniform decode query length is (1 + num_speculative_tokens). With MTP
    # enabled, each seq can contribute multiple tokens per decode step.
    max_num_seqs = vllm_config.scheduler_config.max_num_seqs
    num_spec_tokens = 0
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is not None:
        num_spec_tokens = int(
            getattr(speculative_config, "num_speculative_tokens", 0) or 0
        )
    return max_num_seqs * (1 + num_spec_tokens)


def _get_max_num_seqs() -> int:
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is not None:
        return _decode_max_tokens_per_rank_from_config(vllm_config)
    if _MAX_NUM_SEQS is not None:
        return _MAX_NUM_SEQS
    raise RuntimeError(
        "max_num_seqs is unavailable; call set_max_num_seqs() during "
        "model initialization"
    )


def _nvsm_ll_max_tokens_per_rank() -> int:
    """Token capacity compiled into the Hybrid NVSM LL communicator.

    Matches the buffer sized in ``nvsm_init_ep_comm``. Must stay in sync with
    ``DeepEPLLPrepareAndFinalize.max_tokens_per_rank`` — using
    ``moe_config.max_num_tokens`` (often max_num_batched_tokens) here made the
    modular-kernel metadata disagree with the JIT EPConfig and garbled
    DSpark multi-token decode.
    """
    max_tokens_per_rank = _get_max_num_seqs()
    tp_size = get_tensor_model_parallel_world_size()
    if tp_size > 1 and (VLLM_ILU_LL_FUSED_AG_AR or VLLM_ILU_DEEPEP_USE_SCATTER):
        max_tokens_per_rank = (max_tokens_per_rank + tp_size - 1) // tp_size
    return max_tokens_per_rank


class IluFusedMoEEP:
    # Shared DeepEP LL manager; NVSM communicators are keyed by MoE shape so
    # target (e.g. 384/topk6) and DSpark draft (128/topk3) do not collide.
    _dp_ep_ll_all2all_manager = None
    _dp_ep_ll_handles: dict = {}

    def init_ep(self):
        if self._should_preinit_dp_ep_ll_handle():
            runner = self.experts
            # moe_quant_config is None during model construction because it needs
            # post-processed weight scales. Defer NVSM initialization until after
            # weight processing, but before CUDA graph capture; patch only once.
            if getattr(runner, "_ilu_nvsm_init_patched", False):
                return

            quant_method = runner._quant_method
            original_process = quant_method.process_weights_after_loading

            def process_weights_and_nvsm(method_self, layer):
                original_process(layer)
                runner.routed_experts._ensure_moe_quant_config_init()
                self._get_forward_dp_ep_ll_all2all()
                logger.info_once(
                    "Initialized Hybrid EP low-latency decode backend "
                    "(configured_backend=%s, decode_override=%s).",
                    runner.moe_config.moe_parallel_config.all2all_backend,
                    _DS4_DECODE_EP_BACKEND,
                )

            quant_method.process_weights_after_loading = MethodType(
                process_weights_and_nvsm,
                quant_method,
            )
            runner._ilu_nvsm_init_patched = True

    def _should_use_forward_dp_ep(self) -> bool:
        moe_parallel_config = self.experts.moe_config.moe_parallel_config
        all2all_backend = moe_parallel_config.all2all_backend
        return (
            moe_parallel_config.dp_size > 1
            and moe_parallel_config.use_ep
            and all2all_backend
            in (
                "naive",
                "allgather_reducescatter",
                "ag-rs",
                "ag_rs",
                "deepep_low_latency",
                "deepep_high_throughput",
            )
            and (
                all2all_backend in ("deepep_low_latency", "deepep_high_throughput")
                or _DS4_DECODE_EP_BACKEND == "deepep_low_latency"
                or not self.experts._quant_method.supports_internal_mk
            )
            and not self.experts._quant_method.is_monolithic
        )

    def _is_all_ranks_decode_only(self) -> bool:
        ctx = get_forward_context()
        return bool(
            ctx.dp_metadata is not None and ctx.dp_metadata.all_ranks_decode_only
        )

    def _should_preinit_dp_ep_ll_handle(self) -> bool:
        configured_backend = self.experts.moe_config.moe_parallel_config.all2all_backend
        return (
            _DS4_DECODE_EP_BACKEND == "deepep_low_latency"
            and configured_backend != "deepep_low_latency"
            and self._should_use_forward_dp_ep()
        )

    def _nvsm_dispatch_quant_kwargs(self) -> dict[str, object]:
        quant_method = self.experts._quant_method
        base_quant_method = getattr(quant_method, "old_quant_method", quant_method)
        quant_config = base_quant_method.moe_quant_config
        if quant_config is not None:
            return nvsm_dispatch_quant_kwargs(quant_config)
        return {
            "use_int8": bool(envs.VLLM_ILU_DEEPEP_USE_INT8),
            "use_fp8": False,
        }

    def _dp_ep_ll_handle_key(
        self,
        all_to_all_args: dict,
        max_tokens_per_rank: int,
        topk: int,
        dispatch_quant_kwargs: dict[str, object],
        decode_options: dict[str, object] | None = None,
    ) -> tuple:
        quant_items = tuple(sorted(dispatch_quant_kwargs.items(), key=lambda kv: kv[0]))
        return (
            all_to_all_args["num_global_experts"],
            topk,
            all_to_all_args["token_hidden_size"],
            all_to_all_args["num_ep_ranks"],
            all_to_all_args["max_num_tokens_per_dp_rank"],
            max_tokens_per_rank,
            quant_items,
            tuple(sorted((decode_options or {}).items())),
        )

    def _get_forward_dp_ep_ll_all2all(self):
        from vllm_iluvatar.distributed.device_communicators.all2all import (
            DISABLE_DEEPEP,
            BufferWrapper,
            DeepEPLLAll2AllManager,
        )

        ep_comm = get_ep_group().device_communicator
        assert ep_comm is not None

        if IluFusedMoEEP._dp_ep_ll_all2all_manager is None:
            IluFusedMoEEP._dp_ep_ll_all2all_manager = DeepEPLLAll2AllManager(
                ep_comm.cpu_group,
                getattr(ep_comm, "tcp_store_group", None),
            )
        ll_manager = IluFusedMoEEP._dp_ep_ll_all2all_manager

        moe_config = self.experts.moe_config
        routed_experts = self.experts.routed_experts
        if (
            moe_config.ep_size == 24
            and DISABLE_DEEPEP
            and routed_experts.expert_placement_strategy != "linear"
        ):
            raise ValueError("TP2 EP24 NVSM requires linear expert placement")

        max_tokens_per_rank = _nvsm_ll_max_tokens_per_rank()
        # Size the BufferWrapper cache key by the NVSM token budget, not
        # moe_config.max_num_tokens (prefill-scale), so handle.buffer matches
        # the compiled EPConfig.
        all_to_all_args = dict(
            max_num_tokens_per_dp_rank=max_tokens_per_rank,
            token_hidden_size=moe_config.hidden_dim,
            num_ep_ranks=ll_manager.world_size,
            num_global_experts=moe_config.num_experts,
            num_local_experts=moe_config.num_local_experts,
        )

        dispatch_quant_kwargs = self._nvsm_dispatch_quant_kwargs()
        decode_options = {}
        requested = moe_decode_impl()
        if (
            requested != "legacy" and moe_config.num_experts == 384
            and getattr(routed_experts, "_ixmm_fused_weights", None) is not None
        ):
            if DISABLE_DEEPEP:
                from ixformer.distributed import nvsm_ep

                if hasattr(nvsm_ep, "nvsm_comm_is_routed"):
                    dispatch_quant_kwargs["unique_topk"] = True
                    decode_options["decode_impl"] = requested
                else:
                    logger.warning_once("MoE decode %s fell back to legacy: ixformer NVSM protocol unavailable", requested)
            else:
                logger.warning_once("MoE decode %s fell back to legacy: configured backend is DeepEP", requested)
        cache_key = self._dp_ep_ll_handle_key(
            all_to_all_args,
            max_tokens_per_rank,
            moe_config.experts_per_token,
            dispatch_quant_kwargs,
            decode_options,
        )
        handle = IluFusedMoEEP._dp_ep_ll_handles.get(cache_key)
        if handle is None:
            handle = ll_manager.get_handle(all_to_all_args)
            if decode_options:
                # The manager's BufferWrapper key predates the native protocol.
                # Keep buffers for different protocols separate.
                handle = BufferWrapper(group=handle.group)
            IluFusedMoEEP._dp_ep_ll_handles[cache_key] = handle

        if hasattr(handle, "buffer") and handle.buffer is None:
            from ixformer.distributed import nvsm_ep

            tp_size = get_tensor_model_parallel_world_size()
            handle.buffer = nvsm_ep.nvsm_init_ep_comm(
                max_num_tokens=max_tokens_per_rank,
                hidden_size=moe_config.hidden_dim,
                num_experts=moe_config.num_experts,
                topk=moe_config.experts_per_token,
                dtype=torch.bfloat16,
                group=handle.group,
                tp_size=tp_size,
                **dispatch_quant_kwargs,
                **decode_options,
            )
        return ll_manager, handle

    def _get_forward_dp_ep_ll_moe_kernel(self):
        runner = self.experts
        quant_method = runner._quant_method
        configured_backend = runner.moe_config.moe_parallel_config.all2all_backend
        if configured_backend == "deepep_low_latency":
            return quant_method.moe_kernel

        cached_kernel = getattr(self, "_dp_ep_ll_moe_kernel", None)
        if cached_kernel is not None:
            return cached_kernel

        from vllm.model_executor.layers.fused_moe.modular_kernel import (
            FusedMoEKernel,
        )

        from vllm_iluvatar.model_executor.layers.fused_moe.prepare_finalize.ilu_deepep_ll import (  # noqa: E501
            DeepEPLLPrepareAndFinalize,
        )

        base_quant_method = getattr(quant_method, "old_quant_method", quant_method)
        global_to_physical = physical_to_global = local_expert_global_ids = None
        routing_tables = runner._expert_routing_tables()
        if routing_tables is not None:
            (
                global_to_physical,
                physical_to_global,
                local_expert_global_ids,
            ) = routing_tables

        ll_manager, handle = self._get_forward_dp_ep_ll_all2all()
        max_tokens_per_rank = _nvsm_ll_max_tokens_per_rank()

        use_fp8_dispatch = bool(self._nvsm_dispatch_quant_kwargs()["use_fp8"])
        prepare_finalize = DeepEPLLPrepareAndFinalize(
            handle,
            max_tokens_per_rank=max_tokens_per_rank,
            num_dispatchers=ll_manager.world_size,
            use_fp8_dispatch=use_fp8_dispatch,
            global_to_physical=global_to_physical,
            physical_to_global=physical_to_global,
            local_expert_global_ids=local_expert_global_ids,
        )
        cached_kernel = FusedMoEKernel(
            prepare_finalize,
            base_quant_method.select_gemm_impl(
                prepare_finalize,
                runner.routed_experts,
            ),
        )
        self._dp_ep_ll_moe_kernel = cached_kernel
        return cached_kernel

    def _flatten_input_ids_for_moe(
        self,
        input_ids: torch.Tensor | None,
        org_shape: torch.Size,
    ) -> torch.Tensor | None:
        if input_ids is None:
            return None
        if tuple(input_ids.shape) == tuple(org_shape[:-1]):
            return input_ids.reshape(-1)
        if input_ids.dim() == 1 and input_ids.shape[0] == org_shape[0]:
            view_shape = (org_shape[0],) + (1,) * (len(org_shape) - 2)
            return input_ids.view(view_shape).expand(org_shape[:-1]).reshape(-1)
        return input_ids.reshape(-1)

    def forward_dp_ep(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        shared_gate_up_input: tuple[torch.Tensor, torch.Tensor, torch.dtype]
        | None = None,
    ) -> torch.Tensor:
        all2all_backend = self.experts.moe_config.moe_parallel_config.all2all_backend
        all_ranks_decode_only = self._is_all_ranks_decode_only()

        if _DS4_DECODE_EP_BACKEND is not None and all_ranks_decode_only:
            if _DS4_DECODE_EP_BACKEND == "deepep_low_latency":
                return self.forward_dp_ep_deep_ep(
                    hidden_states,
                    input_ids,
                    shared_gate_up_input=shared_gate_up_input,
                )
            raise ValueError(
                f"Invalid VLLM_ILU_DECODE_EP_BACKEND: {_DS4_DECODE_EP_BACKEND!r}, "
                f"allowed value is 'deepep_low_latency'."
            )

        if all2all_backend == "deepep_low_latency":
            return self.forward_dp_ep_deep_ep(
                hidden_states,
                input_ids,
                shared_gate_up_input=shared_gate_up_input,
            )

        assert shared_gate_up_input is None
        if all2all_backend == "deepep_high_throughput":
            assert shared_gate_up_input is None
            return self.forward_dp_ep_deep_ep(
                hidden_states,
                input_ids,
                enable_fused_ag_ar=False,
                moe_kernel=self.experts._quant_method.moe_kernel,
            )

        if all2all_backend in (
            "naive",
            "allgather_reducescatter",
            "ag-rs",
            "ag_rs",
        ):
            assert shared_gate_up_input is None
            return self.forward_dp_ep_naive(hidden_states, input_ids)
        assert shared_gate_up_input is None
        return self.forward_dp_ep_modular(hidden_states, input_ids)

    def forward_dp_ep_modular(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        org_shape = hidden_states.shape
        # The runner owns the gate upstream, so ``router_logits`` is a
        # placeholder; the ``is_internal_router`` branch went away with it.
        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            router_logits=hidden_states,
            input_ids=input_ids,
        )
        return final_hidden_states.view(org_shape)

    def forward_dp_ep_deep_ep(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        enable_fused_ag_ar: bool = True,
        moe_kernel=None,
        # Optional dynamic-INT8 view of the normalized BF16 shared-expert
        # input. Only gate_up consumes this tuple; routing and dispatch keep
        # using ``hidden_states`` so their numerical and communication
        # contracts are unchanged.
        shared_gate_up_input: tuple[torch.Tensor, torch.Tensor, torch.dtype]
        | None = None,
    ) -> torch.Tensor:
        org_shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, org_shape[-1])
        input_ids = self._flatten_input_ids_for_moe(input_ids, org_shape)

        runner = self.experts
        moe_config = runner.moe_config
        if moe_config.pcp_size > 1:
            raise NotImplementedError(
                "IluDeepseekV4MoE.forward_dp_ep_deep_ep does not support PCP "
                f"(pcp_size={moe_config.pcp_size})."
            )
        quant_method = runner._quant_method
        if moe_kernel is None:
            moe_kernel = self._get_forward_dp_ep_ll_moe_kernel()
            if moe_kernel is None:
                raise NotImplementedError(
                    "IluDeepseekV4MoE.forward_dp_ep_deep_ep requires the "
                    "DeepEP LL-style modular kernel path. "
                    f"Got quant method {quant_method.__class__.__name__}."
                )
        shared_experts_input = hidden_states

        hidden_states, routed_shared_input = runner.apply_routed_input_transform(
            hidden_states
        )
        if routed_shared_input is not None:
            shared_experts_input = routed_shared_input

        hidden_dim = hidden_states.shape[-1]
        pre_xform_trunc_size = None
        post_xform_trunc_size = None
        if (
            not quant_method.skip_forward_padding
            and moe_config.hidden_dim != hidden_dim
        ):
            hidden_states = torch.nn.functional.pad(
                hidden_states,
                (0, moe_config.hidden_dim - hidden_dim),
                mode="constant",
                value=0.0,
            )
            post_xform_trunc_size = hidden_dim

        runner.routed_experts._ensure_moe_quant_config_init()

        if runner.gate is not None:
            router_logits, _ = runner.gate(hidden_states)
        else:
            router_logits, _ = self.gate(hidden_states)

        ctx = get_forward_context()
        sequence_parallel_ctx = (
            ctx.dp_metadata.sp_local_sizes(moe_config.sp_size)
            if ctx.dp_metadata
            else nullcontext()
        )

        with sequence_parallel_ctx:
            router_input_ids = input_ids if runner._ilu_router_reads_input_ids else None
            topk_indices_dtype = moe_kernel.prepare_finalize.topk_indices_dtype()
            prepare_finalize = moe_kernel.prepare_finalize
            is_routed = getattr(prepare_finalize, "uses_routed_protocol", lambda: False)
            if is_routed():
                from vllm_iluvatar._custom_ops import fused_topk_padding

                padding_context = fused_topk_padding()
            else:
                padding_context = nullcontext()
            with padding_context:
                topk_weights, topk_ids = runner.router.select_experts(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    topk_indices_dtype=topk_indices_dtype,
                    input_ids=router_input_ids,
                )

            final_hidden_states = self._forward_dp_ep_flatten(
                hidden_states=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts_input=shared_experts_input,
                shared_gate_up_input=shared_gate_up_input,
                pre_xform_trunc_size=pre_xform_trunc_size,
                enable_fused_ag_ar=enable_fused_ag_ar,
                moe_kernel=moe_kernel,
            )

        assert runner.routed_output_transform is None, (
            "not support routed_output_transform"
        )

        if post_xform_trunc_size is not None:
            final_hidden_states = final_hidden_states[..., :post_xform_trunc_size]

        return runner._maybe_add_zero_expert_output(final_hidden_states).view(org_shape)

    def forward_dp_ep_naive(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        org_shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, org_shape[-1])
        input_ids = self._flatten_input_ids_for_moe(input_ids, org_shape)

        runner = self.experts
        moe_config = runner.moe_config
        if moe_config.pcp_size > 1:
            raise NotImplementedError(
                "IluDeepseekV4MoE.forward_dp_ep does not support PCP "
                f"(pcp_size={moe_config.pcp_size})."
            )
        quant_method = runner._quant_method
        shared_experts = runner.shared_experts
        shared_experts_input = hidden_states
        hidden_states, routed_shared_input = runner.apply_routed_input_transform(
            hidden_states
        )
        if routed_shared_input is not None:
            shared_experts_input = routed_shared_input
        hidden_dim = hidden_states.shape[-1]
        pre_xform_trunc_size = None
        post_xform_trunc_size = None
        if (
            not quant_method.skip_forward_padding
            and moe_config.hidden_dim != hidden_dim
        ):
            hidden_states = torch.nn.functional.pad(
                hidden_states,
                (0, moe_config.hidden_dim - hidden_dim),
                mode="constant",
                value=0.0,
            )
            post_xform_trunc_size = hidden_dim
        runner.routed_experts._ensure_moe_quant_config_init()

        if shared_experts is not None:
            assert shared_experts_input is not None
            shared_experts.maybe_sync_shared_experts_stream(shared_experts_input)
        ctx = get_forward_context()
        sequence_parallel_ctx = (
            ctx.dp_metadata.sp_local_sizes(moe_config.sp_size)
            if ctx.dp_metadata
            else nullcontext()
        )

        with sequence_parallel_ctx:
            dp_metadata = ctx.dp_metadata
            assert dp_metadata is not None
            sizes = dp_metadata.get_chunk_sizes_across_dp_rank()
            assert sizes is not None
            dist_group = (
                get_ep_group() if moe_config.is_sequence_parallel else get_dp_group()
            )
            assert sizes[dist_group.rank_in_group] == hidden_states.shape[0]

            router_input_ids = input_ids if runner._ilu_router_reads_input_ids else None
            tensors_to_gather = [hidden_states]
            if router_input_ids is not None:
                tensors_to_gather.append(router_input_ids)

            gathered_tensors = dist_group.all_gatherv(
                tensors_to_gather,
                dim=0,
                sizes=sizes,
            )
            hidden_states = gathered_tensors[0]
            if router_input_ids is not None:
                router_input_ids = gathered_tensors[1]
            if runner.gate is not None:
                router_logits, _ = runner.gate(hidden_states)
            else:
                router_logits, _ = self.gate(hidden_states)
            with _gathered_router_padding(ctx, dist_group, sizes):
                topk_weights, topk_ids = runner.router.select_experts(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    topk_indices_dtype=quant_method.topk_indices_dtype,
                    input_ids=router_input_ids,
                )
            shared_output = None
            apply_fused_moe = (
                getattr(quant_method, "apply_fused_moe", None)
                if _USE_FUSED_MOE
                else None
            )
            if apply_fused_moe is None:
                fused_output = runner.routed_experts.forward_modular(
                    x=hidden_states,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    shared_experts=None,
                    shared_experts_input=None,
                )
            else:
                fused_output = apply_fused_moe(
                    layer=runner.routed_experts,
                    x=hidden_states,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                )
            if shared_experts is not None:
                assert shared_experts_input is not None
                shared_experts(
                    shared_experts_input,
                    shared_experts._determine_shared_experts_order(
                        shared_experts_input
                    ),
                )
                shared_output = shared_experts.output
        if pre_xform_trunc_size is not None:
            fused_output = fused_output[..., :pre_xform_trunc_size]

        if runner._fused_output_is_reduced:
            raise NotImplementedError(
                "IluDeepseekV4MoE.forward_dp_ep expects unreduced fused output "
                "so shared and routed outputs can be added before one all-reduce."
            )

        if shared_output is not None and fused_output.dtype == torch.float16:
            shared_output *= runner.shared_experts_scaling_factor
        fused_output = runner.apply_routed_output_transform(fused_output)
        final_hidden_states = fused_output
        if shared_output is not None:
            shard_rank = (
                get_ep_group().rank_in_group
                if moe_config.is_sequence_parallel
                else get_dp_group().rank_in_group
            )
            assert shard_rank < len(sizes)
            shard_start = 0 if shard_rank == 0 else sum(sizes[:shard_rank])
            shard_end = shard_start + sizes[shard_rank]
            # final_hidden_states = final_hidden_states.clone()
            final_hidden_states[shard_start:shard_end] += shared_output
        ep_comm = get_ep_group().device_communicator
        assert ep_comm is not None and ep_comm.ixfd_group is not None
        ixfd.all_reduce(final_hidden_states, group=ep_comm.ixfd_group, async_op=True)
        shard_rank = (
            get_ep_group().rank_in_group
            if moe_config.is_sequence_parallel
            else get_dp_group().rank_in_group
        )
        assert shard_rank < len(sizes)
        shard_start = 0 if shard_rank == 0 else sum(sizes[:shard_rank])
        shard_end = shard_start + sizes[shard_rank]
        final_hidden_states = final_hidden_states[shard_start:shard_end]
        if post_xform_trunc_size is not None:
            final_hidden_states = final_hidden_states[..., :post_xform_trunc_size]

        final_hidden_states = runner._maybe_add_zero_expert_output(
            final_hidden_states
        ).view(org_shape)
        return final_hidden_states

    def _forward_dp_ep_flatten(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
        shared_gate_up_input: tuple[torch.Tensor, torch.Tensor, torch.dtype]
        | None = None,
        pre_xform_trunc_size: int = None,
        enable_fused_ag_ar: bool = True,
        moe_kernel=None,
    ) -> torch.Tensor:
        runner = self.experts
        routed_experts = runner.routed_experts
        moe_kernel = moe_kernel or self._get_forward_dp_ep_ll_moe_kernel()
        if moe_kernel is None:
            raise NotImplementedError(
                "IluDeepseekV4MoE.forward_dp_ep requires an initialized "
                "modular MoE kernel."
            )

        # init props
        prepare_finalize = moe_kernel.prepare_finalize
        fused_experts = moe_kernel.fused_experts
        w1 = routed_experts.w13_weight
        w2 = routed_experts.w2_weight
        global_num_experts = routed_experts.global_num_experts
        expert_map = routed_experts.expert_map
        apply_router_weight_on_input = routed_experts.apply_router_weight_on_input

        # scatter
        orig_num_tokens = hidden_states.shape[0]
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        tp_chunk_sizes = None
        max_tp_chunk_size = None
        use_fused_ag_ar = enable_fused_ag_ar and VLLM_ILU_LL_FUSED_AG_AR
        if tp_size > 1 and (VLLM_ILU_DEEPEP_USE_SCATTER or use_fused_ag_ar):
            base_chunk_size = orig_num_tokens // tp_size
            extra_chunks = orig_num_tokens % tp_size
            tp_chunk_sizes = [
                base_chunk_size + (1 if rank < extra_chunks else 0)
                for rank in range(tp_size)
            ]
            max_tp_chunk_size = max(tp_chunk_sizes)
            shard_start = sum(tp_chunk_sizes[:tp_rank])
            shard_end = shard_start + tp_chunk_sizes[tp_rank]
            hidden_states = hidden_states[shard_start:shard_end]
            topk_weights = topk_weights[shard_start:shard_end]
            topk_ids = topk_ids[shard_start:shard_end]

        # dispatch
        assert prepare_finalize.supports_async()
        # Declare this call's finalizer before dispatch can arm peer W2 stores.
        direct_finalize_kwargs = (
            {"w2_direct_finalize": "tp_fused"}
            if tp_size == 2 and use_fused_ag_ar else {}
        )
        prepare_ret = prepare_finalize.prepare_async(
            hidden_states,
            topk_weights,
            topk_ids,
            global_num_experts,
            expert_map,
            apply_router_weight_on_input,
            fused_experts.quant_config,
            defer_input_quant=fused_experts.expects_unquantized_inputs,
            **direct_finalize_kwargs,
        )
        prepare_hook, prepare_receiver = (
            prepare_ret if isinstance(prepare_ret, tuple) else (None, prepare_ret)
        )
        if prepare_hook is not None:
            prepare_hook()

        if shared_gate_up_input is not None:
            assert shared_experts_input is not None
            quantized, scales, out_dtype = shared_gate_up_input
            assert shared_experts_input.dtype == torch.bfloat16
            assert out_dtype == shared_experts_input.dtype
            assert quantized.dtype == torch.int8
            assert quantized.shape == shared_experts_input.shape
            assert scales.dtype == torch.float32
            assert scales.numel() == (
                shared_experts_input.numel() // shared_experts_input.shape[-1]
            )

        shared_output = None
        if runner.shared_experts is not None:
            assert shared_experts_input is not None
            # This is the accepted dispatch-window schedule: dispatch is
            # launched first, shared experts run before the receiver waits for
            # dispatch completion, and routed experts run afterward. Backends
            # with independent communication progress can overlap that window.
            # Do not move shared experts to their auxiliary stream here: the
            # extra CUDA Graph fork/join was substantially slower per layer.
            shared_layer_input = (
                shared_experts_input
                if shared_gate_up_input is None
                else shared_gate_up_input
            )
            shared_output = runner.shared_experts._layer(shared_layer_input)

        (
            a1q,
            a1q_scale,
            expert_tokens_meta,
            expert_topk_ids,
            expert_topk_weights,
        ) = prepare_receiver()

        # moe forward
        if expert_topk_ids is not None:
            topk_ids = expert_topk_ids
        if expert_topk_weights is not None:
            topk_weights = expert_topk_weights

        if hasattr(fused_experts, "local_num_experts"):
            fused_experts.local_num_experts = routed_experts.local_num_experts

        fused_output = torch.empty_like(
            a1q,
            dtype=fused_experts.workspace_dtype(hidden_states.dtype),
        )
        fused_experts.apply(
            output=fused_output,
            hidden_states=a1q,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=routed_experts.activation,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            a1q_scale=a1q_scale,
            a2_scale=fused_experts.a2_scale,
            workspace13=None,
            workspace2=None,
            expert_tokens_meta=expert_tokens_meta,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )

        if pre_xform_trunc_size is not None:
            fused_output = fused_output[..., :pre_xform_trunc_size]

        assert runner.moe_config.in_dtype == fused_output.dtype
        shared_experts_scaling_factor = 1.0
        if shared_output is not None and fused_output.dtype == torch.float16:
            shared_experts_scaling_factor = runner.shared_experts_scaling_factor

        # fused combine + all gather + all reduce
        if tp_size > 1 and use_fused_ag_ar:
            from ixformer.distributed import nvsm_ep

            comm = prepare_finalize.buffer
            return nvsm_ep.nvsm_low_latency_fused_combine_ag_ar(
                comm=comm,
                x=fused_output,
                topk_ids=topk_ids.int(),
                topk_weights=topk_weights,
                tp_size=tp_size,
                tp_rank=tp_rank,
                tp_num_tokens_per_rank=tp_chunk_sizes,
                shared_x=shared_output,
                shared_experts_scaling_factor=shared_experts_scaling_factor,
            )

        # create all gather input tensor
        ag_buffer = None
        if max_tp_chunk_size is not None:
            ag_buffer = hidden_states.new_empty(
                (max_tp_chunk_size, *hidden_states.shape[1:])
            )
            output = ag_buffer[: hidden_states.shape[0]]
        else:
            output = torch.empty_like(hidden_states)

        # do combine
        can_finalize_with_shared = getattr(
            prepare_finalize, "can_finalize_with_shared", lambda *_: False
        )
        fused_shared_in_combine = (
            tp_size == 1 and tp_chunk_sizes is None and shared_output is not None
            and can_finalize_with_shared(output, shared_output)
        )
        weight_and_reduce_impl = fused_experts.finalize_weight_and_reduce_impl()
        finalize_kwargs = {"shared_x": shared_output} if fused_shared_in_combine else {}
        finalize_ret = prepare_finalize.finalize_async(
            output,
            fused_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            **finalize_kwargs,
        )
        finalize_hook, finalize_receiver = (
            finalize_ret if isinstance(finalize_ret, tuple) else (None, finalize_ret)
        )
        if finalize_hook is not None:
            finalize_hook()
        finalize_receiver()
        if fused_shared_in_combine:
            return output

        # do all gather
        if tp_chunk_sizes is not None:
            assert max_tp_chunk_size is not None and ag_buffer is not None
            max_chunk_size = max_tp_chunk_size
            if max_chunk_size == 0:
                return output.new_empty((0, *output.shape[1:]))

            gathered_output = torch.empty(
                (tp_size * max_chunk_size, *output.shape[1:]),
                device=output.device,
                dtype=output.dtype,
            )
            tp_group = get_tp_group()
            tp_comm = tp_group.device_communicator
            if tp_comm is not None and tp_comm.ixfd_group is not None:
                ixfd.all_gather_into_tensor(
                    gathered_output,
                    ag_buffer,
                    group=tp_comm.ixfd_group,
                    async_op=True,
                )
            else:
                torch.distributed.all_gather_into_tensor(
                    gathered_output,
                    ag_buffer,
                    group=tp_group.device_group,
                )

            gathered_output = gathered_output.view(
                (tp_size, max_chunk_size, *output.shape[1:])
            )
            output = torch.cat(
                [
                    gathered_output[rank, :chunk_size]
                    for rank, chunk_size in enumerate(tp_chunk_sizes)
                    if chunk_size > 0
                ],
                dim=0,
            )
            output = output[:orig_num_tokens]

        # do all reduce + add
        if shared_output is not None and fused_output.dtype == torch.float16:
            shared_output *= runner.shared_experts_scaling_factor

        fused_output = output
        # A decode override can use a different kernel than the quant method.
        shared_output = runner._maybe_reduce_shared_expert_output(
            shared_output, fused_output_is_reduced=moe_kernel.output_is_reduced()
        )

        return fused_output if shared_output is None else shared_output + fused_output
