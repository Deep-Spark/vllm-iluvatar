# SPDX-License-Identifier: Apache-2.0
"""Iluvatar MoERunner — inherits community MoERunner, overrides only the
delta methods required for corex / Iluvatar hardware.

Baseline : community ``runner/moe_runner.py`` @ v0.31.0 (db9527a468)
Delta    : ~250 lines vs. the original 1010-line full-class copy

Override summary (each marked with ``# [ILU override]`` in-line):

  __init__                          elastic-EP install + FP16 scaling /
                                    RoutedExperts scale placement
  _select_forward                   bypass torch.compile custom ops
  forward                           tuple hidden_states (fused norm-quant)
  _apply_quant_method               precomputed shared and quantized inputs
  _forward_impl                     phase-aware AG and opt-in gather-before-gate
  _maybe_dispatch                   input_ids + _kernel_handles_own_dispatch
  _maybe_combine                    _kernel_handles_own_dispatch guard
  _maybe_apply_routed_scale_to_output  FP16 shared_experts_scaling_factor
  do_naive_dispatch_combine         drop supports_internal_mk check
  _kernel_handles_own_dispatch      new property (monolithic W16A16 guard)
  _ilu_fused_ep_combine + helpers   5 collectives per layer -> 2 (PCP/tuple safe)
  _ilu_hier_ep_combine + helpers    hierarchical TP-RS -> DP-RS -> TP-AG combine
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import cast

import ixformer.distributed as ixfd
import torch
import torch.nn.functional as F
from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.distributed import (
    get_dp_group,
    get_ep_group,
    get_pcp_group,
    get_tp_group,
)
from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    FusedTopKBiasRouter,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
)
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    GroupedTopKRouter,
)
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
    MoERunner,
    _moe_forward_shared,
    _unpack,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_util.arch import is_ivcore11
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
    resolve_ep_rs_tp_ag_groups,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_int8_packed_prefill_dispatch import (
    PACKED_INT8_DECODE_MAX_TOKENS,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_moe_padding import (
    _gathered_router_padding,
)

logger = init_logger(__name__)

# A gate that owns the gather policy also controls whether it is enabled.
# Keep ownership when disabled so phase-based dispatch cannot bypass the switch.
GATHER_BEFORE_GATE_DEFAULT = False
GATHER_BEFORE_GATE_MAX_TOKENS_DEFAULT = 32

_IXMM_ROUTER_SCORING_FUNCS = ("sigmoid", "softmax", "sqrtsoftplus")


def _alloc_ixmm_router_gate_topk_workspace(
    device: torch.device, m: int, num_experts: int, hidden_size: int
) -> torch.Tensor | None:
    import ixmm

    with torch.cuda.device(device):
        need = int(ixmm.router_gate_topk_workspace_size(m, num_experts, hidden_size))
    if need <= 0:
        return None
    # Per-call caching-allocator buffer: zero persistent cross-layer GPU cache
    # and safe under CUDA-graph private memory pools.
    return torch.empty((need,), dtype=torch.uint8, device=device)


class IluMoERunner(MoERunner):
    _rs_shared_overlap_enabled: bool = False
    """Iluvatar override of the community MoERunner.

    Inherits all community behaviour and overrides only the methods whose
    logic differs on corex / Iluvatar hardware.
    """

    # Folding changes BF16 accumulation order. Each model opts in per runner.
    fold_packed_shared_residual: bool = False

    # [ILU override] __init__ — delta: elastic-EP patch install + private
    # Iluvatar output scale placement for kernels that scale after reduction.
    def __init__(self, *args, routed_scaling_factor: float = 1.0, **kwargs):
        super().__init__(*args, routed_scaling_factor=routed_scaling_factor, **kwargs)
        self._ag_shared_overlap_enabled = envs.VLLM_ILU_MOE_AG_SHARED_OVERLAP
        self._rs_shared_overlap_enabled = envs.VLLM_ILU_MOE_RS_SHARED_OVERLAP
        self._shared_routed_overlap_enabled = envs.VLLM_ILU_MOE_SHARED_ROUTED_OVERLAP
        logger.info_once("Use Iluvatar MoERunner.")

        # Read here rather than in forward: the thread-local VllmConfig is not
        # guaranteed to be set during CUDA graph capture.
        self._ilu_elastic_ep = bool(
            get_current_vllm_config().parallel_config.enable_elastic_ep
        )
        if self._ilu_elastic_ep:
            from vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_elastic_ep import (  # noqa: E501
                install_ilu_elastic_ep_patches,
            )

            install_ilu_elastic_ep_patches()

        self.shared_experts_scaling_factor = 1.0
        # Keep RoutedExperts.routed_scaling_factor router-aligned per upstream.
        # Iluvatar kernels read this private field as their output-side scale.
        self.routed_experts._ilu_output_scale = routed_scaling_factor
        if (
            self._shared_experts is not None
            and self.moe_config.in_dtype == torch.float16
        ):
            self.routed_scaling_factor = 1.0
            self.shared_experts_scaling_factor = 1.0 / routed_scaling_factor
            self.routed_experts._ilu_output_scale = 1.0
        self._ilu_defer_shared_add: bool = False
        self._ilu_deferred_shared_output: torch.Tensor | None = None

    def begin_deferred_shared_add(self) -> None:
        """Arm deferred ``shared_output`` handoff to the caller for the next step."""
        self._ilu_defer_shared_add = True
        self._ilu_deferred_shared_output = None

    def end_deferred_shared_add(self) -> torch.Tensor | None:
        """Disarm deferred handoff and return any captured ``shared_output``."""
        self._ilu_defer_shared_add = False
        deferred = self._ilu_deferred_shared_output
        self._ilu_deferred_shared_output = None
        return deferred

    # [ILU override] _select_forward — delta: corex does not support
    # torch.compile; always use the Python wrapper.
    def _select_forward(self) -> Callable:
        return _moe_forward_shared

    # [ILU override] forward — delta: support tuple hidden_states from fused
    # norm-quant path (quantized_output, output_scales, fp_output). Does NOT
    # override apply_routed_input_transform — uses the community version and
    # discards the second return value in the tuple case.
    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._ilu_should_use_fused_ep_combine(hidden_states, input_ids):
            self._ilu_in_fused_ep_combine = True
            try:
                if isinstance(hidden_states, tuple):
                    assert len(hidden_states) == 3, (
                        "Expected hidden_states tuple of "
                        "(quantized_output, output_scales, fp_output)"
                    )
                    shared_experts_input = (
                        *hidden_states[:2],
                        hidden_states[-1].dtype,
                    )
                    hidden_states = hidden_states[-1]
                    hidden_states, _ = super().apply_routed_input_transform(
                        hidden_states
                    )
                    return self._forward_fused_ep_combine(
                        hidden_states, router_logits, input_ids, shared_experts_input
                    )
                return self._forward_fused_ep_combine(
                    hidden_states, router_logits, input_ids, None
                )
            finally:
                self._ilu_in_fused_ep_combine = False
        if self._ilu_hier_ep_combine:
            if isinstance(hidden_states, tuple):
                assert len(hidden_states) == 3, (
                    "Expected hidden_states tuple of "
                    "(quantized_output, output_scales, fp_output)"
                )
                shared_experts_input = (
                    *hidden_states[:2],
                    hidden_states[-1].dtype,
                )
                hidden_states = hidden_states[-1]
                hidden_states, _ = super().apply_routed_input_transform(hidden_states)
                return self._forward_hier_ep_combine(
                    hidden_states, router_logits, input_ids, shared_experts_input
                )
            return self._forward_hier_ep_combine(
                hidden_states, router_logits, input_ids, None
            )

        if not isinstance(hidden_states, tuple):
            return super().forward(hidden_states, router_logits, input_ids)

        assert len(hidden_states) == 3, (
            "Expected hidden_states tuple of "
            "(quantized_output, output_scales, fp_output)"
        )
        shared_experts_input = (
            *hidden_states[:2],
            hidden_states[-1].dtype,
        )
        hidden_states = hidden_states[-1]
        hidden_states, _ = super().apply_routed_input_transform(hidden_states)
        # Pass None so community _maybe_pad_hidden_states skips
        # .shape[-1] on the tuple; safe because routed_output_transform
        # is None on Iluvatar.
        hidden_states, og_pre, og_post = self._maybe_pad_hidden_states(
            None, hidden_states
        )

        result = self._forward_entry(
            hidden_states,
            router_logits,
            shared_experts_input,
            input_ids,
            self._encode_layer_name(),
            (
                self.moe_config.hidden_dim_unpadded
                if self._quant_method.has_unpadded_output
                else 0
            ),
        )

        shared_output, fused_output = _unpack(result)

        if og_pre is not None:
            fused_output = fused_output[..., :og_pre]

        shared_output = self._maybe_reduce_shared_expert_output(shared_output)

        shared_output, fused_output = self._maybe_apply_routed_scale_to_output(
            shared_output, fused_output
        )

        fused_output = self.apply_routed_output_transform(fused_output)

        if shared_output is not None:
            result = shared_output + fused_output
        else:
            result = fused_output

        result = self._maybe_reduce_final_output(result, og_post)
        return self._maybe_add_zero_expert_output(result)

    # [ILU override] _apply_quant_method — delta: fused shared output
    # optimisation; unquantized W16A16 stays unfused so runner-side routed
    # scaling applies only to the routed output, not the shared residual.
    def _is_unquantized_fused_moe_method(self) -> bool:
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
            UnquantizedFusedMoEMethod,
        )

        return isinstance(self._quant_method, UnquantizedFusedMoEMethod)

    def _apply_quant_method(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, int, torch.dtype],
        router_logits: torch.Tensor | None,
        shared_experts_input: torch.Tensor | None,
        input_ids: torch.Tensor | None = None,
        shared_output: torch.Tensor | None = None,
        shared_experts_overlapping: bool = False,
        pre_routed: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
        fuse_shared_output: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        # shared_output: already joined (AG path). shared_experts_overlapping:
        # launched on aux and still in flight; caller joins after routed.
        shared_ready = shared_output is not None
        skip_shared_launch = shared_ready or shared_experts_overlapping
        experts_order = SharedExpertsOrder.NONE
        if not skip_shared_launch and self._shared_experts is not None:
            experts_order = self._shared_experts._determine_shared_experts_order(
                shared_experts_input
            )

        _fp32_shared_unfused = (
            ilu_envs.VLLM_ILU_TP16_FP32_REDUCE and not ilu_envs.VLLM_ILU_FP8_MOE_NATIVE
        )
        needs_post_routed_scale = (
            self._is_unquantized_fused_moe_method()
            and float(getattr(self.routed_experts, "_ilu_output_scale", 1.0)) != 1.0
        )
        can_fused_shared_output = (
            (
                experts_order == SharedExpertsOrder.NO_OVERLAP
                or (shared_ready and fuse_shared_output)
            )
            and not needs_post_routed_scale
            and not self.routed_experts.quant_method.is_monolithic
            and self.moe_config.in_dtype != torch.float16
            and not self.do_naive_dispatch_combine
            # Routed tokens are gathered across PCP; shared experts stay local.
            and self.moe_config.pcp_size == 1
            and not _fp32_shared_unfused
        )
        use_mk_internal_shared_experts = (
            experts_order == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        )

        if not skip_shared_launch:
            self._maybe_apply_shared_experts(
                shared_experts_input, SharedExpertsOrder.NO_OVERLAP
            )

        if self.routed_experts.quant_method.is_monolithic:
            fused_out = self.routed_experts.forward_monolithic(
                x=hidden_states,
                router_logits=router_logits,
                input_ids=input_ids,
            )
        else:
            if pre_routed is not None:
                topk_weights, topk_ids = pre_routed
            elif precomputed_topk is not None:
                topk_weights, topk_ids = precomputed_topk
            else:
                topk_weights, topk_ids = self.router.select_experts(
                    hidden_states=(
                        hidden_states[0]
                        if isinstance(hidden_states, tuple)
                        else hidden_states
                    ),
                    router_logits=router_logits,
                    topk_indices_dtype=self._quant_method.topk_indices_dtype,
                    input_ids=input_ids,
                )

            fused_shared_output = (
                (shared_output if shared_ready else self._shared_experts.output)
                if can_fused_shared_output
                else None
            )

            fused_out = self.routed_experts.forward_modular(
                x=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=(
                    self._shared_experts
                    if can_fused_shared_output or use_mk_internal_shared_experts
                    else None
                ),
                shared_experts_input=(
                    shared_experts_input
                    if use_mk_internal_shared_experts
                    else fused_shared_output
                ),
            )

        if shared_ready:
            return (None if can_fused_shared_output else shared_output), fused_out

        if shared_experts_overlapping:
            # Caller owns end_dispatch / wait; do not re-launch shared here.
            return None, fused_out

        self._maybe_apply_shared_experts(
            shared_experts_input,
            SharedExpertsOrder.MULTI_STREAM_OVERLAPPED,
        )

        return_shared_output = experts_order in (
            SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
            SharedExpertsOrder.MULTI_STREAM_OVERLAPPED,
        ) or (
            experts_order == SharedExpertsOrder.NO_OVERLAP
            and (
                self.moe_config.in_dtype == torch.float16
                or self.do_naive_dispatch_combine
                or self.moe_config.pcp_size > 1
                or _fp32_shared_unfused
                or needs_post_routed_scale
            )
        )

        return (
            (
                self._shared_experts.output
                if (
                    self._shared_experts is not None
                    and return_shared_output
                    and not can_fused_shared_output
                )
                else None
            ),
            fused_out,
        )

    def _prepare_routed_input(self, hidden_states, shared_input, *, fp8=False):
        """Reuse norm quantization only when it describes the routed input."""
        if fp8:
            import ixformer.inference.functions as ixfops

            quantized = torch.empty_like(hidden_states, dtype=torch.float8_e4m3fn)
            scale = torch.empty(
                (hidden_states.shape[0], 1),
                device=hidden_states.device,
                dtype=torch.float32,
            )
            if hidden_states.shape[0]:
                ixfops.dynamic_scaled_fp8_quant(quantized, hidden_states, scale)
            return quantized, scale, hidden_states.dtype
        if (
            isinstance(shared_input, tuple)
            and self.routed_input_transform is None
            and shared_input[0].shape == hidden_states.shape
        ):
            q, scale, dtype = shared_input
            if dtype != hidden_states.dtype or q.dtype != torch.int8:
                raise ValueError("norm quantization dtype does not match routed input")
            if (
                q.device != hidden_states.device
                or scale.device != q.device
                or scale.dtype != torch.float32
                or scale.numel() != hidden_states.shape[0]
            ):
                raise ValueError("norm scales must be one FP32 value per routed token")
            return q, scale.reshape(-1, 1), dtype
        if hidden_states.shape[0] == 0:
            return (
                torch.empty_like(hidden_states, dtype=torch.int8),
                torch.empty((0, 1), device=hidden_states.device, dtype=torch.float32),
                hidden_states.dtype,
            )
        if (
            self.routed_input_transform is None
            and hidden_states.dtype == torch.bfloat16
        ):
            from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
                lookup_activation_prequant,
            )

            hit = lookup_activation_prequant(hidden_states)
            if hit is not None:
                q_pre, s_pre = hit
                if q_pre.dtype == torch.int8 and s_pre.dtype == torch.float32:
                    return q_pre, s_pre.reshape(-1, 1), hidden_states.dtype
        import ixformer.inference.functions as ixfops

        q, scale = ixfops.scaled_int8_quant(hidden_states)
        return q, scale.reshape(-1, 1), hidden_states.dtype

    def _shared_can_reuse_routed_quant(self):
        from vllm_iluvatar.model_executor.layers.quantization.backends.w8a8.linear import (
            supports_dynamic_int8_input,
        )

        layer = getattr(self._shared_experts, "_layer", None)
        return self.routed_input_transform is None and supports_dynamic_int8_input(
            getattr(layer, "gate_up_proj", None)
        )

    def _shared_input_for_int8(self, shared, quantized, original, schedule_shared):
        """Keep the unquantized activation alive for a separate scalar gate."""
        if shared is None or not self._shared_can_reuse_routed_quant():
            return shared
        shared_tensor = shared[0] if isinstance(shared, tuple) else shared
        if shared_tensor.shape != quantized[0].shape:
            return shared
        layer = getattr(self._shared_experts, "_layer", None)
        if (
            not isinstance(layer, torch.nn.Module)
            or getattr(layer, "expert_gate", None) is None
        ):
            return quantized
        # A fused norm may already have supplied (q, scale, dtype).
        # In that case the separate routed tensor still holds the FP input.
        source = original if isinstance(shared, tuple) else shared
        if not schedule_shared:
            # The upstream shared-expert path accepts a single input.
            return source
        from .ilu_shared_experts import GatedSharedInput

        return GatedSharedInput(source, quantized)

    def _dispatch_before_gate(self) -> bool:
        # Gather hidden rows before the gate when the model opts in via its gate
        # (``gather_before_gate``): the router is replicated row-wise, so this
        # avoids a second collective for logits and exposes a larger GEMM to the
        # gate kernel. Eligibility is a model property, not a shape fingerprint;
        # a false positive only changes the collective path, never the result.
        gate = self.gate
        if not (
            getattr(gate, "gather_before_gate", GATHER_BEFORE_GATE_DEFAULT)
            and getattr(gate, "gather_before_gate_enabled", True)
            and self.do_naive_dispatch_combine
            and not self._kernel_handles_own_dispatch
            and self.moe_config.moe_parallel_config.all2all_backend
            == "allgather_reducescatter"
            and self.moe_config.pcp_size == 1
            and not self._fse_fuse_gate
        ):
            return False
        metadata = get_forward_context().dp_metadata
        if metadata is None:
            return False
        # Every EP rank must choose the same collective sequence, including
        # mixed prefill/decode and idle DP ranks. This metadata is already CPU
        # resident and shared across DP; no extra collective or GPU sync.
        max_tokens = int(metadata.num_tokens_across_dp_cpu.max())
        max_per_shard = getattr(
            gate,
            "gather_before_gate_max_tokens",
            GATHER_BEFORE_GATE_MAX_TOKENS_DEFAULT,
        )
        return 0 < max_tokens <= max_per_shard * self.moe_config.sp_size

    def _gather_before_gate(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Called inside _sequence_parallel_context, as with normal dispatch.
        metadata = get_forward_context().dp_metadata
        assert metadata is not None
        sizes = metadata.get_chunk_sizes_across_dp_rank()
        group = (
            get_ep_group() if self.moe_config.is_sequence_parallel else get_dp_group()
        )
        assert sizes[group.rank_in_group] == hidden_states.shape[0]
        tensors = [hidden_states]
        if input_ids is not None:
            tensors.append(input_ids)
        gathered = group.all_gatherv(tensors, dim=0, sizes=sizes)
        return gathered[0], gathered[1] if input_ids is not None else None

    # [ILU override] retain dispatch -> quant method -> combine for every phase,
    # while preserving model-opted gather-before-gate policies.
    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        self.routed_experts._ensure_moe_quant_config_init()
        if getattr(self, "_ilu_in_fused_ep_combine", False) or getattr(
            self, "_ilu_fused_ep_combine", False
        ):
            return self._forward_impl_fused_ep_combine(
                hidden_states, router_logits, shared_experts_input, input_ids
            )
        dispatch_before_gate = self._dispatch_before_gate()
        ag_rs = (
            self.moe_config.moe_parallel_config.all2all_backend
            in ("allgather_reducescatter", "ag-rs", "ag_rs")
            and not self._kernel_handles_own_dispatch
            and not self._quant_method.is_monolithic
        )
        decode_only = False
        if ag_rs:
            metadata = get_forward_context().dp_metadata
            # DP=1 + PCP>1 without SP MoE has no DPMetadata: use the
            # pre-gate/INT8 branch, including local decode-only batches.
            decode_only = metadata is not None and metadata.all_ranks_decode_only
        packed_int8 = ag_rs and decode_only and self._can_pack_int8_dispatch()
        if packed_int8:
            dispatch_before_gate = False
        gate_owns_gather_policy = bool(
            getattr(self.gate, "gather_before_gate", GATHER_BEFORE_GATE_DEFAULT)
        )
        phase_gate_after_dispatch = (
            ag_rs
            and not packed_int8
            and decode_only
            and self.gate is not None
            and not self._fse_fuse_gate
            and not gate_owns_gather_policy
        )
        gate_after_dispatch = dispatch_before_gate or phase_gate_after_dispatch
        schedule_shared = (
            ag_rs and self._shared_experts is not None and not self._fse_fuse_gate
        )
        if (
            ag_rs
            and decode_only
            and self._can_pack_fp8_dispatch(input_ids)
            and int(metadata.num_tokens_across_dp_cpu.min()) > 0
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
        ):
            return self._forward_impl_decode_packed_fp8(
                hidden_states, shared_experts_input, schedule_shared
            )
        if (
            packed_int8
            and input_ids is None
            and ilu_envs.VLLM_ILU_FUSED_ROUTER_GATE_TOPK
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.dtype == torch.bfloat16
            and not self.routed_experts.quant_method.is_monolithic
        ):
            routed_res = self._try_forward_impl_decode_packed_routed_int8(
                hidden_states, shared_experts_input, schedule_shared
            )
            if routed_res is not None:
                return routed_res
        # AG_SHARED_OVERLAP only covers dispatch. On DP=1/PCP=1 there is no
        # collective dispatch, so join-before-experts hides nothing; use
        # SHARED_ROUTED_OVERLAP to keep shared on aux through routed compute.
        has_collective_dispatch = (
            self.do_naive_dispatch_combine or self._needs_pcp_dispatch_combine
        )
        local_shared_routed_overlap = (
            schedule_shared
            and self._shared_routed_overlap_enabled
            and not has_collective_dispatch
        )
        rs_shared_overlap = (
            schedule_shared
            and self._rs_shared_overlap_enabled
            and has_collective_dispatch
            and self.moe_config.tp_size == 1
            and not packed_int8
        )
        precomputed_topk = None
        if gate_after_dispatch:
            router_logits = None
        elif self.gate is not None:
            if self._fse_fuse_gate:
                self._maybe_fuse_gate_weights()
                router_logits = F.linear(hidden_states, self._combined_gate_weight)
            else:
                if (
                    not has_collective_dispatch
                    and not self.routed_experts.quant_method.is_monolithic
                    and input_ids is None
                    and getattr(
                        self.gate, "supports_local_fused_router_gate_topk", False
                    )
                    is True
                    and is_ivcore11()
                ):
                    precomputed_topk = self._try_fused_router_gate_topk(
                        hidden_states,
                        topk_indices_dtype=self._quant_method.topk_indices_dtype,
                    )
                if precomputed_topk is not None:
                    router_logits = None
                    logger.info_once(
                        "MoERunner fused router_gate_topk=True (ixmm, local)"
                    )
                else:
                    router_logits, _ = self.gate(hidden_states)

        prequant_fp8 = (
            not decode_only
            and getattr(self._quant_method, "supports_prequant_fp8_dispatch", False)
            is True
        )
        if (
            ag_rs
            and (not decode_only or packed_int8)
            and not dispatch_before_gate
            and (
                prequant_fp8
                or getattr(self._quant_method, "supports_prequantized_input", False)
                is True
            )
            and self.routed_experts.custom_routing_function is None
        ):
            quant_hidden = self._prepare_routed_input(
                hidden_states, shared_experts_input, fp8=prequant_fp8
            )
            if not prequant_fp8:
                shared_experts_input = self._shared_input_for_int8(
                    shared_experts_input, quant_hidden, hidden_states, schedule_shared
                )
            hidden_states = quant_hidden
            if prequant_fp8:
                logger.info_once(
                    "MoERunner FP8 prequant dispatch enabled, PCP=%s",
                    self.moe_config.pcp_size,
                )

        with self._sequence_parallel_context():
            stream = None
            if schedule_shared and not rs_shared_overlap:
                stream = self._shared_experts.begin_dispatch(
                    shared_experts_input,
                    overlap=(
                        self._ag_shared_overlap_enabled or local_shared_routed_overlap
                    ),
                )
            if packed_int8:
                hidden_states, router_logits, input_ids = self._dispatch_packed_int8(
                    hidden_states, router_logits, input_ids
                )
            elif dispatch_before_gate:
                hidden_states, input_ids = self._gather_before_gate(
                    hidden_states, input_ids
                )
            else:
                hidden_states, router_logits, input_ids = self._maybe_dispatch(
                    hidden_states,
                    router_logits,
                    input_ids,
                )
            # Join before experts only when overlapping dispatch, or when
            # shared ran sync on the main stream. Local routed-overlap keeps
            # the aux stream live through _apply_quant_method.
            shared_output = (
                self._shared_experts.end_dispatch(stream)
                if (
                    schedule_shared
                    and not local_shared_routed_overlap
                    and not rs_shared_overlap
                )
                else None
            )
            # All dispatch (including PCP) is complete before the deferred gate.
            if gate_after_dispatch:
                router_logits, _ = self.gate(hidden_states)
            padding_context = (
                _gathered_router_padding(
                    get_forward_context(),
                    get_dp_group(),
                    get_forward_context().dp_metadata.get_chunk_sizes_across_dp_rank(),
                )
                if packed_int8
                else nullcontext()
            )
            with padding_context:
                shared_output, hidden_states = self._apply_quant_method(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    shared_experts_input=shared_experts_input,
                    input_ids=input_ids,
                    shared_output=shared_output,
                    shared_experts_overlapping=(
                        local_shared_routed_overlap or rs_shared_overlap
                    ),
                    precomputed_topk=precomputed_topk,
                    fuse_shared_output=(
                        shared_output is not None and not has_collective_dispatch
                    ),
                )
            if local_shared_routed_overlap:
                shared_output = self._shared_experts.end_dispatch(stream)
            if ag_rs:
                logger.info_once(
                    "MoERunner phase=%s, gate_after_dispatch=%s, "
                    "shared_overlap=%s, rs_shared_overlap=%s, "
                    "shared_routed_overlap=%s",
                    "decode" if decode_only else "prefill/mixed",
                    gate_after_dispatch,
                    self._ag_shared_overlap_enabled,
                    rs_shared_overlap,
                    local_shared_routed_overlap,
                )
            if rs_shared_overlap:
                stream = self._shared_experts.begin_dispatch(
                    shared_experts_input,
                    overlap=True,
                )
                if stream is not None:
                    if isinstance(shared_experts_input, tuple):
                        for t in shared_experts_input:
                            if isinstance(t, torch.Tensor):
                                t.record_stream(stream)
                    elif isinstance(shared_experts_input, torch.Tensor):
                        shared_experts_input.record_stream(stream)
                hidden_states = self._maybe_combine(None, hidden_states)
                shared_output = self._shared_experts.end_dispatch(stream)
                return shared_output, hidden_states
            return self._maybe_combine(shared_output, hidden_states)

    def _wants_decode_packed_int8_routed_dispatch(self) -> bool:
        return (
            envs.VLLM_ILU_MOE_PACKED_INT8_DECODE
            and getattr(
                self._quant_method,
                "supports_decode_packed_int8_routed_dispatch",
                False,
            )
            is True
        )

    def _can_pack_fp8_dispatch(self, input_ids) -> bool:
        # Collective choice uses replicated configuration and DP metadata.
        supports_fp8 = (
            envs.VLLM_ILU_MOE_DECODE_PREQUANT_FP8
            and getattr(
                self._quant_method, "supports_decode_packed_fp8_dispatch", False
            )
            is True
        )
        supports_int8 = self._wants_decode_packed_int8_routed_dispatch()
        return (
            (supports_fp8 or supports_int8)
            and self.moe_config.pcp_size == 1
            and self.moe_config.tp_size == 1
            and not self.moe_config.is_sequence_parallel
            and not self._ilu_elastic_ep
            and self.routed_input_transform is None
            and input_ids is None
            and not self._fse_fuse_gate
            and self.gate is not None
            and self.routed_experts.custom_routing_function is None
            and self.do_naive_dispatch_combine
        )

    def _try_fused_router_gate_topk(
        self,
        hidden_states: torch.Tensor,
        topk_indices_dtype: torch.dtype | None = torch.int32,
        topk_weights_out: torch.Tensor | None = None,
        topk_ids_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Fuse GateLinear (BF16xBF16->FP32) + TopK via ixmm.router_gate_topk."""
        if not ilu_envs.VLLM_ILU_FUSED_ROUTER_GATE_TOPK or getattr(
            self.gate, "use_fp32_router_gate", False
        ):
            return None
        gate = self.gate
        if (
            gate is None
            or self._fse_fuse_gate
            or self.routed_experts.custom_routing_function is not None
            or getattr(gate, "bias", None) is not None
        ):
            return None
        weight = getattr(gate, "weight", None)
        if (
            weight is None
            or not hidden_states.is_cuda
            or not weight.is_cuda
            or hidden_states.ndim != 2
            or weight.ndim != 2
            or hidden_states.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
            or not weight.is_contiguous()
        ):
            return None

        router = self.router
        if isinstance(router, GroupedTopKRouter):
            if router.num_expert_group > 1 or router.topk_group > 1:
                return None
        elif not isinstance(router, (FusedTopKBiasRouter, FusedTopKRouter)):
            return None

        if (
            getattr(router, "eplb_state", None) is not None
            or getattr(router, "capture_fn", None) is not None
            or getattr(router, "num_fused_shared_experts", 0) != 0
            or getattr(router, "_hash_indices_table", None) is not None
            or getattr(router, "bias_vl", None) is not None
        ):
            return None

        scoring_func = getattr(router, "scoring_func", None)
        if scoring_func not in _IXMM_ROUTER_SCORING_FUNCS:
            return None

        m, k = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        num_experts = int(weight.shape[0])
        top_k = int(router.top_k)
        if (
            m <= 0
            or int(weight.shape[1]) != k
            or not (1 <= num_experts <= 1024)
            or not (32 <= k <= 8388576)
            or (k % 32) != 0
            or not (1 <= top_k <= 32)
            or top_k > num_experts
        ):
            return None

        bias = getattr(router, "e_score_correction_bias", None)
        if bias is not None:
            bias = bias.data
            if (
                not bias.is_cuda
                or bias.dtype != torch.float32
                or bias.ndim != 1
                or int(bias.shape[0]) != num_experts
                or not bias.is_contiguous()
            ):
                return None

        try:
            import ixmm
        except ImportError:
            return None
        if not (
            hasattr(ixmm, "router_gate_topk")
            and hasattr(ixmm, "router_gate_topk_workspace_size")
        ):
            return None

        align = 64 if getattr(ixmm, "__cuda_arch__", "") == "ivcore11" else 16
        if (hidden_states.data_ptr() % align) != 0 or (weight.data_ptr() % align) != 0:
            return None

        is_padding = None
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            pad_buf = get_forward_context().is_padding
            if pad_buf is not None:
                if (
                    pad_buf.ndim != 1
                    or pad_buf.shape[0] < m
                    or not pad_buf.is_cuda
                    or not pad_buf.is_contiguous()
                    or pad_buf.dtype not in (torch.bool, torch.uint8)
                ):
                    return None
                is_padding = pad_buf[:m]

        ws = _alloc_ixmm_router_gate_topk_workspace(
            hidden_states.device, m, num_experts, k
        )
        use_out = (
            topk_weights_out is not None
            and topk_ids_out is not None
            and topk_weights_out.shape == (m, top_k)
            and topk_ids_out.shape == (m, top_k)
        )
        topk_weights = (
            topk_weights_out
            if use_out
            else torch.empty(
                (m, top_k), dtype=torch.float32, device=hidden_states.device
            )
        )
        topk_ids = (
            topk_ids_out
            if use_out
            else torch.empty((m, top_k), dtype=torch.int32, device=hidden_states.device)
        )
        ixmm.router_gate_topk(
            hidden_states,
            weight,
            topk_weights,
            topk_ids,
            top_k,
            bias=bias,
            is_padding=is_padding,
            workspace=ws,
            routed_scaling_factor=float(getattr(router, "routed_scaling_factor", 1.0)),
            renormalize=bool(getattr(router, "renormalize", True)),
            scoring_func=scoring_func,
        )
        if topk_indices_dtype is not None and topk_ids.dtype != topk_indices_dtype:
            topk_ids = topk_ids.to(dtype=topk_indices_dtype)
        return topk_weights, topk_ids

    def _forward_impl_decode_packed_fp8(
        self,
        hidden_states: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
        schedule_shared: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        import ixformer.inference.functions as ixfops

        from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (  # noqa: E501
            clear_activation_prequant,
            lookup_moe_post_ln_pack,
            register_activation_prequant,
        )
        from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (  # noqa: E501
            ROUTED_PACKED_TAG,
            PackedSharedResidual,
        )
        from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fp8_packed_dispatch import (
            apply_packed_fp8_experts,
        )

        assert self.gate is not None
        hidden_size = int(hidden_states.shape[1])
        compute_dtype = hidden_states.dtype

        can_prequant_shared = (
            schedule_shared
            and isinstance(shared_experts_input, torch.Tensor)
            and shared_experts_input.data_ptr() == hidden_states.data_ptr()
            and shared_experts_input.shape == hidden_states.shape
        )
        is_int8_routed = self._wants_decode_packed_int8_routed_dispatch()
        payload_dtype = torch.int8 if is_int8_routed else torch.float8_e4m3fn
        router_top_k = int(getattr(self.router, "top_k", 0))
        pre_pack = (
            lookup_moe_post_ln_pack(hidden_states, expected_pack_dtype=payload_dtype)
            if router_top_k > 0
            else None
        )
        if (
            pre_pack is not None
            and pre_pack[0].shape[1] < hidden_size + 16 + 8 * router_top_k
        ):
            pre_pack = None

        with self._sequence_parallel_context():
            dp_metadata = get_forward_context().dp_metadata
            assert dp_metadata is not None
            sizes = dp_metadata.get_chunk_sizes_across_dp_rank()
            assert sizes is not None
            dist_group = (
                get_ep_group()
                if self.moe_config.is_sequence_parallel
                else get_dp_group()
            )

            stream = None
            pack_local = None
            q_sh = None
            s_sh = None

            def _quant_pack_local_int8(k: int) -> torch.Tensor:
                pack_row_bytes = ((hidden_size + 16 + 8 * k + 63) // 64) * 64
                buf = torch.empty(
                    (int(hidden_states.shape[0]), pack_row_bytes),
                    dtype=torch.int8,
                    device=hidden_states.device,
                )
                q_i8, s_i8 = ixfops.scaled_int8_quant(hidden_states)
                buf[:, :hidden_size].copy_(q_i8)
                buf[:, hidden_size : hidden_size + 4].view(torch.float32).copy_(
                    s_i8.reshape(-1, 1)
                )
                return buf

            if pre_pack is not None:
                pack_local, q_sh, s_sh = pre_pack
            elif is_int8_routed and router_top_k > 0:
                pack_local = _quant_pack_local_int8(router_top_k)

            # Direct strided write of router_gate_topk metadata into pack_local
            # eliminates moe_ep_pack_fp8_meta_only for both FP8 and INT8 decode.
            direct_pack_tw = None
            direct_pack_ti = None
            if (
                pack_local is not None
                and router_top_k > 0
                and hidden_states.is_cuda
                and pack_local.is_contiguous()
                and (pack_local.shape[1] & 3) == 0
                and ((hidden_size + 16) & 3) == 0
                and pack_local.shape[1] >= hidden_size + 16 + 8 * router_top_k
            ):
                meta_w_off = hidden_size + 16
                meta_i_off = meta_w_off + 4 * router_top_k
                direct_pack_tw = pack_local[
                    :, meta_w_off : meta_w_off + 4 * router_top_k
                ].view(torch.float32)
                direct_pack_ti = pack_local[
                    :, meta_i_off : meta_i_off + 4 * router_top_k
                ].view(torch.int32)

            fused_route = self._try_fused_router_gate_topk(
                hidden_states,
                topk_indices_dtype=torch.int32,
                topk_weights_out=direct_pack_tw,
                topk_ids_out=direct_pack_ti,
            )
            direct_packed = (
                fused_route is not None
                and direct_pack_tw is not None
                and fused_route[0].data_ptr() == direct_pack_tw.data_ptr()
                and fused_route[1].data_ptr() == direct_pack_ti.data_ptr()
            )
            if fused_route is not None:
                local_tw, local_ti = fused_route
                if direct_packed:
                    logger.info_once(
                        "MoERunner fused router_gate_topk=True direct-into-pack_local (ixmm)"
                    )
                else:
                    logger.info_once("MoERunner fused router_gate_topk=True (ixmm)")
            else:
                local_logits, _ = self.gate(hidden_states)
                local_tw, local_ti = self.router.select_experts(
                    hidden_states=hidden_states,
                    router_logits=local_logits,
                    topk_indices_dtype=torch.int32,
                    input_ids=None,
                )
            top_k = int(local_ti.shape[1])

            if direct_packed:
                pass
            elif (
                pack_local is not None
                and pack_local.shape[1] >= hidden_size + 16 + 8 * top_k
            ):
                ixfops.moe_ep_pack_fp8_meta_only(
                    pack_local, local_tw, local_ti, hidden_size
                )
            elif is_int8_routed:
                pack_local = _quant_pack_local_int8(top_k)
                ixfops.moe_ep_pack_fp8_meta_only(
                    pack_local, local_tw, local_ti, hidden_size
                )
            else:
                pack_local, q_sh, s_sh = ixfops.moe_ep_pack_fp8_routed(
                    hidden_states,
                    local_tw,
                    local_ti,
                    emit_shared_prequant=can_prequant_shared,
                )

            if schedule_shared:
                if can_prequant_shared and q_sh is not None and s_sh is not None:
                    register_activation_prequant(shared_experts_input, q_sh, s_sh)
                try:
                    stream = self._shared_experts.begin_dispatch(
                        shared_experts_input,
                        overlap=self._ag_shared_overlap_enabled,
                    )
                finally:
                    if can_prequant_shared:
                        clear_activation_prequant()

            defer_shared_join = (
                schedule_shared
                and stream is not None
                and self._ag_shared_overlap_enabled
                and ilu_envs.VLLM_ILU_MOE_PACKED_DEFER_SHARED_JOIN
            )
            gathered_pack = dist_group.all_gatherv(pack_local, dim=0, sizes=sizes)
            shared_output = None
            if schedule_shared and not defer_shared_join:
                shared_output = self._shared_experts.end_dispatch(stream)
                # Keep q_sh/s_sh alive across the aux-stream join above.
                del q_sh, s_sh

            compute_backend = getattr(self._quant_method, "_compute", None)
            backend_name = (
                getattr(compute_backend, "name", "")
                if compute_backend is not None
                else ""
            )
            use_fused_unpack = (
                ilu_envs.VLLM_ILU_MOE_FUSED_UNPACK_INDEX_EXPAND
                and hasattr(ixfops, "moe_ep_unpack_index_expand_fp8")
                and backend_name in ("ixmm_fp4fp8", "ixmm_w4a8")
                and getattr(compute_backend, "local_num_experts", 999) <= 32
                and gathered_pack.shape[0] <= 4096
                and (hidden_size % 16) == 0
                and (gathered_pack.shape[1] % 16) == 0
                and gathered_pack.shape[1] >= hidden_size + 16 + 8 * top_k
            )
            # Each DP rank owns a disjoint interval. Fold it before the sum
            # only for small packed batches with no later routed-only transform.
            fold_shared = (
                self.fold_packed_shared_residual
                and use_fused_unpack
                and defer_shared_join
                and compute_dtype == torch.bfloat16
                and not self.moe_config.is_sequence_parallel
                and self.moe_config.pcp_size == 1
                and not self._has_routed_output_transform()
                and not self._is_unquantized_fused_moe_method()
                and not (
                    ilu_envs.VLLM_ILU_TP16_FP32_REDUCE
                    and not ilu_envs.VLLM_ILU_FP8_MOE_NATIVE
                )
                and 0 < gathered_pack.shape[0] * top_k <= 512
                and getattr(compute_backend, "supports_packed_residual", False) is True
            )
            if use_fused_unpack:
                m_glob = int(gathered_pack.shape[0])
                topk_weights = torch.empty(
                    (m_glob, top_k), dtype=torch.float32, device=gathered_pack.device
                )
                topk_ids = torch.empty(
                    (m_glob, top_k), dtype=torch.int32, device=gathered_pack.device
                )
                packed_arg = (
                    gathered_pack.view(payload_dtype),
                    hidden_size,
                    compute_dtype,
                    PackedSharedResidual(
                        sum(sizes[: dist_group.rank_in_group]),
                        lambda: self._shared_experts.end_dispatch(stream),
                    )
                    if fold_shared
                    else ROUTED_PACKED_TAG,
                )
                fused_out = self.routed_experts.forward_modular(
                    x=packed_arg,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    shared_experts=None,
                    shared_experts_input=None,
                )
            else:
                fused_out = apply_packed_fp8_experts(
                    self.routed_experts,
                    gathered_pack,
                    hidden_size,
                    top_k,
                    compute_dtype,
                    payload_dtype=payload_dtype,
                )
            logger.info_once(
                "MoERunner phase=decode, decode_packed=%s, direct_router_pack=%s, shared_overlap=%s, defer_shared_join=%s, fused_unpack=%s, fold_shared=%s",
                "int8" if is_int8_routed else "fp8",
                direct_packed,
                self._ag_shared_overlap_enabled,
                defer_shared_join,
                use_fused_unpack,
                fold_shared,
            )
            combined = self._maybe_combine(
                None if defer_shared_join else shared_output, fused_out
            )
            if defer_shared_join:
                if not fold_shared:
                    shared_output = self._shared_experts.end_dispatch(stream)
                del q_sh, s_sh
                return shared_output, combined
            return combined

    def _try_forward_impl_decode_packed_routed_int8(
        self,
        hidden_states: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
        schedule_shared: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
        """DP>1 decode: fuse local router_gate_topk + 16B-aligned INT8/TopK AG packet."""
        from . import ilu_int8_router_pack

        if (
            ilu_int8_router_pack.pack_routed_int8_input
            is ilu_int8_router_pack._DEFAULT_PACK_ROUTED_INT8_INPUT
            and not ilu_int8_router_pack.has_routed_int8_packet_ops()
        ):
            return None
        if (hidden_states.shape[1] % 16) != 0:
            return None
        fused_route = self._try_fused_router_gate_topk(
            hidden_states, topk_indices_dtype=torch.int32
        )
        if fused_route is None:
            return None
        local_tw, local_ti = fused_route
        quant_hidden = self._prepare_routed_input(
            hidden_states, shared_experts_input, fp8=False
        )
        q, scale, compute_dtype = quant_hidden
        shared_experts_input = self._shared_input_for_int8(
            shared_experts_input, quant_hidden, hidden_states, schedule_shared
        )

        from .ilu_int8_router_pack import (
            pack_routed_int8_input,
            unpack_routed_int8_input,
        )

        with self._sequence_parallel_context():
            dp_metadata = get_forward_context().dp_metadata
            assert dp_metadata is not None
            sizes = dp_metadata.get_chunk_sizes_across_dp_rank()
            assert sizes is not None
            group = get_dp_group()
            if sizes[group.rank_in_group] != q.shape[0]:
                raise ValueError(
                    "Packed routed INT8 AG sizes do not match DP contribution"
                )

            stream = None
            if schedule_shared:
                stream = self._shared_experts.begin_dispatch(
                    shared_experts_input,
                    overlap=self._ag_shared_overlap_enabled,
                )
            defer_shared_join = (
                schedule_shared
                and stream is not None
                and self._ag_shared_overlap_enabled
                and ilu_envs.VLLM_ILU_MOE_PACKED_DEFER_SHARED_JOIN
            )
            packet, layout = pack_routed_int8_input(q, scale, local_tw, local_ti)
            gathered = group.all_gatherv(packet, dim=0, sizes=sizes)
            shared_output = None
            if schedule_shared and not defer_shared_join:
                shared_output = self._shared_experts.end_dispatch(stream)
            quantized, global_tw, global_ti = unpack_routed_int8_input(
                gathered, layout, compute_dtype
            )
            target_idx_dtype = self._quant_method.topk_indices_dtype
            if target_idx_dtype is not None and global_ti.dtype != target_idx_dtype:
                global_ti = global_ti.to(dtype=target_idx_dtype)
            _, fused_out = self._apply_quant_method(
                hidden_states=quantized,
                router_logits=None,
                shared_experts_input=shared_experts_input,
                input_ids=None,
                shared_output=shared_output,
                shared_experts_overlapping=defer_shared_join,
                precomputed_topk=(global_tw, global_ti),
            )
            logger.info_once(
                "MoERunner phase=decode, packed_routed_int8=True (ixmm router_gate_topk), "
                "shared_overlap=%s, defer_shared_join=%s",
                self._ag_shared_overlap_enabled,
                defer_shared_join,
            )
            combined = self._maybe_combine(
                None if defer_shared_join else shared_output, fused_out
            )
            if defer_shared_join:
                shared_output = self._shared_experts.end_dispatch(stream)
                return shared_output, combined
            return combined

    def _dispatch_packed_int8(self, hidden_states, router_logits, input_ids):
        from .ilu_int8_router_pack import pack_router_input, unpack_router_input

        if not isinstance(hidden_states, tuple) or router_logits is None:
            raise ValueError(
                "Packed AG requires locally quantized input and local FP32 router logits"
            )
        q, scale, dtype = hidden_states
        group = get_dp_group()
        sizes = get_forward_context().dp_metadata.get_chunk_sizes_across_dp_rank()
        if len(sizes) != group.world_size or sizes[group.rank_in_group] != q.shape[0]:
            raise ValueError("Packed AG sizes do not match the DP contribution")
        logger.info_once("MoERunner packed INT8 decode dispatch active")
        packet, layout = pack_router_input(q, scale, router_logits, input_ids)
        gathered = group.all_gatherv(packet, dim=0, sizes=sizes)
        return unpack_router_input(gathered, layout, dtype)

    def _can_pack_int8_dispatch(self) -> bool:
        """Pack one DP contribution only for the supported native NN dataflow."""
        enabled = getattr(self.gate, "packed_int8_dispatch_enabled", None)
        return (
            callable(enabled)
            and enabled() is True
            and getattr(self._quant_method, "supports_packed_int8_input", False) is True
            and getattr(self.gate, "out_dtype", None) == torch.float32
            and self.moe_config.moe_parallel_config.use_ep
            and self.moe_config.pcp_size == 1
            and self.moe_config.tp_size == 1
            # Expert TP is always one under EP; also exclude attention TP.
            and self.moe_config.ep_size == self.moe_config.dp_size
            and not self.moe_config.is_sequence_parallel
            and not self._ilu_elastic_ep
            and not self._fse_fuse_gate
            and not getattr(self.gate, "gather_before_gate", GATHER_BEFORE_GATE_DEFAULT)
            and self.routed_input_transform is None
            and self.routed_experts.custom_routing_function is None
            and self.do_naive_dispatch_combine
        )

    @property
    def _needs_pcp_dispatch_combine(self) -> bool:
        return self.moe_config.pcp_size > 1 and (
            not self.moe_config.moe_parallel_config.use_all2all_kernels
            or not self._kernel_handles_own_dispatch
        )

    # [ILU override] _maybe_dispatch — delta: propagate input_ids through
    # DP/EP dispatch + PCP all_gather, guard with _kernel_handles_own_dispatch.
    # Signature differs from community (adds input_ids param + return); safe
    # because _forward_impl is also overridden.
    def _maybe_dispatch(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.dtype],
        router_logits: torch.Tensor | None,
        input_ids: torch.Tensor | None,
    ):
        quantized = isinstance(hidden_states, tuple)
        extras = []
        if quantized:
            hidden_states, scale, compute_dtype = hidden_states
            extras.append(scale)
        if input_ids is not None:
            extras.append(input_ids)
        if self.do_naive_dispatch_combine and not self._kernel_handles_own_dispatch:
            result = get_ep_group().dispatch_router_logits(
                hidden_states,
                router_logits,
                self.moe_config.is_sequence_parallel,
                extra_tensors=extras or None,
            )
            if extras:
                hidden_states, router_logits, extras = result
            else:
                hidden_states, router_logits = result

        if self._needs_pcp_dispatch_combine:
            # Preserve upstream PCP redistribution for floating and quantized
            # inputs. Scales and token IDs must follow exactly the same order.
            group = get_pcp_group()
            hidden_states = group.all_gather(hidden_states, dim=0)
            if router_logits is not None:
                router_logits = group.all_gather(router_logits, dim=0)
            extras = [group.all_gather(tensor, dim=0) for tensor in extras]

        if input_ids is not None:
            input_ids = extras[-1]
        if quantized:
            hidden_states = (hidden_states, extras[0], compute_dtype)
        return hidden_states, router_logits, input_ids

    # [ILU override] _maybe_combine — delta: guard with
    # _kernel_handles_own_dispatch.
    def _maybe_combine(
        self,
        shared_output: torch.Tensor | None,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor | None, torch.Tensor]:
        if (
            self.do_naive_dispatch_combine
            and not self._kernel_handles_own_dispatch
            and not self._ilu_hier_ep_combine
        ):
            hidden_states = get_ep_group().combine(
                hidden_states, self.moe_config.is_sequence_parallel
            )

        if self._needs_pcp_dispatch_combine:
            hidden_states = get_pcp_group().reduce_scatter(hidden_states, dim=0)

        if shared_output is not None:
            return shared_output, hidden_states
        else:
            return hidden_states

    # [ILU override] _maybe_apply_routed_scale_to_output — delta: FP16 uses
    # shared_experts_scaling_factor instead of dividing fused_output (avoids
    # FP16 overflow).
    def _maybe_apply_routed_scale_to_output(
        self,
        shared_output: torch.Tensor | None,
        fused_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        assert fused_output.dtype in (self.moe_config.in_dtype, torch.float32)
        if shared_output is not None and fused_output.dtype == torch.float16:
            shared_output = shared_output * self.shared_experts_scaling_factor
        if self._is_unquantized_fused_moe_method():
            fused_output = fused_output * self.routed_experts._ilu_output_scale
        if (
            shared_output is not None
            and getattr(self, "_ilu_defer_shared_add", False)
            and self.moe_config.tp_size == 1
            # Expert TP is always 1 under EP; exclude attention TP > 1 so
            # un-reduced TP-partial shared_output still gets TP all-reduced.
            and (
                not self.moe_config.moe_parallel_config.use_ep
                or self.moe_config.ep_size == self.moe_config.dp_size
            )
            and not self._has_routed_output_transform()
            and not isinstance(getattr(self, "router", None), ZeroExpertRouter)
            and shared_output.shape == fused_output.shape
            and shared_output.dtype == fused_output.dtype
            and shared_output.is_contiguous()
            and fused_output.is_contiguous()
        ):
            self._ilu_deferred_shared_output = shared_output
            logger.info_once(
                "IluMoERunner: deferring shared_output add into next layer fused_add_rms_norm_fp8_quant"
            )
            return None, fused_output
        return shared_output, fused_output

    def _has_routed_output_transform(self) -> bool:
        return getattr(self, "routed_output_transform", None) is not None

    # [ILU override] do_naive_dispatch_combine — delta: drop the
    # supports_internal_mk check; Iluvatar kernels do not yet implement
    # internal MK dispatch.
    @property
    def do_naive_dispatch_combine(self) -> bool:
        return self.moe_config.dp_size > 1

    # [ILU override] _kernel_handles_own_dispatch (new property) — delta:
    # after elastic-EP scale-up, the quant method may be wrapped into a
    # FusedMoEModularMethod whose kernel does its own DP/EP dispatch/combine.
    # Monolithic Iluvatar W16A16 layers are excluded.
    @property
    def _kernel_handles_own_dispatch(self) -> bool:
        from vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_elastic_ep import (  # noqa: E501
            ilu_kernel_handles_own_dispatch,
        )

        return ilu_kernel_handles_own_dispatch(self._quant_method)

    # ------------------------------------------------------------------
    # [ILU addition] fused EP combine — collective launch reduction
    # ------------------------------------------------------------------
    # On the AG/RS naive DP+EP path the community schedule costs five
    # collective launches per MoE layer. Feat's runner still owns PCP
    # all-gather and the fused-norm-quant tuple path, so this fast path
    # is rewritten against those contracts rather than the 0.30 runner:
    #
    #   * all-gather only hidden_states (and input_ids if hash routing)
    #   * recompute the gate after the gather
    #   * fold this rank's shared-expert partial into its DP rows
    #   * one EP all-reduce replaces DP reduce-scatter + TP all-reduce
    #
    # PCP, SP, elastic EP, EPLB and kernels that already reduce stay on
    # the community schedule. Opt in with ``VLLM_ILU_FUSE_EP_COMBINE=1``.
    @property
    def _ilu_fused_ep_combine_eligible(self) -> bool:
        cached = self.__dict__.get("_ilu_fused_ep_combine_eligible_cached")
        if cached is None:
            cached = self._ilu_compute_fused_ep_combine_eligible()
            self.__dict__["_ilu_fused_ep_combine_eligible_cached"] = cached
        return cached

    @property
    def _ilu_fused_ep_combine(self) -> bool:
        return (
            bool(envs.VLLM_ILU_FUSE_EP_COMBINE) and self._ilu_fused_ep_combine_eligible
        )

    def _ilu_compute_fused_ep_combine_eligible(self) -> bool:
        """Config-only eligibility check, evaluated once on first forward."""
        moe = self.moe_config
        reasons: list[str] = []
        if getattr(self, "_ilu_elastic_ep", False):
            reasons.append("elastic_ep")
        if getattr(getattr(moe, "moe_parallel_config", None), "enable_eplb", False):
            reasons.append("eplb")
        if not self.do_naive_dispatch_combine:
            reasons.append("not_naive_dispatch_combine")
        if self._kernel_handles_own_dispatch:
            reasons.append("kernel_owns_dispatch")
        if getattr(self, "_fused_output_is_reduced", False):
            reasons.append("fused_output_already_reduced")
        if getattr(moe, "ep_size", 1) <= 1:
            reasons.append(f"ep_size={getattr(moe, 'ep_size', 1)}")
        if getattr(moe, "is_sequence_parallel", False):
            reasons.append("sequence_parallel")
        if getattr(moe, "pcp_size", 1) != 1:
            reasons.append(f"pcp_size={getattr(moe, 'pcp_size', 1)}")
        if getattr(self, "gate", None) is None:
            reasons.append("no_gate")
        if moe.in_dtype == torch.float16:
            reasons.append("fp16_shared_scaling")
        if self._is_unquantized_fused_moe_method():
            reasons.append("unquantized_output_scale")
        if getattr(self, "routed_output_transform", None) is not None:
            reasons.append("routed_output_transform")
        if getattr(moe, "skip_final_all_reduce", False):
            reasons.append("skip_final_all_reduce")
        if isinstance(getattr(self, "router", None), ZeroExpertRouter):
            reasons.append("zero_expert_router")
        if getattr(self, "is_monolithic", False):
            reasons.append("monolithic_quant_method")

        enabled = not reasons
        logger.debug(
            "ILU fused EP combine eligible: %s%s",
            "yes" if enabled else "no",
            "" if enabled else " (" + ", ".join(reasons) + ")",
        )
        return enabled

    def _ilu_is_all_ranks_decode_only(self) -> bool:
        """Unified decode-only predicate shared across warmup, capture, and replay."""
        forward_context = get_forward_context()
        metadata = getattr(forward_context, "dp_metadata", None)
        return metadata is not None and bool(metadata.all_ranks_decode_only)

    def _ilu_shared_experts_reduces_results(self) -> bool:
        """True if ``_shared_experts._layer`` performs its own TP collective."""
        if self._shared_experts is None:
            return False
        layer = getattr(self._shared_experts, "_layer", None)
        if layer is None:
            return False
        if (
            getattr(layer, "reduce_results", False) is True
            or getattr(layer, "gather_output", False) is True
        ):
            return True
        if isinstance(layer, torch.nn.Module):
            for mod in layer.modules():
                if (
                    getattr(mod, "reduce_results", False) is True
                    or getattr(mod, "gather_output", False) is True
                ):
                    return True
            return False
        down_proj = getattr(layer, "down_proj", None)
        return getattr(down_proj, "reduce_results", False) is True

    def _ilu_resolve_ep_rs_tp_ag(self, sizes: list[int]):
        """Delegate EP/TP RS+AG topology and communicator selection to ilu_fused_moe_ep."""
        if not envs.VLLM_ILU_MOE_EP_RS_TP_AG:
            return False, None, None
        cache = self.__dict__.setdefault("_ilu_rs_ag_topo_cache", {})
        groups = resolve_ep_rs_tp_ag_groups(
            sizes,
            get_dp_group().rank_in_group,
            get_tp_group(),
            get_ep_group(),
            topo_cache=cache,
        )
        if groups is None:
            return False, None, None
        return True, groups[0], groups[1]

    def _ilu_can_use_packed_int8_decode(
        self,
        hidden_states: torch.Tensor | tuple,
        input_ids: torch.Tensor | None,
        sizes: list[int],
        decode_only: bool,
    ) -> bool:
        routed_tensor = (
            hidden_states[-1] if isinstance(hidden_states, tuple) else hidden_states
        )
        if not (
            envs.VLLM_ILU_MOE_PACKED_INT8_DECODE
            and decode_only
            and not self._fse_fuse_gate
            and not envs.VLLM_MOE_SKIP_PADDING
            and isinstance(routed_tensor, torch.Tensor)
            and routed_tensor.dtype == torch.bfloat16
            and 18 <= sum(sizes) <= PACKED_INT8_DECODE_MAX_TOKENS
            and all(18 <= s <= PACKED_INT8_DECODE_MAX_TOKENS for s in sizes)
            and getattr(self.routed_experts, "expert_map", None) is not None
            and self.routed_experts.custom_routing_function is None
            and not (input_ids is not None and self._ilu_router_reads_input_ids)
        ):
            return False
        can_use = getattr(self._quant_method, "can_use_packed_int8_decode", None)
        if callable(can_use):
            return bool(can_use(self.routed_experts, routed_tensor.shape[1]))
        return False

    def _ilu_should_use_fused_ep_combine(
        self,
        hidden_states: torch.Tensor | tuple,
        input_ids: torch.Tensor | None,
    ) -> bool:
        """Route to fused EP combine when globally enabled or decode fastpaths match."""
        if self._ilu_fused_ep_combine:
            return True
        if not (envs.VLLM_ILU_MOE_PACKED_INT8_DECODE or envs.VLLM_ILU_MOE_EP_RS_TP_AG):
            return False
        if not self._ilu_fused_ep_combine_eligible:
            return False
        if not is_forward_context_available():
            return False
        decode_only = self._ilu_is_all_ranks_decode_only()
        if not decode_only:
            return False
        sizes = self._ilu_dp_chunk_sizes()
        if self._ilu_can_use_packed_int8_decode(
            hidden_states, input_ids, sizes, decode_only
        ):
            return True
        use_rs_ag, _, _ = self._ilu_resolve_ep_rs_tp_ag(sizes)
        return use_rs_ag

    def _ilu_dp_chunk_sizes(self) -> list[int]:
        """Per-DP-rank token counts, readable outside the SP context.

        Sequence parallelism is rejected by the eligibility check, so
        ``num_tokens_across_dp_cpu`` is the chunk list all-gatherv uses.
        """
        # Eligibility already rejects sequence parallelism.
        dp_metadata = get_forward_context().dp_metadata
        assert dp_metadata is not None
        return dp_metadata.num_tokens_across_dp_cpu.tolist()

    @property
    def _ilu_router_reads_input_ids(self) -> bool:
        """Whether ``input_ids`` still has to be put on the wire."""
        router = getattr(self, "router", None)
        return (
            getattr(router, "_hash_indices_table", None) is not None
            or getattr(router, "bias_vl", None) is not None
        )

    def _forward_impl_fused_ep_combine(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
        input_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """``_forward_impl`` with a 1-tensor DP gather (packed INT8 on decode),
        optional shared-expert AG overlap, and no DP combine (caller runs EP AR)."""
        dp_group = get_dp_group()
        sizes = self._ilu_dp_chunk_sizes()
        assert sizes[dp_group.rank_in_group] == hidden_states.shape[0], (
            f"{sizes[dp_group.rank_in_group]} != {hidden_states.shape[0]}"
        )
        decode_only = self._ilu_is_all_ranks_decode_only()
        use_packed_int8_decode = self._ilu_can_use_packed_int8_decode(
            hidden_states, input_ids, sizes, decode_only
        )
        packed_int8_prequant = (
            not use_packed_int8_decode
            and decode_only
            and not self._fse_fuse_gate
            and self._can_pack_int8_dispatch()
            and getattr(self._quant_method, "supports_prequantized_input", False)
            is True
        )

        # Do not overlap shared_experts with DP all_gatherv on aux stream when
        # shared_experts itself invokes a TP collective (reduce_results=True).
        shared_has_collective = (
            self._shared_experts is not None
            and get_tp_group().world_size > 1
            and self._ilu_shared_experts_reduces_results()
        )
        schedule_shared = (
            self._shared_experts is not None
            and not self._fse_fuse_gate
            and not shared_has_collective
            and (
                packed_int8_prequant
                or self._ag_shared_overlap_enabled
                or self._shared_routed_overlap_enabled
            )
        )
        local_shared_routed_overlap = (
            schedule_shared
            and not packed_int8_prequant
            and self._shared_routed_overlap_enabled
        )

        if packed_int8_prequant:
            assert self.gate is not None
            router_logits, _ = self.gate(hidden_states)
            quant_hidden = self._prepare_routed_input(
                hidden_states, shared_experts_input, fp8=False
            )
            shared_experts_input = self._shared_input_for_int8(
                shared_experts_input, quant_hidden, hidden_states, schedule_shared
            )
            hidden_states = quant_hidden

        with self._sequence_parallel_context():
            assert self.gate is not None
            stream = None
            if schedule_shared:
                stream = self._shared_experts.begin_dispatch(
                    shared_experts_input,
                    overlap=(
                        self._ag_shared_overlap_enabled
                        if packed_int8_prequant
                        else True
                    ),
                )
            if use_packed_int8_decode:
                from vllm_iluvatar.model_executor.layers.fused_moe.ilu_int8_packed_prefill_dispatch import (  # noqa: E501
                    pack_routed_rows,
                    unpack_routed_metadata,
                )

                local_logits, _ = self.gate(hidden_states)
                local_tw, local_ti = self.router.select_experts(
                    hidden_states=hidden_states,
                    router_logits=local_logits,
                    topk_indices_dtype=torch.int32,
                    input_ids=None,
                )
                packed = pack_routed_rows(hidden_states, local_tw, local_ti)
                gathered_pkt = dp_group.all_gatherv(packed.packet, dim=0, sizes=sizes)
                topk_weights, topk_ids = unpack_routed_metadata(
                    gathered_pkt, hidden_states.shape[1], local_ti.shape[1]
                )
                shared_output = (
                    self._shared_experts.end_dispatch(stream)
                    if schedule_shared and not local_shared_routed_overlap
                    else None
                )
                logger.info_once(
                    "MoERunner phase=decode, packed_int8_ag=True, ep_rs_tp_ag=%s, "
                    "shared_overlap=%s, shared_routed_overlap=%s",
                    envs.VLLM_ILU_MOE_EP_RS_TP_AG,
                    self._ag_shared_overlap_enabled,
                    local_shared_routed_overlap,
                )
                shared_output, fused_output = self._apply_quant_method(
                    hidden_states=(
                        gathered_pkt,
                        packed.layout.scale_offset,
                        hidden_states.dtype,
                    ),
                    router_logits=local_logits,
                    shared_experts_input=shared_experts_input,
                    input_ids=None,
                    shared_output=shared_output,
                    shared_experts_overlapping=local_shared_routed_overlap,
                    pre_routed=(topk_weights, topk_ids),
                )
                if local_shared_routed_overlap:
                    shared_output = self._shared_experts.end_dispatch(stream)
            elif packed_int8_prequant:
                hidden_states, router_logits, input_ids = self._dispatch_packed_int8(
                    hidden_states, router_logits, input_ids
                )
                shared_output = (
                    self._shared_experts.end_dispatch(stream)
                    if schedule_shared
                    else None
                )
                with _gathered_router_padding(get_forward_context(), dp_group, sizes):
                    shared_output, fused_output = self._apply_quant_method(
                        hidden_states=hidden_states,
                        router_logits=router_logits,
                        shared_experts_input=shared_experts_input,
                        input_ids=input_ids,
                        shared_output=shared_output,
                    )
            else:
                if input_ids is not None and self._ilu_router_reads_input_ids:
                    hidden_states, input_ids = dp_group.all_gatherv(
                        [hidden_states, input_ids], dim=0, sizes=sizes
                    )
                else:
                    hidden_states = dp_group.all_gatherv(
                        hidden_states, dim=0, sizes=sizes
                    )
                    input_ids = None
                shared_output = (
                    self._shared_experts.end_dispatch(stream)
                    if schedule_shared and not local_shared_routed_overlap
                    else None
                )

                if self._fse_fuse_gate:
                    self._maybe_fuse_gate_weights()
                    router_logits = F.linear(hidden_states, self._combined_gate_weight)
                else:
                    router_logits, _ = self.gate(hidden_states)

                with _gathered_router_padding(get_forward_context(), dp_group, sizes):
                    shared_output, fused_output = self._apply_quant_method(
                        hidden_states=hidden_states,
                        router_logits=router_logits,
                        shared_experts_input=shared_experts_input,
                        input_ids=input_ids,
                        shared_output=shared_output,
                        shared_experts_overlapping=local_shared_routed_overlap,
                    )
                if local_shared_routed_overlap:
                    shared_output = self._shared_experts.end_dispatch(stream)

        assert not isinstance(fused_output, UnfinalizedMoEOutput), (
            "fused EP combine requires a materialized routed output"
        )
        return shared_output, fused_output

    def _forward_fused_ep_combine(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        """``forward`` tail with RS(DP) + AR(TP) folded into AR(EP)."""
        if shared_experts_input is None:
            hidden_states, shared_experts_input = self.apply_routed_input_transform(
                hidden_states
            )

        # Tuple shared input from fused norm-quant has no ``.shape[-1]``.
        pad_input = (
            None if isinstance(shared_experts_input, tuple) else shared_experts_input
        )
        hidden_states, og_hidden_dim_pre_xform, og_hidden_dim_post_xform = (
            self._maybe_pad_hidden_states(
                pad_input,
                hidden_states,
            )
        )

        result = self._forward_entry(
            hidden_states,
            router_logits,
            shared_experts_input,
            input_ids,
            self._encode_layer_name(),
            self.moe_config.hidden_dim_unpadded
            if self._quant_method.has_unpadded_output
            else 0,
        )

        shared_output, fused_output = _unpack(result)
        fused_output = cast(torch.Tensor, fused_output)

        if og_hidden_dim_pre_xform is not None:
            fused_output = fused_output[..., :og_hidden_dim_pre_xform]
        fused_output = fused_output.contiguous()

        sizes = self._ilu_dp_chunk_sizes()
        dp_group = get_dp_group()
        dp_rank = dp_group.rank_in_group
        tp_group = get_tp_group()
        tp_size = tp_group.world_size
        local_tokens = sizes[dp_rank]
        start = sum(sizes[:dp_rank])
        end = start + local_tokens
        assert fused_output.shape[0] == sum(sizes), (
            f"{fused_output.shape[0]} != {sum(sizes)}"
        )

        use_rs_ag, ep_ixfd_group, tp_ixfd_group = self._ilu_resolve_ep_rs_tp_ag(sizes)
        shared_already_reduced = (
            shared_output is not None
            and tp_size > 1
            and self._ilu_shared_experts_reduces_results()
        )
        if use_rs_ag:
            if shared_output is not None and not shared_already_reduced:
                fused_output[start:end] += shared_output
            shard = fused_output.new_empty(
                (local_tokens // tp_size, *fused_output.shape[1:])
            )
            ixfd.reduce_scatter_tensor(
                shard, fused_output, group=ep_ixfd_group, async_op=True
            )
            result = fused_output.new_empty((local_tokens, *fused_output.shape[1:]))
            ixfd.all_gather_into_tensor(
                result, shard, group=tp_ixfd_group, async_op=True
            )
            if shared_already_reduced:
                result = result + shared_output
        elif envs.VLLM_ILU_FUSE_EP_COMBINE:
            if shared_output is not None and not shared_already_reduced:
                fused_output[start:end] += shared_output
            fused_output = get_ep_group().all_reduce(fused_output)
            result = fused_output[start:end]
            if shared_already_reduced:
                result = result + shared_output
        else:
            result = dp_group.reduce_scatterv(fused_output, dim=0, sizes=sizes)
            if shared_output is not None and not shared_already_reduced:
                result = result + shared_output
            if tp_size > 1:
                result = tp_group.all_reduce(result)
            if shared_already_reduced:
                result = result + shared_output

        if og_hidden_dim_post_xform is not None:
            result = result[..., :og_hidden_dim_post_xform]
        return result

    # ------------------------------------------------------------------
    # [ILU addition] hierarchical EP combine (TP-RS -> DP-RS -> TP-AG)
    # ------------------------------------------------------------------
    # Reduces routed (+ shared) partials along hidden_dim inside the fast
    # intra-node TP/PXB island first, cutting cross-node DP reduce-scatter
    # traffic by TPx (8x on TP8, 16x on TP16), then all-gathers along
    # hidden_dim inside TP. Composes with packed INT8 decode AG dispatch
    # and shared-expert overlap. Opt in with ``VLLM_ILU_HIER_EP_COMBINE=1``.
    @property
    def _ilu_hier_ep_combine(self) -> bool:
        cached = self.__dict__.get("_ilu_hier_ep_combine_cached")
        if cached is None:
            cached = self._ilu_compute_hier_ep_combine()
            self.__dict__["_ilu_hier_ep_combine_cached"] = cached
        return cached

    def _ilu_compute_hier_ep_combine(self) -> bool:
        if not ilu_envs.VLLM_ILU_HIER_EP_COMBINE or self._ilu_fused_ep_combine:
            return False

        moe = self.moe_config
        tp_size = get_tp_group().world_size
        reasons: list[str] = []
        if tp_size <= 1:
            reasons.append(f"tp_size={tp_size}")
        if getattr(moe, "dp_size", 1) <= 1:
            reasons.append(f"dp_size={getattr(moe, 'dp_size', 1)}")
        if getattr(moe, "ep_size", 1) != getattr(moe, "dp_size", 1) * tp_size:
            reasons.append("ep_ne_dp_x_tp")
        if getattr(moe, "hidden_dim", 0) % tp_size != 0:
            reasons.append("hidden_not_div_tp")
        if getattr(self, "_ilu_elastic_ep", False):
            reasons.append("elastic_ep")
        if getattr(getattr(moe, "moe_parallel_config", None), "enable_eplb", False):
            reasons.append("eplb")
        if not self.do_naive_dispatch_combine:
            reasons.append("not_naive_dispatch_combine")
        if self._kernel_handles_own_dispatch:
            reasons.append("kernel_owns_dispatch")
        if getattr(self, "_fused_output_is_reduced", False):
            reasons.append("fused_output_already_reduced")
        if getattr(moe, "is_sequence_parallel", False):
            reasons.append("sequence_parallel")
        if getattr(moe, "pcp_size", 1) != 1:
            reasons.append(f"pcp_size={getattr(moe, 'pcp_size', 1)}")
        if moe.in_dtype == torch.float16:
            reasons.append("fp16_shared_scaling")
        if self._is_unquantized_fused_moe_method():
            reasons.append("unquantized_output_scale")
        if getattr(self, "routed_output_transform", None) is not None:
            reasons.append("routed_output_transform")
        if getattr(moe, "skip_final_all_reduce", False):
            reasons.append("skip_final_all_reduce")
        if isinstance(getattr(self, "router", None), ZeroExpertRouter):
            reasons.append("zero_expert_router")
        if getattr(self, "is_monolithic", False):
            reasons.append("monolithic_quant_method")

        enabled = not reasons
        if enabled:
            logger.info_once(
                "ILU hierarchical EP combine enabled (TP=%d, DP=%d, EP=%d)",
                tp_size,
                moe.dp_size,
                moe.ep_size,
            )
        else:
            logger.debug(
                "ILU hierarchical EP combine disabled (%s)", ", ".join(reasons)
            )
        return enabled

    def _forward_hier_ep_combine(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if shared_experts_input is None:
            hidden_states, shared_experts_input = self.apply_routed_input_transform(
                hidden_states
            )

        pad_input = (
            None if isinstance(shared_experts_input, tuple) else shared_experts_input
        )
        hidden_states, og_hidden_dim_pre_xform, og_hidden_dim_post_xform = (
            self._maybe_pad_hidden_states(pad_input, hidden_states)
        )

        result = self._forward_entry(
            hidden_states,
            router_logits,
            shared_experts_input,
            input_ids,
            self._encode_layer_name(),
            self.moe_config.hidden_dim_unpadded
            if self._quant_method.has_unpadded_output
            else 0,
        )

        shared_output, fused_output = _unpack(result)
        fused_output = cast(torch.Tensor, fused_output)
        assert not isinstance(fused_output, UnfinalizedMoEOutput), (
            "hierarchical EP combine requires a materialized routed output"
        )

        if og_hidden_dim_pre_xform is not None:
            fused_output = fused_output[..., :og_hidden_dim_pre_xform]
        fused_output = fused_output.contiguous()

        sizes = self._ilu_dp_chunk_sizes()
        dp_group = get_dp_group()
        tp_group = get_tp_group()
        dp_rank = dp_group.rank_in_group
        start = sum(sizes[:dp_rank])
        end = start + sizes[dp_rank]
        assert fused_output.shape[0] == sum(sizes), (
            f"{fused_output.shape[0]} != {sum(sizes)}"
        )

        shared_already_reduced = (
            shared_output is not None
            and tp_group.world_size > 1
            and self._ilu_shared_experts_reduces_results()
        )
        if shared_output is not None and not shared_already_reduced:
            fused_output[start:end] += shared_output

        # Step 1: Intra-island TP reduce-scatter along hidden dim -> [M_global, H/TP]
        rs_tp = tp_group.reduce_scatter(fused_output, dim=-1).contiguous()
        # Step 2: Cross-island DP reduce-scatter along token dim -> [M_dp, H/TP] (TPx less RDMA!)
        rs_dp = dp_group.reduce_scatterv(rs_tp, dim=0, sizes=sizes)
        # Step 3: Intra-island TP all-gather along hidden dim -> [M_dp, H]
        result = tp_group.all_gather(rs_dp, dim=-1)
        if shared_already_reduced:
            result = result + shared_output

        if og_hidden_dim_post_xform is not None:
            result = result[..., :og_hidden_dim_post_xform]
        return result
