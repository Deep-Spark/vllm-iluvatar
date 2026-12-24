# SPDX-License-Identifier: Apache-2.0
"""Iluvatar model state for DeepSeek-V4.1: raw token ids on every PP rank.

Corresponds to: vllm/models/deepseek_v41/nvidia/model_state.py

Target   : vllm.models.deepseek_v41.nvidia.model_state.DeepseekV41ModelState
Baseline : v0.30.1rc0
Why      : ``GPUModelRunner.execute_model`` blanks ``input_ids`` on every
           non-first PP rank (``model_inputs["input_ids"] = None``), which is
           fine for a model that only embeds on rank 0 but not for V4.1: each
           of the 40 MoE layers routes image tokens by ``gate.bias_vl``, and
           the engram layers hash the ids. With 40 layers over PP=8 those
           consumers sit on every stage -- engram layer 14 lands on stage 2 --
           so stages past the first either raise ("image-token MoE routing
           requires input_ids") or silently skip the engram contribution.
How      : pass the ids under a second name. The runner merges whatever
           ``prepare_inputs`` returns into the model kwargs *before* it blanks
           ``input_ids``, so a key of our own survives; the model falls back to
           it whenever ``input_ids`` is None. The ids are already resident on
           every rank (the input batch is built per rank), so nothing new goes
           on the wire.
Scope    : DeepSeek-V4.1 (text and vision) on any PP size; a no-op at PP=1,
           where ``input_ids`` is never blanked.
Remove   : when the runner keeps ``input_ids`` for models that declare
           ``requires_raw_input_tokens``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from vllm.logger import init_logger
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.states import RequestState

from .replay import DeepseekV41ModelState

logger = init_logger(__name__)

# The kwarg the model reads when ``input_ids`` has been blanked. Not named
# ``input_ids``: the runner overwrites that key right after the merge.
RAW_INPUT_IDS_KWARG = "raw_input_ids"


def _is_dspark_v41_draft_model(draft_model: Any, vllm_config: Any) -> bool:
    """Return True when ``draft_model`` is a DeepSeek-V4.1 DSpark draft model."""
    if draft_model is None:
        return False
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if spec_cfg is not None:
        use_dspark = getattr(spec_cfg, "use_dspark", None)
        is_dspark_spec = (
            bool(use_dspark())
            if callable(use_dspark)
            else getattr(spec_cfg, "method", None) == "dspark"
        )
        if not is_dspark_spec:
            return False
    cls_names = {cls.__name__ for cls in type(draft_model).__mro__}
    return bool(
        cls_names & {"IluDSparkV41DraftModel", "DSparkV41DraftModel", "CQDraftModel"}
    )


def ivcore11_decode_prepare_vote() -> tuple[bool, bool, bool]:
    """Return local ``(bs2, dspark_ixmm, replica_plan)`` flags for shared EP vote.

    Piggybacked onto ``prepare_model_decode``'s existing ``all_gather_object`` so
    the ``BS2=0, DSPARK=0, REPLICA=""`` off-state adds zero extra collectives
    while still detecting asymmetric rank flags without deadlocking.
    """
    import vllm_iluvatar.envs as ilu_envs

    from .bs2 import (
        bs2_dspark_ixmm_ll_decode_enabled,
        bs2_enabled,
        bs2_replica_plan_path,
    )

    local_bs2 = bool(bs2_enabled())
    return (
        local_bs2,
        bool(
            ilu_envs.VLLM_ILU_V41_IXMM_LL_DECODE and bs2_dspark_ixmm_ll_decode_enabled()
        ),
        bool(local_bs2 and bs2_replica_plan_path()),
    )


def prepare_dspark_ixmm_ll_decode(runner: Any) -> bool:
    """Collectively confirm DSpark IXMM LL decode enablement across EP, then init.

    Every rank in the EP group votes via ``all_gather_object`` BEFORE any rank
    returns early on env flags or draft-model detection, preventing peers from
    deadlocking inside ``prepare_model_decode()`` when switches/models differ.
    """
    import vllm_iluvatar.envs as ilu_envs

    from .bs2 import bs2_dspark_ixmm_ll_decode_enabled

    vllm_config = getattr(runner, "vllm_config", None)
    parallel = getattr(vllm_config, "parallel_config", None)
    if (
        parallel is None
        or not parallel.enable_expert_parallel
        or parallel.data_parallel_size <= 1
    ):
        return False

    speculator = getattr(runner, "speculator", None)
    draft_model = getattr(speculator, "model", None)
    local_ready = bool(
        ilu_envs.VLLM_ILU_V41_IXMM_LL_DECODE
        and bs2_dspark_ixmm_ll_decode_enabled()
        and _is_dspark_v41_draft_model(draft_model, vllm_config)
    )

    from vllm.distributed import get_ep_group, get_tp_group

    ep_group = get_ep_group()
    if dist.is_initialized() and getattr(ep_group, "cpu_group", None) is not None:
        votes: list[Any] = [None] * int(ep_group.world_size)
        dist.all_gather_object(votes, local_ready, group=ep_group.cpu_group)
        if not all(votes):
            if any(votes) and int(ep_group.rank_in_group) == 0:
                logger.warning(
                    "Skipping DSpark IXMM LL decode: inconsistent enablement across EP ranks (%s)",
                    votes,
                )
            return False
    elif not local_ready:
        return False

    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
        prepare_model_decode,
    )

    prepare_model_decode(draft_model, ep_group, get_tp_group())
    return True


class IluDeepseekV41ModelState(DeepseekV41ModelState):
    """V4.1 raw-token forwarding and optional producer-prefix lifecycle."""

    prefix_state = None

    def custom_sampler(self, sampler):
        from .bs2 import bs2_enabled, bs2_smem_topp_enabled

        if bs2_enabled() and bs2_smem_topp_enabled():
            self._wrap_sampler_bf16_smem_top_p(sampler)
        spec = self.vllm_config.speculative_config
        if spec is None or spec.rejection_sample_method != "fly":
            return super().custom_sampler(sampler)
        from .ops.fly_sampler import FlyRejectionSampler

        return sampler, FlyRejectionSampler(sampler, spec, self.device)

    @staticmethod
    def _wrap_sampler_bf16_smem_top_p(sampler) -> None:
        import functools

        if getattr(sampler, "_iv11_bs2_smem_topp_wrapped", False):
            return
        from .bs2.sampling import smem_top_p_eligible, try_bf16_smem_top_p

        orig_apply = sampler.apply_sampling_params

        @functools.wraps(orig_apply)
        def _bs2_apply_sampling_params(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            input_ids,
            expanded_local_pos,
            seq_lens_upper_bound_np,
            skip_top_k_top_p=False,
        ):
            if smem_top_p_eligible(sampler, logits, idx_mapping_np, skip_top_k_top_p):
                fast = try_bf16_smem_top_p(sampler, logits, expanded_idx_mapping)
                if fast is not None:
                    return fast
            return orig_apply(
                logits,
                expanded_idx_mapping,
                idx_mapping,
                idx_mapping_np,
                pos,
                input_ids,
                expanded_local_pos,
                seq_lens_upper_bound_np,
                skip_top_k_top_p=skip_top_k_top_p,
            )

        sampler.apply_sampling_params = _bs2_apply_sampling_params
        sampler._iv11_bs2_smem_topp_wrapped = True

    def _initialize_bs2_lifecycle(self, runner) -> None:
        get_model = getattr(runner, "get_model", None)
        model = get_model() if callable(get_model) else getattr(runner, "model", None)
        shared_votes = (
            getattr(model, "_ilu_decode_prepare_votes", None)
            if model is not None
            else None
        )
        if model is not None and hasattr(model, "_ilu_decode_prepare_votes"):
            delattr(model, "_ilu_decode_prepare_votes")

        # Exclude cluster-uniform roles/topologies where neither BS2
        # (TP=2/PP=1/DP=8/EP=16 decode) nor DSpark IXMM LL decode (EP + DP>1
        # decode) applies — e.g. PP8/DP1 kv_producer — BEFORE entering any
        # WORLD collective so ineligible configs add zero communication.
        vllm_config = getattr(runner, "vllm_config", None)
        parallel = getattr(vllm_config, "parallel_config", None)
        kv_transfer = getattr(vllm_config, "kv_transfer_config", None)
        kv_role = (
            getattr(kv_transfer, "kv_role", None) if kv_transfer is not None else None
        )
        if kv_role == "kv_producer":
            return
        if parallel is not None and (
            not getattr(parallel, "enable_expert_parallel", False)
            or int(getattr(parallel, "data_parallel_size", 1) or 1) <= 1
            or int(getattr(parallel, "pipeline_parallel_size", 1) or 1) != 1
        ):
            return

        local_vote = ivcore11_decode_prepare_vote()

        if dist.is_initialized():
            world_size = int(dist.get_world_size())
            if isinstance(shared_votes, list) and len(shared_votes) == world_size:
                # Reused from prepare_model_decode()'s existing EP vote: zero
                # extra collectives when all ranks agree everything is off.
                all_votes: list[Any] = shared_votes
            else:
                all_votes = [None] * world_size
                dist.all_gather_object(all_votes, local_vote)
        else:
            all_votes = [local_vote]

        bs2_votes = [
            bool(v[0]) if isinstance(v, tuple) and len(v) >= 3 else False
            for v in all_votes
        ]
        dspark_votes = [
            bool(v[1]) if isinstance(v, tuple) and len(v) >= 3 else False
            for v in all_votes
        ]
        replica_votes = [
            bool(v[2]) if isinstance(v, tuple) and len(v) >= 3 else False
            for v in all_votes
        ]

        # Fast-path off state: all ranks agreed BS2=0 and DSpark IXMM=0 -> skip
        # all specialized initialization and add zero extra collectives.
        if not any(bs2_votes) and not any(dspark_votes):
            return

        # 1. Confirm BS2 enablement uniformly across all ranks BEFORE branching
        #    into initialize_bs2_runtime() / attach_replica_controller().
        if any(bs2_votes) and not all(bs2_votes):
            raise RuntimeError(
                f"Inconsistent VLLM_ILU_DSV41_IVCORE11_BS2 across ranks: {bs2_votes}"
            )

        # 2. Collectively prepare DSpark IXMM LL decode BEFORE BS2 init when all
        #    ranks enabled it (even when BS2=0); warn and skip on mismatch.
        if all(dspark_votes):
            prepare_dspark_ixmm_ll_decode(runner)
        elif any(dspark_votes) and (
            not dist.is_initialized() or int(dist.get_rank()) == 0
        ):
            logger.warning(
                "Skipping DSpark IXMM LL decode: inconsistent enablement across ranks (%s)",
                dspark_votes,
            )

        if not all(bs2_votes):
            return

        from .bs2.runtime import initialize_bs2_runtime

        rt = initialize_bs2_runtime(runner)

        # 3. Only enter replica negotiation when at least one rank requested a
        #    replica plan (and all ranks already agreed BS2=1).
        if not any(replica_votes):
            return
        vllm_config = getattr(runner, "vllm_config", None)
        parallel = getattr(vllm_config, "parallel_config", None)
        if (
            parallel is not None
            and parallel.enable_expert_parallel
            and parallel.data_parallel_size > 1
            and dist.is_initialized()
        ):
            from vllm.distributed import get_ep_group

            from .bs2.replica import attach_replica_controller
            from .bs2.runtime import get_bs2_runtime

            ep_group = get_ep_group()
            if getattr(ep_group, "cpu_group", None) is not None:
                if rt is None:
                    rt = get_bs2_runtime()
                if rt.replica_controller is not None:
                    rt.replica_controller.close()
                    rt.replica_controller = None
                if model is not None:
                    rt.replica_controller = attach_replica_controller(model, ep_group)

    def on_model_loaded(self, runner) -> None:
        self._initialize_bs2_lifecycle(runner)

    def shutdown(self) -> None:
        from .bs2.runtime import get_bs2_runtime

        get_bs2_runtime().shutdown()

    def configure_prefix_reuse(self, runner):
        # Mainline gpu_worker.load_model() invokes configure_prefix_reuse() right
        # after prepare_model_decode(), keeping worker lifecycle zero-diff.
        self._initialize_bs2_lifecycle(runner)

        from vllm_iluvatar.v1.worker.prefill_state.configuration import enabled

        if not enabled(runner.vllm_config):
            return None
        from .model import IluDeepseekV41Model

        models = [
            m
            for m in runner.get_model().modules()
            if isinstance(m, IluDeepseekV41Model)
        ]
        if len(models) != 1:
            return None
        if runner.vllm_config.kv_transfer_config.kv_role == "kv_producer":
            from .pd.producer import (
                ProducerPrefixState,
            )

            context = ProducerPrefixState(runner, models[0])
            models[0].producer_prefix_state = context
        else:
            from .pd.consumer import (
                ConsumerPrefixState,
            )

            context = ConsumerPrefixState(runner, models[0])
            models[0].consumer_prefix_state = context
        orig_shutdown = getattr(context, "shutdown", None)
        if callable(orig_shutdown):
            import functools

            @functools.wraps(orig_shutdown)
            def _shutdown_with_bs2(*args, **kwargs):
                try:
                    self.shutdown()
                except Exception:
                    orig_shutdown(*args, **kwargs)
                    raise
                return orig_shutdown(*args, **kwargs)

            context.shutdown = _shutdown_with_bs2
        self.prefix_state = context
        return context

    def calibrate_available_memory(
        self, worker, measure_fn, *, fmt, prefill_producer: bool
    ) -> int:
        from .kvmem_calibration import calibrate_decode_available_memory

        return calibrate_decode_available_memory(
            worker, measure_fn, fmt=fmt, prefill_producer=prefill_producer
        )

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        if self.prefix_state is not None:
            self.prefix_state.add_request(req_index, new_req_data)

    def remove_request(self, req_id):
        if self.prefix_state is not None:
            self.prefix_state.remove_request(req_id)
        super().remove_request(req_id)

    def prepare_attn(
        self, input_batch, cudagraph_mode, block_tables, slot_mappings, *args, **kwargs
    ):
        if self.prefix_state is not None:
            self.prefix_state.prepare_attn(input_batch, block_tables, slot_mappings)
        return super().prepare_attn(
            input_batch, cudagraph_mode, block_tables, slot_mappings, *args, **kwargs
        )

    _dummy_input_ids: torch.Tensor | None = None

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        if self.prefix_state is not None:
            self.prefix_state.prepare_inputs(input_batch)
        model_inputs = super().prepare_inputs(input_batch, req_states)
        model_inputs[RAW_INPUT_IDS_KWARG] = input_batch.input_ids
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        # The dummy run reaches the same consumers, and an uninitialised id
        # would index the engram token map out of range. Zero is a real token.
        if self._dummy_input_ids is None:
            self._dummy_input_ids = torch.zeros(
                self.max_num_tokens, dtype=torch.int32, device=self.device
            )
        model_inputs[RAW_INPUT_IDS_KWARG] = self._dummy_input_ids[:num_tokens]
        return model_inputs
