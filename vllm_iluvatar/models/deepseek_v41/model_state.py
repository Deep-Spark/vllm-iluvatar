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
import vllm.envs as envs
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.models.deepseek_v41.nvidia.model_state import (
    DeepseekV41ModelState,
    ReplayAttnMetadata,
)
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.states import RequestState

# The kwarg the model reads when ``input_ids`` has been blanked. Not named
# ``input_ids``: the runner overwrites that key right after the merge.
logger = init_logger(__name__)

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


def prepare_dspark_ixmm_ll_decode(runner: Any) -> bool:
    """Initialize IXMM low-latency decode for an eligible DSpark draft model.

    Lives in DeepSeek-V4.1 model state rather than the shared ``IluWorker`` so
    DSpark-specific draft preparation stays model-scoped, executes before BS2
    runtime initialization, and also runs when ``VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK``
    is enabled standalone with BS2 disabled.
    """
    import vllm_iluvatar.envs as ilu_envs

    vllm_config = getattr(runner, "vllm_config", None)
    parallel = getattr(vllm_config, "parallel_config", None)
    if (
        parallel is None
        or not parallel.enable_expert_parallel
        or parallel.data_parallel_size <= 1
        or not ilu_envs.VLLM_ILU_V41_IXMM_LL_DECODE
        or not ilu_envs.VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK
    ):
        return False
    speculator = getattr(runner, "speculator", None)
    draft_model = getattr(speculator, "model", None)
    if not _is_dspark_v41_draft_model(draft_model, vllm_config):
        return False
    from vllm.distributed import get_ep_group, get_tp_group

    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
        prepare_model_decode,
    )

    prepare_model_decode(draft_model, get_ep_group(), get_tp_group())
    return True


class IluDeepseekV41ModelState(DeepseekV41ModelState):
    """V4.1 raw-token forwarding and optional producer-prefix lifecycle."""

    prefix_state = None
    prefill_replay = None

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        from .model import IluDeepseekV41Model
        from .prefill_replay import PrefillReplay

        target = getattr(getattr(model, "language_model", model), "model", None)
        if (
            type(target) is IluDeepseekV41Model
            and vllm_config.cache_config.swa_bounded_replay
        ):
            self.prefill_replay = target.prefill_replay = PrefillReplay.for_model(
                vllm_config, target
            )

    def configure_prefix_reuse(self, runner):
        from vllm_iluvatar.v1.worker.prefill_state.configuration import enabled

        if (
            envs.VLLM_ILU_V41_TARGET_VOCAB_GREEDY
            and not envs.VLLM_ILU_DP_VOCAB_GROUP_SIZE
        ):
            from .target_vocab import install_target_vocab

            install_target_vocab(runner)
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
            from vllm_iluvatar.v1.worker.prefill_state.producer import (
                ProducerPrefixState,
            )

            context = ProducerPrefixState(runner, models[0])
            models[0].producer_prefix_state = context
        else:
            from vllm_iluvatar.v1.worker.prefill_state.consumer import (
                ConsumerPrefixState,
            )

            context = ConsumerPrefixState(runner, models[0])
            models[0].consumer_prefix_state = context
        self.prefix_state = context
        return context

    def on_model_loaded(self, runner) -> None:
        prepare_dspark_ixmm_ll_decode(runner)

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        if self.prefill_replay is not None:
            params = new_req_data.sampling_params
            if (
                params is None
                or params.prompt_logprobs is not None
                or getattr(params, "prompt_logprob_token_ids", None) is not None
                or new_req_data.mm_features
                or new_req_data.prompt_embeds is not None
            ):
                self.prefill_replay.full_requests.add(new_req_data.req_id)
        if self.prefix_state is not None:
            self.prefix_state.add_request(req_index, new_req_data)

    def remove_request(self, req_id):
        if self.prefill_replay is not None:
            self.prefill_replay.full_requests.discard(req_id)
        if self.prefix_state is not None:
            self.prefix_state.remove_request(req_id)
        super().remove_request(req_id)

    def prepare_attn(
        self, input_batch, cudagraph_mode, block_tables, slot_mappings, *args, **kwargs
    ):
        if self.prefix_state is not None:
            self.prefix_state.prepare_attn(input_batch, block_tables, slot_mappings)
        replay = self.prefill_replay
        if replay is not None and cudagraph_mode == CUDAGraphMode.NONE:
            return self._prepare_prefill_replay(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                *args,
                **kwargs,
            )
        if (
            self.prefix_state is not None
            or cudagraph_mode != CUDAGraphMode.FULL
            or not envs.VLLM_ILU_V41_GROUPED_SWA
        ):
            return super().prepare_attn(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                *args,
                **kwargs,
            )
        return self._prepare_grouped_swa(
            input_batch, cudagraph_mode, block_tables, slot_mappings, *args, **kwargs
        )

    def _prepare_prefill_replay(
        self,
        batch,
        mode,
        tables,
        slots,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        metadata = super().prepare_attn(
            batch,
            mode,
            tables,
            slots,
            attn_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        replay = self.prefill_replay
        anchor = metadata[replay.first]
        anchor.prefill_replay = None
        if not for_capture and not ubatch_idx and model_specific_attn_metadata is None:
            anchor.prefill_replay = replay.prepare(
                self, batch, tables, slots, attn_groups, kv_cache_config
            )
            if anchor.prefill_replay is not None:
                logger.info_once(
                    "V4.1 eager prefill replay from layer %d: %d -> %d rows",
                    replay.cut,
                    batch.num_tokens,
                    anchor.prefill_replay.rows.numel(),
                )
        return metadata

    def _prepare_grouped_swa(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        prepare = super().prepare_attn

        def build(attn_groups, **_):
            return prepare(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture=for_capture,
                ubatch_idx=ubatch_idx,
                model_specific_attn_metadata=model_specific_attn_metadata,
            )

        n, t = input_batch.num_reqs, input_batch.num_tokens
        if (
            for_capture
            or ubatch_idx
            or n != input_batch.num_reqs_after_padding
            or t != input_batch.num_tokens_after_padding
            or not n
            or not t
            or input_batch.is_prefilling_np.any()
            or model_specific_attn_metadata is not None
            or self._replay is None
            or (
                self.supports_mm_inputs
                and self.encoder_cache is not None
                and self.model_config.is_mm_prefix_lm
            )
            or torch.cuda.is_current_stream_capturing()
        ):
            return build(attn_groups)
        from .grouped_swa import DecodeGroups, eligible_inputs
        from .sparse_mla import (
            IluDeepseekSparseSWAFlashMLAMetadataBuilder,
            IluDeepseekV41SparseSWAMetadataBuilder,
        )

        # The inherited V4.1 state writes replay starts into this stable buffer.
        # Always let it prepare the live anchor and handle prefix reuse itself.
        replay = ReplayAttnMetadata(self._replay_start[:n]) if self._replay[0] else None
        query_len = input_batch.max_query_len
        if query_len is None:
            query_len = input_batch.num_scheduled_tokens.max().item()
        # Capture and nonzero microbatches have already taken the parent path.
        # Causality comes from the live attention metadata built by the parent.
        frame = dict(
            num_reqs=n,
            num_tokens=t,
            max_query_len=query_len,
            query_start_loc_cpu=torch.from_numpy(
                input_batch.query_start_loc_np[: n + 1]
            ),
            query_start_loc_gpu=input_batch.query_start_loc[: n + 1],
            seq_lens=input_batch.seq_lens,
            slot_mappings=slot_mappings,
            block_tables=block_tables,
            attn_groups=attn_groups,
            kv_cache_config=kv_cache_config,
            model_specific_attn_metadata=replay,
            fast_prefill=input_batch.fast_prefill,
            rswa_prefix_lens=input_batch.prompt_lens,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            dcp_local_seq_lens_cpu_upper_bound=input_batch.dcp_local_seq_lens_cpu_upper_bound,
        )
        if not eligible_inputs(frame, ReplayAttnMetadata):
            return build(attn_groups)
        groups = getattr(self, "_grouped_swa", None)
        if (
            groups is None
            or groups.groups is not attn_groups
            or groups.topology != groups.group_signature(attn_groups)
        ):
            types = (
                IluDeepseekSparseSWAFlashMLAMetadataBuilder,
                IluDeepseekV41SparseSWAMetadataBuilder,
            )
            self._grouped_swa = groups = DecodeGroups(
                attn_groups,
                types,
                single_member_only=True,
                on_first_replay=lambda: logger.info(
                    "V4.1 native batched SWA metadata replay active"
                ),
            )
        return groups.run(build, frame)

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
