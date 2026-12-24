# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import vllm.envs as envs
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.logger import init_logger
from vllm.triton_utils import triton
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadataBuilder
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup

from .ops.replay import (
    _gather_lookback_kernel,
    _pad_replayed_slots_kernel,
    _prepare_swa_slots_kernel,
)

logger = init_logger(__name__)


class ReplayAttnMetadata(ModelSpecificAttnMetadata):
    """Hands the batch's replay starts to the sliding-window builders."""

    def __init__(self, replay_start: torch.Tensor, prepared_builders=()) -> None:
        self.replay_start = replay_start
        self.prepared_builders = prepared_builders

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        if attn_metadata_builder in self.prepared_builders:
            return {
                "replay_start": self.replay_start[:num_reqs],
                "prepared_swa_slots": True,
            }
        if isinstance(attn_metadata_builder, DeepseekSparseSWAMetadataBuilder):
            return {"replay_start": self.replay_start[:num_reqs]}
        return {}


class DeepseekV41ModelState(DefaultModelState):
    """DefaultModelState plus the engram lookback window and SWA bounded replay.

    The engram n-gram hash needs the ids of the ``depth`` tokens preceding
    each request's chunk start (see ``common/engram.py``). The runner keeps
    the full token history on device, so the window is gathered there every
    step: exact for prompt and generated tokens alike, whatever instance
    produced their KV.

    SWA bounded replay (``CacheConfig.swa_bounded_replay``) keeps the
    sliding-window KV out of prefix caching and rebuilds it after a prefix hit
    by recomputing the hit's last window; the scheduler tells each request the
    position from which it holds window KV (``NewRequestData.replay_start``).
    ``prepare_attn`` gathers those per batch, pads the replayed tokens' slots
    in the prefix-cacheable groups so the cached KV stays as is, and hands the
    starts to the sliding-window metadata builders, whose kernels read no
    window KV below them.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ):
        super().__init__(vllm_config, model, encoder_cache, device)
        depth = model.token_lookback_depth
        self.lookback_token_ids: torch.Tensor | None = None
        if depth > 0:
            # Persistent so a captured graph can read it on replay.
            self.lookback_token_ids = torch.full(
                (self.max_num_reqs, depth), -1, dtype=torch.int32, device=device
            )

        # Per request state index; batches gather from it (see prepare_attn).
        from .config import (
            dsv41_decode_attn_opt_enabled,
            is_decode_target_501_config,
        )

        self._batch_swa_slots = (
            dsv41_decode_attn_opt_enabled() and is_decode_target_501_config(vllm_config)
        )
        self._swa_plan_groups = None
        self._replay_start_np = np.zeros(self.max_num_reqs, dtype=np.int32)
        self._replay_start = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self._replay_start_staging = UvaBufferPool(
            self.max_num_reqs, torch.int32, max_concurrency=4
        )
        # The replay window and the indices of the prefix-cacheable groups, from
        # the KV cache config on first use; None until then.
        self._replay: tuple[int, torch.Tensor] | None = None

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        self._replay_start_np[req_index] = new_req_data.replay_start

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        window = self.lookback_token_ids
        if window is None:
            return model_inputs
        all_token_ids = req_states.all_token_ids.gpu
        depth = window.shape[1]
        _gather_lookback_kernel[(window.shape[0],)](
            window,
            input_batch.idx_mapping,
            req_states.num_computed_tokens.gpu,
            all_token_ids,
            all_token_ids.stride(0),
            input_batch.idx_mapping.shape[0],
            DEPTH=depth,
            BLOCK_DEPTH=triton.next_power_of_2(depth),
        )
        model_inputs["lookback_token_ids"] = window
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if self.lookback_token_ids is not None:
            # The captured graph reads this buffer; replays refill it in place.
            self.lookback_token_ids.fill_(-1)
            model_inputs["lookback_token_ids"] = self.lookback_token_ids
        return model_inputs

    def _swa_slot_builders(self, attn_groups):
        from .sparse_mla import IluDeepseekSparseSWAFlashMLAMetadataBuilder

        # The slot kernel dereferences raw pointers before DecodeGroups can
        # check its own cache. Revalidate even if the group list is unchanged.
        new_groups = self._swa_plan_groups is not attn_groups
        if new_groups or envs.VLLM_ILU_V41_GROUPED_SWA:
            entries = []
            builders = set()
            builder_ids = []
            for group_id, groups in enumerate(attn_groups):
                if len(groups) != 1:
                    continue
                builder = groups[0].get_metadata_builder(0)
                if type(builder) is not IluDeepseekSparseSWAFlashMLAMetadataBuilder:
                    continue
                if builder in builders:
                    # The builder's output would be shared by two groups.
                    return ()
                builders.add(builder)
                builder_ids.append(id(builder))
                entries.append(
                    (
                        group_id,
                        builder.block_size,
                        builder._valid_slots.data_ptr(),
                        builder.is_valid_token.data_ptr(),
                    )
                )
            signature = (builder_ids, entries)
            if new_groups or self._swa_slot_signature != signature:
                self._swa_slot_plan = torch.tensor(
                    entries, device=self.device, dtype=torch.int64
                )
                self._swa_builders = builders
                self._swa_plan_groups = attn_groups
                self._swa_slot_signature = signature
                self._grouped_swa = None
        return self._swa_builders

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        if self._replay is None:
            specs = [group.kv_cache_spec for group in kv_cache_config.kv_cache_groups]
            self._replay = (
                max(spec.prefix_replay_tokens for spec in specs),
                torch.tensor(
                    [i for i, spec in enumerate(specs) if spec.prefix_cacheable],
                    dtype=torch.int32,
                    device=self.device,
                ),
            )
        window, cacheable_groups = self._replay
        prepared = ()
        grouped_slot_plan = None
        if window:
            num_reqs = input_batch.num_reqs
            # Decode rows sit above the hit, so only prefills carry a replay
            # start; dummy batches (captures, profiling) carry none.
            replay_start_np = np.where(
                input_batch.is_prefilling_np[:num_reqs],
                self._replay_start_np[input_batch.idx_mapping_np[:num_reqs]],
                0,
            ).astype(np.int32)
            replay_start = self._replay_start_staging.copy_to_gpu(
                replay_start_np, out=self._replay_start[:num_reqs]
            )
            if replay_start_np.any():
                # The replayed tokens rebuild window KV only: their slots in the
                # prefix-cacheable groups are padded so the cached KV stays as is.
                _pad_replayed_slots_kernel[(num_reqs,)](
                    slot_mappings,
                    slot_mappings.stride(0),
                    cacheable_groups,
                    input_batch.query_start_loc,
                    input_batch.positions,
                    replay_start,
                    window,
                    PAD_SLOT_ID,
                    NUM_GROUPS=cacheable_groups.numel(),
                    BLOCK=1024,
                )
            assert model_specific_attn_metadata is None
            bs2_prepared: list[Any] = []
            from .bs2 import bs2_enabled

            if (
                bs2_enabled()
                and not for_capture
                and ubatch_idx == 0
                and cudagraph_mode == CUDAGraphMode.FULL
                and input_batch.num_reqs == 2
                and input_batch.num_reqs_after_padding == 2
                and input_batch.num_tokens_after_padding == 12
                and slot_mappings.ndim == 2
                and slot_mappings.size(1) >= 12
                and slot_mappings.stride(1) == 1
            ):
                max_q_len = (
                    int(input_batch.max_query_len)
                    if input_batch.max_query_len is not None
                    else int(input_batch.num_scheduled_tokens.max().item())
                )
                if max_q_len == 6:
                    from vllm.v1.attention.backend import CommonAttentionMetadata

                    from .bs2.attention import try_swa_page_spans

                    qsl_cpu = torch.from_numpy(input_batch.query_start_loc_np[:3])
                    max_seq_len = int(
                        input_batch.seq_lens_cpu_upper_bound[:2].max().item()
                    )
                    slots_bs2 = (
                        slot_mappings[:, :12]
                        if slot_mappings.size(1) > 12
                        else slot_mappings
                    )
                    cm_stub = CommonAttentionMetadata(
                        query_start_loc=input_batch.query_start_loc[:3],
                        query_start_loc_cpu=qsl_cpu,
                        seq_lens=input_batch.seq_lens[:2],
                        max_seq_len=max_seq_len,
                        num_reqs=2,
                        num_actual_tokens=12,
                        max_query_len=6,
                        block_table_tensor=block_tables[0],
                        slot_mapping=slots_bs2[0],
                        causal=True,
                    )
                    replay_probe = ReplayAttnMetadata(replay_start)
                    n_prep = try_swa_page_spans(
                        attn_groups,
                        ubatch_idx,
                        cm_stub,
                        slots_bs2,
                        list(block_tables),
                        True,
                        replay_probe,
                    )
                    if n_prep >= 2:
                        for gi in range(n_prep):
                            for ag in attn_groups[gi]:
                                b = ag.get_metadata_builder(ubatch_idx)
                                b._iv11_bs2_swa_spans_ready = True
                                bs2_prepared.append(b)
                        model_specific_attn_metadata = ReplayAttnMetadata(
                            replay_start, set(bs2_prepared)
                        )
                        try:
                            return super().prepare_attn(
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
                        finally:
                            for b in bs2_prepared:
                                b._iv11_bs2_swa_spans_ready = False
            if (
                self._batch_swa_slots
                and not for_capture
                and ubatch_idx == 0
                and cudagraph_mode == CUDAGraphMode.FULL
                and slot_mappings.ndim == 2
                and slot_mappings.stride(1) == 1
                and slot_mappings.shape[1]
            ):
                prepared = self._swa_slot_builders(attn_groups)
            model_specific_attn_metadata = ReplayAttnMetadata(replay_start, prepared)
        prepare = super().prepare_attn

        def build(attn_groups, **_):
            if prepared:
                slot_plan = self._swa_slot_plan
                if grouped_slot_plan is not None and attn_groups is groups.filtered:
                    # NativeRefresh writes the slots for the skipped builders.
                    slot_plan = grouped_slot_plan
                num_tokens = slot_mappings.shape[1]
                _prepare_swa_slots_kernel[
                    (slot_plan.shape[0], triton.cdiv(num_tokens, 64))
                ](
                    slot_mappings,
                    slot_mappings.stride(0),
                    slot_plan,
                    num_tokens,
                    BLOCK=64,
                )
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

        # Only the target's FULL decode path above prepares slots. Prefix-state
        # bookkeeping has already run once, outside this builder. Mixed P21
        # frames and their internal metadata rebuilds must still use all groups.
        if (
            not prepared
            or not envs.VLLM_ILU_V41_GROUPED_SWA
            or getattr(getattr(self, "prefix_state", None), "_p21_builder_scope", False)
        ):
            return build(attn_groups)
        n, t = input_batch.num_reqs, input_batch.num_tokens
        if (
            not n
            or not t
            or n != input_batch.num_reqs_after_padding
            or t != input_batch.num_tokens_after_padding
            or input_batch.is_prefilling_np[:n].any()
            or (
                self.supports_mm_inputs
                and self.encoder_cache is not None
                and self.model_config.is_mm_prefix_lm
            )
            or torch.cuda.is_current_stream_capturing()
        ):
            return build(attn_groups)
        from ...grouped_swa import DecodeGroups, eligible_inputs
        from .sparse_mla import IluDeepseekSparseSWAFlashMLAMetadataBuilder

        q = input_batch.max_query_len
        if q is None:
            q = input_batch.num_scheduled_tokens[:n].max().item()
        frame = {
            "num_reqs": n,
            "num_tokens": t,
            "max_query_len": q,
            "query_start_loc_cpu": torch.from_numpy(
                input_batch.query_start_loc_np[: n + 1]
            ),
            "query_start_loc_gpu": input_batch.query_start_loc[: n + 1],
            "seq_lens": input_batch.seq_lens,
            "slot_mappings": slot_mappings,
            "block_tables": block_tables,
            "attn_groups": attn_groups,
            "kv_cache_config": kv_cache_config,
            "model_specific_attn_metadata": model_specific_attn_metadata,
            "fast_prefill": input_batch.fast_prefill,
            "rswa_prefix_lens": input_batch.prompt_lens,
            "dcp_local_seq_lens": input_batch.dcp_local_seq_lens,
            "dcp_local_seq_lens_cpu_upper_bound": input_batch.dcp_local_seq_lens_cpu_upper_bound,
        }
        if not eligible_inputs(frame, ReplayAttnMetadata):
            return build(attn_groups)
        # Keep the first SWA builder live for the current token-to-request map.
        # DecodeGroups validates the frame's buffers before reusing its plan.
        groups = getattr(self, "_grouped_swa", None)
        if (
            groups is None
            or groups.groups is not attn_groups
            or groups.topology != groups.group_signature(attn_groups)
        ):
            self._grouped_swa = groups = DecodeGroups(
                attn_groups,
                (IluDeepseekSparseSWAFlashMLAMetadataBuilder,),
                single_member_only=True,
                on_first_replay=lambda: logger.info(
                    "V4.1 ivcore11 grouped SWA metadata replay active"
                ),
            )
            self._grouped_swa_slot_plan = None
            if groups.selected:
                skipped = {i for i, _, _ in groups.selected}
                _, entries = self._swa_slot_signature
                self._grouped_swa_slot_plan = torch.tensor(
                    [row for row in entries if row[0] not in skipped],
                    device=self.device,
                    dtype=torch.int64,
                )
        grouped_slot_plan = self._grouped_swa_slot_plan
        return groups.run(build, frame)
