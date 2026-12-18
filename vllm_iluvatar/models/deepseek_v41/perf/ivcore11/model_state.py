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
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.states import RequestState

from .replay import DeepseekV41ModelState

# The kwarg the model reads when ``input_ids`` has been blanked. Not named
# ``input_ids``: the runner overwrites that key right after the merge.
RAW_INPUT_IDS_KWARG = "raw_input_ids"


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
        from vllm_iluvatar.v1.sample.ops.bf16_top_p import eligible

        from .bs2.sampling import try_bf16_smem_top_p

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
            if eligible(sampler, logits, idx_mapping_np, skip_top_k_top_p):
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

    def on_model_loaded(self, runner) -> None:
        from vllm_iluvatar.models.deepseek_v41.model_state import (
            prepare_dspark_ixmm_ll_decode,
        )

        # Prepare DSpark IXMM LL decode before BS2 initialization (which packs
        # draft shared panels / context-KV) and even when BS2 is disabled.
        prepare_dspark_ixmm_ll_decode(runner)

        from .bs2 import bs2_enabled

        if not bs2_enabled():
            return
        from .bs2.runtime import initialize_bs2_runtime

        initialize_bs2_runtime(runner)

    def shutdown(self) -> None:
        from .bs2.runtime import get_bs2_runtime

        get_bs2_runtime().shutdown()

    def configure_prefix_reuse(self, runner):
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
