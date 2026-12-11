# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from vllm_iluvatar.models.deepseek_v41.model import (
    CUDAGraphMode,
    IluDeepseekV41ForCausalLM,
    IluDeepseekV41Model,
    IntermediateTensors,
    VllmConfig,
    envs,
    get_forward_context,
    get_pp_group,
    islice,
    mhc,
    torch,
)


class CQModel(IluDeepseekV41Model):
    def _build_layers(self, vllm_config: VllmConfig, prefix: str, pp) -> None:
        from . import cq_decoder_layer

        self.decoder_layer_cls = cq_decoder_layer(vllm_config)
        super()._build_layers(vllm_config, prefix, pp)
        self.decoder_layer_cls.prepare_owner_mailboxes(vllm_config, self.layers)

    def _forward_full(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        """Embed -> local layers -> leftover FFN post -> collapse or PP send.

        Returns ``(hidden_states, aux)`` instead of a bare tensor when a DSpark
        draft asked for aux layers. Aux captured on an earlier PP rank is packed
        into the intermediate tensors and concatenated on the last rank, which
        is where the drafter runs. PP=1 leaves the packed keys empty and returns
        only this rank's captures.
        """
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            hidden_states = hidden_states.unsqueeze(-2).repeat(1, self.hc_mult, 1)
            pre_mix = self._initial_pre_mix[: hidden_states.shape[0]]
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            pre_mix = intermediate_tensors["pre_mix"]
            input_ids = intermediate_tensors["input_ids"]
            # Before any layer runs: the stranded group's caches have to hold
            # this step's rows by the time the first consumer reads them.
            self._accept_remote_kv(intermediate_tensors, positions)
            self._accept_remote_candidates(intermediate_tensors)

        self._prepare_engram(input_ids, positions, lookback_token_ids)
        residual = post_mix = res_mix = None
        aux_hidden_states: list[torch.Tensor] = []
        prepared_attention = None
        ffn_rows = None
        source_layer = getattr(self, "_producer_ffn_layer", None)
        if (
            source_layer is not None
            and self.end_layer == source_layer + 1
            and source_layer + 1 not in self.aux_hidden_state_layers
            and self.producer_prefix_state is not None
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        ):
            ffn_rows = self.producer_prefix_state.tail_ffn_rows(positions.shape[0])
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer), self.start_layer
        ):
            layer_options = {}
            if prepared_attention is not None:
                layer_options["prepared_attention"] = prepared_attention
                prepared_attention = None
            if idx == source_layer and ffn_rows is not None:
                layer_options["ffn_rows"] = ffn_rows
            elif (
                getattr(layer, "supports_deferred_expert_sum", False)
                and 0 < positions.shape[0] <= 256
                and idx + 1 < self.end_layer
                and self.layers[idx + 1].engram is None
            ):
                layer_options["defer_expert_sum"] = True
            hidden_states, residual, post_mix, res_mix, pre_mix = layer(
                hidden_states,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                **layer_options,
            )
            if (idx + 1) in self.aux_hidden_state_layers:
                if isinstance(hidden_states, tuple):
                    consumer = self.layers[idx + 1]
                    result = consumer.prepare_attention_with_aux(
                        hidden_states, residual, post_mix, res_mix, pre_mix
                    )
                    if result is not None:
                        prepared_attention, aux = result
                        aux_hidden_states.append(aux)
                        continue
                    hidden_states = hidden_states[0] + hidden_states[1]
                # ``hidden_states`` is this layer's delayed FFN output, not the
                # hc stream, so folding it is what the next layer would do first.
                # Mean-pool the hc_mult copies to the [T, H] the DSpark combiner
                # wants -- a plain mean, not the learned ``pre_mix`` collapse.
                aux_hidden_states.append(
                    mhc.hc_post(hidden_states, residual, post_mix, res_mix).mean(dim=1)
                )

        hidden_states = mhc.hc_post(hidden_states, residual, post_mix, res_mix)
        if self.producer_prefix_state is not None:
            self.producer_prefix_state.capture(self, hidden_states, pre_mix, positions)
        pp_group = get_pp_group()
        if not pp_group.is_last_rank:
            tensors = {"hidden_states": hidden_states, "pre_mix": pre_mix}
            num_tokens = positions.shape[0]
            if senders := envs.VLLM_ILU_V41_PREFILL_PP_QUANT_SENDERS:
                from ..._prefill_pp_codec import maybe_encode_hidden_states

                maybe_encode_hidden_states(tensors, senders, pp_group)
            if self.pp_plan.sends_kv:
                assert self.main_kv_rows is not None
                assert self.indexer_kv_rows is not None
                tensors["main_kv"] = self.main_kv_rows[:num_tokens]
                if self.main_kv_scale_width:
                    assert self.main_kv_scale_rows is not None
                    tensors["main_kv_scales"] = self.main_kv_scale_rows[:num_tokens]
                tensors["indexer_kv"] = self.indexer_kv_rows[:num_tokens]
            if self.pp_plan.sends_topk:
                # No designated sender: every index source rewrites this
                # buffer, so at the end of the rank it already holds the
                # latest selection -- this rank's, or the one it took over.
                tensors["topk"] = self.topk_indices_buffer[:num_tokens]
            if self.pp_plan.sends_candidates:
                # Same story as the top-k: whichever rank last wrote the
                # shortlist left it in this buffer, so the send needs no
                # designated sender.
                assert self.candidate_idxs_buffer is not None
                tensors["candidates"] = self.candidate_idxs_buffer[:num_tokens]
            if input_ids is None:
                raise ValueError(
                    "DeepSeek V4.1 pipeline stage has no input_ids to forward."
                )
            if input_ids.dtype != torch.int32:
                input_ids = input_ids.to(torch.int32)
            tensors["input_ids"] = input_ids
            tensors.update(self.pack_local_aux_hidden_states(aux_hidden_states))
            return IntermediateTensors(tensors)
        hidden_states = mhc.hc_pre(hidden_states, pre_mix)
        hidden_states = self.norm(hidden_states)
        aux_hidden_states = (
            self.collect_remote_aux_hidden_states(intermediate_tensors)
            + aux_hidden_states
        )
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    _forward = _forward_full


class CQTextModel(IluDeepseekV41ForCausalLM):
    model_cls = CQModel

    @staticmethod
    def get_model_state_cls():
        from .model_state import CQModelState

        return CQModelState
