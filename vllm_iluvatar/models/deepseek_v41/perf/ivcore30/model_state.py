"""Model-scoped SWA metadata and target token selection for V4.1 CQ."""

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.models.deepseek_v41.nvidia.model_state import ReplayAttnMetadata
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

from ...model_state import IluDeepseekV41ModelState
from . import settings

logger = init_logger(__name__)


class CQModelState(IluDeepseekV41ModelState):
    def prepare_attn(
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

        real_n, real_t = input_batch.num_reqs, input_batch.num_tokens
        n = input_batch.num_reqs_after_padding
        t = input_batch.num_tokens_after_padding
        if (
            cudagraph_mode != CUDAGraphMode.FULL
            or for_capture
            or not settings.VLLM_ILU_DSV41_SWA_REUSE
            or ubatch_idx
            or not real_n
            or not real_t
            or n < real_n
            or t < real_t
            or len(input_batch.query_start_loc_np) < n + 1
            or input_batch.query_start_loc.shape[0] < n + 1
            or input_batch.seq_lens.shape[0] < n
            or input_batch.is_prefilling_np.any()
            or model_specific_attn_metadata is not None
            or self._replay is None
            or self.prefix_state is not None
            or (
                self.supports_mm_inputs
                and self.encoder_cache is not None
                and self.model_config.is_mm_prefix_lm
            )
            or torch.cuda.is_current_stream_capturing()
        ):
            return build(attn_groups)
        from ...sparse_mla import (
            IluDeepseekSparseSWAFlashMLAMetadataBuilder,
            IluDeepseekV41SparseSWAMetadataBuilder,
        )
        from . import swa_groups

        # The inherited V4.1 state writes replay starts into this stable buffer.
        # On pure decode (is_prefilling_np all False), replay starts are zero for
        # both real and padded requests; NativeRefresh binds immutable zeros.
        replay = (
            ReplayAttnMetadata(self._replay_start[:real_n]) if self._replay[0] else None
        )
        query_len = input_batch.max_query_len
        if query_len is None:
            query_len = input_batch.num_scheduled_tokens.max().item()
        frame = dict(
            num_reqs=n,
            num_tokens=t,
            max_query_len=query_len,
            pure_decode=True,
            query_start_loc_cpu=torch.from_numpy(
                input_batch.query_start_loc_np[: n + 1]
            ),
            query_start_loc_gpu=input_batch.query_start_loc[: n + 1],
            seq_lens=input_batch.seq_lens[:n],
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
        if not swa_groups.eligible_inputs(frame, ReplayAttnMetadata):
            return build(attn_groups)
        groups = getattr(self, "_cq_swa_groups", None)
        if (
            groups is None
            or groups.groups is not attn_groups
            or groups.topology != groups.group_signature(attn_groups)
        ):
            types = (
                IluDeepseekSparseSWAFlashMLAMetadataBuilder,
                IluDeepseekV41SparseSWAMetadataBuilder,
            )
            self._cq_swa_groups = groups = swa_groups.DecodeGroups(
                attn_groups,
                types,
                single_member_only=True,
                on_first_replay=lambda: logger.info(
                    "V4.1 CQ batched SWA metadata replay active"
                ),
            )
        return groups.run(build, frame)

    def _target_vocab_all_gather(self, runner, group):
        from vllm import envs

        if (
            not getattr(envs, "VLLM_ILU_DSV41_PERF", False)
            or getattr(group, "world_size", 0) != 8
        ):
            return None
        from . import ep_p2p

        vllm_config = getattr(runner, "vllm_config", None)
        ops = (
            ep_p2p.load_ep_p2p_ops(8, vllm_config)
            if vllm_config is not None
            else ep_p2p.load_ep_p2p_ops(8)
        )
        if ops is None or not ep_p2p._relay_profile(8):
            return None
        fallback = group.device_communicator.all_gather_into_tensor

        def all_gather_into(dst: torch.Tensor, src: torch.Tensor) -> None:
            if not ep_p2p.try_relay_allgather(group, src, dst):
                fallback(dst, src)

        return all_gather_into

    def _target_vocab_max_fused_tokens(self) -> int | None:
        from vllm import envs

        if not getattr(envs, "VLLM_ILU_DSV41_PERF", False):
            return None
        from ...target_vocab import _DSPARK_MAX_LOCAL_TOKENS

        return _DSPARK_MAX_LOCAL_TOKENS

    def configure_prefix_reuse(self, runner):
        from vllm import envs

        from .dspark import CQDraftModel, install_draft_sampling
        from .layer import prepare_cq_layer_weights

        # Install the local fallback first so the base class can wrap it
        # with sharded verification when all DP ranks vote to participate.
        if not envs.VLLM_ILU_DP_VOCAB_GROUP_SIZE:
            self.configure_cq_target_sampling(runner)
        prefix = super().configure_prefix_reuse(runner)
        model = getattr(runner, "model", None)
        language = getattr(model, "language_model", model)
        layers = getattr(getattr(language, "model", None), "layers", None)
        if layers is not None:
            prepare_cq_layer_weights(layers)
        spec = runner.speculator
        if spec is not None and isinstance(spec.model, CQDraftModel):
            prepare_cq_layer_weights(spec.model.model.layers)
            install_draft_sampling(spec)
        return prefix

    def configure_cq_target_sampling(self, runner):
        if (
            type(runner.sampler) is not Sampler
            or type(runner.rejection_sampler) is not RejectionSampler
            or runner.rejection_sampler.use_block_verification
            or runner.adaptive_verification is not None
            or runner.batch_sharder is not None
            or hasattr(runner, "_ilu_dp_vocab_projection")
            or getattr(runner.sample, "_cq_target_sampling", False)
        ):
            return
        from . import target_greedy

        runner._cq_target_greedy = target_greedy._TargetGreedyState()
        language = getattr(runner.model, "language_model", runner.model)
        weight = language.lm_head.weight
        if (
            weight.is_cuda
            and weight.dtype == torch.bfloat16
            and weight.shape == (129280, 5120)
            and runner.max_num_tokens > target_greedy._FUSED_MAX_TOKENS
        ):
            reserved = runner._cq_target_greedy.reserve_dense(
                weight.device, weight.shape[0]
            )
            # These buffers exist before the worker takes the profiling snapshot.
            runner.model_memory_usage += reserved
        original = runner.sample

        def sample(hidden_states, input_batch, grammar_output):
            result = target_greedy.try_sample_target_greedy(
                runner, hidden_states, input_batch, grammar_output
            )
            if result is not None:
                return result
            return original(hidden_states, input_batch, grammar_output)

        sample._cq_target_sampling = True
        runner.sample = sample
