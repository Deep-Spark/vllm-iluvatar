# SPDX-License-Identifier: Apache-2.0
"""Corresponds to: vllm/v1/worker/gpu_worker.py

IluWorker — subclass of the community Worker with following overrides:

1. ``determine_available_memory`` for attention quantisation, hybrid
   decode EP profiling, and CUDAGraph peak-activation accounting.
2. ``initialize_from_config`` for attention quantisation support.
3. ``shutdown`` for attention quantisation support.
4. ``compile_or_warm_up_model`` to exclude simulated requests from KV calibration.
5. ``execute_dummy_batch`` for Iluvatar DP idle-rank optimisation.
6. ``init_device`` for optional ``VLLM_ILU_CUDA_MEM_FRACTION`` capping.
"""

from __future__ import annotations

import time
from contextlib import ExitStack, contextmanager
from functools import partial

import torch
import torch.distributed as dist
import vllm.v1.worker.gpu.model_runner as _gpu_model_runner
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu_worker import Worker

from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_model_config
from vllm_iluvatar.ilu_util.arch import is_ivcore11, is_ivcore30
from vllm_iluvatar.v1.worker.idle_dummy_state import (
    idle_dummy_batch_scope,
    was_idle_dummy_short_circuited,
)

from .pp_exchange import (
    drain_pp_send_wait,
    exchange_for_step,
    schema_bytes,
    tensor_schema,
)

logger = init_logger(__name__)


def _execute_with_received_pp_tensors(
    runner, execute_model, scheduler_output, intermediate_tensors=None, **kwargs
):
    """Borrow received PP buffers for one eager forward, retaining their owner."""
    saved = runner.intermediate_tensors
    if intermediate_tensors is not None:
        runner.intermediate_tensors = intermediate_tensors
    try:
        return execute_model(scheduler_output, intermediate_tensors, **kwargs)
    finally:
        runner.intermediate_tensors = saved


def _shrink_pp_buffers(runner, dtype, device) -> None:
    """Retain just enough intermediate storage for dummy runs."""
    dummy_cap = max(
        16,
        getattr(runner, "decode_query_len", 1),
        getattr(runner, "uniform_decode_query_len", 1),
    )
    cur_rows = next(iter(runner.intermediate_tensors.tensors.values())).shape[0]
    if cur_rows > dummy_cap and hasattr(
        runner.model, "make_empty_intermediate_tensors"
    ):
        runner.intermediate_tensors = runner.model.make_empty_intermediate_tensors(
            batch_size=dummy_cap,
            dtype=dtype,
            device=device,
        )
        torch.cuda.empty_cache()


def _persistent_runner_storage_ptrs(runner) -> set[int]:
    ptrs: set[int] = set()
    model = getattr(runner, "model", None)
    if model is not None:
        for t in model.parameters():
            ptrs.add(t.untyped_storage().data_ptr())
        for t in model.buffers():
            ptrs.add(t.untyped_storage().data_ptr())
    inter = getattr(runner, "intermediate_tensors", None)
    if inter is not None and hasattr(inter, "tensors"):
        for t in inter.tensors.values():
            if isinstance(t, torch.Tensor):
                ptrs.add(t.untyped_storage().data_ptr())
    for attr in ("input_buffers", "model_state"):
        state = getattr(runner, attr, None)
        if state is None or not hasattr(state, "__dict__"):
            continue
        for val in vars(state).values():
            if isinstance(val, torch.Tensor):
                ptrs.add(val.untyped_storage().data_ptr())
            elif isinstance(val, dict):
                for item in val.values():
                    if isinstance(item, torch.Tensor):
                        ptrs.add(item.untyped_storage().data_ptr())
    return ptrs


def _pcp_profile_local_tokens(num_tokens: int, pcp_size: int, max_num_reqs: int) -> int:
    # DualChunkSwap gives each prefill rank at most n / PCP + 2 tokens
    # per request (two rounded chunks). Single-token decodes are replicated.
    # This upper bound covers mixed batches and the maximum rank's padding.
    return min(num_tokens, (num_tokens + pcp_size - 1) // pcp_size + 2 * max_num_reqs)


class IluWorker(Worker):
    _projection_backend_scope: ExitStack | None = None
    _cq_worker_state = None
    _cq_replay = None

    def init_device(self):
        """Initialize device and optionally cap PyTorch's caching allocator.

        Note: ``VLLM_ILU_CUDA_MEM_FRACTION`` only caps PyTorch's caching
        allocator via ``torch.cuda.set_per_process_memory_fraction()``; it does
        not automatically reduce vLLM's KV cache budget (determined from
        ``gpu_memory_utilization``). Lower ``--gpu-memory-utilization`` as well
        when a smaller automatic KV cache budget is needed.
        """
        from vllm_iluvatar.ilu_util.malloc_tail_pad import (
            report_worker_malloc_tail_pad_status,
        )

        from vllm_iluvatar.config.ilu_kv import restore_int8_kv_plan_on_worker

        restore_int8_kv_plan_on_worker(self.vllm_config)
        report_worker_malloc_tail_pad_status()
        from vllm_iluvatar.runtime_extensions import run_worker_init_hooks

        # RequestState allocates StagedWriteTensor during runner construction,
        # which happens inside super().init_device() and before load_model().
        # Unit tests may construct IluWorker without vllm_config.
        vllm_config = getattr(self, "vllm_config", None)
        if vllm_config is not None:
            run_worker_init_hooks(vllm_config, worker=self)
        super().init_device()

        # V1 only arms this event for async scheduling. Sync PP can also
        # reuse pinned inputs while a previous H2D copy is still in flight.
        if (
            not self.use_v2_model_runner
            and self.parallel_config.pipeline_parallel_size > 1
            and self.model_runner.prepare_inputs_event is None
        ):
            self.model_runner.prepare_inputs_event = torch.cuda.Event(blocking=True)

        import vllm.envs as envs

        # None / unset leave PyTorch's default alone; 0 is rejected by the reader.
        fraction = envs.VLLM_ILU_CUDA_MEM_FRACTION
        if fraction is not None:
            torch.cuda.set_per_process_memory_fraction(fraction, self.device)
            logger.info(
                "Applied VLLM_ILU_CUDA_MEM_FRACTION=%.4f on device %s",
                fraction,
                self.device,
            )

    def _scoped_allocator_max_split(self, max_split_size_mb: int):
        if (
            max_split_size_mb == 20
            and self.parallel_config.pipeline_parallel_size > 1
            and self.model_config.enforce_eager
        ):
            max_split_size_mb = 21
        return super()._scoped_allocator_max_split(max_split_size_mb)

    def _eager_pp_direct_input_supported(self) -> bool:
        parallel = getattr(self, "parallel_config", None)
        model_cfg = getattr(self, "model_config", None)
        vllm_cfg = getattr(self, "vllm_config", None)
        runner = getattr(self, "model_runner", None)
        if parallel is None or model_cfg is None or vllm_cfg is None or runner is None:
            return False
        if not getattr(self, "use_v2_model_runner", False):
            return False
        if not getattr(model_cfg, "enforce_eager", False):
            return False
        from vllm.config.compilation import CUDAGraphMode

        if vllm_cfg.compilation_config.cudagraph_mode != CUDAGraphMode.NONE:
            return False
        return (
            parallel.pipeline_parallel_size > 1
            and parallel.data_parallel_size == 1
            and parallel.prefill_context_parallel_size == 1
            and parallel.decode_context_parallel_size == 1
            and not parallel.use_sequence_parallel_moe
            and not vllm_cfg.compilation_config.pass_config.enable_sp
            and not getattr(parallel, "enable_dbo", False)
            and getattr(runner, "ubatch_runner", None) is None
        )

    def _configure_eager_pp_exchange(self) -> None:
        self._pp_send_schema = None
        self._pp_recv_schema = None
        self._pp_defer_send_wait = False
        self._pp_packed_exchange = None
        parallel = self.parallel_config
        if (
            getattr(parallel, "pipeline_parallel_size", 1) <= 1
            or parallel.tensor_parallel_size != 1
        ):
            return

        runner = self.model_runner
        model = getattr(runner, "model", None)
        # The top-level model class is shared across PP stages. Its static
        # provider declares capability independently of rank-local flags.
        provider = getattr(type(model), "get_packed_pp_exchange", None)
        packed = is_ivcore30() and callable(provider)
        if not packed and not is_ivcore11():
            return

        supported = (
            self._eager_pp_direct_input_supported()
            and getattr(self.device, "type", None) == "cuda"
            and not getattr(runner, "is_pooling_model", False)
            and not getattr(runner, "is_encoder_decoder", False)
            and not getattr(runner, "use_aux_hidden_state_outputs", False)
            and not getattr(
                getattr(runner, "pp_handler", None), "aux_hidden_state_relay_keys", None
            )
            and callable(model)
            and callable(getattr(model, "register_forward_hook", None))
            and callable(getattr(runner, "_dummy_run", None))
        )
        if not packed and not supported:
            return

        from vllm.distributed import get_pp_group
        from vllm.sequence import IntermediateTensors

        pp = get_pp_group()
        if packed:
            # Even a disabled rank must vote before the first dummy forward.
            exchange = (
                provider(self.vllm_config)
                if supported and not pp.use_cpu_custom_send_recv
                else None
            )
            enabled = [False] * pp.world_size
            dist.all_gather_object(enabled, exchange is not None, group=pp.cpu_group)
            if not all(enabled):
                if pp.is_first_rank and any(enabled):
                    logger.warning(
                        "Packed PP disabled: inconsistent rank support %s", enabled
                    )
                return

        probe_tokens = max(
            2,
            getattr(runner, "decode_query_len", 1),
            getattr(runner, "uniform_decode_query_len", 1),
        )
        persistent_ptrs = _persistent_runner_storage_ptrs(runner)
        captured: dict[str, object] = {}

        def _capture_output(_module, _args, out):
            if not pp.is_last_rank and isinstance(out, IntermediateTensors):
                valid = all(
                    t.is_cuda
                    and t.is_contiguous()
                    and t.ndim >= 1
                    and t.shape[0] == probe_tokens
                    for t in out.tensors.values()
                )
                if valid and out.tensors:
                    captured["send_schema"] = tensor_schema(
                        out.tensors, canonical=packed
                    )
                    captured["fresh_alloc"] = all(
                        t.untyped_storage().data_ptr() not in persistent_ptrs
                        for t in out.tensors.values()
                    )

        hook_handle = model.register_forward_hook(_capture_output)
        try:
            runner._dummy_run(probe_tokens, skip_attn=True, is_profile=True)
        finally:
            hook_handle.remove()
            runner.execute_model_state = None
            if not pp.is_last_rank and hasattr(runner, "step_timing"):
                runner.step_timing.forward_end()

        recv_schema = None
        if not pp.is_first_rank:
            inter = getattr(runner, "intermediate_tensors", None)
            if (
                isinstance(inter, IntermediateTensors)
                and inter.tensors
                and all(
                    t.is_cuda and t.is_contiguous() and t.ndim >= 1
                    for t in inter.tensors.values()
                )
            ):
                recv_schema = tensor_schema(inter.tensors, canonical=packed)
                del inter
                if not packed:
                    # ivcore11 borrows the received tensors even on schema fallback.
                    _shrink_pp_buffers(runner, self.model_config.dtype, self.device)

        free_bytes, _ = torch.cuda.mem_get_info(self.device)
        send_schema = captured.get("send_schema")
        local_info = {
            "send_schema": send_schema,
            "recv_schema": recv_schema,
            "fresh_alloc": bool(captured.get("fresh_alloc", False)),
            "free_bytes": int(free_bytes),
        }
        if packed:
            local_info.update(exchange.local_capabilities(send_schema, pp))
        gathered: list[dict] = [None] * pp.world_size  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_info, group=pp.cpu_group)

        schemas_match = all(
            gathered[h]["send_schema"] is not None
            and gathered[h]["send_schema"] == gathered[h + 1]["recv_schema"]
            for h in range(pp.world_size - 1)
        )
        if not schemas_match:
            return

        max_tokens = getattr(
            runner, "max_num_tokens", self.scheduler_config.max_num_batched_tokens
        )
        if packed:
            self._pp_packed_exchange = exchange.negotiate(
                self.device, pp, gathered, max_tokens
            )
            if self._pp_packed_exchange is None:
                return

            # Packed fallback needs the original buffers until every rank agrees.
            if recv_schema is not None:
                _shrink_pp_buffers(runner, self.model_config.dtype, self.device)
            return

        max_hop_bytes = max(
            schema_bytes(info["send_schema"], max_tokens) for info in gathered[:-1]
        )
        min_free = min(info["free_bytes"] for info in gathered)
        min_headroom = max(256 << 20, 2 * max_hop_bytes)
        defer_send_wait = (
            all(gathered[h]["fresh_alloc"] for h in range(pp.world_size - 1))
            and min_free >= min_headroom
        )

        if not pp.is_last_rank:
            self._pp_send_schema = gathered[pp.rank_in_group]["send_schema"]
        if not pp.is_first_rank:
            self._pp_recv_schema = gathered[pp.rank_in_group]["recv_schema"]
        self._pp_defer_send_wait = defer_send_wait
        if pp.is_first_rank:
            logger.info(
                "ILU eager PP schema exchange active (defer_send_wait=%s, free_min_mib=%.1f)",
                defer_send_wait,
                min_free / (1024 * 1024),
            )

    def load_model(self, *args, **kwargs):
        from vllm_iluvatar.config.ilu_kv import restore_int8_kv_plan_on_worker
        from vllm_iluvatar.model_executor.layers.fp8_backend_policy import (
            worker_projection_backend_policy,
        )

        restore_int8_kv_plan_on_worker(self.vllm_config)
        if self._projection_backend_scope is not None:
            return self._load_model_with_ilu_config(*args, **kwargs)
        with ExitStack() as scope:
            scope.enter_context(worker_projection_backend_policy(self.vllm_config))
            result = self._load_model_with_ilu_config(*args, **kwargs)
            self._projection_backend_scope = scope.pop_all()
            return result

    def _load_model_with_ilu_config(self, *args, **kwargs):
        import vllm.envs as envs

        if (
            getattr(envs, "VLLM_ILU_DSV41_PERF", False)
            and is_ivcore30()
            and is_ilu_dsv41_model_config(self.vllm_config.model_config)
        ):
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.online_eplb import (
                CQWorkerState,
            )

            self._cq_worker_state = CQWorkerState(self.vllm_config)
        result = super().load_model(*args, **kwargs)
        if not self.vllm_config.use_v2_model_runner:
            from vllm_iluvatar.models.glm_moe_dsa.mtp_prefix_cache import uses_glm_mtp

            if uses_glm_mtp(self.vllm_config):
                from vllm_iluvatar.v1.spec_decode.glm_mtp import install_draft_kv_hooks
                from vllm_iluvatar.v1.worker.streaming import (
                    install_prompt_score_update,
                )

                install_prompt_score_update(self.model_runner)
                install_draft_kv_hooks(self.model_runner)
        parallel = self.vllm_config.parallel_config
        _hf_cfg = getattr(self.vllm_config.model_config, "hf_config", None)
        _is_glm_loop = getattr(_hf_cfg, "model_type", None) in (
            "glm_loop",
            "glm_moe_dsa_loop",
        ) or any(
            a in ("GlmLoopForConditionalGeneration", "GlmLoopForCausalLM")
            for a in (getattr(_hf_cfg, "architectures", None) or ())
        )
        if parallel.enable_expert_parallel and parallel.data_parallel_size > 1:
            model = self.model_runner.get_model()
            use_ll_decode = getattr(type(model), "use_ixmm_ll_decode", None)
            if (
                is_ilu_dsv41_model_config(self.vllm_config.model_config)
                or _is_glm_loop
                or (use_ll_decode is not None and use_ll_decode())
            ):
                from vllm.distributed import get_ep_group, get_tp_group

                from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (  # noqa: E501
                    prepare_model_decode,
                )

                prepare_model_decode(model, get_ep_group(), get_tp_group())
        configure = (
            getattr(self.model_runner.model_state, "configure_prefix_reuse", None)
            if self.vllm_config.use_v2_model_runner
            else None
        )
        self.prefix_state = (
            configure(self.model_runner) if configure is not None else None
        )
        if envs.VLLM_ILU_DP_VOCAB_GROUP_SIZE:
            if not self.vllm_config.use_v2_model_runner:
                raise ValueError("DP vocabulary projection requires model runner V2")
            from vllm_iluvatar.distributed.dp_vocab_projection import (
                install_dp_vocab_projection,
            )

            install_dp_vocab_projection(
                self.model_runner, envs.VLLM_ILU_DP_VOCAB_GROUP_SIZE
            )
        return result

    def wake_up(self, tags: list[str] | None = None) -> None:
        wake_weights = tags is None or "weights" in tags
        # The upstream wake-up clears these names after restoring the parameters.
        preserved = tuple(self._sleep_saved_parameters) if wake_weights else ()
        super().wake_up(tags)
        if not preserved:
            return

        from vllm_iluvatar.model_executor.layers.utils import (
            refresh_preserved_fp8_weights,
        )

        model = self.model_runner.model
        restored = (model.get_parameter(name) for name in preserved)
        if refresh_preserved_fp8_weights(restored):
            self.synchronize_device()

    def _refresh_reloaded_model_weights(self, model: object) -> None:
        if model is None:
            return
        from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
            refresh_model_decode_scales,
        )
        from vllm_iluvatar.model_executor.layers.utils import (
            invalidate_fp8_weight_cache,
        )

        invalidate_fp8_weight_cache(model)
        refresh_model_decode_scales(model)
        post_reload = getattr(model, "_ilu_post_weight_reload", None)
        if callable(post_reload):
            post_reload()

    def reload_weights(self, *args, **kwargs) -> None:
        if self._cq_worker_state is not None:
            self._cq_worker_state.check_weight_reload()
        super().reload_weights(*args, **kwargs)
        self._refresh_reloaded_model_weights(self.get_model())

    def _start_weight_update(self, is_draft: bool = False) -> None:
        if self._cq_worker_state is not None:
            self._cq_worker_state.check_weight_reload(draft=is_draft)
        super()._start_weight_update(is_draft=is_draft)

    def finish_weight_update(self) -> None:
        super().finish_weight_update()
        model = (
            self.get_draft_model() if self._weight_update_is_draft else self.get_model()
        )
        self._refresh_reloaded_model_weights(model)

        if self._weight_update_is_draft and self._cq_worker_state is not None:
            from vllm.config import set_current_vllm_config
            from vllm.v1.worker.workspace import use_workspace_lane

            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dspark import (
                refresh_draft_sampling,
            )

            runner = self.model_runner
            # Refresh can recapture the draft graph. Use the same workspace as
            # the runner's initial capture and subsequent draft execution.
            with (
                set_current_vllm_config(self.vllm_config),
                torch.inference_mode(),
                use_workspace_lane(runner._draft_workspace_lane),
            ):
                refresh_draft_sampling(runner.speculator)

    @contextmanager
    def _pcp_memory_profile(self):
        runner = self.model_runner
        if (
            not getattr(self, "use_v2_model_runner", False)
            or self.parallel_config.prefill_context_parallel_size <= 1
            or self.vllm_config.speculative_config is not None
        ):
            yield
            return

        # MRV2's memory-profile dummy batch bypasses prepare_inputs and hence
        # PCP partitioning. Feeding the global budget on every rank makes the
        # MoE gather expand it by PCP again. Profile a conservative local bound
        # instead; real requests and subsequent warmup retain their usual path.
        original = runner._dummy_run
        had_override = "_dummy_run" in vars(runner)

        def profile_dummy_run(num_tokens, *args, **kwargs):
            if kwargs.get("is_profile", False):
                local_tokens = _pcp_profile_local_tokens(
                    num_tokens,
                    self.parallel_config.prefill_context_parallel_size,
                    self.scheduler_config.max_num_seqs,
                )
                logger.info(
                    "PCP memory profile: global token budget %d, local bound %d",
                    num_tokens,
                    local_tokens,
                )
                num_tokens = local_tokens
            return original(num_tokens, *args, **kwargs)

        runner._dummy_run = profile_dummy_run
        try:
            yield
        finally:
            if had_override:
                runner._dummy_run = original
            else:
                del runner._dummy_run

    # [ILU override] Worker.determine_available_memory — delta: run one
    # uniform-decode dummy batch inside memory_profiling() when hybrid EP uses
    # deepep_low_latency for decode, so persistent decode MoE workspaces and
    # shared-expert decode buffers are accounted for in total_consumed rather
    # than leaking into profile_cudagraph_memory().
    @contextmanager
    def _decode_ep_memory_profile(self):
        import vllm.envs as envs

        runner = getattr(self, "model_runner", None)
        parallel = getattr(self, "parallel_config", None)
        cache_cfg = getattr(self, "cache_config", None)
        if (
            not getattr(self, "use_v2_model_runner", False)
            or getattr(cache_cfg, "kv_cache_memory_bytes", None) is not None
            or runner is None
            or parallel is None
            or not getattr(parallel, "enable_expert_parallel", False)
            or getattr(parallel, "data_parallel_size", 1) <= 1
            or getattr(envs, "VLLM_ILU_DECODE_EP_BACKEND", None) != "deepep_low_latency"
            or getattr(parallel, "all2all_backend", None) == "deepep_low_latency"
            or not callable(getattr(runner, "profile_run", None))
            or not callable(getattr(runner, "_dummy_run", None))
        ):
            yield
            return

        original = runner.profile_run
        had_override = "profile_run" in vars(runner)

        def profile_run_with_decode_ep(randomize_inputs: bool = False):
            original(randomize_inputs=randomize_inputs)
            q_len = max(1, int(getattr(runner, "decode_query_len", 1)))
            max_tokens = int(getattr(runner, "max_num_tokens", 0))
            max_reqs = int(getattr(runner, "max_num_reqs", 0))
            decode_tokens = (min(max_tokens, max_reqs * q_len) // q_len) * q_len
            if decode_tokens <= 0:
                return
            logger.info(
                "Hybrid decode EP memory profile: running uniform decode "
                "dummy batch (decode_tokens=%d, decode_query_len=%d).",
                decode_tokens,
                q_len,
            )
            with torch.inference_mode():
                outputs = runner._dummy_run(
                    decode_tokens,
                    uniform_decode=True,
                    skip_attn=True,
                    is_profile=True,
                    randomize_inputs=randomize_inputs,
                )
                del outputs

        runner.profile_run = profile_run_with_decode_ep
        try:
            yield
        finally:
            if had_override:
                runner.profile_run = original
            else:
                del runner.profile_run

    # [ILU override] Worker.determine_available_memory — delta: subtract
    # cudagraph_memory_estimate from peak_activation_memory so
    # compile_or_warm_up_model() does not double-count CUDAGraph memory in its
    # startup usage report and --kv-cache-memory suggestion.
    def _fix_cudagraph_peak_activation_double_count(self) -> None:
        import vllm.envs as envs

        cache_cfg = getattr(self, "cache_config", None)
        if getattr(cache_cfg, "kv_cache_memory_bytes", None) is not None:
            return
        if not getattr(envs, "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", False):
            return
        cg_estimate = getattr(self, "cudagraph_memory_estimate", 0)
        if cg_estimate > 0 and hasattr(self, "peak_activation_memory"):
            self.peak_activation_memory = max(
                0, self.peak_activation_memory - cg_estimate
            )

    def _try_replace_model_runner_class(self) -> type[object]:
        import vllm.envs as envs

        # Preserve the actual runner class. With VLLM_USE_V2_MODEL_RUNNER=1,
        # self.model_runner is the V2 GPUModelRunner; restoring the legacy class
        # here corrupts the instance and makes V2 initialization call V1 methods.
        orig_cls = self.model_runner.__class__
        is_v2_runner = isinstance(self.model_runner, _gpu_model_runner.GPUModelRunner)

        quant_kv_cache_requested = (
            envs.VLLM_ILU_FLASH_ATTN_QUANT_TYPE != ""
            or envs.VLLM_ILU_MLA_ATTN_QUANT_TYPE != ""
        )

        if quant_kv_cache_requested and not is_v2_runner:
            raise NotImplementedError(
                "Iluvatar quantized KV cache currently requires the V2 model "
                "runner. Set VLLM_USE_V2_MODEL_RUNNER=1, or disable "
                "VLLM_ILU_FLASH_ATTN_QUANT_TYPE/VLLM_ILU_MLA_ATTN_QUANT_TYPE."
            )

        # The installed ixinfer build supports the community interleaved
        # LBHNC layout in flash_attn_with_kvcache and reshape_and_cache_flash
        # (verified by kernel probe), so unquantized V2 runs keep the community
        # GPUModelRunner. Only quantized KV still swaps in
        # IluvatarGPUModelRunner for its int8 scale-cache allocation.
        if quant_kv_cache_requested:
            logger.info(
                "Enable quant kv cache, replace self.model_runner.__class__ to IluvatarGPUModelRunner temporarily"
            )
            from vllm_iluvatar.v1.worker.gpu.model_runner import (
                IluvatarGPUModelRunner,
            )

            self.model_runner.__class__ = IluvatarGPUModelRunner
        return orig_cls

    def determine_available_memory(self) -> int:
        from vllm_iluvatar.config.ilu_kv import verify_int8_kv_plan_on_worker
        from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
            CacheBudget,
            main_kv_format,
            prefill_producer_for_config,
            retained_mapper_bytes_for_config,
            workspace_bytes_for_config,
        )

        int8_kv_plan = verify_int8_kv_plan_on_worker(self.vllm_config)
        uses_companion_kv = bool(
            int8_kv_plan is not None and int8_kv_plan.uses_companion_planes
        )
        if uses_companion_kv and not self.vllm_config.use_v2_model_runner:
            raise NotImplementedError(
                "Contiguous INT8 companion-plane KV cache requires model runner V2"
            )
        fmt = main_kv_format()
        if fmt is not None:
            self._validate_compressed_kv_runner()
            workspace_bytes = workspace_bytes_for_config(self.vllm_config)
            prefill_producer = prefill_producer_for_config(self.vllm_config)
            retained_mapper_bytes = retained_mapper_bytes_for_config(self.vllm_config)
            if retained_mapper_bytes >= workspace_bytes:
                raise ValueError(
                    "Compressed mapper credit leaves no usable workspace arena"
                )
            from vllm_iluvatar.v1.worker.gpu.compressed_kv_profiling import (
                compressed_kv_profiling,
            )

            calibrate = (
                getattr(
                    self.model_runner.model_state,
                    "calibrate_available_memory",
                    None,
                )
                if self.vllm_config.use_v2_model_runner
                else None
            )
            with (
                compressed_kv_profiling(
                    self.model_runner,
                    fmt,
                    workspace_bytes=workspace_bytes - retained_mapper_bytes,
                    prefill_producer=prefill_producer,
                ),
                self._decode_ep_memory_profile(),
            ):
                if calibrate is not None:
                    available = calibrate(
                        self,
                        super().determine_available_memory,
                        fmt=fmt,
                        prefill_producer=prefill_producer,
                    )
                else:
                    available = super().determine_available_memory()
            self._fix_cudagraph_peak_activation_double_count()
            budget = CacheBudget.create(
                available,
                fmt,
                workspace_bytes=workspace_bytes,
                retained_mapper_bytes=retained_mapper_bytes,
                prefill_producer=prefill_producer,
            )
            self._compressed_kv_budget = budget
            # The scheduler receives payload bytes only. Sidecars and the
            # single fixed workspace are reserved before its block allocator.
            logger.info(
                "Compressed KV budget: format=%s total=%d payload=%d "
                "scale_page=%d workspace=%d retained_mapper=%d arena=%d",
                fmt.name,
                available,
                budget.payload_bytes,
                budget.scale_page_bytes,
                budget.workspace_bytes,
                budget.retained_mapper_bytes,
                budget.arena_bytes,
            )
            return budget.payload_bytes
        orig_cls = self._try_replace_model_runner_class()
        try:
            from contextlib import nullcontext

            from vllm_iluvatar.models.deepseek_v41.indexer_kv import indexer_kv_layout

            profiling = nullcontext()
            if indexer_kv_layout() == "split" or uses_companion_kv:
                if not self.vllm_config.use_v2_model_runner:
                    raise ValueError(
                        "Split indexer or companion INT8 KV requires model runner V2"
                    )
                from vllm_iluvatar.v1.worker.gpu.compressed_kv_profiling import (
                    compressed_kv_profiling,
                )

                profiling = compressed_kv_profiling(
                    self.model_runner,
                    None,
                    workspace_bytes=0,
                    prefill_producer=prefill_producer_for_config(self.vllm_config),
                    companion_kv=uses_companion_kv,
                )
            cq_profile = (
                self._cq_worker_state.observe_profile_graphs(self.model_runner)
                if self._cq_worker_state is not None
                else nullcontext()
            )
            with (
                profiling,
                self._pcp_memory_profile(),
                self._decode_ep_memory_profile(),
                cq_profile,
            ):
                available = super().determine_available_memory()
            self._fix_cudagraph_peak_activation_double_count()
            if self._cq_worker_state is not None:
                deduction = self._cq_worker_state.reserve_memory(
                    self.model_runner, available
                )
                if deduction:
                    available = max(0, available - deduction)
                    if hasattr(self, "available_kv_cache_memory_bytes"):
                        self.available_kv_cache_memory_bytes = available
            self._indexer_kv_available_memory = available
            self._companion_kv_available_memory = available
            return available
        finally:
            self.model_runner.__class__ = orig_cls

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        from vllm_iluvatar.config.ilu_kv import verify_int8_kv_plan_on_worker
        from vllm_iluvatar.models.deepseek_v41.compressed_kv import main_kv_format
        from vllm_iluvatar.models.deepseek_v41.indexer_kv import (
            IndexerScaleState,
            extend_kv_zeroer,
            plan_indexer_scales,
        )
        from vllm_iluvatar.v1.core.companion_kv import (
            initialize_companion_kv_atomic,
            plan_companion_planes,
        )

        verify_int8_kv_plan_on_worker(self.vllm_config)
        index_layout = plan_indexer_scales(kv_cache_config)
        index_state = None
        companion_state = None

        def _finish_kv_initialization() -> None:
            if isinstance(self.model_runner, _gpu_model_runner.GPUModelRunner):
                from vllm_iluvatar.v1.worker.gpu.model_runner import (
                    IluvatarGPUModelRunner,
                    warmup_topp_split_kernels,
                )

                # After the class is restored, V2 copies only runner.kv_caches.
                if isinstance(self.model_runner, IluvatarGPUModelRunner):
                    self.model_runner.register_kv_cache_copy_views()
                warmup_topp_split_kernels(self.model_runner)
            self._initialize_prefix_cache()

        fmt = main_kv_format()
        orig_cls = self._try_replace_model_runner_class()
        try:
            if index_layout.placements:
                if not self.vllm_config.use_v2_model_runner:
                    raise ValueError("Split indexer KV requires model runner V2")
                if getattr(self, "_indexer_kv_state", None) is not None:
                    raise RuntimeError("Split indexer KV cache is already initialized")
                with self._maybe_get_memory_pool_context(tag="kv_cache"):
                    index_state = IndexerScaleState(
                        index_layout,
                        self.device,
                        self.vllm_config.compilation_config.static_forward_context,
                    )
                self._indexer_kv_state = index_state
                logger.info(
                    "Split INT8 indexer scales: bytes=%d owners=%d blocks=%d",
                    index_layout.nbytes,
                    len(index_layout.placements),
                    index_layout.num_blocks,
                )

            if fmt is not None:
                if plan_companion_planes(kv_cache_config).layer_to_slot:
                    raise ValueError(
                        "Contiguous INT8 companion planes cannot be combined with "
                        "DS41 compressed main KV"
                    )
                self._initialize_compressed_kv(kv_cache_config, fmt)
                _finish_kv_initialization()
            else:
                if index_state is not None:
                    payload = {t.size for t in kv_cache_config.kv_cache_tensors}
                    if (
                        len(payload) != 1
                        or payload.pop() + index_layout.nbytes
                        > self._indexer_kv_available_memory
                    ):
                        raise ValueError("Split indexer exceeds its profiled budget")
                if getattr(self, "_companion_kv_state", None) is not None and (
                    plan_companion_planes(kv_cache_config).layer_to_slot
                ):
                    raise RuntimeError("Companion KV cache is already initialized")

                def _init_primary_and_indexer() -> None:
                    super(IluWorker, self).initialize_from_config(kv_cache_config)
                    if index_state is not None:
                        self.model_runner.kv_caches.extend(index_state.scales.values())
                        if self.model_runner.kv_block_zeroer is None:
                            self.model_runner._init_kv_zero_meta()
                        extend_kv_zeroer(
                            self.model_runner.kv_block_zeroer,
                            index_layout.num_blocks,
                            index_state.scales.values(),
                        )

                companion_state, _ = initialize_companion_kv_atomic(
                    kv_cache_config,
                    vllm_config=self.vllm_config,
                    model_runner=self.model_runner,
                    device=self.device,
                    forward_context=(
                        self.vllm_config.compilation_config.static_forward_context
                    ),
                    init_primary=_init_primary_and_indexer,
                    finalize=_finish_kv_initialization,
                    available_memory=getattr(
                        self, "_companion_kv_available_memory", None
                    ),
                    extra_bytes=index_layout.nbytes if index_state is not None else 0,
                    pool_context=lambda: self._maybe_get_memory_pool_context(
                        tag="kv_cache"
                    ),
                )
                if companion_state is not None:
                    self._companion_kv_state = companion_state
                    logger.info(
                        "Contiguous INT8 companion planes: bytes=%d slots=%d layers=%d blocks=%d",
                        companion_state.layout.nbytes,
                        len(companion_state.layout.slots),
                        len(companion_state.layout.layer_to_slot),
                        companion_state.layout.num_blocks,
                    )
        except BaseException:
            if companion_state is not None:
                companion_state.release()
                self._companion_kv_state = None
            if index_state is not None:
                index_state.release()
                self._indexer_kv_state = None
            raise
        finally:
            self.model_runner.__class__ = orig_cls

    def _initialize_prefix_cache(self) -> None:
        if getattr(self, "prefix_state", None) is not None:
            from vllm.distributed.kv_transfer import get_kv_transfer_group

            from vllm_iluvatar.v1.worker.prefill_state.runtime import (
                attach_prefix_state,
            )

            self.prefix_state.initialize_cache()
            attach_prefix_state(get_kv_transfer_group(), self.prefix_state)

    def _validate_compressed_kv_runner(self) -> None:
        import vllm.envs as envs

        if not self.vllm_config.use_v2_model_runner:
            raise NotImplementedError(
                "DS41 compressed main KV requires model runner V2"
            )
        model_config = getattr(self.vllm_config, "model_config", None)
        if model_config is not None:
            hf_config = getattr(
                model_config, "hf_text_config", getattr(model_config, "hf_config", None)
            )
            if getattr(hf_config, "model_type", None) != "deepseek_v41":
                raise ValueError("DS41 compressed main KV only supports DeepSeek V4.1")
        if self.cache_config.cache_dtype != "bfloat16":
            raise ValueError(
                "DS41 compressed main KV requires --kv-cache-dtype bfloat16 for SWA"
            )
        if envs.VLLM_ILU_FLASH_ATTN_QUANT_TYPE or envs.VLLM_ILU_MLA_ATTN_QUANT_TYPE:
            raise ValueError(
                "DS41 compressed main KV cannot use legacy V1 quantization settings"
            )
        if self.vllm_config.attention_config.hisparse_config is not None:
            raise NotImplementedError(
                "DS41 compressed main KV does not use the HiSparse allocator"
            )

    def _initialize_compressed_kv(self, kv_cache_config, fmt) -> None:
        from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
            CompressedKVState,
            plan_scale_layout,
        )

        self._validate_compressed_kv_runner()
        budget = getattr(self, "_compressed_kv_budget", None)
        if budget is None:
            raise RuntimeError(
                "Compressed KV must be budgeted before cache initialization"
            )
        if getattr(self, "_compressed_kv_state", None) is not None:
            raise RuntimeError("Compressed KV cache is already initialized")
        if getattr(self, "_compressed_kv_init_attempted", False):
            raise RuntimeError(
                "Compressed KV initialization failed; restart the worker before retrying"
            )
        layout = plan_scale_layout(kv_cache_config, fmt)
        index_state = getattr(self, "_indexer_kv_state", None)
        index_bytes = index_state.layout.nbytes if index_state is not None else 0
        budget.validate(layout.payload_bytes, layout.scale_bytes + index_bytes)
        logger.info(
            "Compressed KV allocation: payload=%d main_scales=%d "
            "index_scales=%d blocks=%d",
            layout.payload_bytes,
            layout.scale_bytes,
            index_bytes,
            layout.num_blocks,
        )
        context = self.vllm_config.compilation_config.static_forward_context
        self._compressed_kv_init_attempted = True
        with self._maybe_get_memory_pool_context(tag="kv_cache"):
            state = CompressedKVState(
                layout,
                fmt,
                self.device,
                context,
                workspace_bytes=budget.arena_bytes,
                prefill_producer=budget.prefill_producer,
            )
        self._compressed_kv_state = state
        try:
            # Bind scale views before the V2 runner registers the cache with
            # its connector. NIXL observes both planes in one layer transfer.
            super().initialize_from_config(kv_cache_config)
            # V2 uses this tensor list for physical block copies. No synthetic
            # layer names or separate block IDs enter its metadata path.
            self.model_runner.kv_caches.extend(state.scales.values())
            extra_planes = tuple(index_state.scales.values()) if index_state else ()
            self.model_runner.kv_caches.extend(extra_planes)
            if state.scales or extra_planes:
                if getattr(self.model_runner, "kv_block_zeroer", None) is None:
                    self.model_runner._init_kv_zero_meta()
                state.bind_zeroer(self.model_runner.kv_block_zeroer, extra_planes)
        except Exception:
            state.release()
            self._compressed_kv_state = None
            raise

    def _get_onchip_checker(self):
        checker = getattr(self, "_onchip_checker", None)
        if checker is None:
            from vllm_iluvatar.ilu_util.onchip_check import OnchipChecker

            checker = OnchipChecker()
            self._onchip_checker = checker
        return checker

    def _get_hbm_ecc_monitor(self):
        monitor = getattr(self, "_hbm_ecc_monitor", None)
        if monitor is None:
            from vllm_iluvatar.ilu_util.hbm_ecc_monitor import HbmEccMonitor

            monitor = HbmEccMonitor()
            self._hbm_ecc_monitor = monitor
        return monitor

    def compile_or_warm_up_model(self):
        from vllm_iluvatar.models.glm_moe_dsa.attention import IluGlmMoeDsaSparseMLA

        glm_attn_types: tuple[type, ...] = (IluGlmMoeDsaSparseMLA,)
        try:
            from vllm_iluvatar.models.glm_loop.attention import GlmLoopSparseMLA
        except ImportError:
            pass
        else:
            glm_attn_types = (IluGlmMoeDsaSparseMLA, GlmLoopSparseMLA)

        # v0.31 warmup can simulate requests with valid KV slots even at PCP=1.
        # Only real requests may freeze the online scale; restore on failure too.
        get_draft_model = getattr(self.model_runner, "get_draft_model", None)
        draft_model = get_draft_model() if callable(get_draft_model) else None
        calibration_states = {
            layer: layer._fp8_kv_scale_calibration_enabled
            for model in (self.model_runner.model, draft_model)
            if model is not None
            for layer in model.modules()
            if isinstance(layer, glm_attn_types)
        }
        local_rank = getattr(self, "local_rank", 0)
        rank = getattr(self, "rank", 0)
        device = getattr(self, "device", None)
        physical_gpu = current_platform.device_id_to_physical_device_id(local_rank)
        checker = self._get_onchip_checker()
        monitor = self._get_hbm_ecc_monitor()
        try:
            for layer in calibration_states:
                layer._fp8_kv_scale_calibration_enabled = False
            checker.start(
                device,
                rank=rank,
                local_rank=local_rank,
                logical_device=local_rank,
                physical_gpu=physical_gpu,
            )
            monitor.start(
                rank=rank,
                local_rank=local_rank,
                logical_device=local_rank,
                physical_gpu=physical_gpu,
            )
            result = super().compile_or_warm_up_model()
            self._configure_eager_pp_exchange()
            controller = getattr(self.model_runner, "_ilu_dp_vocab_projection", None)
            if controller is not None:
                controller.enable_dynamic_capacity()
            if getattr(self, "prefix_state", None) is not None:
                self.prefix_state.start()
            if self._cq_worker_state is not None:
                self._cq_replay = self._cq_worker_state.install_replay_hooks(
                    self.model_runner
                )
            return result
        except Exception:
            self._free_health_monitors()
            raise
        finally:
            for layer, enabled in calibration_states.items():
                layer._fp8_kv_scale_calibration_enabled = enabled

    def sample_tokens(self, grammar_output):
        if getattr(self, "_pp_send_work", None) and not getattr(
            self, "_pp_defer_send_wait", False
        ):
            # Order the non-last PP rank's async pp_group send on main_stream
            # before PPHandler.receive launches broadcast_group recv on
            # broadcast_stream. Without this wait, both NCCL communicators
            # become runnable concurrently on PP0 with a circular dependency
            # through PP1 (PP1 waits for PP0's send before reaching broadcast).
            for handle in self._pp_send_work:
                handle.wait()
            self._pp_send_work = []
        controller = getattr(self.model_runner, "_ilu_dp_vocab_projection", None)
        if (
            controller is None
            or not controller.dynamic_capacity
            or self.model_runner.execute_model_state is None
        ):
            result = super().sample_tokens(grammar_output)
        else:
            # Read the shared CPU agreement before the runner clears its execute
            # state. Do not retain that state and its activation owners here.
            dp_sync = self.model_runner.execute_model_state.dp_sync
            with controller.pair(dp_sync):
                result = super().sample_tokens(grammar_output)
        if self._cq_replay is not None:
            self._cq_replay.finish_step()
        return result

    def _run_execute_model(self, scheduler_output):
        state = getattr(self, "_compressed_kv_state", None)
        if state is not None:
            # Lease the shared arena for eager work and graph replay alike.
            with state.workspace.acquire():
                return super().execute_model(scheduler_output)
        return super().execute_model(scheduler_output)

    def execute_model(self, scheduler_output):
        replay = self._cq_replay
        if replay is not None:
            replay.clear_step()
        self._get_hbm_ecc_monitor().check()
        rows = scheduler_output.total_num_scheduled_tokens
        if rows > 0:
            self._get_onchip_checker().before_batch()
        context = getattr(self, "prefix_state", None)
        if context is not None:
            context.observe_scheduler_output(scheduler_output)

        original = None
        if rows > 0 and self._eager_pp_direct_input_supported():
            original = self.model_runner.execute_model
            self.model_runner.execute_model = partial(
                _execute_with_received_pp_tensors, self.model_runner, original
            )
        try:
            from vllm_iluvatar.models.glm_loop.loop_pipeline import (
                get_glm_loop_pp_plan,
                loop_subring_pipeline_scope,
                should_use_loop_subring_pipeline,
                subring_pp_exchange,
            )

            model = getattr(self.model_runner, "model", None)
            subring_chunks = (
                should_use_loop_subring_pipeline(
                    self.vllm_config, model, scheduler_output
                )
                if rows > 0 and model is not None
                else 0
            )
            subring_plan = get_glm_loop_pp_plan(model) if subring_chunks > 0 else None

            with ExitStack() as pp_stack:
                raw_pp_recv = None
                raw_pp_send = None
                if subring_plan is not None:
                    from vllm.distributed import get_pp_group

                    _pp = get_pp_group()
                    raw_pp_recv = _pp.irecv_tensor_dict
                    raw_pp_send = _pp.isend_tensor_dict

                pp_stack.enter_context(
                    exchange_for_step(
                        self,
                        scheduler_output,
                        send_enabled=subring_plan is None
                        or subring_plan.is_last_loop_rank,
                        recv_enabled=subring_plan is None
                        or subring_plan.is_first_loop_rank,
                    )
                )

                if subring_plan is not None:
                    from vllm.distributed import get_pp_group

                    pp_stack.enter_context(
                        subring_pp_exchange(
                            get_pp_group(),
                            subring_plan,
                            rows,
                            model,
                            self.model_config.dtype,
                            self.device,
                            raw_recv=raw_pp_recv,
                            raw_send=raw_pp_send,
                        )
                    )
                    pp_stack.enter_context(loop_subring_pipeline_scope(subring_chunks))
                result = self._run_execute_model(scheduler_output)
            if replay is not None and result is not None:
                replay.finish_step()
            return result
        finally:
            if original is not None:
                self.model_runner.execute_model = original
            if context is not None:
                context.end_step()

    def _free_health_monitors(self) -> None:
        # Shutdown can run before warmup or after a partial startup failure.
        for name in ("_hbm_ecc_monitor", "_onchip_checker"):
            resource = getattr(self, name, None)
            if resource is None:
                continue
            try:
                resource.free()
            except Exception:
                # Keep the handle for retry without masking the original error.
                logger.exception("Failed to release worker resource %s", name)
            else:
                setattr(self, name, None)

    def shutdown(self) -> None:
        self._free_health_monitors()
        if self._cq_worker_state is not None:
            self._cq_worker_state.close()
            self._cq_worker_state = self._cq_replay = None
        if getattr(self, "_pp_packed_exchange", None) is not None:
            self._pp_packed_exchange.close()
            self._pp_packed_exchange = None
        drain_pp_send_wait(self)
        if getattr(self, "prefix_state", None) is not None:
            self.prefix_state.shutdown()
        orig_cls = self._try_replace_model_runner_class()
        try:
            super().shutdown()
            if self._projection_backend_scope is not None:
                scope = self._projection_backend_scope
                self._projection_backend_scope = None
                scope.close()
        finally:
            target_greedy = getattr(self.model_runner, "_cq_target_greedy", None)
            if target_greedy is not None:
                target_greedy.close()
                del self.model_runner._cq_target_greedy
            state = getattr(self, "_compressed_kv_state", None)
            if state is not None:
                state.release()
                self._compressed_kv_state = None
            index_state = getattr(self, "_indexer_kv_state", None)
            if index_state is not None:
                index_state.release()
                self._indexer_kv_state = None
            companion_state = getattr(self, "_companion_kv_state", None)
            if companion_state is not None:
                companion_state.release()
                self._companion_kv_state = None
            self.model_runner.__class__ = orig_cls

    def execute_dummy_batch(self):
        replay = self._cq_replay
        if replay is not None:
            replay.clear_step()
        num_tokens = getattr(self.model_runner, "uniform_decode_query_len", 1)
        short_circuited = False
        try:
            with idle_dummy_batch_scope():
                self.model_runner._dummy_run(
                    num_tokens, uniform_decode=True, profile_seq_lens=1
                )
                short_circuited = was_idle_dummy_short_circuited()
            if replay is not None:
                replay.finish_step()
        finally:
            if getattr(self, "prefix_state", None) is not None:
                self.prefix_state.end_step()

        model_output = _poll_kv_connector_output_after_dummy(self.model_runner)
        if short_circuited and not _model_output_has_kv_events(model_output):
            time.sleep(0.0005)
        return model_output


def _resolve_active_kv_connector(model_runner):
    runner_kc = getattr(model_runner, "kv_connector", None)
    if runner_kc is not None:
        return getattr(runner_kc, "kv_connector", None)
    try:
        from vllm.distributed.kv_transfer import (
            get_kv_transfer_group,
            has_kv_transfer_group,
        )
    except ImportError:
        return None
    return get_kv_transfer_group() if has_kv_transfer_group() else None


def _bind_empty_dummy_connector_metadata(kv_connector, cleanup: ExitStack) -> None:
    """Bind empty metadata on sub-connectors that require it during dummy poll.

    ``IluWorker.execute_dummy_batch`` invokes ``get_transfer_results(set())``
    without a preceding ``SchedulerOutput``, so ``_connector_metadata`` is
    ``None``. ``OffloadingConnector.get_finished`` asserts
    ``isinstance(self._connector_metadata, OffloadingConnectorMetadata)`` even
    though ``OffloadingConnectorWorker.get_finished`` does not read it.
    Temporarily bind an empty ``OffloadingConnectorMetadata`` (including inside
    a ``MultiConnector``) and register cleanup for each successful bind.
    """
    offloading_pair = None
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
            OffloadingConnectorMetadata,
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
            OffloadingConnector,
        )

        offloading_pair = (OffloadingConnector, OffloadingConnectorMetadata)
    except ImportError:
        pass

    upstream_mooncake_pair = None
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.connector import (
            MooncakeStoreConnector,
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (
            MooncakeStoreConnectorMetadata as UpstreamMooncakeMetadata,
        )

        upstream_mooncake_pair = (MooncakeStoreConnector, UpstreamMooncakeMetadata)
    except ImportError:
        pass

    def _visit(conn) -> None:
        if offloading_pair is not None and isinstance(conn, offloading_pair[0]):
            if not conn.has_connector_metadata():
                conn.bind_connector_metadata(
                    offloading_pair[1](load_jobs={}, store_jobs={})
                )
                cleanup.callback(conn.clear_connector_metadata)
            return
        if upstream_mooncake_pair is not None and isinstance(
            conn, upstream_mooncake_pair[0]
        ):
            if not conn.has_connector_metadata():
                conn.bind_connector_metadata(upstream_mooncake_pair[1](set(), set()))
                cleanup.callback(conn.clear_connector_metadata)
            return
        for child in getattr(conn, "_connectors", ()) or ():
            _visit(child)

    _visit(kv_connector)


def _poll_kv_connector_output_after_dummy(model_runner):
    kv_connector = _resolve_active_kv_connector(model_runner)
    if kv_connector is None:
        return None
    import torch
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

    with ExitStack() as cleanup:
        _bind_empty_dummy_connector_metadata(kv_connector, cleanup)
        with torch.inference_mode():
            transfer_results = kv_connector.get_transfer_results(set())
            invalid_block_ids = kv_connector.get_block_ids_with_load_errors()
        kv_output = KVConnectorOutput(
            finished_sending=transfer_results.finished_sending or None,
            finished_recving=transfer_results.finished_recving or None,
            failed_recving=transfer_results.failed_recving,
            invalid_block_ids=invalid_block_ids,
            kv_connector_stats=kv_connector.get_kv_connector_stats(),
            kv_cache_events=kv_connector.get_kv_connector_kv_cache_events(),
            kv_connector_worker_meta=kv_connector.build_connector_worker_meta(),
        )
    return ModelRunnerOutput.with_kv_conn_output_only(kv_output)


def _model_output_has_kv_events(model_output) -> bool:
    kv_out = getattr(model_output, "kv_connector_output", None)
    if kv_out is None:
        return False
    return bool(
        kv_out.finished_recving
        or kv_out.finished_sending
        or kv_out.failed_recving
        or kv_out.kv_connector_worker_meta
    )
