# SPDX-License-Identifier: Apache-2.0
"""Install independent DP and PP prefill scheduling wrappers.

Corresponds to: vllm/v1/engine/core.py at 341bf7d4.
EngineCore.step_with_batch_queue bounds initial PP admission waits when
VLLM_ILU_PP_PREFILL_COALESCE_MS is positive. DPEngineCoreProc synchronizes
prefills only with VLLM_ILU_DP_ENABLE_SYNC_PREFILLS and either a positive
VLLM_ILU_DP_MAX_REPLACEMENT_WAIT_MS or VLLM_ILU_DP_PREFILL_COALESCE_MS.
Check all enabled methods before binding.
Remove each wrapper when upstream provides equivalent scheduling.
"""

from __future__ import annotations

import inspect
import types

from vllm.logger import init_logger

from vllm_iluvatar.ilu_patch import general_patch as p

logger = init_logger(__name__)

# vLLM 341bf7d4, EngineCore.step_with_batch_queue; normalized source SHA256.
PP_BATCH_STEP_SOURCE_SHA = (
    "bf90acc52f5ba588c735e817690f8725675e6c8e2b299e7a546efeae0dcb8eeb"
)

SHOULD_THROTTLE_PREFILLS = """\
def _should_throttle_prefills(self) -> bool:
    # Throttle new prefills to cadence-aligned steps for DP balancing.
    # step_counter is identical across DP ranks. On a fresh wave the
    # counter is 0, so prefills are admitted immediately after idle.
    return (
        self.prefill_schedule_interval > 1
        and self.step_counter % self.prefill_schedule_interval != 0
    )
"""

PROCESS_ENGINE_STEP = '''\
def _process_engine_step(self) -> bool:
    """Called only when there are unfinished local requests."""
    # Step the engine core.
    outputs, model_executed = self.step_fn()
    # Put EngineCoreOutputs into the output queue.
    for output in outputs.items() if outputs else ():
        self.output_queue.put_nowait(output)
    # Post-step hook.
    self.post_step(model_executed)

    # If no model execution happened but there is still scheduler work
    # (e.g. WAITING_FOR_REMOTE_KVS or delayed KV connector frees), yield
    # the GIL briefly to allow background transfer threads to make progress.
    if not model_executed and self.scheduler.has_requests():
        time.sleep(0.001)

    return model_executed
'''

HANDLE_CLIENT_REQUEST = """\
def _handle_client_request(
    self, request_type: EngineCoreRequestType, request: Any
) -> None:
    if request_type == EngineCoreRequestType.START_DP_WAVE:
        if self.ignore_start_dp_wave:
            return
        new_wave, exclude_eng_index = request
        if exclude_eng_index != self.engine_index and (
            new_wave >= self.current_wave
        ):
            self.current_wave = new_wave
            if not self.engines_running:
                logger.debug(
                    "EngineCore starting idle loop for wave %d.",
                    new_wave,
                )
                self.engines_running = True
    else:
        super()._handle_client_request(request_type, request)
"""


def register() -> None:
    p.register_once(__name__, _apply, detail="EngineCore DP and PP prefill scheduling")


def _apply() -> None:
    import vllm.envs as envs

    coalesce_ms = envs.VLLM_ILU_PP_PREFILL_COALESCE_MS
    replacement_wait_ms = envs.VLLM_ILU_DP_MAX_REPLACEMENT_WAIT_MS
    dp_coalesce_ms = envs.VLLM_ILU_DP_PREFILL_COALESCE_MS
    sync_dp = envs.VLLM_ILU_DP_ENABLE_SYNC_PREFILLS and (
        replacement_wait_ms > 0 or dp_coalesce_ms > 0
    )
    if coalesce_ms <= 0 and not sync_dp:
        return

    from vllm.v1.engine.core import DPEngineCoreProc, EngineCore

    import vllm_iluvatar.v1.engine.core as impl

    step_with_batch_queue = None
    if coalesce_ms > 0:
        p.check_fingerprint(
            "EngineCore.step_with_batch_queue",
            inspect.getsource(EngineCore.step_with_batch_queue),
            PP_BATCH_STEP_SOURCE_SHA,
            baseline_is_hash=True,
            resync_hint="Review PP prefill admission before updating the source hash.",
        )
        step_with_batch_queue = impl._make_pp_prefill_coalesce(
            EngineCore.step_with_batch_queue, coalesce_ms / 1000
        )
        p.check_signatures(
            EngineCore,
            types.SimpleNamespace(step_with_batch_queue=step_with_batch_queue),
            ["step_with_batch_queue"],
            strict=True,
        )

    if sync_dp:
        # Even log arguments can trigger a failing lazy environment reader.
        max_defer_steps = envs.VLLM_ILU_DP_PREFILL_MAX_DEFER_STEPS
        rearm = envs.VLLM_ILU_DP_PREFILL_REARM
        dp_methods = _prepare_dp_methods(DPEngineCoreProc, impl)

    # A failed guard must leave the original methods intact for a retry.
    if step_with_batch_queue is not None:
        EngineCore.step_with_batch_queue = step_with_batch_queue
        logger.info("PP prefill initial-fill coalescing budget: %.1f ms", coalesce_ms)
    if sync_dp:
        for name, method in vars(dp_methods).items():
            setattr(DPEngineCoreProc, name, method)
        logger.info(
            "Enabled ILU synchronized DP prefills: max_defer_steps=%d, "
            "max_replacement_wait_ms=%g, initial_coalesce_ms=%g, "
            "rearm_after_admission=%s.",
            max_defer_steps,
            replacement_wait_ms,
            dp_coalesce_ms,
            rearm,
        )


def _prepare_dp_methods(dp_cls, impl):
    for name, baseline in (
        ("_should_throttle_prefills", SHOULD_THROTTLE_PREFILLS),
        ("_process_engine_step", PROCESS_ENGINE_STEP),
        ("_handle_client_request", HANDLE_CLIENT_REQUEST),
    ):
        p.check_fingerprint(
            f"DPEngineCoreProc.{name}",
            inspect.getsource(getattr(dp_cls, name)),
            baseline,
            resync_hint=f"Review _make{name} and refresh {name[1:].upper()}.",
        )

    methods = types.SimpleNamespace(
        _should_throttle_prefills=impl._make_should_throttle_prefills(
            dp_cls._should_throttle_prefills
        ),
        _process_engine_step=impl._make_process_engine_step(
            dp_cls._process_engine_step,
            community_should_throttle=dp_cls._should_throttle_prefills,
        ),
        _handle_client_request=impl._make_handle_client_request(
            dp_cls._handle_client_request
        ),
    )
    p.check_signatures(dp_cls, methods, list(vars(methods)))
    return methods
