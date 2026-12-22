# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Upstream output loop with asynchronous long-prompt detokenization."""

import asyncio

from vllm import envs
from vllm.logger import init_logger
from vllm.v1.metrics.stats import IterationStats

from vllm_iluvatar.v1.engine.detokenizer import prepare_detokenizers

logger = init_logger(__name__)


def _run_output_handler(self):
    """Background loop: pulls from EngineCore and pushes to AsyncStreams."""
    if self.output_handler is not None:
        return

    # Ensure that the task doesn't have a circular ref back to the AsyncLLM
    # object, or else it won't be garbage collected and cleaned up properly.
    engine_core = self.engine_core
    output_processor = self.output_processor
    log_stats = self.log_stats
    # We use a mutable list for logger_manager so that it can be updated
    # during elastic EP scaling (see scale_elastic_ep) without creating
    # a circular reference via self.
    self._logger_ref = [self.logger_manager]
    logger_ref = self._logger_ref
    renderer = self.renderer
    # P0 multi-modal sender ("shadow") cache; None for text-only models.
    mm_processor_cache = renderer.mm_processor_cache
    chunk_size = envs.VLLM_V1_OUTPUT_PROC_CHUNK_SIZE

    async def output_handler():
        try:
            while True:
                # 1) Pull EngineCoreOutputs from the EngineCore.
                outputs = await engine_core.get_output_async()
                num_outputs = len(outputs.outputs)

                iteration_stats = (
                    IterationStats() if (log_stats and num_outputs) else None
                )

                # Split outputs into chunks of at most
                # VLLM_V1_OUTPUT_PROC_CHUNK_SIZE, so that we don't block the
                # event loop for too long.
                engine_core_outputs = outputs.outputs
                for start in range(0, num_outputs, chunk_size):
                    end = start + chunk_size
                    outputs_slice = engine_core_outputs[start:end]
                    # 2) Process EngineCoreOutputs.
                    await prepare_detokenizers(output_processor, outputs_slice)
                    processed_outputs = output_processor.process_outputs(
                        outputs_slice, outputs.timestamp, iteration_stats
                    )
                    # NOTE: RequestOutputs are pushed to their queues.
                    assert not processed_outputs.request_outputs

                    # 2b) Recover from P0/P1 cache drift: the engine flags hashes
                    # it couldn't find (mm_cache_miss_hashes); drop them from the
                    # P0 shadow so the client's retry resends the data and
                    # repopulates P1. Hot-path no-op (field is None otherwise).
                    if mm_processor_cache is not None:
                        for eco in outputs_slice:
                            if eco.mm_cache_miss_hashes:
                                for mm_hash in eco.mm_cache_miss_hashes:
                                    mm_processor_cache.invalidate(mm_hash)

                    # Allow other asyncio tasks to run between chunks
                    if end < num_outputs:
                        await asyncio.sleep(0)

                    # 3) Abort any reqs that finished due to stop strings.
                    if processed_outputs.reqs_to_abort:
                        await engine_core.abort_requests_async(
                            processed_outputs.reqs_to_abort
                        )

                output_processor.update_scheduler_stats(outputs.scheduler_stats)

                # 4) Logging.
                # TODO(rob): make into a coroutine and launch it in
                # background thread once Prometheus overhead is non-trivial.
                if logger_ref[0]:
                    logger_ref[0].record(
                        engine_idx=outputs.engine_index,
                        scheduler_stats=outputs.scheduler_stats,
                        iteration_stats=iteration_stats,
                        mm_cache_stats=renderer.stat_mm_cache(),
                    )
        except Exception as e:
            logger.exception("AsyncLLM output_handler failed.")
            output_processor.propagate_error(e)

    self.output_handler = asyncio.create_task(output_handler())
