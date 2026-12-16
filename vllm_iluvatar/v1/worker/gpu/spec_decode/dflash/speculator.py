# SPDX-License-Identifier: Apache-2.0
"""DFlash graph policy shared by speculative decoding subclasses."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger

logger = init_logger(__name__)


def make_init_cudagraph_manager(
    orig_init_cg: Callable[..., None],
) -> Callable[..., None]:
    @functools.wraps(orig_init_cg)
    def init_cudagraph_manager(self: Any, cudagraph_mode: CUDAGraphMode) -> None:
        if getattr(self.speculative_config, "enforce_eager", False):
            # A subclass may capture just its backbone and sample eagerly.
            init_partial = getattr(self, "_ilu_try_init_eager_graph", None)
            if init_partial is not None and init_partial(orig_init_cg, cudagraph_mode):
                return
            logger.info(
                "%s speculator has enforce_eager=True; running the draft eagerly.",
                self._speculator_name,
            )
            cudagraph_mode = CUDAGraphMode.NONE
        orig_init_cg(self, cudagraph_mode)

    return init_cudagraph_manager


def make_capture(orig_capture: Callable[..., None]) -> Callable[..., None]:
    """Skip CUDA graph capture when the DFlash/DSpark speculator runs eagerly."""

    @functools.wraps(orig_capture)
    def capture(self: Any) -> None:
        assert self.query_cudagraph_manager is not None
        if self.query_cudagraph_manager.cudagraph_mode == CUDAGraphMode.NONE:
            logger.info(
                "Skipping CUDA graph capture for %s speculator (eager mode).",
                self._speculator_name,
            )
            return
        capture_with_warmup = getattr(self, "_ilu_capture_with_vocab_warmup", None)
        if capture_with_warmup is not None:
            return capture_with_warmup(orig_capture)
        orig_capture(self)

    return capture
