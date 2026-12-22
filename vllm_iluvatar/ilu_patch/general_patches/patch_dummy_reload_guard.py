# SPDX-License-Identifier: Apache-2.0
"""Reject in-place weight updates after ``--load-format dummy``.

Corresponds to: vllm/v1/worker/gpu_worker.py
                ``Worker.reload_weights`` / ``Worker._start_weight_update``
Why           : Dummy bringup is one-shot. RLHF / IPC ``update_weights`` only
                calls ``model.load_weights`` and would silently keep dummy
                contract tensors. Bind lives in ``patch_load_mode``; this
                module only installs the Worker guards.
How           : ``getattr`` the two Worker methods. Missing → ``warning_once``
                and skip. A rename must not abort other general patches.
Remove        : if upstream rejects dummy reload / update_weights.
"""

from __future__ import annotations

import functools

from vllm.logger import init_logger

from vllm_iluvatar.ilu_patch import general_patch as p

logger = init_logger(__name__)


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="reject dummy weight reload / update_weights",
    )


def wrap_worker_reload_guards(worker_cls) -> None:
    """Install dummy one-shot guards. Missing methods warn and skip."""
    from vllm_iluvatar.model_executor.layers.quantization.common.load_mode import (
        require_reloadable,
    )

    orig_reload = getattr(worker_cls, "reload_weights", None)
    if orig_reload is None:
        logger.warning_once("Worker.reload_weights missing; dummy reload guard skipped")
    else:

        @functools.wraps(orig_reload)
        def reload_weights(self, *args, **kwargs):
            require_reloadable(where="reload_weights")
            return orig_reload(self, *args, **kwargs)

        worker_cls.reload_weights = reload_weights

    orig_start = getattr(worker_cls, "_start_weight_update", None)
    if orig_start is None:
        logger.warning_once(
            "Worker._start_weight_update missing; dummy update_weights guard skipped"
        )
        return

    @functools.wraps(orig_start)
    def _start_weight_update(self, is_draft: bool = False):
        require_reloadable(where="update_weights")
        return orig_start(self, is_draft=is_draft)

    worker_cls._start_weight_update = _start_weight_update


def _apply() -> None:
    from vllm.v1.worker.gpu_worker import Worker

    wrap_worker_reload_guards(Worker)
