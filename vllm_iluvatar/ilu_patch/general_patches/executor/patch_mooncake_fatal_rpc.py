# SPDX-License-Identifier: Apache-2.0
"""Route fatal Mooncake model RPC errors to the vLLM worker-death monitor.

Corresponds to: vllm/v1/executor/multiproc_executor.py
Target        : WorkerProc.handle_output
Baseline      : v0.31.0 (341bf7d4)
Why           : A peer blocked in a collective can delay the fatal RPC reply.
How           : Exit the faulting process and let the executor's monitor stop peers.
Scope         : Fatal Mooncake errors from multiprocessing worker RPCs.
Remove        : When upstream exposes a fatal RPC path that stops the worker group.
"""

import os
from functools import wraps

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.errors import (
    MooncakeWorkerFatalError,
)
from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(__name__, _apply, detail="Mooncake fatal model RPC handling")


def _apply() -> None:
    from vllm.v1.executor.multiproc_executor import WorkerProc

    original = WorkerProc.handle_output

    @wraps(original)
    def handle_output(self, output):
        if isinstance(output, MooncakeWorkerFatalError):
            # The RPC loop has already logged the exception. A FAILURE reply
            # can be stuck behind a peer's reply in rank order. Exiting here
            # wakes the executor monitor without draining a broken TP group.
            os._exit(1)
        return original(self, output)

    # [ILU override] WorkerProc.handle_output - stop on fatal Mooncake errors.
    WorkerProc.handle_output = handle_output
