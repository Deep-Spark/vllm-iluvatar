# SPDX-License-Identifier: Apache-2.0
"""Wiring for Iluvatar PyNCCL optional symmetric-memory symbols.

Corresponds to: vllm/distributed/device_communicators/pynccl_wrapper.py

ILU general-plugins patch, auto-discovered from the centralized
``ilu_patch.general_patches`` package during ``register_general``.

This patch is a pure capability-table adjustment with no copied upstream method
body. Iluvatar NCCL builds may not expose the symmetric-memory window symbols,
so they are removed from ``NCCLLibrary.exported_functions`` before
``NCCLLibrary`` loads the shared library.

Target   : vllm.distributed.device_communicators.pynccl_wrapper.
           NCCLLibrary.exported_functions
Baseline : v0.31.0 (db9527a468)
Why      : ``ncclCommWindowRegister`` / ``ncclCommWindowDeregister`` are only
           needed for NCCL symmetric memory and may be absent in vendor NCCL
           builds. Missing them should not disable the ordinary PyNCCL API.
           Additionally, CoreX NCCL RAS peer updates can segfault during
           warmup at ``ras/peers.cc:549`` (``rasMsgHandlePeersUpdate``).
How      : filter those optional symbols, force the corresponding symmetric
           memory env switches off for Iluvatar, and default
           ``NCCL_RAS_ENABLE=0`` (honoring explicit user overrides).
Scope    : PyNCCL symmetric-memory capability and NCCL RAS default on Iluvatar
           only.
Remove   : window filter when Iluvatar NCCL supports the window registration
           APIs; ``NCCL_RAS_ENABLE`` default when CoreX NCCL fixes
           ``ras/peers.cc:549``.
"""

from __future__ import annotations

import importlib
import os

from vllm_iluvatar.ilu_patch import general_patch as p

_OPTIONAL_NCCL_SYMM_MEM_FUNCS = {
    "ncclCommWindowRegister",
    "ncclCommWindowDeregister",
}


def register() -> None:
    """Register Iluvatar PyNCCL symmetric-memory capability override."""
    p.register_once(
        __name__,
        _apply,
        detail="PyNCCL symmetric-memory symbol filter",
    )


def _apply() -> None:
    community = importlib.import_module(
        "vllm.distributed.device_communicators.pynccl_wrapper"
    )

    # [ILU override] NCCLLibrary.exported_functions - delta: do not require
    # NCCL symmetric-memory window APIs on Iluvatar vendor NCCL builds.
    community.NCCLLibrary.exported_functions = [
        func
        for func in community.NCCLLibrary.exported_functions
        if func.name not in _OPTIONAL_NCCL_SYMM_MEM_FUNCS
    ]

    # Keep later dynamic reads from vllm.envs on the non-symmetric-memory path.
    os.environ["VLLM_USE_NCCL_SYMM_MEM"] = "0"
    os.environ["VLLM_ALLREDUCE_USE_SYMM_MEM"] = "0"
    # Disable NCCL RAS peer updates by default to avoid ras/peers.cc:549
    # segfaults (rasMsgHandlePeersUpdate) observed during warmup on CoreX NCCL.
    os.environ.setdefault("NCCL_RAS_ENABLE", "0")
