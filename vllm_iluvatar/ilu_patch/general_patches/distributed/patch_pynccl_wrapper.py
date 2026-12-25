# SPDX-License-Identifier: Apache-2.0
"""Wiring for Iluvatar PyNCCL optional symbols and NCCL RAS defaults.

Corresponds to: vllm/distributed/device_communicators/pynccl_wrapper.py

ILU general-plugins patch, auto-discovered from the centralized
``ilu_patch.general_patches`` package during ``register_general``.

This patch is a pure capability-table adjustment with no copied upstream method
body. Optional symbols the vendor NCCL build does not export are removed from
``NCCLLibrary.exported_functions`` before ``NCCLLibrary`` loads the shared
library.

Target   : vllm.distributed.device_communicators.pynccl_wrapper.
           NCCLLibrary.exported_functions
Baseline : v0.31.0 (db9527a468)
Why      : ``ncclCommWindowRegister`` / ``ncclCommWindowDeregister`` are only
           needed for NCCL symmetric memory, and ``ncclCommSuspend`` /
           ``ncclCommResume`` / ``ncclCommQueryProperties`` only for elastic EP.
           Upstream tolerates the window APIs and ``ncclCommSuspend`` /
           ``ncclCommResume`` being absent only on ROCm (re-raising everywhere
           else, while ``ncclCommQueryProperties`` is already optional
           upstream), and ``PyNcclCommunicator`` turns that into
           ``disabled=True``, so one missing optional symbol silently makes
           every send and recv a no-op. On AFD that is silent data loss:
           attention and FFN exchange nothing, output stays fluent but wrong,
           and gsm8k scores 0.
           Additionally, CoreX NCCL RAS peer updates can segfault during
           warmup at ``ras/peers.cc:549`` (``rasMsgHandlePeersUpdate``).
How      : probe the NCCL library that is about to be loaded and filter only
           the optional symbols it really lacks, force the symmetric memory env
           switches off for Iluvatar, and default ``NCCL_RAS_ENABLE=0``
           (honoring explicit user overrides).
Scope    : PyNCCL optional capabilities and NCCL RAS default on Iluvatar only.
Remove   : optional-symbol filter when upstream tolerates these symbols being
           absent off ROCm too; ``NCCL_RAS_ENABLE`` default when CoreX NCCL
           fixes ``ras/peers.cc:549``.
"""

from __future__ import annotations

import ctypes
import importlib
import os

from vllm.logger import init_logger

from vllm_iluvatar.ilu_patch import general_patch as p

logger = init_logger(__name__)

_OPTIONAL_NCCL_SYMM_MEM_FUNCS = {
    "ncclCommWindowRegister",
    "ncclCommWindowDeregister",
}

# Elastic-EP suspend/resume APIs. ``NCCLLibrary`` binds every exported symbol
# eagerly, and ``PyNcclCommunicator`` turns the resulting AttributeError into a
# silently disabled communicator, so a single missing optional symbol makes
# every PyNCCL send/recv a no-op.
_OPTIONAL_NCCL_ELASTIC_EP_FUNCS = {
    "ncclCommSuspend",
    "ncclCommResume",
    "ncclCommQueryProperties",
}

_OPTIONAL_NCCL_FUNCS = _OPTIONAL_NCCL_SYMM_MEM_FUNCS | _OPTIONAL_NCCL_ELASTIC_EP_FUNCS


def register() -> None:
    """Register Iluvatar PyNCCL optional-symbol capability override."""
    p.register_once(
        __name__,
        _apply,
        detail="PyNCCL optional symbol filter",
    )


def _absent_optional_symbols(community) -> set[str]:
    """Optional symbols the NCCL library about to be loaded does not export.

    Filtering unconditionally would also make ``NCCLLibrary.has_symbol``
    report a symbol absent on builds that do have it, so callers would skip a
    feature the library supports. Probing keeps the capability where it
    exists: corex's ixccl 2.28.9 exports none of the elastic-EP symbols while
    2.29.7 exports all of them.

    ``find_nccl_library`` is the same resolver ``NCCLLibrary.__init__`` uses,
    and ``dlopen`` reuses the already-mapped shared object in-process, so this
    does not load anything the constructor would not load moments later. If the
    probe cannot run, fall back to filtering every optional symbol, which is
    always safe.
    """
    try:
        so_file = community.find_nccl_library()
        lib = ctypes.CDLL(so_file)
    except Exception as exc:
        logger.warning(
            "Could not probe the NCCL library for optional symbols (%s); "
            "filtering all of them.",
            exc,
        )
        return set(_OPTIONAL_NCCL_FUNCS)

    return {name for name in _OPTIONAL_NCCL_FUNCS if not hasattr(lib, name)}


def _apply() -> None:
    community = importlib.import_module(
        "vllm.distributed.device_communicators.pynccl_wrapper"
    )

    # Keep later dynamic reads from vllm.envs on the non-symmetric-memory path,
    # and apply NCCL env defaults before ctypes.CDLL loads the shared library.
    os.environ["VLLM_USE_NCCL_SYMM_MEM"] = "0"
    os.environ["VLLM_ALLREDUCE_USE_SYMM_MEM"] = "0"
    # Disable NCCL RAS peer updates by default to avoid ras/peers.cc:549
    # segfaults (rasMsgHandlePeersUpdate) observed during warmup on CoreX NCCL.
    os.environ.setdefault("NCCL_RAS_ENABLE", "0")

    # [ILU override] NCCLLibrary.exported_functions - delta: do not require
    # the NCCL symmetric-memory window or elastic-EP suspend/resume APIs that
    # this Iluvatar NCCL build does not export.
    absent = _absent_optional_symbols(community)
    if absent:
        logger.info(
            "Iluvatar NCCL does not export %s; dropping them from the PyNCCL "
            "export table so the ordinary API stays usable.",
            ", ".join(sorted(absent)),
        )
        community.NCCLLibrary.exported_functions = [
            func
            for func in community.NCCLLibrary.exported_functions
            if func.name not in absent
        ]
