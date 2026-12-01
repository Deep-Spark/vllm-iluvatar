# SPDX-License-Identifier: Apache-2.0
"""Configure and verify ``LD_PRELOAD`` for the ``ivcore11`` SmallPool tail pad.

Temporary UMD workaround on ``ivcore11`` (MR), where ``sl_sme_load_*`` lacks
per-row predicates and UMD places local ``cudaMalloc`` segments and peer-mapped
SHMEM/IPC segments in a single contiguous VA arena without guard pages. Disabled
by default and auto-enabled on ``ivcore11`` only when
``VLLM_ILU_V41_IXMM_LL_DECODE=1`` (or when ``VLLM_ILU_MALLOC_TAIL_PAD=1`` is
explicitly set); intended to be reverted once UMD adds VA guard pages.
"""

from __future__ import annotations

import ctypes
import os
import re
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger(__name__)

PRELOAD_LIB_NAME = "libilu_malloc_tail_pad.so"
_STAGED_PIDS: set[tuple[int, str]] = set()
_REPORTED_WORKER_PIDS: set[int] = set()


def _is_enabled() -> bool:
    import vllm.envs as vllm_envs

    if "VLLM_ILU_MALLOC_TAIL_PAD" in vllm_envs.environment_variables:
        return bool(vllm_envs.VLLM_ILU_MALLOC_TAIL_PAD)
    from vllm_iluvatar import envs as ilu_envs

    return bool(ilu_envs.VLLM_ILU_MALLOC_TAIL_PAD)


def _library_path() -> Path:
    return (Path(__file__).resolve().parents[1] / PRELOAD_LIB_NAME).resolve()


def _preload_entries(raw: str) -> list[str]:
    stripped = raw.strip()
    if not stripped:
        return []
    return [item for item in re.split(r"[:\s]+", stripped) if item]


def is_malloc_tail_pad_active() -> bool:
    """Return True iff ``libilu_malloc_tail_pad.so`` actively interposes ``cudaMalloc``."""
    try:
        probe = ctypes.CDLL(None).ilu_malloc_tail_pad_active
    except (AttributeError, OSError):
        return False
    probe.argtypes = []
    probe.restype = ctypes.c_int
    return bool(probe())


def _ensure_preload_entry(lib_path: Path) -> str:
    lib_str = str(lib_path)
    current = os.environ.get("LD_PRELOAD", "")
    for entry in _preload_entries(current):
        if entry == lib_str:
            return lib_str
        try:
            if Path(entry).resolve() == lib_path:
                return lib_str
        except OSError:
            continue
    os.environ["LD_PRELOAD"] = f"{lib_str}:{current}" if current.strip() else lib_str
    return lib_str


def configure_malloc_tail_pad_preload() -> str | None:
    """Stage ``LD_PRELOAD`` and ensure child workers ``exec`` when needed."""
    if not _is_enabled():
        return None

    lib_path = _library_path()
    already_active = is_malloc_tail_pad_active()
    if not lib_path.is_file() and not already_active:
        logger.warning(
            "ILU: VLLM_ILU_MALLOC_TAIL_PAD is enabled, but %s was not found",
            lib_path,
        )
        return None

    lib_str = _ensure_preload_entry(lib_path) if lib_path.is_file() else str(lib_path)
    if already_active:
        return lib_str

    # Setting LD_PRELOAD inside an already-running Python process has no effect
    # on the current process or fork-only children; switch vLLM's worker
    # multiprocessing method to 'spawn' so EngineCore/Worker processes exec.
    mp_method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")
    forced_spawn = mp_method != "spawn"
    if forced_spawn:
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    stage_key = (os.getpid(), lib_str)
    if stage_key not in _STAGED_PIDS:
        _STAGED_PIDS.add(stage_key)
        if forced_spawn:
            logger.info(
                "ILU: staged LD_PRELOAD=%s and set VLLM_WORKER_MULTIPROC_METHOD='spawn' "
                "so worker processes preload the SmallPool tail guard",
                lib_str,
            )
        else:
            logger.info(
                "ILU: staged LD_PRELOAD=%s for spawned worker processes",
                lib_str,
            )
    return lib_str


def report_worker_malloc_tail_pad_status() -> bool:
    """Verify and report in the worker process whether ``cudaMalloc`` is guarded."""
    if not _is_enabled():
        return False

    pid = os.getpid()
    active = is_malloc_tail_pad_active()
    if pid not in _REPORTED_WORKER_PIDS:
        _REPORTED_WORKER_PIDS.add(pid)
        lib_path = _library_path()
        if active:
            logger.info(
                "ILU: SmallPool malloc tail-pad preload active in worker pid=%d (%s)",
                pid,
                lib_path,
            )
        else:
            logger.warning(
                "ILU: VLLM_ILU_MALLOC_TAIL_PAD is enabled, but %s is not active in "
                "worker pid=%d (non-exec workers or an earlier LD_PRELOAD entry "
                "shadowing cudaMalloc prevent interposition; export LD_PRELOAD=%s "
                "before starting Python)",
                PRELOAD_LIB_NAME,
                pid,
                lib_path,
            )
    return active


def malloc_tail_pad_guard_error() -> str | None:
    """Return a fallback reason when the current arch requires an active tail guard."""
    from vllm_iluvatar.ilu_util.arch import is_ivcore11

    if not is_ivcore11():
        return None
    if not _is_enabled():
        return (
            "ivcore11 SmallPool malloc tail-pad guard is disabled "
            "(VLLM_ILU_MALLOC_TAIL_PAD=0)"
        )
    if not report_worker_malloc_tail_pad_status():
        return (
            f"ivcore11 SmallPool malloc tail-pad preload ({PRELOAD_LIB_NAME}) "
            "is not active in this worker"
        )
    return None
