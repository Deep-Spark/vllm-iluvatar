# SPDX-License-Identifier: Apache-2.0
"""Tests for the ivcore11 SmallPool cudaMalloc tail-pad preload integration."""

from __future__ import annotations

import ctypes
import importlib
import json
import logging
import multiprocessing
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

vllm_envs = importlib.import_module("vllm.envs")

REPO_ROOT = Path(__file__).resolve().parents[1]
PRELOAD_C = REPO_ROOT / "csrc" / "preload" / "malloc_tail_pad.c"
PRELOAD_VER = REPO_ROOT / "csrc" / "preload" / "cudart.ver"
HELPER_PY = REPO_ROOT / "vllm_iluvatar" / "ilu_util" / "malloc_tail_pad.py"


def _lightweight_helper_loader() -> str:
    """Return Python snippet loading real ``vllm_iluvatar.envs`` + helper under ``python -S``."""
    return (
        "import logging, sys, types\n"
        f"if {str(REPO_ROOT)!r} not in sys.path:\n"
        f"    sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "_vllm = types.ModuleType('vllm')\n"
        "_vllm_logger = types.ModuleType('vllm.logger')\n"
        "_vllm_logger.init_logger = logging.getLogger\n"
        "_vllm_envs = types.ModuleType('vllm.envs')\n"
        "_vllm_envs.environment_variables = {}\n"
        "_vllm_envs.__getattr__ = lambda name: _vllm_envs.environment_variables[name]()\n"
        "_vllm.logger = _vllm_logger\n"
        "_vllm.envs = _vllm_envs\n"
        "sys.modules['vllm'] = _vllm\n"
        "sys.modules['vllm.logger'] = _vllm_logger\n"
        "sys.modules['vllm.envs'] = _vllm_envs\n"
        "import vllm_iluvatar.envs as _ilu_envs\n"
        "_ilu_envs.apply()\n"
        "import vllm_iluvatar.ilu_util.malloc_tail_pad as helper\n"
    )


@pytest.fixture(scope="module")
def preload_test_binaries(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Path]:
    return _build_preload_test_binaries(tmp_path_factory.mktemp("malloc_tail_pad_bins"))


@pytest.fixture(scope="module")
def ucx_preload_binaries(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Path, Path]:
    tmp_path = tmp_path_factory.mktemp("ucx_preload_bins")
    # Detect nested loader calls deterministically on the RTLD_LOCAL path.
    audit = tmp_path / "audit_loader.c"
    audit.write_text(
        """
#define _GNU_SOURCE
#include <link.h>
#include <stdlib.h>
typedef int (*callback_t)(struct dl_phdr_info *, size_t, void *);
extern int __real_dl_iterate_phdr(callback_t, void *);
extern void *__real_dlopen(const char *, int);
static __thread int iterating;
int __wrap_dl_iterate_phdr(callback_t fn, void *ctx) {
    ++iterating;
    int ret = __real_dl_iterate_phdr(fn, ctx);
    --iterating;
    return ret;
}
void *__wrap_dlopen(const char *name, int flags) {
    if (iterating) abort();
    return __real_dlopen(name, flags);
}
""",
        encoding="utf-8",
    )
    shim_so, mock_rt_so, _ = _build_preload_test_binaries(
        tmp_path, shim_args=(str(audit), "-Wl,--wrap=dl_iterate_phdr,--wrap=dlopen")
    )
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    assert cc is not None

    ucm_c = tmp_path / "mock_ucm_cuda.c"
    ucm_c.write_text(
        """
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>

typedef int (*cudaMalloc_fn)(void **, size_t);
static cudaMalloc_fn orig_cudaMalloc = NULL;
static size_t ucm_recorded_size = 0;

static cudaMalloc_fn ucm_reloc_get_orig_cudamalloc(void) {
    if (orig_cudaMalloc != NULL) {
        return orig_cudaMalloc;
    }
    Dl_info info;
    if (dladdr((const void *)&ucm_reloc_get_orig_cudamalloc, &info) == 0 ||
        info.dli_fname == NULL) {
        return NULL;
    }
    void *self_handle = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
    if (self_handle == NULL) {
        return NULL;
    }
    /* dlsym(self_handle, ...) searches DT_NEEDED (libcudart), skipping LD_PRELOAD! */
    orig_cudaMalloc = (cudaMalloc_fn)dlsym(self_handle, "cudaMalloc");
    dlclose(self_handle);
    return orig_cudaMalloc;
}

int ucm_cudaMalloc(void **devPtr, size_t size) {
    cudaMalloc_fn fn = ucm_reloc_get_orig_cudamalloc();
    if (fn == NULL) {
        return 1;
    }
    int ret = fn(devPtr, size);
    if (ret == 0) {
        ucm_recorded_size = size;
    }
    return ret;
}

int ucm_override_cudaMalloc(void **devPtr, size_t size) {
    return ucm_cudaMalloc(devPtr, size);
}

size_t get_ucm_recorded_size(void) {
    return ucm_recorded_size;
}
""",
        encoding="utf-8",
    )
    ucm_so = tmp_path / "libucm_cuda.so.0.0.0"
    subprocess.run(
        [
            cc,
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(ucm_c),
            "-Wl,--no-as-needed",
            str(mock_rt_so),
            f"-Wl,-rpath,{tmp_path}",
            "-ldl",
            "-o",
            str(ucm_so),
        ],
        check=True,
    )

    patchable_caller_c = tmp_path / "patchable_caller.c"
    patchable_caller_c.write_text(
        """
#include <stddef.h>

typedef int (*cudaMalloc_fn)(void **, size_t);
extern int cudaMalloc(void **devPtr, size_t size);
extern size_t get_last_cuda_malloc_size(void);

static cudaMalloc_fn got_slot = NULL;

void install_ucm_got_override(void *override_fn) {
    got_slot = (cudaMalloc_fn)override_fn;
}

size_t probe_alloc_via_got(size_t req) {
    void *ptr = NULL;
    cudaMalloc_fn target = (got_slot != NULL) ? got_slot : &cudaMalloc;
    if (target(&ptr, req) != 0) {
        return 0;
    }
    return get_last_cuda_malloc_size();
}
""",
        encoding="utf-8",
    )
    patchable_caller_so = tmp_path / "libpatchable_caller.so"
    subprocess.run(
        [
            cc,
            "-O2",
            "-shared",
            "-fPIC",
            str(patchable_caller_c),
            str(mock_rt_so),
            f"-Wl,-rpath,{tmp_path}",
            "-o",
            str(patchable_caller_so),
        ],
        check=True,
    )
    return shim_so, mock_rt_so, ucm_so, patchable_caller_so


def _build_preload_test_binaries(
    tmp_path: Path, *, shim_args=()
) -> tuple[Path, Path, Path]:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("No C compiler available")

    shim_so = tmp_path / "libilu_malloc_tail_pad.so"
    subprocess.run(
        [
            cc,
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(PRELOAD_C),
            *shim_args,
            f"-Wl,--version-script={PRELOAD_VER}",
            "-o",
            str(shim_so),
            "-ldl",
            "-lpthread",
        ],
        check=True,
    )

    mock_rt_c = tmp_path / "mock_cudart.c"
    mock_rt_c.write_text(
        """
#include <stddef.h>
#include <stdint.h>

static size_t last_size = 0;

int cudaMalloc(void **devPtr, size_t size) {
    last_size = size;
    if (devPtr) {
        *devPtr = (void *)(uintptr_t)0xdead0000ULL;
    }
    return 0;
}

size_t get_last_cuda_malloc_size(void) {
    return last_size;
}
""",
        encoding="utf-8",
    )
    mock_ver = tmp_path / "mock_cudart.ver"
    mock_ver.write_text(
        "CUDART { global: cudaMalloc; get_last_cuda_malloc_size; local: *; };\n",
        encoding="utf-8",
    )
    mock_rt_so = tmp_path / "libmock_cudart.so"
    subprocess.run(
        [
            cc,
            "-O2",
            "-shared",
            "-fPIC",
            str(mock_rt_c),
            f"-Wl,--version-script={mock_ver}",
            "-o",
            str(mock_rt_so),
        ],
        check=True,
    )

    caller_c = tmp_path / "caller.c"
    caller_c.write_text(
        """
#include <stddef.h>

extern int cudaMalloc(void **devPtr, size_t size);
extern size_t get_last_cuda_malloc_size(void);

size_t probe_alloc(size_t req) {
    void *ptr = NULL;
    if (cudaMalloc(&ptr, req) != 0) {
        return 0;
    }
    return get_last_cuda_malloc_size();
}
""",
        encoding="utf-8",
    )
    caller_so = tmp_path / "libcaller.so"
    subprocess.run(
        [
            cc,
            "-O2",
            "-shared",
            "-fPIC",
            str(caller_c),
            str(mock_rt_so),
            f"-Wl,-rpath,{tmp_path}",
            "-o",
            str(caller_so),
        ],
        check=True,
    )
    return shim_so, mock_rt_so, caller_so


def _mp_worker_probe(
    mock_rt_so: str,
    caller_so: str,
    shim_so: str,
    check_alloc: bool,
    queue: multiprocessing.Queue,
) -> None:
    helper = importlib.import_module("vllm_iluvatar.ilu_util.malloc_tail_pad")
    helper._library_path = lambda: Path(shim_so).resolve()  # type: ignore[assignment]
    helper._REPORTED_WORKER_PIDS.clear()
    active = helper.is_malloc_tail_pad_active()
    reported = helper.report_worker_malloc_tail_pad_status()
    alloc_size = -1
    if check_alloc:
        ctypes.CDLL(mock_rt_so, mode=ctypes.RTLD_GLOBAL)
        lib = ctypes.CDLL(caller_so, mode=ctypes.RTLD_GLOBAL)
        lib.probe_alloc.argtypes = [ctypes.c_size_t]
        lib.probe_alloc.restype = ctypes.c_size_t
        alloc_size = int(lib.probe_alloc(2097152))
    queue.put((active, reported, alloc_size))


@pytest.mark.parametrize(
    ("is_ivcore11", "ixmm_ll", "explicit", "expected"),
    [
        (True, None, None, False),
        (True, "0", None, False),
        (True, "1", None, True),
        (True, "1", "", True),
        (True, "1", "0", False),
        (True, "0", "1", True),
        (False, "1", None, False),
        (False, "0", "1", True),
    ],
    ids=[
        "ivcore11-default-off",
        "ivcore11-ixmm-ll-off",
        "ivcore11-ixmm-ll-auto-on",
        "ivcore11-ixmm-ll-blank-override",
        "ivcore11-explicit-off",
        "ivcore11-explicit-on",
        "other-arch-ixmm-ll-off",
        "other-arch-explicit-on",
    ],
)
def test_malloc_tail_pad_default_follows_arch_and_ixmm_ll(
    monkeypatch, is_ivcore11, ixmm_ll, explicit, expected
):
    envs = importlib.import_module("vllm_iluvatar.envs")
    arch = importlib.import_module("vllm_iluvatar.ilu_util.arch")
    monkeypatch.setattr(
        vllm_envs,
        "environment_variables",
        dict(vllm_envs.environment_variables),
    )
    if ixmm_ll is None:
        monkeypatch.delenv("VLLM_ILU_V41_IXMM_LL_DECODE", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", ixmm_ll)
    if explicit is None:
        monkeypatch.delenv("VLLM_ILU_MALLOC_TAIL_PAD", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_MALLOC_TAIL_PAD", explicit)
    monkeypatch.setattr(arch, "is_ivcore11", lambda: is_ivcore11)

    envs.apply()

    reader = vllm_envs.environment_variables["VLLM_ILU_MALLOC_TAIL_PAD"]
    assert reader() is expected


@pytest.mark.parametrize(
    "is_ivcore11,explicit,expected",
    [
        (True, None, False),
        (False, None, False),
        (True, "1", True),
    ],
)
def test_malloc_tail_pad_default_ignores_minimax_m3_switch(
    monkeypatch, is_ivcore11, explicit, expected
):
    envs = importlib.import_module("vllm_iluvatar.envs")
    arch = importlib.import_module("vllm_iluvatar.ilu_util.arch")
    monkeypatch.setattr(
        vllm_envs,
        "environment_variables",
        dict(vllm_envs.environment_variables),
    )
    monkeypatch.delenv("VLLM_ILU_V41_IXMM_LL_DECODE", raising=False)
    monkeypatch.setenv("VLLM_ILU_MINIMAX_M3_IXMM_LL_DECODE", "1")
    if explicit is None:
        monkeypatch.delenv("VLLM_ILU_MALLOC_TAIL_PAD", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_MALLOC_TAIL_PAD", explicit)
    monkeypatch.setattr(arch, "is_ivcore11", lambda: is_ivcore11)

    envs.apply()

    reader = vllm_envs.environment_variables["VLLM_ILU_MALLOC_TAIL_PAD"]
    assert reader() is expected


@pytest.mark.parametrize(
    "perf,disable_deepep,decode_ep,explicit_ixmm,is_ivcore11,expected",
    [
        ("1", "1", "deepep_low_latency", None, True, True),
        ("1", "0", "deepep_low_latency", None, True, False),
        ("1", None, "deepep_low_latency", None, True, False),
        ("1", "1", "deepep_low_latency", "0", True, False),
        ("1", "1", "deepep_low_latency", None, False, False),
        ("1", "1", None, None, True, False),
        ("0", "1", "deepep_low_latency", None, True, False),
    ],
)
def test_perf_ivcore11_decode_auto_enables_ixmm_and_tail_pad(
    monkeypatch, perf, disable_deepep, decode_ep, explicit_ixmm, is_ivcore11, expected
):
    envs = importlib.import_module("vllm_iluvatar.envs")
    arch = importlib.import_module("vllm_iluvatar.ilu_util.arch")
    monkeypatch.setattr(
        vllm_envs,
        "environment_variables",
        dict(vllm_envs.environment_variables),
    )
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", perf)
    if disable_deepep is None:
        monkeypatch.delenv("VLLM_ILU_DISABLE_DEEPEP", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_DISABLE_DEEPEP", disable_deepep)
    if decode_ep is None:
        monkeypatch.delenv("VLLM_ILU_DECODE_EP_BACKEND", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_DECODE_EP_BACKEND", decode_ep)
    if explicit_ixmm is None:
        monkeypatch.delenv("VLLM_ILU_V41_IXMM_LL_DECODE", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", explicit_ixmm)
    monkeypatch.delenv("VLLM_ILU_MALLOC_TAIL_PAD", raising=False)
    monkeypatch.setattr(arch, "is_ivcore11", lambda: is_ivcore11)

    envs.apply()
    assert vllm_envs.environment_variables["VLLM_ILU_V41_IXMM_LL_DECODE"]() is expected
    assert vllm_envs.environment_variables["VLLM_ILU_MALLOC_TAIL_PAD"]() is expected


def test_configure_preload_stages_spawn_without_claiming_parent_active(
    monkeypatch, tmp_path, caplog
):
    envs = importlib.import_module("vllm_iluvatar.envs")
    arch = importlib.import_module("vllm_iluvatar.ilu_util.arch")
    helper = importlib.import_module("vllm_iluvatar.ilu_util.malloc_tail_pad")
    monkeypatch.setattr(
        vllm_envs,
        "environment_variables",
        dict(vllm_envs.environment_variables),
    )
    envs.apply()
    assert (
        helper._library_path()
        == (Path(envs.__file__).resolve().parent / helper.PRELOAD_LIB_NAME).resolve()
    )

    fake_so = tmp_path / "libilu_malloc_tail_pad.so"
    fake_so.write_bytes(b"\x7fELF")
    symlink_so = tmp_path / "alias.so"
    symlink_so.symlink_to(fake_so)
    monkeypatch.setattr(helper, "_library_path", lambda: fake_so.resolve())
    monkeypatch.setattr(helper, "_STAGED_PIDS", set())
    monkeypatch.setattr(helper, "_REPORTED_WORKER_PIDS", set())

    monkeypatch.setattr(arch, "is_ivcore11", lambda: True)
    monkeypatch.delenv("VLLM_ILU_MALLOC_TAIL_PAD", raising=False)
    monkeypatch.delenv("VLLM_ILU_V41_IXMM_LL_DECODE", raising=False)
    monkeypatch.setenv("LD_PRELOAD", "")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    assert helper.configure_malloc_tail_pad_preload() is None
    assert os.environ["LD_PRELOAD"] == ""
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "fork"

    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    with caplog.at_level(logging.INFO):
        resolved = helper.configure_malloc_tail_pad_preload()
    assert resolved == str(fake_so.resolve())
    assert os.environ["LD_PRELOAD"] == str(fake_so.resolve())
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    assert helper.is_malloc_tail_pad_active() is False
    assert "active in worker" not in caplog.text

    # An un-preloaded in-process worker must warn rather than report active.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert helper.report_worker_malloc_tail_pad_status() is False
    assert "not active in worker" in caplog.text

    # Repeated call and symlink alias must not duplicate LD_PRELOAD entries.
    assert helper.configure_malloc_tail_pad_preload() == str(fake_so.resolve())
    assert os.environ["LD_PRELOAD"] == str(fake_so.resolve())

    monkeypatch.setenv("LD_PRELOAD", f"{symlink_so}:/other/libfoo.so")
    assert helper.configure_malloc_tail_pad_preload() == str(fake_so.resolve())
    assert os.environ["LD_PRELOAD"] == f"{symlink_so}:/other/libfoo.so"

    monkeypatch.setenv("LD_PRELOAD", "/other/libfoo.so")
    assert helper.configure_malloc_tail_pad_preload() == str(fake_so.resolve())
    assert os.environ["LD_PRELOAD"] == f"{fake_so.resolve()}:/other/libfoo.so"

    # When already preloaded before Python startup, keep fork untouched.
    monkeypatch.setattr(helper, "is_malloc_tail_pad_active", lambda: True)
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    assert helper.configure_malloc_tail_pad_preload() == str(fake_so.resolve())
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "fork"

    # Explicit disable via VLLM_ILU_MALLOC_TAIL_PAD=0 overrides auto-enable.
    monkeypatch.setenv("VLLM_ILU_MALLOC_TAIL_PAD", "0")
    monkeypatch.setenv("LD_PRELOAD", "")
    assert helper.configure_malloc_tail_pad_preload() is None
    assert os.environ["LD_PRELOAD"] == ""


def test_compiled_preload_shim_intercepts_versioned_cudamalloc(preload_test_binaries):
    shim_so, mock_rt_so, caller_so = preload_test_binaries

    def run_probe(extra_env: dict[str, str], sizes: list[int]) -> tuple[int, list[int]]:
        env = os.environ.copy()
        env.pop("VLLM_ILU_MALLOC_TAIL_PAD", None)
        env["LD_PRELOAD"] = str(shim_so)
        env.update(extra_env)
        code = (
            "import ctypes, json\n"
            f"ctypes.CDLL({str(mock_rt_so)!r}, mode=ctypes.RTLD_GLOBAL)\n"
            f"lib = ctypes.CDLL({str(caller_so)!r}, mode=ctypes.RTLD_GLOBAL)\n"
            "lib.probe_alloc.argtypes = [ctypes.c_size_t]\n"
            "lib.probe_alloc.restype = ctypes.c_size_t\n"
            "active = ctypes.CDLL(None).ilu_malloc_tail_pad_active()\n"
            f"print(json.dumps([int(active), [int(lib.probe_alloc(s)) for s in {sizes!r}]]))\n"
        )
        out = subprocess.check_output(
            [sys.executable, "-S", "-c", code], env=env, text=True
        )
        active, actual = json.loads(out.strip())
        return int(active), list(actual)

    sizes = [4096, 65536, 2097152, 4194304, 20971520]
    expected_default = [
        4096,
        65536 + 1048576,
        2097152 + 1048576,
        4194304 + 1048576,
        20971520,
    ]
    assert run_probe({}, sizes) == (1, expected_default)
    assert run_probe({"VLLM_ILU_MALLOC_TAIL_PAD": "0"}, sizes) == (0, sizes)


def test_worker_launch_modes_report_actual_preload_status(
    monkeypatch, preload_test_binaries
):
    shim_so, mock_rt_so, caller_so = preload_test_binaries
    envs = importlib.import_module("vllm_iluvatar.envs")
    helper = importlib.import_module("vllm_iluvatar.ilu_util.malloc_tail_pad")

    monkeypatch.setattr(
        vllm_envs,
        "environment_variables",
        dict(vllm_envs.environment_variables),
    )
    envs.apply()
    monkeypatch.setattr(helper, "_library_path", lambda: shim_so.resolve())
    monkeypatch.setattr(helper, "_STAGED_PIDS", set())
    monkeypatch.setattr(helper, "_REPORTED_WORKER_PIDS", set())
    monkeypatch.setenv("VLLM_ILU_MALLOC_TAIL_PAD", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    monkeypatch.setenv("LD_PRELOAD", str(mock_rt_so))

    # 1) configure_malloc_tail_pad_preload prepends shim ahead of mock_rt_so and
    #    switches fork -> spawn; spawned worker intercepts cudaMalloc (+1 MiB).
    assert helper.configure_malloc_tail_pad_preload() == str(shim_so.resolve())
    assert os.environ["LD_PRELOAD"] == f"{shim_so.resolve()}:{mock_rt_so}"
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"

    spawn_ctx = multiprocessing.get_context(os.environ["VLLM_WORKER_MULTIPROC_METHOD"])
    spawn_q = spawn_ctx.Queue()
    spawn_proc = spawn_ctx.Process(
        target=_mp_worker_probe,
        args=(str(mock_rt_so), str(caller_so), str(shim_so), True, spawn_q),
    )
    spawn_proc.start()
    spawn_proc.join(timeout=60)
    assert spawn_proc.exitcode == 0
    assert spawn_q.get(timeout=10) == (True, True, 2097152 + 1048576)

    # 2) A fork-only worker from an un-preloaded parent does NOT intercept
    #    cudaMalloc and accurately reports active=False instead of lying.
    unpreloaded_env = os.environ.copy()
    unpreloaded_env.pop("LD_PRELOAD", None)
    unpreloaded_env.pop("PYTHONPATH", None)
    unpreloaded_env["VLLM_ILU_MALLOC_TAIL_PAD"] = "1"
    fork_code = (
        "import json, multiprocessing\n"
        "from pathlib import Path\n"
        + _lightweight_helper_loader()
        + f"helper._library_path = lambda: Path({str(shim_so)!r}).resolve()\n"
        "ctx = multiprocessing.get_context('fork')\n"
        "q = ctx.Queue()\n"
        "def child(q):\n"
        "    helper._REPORTED_WORKER_PIDS.clear()\n"
        "    q.put((\n"
        "        helper.is_malloc_tail_pad_active(),\n"
        "        helper.report_worker_malloc_tail_pad_status(),\n"
        "    ))\n"
        "p = ctx.Process(target=child, args=(q,))\n"
        "p.start(); p.join(60)\n"
        "print(json.dumps(q.get(timeout=10)))\n"
    )
    fork_out = subprocess.check_output(
        [sys.executable, "-S", "-c", fork_code], env=unpreloaded_env, text=True
    )
    assert json.loads(fork_out.strip().splitlines()[-1]) == [False, False]

    # 3) Pre-exec LD_PRELOAD before Python startup covers both in-process and
    #    fork-created workers without forcing spawn.
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["LD_PRELOAD"] = f"{shim_so}:{mock_rt_so}"
    env["VLLM_ILU_MALLOC_TAIL_PAD"] = "1"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "fork"
    code = (
        "import ctypes, json, multiprocessing, os\n"
        "from pathlib import Path\n"
        f"ctypes.CDLL({str(mock_rt_so)!r}, mode=ctypes.RTLD_GLOBAL)\n"
        f"lib = ctypes.CDLL({str(caller_so)!r}, mode=ctypes.RTLD_GLOBAL)\n"
        "lib.probe_alloc.argtypes = [ctypes.c_size_t]\n"
        "lib.probe_alloc.restype = ctypes.c_size_t\n"
        + _lightweight_helper_loader()
        + f"helper._library_path = lambda: Path({str(shim_so)!r}).resolve()\n"
        "helper.configure_malloc_tail_pad_preload()\n"
        "inproc = (\n"
        "    os.environ['VLLM_WORKER_MULTIPROC_METHOD'],\n"
        "    helper.is_malloc_tail_pad_active(),\n"
        "    helper.report_worker_malloc_tail_pad_status(),\n"
        "    int(lib.probe_alloc(2097152)),\n"
        ")\n"
        "ctx = multiprocessing.get_context('fork')\n"
        "q = ctx.Queue()\n"
        "def child(q):\n"
        "    helper._REPORTED_WORKER_PIDS.clear()\n"
        "    q.put((\n"
        "        helper.is_malloc_tail_pad_active(),\n"
        "        helper.report_worker_malloc_tail_pad_status(),\n"
        "        int(lib.probe_alloc(2097152)),\n"
        "    ))\n"
        "p = ctx.Process(target=child, args=(q,))\n"
        "p.start(); p.join(60)\n"
        "print(json.dumps({'inproc': inproc, 'fork': q.get(timeout=10)}))\n"
    )
    out = subprocess.check_output(
        [sys.executable, "-S", "-c", code], env=env, text=True
    )
    parsed = json.loads(out.strip().splitlines()[-1])
    assert parsed["inproc"] == ["fork", True, True, 2097152 + 1048576]
    assert parsed["fork"] == [True, True, 2097152 + 1048576]


@pytest.mark.parametrize("versioned_front", [True, False])
def test_earlier_ld_preload_cudamalloc_library_reports_inactive(
    tmp_path, preload_test_binaries, versioned_front
):
    shim_so, mock_rt_so, caller_so = preload_test_binaries
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    assert cc is not None

    front_c = tmp_path / "front_interposer.c"
    front_c.write_text(
        """
#include <stddef.h>
#include <stdint.h>

static size_t front_seen_size = 0;

int cudaMalloc(void **devPtr, size_t size) {
    front_seen_size = size;
    if (devPtr) {
        *devPtr = (void *)(uintptr_t)0xfeed0000ULL;
    }
    return 0;
}

size_t get_front_seen_size(void) {
    return front_seen_size;
}
""",
        encoding="utf-8",
    )
    front_so = tmp_path / (
        "libfront_ver.so" if versioned_front else "libfront_unver.so"
    )
    cmd = [
        cc,
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        str(front_c),
        "-o",
        str(front_so),
    ]
    if versioned_front:
        front_ver = tmp_path / "front.ver"
        front_ver.write_text(
            "CUDART { global: cudaMalloc; get_front_seen_size; local: *; };\n",
            encoding="utf-8",
        )
        cmd.append(f"-Wl,--version-script={front_ver}")
    subprocess.run(cmd, check=True)

    probe_code = (
        "import ctypes, json, logging\n"
        "from pathlib import Path\n"
        f"ctypes.CDLL({str(mock_rt_so)!r}, mode=ctypes.RTLD_GLOBAL)\n"
        f"lib = ctypes.CDLL({str(caller_so)!r}, mode=ctypes.RTLD_GLOBAL)\n"
        "lib.probe_alloc.argtypes = [ctypes.c_size_t]\n"
        "lib.probe_alloc.restype = ctypes.c_size_t\n"
        "dflt = ctypes.CDLL(None)\n"
        "dflt.get_front_seen_size.argtypes = []\n"
        "dflt.get_front_seen_size.restype = ctypes.c_size_t\n"
        "backend_size = int(lib.probe_alloc(2097152))\n"
        "front_size = int(dflt.get_front_seen_size())\n"
        "c_active = int(dflt.ilu_malloc_tail_pad_active())\n"
        + _lightweight_helper_loader()
        + f"helper._library_path = lambda: Path({str(shim_so)!r}).resolve()\n"
        "helper._REPORTED_WORKER_PIDS.clear()\n"
        "records = []\n"
        "handler = logging.Handler()\n"
        "handler.emit = lambda r: records.append(r.getMessage())\n"
        "helper.logger.addHandler(handler)\n"
        "helper.logger.setLevel(logging.INFO)\n"
        "py_active = helper.is_malloc_tail_pad_active()\n"
        "reported = helper.report_worker_malloc_tail_pad_status()\n"
        "print(json.dumps({\n"
        "    'backend_size': backend_size,\n"
        "    'front_size': front_size,\n"
        "    'c_active': c_active,\n"
        "    'py_active': py_active,\n"
        "    'reported': reported,\n"
        "    'logs': records,\n"
        "}))\n"
    )

    def run_order(preload_order: str) -> dict[str, object]:
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["LD_PRELOAD"] = preload_order
        env["VLLM_ILU_MALLOC_TAIL_PAD"] = "1"
        out = subprocess.check_output(
            [sys.executable, "-S", "-c", probe_code], env=env, text=True
        )
        return json.loads(out.strip().splitlines()[-1])

    # front_so ahead of shim_so: cudaMalloc enters front_so without tail pad;
    # active probe must return 0/False rather than suffering GOT preemption.
    shadowed = run_order(f"{front_so}:{shim_so}")
    assert shadowed["front_size"] == 2097152
    assert shadowed["backend_size"] == 0
    assert shadowed["c_active"] == 0
    assert shadowed["py_active"] is False
    assert shadowed["reported"] is False
    assert any("not active in worker" in msg for msg in shadowed["logs"])  # type: ignore[union-attr]

    # shim_so ahead of front_so: shim_so intercepts first (+1 MiB) and reports active.
    guarded = run_order(f"{shim_so}:{front_so}")
    assert max(int(guarded["front_size"]), int(guarded["backend_size"])) == (  # type: ignore[arg-type]
        2097152 + 1048576
    )
    assert guarded["c_active"] == 1
    assert guarded["py_active"] is True
    assert guarded["reported"] is True


@pytest.mark.parametrize("ucm_rtld_global", [False, True])
def test_ucx_got_relocation_hook_does_not_bypass_tail_pad(
    ucx_preload_binaries, ucm_rtld_global
):
    """Simulate UCX libucm_cuda.so GOT patching after worker startup.

    UCX overwrites libtorch_cuda.so's cudaMalloc GOT entry with
    ucm_override_cudaMalloc -> ucm_cudaMalloc@plt, while ucm_orig_cudaMalloc
    resolves cudaMalloc via dlsym(self_handle, "cudaMalloc") (which skips
    LD_PRELOAD and lands straight in libcudart). Verify that interposing
    ucm_cudaMalloc keeps post-UCX [64 KiB, 4 MiB] allocations guarded whether
    libucm_cuda.so was dlopen'd with RTLD_LOCAL or RTLD_GLOBAL.
    """
    shim_so, mock_rt_so, ucm_so, patchable_caller_so = ucx_preload_binaries

    mode_expr = "ctypes.RTLD_GLOBAL" if ucm_rtld_global else "os.RTLD_LOCAL"
    probe_code = (
        "import ctypes, json, os\n"
        f"ctypes.CDLL({str(mock_rt_so)!r}, mode=ctypes.RTLD_GLOBAL)\n"
        f"caller = ctypes.CDLL({str(patchable_caller_so)!r}, mode=ctypes.RTLD_GLOBAL)\n"
        "caller.probe_alloc_via_got.argtypes = [ctypes.c_size_t]\n"
        "caller.probe_alloc_via_got.restype = ctypes.c_size_t\n"
        "caller.install_ucm_got_override.argtypes = [ctypes.c_void_p]\n"
        "before_ucx = int(caller.probe_alloc_via_got(2097152))\n"
        f"ucm = ctypes.CDLL({str(ucm_so)!r}, mode={mode_expr})\n"
        "ucm.get_ucm_recorded_size.argtypes = []\n"
        "ucm.get_ucm_recorded_size.restype = ctypes.c_size_t\n"
        "override_ptr = ctypes.cast(ucm.ucm_override_cudaMalloc, ctypes.c_void_p).value\n"
        "caller.install_ucm_got_override(override_ptr)\n"
        "after_small = int(caller.probe_alloc_via_got(32768))\n"
        "after_2m = int(caller.probe_alloc_via_got(2097152))\n"
        "ucm_2m = int(ucm.get_ucm_recorded_size())\n"
        "after_8m = int(caller.probe_alloc_via_got(8388608))\n"
        "active = int(ctypes.CDLL(None).ilu_malloc_tail_pad_active())\n"
        "print(json.dumps({\n"
        "    'before_ucx': before_ucx,\n"
        "    'after_small': after_small,\n"
        "    'after_2m': after_2m,\n"
        "    'ucm_2m': ucm_2m,\n"
        "    'after_8m': after_8m,\n"
        "    'active': active,\n"
        "}))\n"
    )

    def run_probe(preload: str, enabled: str = "1") -> dict[str, int]:
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["LD_PRELOAD"] = preload
        env["VLLM_ILU_MALLOC_TAIL_PAD"] = enabled
        out = subprocess.check_output(
            [sys.executable, "-S", "-c", probe_code], env=env, text=True
        )
        return json.loads(out.strip().splitlines()[-1])

    res = run_probe(str(shim_so), enabled="1")
    assert res == {
        "before_ucx": 2097152 + 1048576,
        "after_small": 32768,
        "after_2m": 2097152 + 1048576,
        "ucm_2m": 2097152 + 1048576,
        "after_8m": 8388608,
        "active": 1,
    }

    disabled = run_probe(str(shim_so), enabled="0")
    assert disabled["before_ucx"] == 2097152
    assert disabled["after_2m"] == 2097152
    assert disabled["active"] == 0

    # If libucm_cuda.so is preloaded ahead of shim_so, ucm_cudaMalloc is shadowed
    # and ilu_malloc_tail_pad_active must report 0 instead of a false positive.
    shadowed_ucm = run_probe(f"{ucm_so}:{shim_so}", enabled="1")
    assert shadowed_ucm["after_2m"] == 2097152
    assert shadowed_ucm["active"] == 0


def test_malloc_tail_pad_guard_error_respects_arch_and_explicit_disable(monkeypatch):
    from vllm_iluvatar.ilu_util import arch, malloc_tail_pad

    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    monkeypatch.delenv("VLLM_ILU_MALLOC_TAIL_PAD", raising=False)
    monkeypatch.setattr(
        vllm_envs,
        "environment_variables",
        {
            k: v
            for k, v in vllm_envs.environment_variables.items()
            if k != "VLLM_ILU_MALLOC_TAIL_PAD"
        },
    )

    monkeypatch.setattr(arch, "is_ivcore11", lambda: False)
    assert malloc_tail_pad.malloc_tail_pad_guard_error() is None

    monkeypatch.setattr(arch, "is_ivcore11", lambda: True)
    monkeypatch.setattr(
        malloc_tail_pad, "report_worker_malloc_tail_pad_status", lambda: True
    )
    assert malloc_tail_pad.malloc_tail_pad_guard_error() is None

    monkeypatch.setattr(
        malloc_tail_pad, "report_worker_malloc_tail_pad_status", lambda: False
    )
    err_inactive = malloc_tail_pad.malloc_tail_pad_guard_error()
    assert err_inactive is not None and malloc_tail_pad.PRELOAD_LIB_NAME in err_inactive

    monkeypatch.setenv("VLLM_ILU_MALLOC_TAIL_PAD", "0")
    monkeypatch.setattr(
        malloc_tail_pad, "report_worker_malloc_tail_pad_status", lambda: True
    )
    err_disabled = malloc_tail_pad.malloc_tail_pad_guard_error()
    assert err_disabled is not None and "VLLM_ILU_MALLOC_TAIL_PAD=0" in err_disabled


@pytest.fixture(scope="module")
def _gloo_guard_vote_results(
    tmp_path_factory: pytest.TempPathFactory, preload_test_binaries
) -> dict[str, tuple[dict[str, object], dict[str, object]]]:
    import socket

    tmp_path = tmp_path_factory.mktemp("gloo_guard_votes")
    shim_so, _, _ = preload_test_binaries

    worker_py = tmp_path / "gloo_guard_vote_worker.py"
    worker_py.write_text(
        """
import datetime
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
import torch.distributed as dist

from vllm_iluvatar.ilu_util import arch
from vllm_iluvatar.ilu_util import malloc_tail_pad as helper
from vllm_iluvatar.model_executor.layers.fused_moe import ilu_ixmm_ll_decode as decode
from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
    ilu_ixmm_w4a8 as w4a8_mod,
)
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    MoEComputeConfig,
    MoEComputeSelection,
    MoEWeights,
    make_moe_compute,
)

rank = int(sys.argv[1])
port = int(sys.argv[2])
out_path = Path(sys.argv[3])

arch.is_ivcore11 = lambda: True

store = dist.TCPStore(
    host_name="127.0.0.1",
    port=port,
    world_size=2,
    is_master=(rank == 0),
    timeout=datetime.timedelta(seconds=20),
)
dist.init_process_group(
    backend="gloo",
    store=store,
    rank=rank,
    world_size=2,
    timeout=datetime.timedelta(seconds=20),
)
try:
    w4a8_mod._load_ixmm_graph_group_gemm = lambda: Mock()
    w4a8_mod.ops.moe_group_gemm_swiglu_quant = (
        lambda input, i8_output=None, output_scales=None, limit=None, *, group_layout=None, backend=None: (
            i8_output,
            output_scales,
        )
    )
    tp_group = SimpleNamespace(rank_in_group=0, world_size=1, ranks=[rank])
    compute = make_moe_compute(
        MoEComputeConfig(
            hidden=512,
            intermediate=256,
            local_num_experts=2,
            global_num_experts=4,
            activation="silu",
            limit=7.0,
        ),
        MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11"),
    )
    weights = MoEWeights(
        compute.weight_spec,
        torch.zeros((2, 512, 256), dtype=torch.int8),
        torch.ones((2, 1, 512), dtype=torch.float32),
        torch.zeros((2, 256, 256), dtype=torch.int8),
        torch.ones((2, 1, 512), dtype=torch.float32),
    )

    helper._REPORTED_WORKER_PIDS.clear()
    guard = helper.report_worker_malloc_tail_pad_status()
    mock_ops = SimpleNamespace(
        uid_size=64,
        shmem_get_uid=Mock(return_value=b"x" * 64),
        shmem_init=Mock(),
        shmem_alloc=Mock(return_value=0x100000),
        shmem_free=Mock(),
        dispatch_workspace_size=Mock(return_value=512),
        dispatch_init=Mock(),
        dispatch_send=Mock(),
        dispatch_recv=Mock(),
        combine_workspace_size=Mock(return_value=512),
        combine=Mock(),
        tp_join_workspace_size=Mock(return_value=4096),
        tp_join=Mock(),
    )
    decode._load_ixmm_ops = lambda: mock_ops
    ep_group = SimpleNamespace(
        rank_in_group=rank,
        world_size=2,
        ranks=[0, 1],
        cpu_group=dist.group.WORLD,
    )
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(experts_per_token=2),
        w13_bias=None,
        w2_bias=None,
    )
    decode.enable_ixmm_ll_decode(layer, (4,))
    state = decode.maybe_prepare_layer(
        layer, compute, weights, ep_group=ep_group, tp_group=tp_group
    )
    out_path.write_text(
        json.dumps(
            {
                "guard": guard,
                "bound": state is not None,
                "shmem_init_calls": mock_ops.shmem_init.call_count,
            }
        ),
        encoding="utf-8",
    )
finally:
    dist.destroy_process_group()
""",
        encoding="utf-8",
    )

    def free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    # Run all 3 voting modes concurrently as independent 2-rank pairs so C-level
    # pthread_once initialization executes with the exact exec-time env/LD_PRELOAD.
    modes = (
        "both_ranks_guarded",
        "rank1_explicitly_disabled",
        "rank1_missing_preload",
    )
    launched: list[tuple[str, int, subprocess.Popen[str]]] = []
    out_map: dict[str, list[Path]] = {}
    try:
        for mode in modes:
            port = free_port()
            pair_outs: list[Path] = []
            for rank in (0, 1):
                env = os.environ.copy()
                py_paths = [str(REPO_ROOT)]
                if env.get("PYTHONPATH"):
                    py_paths.append(env["PYTHONPATH"])
                env["PYTHONPATH"] = ":".join(py_paths)
                env["VLLM_ILU_V41_IXMM_LL_DECODE"] = "1"
                env["VLLM_ILU_DISABLE_DEEPEP"] = "1"
                if mode == "rank1_explicitly_disabled" and rank == 1:
                    env["VLLM_ILU_MALLOC_TAIL_PAD"] = "0"
                else:
                    env.pop("VLLM_ILU_MALLOC_TAIL_PAD", None)
                if mode == "rank1_missing_preload" and rank == 1:
                    env.pop("LD_PRELOAD", None)
                else:
                    env["LD_PRELOAD"] = str(shim_so)
                out_path = tmp_path / f"{mode}_rank_{rank}.json"
                pair_outs.append(out_path)
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        str(worker_py),
                        str(rank),
                        str(port),
                        str(out_path),
                    ],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                launched.append((mode, rank, proc))
            out_map[mode] = pair_outs

        for mode, rank, proc in launched:
            try:
                stdout, stderr = proc.communicate(timeout=60)
            except subprocess.TimeoutExpired as exc:
                exc.add_note(f"mode={mode} rank={rank}")
                raise
            assert proc.returncode == 0, (
                f"mode={mode} rank={rank} exited with {proc.returncode}\n"
                f"stdout:\n{stdout}\nstderr:\n{stderr}"
            )
    finally:
        for _, _, proc in launched:
            if proc.poll() is None:
                proc.terminate()
        for _, _, proc in launched:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

    return {
        mode: (
            json.loads(out_map[mode][0].read_text(encoding="utf-8")),
            json.loads(out_map[mode][1].read_text(encoding="utf-8")),
        )
        for mode in modes
    }


@pytest.mark.parametrize(
    ("mode", "expect_rank1_guard", "expect_bound"),
    [
        ("rank1_missing_preload", False, False),
        ("rank1_explicitly_disabled", False, False),
        ("both_ranks_guarded", True, True),
    ],
)
def test_missing_or_disabled_tail_pad_on_one_gloo_rank_falls_back_before_shmem_init(
    _gloo_guard_vote_results,
    mode: str,
    expect_rank1_guard: bool,
    expect_bound: bool,
):
    r0, r1 = _gloo_guard_vote_results[mode]
    assert r0["guard"] is True
    assert r1["guard"] is expect_rank1_guard
    assert r0["bound"] is expect_bound
    assert r1["bound"] is expect_bound
    expected_shmem_inits = 1 if expect_bound else 0
    assert r0["shmem_init_calls"] == expected_shmem_inits
    assert r1["shmem_init_calls"] == expected_shmem_inits
