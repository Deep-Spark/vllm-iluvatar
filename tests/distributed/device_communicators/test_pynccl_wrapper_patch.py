# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the Iluvatar PyNCCL wrapper patch."""

from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_iluvatar.ilu_patch.general_patches.distributed import patch_pynccl_wrapper


@pytest.fixture(autouse=True)
def _restore_nccl_env():
    """Restore process env vars mutated by ``patch_pynccl_wrapper._apply()``."""
    with patch.dict(os.environ, clear=False):
        yield


def _install_fake_pynccl_wrapper(monkeypatch):
    vllm = ModuleType("vllm")
    distributed = ModuleType("vllm.distributed")
    device_communicators = ModuleType("vllm.distributed.device_communicators")
    pynccl_wrapper = ModuleType("vllm.distributed.device_communicators.pynccl_wrapper")

    class NCCLLibrary:
        exported_functions = [
            SimpleNamespace(name="ncclGetVersion"),
            SimpleNamespace(name="ncclCommWindowRegister"),
            SimpleNamespace(name="ncclCommWindowDeregister"),
            SimpleNamespace(name="ncclCommSuspend"),
            SimpleNamespace(name="ncclCommResume"),
            SimpleNamespace(name="ncclCommQueryProperties"),
            SimpleNamespace(name="ncclAllReduce"),
        ]

    pynccl_wrapper.NCCLLibrary = NCCLLibrary
    vllm.distributed = distributed
    distributed.device_communicators = device_communicators
    device_communicators.pynccl_wrapper = pynccl_wrapper

    for module in (vllm, distributed, device_communicators, pynccl_wrapper):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    return NCCLLibrary


class _FakeNcclSo:
    """A loaded NCCL library exporting exactly ``symbols``."""

    def __init__(self, symbols):
        self._symbols = set(symbols)

    def __getattr__(self, name):
        if name in self._symbols:
            return object()
        raise AttributeError(name)


def _fake_probe(monkeypatch, exported):
    """Make the patch see an NCCL library that exports ``exported``."""
    module = sys.modules["vllm.distributed.device_communicators.pynccl_wrapper"]
    module.find_nccl_library = lambda: "/fake/libnccl.so.2"
    monkeypatch.setattr("ctypes.CDLL", lambda _path: _FakeNcclSo(exported))


def test_pynccl_wrapper_patch_filters_only_symbols_the_build_lacks(monkeypatch):
    """Drop what this NCCL build misses, keep what it exports.

    ``NCCLLibrary`` binds its whole export table eagerly and
    ``PyNcclCommunicator`` turns a bind failure into ``disabled=True``, which
    silently makes every send and recv a no-op. One unfiltered missing symbol
    therefore breaks all PyNCCL traffic rather than just the optional feature.
    """
    nccl_library = _install_fake_pynccl_wrapper(monkeypatch)
    # corex ixccl 2.28.9: window APIs present, elastic EP absent.
    _fake_probe(
        monkeypatch,
        {
            "ncclGetVersion",
            "ncclAllReduce",
            "ncclCommWindowRegister",
            "ncclCommWindowDeregister",
        },
    )

    patch_pynccl_wrapper._apply()

    names = [func.name for func in nccl_library.exported_functions]
    assert names == [
        "ncclGetVersion",
        "ncclCommWindowRegister",
        "ncclCommWindowDeregister",
        "ncclAllReduce",
    ]


def test_pynccl_wrapper_patch_keeps_everything_a_complete_build_exports(
    monkeypatch,
):
    """ixccl 2.29.7 exports every optional symbol, so nothing may be dropped.

    Filtering a symbol the build has would also make ``has_symbol`` report it
    absent, disabling a capability that actually works.
    """
    nccl_library = _install_fake_pynccl_wrapper(monkeypatch)
    before = [func.name for func in nccl_library.exported_functions]
    _fake_probe(monkeypatch, set(before))

    patch_pynccl_wrapper._apply()

    assert [func.name for func in nccl_library.exported_functions] == before


def test_pynccl_wrapper_patch_filters_everything_when_probe_fails(monkeypatch):
    """No probe means no evidence, so fall back to the conservative filter."""
    nccl_library = _install_fake_pynccl_wrapper(monkeypatch)
    # No ``find_nccl_library`` on the fake module: the probe raises.

    patch_pynccl_wrapper._apply()

    names = [func.name for func in nccl_library.exported_functions]
    assert names == ["ncclGetVersion", "ncclAllReduce"]


def test_pynccl_wrapper_patch_forces_symmetric_memory_env_off(monkeypatch):
    _install_fake_pynccl_wrapper(monkeypatch)
    monkeypatch.setitem(os.environ, "VLLM_USE_NCCL_SYMM_MEM", "1")
    monkeypatch.setitem(os.environ, "VLLM_ALLREDUCE_USE_SYMM_MEM", "1")

    patch_pynccl_wrapper._apply()

    assert os.environ["VLLM_USE_NCCL_SYMM_MEM"] == "0"
    assert os.environ["VLLM_ALLREDUCE_USE_SYMM_MEM"] == "0"


def test_pynccl_wrapper_patch_defaults_nccl_ras_disabled(monkeypatch):
    _install_fake_pynccl_wrapper(monkeypatch)
    monkeypatch.delenv("NCCL_RAS_ENABLE", raising=False)
    seen_ras_during_dlopen = []
    module = sys.modules["vllm.distributed.device_communicators.pynccl_wrapper"]
    module.find_nccl_library = lambda: "/fake/libnccl.so.2"

    def _recording_cdll(_path):
        seen_ras_during_dlopen.append(os.environ.get("NCCL_RAS_ENABLE"))
        return _FakeNcclSo(set())

    monkeypatch.setattr("ctypes.CDLL", _recording_cdll)

    patch_pynccl_wrapper._apply()
    assert os.environ["NCCL_RAS_ENABLE"] == "0"
    assert seen_ras_during_dlopen == ["0"]

    monkeypatch.setenv("NCCL_RAS_ENABLE", "1")
    patch_pynccl_wrapper._apply()
    assert os.environ["NCCL_RAS_ENABLE"] == "1"
    assert seen_ras_during_dlopen == ["0", "1"]
