# SPDX-License-Identifier: Apache-2.0

import importlib
import sys
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from tests.conftest import COREX11_AVAILABLE, COREX30_AVAILABLE


def _has_module(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except ModuleNotFoundError:
        return False


@pytest.fixture
def require_dsv41_kernels():
    if not COREX30_AVAILABLE:
        pytest.skip("requires a CoreX30 device")
    if not _has_module("dsv41_kernels"):
        pytest.skip("requires the external dsv41_kernels package")


@pytest.fixture
def require_dsv41_kernels_ivcore11():
    if not COREX11_AVAILABLE:
        pytest.skip("requires a CoreX11 (BI-V150S) device")
    if not _has_module("dsv41_kernels.ivcore11"):
        pytest.skip("requires dsv41_kernels.ivcore11")


@pytest.fixture
def stub_dsv41_kernels_ivcore30(monkeypatch):
    """Provide isolated dsv41_kernels.ivcore30 stubs when absent on CPU/ivcore11."""
    if COREX30_AVAILABLE:
        try:
            importlib.import_module("dsv41_kernels.ivcore30")
            yield
            return
        except (ModuleNotFoundError, OSError):
            pass

    before = set(sys.modules)
    ivcore30 = SimpleNamespace(
        attention_writer=SimpleNamespace(),
        dspark=SimpleNamespace(),
        ep_comm=SimpleNamespace(),
        routed_expert=SimpleNamespace(),
        sparse_indexer=SimpleNamespace(),
    )
    monkeypatch.setitem(
        sys.modules, "dsv41_kernels", SimpleNamespace(ivcore30=ivcore30)
    )
    monkeypatch.setitem(sys.modules, "dsv41_kernels.ivcore30", ivcore30)
    for name in (
        "attention_writer",
        "dspark",
        "ep_comm",
        "routed_expert",
        "sparse_indexer",
    ):
        monkeypatch.setitem(
            sys.modules, f"dsv41_kernels.ivcore30.{name}", getattr(ivcore30, name)
        )
    try:
        yield
    finally:
        for mod_name in sorted(
            (
                m
                for m in list(sys.modules)
                if m not in before
                and m.startswith("vllm_iluvatar.models.deepseek_v41.perf.ivcore30")
            ),
            reverse=True,
        ):
            sys.modules.pop(mod_name, None)
            if "." in mod_name:
                parent_name, child_name = mod_name.rsplit(".", 1)
                parent = sys.modules.get(parent_name)
                if parent is not None and hasattr(parent, child_name):
                    delattr(parent, child_name)
