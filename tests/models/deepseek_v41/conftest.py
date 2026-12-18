# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec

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
