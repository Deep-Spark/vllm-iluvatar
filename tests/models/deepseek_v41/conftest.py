# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec

import pytest

from tests.conftest import COREX11_AVAILABLE, COREX30_AVAILABLE


@pytest.fixture
def require_dsv41_kernels():
    if not COREX30_AVAILABLE:
        pytest.skip("requires a CoreX30 device")
    if find_spec("dsv41_kernels") is None:
        pytest.skip("requires the external dsv41_kernels package")


@pytest.fixture
def require_dsv41_ivcore11_kernels():
    if not COREX11_AVAILABLE:
        pytest.skip("requires a CoreX11 (BI-V150S) device")
    if find_spec("dsv41_kernels.ivcore11") is None:
        pytest.skip("requires dsv41_kernels.ivcore11")
