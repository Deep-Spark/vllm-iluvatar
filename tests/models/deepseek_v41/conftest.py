# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec

import pytest

from tests.conftest import COREX30_AVAILABLE


@pytest.fixture
def require_dsv41_kernels():
    if not COREX30_AVAILABLE:
        pytest.skip("requires a CoreX30 device")
    if find_spec("dsv41_kernels") is None:
        pytest.skip("requires the external dsv41_kernels package")
