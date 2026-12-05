# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec

import pytest


@pytest.fixture
def require_dsv41_kernels():
    if find_spec("dsv41_kernels") is None:
        pytest.skip("requires the external dsv41_kernels package")
