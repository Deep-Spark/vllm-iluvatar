# SPDX-License-Identifier: Apache-2.0
"""Shared W8A8 INT8 quantization backends."""

from .linear import (
    IluW8A8Int8LinearBackend,
    is_ilu_w8a8_int8_scheme,
    supports_dynamic_int8_input,
)

__all__ = [
    "IluW8A8Int8LinearBackend",
    "is_ilu_w8a8_int8_scheme",
    "supports_dynamic_int8_input",
]
