# SPDX-License-Identifier: Apache-2.0
"""Optional implementations that block-scaled linear kernels may delegate to."""

from __future__ import annotations

_LINEAR_EXTENSION = None


def register_linear_extension(extension: object) -> None:
    """Install an optional quantization and output-selection implementation."""
    global _LINEAR_EXTENSION
    _LINEAR_EXTENSION = extension


def get_linear_extension() -> object | None:
    return _LINEAR_EXTENSION


def unregister_linear_extension() -> None:
    global _LINEAR_EXTENSION
    _LINEAR_EXTENSION = None
