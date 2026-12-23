# SPDX-License-Identifier: Apache-2.0
"""Optional implementations that router GEMMs may delegate to."""

from __future__ import annotations

_ROUTER_EXTENSION = None


def register_router_extension(extension: object) -> None:
    """Install an optional router GEMM implementation."""
    global _ROUTER_EXTENSION
    _ROUTER_EXTENSION = extension


def get_router_extension() -> object | None:
    return _ROUTER_EXTENSION


def unregister_router_extension() -> None:
    global _ROUTER_EXTENSION
    _ROUTER_EXTENSION = None
