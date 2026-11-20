# SPDX-License-Identifier: Apache-2.0
"""Iluvatar Mooncake Store V1 KV connector package."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import IluMooncakeStoreConfig
    from .connector import (
        IluMooncakeStoreConnector,
        IluMooncakeStoreKVEvents,
    )
    from .scheduler import IluMooncakeStoreScheduler
    from .worker import IluMooncakeStoreWorker

__all__ = [
    "IluMooncakeStoreConfig",
    "IluMooncakeStoreConnector",
    "IluMooncakeStoreScheduler",
    "IluMooncakeStoreWorker",
    "IluMooncakeStoreKVEvents",
]


def __getattr__(name: str):
    if name == "IluMooncakeStoreConfig":
        from .config import IluMooncakeStoreConfig

        return IluMooncakeStoreConfig
    if name in (
        "IluMooncakeStoreConnector",
        "IluMooncakeStoreKVEvents",
    ):
        from . import connector as _conn

        return getattr(_conn, name)
    if name == "IluMooncakeStoreScheduler":
        from .scheduler import IluMooncakeStoreScheduler

        return IluMooncakeStoreScheduler
    if name == "IluMooncakeStoreWorker":
        from .worker import IluMooncakeStoreWorker

        return IluMooncakeStoreWorker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
