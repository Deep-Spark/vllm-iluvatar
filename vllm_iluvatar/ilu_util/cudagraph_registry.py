# SPDX-License-Identifier: Apache-2.0
"""Track V2 CUDA graph managers so a model layout change can drop their graphs."""

from __future__ import annotations

import weakref
from typing import Any

_CUDA_GRAPH_MANAGERS: weakref.WeakSet[Any] = weakref.WeakSet()


def register_cuda_graph_manager(manager: Any) -> None:
    """Remember a live V2 graph manager for layout-change invalidation."""
    _CUDA_GRAPH_MANAGERS.add(manager)


def invalidate_cuda_graph_managers() -> bool:
    """Drop captured V2 graphs so the runner falls back to eager execution.

    ``CudaGraphManager.dispatch`` returns NONE once ``_graphs_captured`` is
    cleared, so a stale FULL graph cannot replay an old router buffer.
    """
    invalidated = False
    for manager in list(_CUDA_GRAPH_MANAGERS):
        graphs = getattr(manager, "graphs", None)
        if graphs:
            graphs.clear()
            invalidated = True
        if getattr(manager, "_graphs_captured", False):
            manager._graphs_captured = False
            invalidated = True
    return invalidated
