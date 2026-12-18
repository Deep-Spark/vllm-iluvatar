# SPDX-License-Identifier: Apache-2.0
"""Transient scratch for eagerly warmed attention operators."""

from math import prod

import torch


def borrow_workspace_tensors(
    *specs: tuple[tuple[int, ...], torch.dtype],
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Borrow disjoint transient scratch from vLLM's shared WorkspaceManager.

    Refuses silent ``torch.empty`` fallback while a CUDA Graph is capturing so
    graph capture cannot accidentally allocate untracked scratch memory.
    """
    manager = None
    try:
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )

        if is_workspace_manager_initialized():
            manager = current_workspace_manager()
    except Exception:
        manager = None

    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    if manager is not None:
        manager_device = getattr(
            manager, "_device", getattr(manager, "device", None)
        )
        if manager_device is None or manager_device == device:
            if capturing:
                # vLLM warms each capture descriptor eagerly before recording
                # it and locks the arena after capture. During recording the
                # arena is still unlocked, so verify this lane cannot grow.
                capacity = manager._workspace_size_bytes(
                    manager._current_workspaces[manager._get_workspace_id()]
                )
                required = sum(
                    ((prod(shape) * dtype.itemsize + 255) // 256) * 256
                    for shape, dtype in specs
                )
                if required > capacity:
                    raise RuntimeError(
                        f"Attention capture requires {required} workspace bytes; "
                        f"eager warmup reserved {capacity} on this workspace lane"
                    )
            return tuple(manager.get_simultaneous(*specs))

    if capturing:
        raise RuntimeError(
            "Attention workspace requires vLLM WorkspaceManager during "
            "CUDA Graph capture; refusing silent torch.empty allocation"
        )
    return tuple(
        torch.empty(shape, dtype=dtype, device=device) for shape, dtype in specs
    )
