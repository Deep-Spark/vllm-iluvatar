# SPDX-License-Identifier: Apache-2.0
"""Sync torch_iluvatar.set_stream with vLLM's current_stream() tracker.

Corresponds to : torch_iluvatar.set_stream (via vllm.utils.torch_utils)
Why            : vllm.utils.torch_utils monkey-patches torch.cuda.set_stream
                 so current_stream() reads a TLS cache. On Iluvatar,
                 torch.cuda.stream(...) returns torch_iluvatar.StreamContext
                 whose __enter__/__exit__ call torch_iluvatar.set_stream
                 directly, leaving current_stream() stale across graph capture.
How            : Rebind torch_iluvatar.set_stream to torch_utils._patched_set_stream
                 via rebind_module_func when torch_iluvatar is importable.
Baseline       : v0.31.0 (db9527a468)
Scope          : all Iluvatar runs using torch.cuda.stream / graph_capture.
Remove         : when torch_iluvatar.StreamContext delegates to
                 torch.cuda.set_stream or upstream drops TLS stream caching.
"""

from __future__ import annotations

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="bind torch_iluvatar.set_stream to vllm torch_utils tracker",
    )


def _apply() -> None:
    import torch
    from vllm.utils import torch_utils

    try:
        import torch_iluvatar
    except ImportError:
        return

    patched = getattr(torch_utils, "_patched_set_stream", None)
    if patched is None or torch.cuda.set_stream is not patched:
        return
    if getattr(torch_iluvatar, "set_stream", None) is not patched:
        p.rebind_module_func(torch_iluvatar, "set_stream", patched)
