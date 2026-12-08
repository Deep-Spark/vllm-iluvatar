# SPDX-License-Identifier: Apache-2.0
"""Sync ``torch_iluvatar.set_stream`` with vLLM's ``current_stream()`` tracker.

``vllm.utils.torch_utils`` monkey-patches ``torch.cuda.set_stream`` so that
``current_stream()`` can read a thread-local cache without calling into C++.
On Iluvatar, ``torch.cuda.stream(...)`` returns ``torch_iluvatar.StreamContext``
whose ``__enter__``/``__exit__`` invoke ``torch_iluvatar.set_stream`` directly,
bypassing ``torch.cuda.set_stream``. Any code entering ``graph_capture()``
after a default-stream restore (for example between CUDA-graph memory profiling
and final graph capture) therefore saw a stale default stream from
``current_stream()`` and failed ``capture_begin()``.

Target   : torch_iluvatar.set_stream
Baseline : v0.31.0 (db9527a468)
Scope    : all Iluvatar runs using ``torch.cuda.stream`` / ``graph_capture``.
Remove   : when ``torch_iluvatar.StreamContext`` delegates to
           ``torch.cuda.set_stream`` or upstream drops TLS stream caching.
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
    import torch_iluvatar
    from vllm.utils import torch_utils

    patched = getattr(torch_utils, "_patched_set_stream", None)
    if patched is None or torch.cuda.set_stream is not patched:
        return
    if torch_iluvatar.set_stream is not patched:
        torch_iluvatar.set_stream = patched
