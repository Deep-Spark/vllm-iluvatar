# SPDX-License-Identifier: Apache-2.0
import torch
import torch_iluvatar
from vllm.utils import torch_utils

from vllm_iluvatar.ilu_patch.general_patches import patch_iluvatar_set_stream


def test_patch_binds_torch_iluvatar_set_stream(monkeypatch):
    original = torch_utils.prev_set_stream
    monkeypatch.setattr(torch_iluvatar, "set_stream", original)
    assert torch_iluvatar.set_stream is not torch.cuda.set_stream

    patch_iluvatar_set_stream._apply()

    assert torch_iluvatar.set_stream is torch_utils._patched_set_stream
    assert torch.iluvatar.set_stream is torch_utils._patched_set_stream


def test_patch_updates_tls_without_recursion(monkeypatch):
    seen = []
    monkeypatch.setattr(torch_utils, "prev_set_stream", seen.append)
    monkeypatch.setattr(torch_utils._current_stream_tls, "value", None, raising=False)

    patch_iluvatar_set_stream._apply()
    sentinel = object()
    torch_iluvatar.set_stream(sentinel)

    assert seen == [sentinel]
    assert torch_utils._current_stream_tls.value is sentinel
