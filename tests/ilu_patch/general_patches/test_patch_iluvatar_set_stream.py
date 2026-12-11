# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for patch_iluvatar_set_stream using a synthetic torch_iluvatar module."""

from __future__ import annotations

import sys
from types import ModuleType

import torch
from vllm.utils import torch_utils

from vllm_iluvatar.ilu_patch.general_patches import patch_iluvatar_set_stream


def _install_fake_torch_iluvatar(monkeypatch, orig_set_stream):
    mod = ModuleType("torch_iluvatar")
    mod.set_stream = orig_set_stream
    consumer = ModuleType("torch_iluvatar.stream_consumer")
    consumer.set_stream = orig_set_stream
    monkeypatch.setitem(sys.modules, "torch_iluvatar", mod)
    monkeypatch.setitem(sys.modules, "torch_iluvatar.stream_consumer", consumer)
    return mod, consumer


def test_patch_binds_torch_iluvatar_set_stream(monkeypatch):
    def fake_orig(stream):
        return stream

    def fake_patched(stream):
        torch_utils._current_stream_tls.value = stream
        return fake_orig(stream)

    mod, consumer = _install_fake_torch_iluvatar(monkeypatch, fake_orig)
    monkeypatch.setattr(torch_utils, "_patched_set_stream", fake_patched, raising=False)
    monkeypatch.setattr(torch.cuda, "set_stream", fake_patched)

    patch_iluvatar_set_stream._apply()

    assert mod.set_stream is fake_patched
    assert consumer.set_stream is fake_patched


def test_patch_updates_tls_without_recursion(monkeypatch):
    seen = []

    def fake_orig(stream):
        seen.append(stream)

    def fake_patched(stream):
        torch_utils._current_stream_tls.value = stream
        fake_orig(stream)

    mod, _ = _install_fake_torch_iluvatar(monkeypatch, fake_orig)
    monkeypatch.setattr(torch_utils, "_patched_set_stream", fake_patched, raising=False)
    monkeypatch.setattr(torch.cuda, "set_stream", fake_patched)
    monkeypatch.setattr(torch_utils._current_stream_tls, "value", None, raising=False)

    patch_iluvatar_set_stream._apply()
    sentinel = object()
    mod.set_stream(sentinel)

    assert seen == [sentinel]
    assert torch_utils._current_stream_tls.value is sentinel


def test_patch_noop_when_torch_iluvatar_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_iluvatar", None)
    patch_iluvatar_set_stream._apply()
