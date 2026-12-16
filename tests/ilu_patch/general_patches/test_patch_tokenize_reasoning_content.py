# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for patch_tokenize_reasoning_content."""

from __future__ import annotations

from vllm.entrypoints import chat_utils

from vllm_iluvatar.ilu_patch import general_patch
from vllm_iluvatar.ilu_patch.general_patches.serving import (
    patch_tokenize_reasoning_content,
)


def test_aliases_reasoning_content_without_mutating_caller(monkeypatch):
    seen = []

    def fake_parse(message, *args, **kwargs):
        seen.append(message)
        return message

    monkeypatch.setattr(chat_utils, "_parse_chat_message_content", fake_parse)
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    patch_tokenize_reasoning_content.register()
    # Calling register() twice must be idempotent via register_once (no double-wrapping).
    wrapped_once = chat_utils._parse_chat_message_content
    patch_tokenize_reasoning_content.register()
    assert chat_utils._parse_chat_message_content is wrapped_once

    raw = {"role": "assistant", "content": "hi", "reasoning_content": "think"}
    out = chat_utils._parse_chat_message_content(raw)
    assert out["reasoning"] == "think"
    assert out["reasoning_content"] == "think"
    assert "reasoning" not in raw
    assert seen[-1]["reasoning"] == "think"


def test_preserves_explicit_reasoning_and_passthrough(monkeypatch):
    def fake_parse(message, *args, **kwargs):
        return message

    monkeypatch.setattr(chat_utils, "_parse_chat_message_content", fake_parse)
    patch_tokenize_reasoning_content._apply()

    both = {
        "role": "assistant",
        "reasoning": "primary",
        "reasoning_content": "fallback",
    }
    assert chat_utils._parse_chat_message_content(both) is both
    assert both["reasoning"] == "primary"

    plain = {"role": "user", "content": "hello"}
    assert chat_utils._parse_chat_message_content(plain) is plain

    non_dict = ("not", "a", "dict")
    assert chat_utils._parse_chat_message_content(non_dict) is non_dict
