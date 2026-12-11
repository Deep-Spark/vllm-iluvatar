# SPDX-License-Identifier: Apache-2.0
"""Alias reasoning_content -> reasoning in chat_utils._parse_chat_message_content.

/v1/chat/completions normalizes reasoning_content -> reasoning via
ChatCompletionRequest, whereas /tokenize calls parse_chat_messages directly on
raw message dicts. Aligning them ensures /tokenize matches chat completions on
interleaved-thinking conversations (e.g. GLM-5.4).
"""

from __future__ import annotations

from functools import wraps

from vllm_iluvatar.ilu_patch.general_patch import register_once


def register() -> None:
    register_once(
        __name__,
        _apply,
        detail="Alias reasoning_content -> reasoning in chat_utils._parse_chat_message_content",
    )


def _apply() -> None:
    from vllm.entrypoints import chat_utils

    orig = chat_utils._parse_chat_message_content
    if getattr(orig, "_ilu_reasoning_content_aliased", False):
        return

    @wraps(orig)
    def _wrapped(message, *args, **kwargs):
        if (
            isinstance(message, dict)
            and message.get("reasoning") is None
            and message.get("reasoning_content") is not None
        ):
            message = {**message, "reasoning": message["reasoning_content"]}
        return orig(message, *args, **kwargs)

    _wrapped._ilu_reasoning_content_aliased = True
    chat_utils._parse_chat_message_content = _wrapped
