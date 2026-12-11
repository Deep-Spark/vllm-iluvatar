# SPDX-License-Identifier: Apache-2.0
"""Alias reasoning_content -> reasoning in chat_utils._parse_chat_message_content.

Corresponds to : vllm/entrypoints/chat_utils.py
Target         : vllm.entrypoints.chat_utils._parse_chat_message_content
Baseline       : v0.31.0 (db9527a468)
Why            : /v1/chat/completions normalizes reasoning_content -> reasoning
                 via ChatCompletionRequest, whereas /tokenize calls
                 parse_chat_messages directly on raw message dicts. Aligning them
                 ensures /tokenize matches chat completions on interleaved-thinking
                 conversations (e.g. GLM-5.4).
How            : Wrap chat_utils._parse_chat_message_content via rebind_module_func;
                 idempotency is owned by register_once.
Scope          : All /tokenize requests containing assistant reasoning_content.
Remove         : When upstream vLLM normalizes reasoning_content in chat_utils.
"""

from __future__ import annotations

from functools import wraps

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="Alias reasoning_content -> reasoning in chat_utils._parse_chat_message_content",
    )


def _apply() -> None:
    from vllm.entrypoints import chat_utils

    orig = chat_utils._parse_chat_message_content

    @wraps(orig)
    def _wrapped(message, *args, **kwargs):
        if (
            isinstance(message, dict)
            and message.get("reasoning") is None
            and message.get("reasoning_content") is not None
        ):
            message = {**message, "reasoning": message["reasoning_content"]}
        return orig(message, *args, **kwargs)

    p.rebind_module_func(chat_utils, "_parse_chat_message_content", _wrapped)
