# SPDX-License-Identifier: Apache-2.0
"""Preserve terminal errors before skipping a zero-token chat prefill chunk."""

import inspect
import textwrap
from types import ModuleType

from vllm_iluvatar.ilu_patch import general_patch, import_hook

_SERVING = "vllm.entrypoints.openai.chat_completion.serving"
_EMPTY_CHUNK = """\
                if (
                    not delta_text
                    and not output.token_ids
                    and not previous_num_tokens[i]
                ):
                    # Chunked prefill case, don't return empty chunks
                    continue"""


def _patch_serving(module: ModuleType) -> None:
    cls = module.OpenAIServingChat
    original = cls.chat_completion_stream_generator
    if getattr(original, "_ilu_empty_chat_error", False):
        return
    lines, first_line = inspect.getsourcelines(original)
    source = textwrap.dedent("".join(lines))
    if source.count(_EMPTY_CHUNK) != 1:
        raise RuntimeError(
            "Chat streaming empty-chunk guard changed; re-sync terminal error patch"
        )
    checked = _EMPTY_CHUNK.replace(
        "# Chunked prefill case, don't return empty chunks",
        "self._raise_if_error(output.finish_reason, request_id)",
    )
    source = "\n" * (first_line - 1) + source.replace(_EMPTY_CHUNK, checked, 1)
    namespace = {}
    exec(
        compile(source, original.__code__.co_filename, "exec"),
        original.__globals__,
        namespace,
    )  # noqa: S102
    patched = namespace[original.__name__]
    patched.__qualname__ = original.__qualname__
    patched._ilu_empty_chat_error = True
    cls.chat_completion_stream_generator = patched


def register() -> None:
    general_patch.register_once(
        __name__,
        lambda: import_hook.register(_SERVING, _patch_serving),
        detail="preserve terminal errors before the first chat token",
    )
