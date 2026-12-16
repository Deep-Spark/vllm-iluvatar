# SPDX-License-Identifier: Apache-2.0
"""Surface 0-token GenerationError in streaming completion and chat responses.

Target   : vllm.entrypoints.openai.completion.serving.OpenAIServingCompletion
           vllm.entrypoints.openai.chat_completion.serving.OpenAIServingChat
Baseline : v0.31.0
Why      : In upstream ``completion_stream_generator`` and
           ``chat_completion_stream_generator``, the empty-chunk filter
           (``not delta_text and not delta_token_ids/output.token_ids and not
           previous_num_tokens[i]: continue``) runs BEFORE
           ``self._raise_if_error(finish_reason, request_id)``.
           When a streaming ``/v1/completions`` or ``/v1/chat/completions``
           request fails before generating any token (e.g. KV transfer abort /
           timeout / remote producer disconnect with
           ``finish_reason == "error"``), the error output is silently skipped
           and the stream terminates with HTTP 200 and ``data: [DONE]`` instead
           of emitting an SSE error payload.
How      : Validate upstream generator signatures at patch-install time
           (requiring ``result_generator`` and ``request_id`` plus
           ``_raise_if_error``), then wrap via ``inspect.signature(origin).bind``
           so unrelated upstream parameter additions remain compatible while
           missing dependencies fail fast at startup.
"""

from __future__ import annotations

import inspect
from functools import wraps

from vllm_iluvatar.ilu_patch import general_patch as p
from vllm_iluvatar.ilu_util.signature import SignatureMismatchError

_REQUIRED_PARAMS = ("self", "result_generator", "request_id")


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail=(
            "raise GenerationError for 0-token streaming "
            "/v1/completions and /v1/chat/completions errors"
        ),
    )


def _validate_target(cls: type, origin, method_name: str) -> inspect.Signature:
    sig = inspect.signature(origin)
    if p._enabled(p.ENV_CHECK_SIGNATURE):
        missing = [name for name in _REQUIRED_PARAMS if name not in sig.parameters]
        if missing:
            raise SignatureMismatchError(
                "ILU patch_completion_stream_error signature validation failed: "
                f"{cls.__name__}.{method_name} is missing "
                f"required parameter(s) {missing}; live signature is {sig}."
            )
        if not callable(getattr(cls, "_raise_if_error", None)):
            raise SignatureMismatchError(
                "ILU patch_completion_stream_error validation failed: "
                f"{cls.__name__}._raise_if_error is missing or not callable."
            )
    return sig


def _raise_if_zero_token_error(serving, res, request_id: str) -> None:
    for output in getattr(res, "outputs", ()) or ():
        if (
            getattr(output, "finish_reason", None) == "error"
            and not getattr(output, "text", None)
            and not getattr(output, "token_ids", None)
        ):
            serving._raise_if_error(output.finish_reason, request_id)


def _apply() -> None:
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion

    completion_origin = OpenAIServingCompletion.completion_stream_generator
    completion_sig = _validate_target(
        OpenAIServingCompletion, completion_origin, "completion_stream_generator"
    )

    @wraps(completion_origin)
    def _ilu_completion_stream_generator(self, *args, **kwargs):
        bound = completion_sig.bind(self, *args, **kwargs)
        result_generator = bound.arguments["result_generator"]
        request_id = bound.arguments["request_id"]

        async def _guarded_result_generator():
            async for prompt_idx, res in result_generator:
                _raise_if_zero_token_error(self, res, request_id)
                yield prompt_idx, res

        bound.arguments["result_generator"] = _guarded_result_generator()
        return completion_origin(*bound.args, **bound.kwargs)

    OpenAIServingCompletion.completion_stream_generator = (
        _ilu_completion_stream_generator
    )

    chat_origin = OpenAIServingChat.chat_completion_stream_generator
    chat_sig = _validate_target(
        OpenAIServingChat, chat_origin, "chat_completion_stream_generator"
    )

    @wraps(chat_origin)
    def _ilu_chat_completion_stream_generator(self, *args, **kwargs):
        bound = chat_sig.bind(self, *args, **kwargs)
        result_generator = bound.arguments["result_generator"]
        request_id = bound.arguments["request_id"]

        async def _guarded_result_generator():
            async for res in result_generator:
                _raise_if_zero_token_error(self, res, request_id)
                yield res

        bound.arguments["result_generator"] = _guarded_result_generator()
        return chat_origin(*bound.args, **bound.kwargs)

    OpenAIServingChat.chat_completion_stream_generator = (
        _ilu_chat_completion_stream_generator
    )
