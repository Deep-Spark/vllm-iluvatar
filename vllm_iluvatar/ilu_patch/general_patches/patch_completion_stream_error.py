# SPDX-License-Identifier: Apache-2.0
"""Surface 0-token GenerationError in streaming /v1/completions responses.

Target   : vllm.entrypoints.openai.completion.serving.OpenAIServingCompletion
Baseline : v0.31.0
Why      : In upstream ``completion_stream_generator``, the empty-chunk filter
           ``if not delta_text and not delta_token_ids and not previous_num_tokens[i]: continue``
           runs BEFORE ``self._raise_if_error(finish_reason, request_id)``.
           When a streaming ``/v1/completions`` request fails before generating
           any token (e.g. KV transfer abort / remote producer disconnect with
           ``finish_reason == "error"``), the error output is silently skipped
           and the stream terminates with HTTP 200 and ``data: [DONE]`` instead
           of emitting an SSE error payload.
How      : Validate upstream ``completion_stream_generator`` signature at
           patch-install time (requiring ``result_generator`` and
           ``request_id`` plus ``_raise_if_error``), then wrap via
           ``inspect.signature(origin).bind`` so unrelated upstream parameter
           additions remain compatible while missing dependencies fail fast at
           startup.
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
        detail="raise GenerationError for 0-token streaming /v1/completions errors",
    )


def _validate_target(cls: type, origin) -> inspect.Signature:
    sig = inspect.signature(origin)
    if p._enabled(p.ENV_CHECK_SIGNATURE):
        missing = [name for name in _REQUIRED_PARAMS if name not in sig.parameters]
        if missing:
            raise SignatureMismatchError(
                "ILU patch_completion_stream_error signature validation failed: "
                f"OpenAIServingCompletion.completion_stream_generator is missing "
                f"required parameter(s) {missing}; live signature is {sig}."
            )
        if not callable(getattr(cls, "_raise_if_error", None)):
            raise SignatureMismatchError(
                "ILU patch_completion_stream_error validation failed: "
                "OpenAIServingCompletion._raise_if_error is missing or not callable."
            )
    return sig


def _apply() -> None:
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion

    origin = OpenAIServingCompletion.completion_stream_generator
    orig_sig = _validate_target(OpenAIServingCompletion, origin)

    @wraps(origin)
    def _ilu_completion_stream_generator(self, *args, **kwargs):
        bound = orig_sig.bind(self, *args, **kwargs)
        result_generator = bound.arguments["result_generator"]
        request_id = bound.arguments["request_id"]

        async def _guarded_result_generator():
            async for prompt_idx, res in result_generator:
                for output in getattr(res, "outputs", ()) or ():
                    if (
                        getattr(output, "finish_reason", None) == "error"
                        and not getattr(output, "text", None)
                        and not getattr(output, "token_ids", None)
                    ):
                        self._raise_if_error(output.finish_reason, request_id)
                yield prompt_idx, res

        bound.arguments["result_generator"] = _guarded_result_generator()
        return origin(*bound.args, **bound.kwargs)

    OpenAIServingCompletion.completion_stream_generator = (
        _ilu_completion_stream_generator
    )
