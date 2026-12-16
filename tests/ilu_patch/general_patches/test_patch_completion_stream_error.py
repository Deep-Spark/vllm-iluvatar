# SPDX-License-Identifier: Apache-2.0
"""Unit tests for 0-token streaming error surfacing in completion and chat APIs."""

from __future__ import annotations

import asyncio
import inspect
import json
from types import SimpleNamespace

import pytest
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
from vllm.outputs import CompletionOutput, RequestOutput

from vllm_iluvatar.ilu_patch.general_patches.serving import (
    patch_completion_stream_error as patch,
)
from vllm_iluvatar.ilu_util.signature import SignatureMismatchError


def _make_request_output(
    request_id: str,
    text: str,
    token_ids: list[int],
    finish_reason: str | None,
    *,
    finished: bool,
) -> RequestOutput:
    return RequestOutput(
        request_id=request_id,
        prompt="hello",
        prompt_token_ids=[1, 2],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text=text,
                token_ids=token_ids,
                cumulative_logprob=None,
                logprobs=None,
                finish_reason=finish_reason,
            )
        ],
        finished=finished,
    )


def _make_minimal_chat_serving() -> OpenAIServingChat:
    serving = object.__new__(OpenAIServingChat)
    serving.parser_cls = None
    serving.enable_force_include_usage = False
    serving.enable_log_outputs = False
    serving.request_logger = None
    serving.enable_per_request_metrics = False
    serving.return_tokens_as_token_ids = False
    serving.log_error_stack = False
    serving._include_reasoning_tokens_details = False
    serving.response_role = "assistant"
    serving.enable_auto_tools = False
    serving.tool_parser = None
    serving.reasoning_parser = None
    serving.system_fingerprint = None
    return serving


def _make_minimal_completion_serving() -> OpenAIServingCompletion:
    serving = object.__new__(OpenAIServingCompletion)
    serving.enable_force_include_usage = False
    serving.enable_log_outputs = False
    serving.request_logger = None
    serving.enable_per_request_metrics = False
    serving.return_tokens_as_token_ids = False
    serving.log_error_stack = False
    serving.system_fingerprint = None
    return serving


async def _collect_stream(async_gen) -> list[str]:
    chunks: list[str] = []
    async for chunk in async_gen:
        chunks.append(chunk)
    return chunks


@pytest.fixture
def patched_stream_generators(monkeypatch):
    orig_completion = OpenAIServingCompletion.completion_stream_generator
    orig_chat = OpenAIServingChat.chat_completion_stream_generator
    monkeypatch.setattr(
        OpenAIServingCompletion, "completion_stream_generator", orig_completion
    )
    monkeypatch.setattr(
        OpenAIServingChat, "chat_completion_stream_generator", orig_chat
    )
    patch._apply()
    yield


def test_chat_stream_surfaces_zero_token_error(patched_stream_generators):
    serving = _make_minimal_chat_serving()
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    request_id = "chatcmpl-zero-err"

    async def _results():
        yield _make_request_output(
            request_id, "", [], finish_reason="error", finished=True
        )

    chunks = asyncio.run(
        _collect_stream(
            serving.chat_completion_stream_generator(
                request=request,
                result_generator=_results(),
                request_id=request_id,
                model_name="test-model",
                conversation=[],
                tokenizer=None,
                request_metadata=SimpleNamespace(final_usage_info=None),
            )
        )
    )

    assert len(chunks) == 2
    assert chunks[0].startswith("data: ")
    payload = json.loads(chunks[0][len("data: ") :])
    assert "error" in payload
    assert chunks[1] == "data: [DONE]\n\n"


def test_chat_stream_allows_empty_prefill_chunk_before_tokens(
    patched_stream_generators,
):
    serving = _make_minimal_chat_serving()
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    request_id = "chatcmpl-prefill-empty"

    async def _results():
        yield _make_request_output(
            request_id, "", [], finish_reason=None, finished=False
        )
        yield _make_request_output(
            request_id, "hello", [42], finish_reason="stop", finished=True
        )

    chunks = asyncio.run(
        _collect_stream(
            serving.chat_completion_stream_generator(
                request=request,
                result_generator=_results(),
                request_id=request_id,
                model_name="test-model",
                conversation=[],
                tokenizer=None,
                request_metadata=SimpleNamespace(final_usage_info=None),
            )
        )
    )

    assert chunks[-1] == "data: [DONE]\n\n"
    data_payloads = [
        json.loads(c[len("data: ") :]) for c in chunks[:-1] if c.startswith("data: ")
    ]
    assert all("error" not in p for p in data_payloads)
    contents = [
        choice["delta"].get("content", "")
        for p in data_payloads
        for choice in p.get("choices", [])
    ]
    assert "".join(contents) == "hello"


def test_completion_stream_surfaces_zero_token_error(patched_stream_generators):
    serving = _make_minimal_completion_serving()
    request = CompletionRequest(
        model="test-model",
        prompt="hello",
        stream=True,
    )
    request_id = "cmpl-zero-err"

    async def _results():
        yield (
            0,
            _make_request_output(
                request_id, "", [], finish_reason="error", finished=True
            ),
        )

    call_kwargs = dict(
        request=request,
        result_generator=_results(),
        request_id=request_id,
        created_time=0,
        model_name="test-model",
        num_prompts=1,
        tokenizer=None,
        request_metadata=SimpleNamespace(final_usage_info=None),
    )
    sig = inspect.signature(OpenAIServingCompletion.completion_stream_generator)
    if "engine_inputs" in sig.parameters:
        call_kwargs["engine_inputs"] = [{"prompt_token_ids": [1, 2]}]

    chunks = asyncio.run(
        _collect_stream(serving.completion_stream_generator(**call_kwargs))
    )

    assert len(chunks) == 2
    assert chunks[0].startswith("data: ")
    payload = json.loads(chunks[0][len("data: ") :])
    assert "error" in payload
    assert chunks[1] == "data: [DONE]\n\n"


def test_validate_target_rejects_missing_params_or_error_helper():
    class _MissingParam:
        async def stream(self, request_id):
            yield request_id

        def _raise_if_error(self, finish_reason, request_id):
            pass

    class _MissingHelper:
        async def stream(self, result_generator, request_id):
            yield request_id

    with pytest.raises(SignatureMismatchError):
        patch._validate_target(_MissingParam, _MissingParam.stream, "stream")

    with pytest.raises(SignatureMismatchError):
        patch._validate_target(_MissingHelper, _MissingHelper.stream, "stream")


def test_raise_if_zero_token_error_ignores_non_zero_token_and_non_error():
    called = []
    serving = SimpleNamespace(
        _raise_if_error=lambda reason, req_id: called.append((reason, req_id))
    )

    # Non-error empty output -> ignored
    patch._raise_if_zero_token_error(
        serving,
        SimpleNamespace(
            outputs=[SimpleNamespace(finish_reason=None, text="", token_ids=[])]
        ),
        "req-1",
    )
    # Error with generated tokens -> left to upstream generator
    patch._raise_if_zero_token_error(
        serving,
        SimpleNamespace(
            outputs=[SimpleNamespace(finish_reason="error", text="hi", token_ids=[1])]
        ),
        "req-2",
    )
    assert called == []

    # 0-token error -> raises via _raise_if_error
    patch._raise_if_zero_token_error(
        serving,
        SimpleNamespace(
            outputs=[SimpleNamespace(finish_reason="error", text="", token_ids=[])]
        ),
        "req-3",
    )
    assert called == [("error", "req-3")]
