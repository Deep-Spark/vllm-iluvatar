# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from types import SimpleNamespace

import pytest
from vllm.entrypoints.openai.chat_completion import serving
from vllm.outputs import CompletionOutput, RequestOutput


def step(text="", tokens=(), finish=None):
    choice = CompletionOutput(0, text, list(tokens), None, None, finish_reason=finish)
    return RequestOutput(
        "chatcmpl-replay", "test", [1, 2, 3], None, [choice], finish is not None
    )


async def generate(*steps):
    for item in steps:
        if isinstance(item, BaseException):
            raise item
        yield item


async def collect(*steps, parser=None):
    handler = object.__new__(serving.OpenAIServingChat)
    handler.response_role = "assistant"
    handler.parser_cls = type(parser) if parser is not None else None
    handler._make_parser = lambda *_: parser
    handler.system_fingerprint = None
    handler.enable_force_include_usage = False
    handler.enable_prompt_tokens_details = False
    handler.enable_per_request_metrics = False
    handler._include_reasoning_tokens_details = False
    handler.enable_log_outputs = False
    request = serving.ChatCompletionRequest(
        messages=[{"role": "user", "content": "test"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    metadata = serving.RequestResponseMetadata(request_id="chatcmpl-replay")
    return [
        frame
        async for frame in handler.chat_completion_stream_generator(
            request,
            generate(*steps),
            metadata.request_id,
            "test",
            [],
            object(),
            metadata,
        )
    ]


def decode(*steps, parser=None):
    frames = asyncio.run(collect(*steps, parser=parser))
    assert frames[-1] == "data: [DONE]\n\n"
    return [json.loads(frame.removeprefix("data: ")) for frame in frames[:-1]]


@pytest.fixture(autouse=True)
def install_patch(monkeypatch):
    from vllm_iluvatar.ilu_patch.general_patches import patch_chat_stream_errors

    cls = serving.OpenAIServingChat
    monkeypatch.setattr(
        cls, "chat_completion_stream_generator", cls.chat_completion_stream_generator
    )
    patch_chat_stream_errors._patch_serving(serving)


@pytest.mark.parametrize(
    "steps",
    [
        (step(finish="error"),),
        (step(), step(finish="error")),
        (step("hello", [42]), step(finish="error")),
    ],
)
def test_errors_use_existing_openai_error_frame(steps):
    frames = decode(*steps)
    assert frames[-1]["error"]["code"] == 500
    assert frames[-1]["error"]["message"] == "Internal server error"
    assert sum("error" in frame for frame in frames) == 1


@pytest.mark.parametrize("finish", ["stop", "length"])
def test_empty_prefill_keeps_normal_stream(finish):
    frames = decode(step(), step("hello", [42], finish))
    choices = [c for frame in frames for c in frame.get("choices", [])]
    assert [c["delta"].get("content") for c in choices] == ["", "hello"]
    assert [c.get("finish_reason") for c in choices] == [None, finish]
    assert frames[-1]["usage"]["completion_tokens"] == 1
    assert all("error" not in frame for frame in frames)


def test_tool_call_after_empty_prefill():
    delta = serving.DeltaMessage(
        tool_calls=[
            {
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {"name": "look_up", "arguments": "{}"},
            }
        ]
    )
    parser = SimpleNamespace(parse_delta=lambda **_: delta)
    frames = decode(step(), step("tool", [42], "stop"), parser=parser)
    choice = frames[-2]["choices"][0]
    assert choice["delta"]["tool_calls"][0]["function"]["name"] == "look_up"
    assert choice["finish_reason"] == "tool_calls"


def test_stream_cancellation_propagates():
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(collect(step(), asyncio.CancelledError()))
