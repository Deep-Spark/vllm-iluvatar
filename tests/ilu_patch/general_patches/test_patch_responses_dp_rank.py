# SPDX-License-Identifier: Apache-2.0
"""Unit tests for preserving X-data-parallel-rank in /v1/responses."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses
from vllm.outputs import CompletionOutput, RequestOutput

from vllm_iluvatar.ilu_patch.general_patches.serving import (
    patch_responses_dp_rank as patch,
)
from vllm_iluvatar.ilu_util.signature import SignatureMismatchError


@pytest.fixture
def patched_responses_serving(monkeypatch):
    orig_create = OpenAIServingResponses._create_responses
    orig_gen = OpenAIServingResponses._generate_with_builtin_tools
    monkeypatch.setattr(OpenAIServingResponses, "_create_responses", orig_create)
    monkeypatch.setattr(
        OpenAIServingResponses, "_generate_with_builtin_tools", orig_gen
    )
    patch._apply()
    yield


def _make_raw_request(headers: dict[str, str] | None = None):
    return SimpleNamespace(
        headers=headers or {},
        state=SimpleNamespace(),
    )


def _make_serving_with_real_create(monkeypatch, engine_client, *, num_turns: int = 1):
    """Build a minimal OpenAIServingResponses-like harness bound with patched methods."""

    class _FakeResponsesServing:
        _get_data_parallel_rank = staticmethod(
            OpenAIServingResponses._get_data_parallel_rank
        )

        def __init__(self):
            self.engine_client = engine_client

        async def _create_responses(self, request, raw_request=None):
            gen = self._generate_with_builtin_tools(
                request_id=request.request_id,
                engine_input={"prompt_token_ids": [1, 2]},
                sampling_params=SimpleNamespace(),
                context=SimpleNamespace(),
            )
            if request.stream:

                async def _stream():
                    async for item in gen:
                        yield item

                return _stream()
            if request.background:

                async def _bg():
                    return [item async for item in gen]

                return await asyncio.create_task(_bg())
            return [item async for item in gen]

        async def _generate_with_builtin_tools(
            self,
            request_id: str,
            engine_input,
            sampling_params,
            context,
        ):
            for turn in range(num_turns):
                await asyncio.sleep(0)
                gen = self.engine_client.generate(
                    engine_input,
                    sampling_params,
                    f"{request_id}_{turn}",
                )
                async for out in gen:
                    yield out

    monkeypatch.setattr(
        "vllm.entrypoints.openai.responses.serving.OpenAIServingResponses",
        _FakeResponsesServing,
    )
    patch._apply()
    return _FakeResponsesServing()


class _FakeEngineClient:
    def __init__(self):
        self.calls: list[tuple[str, int | None]] = []

    async def generate(
        self,
        engine_input,
        sampling_params,
        request_id: str,
        *,
        data_parallel_rank: int | None = None,
        **kwargs,
    ):
        self.calls.append((request_id, data_parallel_rank))
        await asyncio.sleep(0)
        yield RequestOutput(
            request_id=request_id,
            prompt="hi",
            prompt_token_ids=[1, 2],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="ok",
                    token_ids=[3],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason="stop",
                )
            ],
            finished=True,
        )


def test_responses_preserves_dp_rank_non_streaming_and_zero(monkeypatch):
    engine = _FakeEngineClient()
    serving = _make_serving_with_real_create(monkeypatch, engine, num_turns=2)

    req_zero = SimpleNamespace(request_id="resp-0", stream=False, background=False)
    out_zero = asyncio.run(
        serving._create_responses(
            req_zero, _make_raw_request({"X-data-parallel-rank": "0"})
        )
    )
    assert len(out_zero) == 2
    assert engine.calls == [("resp-0_0", 0), ("resp-0_1", 0)]


def test_responses_preserves_dp_rank_streaming_and_background(monkeypatch):
    engine = _FakeEngineClient()
    serving = _make_serving_with_real_create(monkeypatch, engine, num_turns=2)

    async def _run():
        stream_req = SimpleNamespace(
            request_id="resp-stream", stream=True, background=False
        )
        stream_gen = await serving._create_responses(
            stream_req, _make_raw_request({"X-data-parallel-rank": "3"})
        )
        stream_out = [item async for item in stream_gen]
        assert len(stream_out) == 2

        bg_req = SimpleNamespace(request_id="resp-bg", stream=False, background=True)
        bg_out = await serving._create_responses(
            bg_req, _make_raw_request({"X-data-parallel-rank": "2"})
        )
        assert len(bg_out) == 2

        none_req = SimpleNamespace(
            request_id="resp-none", stream=False, background=False
        )
        none_out = await serving._create_responses(none_req, _make_raw_request({}))
        assert len(none_out) == 2

    asyncio.run(_run())
    assert engine.calls == [
        ("resp-stream_0", 3),
        ("resp-stream_1", 3),
        ("resp-bg_0", 2),
        ("resp-bg_1", 2),
        ("resp-none_0", None),
        ("resp-none_1", None),
    ]


def test_responses_dp_rank_isolated_across_concurrent_requests(monkeypatch):
    engine = _FakeEngineClient()
    serving = _make_serving_with_real_create(monkeypatch, engine, num_turns=2)

    async def _run():
        r1 = serving._create_responses(
            SimpleNamespace(request_id="req-a", stream=False, background=False),
            _make_raw_request({"X-data-parallel-rank": "1"}),
        )
        r2 = serving._create_responses(
            SimpleNamespace(request_id="req-b", stream=False, background=False),
            _make_raw_request({"X-data-parallel-rank": "5"}),
        )
        out1, out2 = await asyncio.gather(r1, r2)
        assert len(out1) == 2
        assert len(out2) == 2

    asyncio.run(_run())
    assert dict(engine.calls) == {
        "req-a_0": 1,
        "req-a_1": 1,
        "req-b_0": 5,
        "req-b_1": 5,
    }


def test_real_openai_serving_responses_patched_and_idempotent(
    patched_responses_serving,
):
    assert (
        getattr(OpenAIServingResponses._create_responses, patch._PATCHED_ATTR, False)
        is True
    )
    assert (
        getattr(
            OpenAIServingResponses._generate_with_builtin_tools,
            patch._PATCHED_ATTR,
            False,
        )
        is True
    )
    wrapped_create = OpenAIServingResponses._create_responses
    wrapped_gen = OpenAIServingResponses._generate_with_builtin_tools
    patch._apply()
    assert OpenAIServingResponses._create_responses is wrapped_create
    assert OpenAIServingResponses._generate_with_builtin_tools is wrapped_gen


def test_real_openai_serving_responses_forwards_dp_rank(
    monkeypatch, patched_responses_serving
):
    engine = _FakeEngineClient()
    serving = object.__new__(OpenAIServingResponses)
    serving.engine_client = engine
    serving.enable_store = False
    serving.model_config = SimpleNamespace(max_model_len=4096)
    serving.tool_server = None
    serving.renderer = SimpleNamespace(get_tokenizer=lambda: None)
    serving.models = SimpleNamespace(model_name=lambda lora: "test-model")
    serving.default_sampling_params = {}
    serving.override_max_tokens = None
    serving.use_harmony = False
    serving.enable_auto_tools = False
    serving.chat_template = None
    serving.chat_template_content_format = "auto"
    serving.parser = None
    serving.max_model_len = 4096

    async def _noop_async(*args, **kwargs):
        return None

    async def _render(*args, **kwargs):
        return SimpleNamespace(messages=[], engine_input={"prompt_token_ids": [1, 2]})

    async def _full_gen(
        request,
        sampling_params,
        result_generator,
        context,
        model_name,
        tokenizer,
        request_metadata,
    ):
        return [item async for item in result_generator]

    monkeypatch.setattr(serving, "_check_model", _noop_async)
    monkeypatch.setattr(serving, "_validate_create_responses_input", lambda req: None)
    monkeypatch.setattr(serving, "_preflight", lambda: None)
    monkeypatch.setattr(serving, "_maybe_get_adapters", lambda req: None)
    monkeypatch.setattr(serving, "_render_resolved_response_inputs", _render)
    monkeypatch.setattr(serving, "_validate_generator_input", lambda inp: None)
    monkeypatch.setattr(serving, "_extract_prompt_len", lambda inp: 2)
    monkeypatch.setattr(serving, "_get_trace_headers", _noop_async)
    monkeypatch.setattr(serving, "_get_session_id", lambda req, raw: None)
    monkeypatch.setattr(serving, "_effective_chat_template_kwargs", lambda req: {})
    monkeypatch.setattr(serving, "_make_response_parser", lambda *a: None)
    monkeypatch.setattr(serving, "_log_inputs", lambda *a, **kw: None)
    monkeypatch.setattr(serving, "_get_priority", lambda req, raw: 0)
    monkeypatch.setattr(serving, "responses_full_generator", _full_gen)

    req = SimpleNamespace(
        request_id="real-resp-1",
        store=False,
        previous_response_id=None,
        tools=[],
        max_output_tokens=16,
        truncation="disabled",
        background=False,
        stream=False,
        to_sampling_params=lambda max_tok, default: SimpleNamespace(
            structured_outputs=None
        ),
    )
    contexts = asyncio.run(
        serving._create_responses(req, _make_raw_request({"X-data-parallel-rank": "4"}))
    )
    assert len(contexts) == 1
    assert engine.calls == [("real-resp-1_0", 4)]


def test_skips_when_upstream_already_accepts_dp_rank(monkeypatch):
    class _UpstreamFixed:
        @staticmethod
        def _get_data_parallel_rank(raw_request):
            return None

        async def _create_responses(self, request, raw_request=None):
            return None

        async def _generate_with_builtin_tools(
            self,
            request_id: str,
            engine_input,
            sampling_params,
            context,
            data_parallel_rank: int | None = None,
        ):
            yield data_parallel_rank

    monkeypatch.setattr(
        "vllm.entrypoints.openai.responses.serving.OpenAIServingResponses",
        _UpstreamFixed,
    )
    orig_create = _UpstreamFixed._create_responses
    patch._apply()
    assert _UpstreamFixed._create_responses is orig_create


def test_validate_target_rejects_missing_raw_request_or_helper():
    class _MissingRawRequest:
        @staticmethod
        def _get_data_parallel_rank(raw_request):
            return None

        async def _create_responses(self, request):
            return None

        async def _generate_with_builtin_tools(self):
            yield None

    class _MissingHelper:
        async def _create_responses(self, request, raw_request=None):
            return None

        async def _generate_with_builtin_tools(self):
            yield None

    with pytest.raises(SignatureMismatchError):
        patch._validate_target(_MissingRawRequest)

    with pytest.raises(SignatureMismatchError):
        patch._validate_target(_MissingHelper)
