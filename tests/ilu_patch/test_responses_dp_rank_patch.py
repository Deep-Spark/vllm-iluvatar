# SPDX-License-Identifier: Apache-2.0
"""Tests for OpenAIServingResponses X-data-parallel-rank forwarding patch."""

from __future__ import annotations

import asyncio
import types
from typing import Any

import pytest
from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses

from vllm_iluvatar.ilu_patch.general_patches import patch_responses_dp_rank


class _FakeRawRequest:
    def __init__(self, headers: dict[str, str] | None = None) -> None:
        self.headers = headers or {}


class _FakeEngineClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.extra_attr = "delegated"

    async def generate(
        self,
        prompt: Any,
        sampling_params: Any,
        request_id: str,
        *,
        data_parallel_rank: int | None = None,
        **kwargs: Any,
    ):
        self.calls.append(
            {
                "request_id": request_id,
                "data_parallel_rank": data_parallel_rank,
                "kwargs": kwargs,
            }
        )
        yield f"out:{request_id}:dp={data_parallel_rank}"


def _make_fake_serving_cls():
    class FakeServing:
        def __init__(self, engine_client: Any) -> None:
            self.engine_client = engine_client

        @staticmethod
        def _get_data_parallel_rank(raw_request: Any) -> int | None:
            if raw_request is None:
                return None
            val = raw_request.headers.get("X-data-parallel-rank")
            if val is None:
                return None
            try:
                return int(val)
            except ValueError:
                return None

        async def _generate_with_builtin_tools(
            self,
            request_id: str,
            turns: int = 1,
            explicit_dp_rank: int | None = None,
        ):
            for turn in range(turns):
                extra = (
                    {"data_parallel_rank": explicit_dp_rank}
                    if explicit_dp_rank is not None
                    else {}
                )
                gen = self.engine_client.generate(
                    "prompt", None, f"{request_id}_{turn}", **extra
                )
                async for item in gen:
                    yield item

        async def _create_responses(
            self,
            request: Any,
            raw_request: Any = None,
        ):
            gen = self._generate_with_builtin_tools(
                request["request_id"],
                turns=request.get("turns", 1),
                explicit_dp_rank=request.get("explicit_dp_rank"),
            )
            if request.get("stream"):
                return gen
            if request.get("background"):

                async def _bg():
                    return [item async for item in gen]

                return asyncio.create_task(_bg())
            return [item async for item in gen]

    module = types.SimpleNamespace(OpenAIServingResponses=FakeServing)
    patch_responses_dp_rank._patch_module(module)
    return FakeServing


def test_non_stream_and_zero_dp_rank():
    cls = _make_fake_serving_cls()
    engine = _FakeEngineClient()
    serving = cls(engine)
    assert serving.engine_client.extra_attr == "delegated"

    async def run():
        res0 = await serving._create_responses(
            {"request_id": "req0", "turns": 2},
            raw_request=_FakeRawRequest({"X-data-parallel-rank": "0"}),
        )
        res7 = await serving._create_responses(
            {"request_id": "req7"},
            raw_request=_FakeRawRequest({"X-data-parallel-rank": "7"}),
        )
        res_none = await serving._create_responses(
            {"request_id": "req_none"},
            raw_request=_FakeRawRequest(),
        )
        return res0, res7, res_none

    res0, res7, res_none = asyncio.run(run())
    assert res0 == ["out:req0_0:dp=0", "out:req0_1:dp=0"]
    assert res7 == ["out:req7_0:dp=7"]
    assert res_none == ["out:req_none_0:dp=None"]
    assert [c["data_parallel_rank"] for c in engine.calls] == [0, 0, 7, None]


def test_stream_and_background_retain_dp_rank_after_create_returns():
    cls = _make_fake_serving_cls()
    engine = _FakeEngineClient()
    serving = cls(engine)

    async def run():
        # _create_responses returns before the stream generator is iterated.
        stream_a = await serving._create_responses(
            {"request_id": "stream_a", "stream": True, "turns": 2},
            raw_request=_FakeRawRequest({"X-data-parallel-rank": "3"}),
        )
        stream_b = await serving._create_responses(
            {"request_id": "stream_b", "stream": True, "turns": 2},
            raw_request=_FakeRawRequest({"X-data-parallel-rank": "11"}),
        )
        bg_task = await serving._create_responses(
            {"request_id": "bg_c", "background": True},
            raw_request=_FakeRawRequest({"X-data-parallel-rank": "15"}),
        )

        # Interleave stepping two streams in the same task to verify no leakage.
        a0 = await stream_a.__anext__()
        b0 = await stream_b.__anext__()
        a1 = await stream_a.__anext__()
        b1 = await stream_b.__anext__()
        await stream_a.aclose()
        await stream_b.aclose()
        bg_res = await bg_task
        return (a0, a1), (b0, b1), bg_res

    a_out, b_out, bg_out = asyncio.run(run())
    assert a_out == ("out:stream_a_0:dp=3", "out:stream_a_1:dp=3")
    assert b_out == ("out:stream_b_0:dp=11", "out:stream_b_1:dp=11")
    assert bg_out == ["out:bg_c_0:dp=15"]


def test_explicit_data_parallel_rank_is_not_overridden():
    cls = _make_fake_serving_cls()
    engine = _FakeEngineClient()
    serving = cls(engine)

    async def run():
        return await serving._create_responses(
            {"request_id": "explicit", "explicit_dp_rank": 9},
            raw_request=_FakeRawRequest({"X-data-parallel-rank": "2"}),
        )

    out = asyncio.run(run())
    assert out == ["out:explicit_0:dp=9"]


def test_real_class_patch_is_idempotent():
    patch_responses_dp_rank._apply()
    init_fn = OpenAIServingResponses.__init__
    create_fn = OpenAIServingResponses._create_responses
    gen_fn = OpenAIServingResponses._generate_with_builtin_tools

    patch_responses_dp_rank._apply()
    assert OpenAIServingResponses.__init__ is init_fn
    assert OpenAIServingResponses._create_responses is create_fn
    assert OpenAIServingResponses._generate_with_builtin_tools is gen_fn


def test_signature_drift_fails_fast():
    class Drifted:
        def __init__(self, engine_client):
            self.engine_client = engine_client

        @staticmethod
        def _get_data_parallel_rank(raw_request):
            return None

        async def _generate_with_builtin_tools(self):
            yield None

        async def _create_responses(self, request):
            return None

    module = types.SimpleNamespace(OpenAIServingResponses=Drifted)
    with pytest.raises(RuntimeError, match="re-sync"):
        patch_responses_dp_rank._patch_module(module)
