# SPDX-License-Identifier: Apache-2.0
"""Preserve X-data-parallel-rank on OpenAI /v1/responses requests.

Target   : vllm.entrypoints.openai.responses.serving.OpenAIServingResponses
Baseline : v0.31.0
Why      : In v0.31.0, ``OpenAIServingChat`` and ``OpenAIServingCompletion``
           extract ``X-data-parallel-rank`` via ``_get_data_parallel_rank`` and
           forward ``data_parallel_rank`` to ``engine_client.generate()``,
           whereas ``OpenAIServingResponses`` omits it. Under DP + PD
           disaggregation with a router, ``data_parallel_rank=None`` lets
           ``DPLBAsyncMPClient`` re-pick a different DP rank, causing KV
           transfer mismatches and request timeouts.
How      : Validate upstream signatures on ``_create_responses`` and
           ``_generate_with_builtin_tools``. If ``_generate_with_builtin_tools``
           already accepts ``data_parallel_rank`` (upstream backport applied),
           skip patching. Otherwise:
           1) Extract ``self._get_data_parallel_rank(raw_request)`` on entry to
              ``_create_responses`` into a task-local pending ContextVar.
           2) Capture that pending rank when ``_generate_with_builtin_tools``
              constructs its async generator, and bind an active ContextVar
              around every ``__anext__`` / ``aclose`` step so streaming,
              background, and multi-turn builtin-tool loops stay isolated per
              request even across concurrent tasks.
           3) Idempotently wrap ``self.engine_client.generate`` to inject the
              active ``data_parallel_rank`` when unset.
"""

from __future__ import annotations

import inspect
from contextvars import ContextVar
from functools import wraps
from typing import Any

from vllm_iluvatar.ilu_patch import general_patch as p
from vllm_iluvatar.ilu_util.signature import SignatureMismatchError

_PATCHED_ATTR = "_ilu_responses_dp_rank_patched"
_UNSET: Any = object()
_PENDING_DP_RANK: ContextVar[Any] = ContextVar(
    "ilu_responses_pending_dp_rank", default=_UNSET
)
_ACTIVE_DP_RANK: ContextVar[int | None] = ContextVar(
    "ilu_responses_active_dp_rank", default=None
)


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="preserve X-data-parallel-rank in OpenAIServingResponses",
    )


def _validate_target(cls: type) -> tuple[inspect.Signature, inspect.Signature]:
    create_origin = getattr(cls, "_create_responses", None)
    gen_origin = getattr(cls, "_generate_with_builtin_tools", None)
    if not callable(create_origin) or not callable(gen_origin):
        raise SignatureMismatchError(
            "ILU patch_responses_dp_rank validation failed: "
            f"{cls.__name__} is missing _create_responses or "
            "_generate_with_builtin_tools."
        )

    create_sig = inspect.signature(create_origin)
    gen_sig = inspect.signature(gen_origin)
    if p._enabled(p.ENV_CHECK_SIGNATURE):
        if "raw_request" not in create_sig.parameters:
            raise SignatureMismatchError(
                "ILU patch_responses_dp_rank signature validation failed: "
                f"{cls.__name__}._create_responses is missing 'raw_request'; "
                f"live signature is {create_sig}."
            )
        if not callable(getattr(cls, "_get_data_parallel_rank", None)):
            raise SignatureMismatchError(
                "ILU patch_responses_dp_rank validation failed: "
                f"{cls.__name__}._get_data_parallel_rank is missing or not callable."
            )
    return create_sig, gen_sig


def _ensure_engine_client_generate_patched(engine_client: Any) -> None:
    if engine_client is None:
        return
    gen_fn = getattr(engine_client, "generate", None)
    if not callable(gen_fn) or getattr(gen_fn, _PATCHED_ATTR, False) is True:
        return

    @wraps(gen_fn)
    def _ilu_generate(*args, **kwargs):
        if kwargs.get("data_parallel_rank") is None:
            active_rank = _ACTIVE_DP_RANK.get()
            if active_rank is not None:
                kwargs["data_parallel_rank"] = active_rank
        return gen_fn(*args, **kwargs)

    setattr(_ilu_generate, _PATCHED_ATTR, True)
    engine_client.generate = _ilu_generate


def _wrap_builtin_tools_generator(inner_gen: Any, dp_rank: int | None):
    async def _scoped_gen():
        try:
            while True:
                token = _ACTIVE_DP_RANK.set(dp_rank)
                try:
                    item = await inner_gen.__anext__()
                finally:
                    _ACTIVE_DP_RANK.reset(token)
                yield item
        except StopAsyncIteration:
            return
        finally:
            token = _ACTIVE_DP_RANK.set(dp_rank)
            try:
                await inner_gen.aclose()
            finally:
                _ACTIVE_DP_RANK.reset(token)

    return _scoped_gen()


def _apply() -> None:
    from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses

    create_origin = getattr(OpenAIServingResponses, "_create_responses", None)
    gen_origin = getattr(OpenAIServingResponses, "_generate_with_builtin_tools", None)
    if (
        getattr(create_origin, _PATCHED_ATTR, False) is True
        and getattr(gen_origin, _PATCHED_ATTR, False) is True
    ):
        return

    create_sig, gen_sig = _validate_target(OpenAIServingResponses)
    if "data_parallel_rank" in gen_sig.parameters:
        return

    @wraps(create_origin)
    async def _ilu_create_responses(self, *args, **kwargs):
        bound = create_sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        raw_request = bound.arguments.get("raw_request")
        dp_rank = self._get_data_parallel_rank(raw_request)
        token = _PENDING_DP_RANK.set(dp_rank)
        try:
            return await create_origin(self, *args, **kwargs)
        finally:
            _PENDING_DP_RANK.reset(token)

    @wraps(gen_origin)
    def _ilu_generate_with_builtin_tools(self, *args, **kwargs):
        dp_rank = _PENDING_DP_RANK.get()
        inner_gen = gen_origin(self, *args, **kwargs)
        if dp_rank is _UNSET:
            return inner_gen
        _ensure_engine_client_generate_patched(getattr(self, "engine_client", None))
        return _wrap_builtin_tools_generator(inner_gen, dp_rank)

    setattr(_ilu_create_responses, _PATCHED_ATTR, True)
    setattr(_ilu_generate_with_builtin_tools, _PATCHED_ATTR, True)
    OpenAIServingResponses._create_responses = _ilu_create_responses
    OpenAIServingResponses._generate_with_builtin_tools = (
        _ilu_generate_with_builtin_tools
    )
