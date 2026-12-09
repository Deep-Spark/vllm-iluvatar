# SPDX-License-Identifier: Apache-2.0
"""Forward X-data-parallel-rank in OpenAIServingResponses.

Corresponds to: vllm/entrypoints/openai/responses/serving.py
Target   : OpenAIServingResponses.__init__,
           OpenAIServingResponses._create_responses,
           OpenAIServingResponses._generate_with_builtin_tools
Baseline : v0.30.1rc0 (6919d781a6)
Why      : Unlike OpenAIServingChat and OpenAIServingCompletion, community
           OpenAIServingResponses._create_responses does not extract
           ``data_parallel_rank`` via ``self._get_data_parallel_rank(raw_request)``
           or forward it into ``self.engine_client.generate(...)``. Under
           PD disaggregation with multi-DP Decode, the router pins a target
           Decode DP rank in Prefill's ``kv_transfer_params.remote_engine_id``
           and injects ``X-data-parallel-rank`` into the Decode HTTP request,
           but Decode ignores the header and routes via internal LB to a
           different DP rank, causing KV transfer deadlocks/timeouts on
           prompts >= 1 KV block and producer lease leaks on short prompts.
How      : Install a post-import hook for ``vllm.entrypoints.openai.responses.serving``
           that:
           1) captures ``self._get_data_parallel_rank(raw_request)`` in
              ``_create_responses`` via a ContextVar;
           2) captures that rank eagerly in a synchronous wrapper around
              ``_generate_with_builtin_tools`` (so ``stream=True`` and
              ``background=True`` generators retain it after ``_create_responses``
              returns) and sets an active ContextVar around each ``__anext__``
              step;
           3) wraps ``self.engine_client`` on ``OpenAIServingResponses``
              instances in a thin proxy that injects ``data_parallel_rank``
              into ``generate(...)`` only when not explicitly supplied.
Scope    : OpenAI Responses API (``/v1/responses``) on multi-DP deployments.
Remove   : when community vLLM forwards ``data_parallel_rank`` in
           ``OpenAIServingResponses._create_responses`` and
           ``_generate_with_builtin_tools``.
"""

from __future__ import annotations

import inspect
import sys
from contextvars import ContextVar
from functools import wraps
from typing import Any

from vllm_iluvatar.ilu_patch import general_patch as p

_PATCH_MARKER = "_ilu_responses_dp_rank_patched"
_TARGET_MODULE = "vllm.entrypoints.openai.responses.serving"

_REQ_DP_RANK: ContextVar[int | None] = ContextVar(
    "_ilu_responses_req_dp_rank", default=None
)
_ACTIVE_DP_RANK: ContextVar[int | None] = ContextVar(
    "_ilu_responses_active_dp_rank", default=None
)


class _ResponsesEngineClientProxy:
    """Per-instance proxy that injects data_parallel_rank into generate()."""

    __slots__ = ("_client",)

    def __init__(self, client: Any) -> None:
        self._client = client

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("data_parallel_rank") is None:
            dp_rank = _ACTIVE_DP_RANK.get()
            if dp_rank is not None:
                kwargs["data_parallel_rank"] = dp_rank
        return self._client.generate(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def _patch_module(module: Any) -> None:
    cls = getattr(module, "OpenAIServingResponses", None)
    if cls is None:
        raise RuntimeError(
            f"{_TARGET_MODULE}.OpenAIServingResponses is missing; "
            "re-sync patch_responses_dp_rank.py"
        )
    if getattr(cls, _PATCH_MARKER, False):
        return

    for attr in (
        "__init__",
        "_create_responses",
        "_generate_with_builtin_tools",
        "_get_data_parallel_rank",
    ):
        if not callable(getattr(cls, attr, None)):
            raise RuntimeError(
                f"OpenAIServingResponses.{attr} is missing; "
                "re-sync patch_responses_dp_rank.py"
            )

    create_sig = inspect.signature(cls._create_responses)
    if "raw_request" not in create_sig.parameters:
        raise RuntimeError(
            "OpenAIServingResponses._create_responses no longer takes "
            "'raw_request'; re-sync patch_responses_dp_rank.py"
        )

    orig_init = cls.__init__
    orig_create = cls._create_responses
    orig_gen_tools = cls._generate_with_builtin_tools

    @wraps(orig_init)
    def _ilu_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        if not isinstance(self.engine_client, _ResponsesEngineClientProxy):
            self.engine_client = _ResponsesEngineClientProxy(self.engine_client)

    @wraps(orig_create)
    async def _ilu_create_responses(self: Any, *args: Any, **kwargs: Any) -> Any:
        bound = create_sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        dp_rank = self._get_data_parallel_rank(bound.arguments.get("raw_request"))
        token = _REQ_DP_RANK.set(dp_rank)
        try:
            return await orig_create(self, *args, **kwargs)
        finally:
            _REQ_DP_RANK.reset(token)

    @wraps(orig_gen_tools)
    def _ilu_generate_with_builtin_tools(self: Any, *args: Any, **kwargs: Any) -> Any:
        dp_rank = _REQ_DP_RANK.get()
        orig_gen = orig_gen_tools(self, *args, **kwargs)
        if dp_rank is None:
            return orig_gen

        async def _step_with_dp_rank() -> Any:
            try:
                while True:
                    token = _ACTIVE_DP_RANK.set(dp_rank)
                    try:
                        item = await orig_gen.__anext__()
                    except StopAsyncIteration:
                        break
                    finally:
                        _ACTIVE_DP_RANK.reset(token)
                    yield item
            finally:
                aclose = getattr(orig_gen, "aclose", None)
                if aclose is not None:
                    await aclose()

        return _step_with_dp_rank()

    cls.__init__ = _ilu_init
    cls._create_responses = _ilu_create_responses
    cls._generate_with_builtin_tools = _ilu_generate_with_builtin_tools
    setattr(cls, _PATCH_MARKER, True)


def _apply() -> None:
    from vllm_iluvatar.ilu_patch import import_hook

    module = sys.modules.get(_TARGET_MODULE)
    if module is None:
        import_hook.register(_TARGET_MODULE, _patch_module)
    else:
        _patch_module(module)


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="forward X-data-parallel-rank header in OpenAIServingResponses",
    )
