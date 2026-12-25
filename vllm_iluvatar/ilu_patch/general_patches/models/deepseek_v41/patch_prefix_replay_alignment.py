# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 remote-prefix replay policy for an individual scheduler."""

from types import MethodType
from typing import Any

from ...scheduler import ScheduleTransform, SourceEdit


def configure_prefix_replay_alignment(scheduler: Any) -> None:
    if getattr(scheduler, "prefix_replay_tokens", 0) != 128:
        return
    if scheduler.connector is None:
        return
    # Match NIXL's text and composite model detection.
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.dsv41 import (
        is_dsv41_config,
    )

    if is_dsv41_config(scheduler.vllm_config):
        scheduler._ilu_prefix_replay_alignment = MethodType(
            _align_remote_hit, scheduler
        )


def _align_remote_hit(
    scheduler: Any,
    request: Any,
    ext_tokens: int,
    load_kv_async: bool,
    block_aligned_local: int,
) -> tuple[int, bool]:
    """Keep complete CR2 remote hits on even boundaries, else round to blocks."""
    alignment = scheduler.block_size
    params = request.kv_transfer_params or {}
    connector = scheduler.connector
    # MultiConnector records the winning loader before replay alignment. A
    # write-only Store child must not change the current Push transfer.
    chosen = getattr(connector, "_requests_to_connector", {}).get(
        getattr(request, "request_id", None)
    )
    children = getattr(connector, "sub_connectors", ())
    if (
        isinstance(chosen, int)
        and 0 <= chosen < len(children)
        and len(children) > 1
        and all(
            getattr(child, "_decode_writer", False) is True
            for i, child in enumerate(children)
            if i != chosen
        )
    ):
        connector = children[chosen]
    if (
        load_kv_async
        and getattr(connector, "prefix_replay_alignment", None) == 2
        and block_aligned_local % 2 == 0
        and params.get("do_remote_prefill")
        and (params.get("transfer_id") or params.get("remote_request_id"))
        and block_aligned_local + ext_tokens == request.num_prompt_tokens
    ):
        alignment = 2
    ext_tokens -= ext_tokens % alignment
    return ext_tokens, load_kv_async and ext_tokens > 0


# Dedented ``Scheduler.schedule`` body (``textwrap.dedent`` drops the class indent).
_REPLAY_OLD_BLOCK = """\
                    if self.prefix_replay_tokens:
                        # SWA bounded replay recomputes the hit's last
                        # window, from the block holding its first
                        # token; the sliding-window groups retire
                        # whole blocks below the window of the hit's
                        # next token. Hits end on a block boundary, or
                        # a hit ending one token short of one would
                        # retire the block the replay starts in.
                        ext_tokens -= ext_tokens % self.block_size
                        load_kv_async = load_kv_async and ext_tokens > 0
"""

_REPLAY_HELPER = "_ilu_align_prefix_replay_ext_tokens"
_REPLAY_NEW_CALL = f"""\
                    ext_tokens, load_kv_async = {_REPLAY_HELPER}(
                        self,
                        request,
                        ext_tokens,
                        load_kv_async,
                        block_aligned_local,
                    )
"""


def align_prefix_replay_ext_tokens(
    scheduler: Any,
    request: Any,
    ext_tokens: int,
    load_kv_async: bool,
    block_aligned_local: int,
) -> tuple[int, bool]:
    """Use the instance policy if installed, otherwise preserve block rounding."""
    if not scheduler.prefix_replay_tokens:
        return ext_tokens, load_kv_async

    align = getattr(scheduler, "_ilu_prefix_replay_alignment", None)
    if align is not None:
        return align(request, ext_tokens, load_kv_async, block_aligned_local)
    ext_tokens -= ext_tokens % scheduler.block_size
    return ext_tokens, load_kv_async and ext_tokens > 0


def _plan(source: str) -> tuple[SourceEdit, ...]:
    """Replace block-only prefix replay rounding in dedented schedule source."""
    if _REPLAY_HELPER in source:
        return ()
    if _REPLAY_OLD_BLOCK in source:
        return (SourceEdit.replace_once(source, _REPLAY_OLD_BLOCK, _REPLAY_NEW_CALL),)
    if "if self.prefix_replay_tokens:" in source:
        raise RuntimeError(
            "Scheduler.schedule prefix-replay block no longer matches "
            "patch_prefix_replay_alignment.py; re-sync the patch"
        )
    return ()


def _check_prefix_replay_source(source: str) -> None:
    if source.count(_REPLAY_HELPER + "(") != 1 or _REPLAY_OLD_BLOCK in source:
        raise RuntimeError(
            "Scheduler.schedule requires exactly one prefix replay alignment call"
        )


SCHEDULE_TRANSFORM = ScheduleTransform(
    plan=_plan,
    validate=_check_prefix_replay_source,
    helper_name=_REPLAY_HELPER,
    helper=align_prefix_replay_ext_tokens,
)
