# SPDX-License-Identifier: Apache-2.0
"""Append offload keys and their token positions in batches on long prompts."""

import inspect

from vllm.distributed.kv_transfer.kv_connector.v1.offloading import scheduler as stock
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import ReqContext
from vllm.v1.kv_offload.cpu import manager as cpu_manager

from vllm_iluvatar.ilu_patch import general_patch as p

logger = init_logger(__name__)
_make_key = stock.make_offload_key
_set_position = ReqContext.set_offload_key_position
_get_offload_group_idx = cpu_manager.get_offload_group_idx


def _install_bulk_cache_access(manager) -> None:
    """Batch group-index decoding and seen-key updates on CPUOffloadingManager."""
    if type(manager) is not cpu_manager.CPUOffloadingManager or (
        "_record_request_cache_access" in vars(manager)
    ):
        return
    method = cpu_manager.CPUOffloadingManager._record_request_cache_access
    expected = "41e5a62fb9fcea4907a720927370fe6b5e2e482ac14c2e22b4283bba44f56b82"
    try:
        supported = (
            not hasattr(method, "__wrapped__")
            and p.source_sha(inspect.getsource(method)) == expected
        )
    except (OSError, TypeError):
        supported = False
    if not supported:
        logger.warning_once(
            "Using stock CPUOffloadingManager._record_request_cache_access "
            "for this vLLM revision"
        )
        return

    def _record_request_cache_access(
        keys,
        req_context,
        inserted_keys=(),
        reused_keys=(),
    ) -> None:
        state = manager._get_request_cache_access(req_context)
        seen = state.seen_keys
        # Superset testing can consume a generator. Materialize single-pass
        # inputs once while reusing the containers supplied by the scheduler.
        offered = (
            keys
            if isinstance(keys, (list, tuple, dict, set, frozenset))
            else tuple(keys)
        )
        if offered and (not seen or not seen.issuperset(offered)):
            assert not state.finished, (
                "New cache keys observed after request finalization"
            )
            fresh = (
                dict.fromkeys(key for key in offered if key not in seen)
                if seen
                else dict.fromkeys(offered)
            )
            batches = {}
            by_suffix = {}
            for key in fresh:
                suffix = key[-4:]
                batch = by_suffix.get(suffix)
                if batch is None:
                    group = _get_offload_group_idx(key)
                    batch = batches.setdefault(group, [])
                    by_suffix[suffix] = batch
                batch.append(key)
            for group, batch in batches.items():
                state.key_groups.setdefault(group, []).extend(batch)
            seen.update(fresh)
        state.inserted_keys.update(inserted_keys)
        # Re-reading a chunk inserted by this request is an internal transfer
        # (for example, a tiering cascade), not a second cache access.
        state.reused_keys.update(
            key for key in reused_keys if key not in state.inserted_keys
        )

    # [ILU override] CPUOffloadingManager._record_request_cache_access on vLLM 0.31.
    manager._record_request_cache_access = _record_request_cache_access


class BulkRequestOffloadState(stock.RequestOffloadState):
    __slots__ = ()

    def update_offload_keys(self) -> None:
        hashes = self.req.block_hashes
        context = self.req_context
        if (
            type(hashes) is not list
            or type(context) is not ReqContext
            or stock.make_offload_key is not _make_key
            or ReqContext.set_offload_key_position is not _set_position
            or "set_offload_key_position" in vars(context)
        ):
            return super().update_offload_keys()

        for config, group in zip(self.config.kv_group_configs, self.group_states):
            count = len(group.offload_keys)
            stride = config.hashes_per_chunk
            first = (count + 1) * stride - 1
            if first >= len(hashes):
                continue
            group_suffix = _make_key(b"", config.group_idx)
            keys = [digest + group_suffix for digest in hashes[first::stride]]
            size = config.tokens_per_chunk
            ends = range((count + 1) * size, (count + len(keys) + 1) * size, size)
            group.offload_keys.extend(keys)
            context._offload_key_positions.update(zip(keys, ends))


def install_bulk_keys(offload):
    """Use the specialized request state on this connector scheduler instance."""
    if type(
        offload
    ) is not stock.OffloadingConnectorScheduler or "on_new_request" in vars(offload):
        return
    for method, expected in (
        (
            stock.OffloadingConnectorScheduler.on_new_request,
            "913a2de2c3ec66252d62ed0608fb7d256a10e3d533a1b604e8e00a661337ad41",
        ),
        (
            stock.RequestOffloadState.update_offload_keys,
            "82e112884b8d48ea0bbed2990f851af554291f0b5dcd18a50043c4414e02db6d",
        ),
        (
            stock.make_offload_key,
            "e16877fb62cec6132f8fc5e3f86ea899c595164fae1a9ec9d7e3516035cfad52",
        ),
        (
            ReqContext.set_offload_key_position,
            "73b4b29f1a824c8376ff447d29e562c5f8f89338094cb93c52c400a2a50d5b09",
        ),
    ):
        try:
            # getsource unwraps decorators. A wrapped implementation can
            # have additional observable key or lifecycle semantics.
            supported = (
                not hasattr(method, "__wrapped__")
                and p.source_sha(inspect.getsource(method)) == expected
            )
        except (OSError, TypeError):
            supported = False
        if not supported:
            logger.warning_once(
                "Using stock Offload key updates for this vLLM revision"
            )
            return

    def on_new_request(request):
        context = stock._create_req_context(request)
        offloading_context = offload.manager.on_new_request(context)
        offload._req_status[request.request_id] = BulkRequestOffloadState(
            config=offload.config,
            req=request,
            req_context=context,
            offloading_context=offloading_context,
        )

    # [ILU override] OffloadingConnectorScheduler.on_new_request on vLLM 0.31.
    offload.on_new_request = on_new_request
    _install_bulk_cache_access(offload.manager)
