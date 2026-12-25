# SPDX-License-Identifier: Apache-2.0
"""Single global registration entry for ``vllm.v1.worker.gpu.pp_utils.PPHandler``.

Corresponds to:
    vllm/v1/worker/gpu/pp_utils.py

Target   : vllm.v1.worker.gpu.pp_utils.PPHandler.{__init__, receive,
           get_prev_sampled_outputs, broadcast, broadcast_drafts}
Baseline : v0.31.0 (341bf7d4 / db9527a468)
Why      : Two independent Iluvatar PP policies touch ``PPHandler``:
           1. ``VLLM_ILU_ENABLE_V2_PP_TOKEN_P2P`` (default on ivcore11/MR,
              opt-in elsewhere): replaces ``broadcast_group`` token broadcasts
              with ixfd send/recv and scopes ``IXCCL_PRIM_P2P_LEVEL=1`` to V2
              ``PP>1`` worker initialization so IXCCL 2.28+ takes its
              copy-engine ``ixcclLaunchCeP2p`` path instead of leaving a
              resident ``ixcclDevKernel_Broadcast_RING_LL`` /
              ``ixcclDevKernel_SendRecv`` pinned in MR's 256-slot event table
              (SWDRV-5168).
           2. ``VLLM_ILU_PP_DECODE_MICROBATCH=0`` (opt-in): coalesces async V2
              PP decode into ``ring_depth = 1`` and orders ``main_stream``
              after ``broadcast_stream`` on the last rank (paired with
              ``decode_stagger = 1`` in ``patch_pp_decode_microbatch`` and
              ``max_concurrent_batches = 2`` in ``patch_pp_queue``).
How      : Install both policies through one global registration entry in a
           fixed deterministic order (token-P2P transport inner,
           single-microbatch stream ordering outer) after checking community
           fingerprints once.
Layout   : this file only wires ``PPHandler``; strategy implementations live in
           ``vllm_iluvatar/v1/worker/gpu/pp_utils.py``.
Scope    : Iluvatar V2 pipeline-parallel workers (``PPHandler`` is only
           instantiated when ``pp_size > 1`` in V2 ``GPUModelRunner``).
Enable   : ``VLLM_ILU_ENABLE_V2_PP_TOKEN_P2P`` defaults on ivcore11 (set ``=0``
           to disable), opt-in on other architectures;
           ``VLLM_ILU_PP_DECODE_MICROBATCH=0`` is opt-in.
Remove   : token P2P on CQ silicon (dynamic event table); single-microbatch
           when upstream exposes a platform-agnostic decode-microbatch toggle.
"""

from __future__ import annotations

import inspect
import types
from functools import update_wrapper
from typing import Any

from vllm.logger import init_logger

from vllm_iluvatar.ilu_patch import general_patch as p

logger = init_logger(__name__)

# vLLM 341bf7d4; normalized source SHA256.
PPHANDLER_INIT_SHA = "37b6e0d3c3af50e01f69a39ef4483008a6f1555753e5bd130dd061df165c10aa"
PPHANDLER_GET_PREV_SHA = (
    "47ab30382172ebded0b0baf6d5feadface82bcea479557a8bdcc509a6ec37275"
)
PPHANDLER_BROADCAST_SHA = (
    "d8d5e43cd6d22eea6a629537e0780d22af537b6caadecb8cb85ce404e27448cd"
)
PPHANDLER_BROADCAST_DRAFTS_SHA = (
    "e2cb75dabc5f87212ab1147549c8906e510354804245538dc0152ea45f93cda1"
)

RECEIVE_BASELINE = r'''
    def receive(self, input_batch: InputBatch) -> bool:
        """Returns True iff sampled tokens need to be gathered from *all*
        requests in the batch."""
        assert not self.is_last_rank
        need_sampled_mask = compute_need_sampled_mask(input_batch)
        if need_sampled_mask is None:
            # Leave this step's reserved slot as None.
            return False

        # Snapshot the per-slot generation counter so a later free of any of
        # these RequestStates request indices is detectable at consume time.
        gen_at_receive_np = self.req_idx_gen_np[input_batch.idx_mapping_np]

        num_reqs = input_batch.num_reqs
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            sampled_tokens = torch.empty(
                num_reqs, self.max_sample_len, dtype=torch.int64, device=self.device
            )
            combined = torch.empty(2, num_reqs, dtype=torch.int32, device=self.device)
            torch.distributed.broadcast(
                sampled_tokens, src=self.last_rank, group=self.broadcast_group
            )
            torch.distributed.broadcast(
                combined, src=self.last_rank, group=self.broadcast_group
            )
            draft_tokens = None
            if self.num_speculative_steps > 0:
                draft_tokens = torch.empty(
                    num_reqs,
                    self.num_speculative_steps,
                    dtype=torch.int64,
                    device=self.device,
                )
                torch.distributed.broadcast(
                    draft_tokens, src=self.last_rank, group=self.broadcast_group
                )
            event = self.broadcast_stream.record_event()
            num_sampled, num_rejected = combined.unbind(dim=0)
            # Must record_stream since these were allocated on broadcast stream but
            # later used on the main stream.
            sampled_tokens.record_stream(self.main_stream)
            combined.record_stream(self.main_stream)
            if draft_tokens is not None:
                draft_tokens.record_stream(self.main_stream)
        self.queue[-1] = PendingRecv(
            event,
            sampled_tokens,
            num_sampled,
            num_rejected,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            need_sampled_mask,
            gen_at_receive_np,
            draft_tokens,
        )
        return bool(need_sampled_mask.all())
'''

BROADCAST_BASELINE = r"""
    def broadcast(
        self,
        sampled_token_ids: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        input_batch: InputBatch,
    ) -> None:
        assert self.is_last_rank
        if compute_need_sampled_mask(input_batch) is None:
            # No request needs sampled outputs for a subsequent decode step.
            return

        assert sampled_token_ids.dtype == torch.int64

        if current_platform.is_xpu():
            self.main_stream.synchronize()

        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            send_tokens = torch.nn.functional.pad(
                sampled_token_ids,
                (0, self.max_sample_len - sampled_token_ids.shape[-1]),
            )
            torch.distributed.broadcast(
                send_tokens.contiguous(),
                src=self.last_rank,
                group=self.broadcast_group,
            )
            combined = torch.stack((num_sampled, num_rejected), dim=0)
            torch.distributed.broadcast(
                combined, src=self.last_rank, group=self.broadcast_group
            )
            for tensor in (sampled_token_ids, num_sampled, num_rejected):
                tensor.record_stream(self.broadcast_stream)
"""

BROADCAST_DRAFTS_BASELINE = r'''
    def broadcast_drafts(
        self, draft_tokens: torch.Tensor, input_batch: InputBatch
    ) -> None:
        """Broadcast draft proposals so non-last ranks can embed real token ids."""
        assert self.is_last_rank
        if compute_need_sampled_mask(input_batch) is None:
            return
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            send = draft_tokens[input_batch.idx_mapping].contiguous()
            # Must record the idx_mapping tensor since it was allocated
            # on the main stream.
            input_batch.idx_mapping.record_stream(self.broadcast_stream)
            torch.distributed.broadcast(
                send, src=self.last_rank, group=self.broadcast_group
            )
'''


def register() -> None:
    """Register the unified V2 ``PPHandler`` patch once per process."""
    p.register_once(
        __name__,
        _apply,
        detail="V2 PPHandler transport and single-microbatch policies",
    )


def _token_p2p_enabled() -> bool:
    from vllm_iluvatar import envs as ilu_envs

    return bool(ilu_envs.VLLM_ILU_ENABLE_V2_PP_TOKEN_P2P)


def _single_microbatch_enabled() -> bool:
    from vllm_iluvatar import envs as ilu_envs

    return not bool(ilu_envs.VLLM_ILU_PP_DECODE_MICROBATCH)


def _apply() -> None:
    token_p2p = _token_p2p_enabled()
    single_mb = _single_microbatch_enabled()
    if not token_p2p and not single_mb:
        return

    from vllm.v1.worker.gpu import pp_utils as pp_utils_mod

    import vllm_iluvatar.v1.worker.gpu.pp_utils as pp_impl

    handler_cls = pp_utils_mod.PPHandler
    if getattr(handler_cls.__init__, "_ilu_pp_handler_patched", False):
        return

    orig = {
        name: getattr(handler_cls, name)
        for name in (
            "__init__",
            "receive",
            "get_prev_sampled_outputs",
            "broadcast",
            "broadcast_drafts",
        )
    }

    if token_p2p:
        for symbol, name, baseline in (
            ("PPHandler.receive", "receive", RECEIVE_BASELINE),
            ("PPHandler.broadcast", "broadcast", BROADCAST_BASELINE),
            (
                "PPHandler.broadcast_drafts",
                "broadcast_drafts",
                BROADCAST_DRAFTS_BASELINE,
            ),
        ):
            p.check_fingerprint(
                symbol,
                inspect.getsource(orig[name]),
                baseline,
                resync_hint=(
                    "Re-sync vllm_iluvatar/v1/worker/gpu/pp_utils.py and the "
                    f"baseline for {symbol} in patch_pp_utils.py to the "
                    "current community source."
                ),
            )

    if single_mb:
        for name, expected_sha in (
            ("__init__", PPHANDLER_INIT_SHA),
            ("get_prev_sampled_outputs", PPHANDLER_GET_PREV_SHA),
            ("broadcast", PPHANDLER_BROADCAST_SHA),
            ("broadcast_drafts", PPHANDLER_BROADCAST_DRAFTS_SHA),
        ):
            p.check_fingerprint(
                f"PPHandler.{name}",
                inspect.getsource(orig[name]),
                expected_sha,
                baseline_is_hash=True,
                resync_hint=f"Review PPHandler.{name} before updating source hash.",
            )

    # Compose enabled policies in one fixed order: token-P2P transport inner,
    # single-microbatch ring_depth=1 and stream ordering outer.
    new_methods: dict[str, Any] = {}
    if token_p2p:
        new_methods["__init__"] = pp_impl.make_pphandler_init(orig["__init__"])
        for name, factory in (
            ("receive", pp_impl.make_receive),
            ("broadcast", pp_impl.make_broadcast),
            ("broadcast_drafts", pp_impl.make_broadcast_drafts),
        ):
            override = factory(pp_utils_mod)
            update_wrapper(override, orig[name])
            new_methods[name] = override

    if single_mb:
        for name, factory in (
            ("__init__", pp_impl.make_pphandler_single_microbatch_init),
            (
                "get_prev_sampled_outputs",
                pp_impl.make_pphandler_single_microbatch_get_prev,
            ),
            ("broadcast", pp_impl.make_pphandler_single_microbatch_broadcast),
            (
                "broadcast_drafts",
                pp_impl.make_pphandler_single_microbatch_broadcast_drafts,
            ),
        ):
            base = new_methods.get(name, orig[name])
            new_methods[name] = factory(base)

    p.check_signatures(
        handler_cls,
        types.SimpleNamespace(**new_methods),
        sorted(new_methods),
        strict=True,
    )
    new_methods["__init__"]._ilu_pp_handler_patched = True  # type: ignore[attr-defined]
    # [ILU override] Install unified PPHandler token-P2P and/or single-microbatch policy.
    for name, fn in new_methods.items():
        setattr(handler_cls, name, fn)

    if single_mb:
        logger.info(
            "ILU: enabled PPHandler single-microbatch coalesced decode "
            "(ring_depth=1, ordered pp/broadcast streams)."
        )
