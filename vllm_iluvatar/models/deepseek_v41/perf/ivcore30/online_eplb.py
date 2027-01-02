# SPDX-License-Identifier: Apache-2.0
"""CQ worker lifecycle for EP8/16 expert swaps and online replicas."""

from __future__ import annotations

import hashlib
import time
import weakref
from contextlib import contextmanager

import numpy as np
import torch
import torch.distributed as dist
from vllm.logger import init_logger

from vllm_iluvatar import envs as ilu_envs

from . import cq_online_eplb_eligible, cq_online_eplb_supported, settings

logger = init_logger(__name__)

SLOTS = 32
R_MAX = 8
DRAFT_SLOTS = 16
DRAFT_R_MAX = 8
_MAX_EPLB_SLOTS = 63
_MIN_REBAL_EP_TOKENS = 384
_MIN_DRAFT_EP_TOKENS = 320


def _eplb_extra_slots(world_size: int) -> int:
    """Return extra replica slots per GPU (default 8 on EP16, 4 on EP8)."""
    default = R_MAX if world_size >= 16 else 4
    extra = settings.VLLM_ILU_DSV41_EPLB_EXTRA_SLOTS
    if extra is None:
        extra = default
    perm_max = 384 // max(1, world_size)
    return max(1, min(extra, _MAX_EPLB_SLOTS - perm_max))


_N13_I32 = (9 * 5120 * 256) // 4
_NS13_I32 = 4608
_N2_I32 = (10 * 2304 * 256) // 4
_NS2_I32 = 5120
_STAGE_LEN = _N13_I32 + _NS13_I32 + _N2_I32 + _NS2_I32

_LAYERS: list[torch.nn.Module] = []
_DRAFT_LAYERS: list[torch.nn.Module] = []
_ACTIVE_SWAPS: weakref.WeakSet = weakref.WeakSet()
_INITIALIZED = False
_MY_RANK = 0
_DP_GROUP = None
_PERM_TARGET = 24
_SLOTS_TARGET = SLOTS
_PERM_DRAFT = 8
_SLOTS_DRAFT = DRAFT_SLOTS
_STAGE_I32: torch.Tensor | None = None
_REPLAY_STEP = 0
_EVAL_WINDOW_STEPS = 0
_DRAFT_WINDOW_STEPS = 0
_STEPS_SINCE_EVAL = 0
_REGIME_EP_TOKENS = 0
_LAST_PROBED_EP_TOKENS = 0
_LAST_PROBED_DRAFT_TOKENS = 0
_PENDING_SHIFT_DIR = 0
_PENDING_SHIFT_STREAK = 0
_REGIME_CONFIRM_DUE = 0
_LAST_DIST: np.ndarray | None = None
_DRAFT_LAST_DIST: np.ndarray | None = None
_LAST_EP_TOKENS = 0.0
_DRAFT_LAST_EP_TOKENS = 0.0
_CUR_PLANS: list[tuple[list[list[int]], list[list[int]]]] | None = None
_DRAFT_CUR_PLANS: list[tuple[list[list[int]], list[list[int]]]] | None = None
_REBALANCE_COUNT = 0
_DRAFT_REBALANCE_COUNT = 0


def CQWorkerState(vllm_config):
    """The platform requests this factory for every PERF worker, including PP."""
    from .prefill import producer_enabled

    if producer_enabled(vllm_config):
        return None
    from .policy import is_tg300_dp8_offload_producer

    if is_tg300_dp8_offload_producer(vllm_config):
        return None
    return _CQWorkerState(vllm_config)


def _ensure_ep_pynccl_comm() -> None:
    from vllm.distributed import get_ep_group

    try:
        ep_group = get_ep_group()
    except AssertionError:
        return
    ep_comm = getattr(ep_group, "device_communicator", None)
    ensure_pynccl = getattr(ep_comm, "ensure_pynccl_comm", None)
    if callable(ensure_pynccl):
        ensure_pynccl()


class _CQWorkerState:
    """Own the CQ resources acquired across one worker's load and serve cycle."""

    def __init__(self, vllm_config):
        from vllm.distributed import get_dp_group

        self.config = vllm_config
        # Target and draft can create these contexts during weight loading, on EP8 too.
        self.group = get_dp_group()
        self.device_index = torch.cuda.current_device()
        self._eplb_registered = cq_online_eplb_eligible(vllm_config)
        self.active = False
        self._target_range = None
        self._draft_range = None
        self._target_rows = self._draft_rows = 0
        self._hooks = []
        self._profile_replay = None
        self.swap = None
        requested = settings.VLLM_ILU_DSV41_EP_SWAP
        scheduler = getattr(vllm_config, "scheduler_config", None)
        capacity = getattr(scheduler, "max_num_seqs", 0)
        spec = getattr(vllm_config, "speculative_config", None)
        automatic = (
            requested is None
            and getattr(self.group, "world_size", 0) == 8
            and getattr(spec, "num_speculative_tokens", None) == 5
            and capacity >= 16
            and settings.VLLM_ILU_DSV41_EP_P2P is not False
            and cq_online_eplb_eligible(vllm_config, swap=True)
        )
        if cq_online_eplb_supported(vllm_config):
            need_pynccl = bool(requested or automatic or self._eplb_registered)
            if self.group.cpu_group is not None and dist.is_initialized():
                voted = torch.tensor(
                    [int(need_pynccl)], dtype=torch.int64, device="cpu"
                )
                dist.all_reduce(voted, op=dist.ReduceOp.MAX, group=self.group.cpu_group)
                need_pynccl = bool(voted.item())
            if need_pynccl:
                _ensure_ep_pynccl_comm()
        if automatic:
            from .ep_swap import can_swap

            # Explicit ONLINE_EPLB=1 on any rank collectively yields automatic
            # EP8 swap so the group can run the EPLB vote cleanly.
            if ilu_envs.VLLM_ILU_DSV41_ONLINE_EPLB:
                automatic = can_swap(self.group, False)
            else:
                automatic = can_swap(self.group)
        if requested or automatic:
            from .ep_swap import SwapBalancer

            if not cq_online_eplb_eligible(vllm_config, swap=True):
                raise ValueError(
                    "CQ expert swaps require TP1, EP8/16 and full decode graphs"
                )
            if getattr(self.group, "_cq_swap", None) is not None:
                raise RuntimeError("DP group already owns an expert swap controller")
            self.swap = SwapBalancer(
                self.group,
                torch.device("cuda", self.device_index),
                _STAGE_LEN,
            )
            self.group._cq_swap = self.swap
            _ACTIVE_SWAPS.add(self.swap)

    @staticmethod
    def _replay_managers(runner):
        from vllm.config.compilation import CUDAGraphMode

        target = getattr(runner, "cudagraph_manager", None)
        if getattr(runner, "adaptive_verification", None) is not None or getattr(
            target, "varlen_decode", False
        ):
            target = None
        draft = getattr(
            getattr(runner, "speculator", None), "query_cudagraph_manager", None
        )
        return tuple(
            manager
            if hasattr(manager, "run_fullgraph")
            and getattr(manager, "cudagraph_mode", None) != CUDAGraphMode.NONE
            else None
            for manager in (target, draft)
        )

    def _replay_sizes(self, runner):
        """Use each manager's rounded FULL descriptors, before profiling releases them."""
        from vllm.config.compilation import CUDAGraphMode

        def sizes(manager, *, draft):
            if manager is None:
                return ()
            descs = getattr(manager, "_capture_descs", None)
            if descs is not None:
                return tuple(
                    desc.num_tokens
                    for desc in descs.get(CUDAGraphMode.FULL, ())
                    if draft or getattr(desc, "uniform_token_count", None) is not None
                )
            # EP8 must have an actual replayable graph. Keep the legacy EP16
            # fallback for older managers that expose only configured sizes.
            if self.group.world_size == 8:
                return ()
            return getattr(
                self.config.compilation_config, "cudagraph_capture_sizes", None
            )

        target, draft = self._replay_managers(runner)
        return sizes(target, draft=False), sizes(draft, draft=True)

    @contextmanager
    def observe_profile_graphs(self, runner):
        track_eplb = self._eplb_registered and hasattr(runner, "initialize_kv_cache")
        swap = self.swap
        if not track_eplb and swap is None:
            yield
            return
        if swap is not None:
            prev_accept = swap.accept_captures
            swap.accept_captures = False
        if track_eplb:
            original = runner.initialize_kv_cache
            override = vars(runner).get("initialize_kv_cache")

            def initialize(*args, **kwargs):
                result = original(*args, **kwargs)
                self._profile_replay = self._replay_sizes(runner)
                return result

            runner.initialize_kv_cache = initialize
        try:
            yield
        finally:
            if track_eplb:
                if override is None:
                    del runner.initialize_kv_cache
                else:
                    runner.initialize_kv_cache = override
            if swap is not None:
                swap.layouts.clear()
                swap.draft_layouts.clear()
                swap.accept_captures = prev_accept

    def _reservation(self, runner, static_available_bytes):
        from vllm.distributed import get_ep_group

        from .ep_p2p import cached_context

        try:
            from dsv41_kernels.ivcore30 import ep_comm

            from .routed_experts import _op_supports_call

            ep_device_comm = getattr(get_ep_group(), "device_communicator", None)
            pynccl = getattr(ep_device_comm, "pynccl_comm", None)
            prep_op = getattr(ep_comm, "prepare_moe_eplb", None)
            world_size = int(self.group.world_size)
            perm_t = 384 // world_size
            perm_d = 128 // world_size
            extra_slots = _eplb_extra_slots(world_size)
            t_ctx = cached_context(self.group, perm_t, 6)
            d_ctx = cached_context(self.group, perm_d, 3)
            if world_size >= 16:
                # Target rows <= disp_max_tok stay on direct P2P; rows above
                # disp_max_tok go through OwnerW2/AGRS (which record _eplb_hist).
                target_reserve_lo = (
                    int(getattr(t_ctx, "disp_max_tok", 16)) if t_ctx is not None else 0
                )
                target_track_lo = target_reserve_lo
                draft_reserve_lo = (
                    max(
                        int(getattr(d_ctx, "disp_max_tok", 48)),
                        int(getattr(d_ctx, "owner_max_tok", 48)),
                    )
                    if d_ctx is not None
                    else 0
                )
                draft_track: int | tuple[tuple[int, int], ...] = draft_reserve_lo
            else:
                from .ep_p2p import _relay_max_rows

                if hasattr(t_ctx, "relay_max_rows") and hasattr(
                    d_ctx, "relay_max_rows"
                ):
                    t_relay_max = int(t_ctx.relay_max_rows)
                    relay_max = int(d_ctx.relay_max_rows)
                else:
                    default_relay_max = _relay_max_rows()
                    t_relay_max = int(
                        getattr(t_ctx, "relay_max_rows", default_relay_max)
                    )
                    relay_max = int(getattr(d_ctx, "relay_max_rows", default_relay_max))
                has_t_relay = bool(getattr(t_ctx, "relay_profile", ""))
                target_reserve_lo = (
                    (t_relay_max if has_t_relay else 24) if t_ctx is not None else 0
                )
                # Once Target EPLB activates (_eplb_meta installed), try_run_ep_p2p_moe
                # rejects relay (25..relay_max) and routes those graphs through AGRS +
                # prepare_moe_eplb (recording into _eplb_hist); only 1..24 stay on
                # direct P2P when a direct context is attached.
                has_t_direct = t_ctx is not None and (
                    not has_t_relay or getattr(t_ctx, "direct", None) is not None
                )
                target_track_lo = 24 if has_t_direct else 0
                has_d_relay = bool(getattr(d_ctx, "relay_profile", ""))
                draft_reserve_lo = (
                    (relay_max if has_d_relay else 20) if d_ctx is not None else 0
                )
                # Draft P2P does not reject _eplb_meta on relay (21..relay_max), so those
                # graphs stay off AGRS; if direct init failed, 1..20 fall back to
                # AGRS + _draft_packet (writing _eplb_hist) and must be tracked too.
                if has_d_relay and getattr(d_ctx, "direct", None) is None:
                    draft_track = (
                        ((0, 20), (relay_max, 256)) if relay_max < 256 else ((0, 20),)
                    )
                else:
                    draft_track = draft_reserve_lo

            target_sizes, draft_sizes = self._profile_replay or self._replay_sizes(
                runner
            )

            def reachable(sizes, low, high, threshold):
                if sizes is None:
                    return world_size == 16
                return any(
                    low < rows <= high and rows * world_size >= threshold
                    for rows in sizes
                )

            target = (
                False
                if self.swap is not None
                else reachable(
                    target_sizes, target_reserve_lo, 512, _MIN_REBAL_EP_TOKENS
                )
            )
            draft = reachable(draft_sizes, draft_reserve_lo, 256, _MIN_DRAFT_EP_TOKENS)
            target_count = len(_LAYERS) if target else 0
            draft_count = len(_DRAFT_LAYERS) if draft else 0

            # Each replica uses one packed W13/W2 slot and its scales.
            slot_bytes = _STAGE_LEN * 4
            net_bytes = (target_count + draft_count) * extra_slots * slot_bytes
            peak_margin = (perm_t if target_count else perm_d) * slot_bytes + (20 << 20)
            has_six_arity = prep_op is not None and _op_supports_call(prep_op, 6)
            capture_reserve = (16 << 20 if target_count else 0) + (
                (16 << 20 if has_six_arity else 96 << 20) if draft_count else 0
            )
            if (
                self._owns_eplb_state()
                and pynccl is not None
                and not getattr(pynccl, "disabled", True)
                and prep_op is not None
                and _op_supports_call(prep_op, 4)
                and (target_count or draft_count)
                and static_available_bytes
                >= max(
                    net_bytes + peak_margin,
                    net_bytes + capture_reserve + (1 << 30),
                )
            ):
                return (
                    target_track_lo if target_count else None,
                    draft_track if draft_count else None,
                    capture_reserve,
                )
        except (
            ImportError,
            OSError,
            RuntimeError,
            AttributeError,
            TypeError,
            ValueError,
        ) as exc:
            logger.debug("CQ online EPLB unavailable: %s", exc)
        return None

    def reserve_memory(self, runner, static_available_bytes: int) -> int:
        """All eligible DP ranks vote, including those with EPLB locally disabled."""
        if not cq_online_eplb_supported(self.config):
            return 0
        from vllm.utils.mem_utils import DeviceMemoryProfiler

        plan = (
            self._reservation(runner, static_available_bytes)
            if self._eplb_registered
            else None
        )
        agree = torch.tensor([int(plan is not None)], dtype=torch.int64, device="cpu")
        dist.all_reduce(agree, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
        if int(agree.item()) != 1:
            self._reset_eplb()
            return 0

        assert plan is not None
        target_lo, draft_lo, capture_reserve = plan
        if target_lo is None or self.swap is not None:
            _LAYERS.clear()
        if draft_lo is None:
            _DRAFT_LAYERS.clear()
        with DeviceMemoryProfiler(torch.device("cuda", self.device_index)) as memory:
            init_eplb_buffers(self.group)
        torch.cuda.empty_cache()
        consumed = int(memory.consumed_memory)
        if hasattr(runner, "model_memory_usage"):
            runner.model_memory_usage = max(0, runner.model_memory_usage + consumed)
        self.active = _INITIALIZED
        if not self.active:
            return max(0, consumed)
        self._target_range = (target_lo, 512) if _LAYERS else None
        self._draft_range = (
            (draft_lo if isinstance(draft_lo, tuple) else (draft_lo, 256))
            if _DRAFT_LAYERS
            else None
        )
        return max(0, consumed) + capture_reserve

    def check_weight_reload(self, *, draft: bool = False) -> None:
        owns_replicas = self._draft_range if draft else self._target_range
        if self.swap is not None and (not draft or self.swap.draft_layouts):
            raise RuntimeError("Restart the worker to reload swapped experts")
        if self.active and owns_replicas:
            raise RuntimeError(
                "In-place weight reload is unsupported while CQ online EPLB is "
                "active; set VLLM_ILU_DSV41_ONLINE_EPLB=0 to keep static placement"
            )

    def install_replay_hooks(self, runner) -> _CQWorkerState | None:
        """Install per-instance replay accounting after the runner's warmup."""
        if not self.active and self.swap is None:
            return None
        if self._hooks:
            return self if self.active else None
        target, draft = self._replay_managers(runner)
        if self.swap is not None:
            if settings.VLLM_ILU_DSV41_EP_SWAP is None and (
                target is None or not self.swap.layouts
            ):
                if getattr(self.group, "_cq_swap", None) is self.swap:
                    del self.group._cq_swap
                _ACTIVE_SWAPS.discard(self.swap)
                self.swap = None
                if not self.active:
                    return None
            else:
                self._hooks.append(self.swap.install(target))
                draft_hook = self.swap.install_draft(
                    draft if self._draft_range is None else None
                )
                if draft_hook is not None:
                    self._hooks.append(draft_hook)
                if not self.active:
                    return None
        if self._target_range is not None and target is not None:
            self._track_replay(target, self._target_range, draft=False)
        if self._draft_range is not None and draft is not None:
            self._track_replay(draft, self._draft_range, draft=True)
        return self if self._hooks else None

    def _track_replay(self, manager, row_range, *, draft: bool) -> None:
        ranges = (
            row_range if row_range and isinstance(row_range[0], tuple) else (row_range,)
        )
        original = manager.run_fullgraph
        override = vars(manager).get("run_fullgraph")

        def run_fullgraph(desc):
            output = original(desc)
            rows = int(desc.num_tokens)
            if (
                any(low < rows <= high for low, high in ranges)
                and (draft or getattr(desc, "uniform_token_count", None) is not None)
                and getattr(manager, "_capture_mem_samples", None) is None
                and getattr(manager, "_graphs_captured", False)
                and not torch.cuda.is_current_stream_capturing()
            ):
                if draft:
                    self._draft_rows = rows
                else:
                    self._target_rows = rows
            return output

        self._hooks.append((manager, run_fullgraph, override))
        manager.run_fullgraph = run_fullgraph

    def clear_step(self) -> None:
        self._target_rows = self._draft_rows = 0

    def finish_step(self) -> None:
        target_rows, draft_rows = self._target_rows, self._draft_rows
        self.clear_step()
        if target_rows or draft_rows:
            on_eplb_replay(target_rows, draft_rows)

    def _owns_eplb_state(self) -> bool:
        return _DP_GROUP is None or (
            _DP_GROUP is self.group
            and (_STAGE_I32 is None or _STAGE_I32.device.index == self.device_index)
        )

    def _reset_eplb(self) -> None:
        if self._eplb_registered and self._owns_eplb_state():
            reset_eplb_state()
        self._eplb_registered = self.active = False

    def close(self) -> None:
        from .ep_p2p import close_group_contexts

        for manager, installed, override in self._hooks:
            if vars(manager).get("run_fullgraph") is installed:
                if override is None:
                    del manager.run_fullgraph
                else:
                    manager.run_fullgraph = override
        self._hooks.clear()
        if self.swap is not None:
            if getattr(self.group, "_cq_swap", None) is self.swap:
                del self.group._cq_swap
            _ACTIVE_SWAPS.discard(self.swap)
            self.swap = None
        self.clear_step()
        self._reset_eplb()
        close_group_contexts(self.group, self.device_index)


def reset_eplb_state() -> None:
    global _INITIALIZED, _MY_RANK, _DP_GROUP, _STAGE_I32
    global _PERM_TARGET, _SLOTS_TARGET, _PERM_DRAFT, _SLOTS_DRAFT
    global _REPLAY_STEP, _EVAL_WINDOW_STEPS, _STEPS_SINCE_EVAL, _DRAFT_WINDOW_STEPS
    global _REGIME_EP_TOKENS, _LAST_PROBED_EP_TOKENS, _LAST_PROBED_DRAFT_TOKENS
    global _PENDING_SHIFT_DIR, _PENDING_SHIFT_STREAK, _REGIME_CONFIRM_DUE
    global _LAST_DIST, _DRAFT_LAST_DIST, _LAST_EP_TOKENS, _DRAFT_LAST_EP_TOKENS
    global _CUR_PLANS, _DRAFT_CUR_PLANS, _REBALANCE_COUNT, _DRAFT_REBALANCE_COUNT
    for layers in (_LAYERS, _DRAFT_LAYERS):
        for layer in layers:
            for attr in (
                "_eplb_w13",
                "_eplb_s13",
                "_eplb_w2",
                "_eplb_s2",
                "_eplb_meta",
                "_eplb_hist",
            ):
                if hasattr(layer, attr):
                    delattr(layer, attr)
        layers.clear()
    _INITIALIZED = False
    _MY_RANK = 0
    _DP_GROUP = None
    _STAGE_I32 = None
    _PERM_TARGET = 24
    _SLOTS_TARGET = SLOTS
    _PERM_DRAFT = 8
    _SLOTS_DRAFT = DRAFT_SLOTS
    _REPLAY_STEP = 0
    _EVAL_WINDOW_STEPS = 0
    _DRAFT_WINDOW_STEPS = 0
    _STEPS_SINCE_EVAL = 0
    _REGIME_EP_TOKENS = 0
    _LAST_PROBED_EP_TOKENS = 0
    _LAST_PROBED_DRAFT_TOKENS = 0
    _PENDING_SHIFT_DIR = 0
    _PENDING_SHIFT_STREAK = 0
    _REGIME_CONFIRM_DUE = 0
    _LAST_DIST = None
    _DRAFT_LAST_DIST = None
    _LAST_EP_TOKENS = 0.0
    _DRAFT_LAST_EP_TOKENS = 0.0
    _CUR_PLANS = None
    _DRAFT_CUR_PLANS = None
    _REBALANCE_COUNT = 0
    _DRAFT_REBALANCE_COUNT = 0


def register_layer(layer: torch.nn.Module) -> None:
    if _INITIALIZED:
        return
    top_k = getattr(layer, "top_k", 0)
    g_exp = getattr(layer, "global_num_experts", 0)
    l_exp = getattr(layer, "local_num_experts", 0)
    if top_k == 6 and g_exp == 384 and l_exp in (24, 48) and layer not in _LAYERS:
        # Each Target slot has a unique owner when swapping. Draft retains EPLB.
        if not (settings.VLLM_ILU_DSV41_EP_SWAP or _ACTIVE_SWAPS):
            _LAYERS.append(layer)
    elif (
        top_k == 3 and g_exp == 128 and l_exp in (8, 16) and layer not in _DRAFT_LAYERS
    ):
        _DRAFT_LAYERS.append(layer)


def _slot_cost_scalar(v: float) -> float:
    if v <= 0.25:
        return 0.0
    pairs = int(v // 128.0)
    rem = v - pairs * 128.0
    if rem <= 0.25:
        rc = 0.0
    elif rem <= 32.0:
        rc = 0.92
    elif rem <= 64.0:
        rc = 1.00
    elif rem <= 96.0:
        rc = 1.31
    else:
        rc = 1.62
    return pairs * 1.56 + rc + 0.002 * v


def _eval_plan_max_cost(
    scaled: np.ndarray, replicas: list[list[int]], rank_slots: list[list[int]]
) -> float:
    n_exp = len(replicas)
    eff_c = [
        _slot_cost_scalar(float(scaled[e]) / len(replicas[e])) for e in range(n_exp)
    ]
    rank_c = [0.0] * len(rank_slots)
    for e in range(n_exp):
        c = eff_c[e]
        if c > 0.0:
            for r in replicas[e]:
                rank_c[r] += c
    return max(rank_c)


def _build_metas_i32(
    counts: np.ndarray,
    total_sampled_tokens: int,
    replicas: list[list[int]],
    rank_slots: list[list[int]],
    meta_width: int = 384,
) -> np.ndarray:
    n_exp = len(replicas)
    world_size = len(rank_slots)
    for r in range(world_size):
        if len(rank_slots[r]) > _MAX_EPLB_SLOTS:
            raise ValueError(
                f"EPLB slot count {len(rank_slots[r])} exceeds max {_MAX_EPLB_SLOTS}"
            )
    metas = np.full(
        (world_size, meta_width), (1 << 10) | (15 << 6) | 63, dtype=np.uint32
    )
    denom = max(1.0, float(total_sampled_tokens))
    h4096_arr = np.minimum(
        32767, np.rint(4096.0 * counts.astype(np.float64) / denom).astype(np.uint32)
    )
    for e in range(n_exp):
        max_rep = len(replicas[e])
        base_bits = (int(h4096_arr[e]) << 15) | (max_rep << 10)
        metas[:, e] = base_bits | (15 << 6) | 63
        for rep_idx, r in enumerate(replicas[e]):
            my_slot = rank_slots[r].index(e)
            metas[r, e] = base_bits | (rep_idx << 6) | my_slot
    return metas.view(np.int32)


def _eval_plan_active_cost(
    counts: np.ndarray,
    total_sampled_tokens: int,
    work_ep_tokens: float,
    packet_ep_tokens: float,
    replicas: list[list[int]],
    world_size: int = 16,
) -> float:
    n_exp = len(replicas)
    denom = max(1.0, float(total_sampled_tokens))
    pkt_int = max(1, int(round(packet_ep_tokens)))
    scale_f = float(work_ep_tokens) / denom
    rank_c = [0.0] * world_size
    for e in range(n_exp):
        max_rep = len(replicas[e])
        if max_rep <= 1:
            active_k = 1
        else:
            h4096 = min(32767, int(round(4096.0 * float(counts[e]) / denom)))
            est_hits = (pkt_int * h4096) >> 12
            active_k = max(1, min(max_rep, (est_hits + 63) >> 6))
        c = _slot_cost_scalar((float(counts[e]) * scale_f) / float(active_k))
        if c > 0.0:
            for r in replicas[e][:active_k]:
                rank_c[r] += c
    return max(rank_c)


def _active_k_breakpoints(
    counts: np.ndarray,
    total_sampled_tokens: int,
    reps_a: list[list[int]],
    reps_b: list[list[int]],
    lo_pkt: float,
    hi_pkt: float,
) -> list[float]:
    lo_i = max(1, int(round(lo_pkt)))
    hi_i = max(lo_i, int(round(hi_pkt)))
    pts = {lo_i, hi_i}
    if hi_i > lo_i:
        denom = max(1.0, float(total_sampled_tokens))
        n_exp = len(reps_a)
        for e in range(n_exp):
            max_r = max(len(reps_a[e]), len(reps_b[e]))
            if max_r <= 1:
                continue
            h4096 = min(32767, int(round(4096.0 * float(counts[e]) / denom)))
            if h4096 <= 0:
                continue
            for m in range(1, max_r):
                bp = (((64 * m + 1) << 12) + h4096 - 1) // h4096
                if lo_i < bp < hi_i:
                    pts.add(bp)
    return [float(p) for p in sorted(pts)]


def build_eplb_tables(
    counts_384: np.ndarray,
    total_sampled_tokens: int,
    target_ep_tokens: float = 4096.0,
    prev_rank_slots: list[list[int]] | None = None,
    perm_per_rank: int = 24,
    slots_per_rank: int = SLOTS,
    meta_width: int = 384,
    allow_migration: bool = True,
) -> tuple[list[list[int]], list[list[int]], np.ndarray, float]:
    counts = counts_384
    if slots_per_rank > _MAX_EPLB_SLOTS:
        raise ValueError(
            f"slots_per_rank={slots_per_rank} exceeds max {_MAX_EPLB_SLOTS}"
        )
    n_exp = int(counts.shape[0])
    world_size = n_exp // perm_per_rank
    if world_size <= 0 or world_size * perm_per_rank != n_exp:
        raise ValueError(
            f"n_exp={n_exp} must be divisible by perm_per_rank={perm_per_rank}"
        )
    r_max = slots_per_rank - perm_per_rank
    scale_f = float(target_ep_tokens) / max(1.0, float(total_sampled_tokens))
    scaled = [float(counts[e]) * scale_f for e in range(n_exp)]

    replicas: list[list[int]] = [[e // perm_per_rank] for e in range(n_exp)]
    active: list[list[int]] = [
        list(range(r * perm_per_rank, (r + 1) * perm_per_rank))
        for r in range(world_size)
    ]
    extra_slots: list[list[int]] = [[] for _ in range(world_size)]
    eff = list(scaled)
    ec = [_slot_cost_scalar(v) for v in eff]
    costs = [sum(ec[e] for e in active[r]) for r in range(world_size)]
    locked = [False] * world_size

    for _ in range(world_size * r_max):
        sr = -1
        sr_c = -1.0
        for r in range(world_size):
            if not locked[r] and costs[r] > sr_c:
                sr_c = costs[r]
                sr = r
        if sr < 0:
            break
        cand_e = [
            e for e in active[sr] if eff[e] > 64.0 and len(replicas[e]) < world_size
        ]
        cand_e.sort(key=lambda e: (-eff[e], e))

        moved = False
        for e in cand_e:
            reps = replicas[e]
            dr = -1
            dr_c = 1e18
            for r in range(world_size):
                if len(extra_slots[r]) < r_max and r not in reps and costs[r] < dr_c:
                    dr_c = costs[r]
                    dr = r
            if dr < 0:
                continue
            old_c = ec[e]
            new_eff = scaled[e] / (len(reps) + 1)
            new_c = _slot_cost_scalar(new_eff)
            new_sr_c = sr_c - old_c + new_c
            new_dr_c = dr_c + new_c
            if new_sr_c < sr_c - 0.05 and new_dr_c < sr_c - 0.15:
                delta = new_c - old_c
                for r_old in reps:
                    costs[r_old] += delta
                reps.append(dr)
                active[dr].append(e)
                extra_slots[dr].append(e)
                costs[dr] = new_dr_c
                eff[e] = new_eff
                ec[e] = new_c
                for r in range(world_size):
                    locked[r] = False
                moved = True
                break
        if not moved:
            locked[sr] = True

    if allow_migration:
        for _ in range(world_size * r_max):
            sr = 0
            sr_c = costs[0]
            for r in range(1, world_size):
                if costs[r] > sr_c:
                    sr_c = costs[r]
                    sr = r
            dr = -1
            dr_c = 1e18
            for r in range(world_size):
                if r != sr and len(extra_slots[r]) < r_max and costs[r] < dr_c:
                    dr_c = costs[r]
                    dr = r
            if dr < 0 or (sr_c - dr_c) <= 0.65:
                break

            best_e = -1
            best_pair_max = sr_c - 0.30
            for e in active[sr]:
                ce = ec[e]
                if ce <= 0.25 or dr in replicas[e]:
                    continue
                pmax = max(sr_c - ce, dr_c + ce)
                if pmax < best_pair_max:
                    best_pair_max = pmax
                    best_e = e
            if best_e < 0:
                break

            e = best_e
            ce = ec[e]
            reps = replicas[e]
            reps[reps.index(sr)] = dr
            active[sr].remove(e)
            active[dr].append(e)
            if e // perm_per_rank != sr:
                extra_slots[sr].remove(e)
            if e // perm_per_rank != dr:
                extra_slots[dr].append(e)
            costs[sr] -= ce
            costs[dr] += ce

    rank_slots = [
        list(range(r * perm_per_rank, (r + 1) * perm_per_rank)) + extra_slots[r]
        for r in range(world_size)
    ]

    if prev_rank_slots is not None:
        for r in range(world_size):
            extras = rank_slots[r][perm_per_rank:]
            if not extras:
                continue
            prev_extras = prev_rank_slots[r][perm_per_rank:]
            n_ex = len(extras)
            extra_set = set(extras)
            placed: list[int | None] = [None] * n_ex
            used: set[int] = set()
            for idx in range(min(n_ex, len(prev_extras))):
                ge = prev_extras[idx]
                if ge in extra_set:
                    placed[idx] = ge
                    used.add(ge)
            rem = [ge for ge in extras if ge not in used]
            ri = 0
            for idx in range(n_ex):
                if placed[idx] is None:
                    placed[idx] = rem[ri]
                    ri += 1
            rank_slots[r] = rank_slots[r][:perm_per_rank] + [
                int(x) for x in placed if x is not None
            ]

    metas_i32 = _build_metas_i32(
        counts, total_sampled_tokens, replicas, rank_slots, meta_width
    )
    return replicas, rank_slots, metas_i32, float(max(costs))


def _pack_expert_into_stage(
    stage: torch.Tensor, layer: torch.nn.Module, owner_s: int, perm_per_rank: int
) -> None:
    o = 0
    stage[o : o + _N13_I32].copy_(
        layer.w13_weight.data[owner_s].reshape(-1).view(torch.int32)
    )
    o += _N13_I32
    stage[o : o + _NS13_I32].copy_(
        layer.w13_weight_scale.data.view(perm_per_rank, 4608)[owner_s].view(torch.int32)
    )
    o += _NS13_I32
    stage[o : o + _N2_I32].copy_(
        layer.w2_weight.data[owner_s].reshape(-1).view(torch.int32)
    )
    o += _N2_I32
    stage[o : o + _NS2_I32].copy_(
        layer.w2_weight_scale.data.view(perm_per_rank, 5120)[owner_s].view(torch.int32)
    )


def _unpack_stage_into_slot(
    recv_i32: torch.Tensor, layer: torch.nn.Module, dst_s: int
) -> None:
    o = 0
    layer._eplb_w13[dst_s].copy_(
        recv_i32[o : o + _N13_I32].view(torch.int8).reshape(9, 5120, 256)
    )
    o += _N13_I32
    layer._eplb_s13[dst_s].copy_(recv_i32[o : o + _NS13_I32].view(torch.float32))
    o += _NS13_I32
    layer._eplb_w2[dst_s].copy_(
        recv_i32[o : o + _N2_I32].view(torch.int8).reshape(10, 2304, 256)
    )
    o += _N2_I32
    layer._eplb_s2[dst_s].copy_(recv_i32[o : o + _NS2_I32].view(torch.float32))


def _make_identity_meta(
    n_exp: int, perm_per_rank: int, my_rank: int, dev: torch.device
) -> torch.Tensor:
    meta_id = np.full((384,), (1 << 10) | (15 << 6) | 63, dtype=np.uint32)
    for e in range(n_exp):
        if e // perm_per_rank == my_rank:
            meta_id[e] = np.uint32((1 << 10) | (e % perm_per_rank))
        else:
            meta_id[e] = np.uint32((1 << 10) | (15 << 6) | 63)
    return torch.from_numpy(meta_id.view(np.int32)).to(dev)


def _layer_identity(layer: torch.nn.Module) -> str:
    for attr in ("prefix", "layer_name", "_dsv41_layer_name"):
        val = getattr(layer, attr, None)
        if isinstance(val, str) and val:
            return val
    return ""


def _group_registry_signature(layers: list[torch.nn.Module]) -> int:
    seen: set[str] = set()
    h = hashlib.blake2b(digest_size=8)
    for li, layer in enumerate(layers):
        ident = _layer_identity(layer)
        if not ident or ident in seen:
            return 0
        seen.add(ident)
        tag = (
            f"{li}:{ident}:"
            f"{getattr(layer, 'top_k', 0)}:"
            f"{getattr(layer, 'global_num_experts', 0)}:"
            f"{getattr(layer, 'local_num_experts', 0)}"
        )
        h.update(tag.encode("utf-8"))
    return (int.from_bytes(h.digest(), "little") & ((1 << 62) - 1)) or 1


_EPLB_WEIGHT_ATTRS = (
    ("w13_weight", "_eplb_w13"),
    ("w13_weight_scale", "_eplb_s13"),
    ("w2_weight", "_eplb_w2"),
    ("w2_weight_scale", "_eplb_s2"),
)


def _allocate_eplb_layer(layer, meta, slots, permanent, device):
    allocations = [
        torch.zeros((slots, 9, 5120, 256), dtype=torch.int8, device=device),
        torch.zeros((slots, 4608), dtype=torch.float32, device=device),
        torch.zeros((slots, 10, 2304, 256), dtype=torch.int8, device=device),
        torch.zeros((slots, 5120), dtype=torch.float32, device=device),
    ]
    new_meta = meta.clone()
    hist = torch.zeros((384,), dtype=torch.int32, device=device)
    for (parameter, _), allocation in zip(_EPLB_WEIGHT_ATTRS, allocations):
        allocation[:permanent].view_as(getattr(layer, parameter)).copy_(
            getattr(layer, parameter)
        )
    # Commit only after all allocations and copies for this layer succeeded.
    for (parameter, attr), allocation in zip(_EPLB_WEIGHT_ATTRS, allocations):
        weight = getattr(layer, parameter)
        weight.data = allocation[:permanent].view_as(weight)
        setattr(layer, attr, allocation)
    layer._eplb_meta = new_meta
    layer._eplb_hist = hist
    # Release freed compact-weight segments immediately so the next layer's smaller
    # w2 allocation cannot split and permanently strand ~259 MiB holes per layer.
    torch.cuda.empty_cache()


def _restore_eplb_weights():
    for layer in (*_LAYERS, *_DRAFT_LAYERS):
        for parameter, attr in _EPLB_WEIGHT_ATTRS:
            if not hasattr(layer, attr):
                continue
            weight = getattr(layer, parameter)
            device = weight.device
            compact = weight.detach().to("cpu")
            weight.data = torch.empty(0, dtype=weight.dtype, device=device)
            delattr(layer, attr)
            weight.data = compact.to(device)


def _init_all_ranks_ready(dp_group, error) -> bool:
    ready = torch.tensor([int(error is None)], dtype=torch.int64, device="cpu")
    dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=dp_group.cpu_group)
    if error is not None:
        logger.warning("CQ OnlineEPLB initialization failed: %s", error)
    return bool(ready.item())


def init_eplb_buffers(dp_group) -> None:
    global _INITIALIZED, _MY_RANK, _DP_GROUP, _STAGE_I32, _CUR_PLANS, _DRAFT_CUR_PLANS
    global _PERM_TARGET, _SLOTS_TARGET, _PERM_DRAFT, _SLOTS_DRAFT
    if _INITIALIZED:
        return
    if dp_group.world_size not in (8, 16):
        return
    world_size = int(dp_group.world_size)
    perm_t = 384 // world_size
    perm_d = 128 // world_size
    extra = _eplb_extra_slots(world_size)
    slots_t = perm_t + extra
    slots_d = perm_d + extra

    def _layer_local_exp(layer: torch.nn.Module) -> int:
        n_loc = getattr(layer, "local_num_experts", None)
        if n_loc is not None:
            return int(n_loc)
        w13 = getattr(layer, "w13_weight", None)
        return int(w13.shape[0]) if w13 is not None and w13.ndim >= 1 else 0

    _LAYERS[:] = [layer for layer in _LAYERS if _layer_local_exp(layer) == perm_t]
    _DRAFT_LAYERS[:] = [
        layer for layer in _DRAFT_LAYERS if _layer_local_exp(layer) == perm_d
    ]

    sig_t = _group_registry_signature(_LAYERS) if _LAYERS else 0
    sig_d = _group_registry_signature(_DRAFT_LAYERS) if _DRAFT_LAYERS else 0
    local_info = [len(_LAYERS), sig_t, len(_DRAFT_LAYERS), sig_d, extra]
    t_min = torch.tensor(local_info, dtype=torch.int64, device="cpu")
    t_max = t_min.clone()
    dist.all_reduce(t_min, op=dist.ReduceOp.MIN, group=dp_group.cpu_group)
    dist.all_reduce(t_max, op=dist.ReduceOp.MAX, group=dp_group.cpu_group)
    if t_min[4].item() != t_max[4].item():
        logger.warning(
            "CQ online EPLB disabled: replica slot counts differ across ranks"
        )
        _LAYERS.clear()
        _DRAFT_LAYERS.clear()
        return
    if (
        int(t_min[1].item()) == 0
        or int(t_min[0].item()) != int(t_max[0].item())
        or int(t_min[1].item()) != int(t_max[1].item())
    ):
        _LAYERS.clear()
    if (
        int(t_min[3].item()) == 0
        or int(t_min[2].item()) != int(t_max[2].item())
        or int(t_min[3].item()) != int(t_max[3].item())
    ):
        _DRAFT_LAYERS.clear()
    if not _LAYERS and not _DRAFT_LAYERS:
        return

    _DP_GROUP = dp_group
    _MY_RANK = int(dp_group.rank_in_group)
    anchor_layer = _LAYERS[0] if _LAYERS else _DRAFT_LAYERS[0]
    dev = anchor_layer.w13_weight.device

    error = None
    try:
        with torch.no_grad():
            if _LAYERS:
                meta = _make_identity_meta(384, perm_t, _MY_RANK, dev)
                for layer in _LAYERS:
                    _allocate_eplb_layer(layer, meta, slots_t, perm_t, dev)
            if _DRAFT_LAYERS:
                meta = _make_identity_meta(128, perm_d, _MY_RANK, dev)
                for layer in _DRAFT_LAYERS:
                    _allocate_eplb_layer(layer, meta, slots_d, perm_d, dev)
            _STAGE_I32 = torch.zeros((_STAGE_LEN,), dtype=torch.int32, device=dev)
            from vllm.distributed import get_ep_group

            pynccl = get_ep_group().device_communicator.pynccl_comm
            assert pynccl is not None and not pynccl.disabled
            chk_perm = perm_t if _LAYERS else perm_d
            if _MY_RANK == 0:
                _pack_expert_into_stage(_STAGE_I32, anchor_layer, 0, chk_perm)
            torch.cuda.current_stream(dev).synchronize()
    except Exception as exc:
        error = str(exc)

    ready = _init_all_ranks_ready(dp_group, error)
    if ready:
        try:
            with torch.no_grad():
                recv_chk = pynccl.all_reduce(_STAGE_I32)
                _unpack_stage_into_slot(recv_chk, anchor_layer, chk_perm)
                for _, attr in _EPLB_WEIGHT_ATTRS:
                    getattr(anchor_layer, attr)[chk_perm].zero_()
                torch.cuda.current_stream(dev).synchronize()
        except Exception as exc:
            error = str(exc)
        ready = _init_all_ranks_ready(dp_group, error)

    if not ready:
        _STAGE_I32 = None
        _restore_eplb_weights()
        reset_eplb_state()
        torch.cuda.empty_cache()
        return

    _PERM_TARGET = perm_t
    _SLOTS_TARGET = slots_t
    _PERM_DRAFT = perm_d
    _SLOTS_DRAFT = slots_d
    id_rep_t = [[e // perm_t] for e in range(384)]
    id_slots_t = [list(range(r * perm_t, (r + 1) * perm_t)) for r in range(world_size)]
    _CUR_PLANS = [(id_rep_t, id_slots_t) for _ in _LAYERS]

    id_rep_d = [[e // perm_d] for e in range(128)]
    id_slots_d = [list(range(r * perm_d, (r + 1) * perm_d)) for r in range(world_size)]
    _DRAFT_CUR_PLANS = [(id_rep_d, id_slots_d) for _ in _DRAFT_LAYERS]

    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    _INITIALIZED = True
    if _MY_RANK == 0:
        print(
            f"[OnlineEPLB] Initialized EP{world_size} {len(_LAYERS)} target layers ({slots_t} slots/GPU) + "
            f"{len(_DRAFT_LAYERS)} draft layers ({slots_d} slots/GPU, stage_i32={_STAGE_LEN}) self-check OK",
            flush=True,
        )


def _copy_adaptive_slot(layer: torch.nn.Module, src_s: int, dst_s: int) -> None:
    layer._eplb_w13[dst_s].copy_(layer._eplb_w13[src_s])
    layer._eplb_s13[dst_s].copy_(layer._eplb_s13[src_s])
    layer._eplb_w2[dst_s].copy_(layer._eplb_w2[src_s])
    layer._eplb_s2[dst_s].copy_(layer._eplb_s2[src_s])


def _relocate_resident_slots(
    layer: torch.nn.Module,
    old_r_slots: list[int],
    new_r_slots: list[int],
    perm_per_rank: int,
) -> None:
    cur_pos: dict[int, int] = {
        ge: s for s, ge in enumerate(old_r_slots) if s >= perm_per_rank
    }
    moves: list[tuple[int, int]] = []
    for dst_s in range(perm_per_rank, len(new_r_slots)):
        ge = new_r_slots[dst_s]
        src_s = cur_pos.get(ge)
        if src_s is not None and src_s != dst_s:
            moves.append((src_s, dst_s))
    if not moves:
        return
    moves.sort(key=lambda pair: pair[1])
    for src_s, dst_s in moves:
        _copy_adaptive_slot(layer, src_s, dst_s)


def _apply_group_plans(
    layers: list[torch.nn.Module],
    cur_plans: list[tuple[list[list[int]], list[list[int]]]],
    new_plans: list[tuple[list[list[int]], list[list[int]], np.ndarray, bool]],
    perm_per_rank: int,
    n_exp: int,
    sampled_tokens: int,
    target_ep_tokens: float,
    gain_ratio: float,
    tag: str,
    rebal_idx: int,
) -> list[tuple[list[list[int]], list[list[int]]]]:
    from vllm.distributed import get_ep_group

    pynccl = get_ep_group().device_communicator.pynccl_comm
    assert pynccl is not None and not pynccl.disabled and _STAGE_I32 is not None

    t0 = time.monotonic()
    total_slots_used = 0
    copied_experts = 0
    updated_layers = 0
    with torch.no_grad():
        for li, layer in enumerate(layers):
            replicas, rank_slots, metas_i32, weights_changed = new_plans[li]
            total_slots_used += sum(
                len(rank_slots[r]) - perm_per_rank for r in range(len(rank_slots))
            )
            if weights_changed:
                updated_layers += 1
                _, old_slots = cur_plans[li]
                _relocate_resident_slots(
                    layer, old_slots[_MY_RANK], rank_slots[_MY_RANK], perm_per_rank
                )
                old_resident = [
                    set(old_slots[r][perm_per_rank:]) for r in range(len(old_slots))
                ]
                remote_experts = [
                    e
                    for e in range(n_exp)
                    if any(r != (e // perm_per_rank) for r in replicas[e])
                ]
                for ge in remote_experts:
                    need_bcast = False
                    for r in replicas[ge]:
                        dst_s = rank_slots[r].index(ge)
                        if dst_s >= perm_per_rank and ge not in old_resident[r]:
                            need_bcast = True
                            break
                    if not need_bcast:
                        continue
                    copied_experts += 1
                    owner_r = ge // perm_per_rank
                    owner_s = ge % perm_per_rank
                    if owner_r == _MY_RANK:
                        _pack_expert_into_stage(
                            _STAGE_I32, layer, owner_s, perm_per_rank
                        )
                    else:
                        _STAGE_I32.zero_()
                    recv_i32 = pynccl.all_reduce(_STAGE_I32)
                    if _MY_RANK in replicas[ge]:
                        dst_s = rank_slots[_MY_RANK].index(ge)
                        if dst_s >= perm_per_rank and ge not in old_resident[_MY_RANK]:
                            _unpack_stage_into_slot(recv_i32, layer, dst_s)
            layer._eplb_meta.copy_(torch.from_numpy(metas_i32[_MY_RANK]))
    torch.cuda.current_stream(_STAGE_I32.device).synchronize()
    dt_ms = (time.monotonic() - t0) * 1000.0
    if _MY_RANK == 0:
        print(
            f"[OnlineEPLB:{tag}] Rebalance #{rebal_idx} applied in {dt_ms:.1f}ms "
            f"(sampled_tokens={sampled_tokens}, ep_tok={target_ep_tokens:.0f}, "
            f"cost_ratio={gain_ratio:.3f}, layers={updated_layers}/{len(layers)}, "
            f"avg_extra_slots/layer={total_slots_used / max(1, len(layers)):.1f}, bcast={copied_experts})",
            flush=True,
        )
    return [(p[0], p[1]) for p in new_plans]


def _refresh_group_metas(
    layers: list[torch.nn.Module],
    cur_plans: list[tuple[list[list[int]], list[list[int]]]],
    hist_np: np.ndarray,
    tot_tok: int,
) -> None:
    with torch.no_grad():
        for li, layer in enumerate(layers):
            cur_rep, cur_slots = cur_plans[li]
            refreshed = _build_metas_i32(
                hist_np[li], tot_tok, cur_rep, cur_slots, meta_width=384
            )
            layer._eplb_meta.copy_(torch.from_numpy(refreshed[_MY_RANK]))


def _maybe_rebalance_group(
    layers: list[torch.nn.Module],
    cur_plans: list[tuple[list[list[int]], list[list[int]]]],
    last_dist: np.ndarray | None,
    last_ep_tokens: float,
    n_exp: int,
    top_k: int,
    perm_per_rank: int,
    slots_per_rank: int,
    win_steps: int,
    explicit_ep_tokens: float,
    max_ep_tokens: float,
    force_check: bool,
    tag: str,
    rebal_cnt: int,
) -> tuple[
    list[tuple[list[list[int]], list[list[int]]]], np.ndarray | None, float, int
]:
    if not layers:
        return cur_plans, last_dist, last_ep_tokens, rebal_cnt
    if _MY_RANK == 0:
        stacked = (
            torch.stack([layer._eplb_hist[:n_exp] for layer in layers])
            .to(torch.int64)
            .bitwise_and_(0xFFFFFFFF)
            .cpu()
        )
        meta_vec = stacked.reshape(-1).contiguous()
    else:
        meta_vec = torch.zeros((len(layers) * n_exp,), dtype=torch.int64, device="cpu")
    dist.broadcast(meta_vec, src=_DP_GROUP.ranks[0], group=_DP_GROUP.cpu_group)

    for layer in layers:
        layer._eplb_hist.zero_()

    hist_np = meta_vec.numpy().reshape(len(layers), n_exp)
    tot_hits = int(hist_np[0].sum())
    min_tok = 256 if rebal_cnt == 0 else 4096
    if tot_hits < top_k * min_tok:
        return cur_plans, last_dist, last_ep_tokens, rebal_cnt
    tot_tok = max(1, tot_hits // top_k)
    obs_ep_tokens = float(tot_tok) / float(max(1, win_steps))
    work_ep_tokens = (
        min(obs_ep_tokens, max_ep_tokens) if max_ep_tokens > 0.0 else obs_ep_tokens
    )
    if explicit_ep_tokens > 0.0:
        target_ep_tokens = explicit_ep_tokens
        packet_ep_candidates = [explicit_ep_tokens]
    else:
        target_ep_tokens = work_ep_tokens
        packet_ep_candidates = [work_ep_tokens]
        if max_ep_tokens > work_ep_tokens:
            packet_ep_candidates.append(max_ep_tokens)
    if work_ep_tokens < 1.0 or target_ep_tokens < 1.0:
        return cur_plans, last_dist, last_ep_tokens, rebal_cnt

    sat_ep_tokens = 64.0 * float(n_exp) / float(top_k)
    plan_ep_tokens = max(work_ep_tokens, target_ep_tokens, sat_ep_tokens)

    row_sums = np.maximum(1.0, hist_np.sum(axis=1, keepdims=True).astype(np.float64))
    p_new = hist_np.astype(np.float64) / row_sums
    scale_shifted = last_ep_tokens <= 0.0 or target_ep_tokens >= last_ep_tokens * 1.8
    l1_thresh = 0.22 if rebal_cnt == 0 else 0.35
    if (
        not force_check
        and not scale_shifted
        and last_dist is not None
        and float(np.abs(p_new - last_dist).sum(axis=1).mean()) < l1_thresh
    ):
        _refresh_group_metas(layers, cur_plans, hist_np, tot_tok)
        return cur_plans, last_dist, last_ep_tokens, rebal_cnt

    keep_sum = 0.0
    new_sum = 0.0
    new_plans: list[tuple[list[list[int]], list[list[int]], np.ndarray, bool]] = []
    any_weight_change = False
    for li in range(len(layers)):
        scaled = hist_np[li].astype(np.float64) * (plan_ep_tokens / float(tot_tok))
        cur_rep, cur_slots = cur_plans[li]
        keep_c = _eval_plan_max_cost(scaled, cur_rep, cur_slots)
        rep, rslots, metas_i32, new_c = build_eplb_tables(
            hist_np[li],
            tot_tok,
            target_ep_tokens=plan_ep_tokens,
            prev_rank_slots=cur_slots,
            perm_per_rank=perm_per_rank,
            slots_per_rank=slots_per_rank,
            meta_width=384,
        )
        if work_ep_tokens < plan_ep_tokens and new_c < keep_c * 0.96:
            pkt_lo = packet_ep_candidates[0]
            pkt_hi = packet_ep_candidates[-1]
            check_pkts = _active_k_breakpoints(
                hist_np[li], tot_tok, cur_rep, rep, pkt_lo, pkt_hi
            )
            regressed = any(
                _eval_plan_active_cost(
                    hist_np[li],
                    tot_tok,
                    work_ep_tokens,
                    pkt_ep,
                    rep,
                    world_size=n_exp // perm_per_rank,
                )
                > _eval_plan_active_cost(
                    hist_np[li],
                    tot_tok,
                    work_ep_tokens,
                    pkt_ep,
                    cur_rep,
                    world_size=n_exp // perm_per_rank,
                )
                * 1.01
                for pkt_ep in check_pkts
            )
            if regressed:
                rep_s, rslots_s, metas_s, new_c_s = build_eplb_tables(
                    hist_np[li],
                    tot_tok,
                    target_ep_tokens=plan_ep_tokens,
                    prev_rank_slots=cur_slots,
                    perm_per_rank=perm_per_rank,
                    slots_per_rank=slots_per_rank,
                    meta_width=384,
                    allow_migration=False,
                )
                check_pkts_s = _active_k_breakpoints(
                    hist_np[li], tot_tok, cur_rep, rep_s, pkt_lo, pkt_hi
                )
                regressed_s = any(
                    _eval_plan_active_cost(
                        hist_np[li],
                        tot_tok,
                        work_ep_tokens,
                        pkt_ep,
                        rep_s,
                        world_size=n_exp // perm_per_rank,
                    )
                    > _eval_plan_active_cost(
                        hist_np[li],
                        tot_tok,
                        work_ep_tokens,
                        pkt_ep,
                        cur_rep,
                        world_size=n_exp // perm_per_rank,
                    )
                    * 1.01
                    for pkt_ep in check_pkts_s
                )
                if not regressed_s:
                    rep, rslots, metas_i32, new_c = rep_s, rslots_s, metas_s, new_c_s
                else:
                    new_c = keep_c
        keep_sum += keep_c
        if new_c < keep_c * 0.96:
            new_sum += new_c
            new_plans.append((rep, rslots, metas_i32, True))
            any_weight_change = True
        else:
            new_sum += keep_c
            refreshed = _build_metas_i32(
                hist_np[li], tot_tok, cur_rep, cur_slots, meta_width=384
            )
            new_plans.append((cur_rep, cur_slots, refreshed, False))

    ratio = new_sum / max(1e-6, keep_sum)
    if rebal_cnt == 0:
        ratio_thresh = 0.955
    elif force_check:
        ratio_thresh = 0.90
    else:
        ratio_thresh = 0.82
    if any_weight_change and ratio < ratio_thresh:
        rebal_cnt += 1
        cur_plans = _apply_group_plans(
            layers,
            cur_plans,
            new_plans,
            perm_per_rank,
            n_exp,
            tot_tok,
            target_ep_tokens,
            ratio,
            tag,
            rebal_cnt,
        )
        last_dist = p_new
        last_ep_tokens = max(last_ep_tokens, target_ep_tokens)
    else:
        _refresh_group_metas(layers, cur_plans, hist_np, tot_tok)
        if last_dist is None:
            last_dist = p_new
    return cur_plans, last_dist, last_ep_tokens, rebal_cnt


_PERIODIC_EVAL_STEPS = 512


def _probe_group_ep_tokens(
    local_rows: int, draft_local_rows: int = 0
) -> tuple[int, int]:
    t = torch.tensor(
        [int(local_rows), int(draft_local_rows)], dtype=torch.int64, device="cpu"
    )
    dist.all_reduce(t, op=dist.ReduceOp.SUM, group=_DP_GROUP.cpu_group)
    return int(t[0].item()), int(t[1].item())


def _clear_histograms(*, target: bool = True, draft: bool = True) -> None:
    global _EVAL_WINDOW_STEPS, _DRAFT_WINDOW_STEPS
    if target:
        for layer in _LAYERS:
            layer._eplb_hist.zero_()
        _EVAL_WINDOW_STEPS = 0
    if draft:
        for layer in _DRAFT_LAYERS:
            layer._eplb_hist.zero_()
        _DRAFT_WINDOW_STEPS = 0


def on_eplb_replay(local_rows: int, draft_local_rows: int = 0) -> None:
    global _REPLAY_STEP, _EVAL_WINDOW_STEPS, _STEPS_SINCE_EVAL, _DRAFT_WINDOW_STEPS
    global _REGIME_EP_TOKENS, _LAST_PROBED_EP_TOKENS, _LAST_PROBED_DRAFT_TOKENS
    global _PENDING_SHIFT_DIR, _PENDING_SHIFT_STREAK, _REGIME_CONFIRM_DUE
    global _LAST_DIST, _DRAFT_LAST_DIST, _LAST_EP_TOKENS, _DRAFT_LAST_EP_TOKENS
    global _CUR_PLANS, _DRAFT_CUR_PLANS, _REBALANCE_COUNT, _DRAFT_REBALANCE_COUNT
    if (
        not _INITIALIZED
        or _DP_GROUP is None
        or _CUR_PLANS is None
        or _DRAFT_CUR_PLANS is None
    ):
        return
    _REPLAY_STEP += 1
    if _REPLAY_STEP == 1:
        _clear_histograms()
        _STEPS_SINCE_EVAL = 0
        _REGIME_EP_TOKENS = 0
        _LAST_PROBED_EP_TOKENS = _LAST_PROBED_DRAFT_TOKENS = 0
        _PENDING_SHIFT_DIR = 0
        _PENDING_SHIFT_STREAK = 0
        _REGIME_CONFIRM_DUE = 0
        return

    _EVAL_WINDOW_STEPS += int(local_rows > 0)
    _DRAFT_WINDOW_STEPS += int(draft_local_rows > 0)
    _STEPS_SINCE_EVAL += 1

    probed_draft_ep = _LAST_PROBED_DRAFT_TOKENS
    if _REPLAY_STEP % 8 == 0:
        ep_tok, probed_draft_ep = _probe_group_ep_tokens(local_rows, draft_local_rows)
        eff_ep_tok = ep_tok if ep_tok > 0 else probed_draft_ep
        # Drop the drain/warmup samples before accepting a recovered group's
        # high-concurrency distribution. Each group uses its own threshold.
        if _REPLAY_STEP > 16:
            _clear_histograms(
                target=_LAST_PROBED_EP_TOKENS < _MIN_REBAL_EP_TOKENS <= ep_tok,
                draft=_LAST_PROBED_DRAFT_TOKENS
                < _MIN_DRAFT_EP_TOKENS
                <= probed_draft_ep,
            )
        _LAST_PROBED_DRAFT_TOKENS = probed_draft_ep
        _LAST_PROBED_EP_TOKENS = ep_tok
        if eff_ep_tok < _MIN_REBAL_EP_TOKENS:
            # Ignore low-concurrency warmups and batch drain tails: prepare_moe_eplb
            # already scales active_k down dynamically from live packet rows without
            # rewriting resident expert slots.
            _PENDING_SHIFT_DIR = 0
            _PENDING_SHIFT_STREAK = 0
        elif _REGIME_EP_TOKENS <= 0:
            _REGIME_EP_TOKENS = eff_ep_tok
            _PENDING_SHIFT_DIR = 0
            _PENDING_SHIFT_STREAK = 0
            if (
                _REPLAY_STEP > 16
                and _REBALANCE_COUNT == 0
                and _DRAFT_REBALANCE_COUNT == 0
            ):
                _clear_histograms()
                _STEPS_SINCE_EVAL = 0
                _REGIME_CONFIRM_DUE = 16
                return
        elif eff_ep_tok * 5 >= _REGIME_EP_TOKENS * 9:
            if _PENDING_SHIFT_DIR == 1:
                _PENDING_SHIFT_STREAK += 1
            else:
                _PENDING_SHIFT_DIR = 1
                _PENDING_SHIFT_STREAK = 1
            if _PENDING_SHIFT_STREAK >= 2:
                _REGIME_EP_TOKENS = eff_ep_tok
                _PENDING_SHIFT_DIR = 0
                _PENDING_SHIFT_STREAK = 0
                _clear_histograms()
                _STEPS_SINCE_EVAL = 0
                _REGIME_CONFIRM_DUE = 16
                return
        else:
            _PENDING_SHIFT_DIR = 0
            _PENDING_SHIFT_STREAK = 0

    due_initial = _REPLAY_STEP == 16 and _REGIME_CONFIRM_DUE == 0
    due_regime = (
        _REGIME_CONFIRM_DUE > 0
        and max(_EVAL_WINDOW_STEPS, _DRAFT_WINDOW_STEPS) >= _REGIME_CONFIRM_DUE
    )
    due_periodic = (
        _STEPS_SINCE_EVAL >= _PERIODIC_EVAL_STEPS
        and _REPLAY_STEP % 8 == 0
        and _REGIME_CONFIRM_DUE == 0
    )
    if not (due_initial or due_regime or due_periodic):
        return

    if _REPLAY_STEP % 8 != 0 or (_LAST_PROBED_EP_TOKENS <= 0 and probed_draft_ep <= 0):
        _LAST_PROBED_EP_TOKENS, probed_draft_ep = _probe_group_ep_tokens(
            local_rows, draft_local_rows
        )
    eff_now = _LAST_PROBED_EP_TOKENS if _LAST_PROBED_EP_TOKENS > 0 else probed_draft_ep
    if eff_now < _MIN_REBAL_EP_TOKENS and probed_draft_ep < _MIN_DRAFT_EP_TOKENS:
        # Discard the low-concurrency window without evaluating a new plan.
        _clear_histograms()
        _STEPS_SINCE_EVAL = 0
        _REGIME_CONFIRM_DUE = 0
        return
    if _REGIME_EP_TOKENS <= 0:
        _REGIME_EP_TOKENS = eff_now
    elif due_periodic and eff_now >= _MIN_REBAL_EP_TOKENS:
        _REGIME_EP_TOKENS = max(_REGIME_EP_TOKENS, eff_now)

    target_steps, draft_steps = _EVAL_WINDOW_STEPS, _DRAFT_WINDOW_STEPS
    force_check = due_initial or due_regime
    _STEPS_SINCE_EVAL = 0
    _REGIME_CONFIRM_DUE = 0

    torch.cuda.current_stream(_STAGE_I32.device).synchronize()
    target_ep = float(_LAST_PROBED_EP_TOKENS)
    if _LAYERS and target_ep >= float(_MIN_REBAL_EP_TOKENS):
        _CUR_PLANS, _LAST_DIST, _LAST_EP_TOKENS, _REBALANCE_COUNT = (
            _maybe_rebalance_group(
                _LAYERS,
                _CUR_PLANS,
                _LAST_DIST,
                _LAST_EP_TOKENS,
                384,
                6,
                _PERM_TARGET,
                _SLOTS_TARGET,
                target_steps,
                target_ep,
                target_ep,
                force_check,
                "target",
                _REBALANCE_COUNT,
            )
        )
        _EVAL_WINDOW_STEPS = 0
    else:
        _clear_histograms(draft=False)
    if _DRAFT_LAYERS and probed_draft_ep >= _MIN_DRAFT_EP_TOKENS:
        (
            _DRAFT_CUR_PLANS,
            _DRAFT_LAST_DIST,
            _DRAFT_LAST_EP_TOKENS,
            _DRAFT_REBALANCE_COUNT,
        ) = _maybe_rebalance_group(
            _DRAFT_LAYERS,
            _DRAFT_CUR_PLANS,
            _DRAFT_LAST_DIST,
            _DRAFT_LAST_EP_TOKENS,
            128,
            3,
            _PERM_DRAFT,
            _SLOTS_DRAFT,
            draft_steps,
            float(probed_draft_ep),
            max(target_ep, float(probed_draft_ep)),
            force_check,
            "draft",
            _DRAFT_REBALANCE_COUNT,
        )
        _DRAFT_WINDOW_STEPS = 0
    else:
        _clear_histograms(target=False)
