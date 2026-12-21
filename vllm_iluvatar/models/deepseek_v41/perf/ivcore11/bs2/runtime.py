# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) BS2 runtime lifecycle, G=4 / Socket-8 collectives, and hooks.

Owned by ``perf.ivcore11.model_state.IluDeepseekV41ModelState`` via duck-typed
``on_model_loaded()`` and ``shutdown()`` hooks (zero ``gpu_worker.py`` coupling).
"""

from __future__ import annotations

import functools
import inspect
import weakref
from contextlib import nullcontext, suppress
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist

from vllm_iluvatar.ilu_patch import general_patch

from . import (
    bs2_direct_wob_post_enabled,
    bs2_enabled,
    bs2_smem_topp_enabled,
    load_ivcore11_kernels,
)
from .attention_indexer import prepare_dspark_context_kv_pack
from .candidate_gumbel import get_default_lane_keys, release_default_lane_keys
from .mhc_post import (
    DirectWobPost,
    preallocate_mhc_side_stream,
    release_mhc_side_streams,
)
from .router import preallocate_router_buffers, release_router_buffers
from .sampling import (
    preallocate_sampling_workspace,
    release_sampling_workspaces,
    resolve_sampling_workspace_rows,
)
from .shared_expert import (
    invalidate_shared_panels,
    preallocate_shared_side_stream,
    prepare_shared_panels,
    release_shared_side_streams,
)

_G4_SIZE = 4


class Bs2RuntimeState:
    """Process-local BS2 runtime state with explicit pre-allocation and shutdown."""

    def __init__(self) -> None:
        self.active: bool = False
        self.model_runner: Any = None
        self.g4_group: Any = None
        self.g4_rank: int = -1
        self.socket8_group: Any = None
        self.socket8_rank: int = -1
        self.warmed_streams: set[int] = set()

        # Capture/replay scoping flags (active only during BS2 execution).
        self.in_target_cg_t: int = 0
        self.in_target_cg_key: tuple[Any, Any] | None = None
        self.in_dspark_cg_reqs: int = 0
        self.in_dspark_cg_key: tuple[Any, Any] | None = None
        # WeakKeyDictionary keyed by live CudaGraphManager instance so temporary
        # managers destroyed after profile_cudagraph_memory() never collide via
        # recycled id() addresses with formal capture managers.
        self.recorded_target_graphs: weakref.WeakKeyDictionary[Any, set[Any]] = (
            weakref.WeakKeyDictionary()
        )
        self.recorded_s8_parity_graphs: weakref.WeakKeyDictionary[Any, set[Any]] = (
            weakref.WeakKeyDictionary()
        )
        self.target_logits_valid_t: int = 0
        self.in_sample_logits: bool = False
        self.cur_sorted_indices: torch.Tensor | None = None
        self.cur_logits_indices: torch.Tensor | None = None
        self.last_s8_parity_used: bool = False

        # Pre-allocated buffers (NEVER lazily populated during CUDA Graph capture).
        self.target_bufs: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}
        self.engram_bufs: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}
        self.s8_draft_bufs: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}
        self.tp2_markov_bufs: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}
        self.lane_keys: dict[int, torch.Tensor] = {}

        # Owned resources freed on shutdown().
        self.direct_wob: DirectWobPost | None = None
        self.replica_controller: Any = None

    def groups_ready(self) -> bool:
        return self.g4_group is not None and self.socket8_group is not None

    def record_target_graph(self, mgr: Any, desc: Any) -> None:
        self.recorded_target_graphs.setdefault(mgr, set()).add(desc)

    def has_target_graph(self, mgr: Any, desc: Any) -> bool:
        descs = self.recorded_target_graphs.get(mgr)
        return descs is not None and desc in descs

    def record_s8_parity_graph(self, mgr: Any, desc: Any) -> None:
        self.recorded_s8_parity_graphs.setdefault(mgr, set()).add(desc)

    def has_s8_parity_graph(self, mgr: Any, desc: Any) -> bool:
        descs = self.recorded_s8_parity_graphs.get(mgr)
        return descs is not None and desc in descs

    def ensure_groups(self, capture_stream: torch.cuda.Stream | None = None) -> None:
        """Create and warm G=4 and Socket-8 NCCL subgroups outside capture."""
        if torch.cuda.is_current_stream_capturing():
            return
        from vllm.distributed import (
            get_dp_group,
            get_pp_group,
            get_tp_group,
        )

        tp_grp = get_tp_group()
        dp_grp = get_dp_group()
        pp_grp = get_pp_group()
        if (
            int(tp_grp.world_size) != 2
            or int(dp_grp.world_size) != 8
            or int(pp_grp.world_size) != 1
            or int(dist.get_world_size()) != 16
        ):
            raise RuntimeError(
                "BS2 Socket-8/G=4 groups require TP=2, DP=8, PP=1, world_size=16; "
                f"got TP={tp_grp.world_size}, DP={dp_grp.world_size}, "
                f"PP={pp_grp.world_size}, world={dist.get_world_size()}"
            )

        if self.g4_group is None:
            rank = int(dist.get_rank())
            # Build 2x8 grid of global ranks indexed by [dp_idx][tp_idx] via all_gather
            # so G=4 and Socket-8 memberships follow live TP/DP groups even if permuted.
            grid_pairs: list[tuple[int, int, int] | None] = [None] * 16
            dist.all_gather_object(
                grid_pairs,
                (int(dp_grp.rank_in_group), int(tp_grp.rank_in_group), rank),
            )
            grid: dict[tuple[int, int], int] = {
                (d, t): r for d, t, r in grid_pairs if (d, t, r) is not None
            }
            for tp_i in range(2):
                tp_dp_ranks = [grid[(d, tp_i)] for d in range(8)]
                for begin in range(0, 8, _G4_SIZE):
                    members = tp_dp_ranks[begin : begin + _G4_SIZE]
                    grp = dist.new_group(
                        members, backend="nccl", timeout=timedelta(seconds=90)
                    )
                    if rank in members:
                        self.g4_group = grp
                        self.g4_rank = members.index(rank)
            for begin in (0, 4):
                members = [
                    grid[(d, tp_i)]
                    for d in range(begin, begin + 4)
                    for tp_i in range(2)
                ]
                grp = dist.new_group(
                    members, backend="nccl", timeout=timedelta(seconds=90)
                )
                if rank in members:
                    self.socket8_group = grp
                    self.socket8_rank = members.index(rank)

        dev_idx = int(torch.cuda.current_device())
        dev = torch.device("cuda", dev_idx)
        preallocate_mhc_side_stream(dev)
        preallocate_shared_side_stream(dev)
        if dev_idx not in self.lane_keys:
            self.lane_keys[dev_idx] = get_default_lane_keys(dev)

        streams_to_warm: list[torch.cuda.Stream | None] = []
        default_st = torch.cuda.current_stream(dev)
        if int(default_st.cuda_stream) not in self.warmed_streams:
            streams_to_warm.append(None)
        if (
            capture_stream is not None
            and int(capture_stream.cuda_stream) not in self.warmed_streams
        ):
            streams_to_warm.append(capture_stream)

        if streams_to_warm:
            # Release any cached PyTorch segments before NCCL lazily allocates
            # raw CUDA communicator buffers for the new G=4 / Socket-8 groups.
            torch.cuda.empty_cache()
            x4 = torch.zeros((4, 16), dtype=torch.bfloat16, device=dev)
            g4 = torch.zeros((16, 16), dtype=torch.bfloat16, device=dev)
            r4 = torch.zeros((16, 16), dtype=torch.bfloat16, device=dev)
            x8 = torch.zeros((8, 2), dtype=torch.float32, device=dev)
            g8 = torch.zeros((64, 2), dtype=torch.float32, device=dev)
            s8_send = torch.zeros((8, 16), dtype=torch.bfloat16, device=dev)
            s8_recv = torch.zeros((8, 16), dtype=torch.bfloat16, device=dev)
            for st in streams_to_warm:
                ctx = torch.cuda.stream(st) if st is not None else nullcontext()
                with ctx:
                    dist.all_gather_into_tensor(g4, x4, group=self.g4_group)
                    dist.all_to_all_single(r4, g4, group=self.g4_group)
                    dist.all_gather_into_tensor(g8, x8, group=self.socket8_group)
                    # Warm Socket-8 all_to_all_single outside capture as well!
                    dist.all_to_all_single(s8_recv, s8_send, group=self.socket8_group)
                st_id = int(
                    st.cuda_stream if st is not None else default_st.cuda_stream
                )
                self.warmed_streams.add(st_id)
            torch.cuda.synchronize(dev)

    def preallocate_target_buffers(
        self,
        causal_lm: Any,
        token_sizes: tuple[int, ...] = (6, 12, 18, 24),
    ) -> None:
        if torch.cuda.is_current_stream_capturing():
            return
        lm_head = getattr(causal_lm, "lm_head", None)
        if lm_head is None or not isinstance(
            getattr(lm_head, "weight", None), torch.Tensor
        ):
            return
        w = lm_head.weight
        if w.dtype != torch.bfloat16 or not w.is_cuda or w.ndim != 2:
            return
        v_local, h = int(w.shape[0]), int(w.shape[1])
        if v_local % _G4_SIZE != 0:
            return
        dev = w.device
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        for t in token_sizes:
            key = (dev_idx, t, v_local, h, w.dtype)
            if key not in self.target_bufs:
                self.target_bufs[key] = _make_target_bufs(t, v_local, h, w.dtype, dev)

    def preallocate_engram_buffers(
        self,
        model: torch.nn.Module,
        token_sizes: tuple[int, ...] = (6, 12, 18, 24),
    ) -> None:
        if torch.cuda.is_current_stream_capturing():
            return
        for mod in model.modules():
            wkv = getattr(mod, "wkv_weight", None)
            if (
                wkv is None
                or getattr(mod, "wkv_scale", None) is not None
                or not isinstance(wkv, torch.Tensor)
                or not wkv.is_cuda
                or wkv.dtype != torch.bfloat16
                or wkv.ndim != 2
                or wkv.shape[0] % _G4_SIZE != 0
            ):
                continue
            layer_id = int(getattr(mod, "layer_id", -1))
            n, k = int(wkv.shape[0]), int(wkv.shape[1])
            dev = wkv.device
            dev_idx = (
                dev.index if dev.index is not None else torch.cuda.current_device()
            )
            for t in token_sizes:
                key = (dev_idx, layer_id, t, k, n, wkv.dtype)
                if key not in self.engram_bufs:
                    self.engram_bufs[key] = _make_engram_bufs(t, k, n, wkv.dtype, dev)

    def preallocate_draft_buffers(
        self,
        speculator: Any,
        req_sizes: tuple[int, ...] = (1, 2, 3, 4),
        *,
        fallback_lm_head: Any = None,
    ) -> None:
        if torch.cuda.is_current_stream_capturing() or speculator is None:
            return
        draft_model = getattr(speculator, "model", None)
        lm_head = getattr(draft_model, "lm_head", None)
        w = getattr(lm_head, "weight", None)
        if not isinstance(w, torch.Tensor) and fallback_lm_head is not None:
            w = getattr(fallback_lm_head, "weight", None)
        if not isinstance(w, torch.Tensor):
            return
        if not w.is_cuda or w.ndim != 2 or w.shape[0] % _G4_SIZE != 0:
            return
        n_spec = int(getattr(speculator, "num_speculative_steps", 0) or 0)
        if n_spec <= 0:
            return
        v_tp, h = int(w.shape[0]), int(w.shape[1])
        v_8 = v_tp // _G4_SIZE
        dev = w.device
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        for num_reqs in req_sizes:
            key = (dev_idx, num_reqs, n_spec, v_8, h, w.dtype)
            if key not in self.s8_draft_bufs:
                self.s8_draft_bufs[key] = _make_s8_draft_bufs(
                    num_reqs, n_spec, v_tp, v_8, h, w.dtype, dev
                )
            tp2_key = (dev_idx, num_reqs, n_spec, v_tp, w.dtype)
            if tp2_key not in self.tp2_markov_bufs:
                self.tp2_markov_bufs[tp2_key] = _make_tp2_markov_bufs(
                    num_reqs, n_spec, v_tp, w.dtype, dev
                )

    def shutdown(self) -> None:
        self.active = False
        self.in_target_cg_t = 0
        self.in_target_cg_key = None
        self.in_dspark_cg_reqs = 0
        self.in_dspark_cg_key = None
        self.target_logits_valid_t = 0
        self.in_sample_logits = False
        self.cur_sorted_indices = None
        self.cur_logits_indices = None
        self.last_s8_parity_used = False
        self.recorded_target_graphs.clear()
        self.recorded_s8_parity_graphs.clear()
        self.warmed_streams.clear()

        if self.replica_controller is not None:
            try:
                self.replica_controller.close()
            finally:
                self.replica_controller = None
        if self.direct_wob is not None:
            try:
                self.direct_wob.close()
            finally:
                self.direct_wob = None

        if self.model_runner is not None:
            model = getattr(self.model_runner, "model", None)
            if model is not None:
                invalidate_shared_panels(model)
        self.model_runner = None

        self.target_bufs.clear()
        self.engram_bufs.clear()
        self.s8_draft_bufs.clear()
        self.tp2_markov_bufs.clear()
        self.lane_keys.clear()
        release_router_buffers()
        release_sampling_workspaces()
        release_mhc_side_streams()
        release_shared_side_streams()
        release_default_lane_keys()

        for attr in ("g4_group", "socket8_group"):
            grp = getattr(self, attr, None)
            setattr(self, attr, None)
            if grp is not None and dist.is_initialized():
                with suppress(Exception):
                    dist.destroy_process_group(grp)
        self.g4_rank = -1
        self.socket8_rank = -1


_RUNTIME = Bs2RuntimeState()


def get_bs2_runtime() -> Bs2RuntimeState:
    return _RUNTIME


def _make_target_bufs(
    t: int, v_local: int, h: int, dtype: torch.dtype, device: torch.device
) -> dict[str, torch.Tensor]:
    shard = v_local // _G4_SIZE
    return {
        "g_in": torch.empty((_G4_SIZE * t, h), dtype=dtype, device=device),
        "g_part": torch.empty((_G4_SIZE * t, shard), dtype=dtype, device=device),
        "g_recv": torch.empty((_G4_SIZE * t, shard), dtype=dtype, device=device),
        "local_out": torch.empty((t, v_local), dtype=dtype, device=device),
        "tp_ag": torch.empty((2 * t, v_local), dtype=dtype, device=device),
        "full_out": torch.empty((t, 2 * v_local), dtype=dtype, device=device),
    }


def _make_engram_bufs(
    t: int, k: int, n: int, dtype: torch.dtype, device: torch.device
) -> dict[str, torch.Tensor]:
    shard = n // _G4_SIZE
    return {
        "g_in": torch.empty((_G4_SIZE * t, k), dtype=dtype, device=device),
        "g_part": torch.empty((_G4_SIZE * t, shard), dtype=dtype, device=device),
        "g_recv": torch.empty((_G4_SIZE * t, shard), dtype=dtype, device=device),
        "out": torch.empty((t, n), dtype=dtype, device=device),
    }


def _make_s8_draft_bufs(
    num_reqs: int,
    n_spec: int,
    v_tp: int,
    v_8: int,
    h: int,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    total_reqs = _G4_SIZE * num_reqs
    total_sample = total_reqs * n_spec
    return {
        "g_in": torch.empty((total_sample, h), dtype=dtype, device=device),
        "base_shard": torch.empty((total_sample, v_8), dtype=dtype, device=device),
        "draft_shard": torch.empty((total_sample, v_8), dtype=dtype, device=device),
        "recv_shard": torch.empty((total_sample, v_8), dtype=dtype, device=device),
        "loc_tp_draft": torch.empty(
            (num_reqs, n_spec, v_tp), dtype=dtype, device=device
        ),
        "l_pack": torch.empty(
            (num_reqs * (3 + n_spec),), dtype=torch.int64, device=device
        ),
        "g_pack": torch.empty(
            (total_reqs * (3 + n_spec),), dtype=torch.int64, device=device
        ),
        "g_temp": torch.empty((total_reqs,), dtype=torch.float32, device=device),
        "g_seed": torch.empty((total_reqs,), dtype=torch.int64, device=device),
        "prev_all": torch.empty((total_reqs,), dtype=torch.int64, device=device),
        "g_pos": torch.empty((total_sample,), dtype=torch.int64, device=device),
        "me_all": torch.empty((total_reqs, 256), dtype=torch.bfloat16, device=device),
        "mb_all": torch.empty((total_reqs, v_8), dtype=torch.bfloat16, device=device),
        "bmax": torch.empty((total_reqs, 16), dtype=torch.float32, device=device),
        "bidx": torch.empty((total_reqs, 16), dtype=torch.int32, device=device),
        "pairs_loc": torch.empty((total_reqs, 2), dtype=torch.float32, device=device),
        "pairs_g8": torch.empty((8, total_reqs, 2), dtype=torch.float32, device=device),
        "l_rids": torch.empty((num_reqs,), dtype=torch.int32, device=device),
        "g_rids": torch.empty((total_reqs,), dtype=torch.int32, device=device),
        "send_s8": torch.empty((total_sample, v_8), dtype=dtype, device=device),
        "recv_s8": torch.empty((8, n_spec, v_8), dtype=dtype, device=device),
    }


def _make_tp2_markov_bufs(
    num_reqs: int,
    n_spec: int,
    local_v: int,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {
        "local_draft": torch.empty(
            (num_reqs, n_spec, local_v), dtype=dtype, device=device
        ),
        "block_max": torch.empty((num_reqs, 64), dtype=torch.float32, device=device),
        "block_argmax": torch.empty((num_reqs, 64), dtype=torch.int32, device=device),
        "local_pairs": torch.empty((num_reqs, 2), dtype=torch.float32, device=device),
        "next_prev": torch.empty((num_reqs,), dtype=torch.int64, device=device),
    }


def _target_lm_head_contract_ok(causal_lm: Any, hs: torch.Tensor) -> bool:
    """Verify lm_head & LogitsProcessor satisfy the unquantized BF16 mm contract."""
    if hs.ndim != 2 or hs.dtype != torch.bfloat16 or not hs.is_cuda:
        return False
    lm_head = getattr(causal_lm, "lm_head", None)
    if lm_head is None:
        return False
    if getattr(lm_head, "bias", None) is not None:
        return False
    if getattr(lm_head, "weight_scale", None) is not None:
        return False
    w = getattr(lm_head, "weight", None)
    if (
        not isinstance(w, torch.Tensor)
        or w.ndim != 2
        or w.dtype != torch.bfloat16
        or not w.is_cuda
        or w.device != hs.device
    ):
        return False
    head_dtype = getattr(lm_head, "dtype", None)
    if head_dtype not in (None, torch.bfloat16):
        return False
    v_local, h = int(w.shape[0]), int(w.shape[1])
    if v_local % _G4_SIZE != 0 or int(hs.shape[1]) != h:
        return False
    lp = getattr(causal_lm, "logits_processor", None)
    return not (
        lp is not None
        and (
            getattr(lp, "head_dtype", None) not in (None, torch.bfloat16)
            or float(getattr(lp, "scale", 1.0)) != 1.0
            or getattr(lp, "soft_cap", None) is not None
            or bool(getattr(lp, "logits_as_input", False))
        )
    )


def _draft_logits_processor_contract_ok(draft_model: Any) -> bool:
    """Verify draft lm_head & LogitsProcessor satisfy unscaled BF16 contract."""
    lm_head = getattr(draft_model, "lm_head", None)
    if lm_head is not None and (
        getattr(lm_head, "bias", None) is not None
        or getattr(lm_head, "weight_scale", None) is not None
        or getattr(lm_head, "dtype", None) not in (None, torch.bfloat16)
    ):
        return False
    lp = getattr(draft_model, "logits_processor", None)
    return not (
        lp is not None
        and (
            getattr(lp, "head_dtype", None) not in (None, torch.bfloat16)
            or float(getattr(lp, "scale", 1.0)) != 1.0
            or getattr(lp, "soft_cap", None) is not None
            or bool(getattr(lp, "logits_as_input", False))
        )
    )


def run_ingraph_target_lm_head(causal_lm: Any, hs: torch.Tensor) -> None:
    """Compute G=4 cross-DP sharded target logits inside a FULL CUDA Graph."""
    rt = _RUNTIME
    if not (bs2_enabled() and rt.active and rt.groups_ready()):
        return
    t = int(hs.shape[0])
    if t != rt.in_target_cg_t or rt.in_target_cg_key is None:
        return
    if not _target_lm_head_contract_ok(causal_lm, hs):
        return
    w = causal_lm.lm_head.weight
    v_local, h = int(w.shape[0]), int(w.shape[1])
    shard = v_local // _G4_SIZE
    w_shard = w.narrow(0, rt.g4_rank * shard, shard)
    dev_idx = (
        hs.device.index if hs.device.index is not None else torch.cuda.current_device()
    )
    bufs = rt.target_bufs.get((dev_idx, t, v_local, h, hs.dtype))
    if bufs is None:
        # Never cache capture-allocated buffers globally; skip fastpath if not pre-allocated.
        return
    hs_c = hs if hs.is_contiguous() else hs.contiguous()
    dist.all_gather_into_tensor(bufs["g_in"], hs_c, group=rt.g4_group)
    torch.mm(bufs["g_in"], w_shard.t(), out=bufs["g_part"])
    dist.all_to_all_single(bufs["g_recv"], bufs["g_part"], group=rt.g4_group)
    bufs["local_out"].copy_(
        bufs["g_recv"].view(_G4_SIZE, t, shard).transpose(0, 1).reshape(t, v_local)
    )
    rt.record_target_graph(*rt.in_target_cg_key)


def consume_precomputed_target_local_logits(
    causal_lm: Any, hidden_states: torch.Tensor, local_only: bool = False
) -> torch.Tensor | None:
    """Consume pre-computed target logits ONLY for sampling (never prompt_logprobs)."""
    rt = _RUNTIME
    if not (rt.active and rt.in_sample_logits):
        return None
    t = rt.target_logits_valid_t
    idx = (
        rt.cur_sorted_indices
        if rt.cur_sorted_indices is not None
        else rt.cur_logits_indices
    )
    if (
        t <= 0
        or idx is None
        or hidden_states.shape[0] != idx.shape[0]
        or not _target_lm_head_contract_ok(causal_lm, hidden_states)
    ):
        return None
    w = causal_lm.lm_head.weight
    v_local, h = int(w.shape[0]), int(w.shape[1])
    dev_idx = (
        hidden_states.device.index
        if hidden_states.device.index is not None
        else torch.cuda.current_device()
    )
    bufs = rt.target_bufs.get((dev_idx, t, v_local, h, hidden_states.dtype))
    if bufs is None:
        return None
    rt.target_logits_valid_t = 0
    if not local_only:
        from vllm.distributed import get_tp_group

        dist.all_gather_into_tensor(
            bufs["tp_ag"], bufs["local_out"], group=get_tp_group().device_group
        )
        bufs["full_out"].copy_(
            bufs["tp_ag"].view(2, t, v_local).transpose(0, 1).reshape(t, 2 * v_local)
        )
        org_vocab = int(getattr(causal_lm.lm_head, "org_vocab_size", 2 * v_local))
        src = bufs["full_out"][:, :org_vocab]
    else:
        src = bufs["local_out"]
    return src.index_select(0, idx)


def try_engram_g4_project(
    engram_mod: Any, hidden_states: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor | None:
    """G=4 cross-DP Engram WKV projection during captured Target CUDA Graphs."""
    rt = _RUNTIME
    if not (
        bs2_enabled()
        and rt.active
        and rt.groups_ready()
        and rt.in_target_cg_t > 0
        and rows.shape[0] == rt.in_target_cg_t
        and rows.dtype == torch.bfloat16
        and getattr(engram_mod, "wkv_scale", None) is None
        and getattr(engram_mod, "wkv_weight", None) is not None
        and engram_mod.wkv_weight.dtype == torch.bfloat16
        and engram_mod.wkv_weight.shape[0] % _G4_SIZE == 0
    ):
        return None
    x = rows.flatten(-2)
    if not x.is_contiguous():
        x = x.contiguous()
    t, k = int(x.shape[0]), int(x.shape[1])
    n = int(engram_mod.wkv_weight.shape[0])
    dev_idx = (
        x.device.index if x.device.index is not None else torch.cuda.current_device()
    )
    ebufs = rt.engram_bufs.get((dev_idx, int(engram_mod.layer_id), t, k, n, x.dtype))
    if ebufs is None:
        return None
    shard = n // _G4_SIZE
    w_shard = engram_mod.wkv_weight.narrow(0, rt.g4_rank * shard, shard)
    dist.all_gather_into_tensor(ebufs["g_in"], x, group=rt.g4_group)
    torch.mm(ebufs["g_in"], w_shard.t(), out=ebufs["g_part"])
    dist.all_to_all_single(ebufs["g_recv"], ebufs["g_part"], group=rt.g4_group)
    ebufs["out"].copy_(
        ebufs["g_recv"].view(_G4_SIZE, t, shard).transpose(0, 1).reshape(t, n)
    )
    return engram_mod._gate(hidden_states, ebufs["out"])


def _run_socket8_markov(
    speculator: Any, num_reqs: int, head_hidden: torch.Tensor, iv11: Any
) -> bool:
    """Execute Socket-8 L2-resident Markov drafting; return False to fall back."""
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather

    rt = _RUNTIME
    if not _draft_logits_processor_contract_ok(speculator.model):
        return False
    n_spec = int(speculator.num_speculative_steps)
    num_sample = num_reqs * n_spec
    total_reqs = _G4_SIZE * num_reqs

    w = speculator.model.lm_head.weight
    v_tp, h = int(w.shape[0]), int(w.shape[1])
    if w.dtype != torch.bfloat16 or v_tp % _G4_SIZE != 0:
        return False
    v_8 = v_tp // _G4_SIZE
    if v_8 <= 0 or v_8 > 16384:
        return False
    markov_head = speculator.model.model.markov_head
    markov_w2 = markov_head.markov_w2.weight
    if (
        markov_w2.ndim != 2
        or int(markov_w2.shape[1]) != 256
        or markov_w2.dtype != torch.bfloat16
    ):
        return False
    markov_w1 = getattr(markov_head, "markov_w1", None)
    if (
        markov_w1 is not None
        and isinstance(getattr(markov_w1, "weight", None), torch.Tensor)
        and markov_w1.weight.dtype != torch.bfloat16
    ):
        return False

    tp_rank = int(get_tp_group().rank_in_group)
    vocab_start = tp_rank * v_tp + rt.g4_rank * v_8
    if int(markov_w2.shape[0]) >= 2 * v_tp:
        m_off = vocab_start
    elif int(markov_w2.shape[0]) == v_tp:
        m_off = rt.g4_rank * v_8
    else:
        return False
    if m_off + v_8 > int(markov_w2.shape[0]):
        return False

    sample_hidden = head_hidden[speculator.sample_indices[:num_sample]]
    normed = speculator.model.model.norm(sample_hidden)
    if normed.dtype != torch.bfloat16:
        return False
    if not normed.is_contiguous():
        normed = normed.contiguous()
    dev_idx = (
        normed.device.index
        if normed.device.index is not None
        else torch.cuda.current_device()
    )
    bufs = rt.s8_draft_bufs.get((dev_idx, num_reqs, n_spec, v_8, h, normed.dtype))
    if bufs is None:
        return False

    w_8 = w.narrow(0, rt.g4_rank * v_8, v_8)
    m_8 = markov_w2.narrow(0, m_off, v_8)

    dist.all_gather_into_tensor(bufs["g_in"], normed, group=rt.g4_group)
    torch.mm(bufs["g_in"], w_8.t(), out=bufs["base_shard"])
    # Mask padded vocabulary columns (>= vocab_size) to -inf so pad IDs can never win argmax.
    vocab_size = int(getattr(speculator, "vocab_size", 2 * v_tp))
    valid_v8 = max(0, min(v_8, vocab_size - vocab_start))
    if valid_v8 < v_8:
        bufs["base_shard"][:, valid_v8:].fill_(float("-inf"))

    idx_map_flat = speculator.sample_idx_mapping[:num_sample]
    sample_pos_flat = speculator.sample_pos[:num_sample]
    in_ids = speculator.input_buffers.input_ids
    anchor_idx = speculator._anchor_idx[:num_reqs]

    iv11.dspark.dspark_socket8_pack_meta_1buf(
        idx_map_flat,
        sample_pos_flat,
        speculator.temperature,
        speculator.seeds,
        in_ids,
        anchor_idx,
        bufs["l_pack"],
        num_reqs,
        n_spec,
    )
    dist.all_gather_into_tensor(bufs["g_pack"], bufs["l_pack"], group=rt.g4_group)
    iv11.dspark.dspark_socket8_unpack_meta_1buf(
        bufs["g_pack"],
        bufs["g_temp"],
        bufs["g_seed"],
        bufs["prev_all"],
        bufs["g_pos"],
        total_reqs,
        n_spec,
    )

    for i in range(n_spec):
        bufs["me_all"].copy_(speculator.model.markov_embed(bufs["prev_all"]))
        torch.mm(bufs["me_all"], m_8.t(), out=bufs["mb_all"])
        if valid_v8 < v_8:
            bufs["mb_all"][:, valid_v8:].fill_(float("-inf"))
        iv11.dspark.dspark_socket8_local_gumbel_step(
            bufs["base_shard"],
            bufs["mb_all"],
            bufs["draft_shard"],
            bufs["g_temp"],
            bufs["g_seed"],
            bufs["g_pos"],
            bufs["bmax"],
            bufs["bidx"],
            bufs["pairs_loc"],
            total_reqs,
            n_spec,
            i,
            v_8,
            vocab_start,
        )
        dist.all_gather_into_tensor(
            bufs["pairs_g8"].view(8 * total_reqs, 2),
            bufs["pairs_loc"],
            group=rt.socket8_group,
        )
        iv11.dspark.dspark_socket8_pick_winner(
            bufs["pairs_g8"],
            speculator.draft_tokens,
            bufs["prev_all"],
            total_reqs,
            num_reqs,
            rt.g4_rank,
            i,
        )

    if num_reqs == 2 and getattr(rt.model_runner, "batch_sharder", None) is not None:
        iv11.dspark.dspark_socket8_pack_req_ids(
            idx_map_flat, bufs["l_rids"], num_reqs, n_spec
        )
        dist.all_gather_into_tensor(bufs["g_rids"], bufs["l_rids"], group=rt.g4_group)
        iv11.dspark.dspark_socket8_prep_send_s8(
            bufs["draft_shard"], bufs["g_rids"], bufs["send_s8"], n_spec, v_8
        )
        dist.all_to_all_single(
            bufs["recv_s8"].view(8 * n_spec, v_8),
            bufs["send_s8"],
            group=rt.socket8_group,
        )
        iv11.dspark.dspark_socket8_scatter_owner_cache_parity(
            bufs["recv_s8"],
            speculator.draft_logits,
            idx_map_flat,
            tp_rank,
            n_spec,
            v_8,
        )
        rt.last_s8_parity_used = True
        if rt.in_dspark_cg_key is not None:
            rt.record_s8_parity_graph(*rt.in_dspark_cg_key)
    else:
        dist.all_to_all_single(
            bufs["recv_shard"], bufs["draft_shard"], group=rt.g4_group
        )
        bufs["loc_tp_draft"].copy_(
            bufs["recv_shard"]
            .view(_G4_SIZE, num_reqs, n_spec, v_8)
            .permute(1, 2, 0, 3)
            .reshape(num_reqs, n_spec, v_tp)
        )
        full_draft = tensor_model_parallel_all_gather(bufs["loc_tp_draft"], dim=-1)
        if not full_draft.is_contiguous():
            full_draft = full_draft.contiguous()
        iv11.dspark.dspark_tp2_scatter_cache(
            full_draft,
            speculator.draft_logits,
            idx_map_flat,
            num_reqs,
            n_spec,
            speculator.vocab_size,
        )
        rt.last_s8_parity_used = False
    return True


def _sync_same_parity_draft_logits_after_propose(
    speculator: Any, idx_mapping_np: Any
) -> None:
    """Fix same-parity Socket-8 draft_logits ownership at the producer boundary.

    Verified against ``dspark_socket8_markov.cu`` (``prep_send_s8_kernel`` /
    ``scatter_owner_cache_parity_kernel``) and ``_prepare_dflash_inputs_kernel``:
    - When ``len(idx_mapping_np) == 1`` is DP-padded into the BS=2 graph,
      ``_prepare_dflash_inputs_kernel`` fills slot 1 with ``id1 = -1``, so
      ``do_swap = (id0 >= 0 && (id0 & 1) == 1) && (id1 < 0 || (id1 & 1) == 0)``
      already delivers ``r0`` directly to ``tp_rank == (r0 & 1)`` (no broadcast).
    - When ``len(idx_mapping_np) == 2`` and ``(r0 & 1) == (r1 & 1)``,
      ``do_swap`` is False, placing ``r0`` on TP0 and ``r1`` on TP1; broadcast
      the missing slot to the owning TP rank immediately after ``propose()``.
    """
    draft_logits = getattr(speculator, "draft_logits", None)
    if draft_logits is None or idx_mapping_np is None or len(idx_mapping_np) != 2:
        return
    r0, r1 = int(idx_mapping_np[0]), int(idx_mapping_np[1])
    if r0 < 0 or r1 < 0 or r0 == r1 or (r0 & 1) != (r1 & 1):
        return
    from vllm.distributed import get_tp_group

    tp_grp = get_tp_group()
    if int(tp_grp.world_size) != 2:
        return
    owner_tp = r0 & 1
    # Parity scatter writes slot r0 onto tp0 and slot r1 onto tp1; when owner_tp==0
    # tp0 already has r0 and needs r1 from tp1; when owner_tp==1 tp1 already has r1
    # and needs r0 from tp0.
    missing_slot = r1 if owner_tp == 0 else r0
    dist.broadcast(
        draft_logits[missing_slot],
        src=tp_grp.ranks[1 - owner_tp],
        group=tp_grp.device_group,
    )


def _install_runner_patches() -> None:
    """Install minimal community-vLLM BS2 runner hooks via ``register_once``."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed import (
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_gather,
    )
    from vllm.v1.worker.gpu.cudagraph_utils import (
        CudaGraphManager,
        ModelCudaGraphManager,
    )
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.batch_shard import BatchSharder
    from vllm.v1.worker.gpu.spec_decode.dspark import speculator as sp_mod
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    from vllm_iluvatar.models.deepseek_v41.compressor import (
        IluCompressorMetadata,
        IluCompressorMetadataBuilder,
    )
    from vllm_iluvatar.v1.worker.gpu.spec_decode.dspark import speculator as ilu_spec

    from .candidate_gumbel import gumbel_sample as cand_gumbel

    # 1. CudaGraphManager.capture scoping + stream pre-warm
    def _patch_cg_capture() -> None:
        orig_capture = CudaGraphManager.capture

        @functools.wraps(orig_capture)
        def _bs2_capture(self, create_forward_fn, *args, **kwargs):
            rt = _RUNTIME
            if not (bs2_enabled() and rt.active):
                return orig_capture(self, create_forward_fn, *args, **kwargs)

            def _wrapped_create(desc, warmup=False):
                if desc.cg_mode == CUDAGraphMode.FULL:
                    cap_st = (
                        self._capture_stream(desc)
                        if hasattr(self, "_capture_stream")
                        else None
                    )
                    rt.ensure_groups(cap_st)
                orig_fn = create_forward_fn(desc, warmup=warmup)
                if desc.cg_mode != CUDAGraphMode.FULL:
                    return orig_fn
                mname = type(self).__name__

                @functools.wraps(orig_fn)
                def _run_scoped(cg_mode):
                    prev_t, prev_key, prev_d, prev_dkey = (
                        rt.in_target_cg_t,
                        rt.in_target_cg_key,
                        rt.in_dspark_cg_reqs,
                        rt.in_dspark_cg_key,
                    )
                    if mname == "ModelCudaGraphManager" and desc.num_tokens in (
                        6,
                        12,
                        18,
                        24,
                    ):
                        rt.in_target_cg_t = desc.num_tokens
                        rt.in_target_cg_key = (self, desc)
                    elif mname == "DFlashCudaGraphManager" and desc.num_reqs in (
                        1,
                        2,
                        3,
                        4,
                    ):
                        rt.in_dspark_cg_reqs = desc.num_reqs
                        rt.in_dspark_cg_key = (self, desc)
                    try:
                        return orig_fn(cg_mode)
                    finally:
                        rt.in_target_cg_t = prev_t
                        rt.in_target_cg_key = prev_key
                        rt.in_dspark_cg_reqs = prev_d
                        rt.in_dspark_cg_key = prev_dkey

                return _run_scoped

            return orig_capture(self, _wrapped_create, *args, **kwargs)

        CudaGraphManager.capture = _bs2_capture

    general_patch.register_once("ivcore11_bs2_cg_capture", _patch_cg_capture)

    # 2. Target LM head replay & BatchSharder lifecycle
    def _patch_target_replay() -> None:
        orig_shard = BatchSharder.shard_sampler_inputs
        assert len(inspect.signature(orig_shard).parameters) >= 3

        @functools.wraps(orig_shard)
        def _bs2_shard(self, input_batch, grammar_output, *args, **kwargs):
            res = orig_shard(self, input_batch, grammar_output, *args, **kwargs)
            if _RUNTIME.active and isinstance(res, tuple) and len(res) >= 2:
                _RUNTIME.cur_sorted_indices = res[1]
            return res

        BatchSharder.shard_sampler_inputs = _bs2_shard

        orig_rfg = ModelCudaGraphManager.run_fullgraph

        @functools.wraps(orig_rfg)
        def _bs2_rfg(self, batch_desc):
            out = orig_rfg(self, batch_desc)
            rt = _RUNTIME
            if rt.active and rt.has_target_graph(self, batch_desc):
                rt.target_logits_valid_t = batch_desc.num_tokens
            else:
                rt.target_logits_valid_t = 0
            return out

        ModelCudaGraphManager.run_fullgraph = _bs2_rfg

        orig_exec = GPUModelRunner.execute_model

        @functools.wraps(orig_exec)
        def _bs2_exec(self, scheduler_output, *args, **kwargs):
            rt = _RUNTIME
            rt.target_logits_valid_t = 0
            rt.in_sample_logits = False
            rt.cur_sorted_indices = None
            rt.cur_logits_indices = None
            return orig_exec(self, scheduler_output, *args, **kwargs)

        GPUModelRunner.execute_model = _bs2_exec

        orig_sample = GPUModelRunner.sample

        @functools.wraps(orig_sample)
        def _bs2_sample(self, hidden_states, input_batch, *args, **kwargs):
            rt = _RUNTIME
            if not rt.active:
                return orig_sample(self, hidden_states, input_batch, *args, **kwargs)
            # Never intercept prompt_logprobs or prefill batches; check the
            # real PromptLogprobsWorker state on GPUModelRunner.
            has_prompt_lp = bool(getattr(input_batch, "has_prefill", False))
            if not has_prompt_lp:
                plp_worker = getattr(self, "prompt_logprobs_worker", None)
                uses_plp = (
                    getattr(plp_worker, "uses_prompt_logprobs", None)
                    if plp_worker is not None
                    else None
                )
                idx_np = getattr(input_batch, "idx_mapping_np", None)
                if uses_plp is not None and idx_np is not None and len(idx_np) > 0:
                    has_prompt_lp = bool(uses_plp[idx_np].any())
            rt.cur_logits_indices = input_batch.logits_indices
            rt.in_sample_logits = not has_prompt_lp
            try:
                return orig_sample(self, hidden_states, input_batch, *args, **kwargs)
            finally:
                rt.target_logits_valid_t = 0
                rt.in_sample_logits = False
                rt.cur_sorted_indices = None
                rt.cur_logits_indices = None

        GPUModelRunner.sample = _bs2_sample

    general_patch.register_once("ivcore11_bs2_target_replay", _patch_target_replay)

    # 3. Socket-8 L2-resident Markov + TP2 eager Markov + producer-side parity sync
    def _patch_dspark_markov() -> None:
        orig_seq = ilu_spec.sample_sequential

        @functools.wraps(orig_seq)
        def _bs2_sample_sequential(
            self, num_reqs: int, head_hidden: torch.Tensor
        ) -> None:
            rt = _RUNTIME
            iv11 = load_ivcore11_kernels() if (bs2_enabled() and rt.active) else None
            if (
                iv11 is None
                or get_tensor_model_parallel_world_size() != 2
                or self._draft_topk is not None
                or not ilu_spec._draft_supports_local_logits(self.model)
                or not _draft_logits_processor_contract_ok(self.model)
                or self.draft_logits is None
                or getattr(self, "use_fp64_gumbel", False)
                or getattr(self, "_d2t_scatter_index", None) is not None
                or getattr(self, "draft_watermarker", None) is not None
                or getattr(self, "use_acceptance_estimator", False)
                or getattr(self, "use_confidence_head", False)
            ):
                rt.last_s8_parity_used = False
                return orig_seq(self, num_reqs, head_hidden)

            if (
                num_reqs == rt.in_dspark_cg_reqs
                and rt.groups_ready()
                and _run_socket8_markov(self, num_reqs, head_hidden, iv11)
            ):
                return

            rt.last_s8_parity_used = False
            n_spec = int(self.num_speculative_steps)
            num_sample = num_reqs * n_spec
            sample_hidden = head_hidden[self.sample_indices[:num_sample]]
            base_logits = self.model.compute_draft_logits_local(sample_hidden)
            if not base_logits.is_contiguous():
                base_logits = base_logits.contiguous()
            vocab_start, _ = self.model.get_draft_vocab_shard()
            local_v = int(base_logits.shape[-1])
            if local_v > 65536:
                return orig_seq(self, num_reqs, head_hidden)
            valid_local_v = max(
                0, min(local_v, int(self.vocab_size) - int(vocab_start))
            )

            dev = base_logits.device
            dev_idx = (
                dev.index if dev.index is not None else torch.cuda.current_device()
            )
            key = (dev_idx, num_reqs, n_spec, local_v, base_logits.dtype)
            bufs = rt.tp2_markov_bufs.get(key)
            if bufs is None:
                bufs = _make_tp2_markov_bufs(
                    num_reqs, n_spec, local_v, base_logits.dtype, dev
                )
                if not torch.cuda.is_current_stream_capturing():
                    rt.tp2_markov_bufs[key] = bufs

            idx_map_flat = self.sample_idx_mapping[:num_sample]
            sample_pos_flat = self.sample_pos[:num_sample]
            bufs["next_prev"].copy_(
                self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
            )
            for i in range(n_spec):
                me = self.model.markov_embed(bufs["next_prev"])
                bias = self.model.markov_bias_local(me)
                if not bias.is_contiguous():
                    bias = bias.contiguous()
                iv11.dspark.dspark_tp2_local_gumbel_step(
                    base_logits,
                    bias,
                    bufs["local_draft"],
                    idx_map_flat,
                    sample_pos_flat,
                    self.temperature,
                    self.seeds,
                    bufs["block_max"],
                    bufs["block_argmax"],
                    bufs["local_pairs"],
                    num_reqs,
                    n_spec,
                    i,
                    local_v,
                    valid_local_v,
                    vocab_start,
                )
                gathered = tensor_model_parallel_all_gather(bufs["local_pairs"], dim=-1)
                if not gathered.is_contiguous():
                    gathered = gathered.contiguous()
                iv11.dspark.dspark_tp2_pick_winner(
                    gathered,
                    self.draft_tokens,
                    bufs["next_prev"],
                    num_reqs,
                    n_spec,
                    i,
                )
            full_draft = tensor_model_parallel_all_gather(bufs["local_draft"], dim=-1)
            if not full_draft.is_contiguous():
                full_draft = full_draft.contiguous()
            iv11.dspark.dspark_tp2_scatter_cache(
                full_draft,
                self.draft_logits,
                idx_map_flat,
                num_reqs,
                n_spec,
                self.vocab_size,
            )

        ilu_spec.sample_sequential = _bs2_sample_sequential
        DSparkSpeculator._sample_sequential = _bs2_sample_sequential

        # Track Socket-8 parity CUDA Graph replays so producer-side parity sync
        # triggers on every BS=2 replay (not only during initial capture).
        from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import (
            DFlashCudaGraphManager,
        )

        orig_dflash_rfg = DFlashCudaGraphManager.run_fullgraph

        @functools.wraps(orig_dflash_rfg)
        def _bs2_dflash_rfg(self, desc):
            out = orig_dflash_rfg(self, desc)
            rt = _RUNTIME
            if rt.active and rt.has_s8_parity_graph(self, desc):
                rt.last_s8_parity_used = True
            return out

        DFlashCudaGraphManager.run_fullgraph = _bs2_dflash_rfg

        # Producer-side sync of same-parity draft_logits right after propose().
        orig_propose = DSparkSpeculator.propose

        @functools.wraps(orig_propose)
        def _bs2_propose(self, input_batch, *args, **kwargs):
            rt = _RUNTIME
            rt.last_s8_parity_used = False
            out = orig_propose(self, input_batch, *args, **kwargs)
            if (
                rt.active
                and rt.last_s8_parity_used
                and getattr(rt.model_runner, "batch_sharder", None) is not None
            ):
                _sync_same_parity_draft_logits_after_propose(
                    self, getattr(input_batch, "idx_mapping_np", None)
                )
            return out

        DSparkSpeculator.propose = _bs2_propose

    general_patch.register_once("ivcore11_bs2_dspark_markov", _patch_dspark_markov)

    # 4. Single-kernel fused IluCompressorMetadataBuilder.build with full bounds checks
    def _patch_compressor_build() -> None:
        orig_comp = IluCompressorMetadataBuilder.build

        @functools.wraps(orig_comp)
        def _bs2_comp_build(
            self, common_prefix_len, common_attn_metadata, fast_build=False
        ):
            iv11 = (
                load_ivcore11_kernels() if (bs2_enabled() and _RUNTIME.active) else None
            )
            cm = common_attn_metadata
            bt = cm.block_table_tensor
            pos = cm.positions
            qsl = cm.query_start_loc
            num_tokens = int(cm.slot_mapping.numel())
            num_actual = int(cm.num_actual_tokens)
            num_reqs = int(cm.num_reqs)
            if (
                iv11 is not None
                and isinstance(pos, torch.Tensor)
                and isinstance(bt, torch.Tensor)
                and isinstance(qsl, torch.Tensor)
                and bt.is_cuda
                and pos.is_cuda
                and qsl.is_cuda
                and bt.device
                == pos.device
                == qsl.device
                == self.slot_mapping_buffer.device
                and bt.ndim == 2
                and qsl.ndim == 1
                and pos.ndim == 1
                and bt.shape[0] >= num_reqs
                and qsl.numel() >= num_reqs + 1
                and pos.numel() >= num_tokens
                and bt.is_contiguous()
                and qsl.is_contiguous()
                and pos.is_contiguous()
                and bt.dtype == torch.int32
                and qsl.dtype == torch.int32
                and pos.dtype in (torch.int64, torch.int32)
                and 0 < num_tokens <= self.slot_mapping_buffer.shape[0]
                and 0 < num_reqs <= 64
            ):
                t2r = self.token_to_req_indices[:num_tokens]
                sm = self.slot_mapping_buffer[:num_tokens]
                iv11.dspark.compressor_slot_map(
                    qsl,
                    bt,
                    pos,
                    t2r,
                    sm,
                    num_reqs,
                    num_actual,
                    num_tokens,
                    self.capacity,
                )
                return IluCompressorMetadata(
                    slot_mapping=sm,
                    query_start_loc=qsl,
                    token_to_req_indices=t2r,
                    capacity=self.capacity,
                )
            return orig_comp(
                self, common_prefix_len, common_attn_metadata, fast_build=fast_build
            )

        IluCompressorMetadataBuilder.build = _bs2_comp_build

    general_patch.register_once("ivcore11_bs2_compressor", _patch_compressor_build)

    # 5. Candidate Gumbel with pre-allocated lane keys (zero capture allocation)
    def _patch_gumbel() -> None:
        orig_gumbel = sp_mod.gumbel_sample

        @functools.wraps(orig_gumbel)
        def _bs2_gumbel(logits, *args, **kwargs):
            rt = _RUNTIME
            if not (bs2_enabled() and rt.active):
                return orig_gumbel(logits, *args, **kwargs)
            dev_idx = (
                logits.device.index
                if logits.device.index is not None
                else torch.cuda.current_device()
            )
            lanes = rt.lane_keys.get(dev_idx)
            if lanes is not None:
                kwargs.setdefault("lane_keys", lanes)
            return cand_gumbel(logits, *args, **kwargs)

        sp_mod.gumbel_sample = _bs2_gumbel

    general_patch.register_once("ivcore11_bs2_gumbel", _patch_gumbel)

    # 6. BS2 weight-reload hook (scoped here so common ilu_ixmm_ll_decode.py stays untouched)
    def _patch_weight_reload() -> None:
        from vllm_iluvatar.model_executor.layers.fused_moe import (
            ilu_ixmm_ll_decode as ll_mod,
        )

        orig_refresh = ll_mod.refresh_model_decode_scales

        @functools.wraps(orig_refresh)
        def _bs2_refresh_model_decode_scales(model: torch.nn.Module) -> None:
            orig_refresh(model)
            rt = _RUNTIME
            if not (bs2_enabled() and rt.active):
                return
            if rt.replica_controller is not None and rt.replica_controller.owns_model(
                model
            ):
                rt.replica_controller.refresh()
            on_reload = getattr(model, "_ilu_on_weight_reload", None)
            if callable(on_reload):
                on_reload()

        ll_mod.refresh_model_decode_scales = _bs2_refresh_model_decode_scales

    general_patch.register_once("ivcore11_bs2_weight_reload", _patch_weight_reload)


_EP_DESTROY_HOOKED_ATTR = "_iv11_bs2_destroy_hooked"


def _install_ep_destroy_hook(ep_group: Any) -> None:
    """Release BS2 NVSHMEM/CUDA resources when ``ep_group.destroy()`` runs on shutdown."""
    if ep_group is None or getattr(ep_group, _EP_DESTROY_HOOKED_ATTR, False):
        return
    orig_destroy = getattr(ep_group, "destroy", None)
    if not callable(orig_destroy):
        return

    @functools.wraps(orig_destroy)
    def _bs2_destroy(*args: Any, **kwargs: Any) -> Any:
        try:
            _RUNTIME.shutdown()
        except Exception:
            orig_destroy(*args, **kwargs)
            raise
        return orig_destroy(*args, **kwargs)

    ep_group.destroy = _bs2_destroy
    setattr(ep_group, _EP_DESTROY_HOOKED_ATTR, True)


def initialize_bs2_runtime(model_runner: Any) -> Bs2RuntimeState:
    """Initialize all BS2 runtime state, groups, buffers, and hooks outside capture."""
    rt = _RUNTIME
    if not bs2_enabled():
        return rt
    load_ivcore11_kernels(strict=True)
    rt.model_runner = model_runner
    rt.active = True

    dev_idx = int(torch.cuda.current_device())
    dev = torch.device("cuda", dev_idx)
    preallocate_router_buffers(dev)
    preallocate_mhc_side_stream(dev)
    preallocate_shared_side_stream(dev)

    if bs2_smem_topp_enabled():
        sample_rows = resolve_sampling_workspace_rows(model_runner)
        if sample_rows > 0:
            preallocate_sampling_workspace(dev, sample_rows)

    if dist.is_initialized():
        rt.ensure_groups()
        with suppress(Exception):
            from vllm.distributed import get_ep_group

            _install_ep_destroy_hook(get_ep_group())

    model = model_runner.get_model()
    target_lm_head = None
    if model is not None:
        prepare_shared_panels(model)
        causal_lm = getattr(model, "language_model", model)
        target_lm_head = getattr(causal_lm, "lm_head", None)
        rt.preallocate_target_buffers(causal_lm)
        rt.preallocate_engram_buffers(model)

        if bs2_direct_wob_post_enabled() and dist.is_initialized():
            from vllm.distributed import get_tp_group

            tp_grp = get_tp_group()
            if int(tp_grp.world_size) == 2 and rt.direct_wob is None:
                rt.direct_wob = DirectWobPost(tp_grp)

    speculator = getattr(model_runner, "speculator", None)
    if speculator is not None:
        rt.preallocate_draft_buffers(speculator, fallback_lm_head=target_lm_head)
        draft_model = getattr(speculator, "model", None)
        if draft_model is not None:
            prepare_shared_panels(draft_model)
            prepare_dspark_context_kv_pack(draft_model)

    _install_runner_patches()
    return rt
