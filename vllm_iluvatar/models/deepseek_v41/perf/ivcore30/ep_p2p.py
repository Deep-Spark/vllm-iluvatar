# SPDX-License-Identifier: Apache-2.0
"""Direct IXLink CUMEM Sparse Dispatch + Pre-Reduced / Quad / Hybrid Combine for EP8/EP16."""

from __future__ import annotations

import atexit
import contextlib
import os
from functools import cache

import torch
import torch.distributed as dist
from dsv41_kernels.ivcore30 import ep_comm, routed_expert
from vllm.logger import init_logger

from . import settings
from .policy import cq_ep8_p2p_auto_eligible
from .routed_experts import _call_grouped_16

logger = init_logger(__name__)

_STATES: dict[tuple[object, int, int, int], EpP2PContext] = {}
_NUM_BANKS = 4
_MAX_LOCAL_TOKENS = 256


@cache
def _side_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


def load_ep_p2p_ops(world_size=None, vllm_config=None):
    enabled = settings.VLLM_ILU_DSV41_EP_P2P
    if enabled is None:
        if world_size != 8:
            return None
        if vllm_config is None:
            from vllm.config import get_current_vllm_config

            try:
                vllm_config = get_current_vllm_config()
            except AssertionError:
                return None
        enabled = cq_ep8_p2p_auto_eligible(vllm_config)
    return ep_comm if enabled else None


def _load_ops(world_size, vllm_config=None):
    if vllm_config is None:
        return load_ep_p2p_ops(world_size)
    return load_ep_p2p_ops(world_size, vllm_config)


def _relay_profile(world_size):
    if world_size != 8:
        return ""
    profile = settings.VLLM_ILU_DSV41_EP8_RELAY_PROFILE
    return "" if profile == "off" else profile


def _relay_max_rows():
    req = int(settings.VLLM_ILU_DSV41_EP8_RELAY_MAX_ROWS)
    if req <= 192:
        return 192
    fn = getattr(ep_comm, "relay_max_rows", None)
    cap = 192
    if callable(fn):
        try:
            cap = int(fn())
        except Exception:
            cap = 192
    return min(req, max(192, cap))


def _local_comm_caps(world_size: int, top_k: int) -> tuple[int, int, int]:
    if world_size == 8:
        relay_max = _relay_max_rows()
        return relay_max, relay_max, relay_max
    if top_k == 6:
        disp_max = (
            min(256, int(settings.VLLM_ILU_DSV41_EP16_DISP_MAX_TOK))
            if world_size >= 16
            else 32
        )
        owner_max = (
            min(256, int(settings.VLLM_ILU_DSV41_EP16_OWNER_MAX_TOK))
            if world_size >= 16
            else 48
        )
        return disp_max, owner_max, 192
    if top_k == 3:
        disp_max = (
            min(256, int(settings.VLLM_ILU_DSV41_EP16_DISP_MAX_TOK))
            if world_size >= 16
            else 256
        )
        owner_max = (
            min(256, int(settings.VLLM_ILU_DSV41_EP16_OWNER_MAX_TOK))
            if world_size >= 16
            else disp_max
        )
        return disp_max, owner_max, 192
    return 0, 0, 192


def _ep8_path(top_k, rows, profile, max_rows=None):
    """Select the wire protocol from the captured shape on every rank."""
    limit = _relay_max_rows() if max_rows is None else int(max_rows)
    if top_k == 3:
        if rows <= 20:
            return "direct"
        if profile and rows <= limit:
            return "relay"
        return ""
    if top_k != 6:
        return ""
    if rows <= 24:
        return "direct"
    if profile and rows <= limit:
        return "relay"
    return ""


class _PeerInitializationError(RuntimeError):
    pass


class EpP2PContext:
    @classmethod
    def try_create(
        cls,
        group,
        local_experts: int,
        top_k: int,
        *,
        vllm_config=None,
    ) -> EpP2PContext | None:
        pg = getattr(group, "cpu_group", group)
        world_size = (
            group.world_size
            if hasattr(group, "world_size")
            else dist.get_world_size(pg)
        )
        if not 2 <= world_size <= 16 or _load_ops(world_size, vllm_config) is None:
            return None
        if world_size == 8 and (local_experts, top_k) not in ((48, 6), (16, 3)):
            return None
        try:
            from vllm.distributed.parallel_state import in_the_same_node_as

            if not all(in_the_same_node_as(pg)):
                return None
        except ImportError:
            pass

        shared_slabs = None
        if top_k == 6:
            profile = _relay_profile(world_size)
            if profile == "auto":
                from .ep8_topology import detect_relay

                profile = detect_relay(pg)
                if not profile:
                    logger.info(
                        "No supported EP8 relay topology, using collectives for large batches"
                    )
        elif world_size == 8 and (local_experts, top_k) == (16, 3):
            target_ctx = cached_context(group, 48, 6)
            if (
                target_ctx is not None
                and target_ctx.relay_profile
                and getattr(target_ctx, "slab_bases", None)
                and getattr(target_ctx, "slab_bytes", 0)
            ):
                profile = target_ctx.relay_profile
                shared_slabs = (target_ctx.slab_bases, target_ctx.slab_bytes)
            else:
                profile = ""
        else:
            profile = ""
        try:
            ctx = cls(
                group,
                local_experts,
                top_k,
                relay_profile=profile,
                shared_slabs=shared_slabs,
                vllm_config=vllm_config,
            )
            if profile:
                # Direct and relay use incompatible slab layouts and sequence counters.
                try:
                    ctx.direct = cls(
                        group, local_experts, top_k, vllm_config=vllm_config
                    )
                except _PeerInitializationError as exc:
                    logger.warning("Small EP8 batches will use collectives: %s", exc)
            return ctx
        except _PeerInitializationError as exc:
            if profile:
                role = "Draft" if shared_slabs is not None else "Target"
                logger.info(
                    "EP8 %s relay unavailable, falling back to direct P2P: %s",
                    role,
                    exc,
                )
                try:
                    return cls(group, local_experts, top_k, vllm_config=vllm_config)
                except _PeerInitializationError as direct_exc:
                    exc = direct_exc
            logger.info("CQ EP P2P unavailable, using collective dispatch: %s", exc)
            return None

    def __init__(
        self,
        group,
        local_experts: int,
        top_k: int,
        *,
        relay_profile="",
        shared_slabs=None,
        vllm_config=None,
    ):
        self.pg = getattr(group, "cpu_group", group)
        self.my_rank = int(
            group.rank_in_group
            if hasattr(group, "rank_in_group")
            else dist.get_rank(self.pg)
        )
        self.world_size = int(
            group.world_size
            if hasattr(group, "world_size")
            else dist.get_world_size(self.pg)
        )
        if not 2 <= self.world_size <= 16:
            raise ValueError(f"Invalid EP P2P world_size: {self.world_size}")
        self.ops = _load_ops(self.world_size, vllm_config)
        if self.ops is None:
            raise RuntimeError("CQ EP P2P is disabled")
        self.local_experts = int(local_experts)
        self.top_k = int(top_k)
        self.dev_idx = torch.cuda.current_device()
        self.device = torch.device(f"cuda:{self.dev_idx}")
        self.relay_profile = relay_profile
        self.disp_max_tok, self.owner_max_tok, self.relay_max_rows = _local_comm_caps(
            self.world_size, self.top_k
        )
        self.direct = None
        self._owns_slabs = shared_slabs is None
        self._closed = False
        self._alloc_records: list[tuple[int, int, int, int]] = []
        self.slab_bytes = 0
        self.bank_counter = 0
        self.ag_bank_counter = 0

        try:
            if shared_slabs is not None:
                caps_meta = self._run_init_stage(
                    "negotiating comm limits",
                    lambda: (
                        self.disp_max_tok,
                        self.owner_max_tok,
                        self.relay_max_rows,
                    ),
                )
                self._apply_negotiated_caps(caps_meta)
                slab_bases, slab_bytes = shared_slabs
                self._run_init_stage(
                    "initializing shared relay table",
                    self._init_table_from_bases,
                    list(slab_bases),
                    int(slab_bytes),
                )
            else:
                meta = self._run_init_stage("allocating local slab", self._alloc_local)
                self._run_init_stage(
                    "importing peers and initializing the table",
                    self._import_and_init_table,
                    meta,
                )
        except BaseException:
            self.close()
            raise

    def _run_init_stage(self, stage, run, *args):
        result, error = None, None
        try:
            result = run(*args)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        all_results = [None] * self.world_size
        dist.all_gather_object(all_results, (result, error), group=self.pg)
        for rank, (_, failure) in enumerate(all_results):
            if failure is not None:
                raise _PeerInitializationError(f"{stage}, rank {rank}: {failure}")
        return [value for value, _ in all_results]

    def _alloc_local(self):
        # Report the veto through the existing initialization vote: a local
        # early return would strand peers in the slab-handle exchange.
        if settings.DSV41_FORCE_COLLECTIVE_EP:
            raise _PeerInitializationError("DSV41_FORCE_COLLECTIVE_EP requested")
        kwargs = {"relay": True} if self.relay_profile else {}
        dptr, fd, size, handle = self.ops.alloc_cumem_slab(
            self.world_size, self.dev_idx, **kwargs
        )
        self._alloc_records.append((dptr, size, handle, fd))
        return (
            os.getpid(),
            fd,
            size,
            self.relay_profile,
            (self.disp_max_tok, self.owner_max_tok, self.relay_max_rows),
        )

    def _apply_negotiated_caps(self, caps_list):
        if not caps_list:
            return
        self.disp_max_tok = min(int(c[0]) for c in caps_list)
        self.owner_max_tok = min(int(c[1]) for c in caps_list)
        self.relay_max_rows = min(int(c[2]) for c in caps_list)

    def _import_and_init_table(self, meta):
        slab_bases = []
        if any(m[3] != self.relay_profile for m in meta):
            raise ValueError("EP8 relay profile differs across ranks")
        peer_caps = [m[4] for m in meta if len(m) >= 5 and m[4] is not None]
        if len(peer_caps) == len(meta):
            self._apply_negotiated_caps(peer_caps)
        for rank, entry in enumerate(meta):
            pid, fd, size = entry[0], entry[1], entry[2]
            if rank == self.my_rank:
                dptr = self._alloc_records[0][0]
            else:
                dptr, handle = self.ops.import_cumem_slab(pid, fd, size, self.dev_idx)
                self._alloc_records.append((dptr, size, handle, -1))
            slab_bases.append(dptr)
        self._init_table_from_bases(slab_bases, min(m[2] for m in meta))

    def _init_table_from_bases(self, slab_bases: list[int], slab_bytes: int):
        self.slab_bases = slab_bases
        self.slab_bytes = int(slab_bytes)
        max_glob = self.world_size * _MAX_LOCAL_TOKENS
        table_bytes = int(self.ops.peer_table_bytes())
        self.hit_masks = [
            torch.zeros((_MAX_LOCAL_TOKENS,), dtype=torch.int32, device=self.device)
            for _ in range(_NUM_BANKS)
        ]
        self.scratch_bits = [
            torch.zeros((16 * 8,), dtype=torch.int32, device=self.device)
            for _ in range(_NUM_BANKS)
        ]
        self.active_toks = [
            torch.zeros((max_glob,), dtype=torch.int32, device=self.device)
            for _ in range(_NUM_BANKS)
        ]
        self.num_arrived = [
            torch.zeros((1,), dtype=torch.int32, device=self.device)
            for _ in range(_NUM_BANKS)
        ]
        self.table_buf = torch.zeros(
            (table_bytes + 256,), dtype=torch.uint8, device=self.device
        )
        if self.world_size * self.local_experts == 384 and self.local_experts <= 64:
            id_meta = torch.full(
                (384,),
                (1 << 10) | (15 << 6) | 63,
                dtype=torch.int32,
                device=self.device,
            )
            s_e = self.my_rank * self.local_experts
            for i in range(self.local_experts):
                id_meta[s_e + i] = (1 << 10) | i
            self.id_eplb_meta: torch.Tensor | None = id_meta
        else:
            self.id_eplb_meta = None
        kwargs = {}
        if self.relay_profile:
            kwargs = dict(relay_profile=self.relay_profile, slab_bytes=self.slab_bytes)
        args = (
            slab_bases,
            [int(t.data_ptr()) for t in self.hit_masks],
            [int(t.data_ptr()) for t in self.scratch_bits],
            [int(t.data_ptr()) for t in self.active_toks],
            [int(t.data_ptr()) for t in self.num_arrived],
            self.my_rank,
            self.world_size,
        )
        self.ops.init_peer_table_from_slabs(
            self.table_buf, *args, self.local_experts, self.top_k, **kwargs
        )
        torch.cuda.synchronize(self.device)
        if self.relay_profile and self.my_rank == 0:
            if self._owns_slabs:
                logger.info("EP8 Target relay %s initialized", self.relay_profile)
            else:
                logger.info(
                    "EP8 Draft relay %s initialized (shared 0-byte slab)",
                    self.relay_profile,
                )
        self.bank_counter = 0
        self.ag_bank_counter = 0
        atexit.register(self.close)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        key = (self.pg, self.dev_idx, self.local_experts, self.top_k)
        if _STATES.get(key) is self:
            del _STATES[key]
        atexit.unregister(self.close)
        if getattr(self, "_owns_slabs", True) and getattr(self, "slab_bases", None):
            for other in list(_STATES.values()):
                if (
                    other is not self
                    and not getattr(other, "_owns_slabs", True)
                    and getattr(other, "slab_bases", None) == self.slab_bases
                ):
                    other.close()
        if getattr(self, "direct", None) is not None:
            self.direct.close()
            self.direct = None
        if self._alloc_records:
            with torch.cuda.device(self.device):
                with contextlib.suppress(Exception):
                    torch.cuda.synchronize(self.device)
                for record in reversed(self._alloc_records):
                    with contextlib.suppress(Exception):
                        self.ops.release_cumem_slab(*record)
        self._alloc_records.clear()
        for attr in (
            "table_buf",
            "hit_masks",
            "scratch_bits",
            "active_toks",
            "num_arrived",
            "id_eplb_meta",
            "slab_bases",
        ):
            self.__dict__.pop(attr, None)

    def next_bank(self) -> int:
        b = self.bank_counter & (_NUM_BANKS - 1)
        self.bank_counter += 1
        return b

    def next_ag_bank(self) -> int:
        b = self.ag_bank_counter & (_NUM_BANKS - 1)
        self.ag_bank_counter += 1
        return b

    def relay_allgather(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        self.ops.relay_allgather(src, dst, self.table_buf, self.next_ag_bank())

    def dispatch_expand(self, local_packet: torch.Tensor, bank: int):
        return self.ops.dispatch_expand(
            local_packet,
            self.table_buf,
            bank,
            self.world_size,
            self.local_experts,
            self.top_k,
        )

    def dispatch_expand_owner(self, local_packet: torch.Tensor, bank: int):
        return self.ops.dispatch_expand_owner(
            local_packet,
            self.table_buf,
            bank,
            self.world_size,
            self.local_experts,
            self.top_k,
        )

    def prepare_eplb_owner(
        self,
        gathered_packet: torch.Tensor,
        eplb_meta: torch.Tensor,
        eplb_hist: torch.Tensor | None,
        bank: int,
        rows_per_rank: int,
        num_slots: int,
    ):
        return self.ops.prepare_moe_eplb_owner(
            gathered_packet,
            eplb_meta,
            eplb_hist,
            self.table_buf,
            bank,
            rows_per_rank,
            num_slots,
        )

    def owner_w2_and_finish(
        self,
        inter_q: torch.Tensor,
        inter_s: torch.Tensor,
        row_weights: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        layout: torch.Tensor,
        owner_rows: torch.Tensor,
        local_packet: torch.Tensor,
        bank: int,
        rows_per_rank: int,
        routed_scale: float,
        shared_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.ops.owner_w2_and_finish(
            inter_q,
            inter_s,
            row_weights,
            w2_weight,
            w2_scale,
            layout,
            owner_rows,
            local_packet,
            self.table_buf,
            bank,
            rows_per_rank,
            self.world_size,
            self.top_k,
            float(routed_scale),
            shared_out,
        )

    def combine(
        self,
        w2_out: torch.Tensor,
        offsets: torch.Tensor,
        packed_to_row: torch.Tensor,
        packed_weights: torch.Tensor,
        bank: int,
        rows_per_rank: int,
        routed_scale: float,
        shared_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.ops.combine(
            w2_out,
            offsets,
            packed_to_row,
            packed_weights,
            self.table_buf,
            bank,
            rows_per_rank,
            float(routed_scale),
            shared_out,
            self.top_k,
        )


_RELAY_AG_MAX_BYTES = 409600


def relay_allgather_context(
    group,
    nbytes: int,
    max_bytes: int = _RELAY_AG_MAX_BYTES,
) -> EpP2PContext | None:
    if (
        not _STATES
        or getattr(group, "world_size", 0) != 8
        or nbytes <= 0
        or nbytes > max_bytes
        or (nbytes & 3) != 0
    ):
        return None
    ctx = cached_context(group, 48, 6)
    if ctx is None or not ctx.relay_profile or not hasattr(ctx.ops, "relay_allgather"):
        return None
    return ctx


def try_relay_allgather(
    group,
    src: torch.Tensor,
    dst: torch.Tensor,
    max_bytes: int = _RELAY_AG_MAX_BYTES,
) -> bool:
    nbytes = int(src.nbytes)
    ctx = relay_allgather_context(group, nbytes, max_bytes=max_bytes)
    if (
        ctx is None
        or not src.is_cuda
        or not dst.is_cuda
        or src.device != dst.device
        or not src.is_contiguous()
        or not dst.is_contiguous()
        or int(dst.nbytes) != nbytes * 8
        or (src.data_ptr() & 3) != 0
        or (dst.data_ptr() & 3) != 0
    ):
        return False
    ctx.relay_allgather(src, dst)
    return True


def cached_context(group, local_experts: int, top_k: int):
    pg = getattr(group, "cpu_group", group)
    return _STATES.get((pg, torch.cuda.current_device(), local_experts, top_k))


def close_group_contexts(group, device_index: int) -> None:
    pg = getattr(group, "cpu_group", group)
    matches = [
        context
        for (owner, device, _, _), context in list(_STATES.items())
        if owner is pg and device == device_index
    ]
    # Close contexts that borrow another context's slabs before releasing the slabs.
    matches.sort(key=lambda ctx: getattr(ctx, "_owns_slabs", True))
    for context in matches:
        context.close()


def get_ep_p2p_context(
    group,
    local_experts: int,
    top_k: int,
    *,
    vllm_config=None,
) -> EpP2PContext | None:
    ctx = cached_context(group, local_experts, top_k)
    if (
        ctx is None
        and _load_ops(getattr(group, "world_size", None), vllm_config) is not None
    ):
        ctx = (
            EpP2PContext.try_create(group, local_experts, top_k)
            if vllm_config is None
            else EpP2PContext.try_create(
                group, local_experts, top_k, vllm_config=vllm_config
            )
        )
        if ctx is not None:
            _STATES[(ctx.pg, ctx.dev_idx, local_experts, top_k)] = ctx
    return ctx


def try_run_ep_p2p_moe(
    runner,
    prebuilt_packet: torch.Tensor | None,
    shared_w2_input: torch.Tensor | None,
    shared_experts_input,
    schedule_shared: bool,
    sizes: list[int],
):
    if not _STATES:
        return None
    if (
        prebuilt_packet is None
        or prebuilt_packet.ndim != 2
        or prebuilt_packet.size(1) != 5184
        or not prebuilt_packet.is_contiguous()
    ):
        return None
    rows = int(prebuilt_packet.size(0))
    top_k = int(runner.router.top_k)
    if top_k not in (3, 6) or len(sizes) < 2:
        return None
    expected_global_exp = 384 if top_k == 6 else 128
    moe_config = getattr(runner, "moe_config", None)
    moe_parallel_config = getattr(moe_config, "moe_parallel_config", None)
    if (
        rows <= 0
        or any(int(n) != rows for n in sizes)
        or getattr(runner.router, "capture_fn", None) is not None
        or getattr(moe_parallel_config, "enable_eplb", False)
        or getattr(runner, "_needs_pcp_dispatch_combine", False)
    ):
        return None

    layer = runner.routed_experts
    method = runner._quant_method
    if (
        layer.global_num_experts != expected_global_exp
        or not (1 <= layer.local_num_experts <= 64)
        or layer.w13_input_scale is not None
    ):
        return None

    from vllm.distributed import get_dp_group

    dp_group = get_dp_group()
    ctx = cached_context(dp_group, int(layer.local_num_experts), top_k)
    if ctx is None:
        return None

    relay = False
    if len(sizes) == 8:
        relay_max = (
            int(ctx.relay_max_rows)
            if hasattr(ctx, "relay_max_rows")
            else _relay_max_rows()
        )
        path = _ep8_path(top_k, rows, _relay_profile(8), max_rows=relay_max)
        if not path:
            return None
        relay = path == "relay"
        disp_max_tok = owner_max_tok = max_handled_tok = relay_max if relay else 24
        if ctx.relay_profile and not relay:
            ctx = ctx.direct
        if ctx is None or bool(ctx.relay_profile) != relay:
            return None
    else:
        if hasattr(ctx, "disp_max_tok") and hasattr(ctx, "owner_max_tok"):
            disp_max_tok = int(ctx.disp_max_tok)
            owner_max_tok = int(ctx.owner_max_tok)
        else:
            default_disp, default_owner, _ = _local_comm_caps(len(sizes), top_k)
            disp_max_tok = int(getattr(ctx, "disp_max_tok", default_disp))
            owner_max_tok = int(getattr(ctx, "owner_max_tok", default_owner))
        max_handled_tok = max(disp_max_tok, owner_max_tok)
    if rows > max_handled_tok:
        return None

    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.nn_moe import (
        _get_ilu_output_scale,
        unpad_tensor,
    )

    if top_k == 3:
        if getattr(layer, "swiglu_limit", None) != 10:
            return None
        n_local = int(layer.local_num_experts)
        w13 = layer.w13_weight
        w2 = layer.w2_weight
        use_panels = w13.ndim == 4 and w2.ndim == 4
        if use_panels:
            if tuple(w13.shape) != (n_local, 9, 5120, 256) or tuple(w2.shape) != (
                n_local,
                10,
                2304,
                256,
            ):
                return None
        else:
            if tuple(w13.shape) != (n_local, 5120, 2304) or tuple(w2.shape) != (
                n_local,
                2304,
                2560,
            ):
                return None

        if relay and (not use_panels or n_local != 16):
            return None
        use_owner_draft = use_panels and rows <= owner_max_tok
        bank = ctx.next_bank()
        dev = prebuilt_packet.device
        main = torch.cuda.current_stream(dev)
        side = _side_stream(dev)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            if use_owner_draft:
                act, a_scale, group_layout, owner_rows, row_weights, valid_rows = (
                    ctx.dispatch_expand_owner(prebuilt_packet, bank)
                )
            else:
                act, a_scale, group_layout, offsets, p2r, pw, valid_rows = (
                    ctx.dispatch_expand(prebuilt_packet, bank)
                )
            prebuilt_packet.record_stream(side)

        sh_stream = (
            runner._shared_experts.begin_dispatch(
                shared_w2_input
                if shared_w2_input is not None
                else shared_experts_input,
                overlap=runner._ag_shared_overlap_enabled,
            )
            if schedule_shared
            else None
        )

        main.wait_stream(side)
        if use_owner_draft:
            for t in (act, a_scale, group_layout, owner_rows, row_weights, valid_rows):
                t.record_stream(main)
        else:
            for t in (act, a_scale, group_layout, offsets, p2r, pw, valid_rows):
                t.record_stream(main)

        swap = getattr(dp_group, "_cq_swap", None)
        if (
            swap is not None
            and getattr(layer, "_eplb_meta", None) is None
            and torch.cuda.is_current_stream_capturing()
        ):
            swap.capture_draft(rows, runner, group_layout)

        cap_rows = int(act.size(0))
        w13_out = torch.empty((cap_rows, 4608), dtype=torch.bfloat16, device=dev)
        inter_q = torch.empty((cap_rows, 2304), dtype=torch.int8, device=dev)
        inter_s = torch.empty((cap_rows,), dtype=torch.float32, device=dev)
        global_exp = int(getattr(layer, "global_num_experts", 128))
        _call_grouped_16(
            routed_expert.draft_grouped_w13_16,
            act,
            a_scale,
            w13,
            layer.w13_weight_scale.view(n_local, 4608),
            group_layout,
            w13_out,
            cap_rows,
            use_panels,
            -1,
            global_experts=global_exp,
        )
        routed_expert.draft_routed_swiglu_2304(
            w13_out, valid_rows, inter_q, inter_s, cap_rows, -1
        )
        if use_owner_draft:
            fused_sh = None
            if schedule_shared:
                fused_sh = runner._shared_experts.end_dispatch(sh_stream)
                schedule_shared = False
            routed_out = ctx.owner_w2_and_finish(
                inter_q,
                inter_s,
                row_weights,
                w2,
                layer.w2_weight_scale,
                group_layout,
                owner_rows,
                prebuilt_packet,
                bank,
                rows,
                _get_ilu_output_scale(layer),
                fused_sh,
            )
        else:
            w2_out = torch.empty((cap_rows, 5120), dtype=torch.bfloat16, device=dev)
            _call_grouped_16(
                routed_expert.draft_grouped_w2_16,
                inter_q,
                inter_s,
                w2,
                layer.w2_weight_scale.view(n_local, 5120),
                group_layout,
                w2_out,
                cap_rows,
                use_panels,
                -1,
                global_experts=global_exp,
            )
            routed_out = ctx.combine(
                w2_out,
                offsets,
                p2r,
                pw,
                bank,
                rows,
                _get_ilu_output_scale(layer),
                None,
            )
        shared_output = (
            runner._shared_experts.end_dispatch(sh_stream) if schedule_shared else None
        )
        if shared_output is not None:
            return shared_output, routed_out
        return routed_out

    n_local = int(layer.local_num_experts)
    has_panel_w2 = layer.w2_weight.ndim == 4 and tuple(layer.w2_weight.shape) == (
        n_local,
        10,
        2304,
        256,
    )
    if relay and (
        not has_panel_w2
        or n_local != 48
        or getattr(layer, "_eplb_meta", None) is not None
    ):
        return None
    use_owner_w2 = has_panel_w2 and rows <= owner_max_tok
    if rows > disp_max_tok:
        if not use_owner_w2 or prebuilt_packet.data_ptr() % 64 != 0:
            return None
        if getattr(layer, "_eplb_meta", None) is None and ctx.id_eplb_meta is None:
            return None
        if len(sizes) != dp_group.world_size:
            return None

    bank = ctx.next_bank()
    dev = prebuilt_packet.device
    main = torch.cuda.current_stream(dev)
    side = _side_stream(dev)
    side.wait_stream(main)

    if rows <= disp_max_tok:
        w13_w, w13_s = layer.w13_weight, layer.w13_weight_scale
        w2_w, w2_s = layer.w2_weight, layer.w2_weight_scale
        with torch.cuda.stream(side):
            if use_owner_w2:
                act, a_scale, group_layout, owner_rows, row_weights, valid_rows = (
                    ctx.dispatch_expand_owner(prebuilt_packet, bank)
                )
            else:
                act, a_scale, group_layout, offsets, p2r, pw, valid_rows = (
                    ctx.dispatch_expand(prebuilt_packet, bank)
                )
            prebuilt_packet.record_stream(side)

        sh_stream = (
            runner._shared_experts.begin_dispatch(
                shared_w2_input
                if shared_w2_input is not None
                else shared_experts_input,
                overlap=runner._ag_shared_overlap_enabled,
            )
            if schedule_shared
            else None
        )

        main.wait_stream(side)
        if use_owner_w2:
            for t in (act, a_scale, group_layout, owner_rows, row_weights, valid_rows):
                t.record_stream(main)
        else:
            for t in (act, a_scale, group_layout, offsets, p2r, pw, valid_rows):
                t.record_stream(main)
    else:
        with torch.cuda.stream(side):
            gathered = dp_group.all_gatherv(prebuilt_packet, dim=0, sizes=sizes)
            prebuilt_packet.record_stream(side)

        sh_stream = (
            runner._shared_experts.begin_dispatch(
                shared_w2_input
                if shared_w2_input is not None
                else shared_experts_input,
                overlap=runner._ag_shared_overlap_enabled,
            )
            if schedule_shared
            else None
        )

        main.wait_stream(side)
        gathered.record_stream(main)
        if getattr(layer, "_eplb_meta", None) is not None:
            eplb_slots = int(layer._eplb_w13.shape[0])
            act, a_scale, group_layout, owner_rows, row_weights, valid_rows = (
                ctx.prepare_eplb_owner(
                    gathered, layer._eplb_meta, layer._eplb_hist, bank, rows, eplb_slots
                )
            )
            w13_w, w13_s = layer._eplb_w13, layer._eplb_s13
            w2_w, w2_s = layer._eplb_w2, layer._eplb_s2
        else:
            act, a_scale, group_layout, owner_rows, row_weights, valid_rows = (
                ctx.prepare_eplb_owner(
                    gathered, ctx.id_eplb_meta, None, bank, rows, n_local
                )
            )
            w13_w, w13_s = layer.w13_weight, layer.w13_weight_scale
            w2_w, w2_s = layer.w2_weight, layer.w2_weight_scale
        for t in (act, a_scale, group_layout, owner_rows, row_weights, valid_rows):
            t.record_stream(main)

    swap = getattr(dp_group, "_cq_swap", None)
    if swap is not None and torch.cuda.is_current_stream_capturing():
        swap.capture(rows, runner, group_layout)
    cap_rows = int(act.size(0))
    if w13_w.ndim == 4:
        w13_out = routed_expert.moe_grouped_w13(
            act, a_scale.view(-1), group_layout, w13_w, w13_s.view(w13_w.shape[0], -1)
        )
    else:
        w13_out = method._group_gemm(
            method.gemm1_info,
            act,
            a_scale,
            w13_w,
            w13_s,
            group_layout,
            cap_rows,
            torch.bfloat16,
        )
    if (
        layer.w2_input_scale is None
        and getattr(layer, "swiglu_limit", None) == 10
        and layer.activation.value in ("silu", "swiglu")
        and w13_out.shape == (cap_rows, 4608)
        and w13_out.is_contiguous()
        and w13_out.data_ptr() % 8 == 0
    ):
        inter_q, inter_s = routed_expert.routed_swiglu_quant(w13_out, valid_rows)
    else:
        inter_q, inter_s = method._activation_and_quant(
            layer=layer,
            input=w13_out,
            sorted_token_ids=None,
            output_format=0,
            check_valid=True,
            expand_tokens_gpu=valid_rows,
        )

    out_scale = _get_ilu_output_scale(layer)
    if use_owner_w2:
        routed_out = ctx.owner_w2_and_finish(
            inter_q,
            inter_s,
            row_weights,
            w2_w,
            w2_s,
            group_layout,
            owner_rows,
            prebuilt_packet,
            bank,
            rows,
            out_scale,
            None,
        )
    else:
        if w2_w.ndim == 4:
            w2_out = routed_expert.moe_grouped_w2(
                inter_q,
                inter_s.view(-1),
                group_layout,
                w2_w,
                w2_s.view(w2_w.shape[0], -1),
            )
        else:
            w2_out = method._group_gemm(
                method.gemm2_info,
                inter_q,
                inter_s,
                w2_w,
                w2_s,
                group_layout,
                cap_rows,
                torch.bfloat16,
            )
            w2_out = unpad_tensor(w2_out, method.gemm2_info.get_n(), contiguous=False)
        routed_out = ctx.combine(w2_out, offsets, p2r, pw, bank, rows, out_scale, None)
    shared_output = (
        runner._shared_experts.end_dispatch(sh_stream) if schedule_shared else None
    )
    if shared_output is not None:
        return shared_output, routed_out
    return routed_out
