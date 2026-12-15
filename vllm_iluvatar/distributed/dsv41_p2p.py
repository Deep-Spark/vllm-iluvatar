# SPDX-License-Identifier: Apache-2.0
"""Intra-node CUMEM P2P slab lifecycle for DeepSeek-V4.1 sparse EP combine and TP2 AR+mHC."""

from __future__ import annotations

import atexit
import os

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from vllm_iluvatar import envs as ilu_envs

logger = init_logger(__name__)

_P2P_CTX_CACHE: dict[int, object] = {}


class _SparseP2pContext:
    """Owns per-rank CUMEM P2P slabs and peer table for an intra-node EP group."""

    def __init__(self, ep_group, tp_group) -> None:
        self.ep_group = ep_group
        self.pg = getattr(ep_group, "cpu_group", ep_group)
        self.my_rank = int(ep_group.rank_in_group)
        self.world_size = int(ep_group.world_size)
        self._alloc_records: list[tuple[int, int, int, int]] = []
        self._closed = False

        try:
            peers = self._run_init_phase(self._allocate_local_slab, ep_group, tp_group)
            self._run_init_phase(self._map_peer_slabs, peers)
        except Exception:
            self.close()
            raise
        atexit.register(self.close)

    def _run_init_phase(self, fn, *args):
        # All ranks must enter the same CPU collective even if local CUDA work fails.
        try:
            local = (fn(*args), None)
        except Exception as exc:
            local = (None, f"{type(exc).__name__}: {exc}")
        results = [None] * self.world_size
        dist.all_gather_object(results, local, group=self.pg)
        for rank, (_, error) in enumerate(results):
            if error is not None:
                raise RuntimeError(f"{fn.__name__} failed on EP rank {rank}: {error}")
        return [value for value, _ in results]

    def _allocate_local_slab(self, ep_group, tp_group):
        from dsv41_kernels.ivcore30 import ep_comm

        if not hasattr(ep_comm, "sparse_p2p_combine"):
            raise RuntimeError("dsv41_kernels lacks sparse_p2p_combine")
        self.ops = ep_comm
        self.dev_idx = torch.cuda.current_device()
        self.device = torch.device("cuda", self.dev_idx)
        # Verify TP partner matches my_rank ^ 1 in ep_group ordering.
        ep_ranks = list(ep_group.ranks)
        tp_ranks = set(tp_group.ranks)
        partner_global = ep_ranks[self.my_rank ^ 1]
        if partner_global not in tp_ranks:
            raise RuntimeError(
                f"EP/TP rank layout mismatch: ep_ranks={ep_ranks}, tp_ranks={tp_ranks}"
            )

        dptr, alloc_sz, handle, share_fd = ep_comm.sparse_p2p_alloc_cumem_slab(
            self.dev_idx
        )
        self._alloc_records.append(
            (int(dptr), int(alloc_sz), int(handle), int(share_fd))
        )
        return os.getpid(), int(share_fd), int(alloc_sz)

    def _map_peer_slabs(self, peers):
        slab_bases = [0] * self.world_size
        for r, (p_pid, p_fd, p_sz) in enumerate(peers):
            if r == self.my_rank:
                slab_bases[r] = self._alloc_records[0][0]
            else:
                rem_dptr, rem_h = self.ops.sparse_p2p_import_cumem_slab(
                    p_pid, p_fd, p_sz, self.dev_idx
                )
                slab_bases[r] = int(rem_dptr)
                self._alloc_records.append((int(rem_dptr), int(p_sz), int(rem_h), -1))

        self.table_buf = torch.empty(
            self.ops.sparse_p2p_peer_table_bytes(),
            dtype=torch.uint8,
            device=self.device,
        )
        self.ops.sparse_p2p_init_peer_table(
            self.table_buf, slab_bases, self.my_rank, self.world_size
        )
        torch.cuda.synchronize(self.device)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for dptr, sz, h, fd in reversed(self._alloc_records):
            try:
                self.ops.sparse_p2p_release_cumem_slab(dptr, sz, h, fd)
            except Exception:
                logger.exception("Failed to release V4.1 P2P slab")
        self._alloc_records.clear()


def get_dsv41_p2p_table(*, allow_init: bool = False) -> torch.Tensor | None:
    """Return initialized SparseP2pPeerTable buffer for the current EP group, or None."""
    if (
        not ilu_envs.VLLM_ILU_V41_P2P_SPARSE_COMBINE
        and not ilu_envs.VLLM_ILU_V41_P2P_TP2_AR_MHC
    ):
        return None
    try:
        from vllm.distributed import get_ep_group, get_tp_group
        from vllm.distributed.parallel_state import in_the_same_node_as

        ep_group = get_ep_group()
        tp_group = get_tp_group()
    except Exception:
        return None
    key = id(ep_group)
    cached = _P2P_CTX_CACHE.get(key)
    if cached is not None:
        return None if cached is False else cached.table_buf
    if not allow_init or torch.cuda.is_current_stream_capturing():
        return None
    if ep_group.world_size < 2 or ep_group.world_size > 16 or tp_group.world_size != 2:
        _P2P_CTX_CACHE[key] = False
        return None
    try:
        pg = getattr(ep_group, "cpu_group", ep_group)
        if not all(in_the_same_node_as(pg)):
            _P2P_CTX_CACHE[key] = False
            return None
        ctx = _SparseP2pContext(ep_group, tp_group)
        _P2P_CTX_CACHE[key] = ctx
        logger.info_once(
            "V4.1 sparse P2P CUMEM slab initialized: ep_world=%d tp_world=%d",
            ep_group.world_size,
            tp_group.world_size,
        )
        return ctx.table_buf
    except Exception as exc:
        logger.warning("V4.1 sparse P2P init failed, falling back to NCCL: %s", exc)
        _P2P_CTX_CACHE[key] = False
        return None
