# SPDX-License-Identifier: Apache-2.0
"""Direct IXLink CUMEM Sparse Dispatch + Pre-Reduced / Quad / Hybrid Combine for EP8/EP16."""

from __future__ import annotations

import atexit
import contextlib
import os
from functools import cache, lru_cache

import torch
from dsv41_kernels.ivcore30 import ep_comm, routed_expert

_STATES: dict[tuple[object, int, int, int], EpP2PContext] = {}
_NUM_BANKS = 4
_MAX_LOCAL_TOKENS = 256


@cache
def _side_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


@lru_cache(maxsize=1)
def load_ep_p2p_ops():
    return ep_comm


class EpP2PContext:
    @classmethod
    def try_create(cls, group, local_experts: int, top_k: int) -> EpP2PContext | None:
        import torch.distributed as dist

        ops = load_ep_p2p_ops()
        if ops is None:
            return None
        pg = group.cpu_group if hasattr(group, "cpu_group") else group
        try:
            from vllm.distributed.parallel_state import in_the_same_node_as

            if not all(in_the_same_node_as(pg)):
                return None
        except ImportError:
            pass

        my_rank = int(
            group.rank_in_group
            if hasattr(group, "rank_in_group")
            else dist.get_rank(group)
        )
        world_size = int(
            group.world_size
            if hasattr(group, "world_size")
            else dist.get_world_size(group)
        )
        dev_idx = torch.cuda.current_device()

        local_rec: tuple[int, int, int, int] | None = None
        try:
            dptr, share_fd, alloc_sz, handle = ops.alloc_cumem_slab(world_size, dev_idx)
            local_rec = (int(dptr), int(alloc_sz), int(handle), int(share_fd))
            my_meta = (os.getpid(), int(share_fd), int(alloc_sz), None)
        except Exception as exc:
            my_meta = (os.getpid(), -1, 0, str(exc))

        gathered_meta = [None] * world_size
        dist.all_gather_object(gathered_meta, my_meta, group=pg)
        if any(m[3] is not None for m in gathered_meta):
            if local_rec is not None:
                with contextlib.suppress(Exception):
                    ops.release_cumem_slab(*local_rec)
            return None

        slab_bases: list[int] = []
        alloc_records: list[tuple[int, int, int, int]] = []
        import_err: str | None = None
        try:
            assert local_rec is not None
            for r in range(world_size):
                if r == my_rank:
                    slab_bases.append(local_rec[0])
                    alloc_records.append(local_rec)
                else:
                    p_pid, p_fd, p_sz, _ = gathered_meta[r]
                    rem_ptr, rem_handle = ops.import_cumem_slab(
                        int(p_pid), int(p_fd), int(p_sz), dev_idx
                    )
                    slab_bases.append(int(rem_ptr))
                    alloc_records.append((int(rem_ptr), int(p_sz), int(rem_handle), -1))
        except Exception as exc:
            import_err = str(exc)

        import_errs = [None] * world_size
        dist.all_gather_object(import_errs, import_err, group=pg)
        if any(e is not None for e in import_errs):
            if local_rec is not None and local_rec not in alloc_records:
                alloc_records.append(local_rec)
            for dptr, sz, h, fd in reversed(alloc_records):
                with contextlib.suppress(Exception):
                    ops.release_cumem_slab(dptr, sz, h, fd)
            return None

        return cls(
            group,
            local_experts,
            top_k,
            _preallocated=(local_rec, slab_bases, alloc_records),
        )

    def __init__(self, group, local_experts: int, top_k: int, *, _preallocated=None):
        import torch.distributed as dist

        ops = load_ep_p2p_ops()
        if ops is None:
            raise RuntimeError("dsv41_kernels.ivcore30.ep_comm is not loaded")
        self.ops = ops
        self.my_rank = int(
            group.rank_in_group
            if hasattr(group, "rank_in_group")
            else dist.get_rank(group)
        )
        self.world_size = int(
            group.world_size
            if hasattr(group, "world_size")
            else dist.get_world_size(group)
        )
        self.pg = group.cpu_group if hasattr(group, "cpu_group") else group
        self.local_experts = int(local_experts)
        self.top_k = int(top_k)
        self.dev_idx = torch.cuda.current_device()
        self.device = torch.device(f"cuda:{self.dev_idx}")
        self._closed = False

        max_glob = self.world_size * _MAX_LOCAL_TOKENS
        table_bytes = int(ops.peer_table_bytes())

        if _preallocated is None:
            dptr, share_fd, alloc_sz, handle = ops.alloc_cumem_slab(
                self.world_size, self.dev_idx
            )
            self.my_slab_ptr = int(dptr)
            self.my_share_fd = int(share_fd)
            self.alloc_sz = int(alloc_sz)
            self._alloc_records: list[tuple[int, int, int, int]] = []
        else:
            local_rec, slab_bases, alloc_records = _preallocated
            self.my_slab_ptr, self.alloc_sz, _, self.my_share_fd = local_rec
            self._alloc_records = alloc_records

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
        self.dense_rs_buf = torch.empty(
            (max_glob, 5120), dtype=torch.bfloat16, device=self.device
        )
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
        torch.cuda.synchronize(self.device)

        if _preallocated is None:
            my_meta = (os.getpid(), self.my_share_fd, self.alloc_sz)
            gathered_meta = [None] * self.world_size
            dist.all_gather_object(gathered_meta, my_meta, group=self.pg)

            slab_bases = []
            for r in range(self.world_size):
                if r == self.my_rank:
                    slab_bases.append(self.my_slab_ptr)
                    self._alloc_records.append(
                        (self.my_slab_ptr, self.alloc_sz, int(handle), self.my_share_fd)
                    )
                else:
                    p_pid, p_fd, p_sz = gathered_meta[r]
                    rem_ptr, rem_handle = ops.import_cumem_slab(
                        int(p_pid), int(p_fd), int(p_sz), self.dev_idx
                    )
                    slab_bases.append(int(rem_ptr))
                    self._alloc_records.append(
                        (int(rem_ptr), int(p_sz), int(rem_handle), -1)
                    )
        self.slab_bases = slab_bases

        ops.init_peer_table_from_slabs(
            self.table_buf,
            slab_bases,
            [int(t.data_ptr()) for t in self.hit_masks],
            [int(t.data_ptr()) for t in self.scratch_bits],
            [int(t.data_ptr()) for t in self.active_toks],
            [int(t.data_ptr()) for t in self.num_arrived],
            self.my_rank,
            self.world_size,
            self.local_experts,
            self.top_k,
        )
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.pg)
        self.bank_counter = 0
        atexit.register(self.close)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        key = (self.pg, self.dev_idx, self.local_experts, self.top_k)
        if _STATES.get(key) is self:
            del _STATES[key]
        atexit.unregister(self.close)
        with contextlib.suppress(Exception):
            torch.cuda.synchronize(self.device)
        for dptr, sz, h, fd in reversed(self._alloc_records):
            with contextlib.suppress(Exception):
                self.ops.release_cumem_slab(dptr, sz, h, fd)
        self._alloc_records.clear()

    def next_bank(self) -> int:
        b = self.bank_counter & (_NUM_BANKS - 1)
        self.bank_counter += 1
        return b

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

    def combine_local_dense(
        self,
        w2_out: torch.Tensor,
        offsets: torch.Tensor,
        packed_to_row: torch.Tensor,
        packed_weights: torch.Tensor,
        bank: int,
        rows_per_rank: int,
        routed_scale: float,
    ) -> torch.Tensor:
        return self.ops.combine_local_dense(
            w2_out,
            offsets,
            packed_to_row,
            packed_weights,
            self.table_buf,
            bank,
            rows_per_rank,
            self.world_size,
            float(routed_scale),
            self.dense_rs_buf,
        )


def cached_context(group, local_experts: int, top_k: int):
    pg = getattr(group, "cpu_group", group)
    return _STATES.get((pg, torch.cuda.current_device(), local_experts, top_k))


def close_group_contexts(group, device_index: int) -> None:
    pg = getattr(group, "cpu_group", group)
    for (owner, device, _, _), context in list(_STATES.items()):
        if owner is pg and device == device_index:
            context.close()


def get_ep_p2p_context(group, local_experts: int, top_k: int) -> EpP2PContext | None:
    ctx = cached_context(group, local_experts, top_k)
    if ctx is None and load_ep_p2p_ops() is not None:
        ctx = EpP2PContext.try_create(group, local_experts, top_k)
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
    if top_k == 6:
        disp_max_tok = 16 if len(sizes) >= 16 else 32
        comb_max_tok = disp_max_tok
        owner_max_tok = 48
        max_handled_tok = max(disp_max_tok, owner_max_tok)
        expected_global_exp = 384
    elif top_k == 3:
        disp_max_tok = 48 if len(sizes) >= 16 else 256
        comb_max_tok = disp_max_tok
        owner_max_tok = disp_max_tok
        max_handled_tok = disp_max_tok
        expected_global_exp = 128
    else:
        return None
    moe_config = getattr(runner, "moe_config", None)
    moe_parallel_config = getattr(moe_config, "moe_parallel_config", None)
    if (
        rows <= 0
        or rows > max_handled_tok
        or len(sizes) < 2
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

        cap_rows = int(act.size(0))
        w13_out = torch.empty((cap_rows, 4608), dtype=torch.bfloat16, device=dev)
        inter_q = torch.empty((cap_rows, 2304), dtype=torch.int8, device=dev)
        inter_s = torch.empty((cap_rows,), dtype=torch.float32, device=dev)
        global_exp = int(getattr(layer, "global_num_experts", 384))
        routed_expert.draft_grouped_w13_16(
            act,
            a_scale,
            w13,
            layer.w13_weight_scale.view(n_local, 4608),
            group_layout,
            w13_out,
            cap_rows,
            use_panels,
            -1,
            global_exp,
        )
        routed_expert.draft_routed_swiglu_2304(
            w13_out, valid_rows, inter_q, inter_s, cap_rows, -1
        )
        if use_owner_draft:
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
                None,
            )
        else:
            w2_out = torch.empty((cap_rows, 5120), dtype=torch.bfloat16, device=dev)
            routed_expert.draft_grouped_w2_16(
                inter_q,
                inter_s,
                w2,
                layer.w2_weight_scale.view(n_local, 5120),
                group_layout,
                w2_out,
                cap_rows,
                use_panels,
                -1,
                global_exp,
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
        if rows <= comb_max_tok:
            routed_out = ctx.combine(
                w2_out, offsets, p2r, pw, bank, rows, out_scale, None
            )
        else:
            from vllm.distributed import get_ep_group

            dense_rs = ctx.combine_local_dense(
                w2_out, offsets, p2r, pw, bank, rows, out_scale
            )
            routed_out = get_ep_group().combine(
                dense_rs, runner.moe_config.is_sequence_parallel
            )
    shared_output = (
        runner._shared_experts.end_dispatch(sh_stream) if schedule_shared else None
    )
    if shared_output is not None:
        return shared_output, routed_out
    return routed_out
