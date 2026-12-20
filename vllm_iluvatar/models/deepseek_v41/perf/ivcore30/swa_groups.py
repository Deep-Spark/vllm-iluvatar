# SPDX-License-Identifier: Apache-2.0
"""Build a per-state replay plan over the current SWA metadata buffers."""

from __future__ import annotations

from copy import copy

import numpy as np
import torch

from .swa_native import NativeRefresh, UnsupportedLayout


def layout(tensor):
    return (tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype)


def eligible_inputs(kw, replay_type):
    n, t, q = kw["num_reqs"], kw["num_tokens"], kw["max_query_len"]
    pure_decode = bool(kw.get("pure_decode", False))
    if (
        not n
        or not t
        or not q
        or (not pure_decode and t != n * q)
        or kw.get("for_cudagraph_capture")
        or kw.get("ubatch_idx")
        or kw.get("causal", True) is not True
        or any(
            kw.get(k) is not None
            for k in (
                "fast_prefill",
                "mm_req_doc_ranges",
                "rswa_prefix_lens",
                "dcp_local_seq_lens",
                "dcp_local_seq_lens_cpu_upper_bound",
            )
        )
    ):
        return False
    extra = kw.get("model_specific_attn_metadata")
    if extra is not None and (
        type(extra) is not replay_type
        or (not pure_decode and extra.replay_start.numel() < n)
    ):
        return False
    qsl = kw["query_start_loc_cpu"].numpy()
    if len(qsl) != n + 1 or qsl[0] != 0:
        return False
    diffs = np.diff(qsl)
    if pure_decode:
        return bool(np.all((diffs >= 0) & (diffs <= q)) and int(qsl[-1]) <= t)
    return bool(np.all(diffs == q))


class DecodeGroups:
    def __init__(
        self, groups, types, *, single_member_only=False, on_first_replay=None
    ):
        self.on_first_replay = on_first_replay
        self.groups = groups
        self.filtered = list(groups)
        self.selected = []
        self.plans = {}
        self.anchor = None
        for i, members in enumerate(groups):
            if single_member_only and len(members) != 1:
                continue
            keep = []
            for group in members:
                builder = group.get_metadata_builder(0)
                if type(builder) not in types or not group.layer_names:
                    keep.append(group)
                elif self.anchor is None:
                    # Keep one original builder to expose this frame's token-to-request map.
                    self.anchor = group.layer_names[0]
                    keep.append(group)
                else:
                    self.selected.append((i, tuple(group.layer_names), builder))
            self.filtered[i] = keep
        self.topology = self.group_signature(groups)

    @staticmethod
    def group_signature(groups):
        return tuple(
            tuple(
                (id(g), id(g.get_metadata_builder(0)), tuple(g.layer_names))
                for g in row
            )
            for row in groups
        )

    def signature(self, kw):
        extra = kw.get("model_specific_attn_metadata")
        pure_decode = bool(kw.get("pure_decode", False))
        return (
            kw["num_reqs"],
            kw["num_tokens"],
            kw["max_query_len"],
            pure_decode,
            id(kw["kv_cache_config"]),
            torch.cuda.current_stream(kw["seq_lens"].device).cuda_stream,
            layout(kw["query_start_loc_gpu"]),
            layout(kw["seq_lens"]),
            layout(kw["slot_mappings"]),
            None if (pure_decode or extra is None) else layout(extra.replay_start),
            tuple(
                (
                    layout(kw["block_tables"][i]),
                    b.block_size,
                    b.window_size,
                    b.decode_threshold,
                    layout(b._valid_slots),
                    layout(b.is_valid_token),
                    layout(b.decode_swa_indices),
                    layout(b.decode_swa_lens),
                    layout(b.no_replay_start)
                    if (pure_decode or extra is None)
                    else None,
                )
                for i, _, b in self.selected
            ),
        )

    def run(self, original, kw):
        tokens = kw["num_tokens"]
        num_reqs = kw["num_reqs"]
        if not self.selected or any(
            kw["max_query_len"] > b.decode_threshold for _, _, b in self.selected
        ):
            return original(**kw)
        pure_decode = bool(kw.get("pure_decode", False))
        plan_key = (num_reqs, tokens)
        signature = self.signature(kw)
        plan = self.plans.get(plan_key)
        if plan is not None and signature == plan[0]:
            _, native, entries, req_ptr = plan
            result = original(**dict(kw, attn_groups=self.filtered))
            if result[self.anchor].token_to_req_indices.data_ptr() == req_ptr:
                native.replay()
                if self.on_first_replay is not None:
                    self.on_first_replay()
                    self.on_first_replay = None
                for names, template in entries:
                    # Consumers may populate per-step memoized indices.
                    m = copy(template)
                    m.query_start_loc_cpu = kw["query_start_loc_cpu"]
                    m.flashinfer_sparse_index_cache = {}
                    for name in names:
                        result[name] = m
                return result

        self.plans.pop(plan_key, None)
        result = original(**kw)
        req_ptr = result[self.anchor].token_to_req_indices.data_ptr()
        rows, entries = [], []
        extra = kw.get("model_specific_attn_metadata")
        for i, names, b in self.selected:
            m = result[names[0]]
            if pure_decode:
                allowed_replay_ptrs = {b.no_replay_start.data_ptr()}
                buf = getattr(b, "_replay_start_buffer", None)
                if buf is not None:
                    allowed_replay_ptrs.add(buf.data_ptr())
                if extra is not None:
                    allowed_replay_ptrs.add(extra.replay_start.data_ptr())
                replay_ok = (
                    b.no_replay_start.numel() >= num_reqs
                    and m.replay_start.data_ptr() in allowed_replay_ptrs
                )
                replay_tensor = b.no_replay_start
            else:
                expected_replay = (
                    b.no_replay_start if extra is None else extra.replay_start
                )
                replay_ok = m.replay_start.data_ptr() == expected_replay.data_ptr()
                replay_tensor = None
            if (
                m.num_decodes != num_reqs
                or m.num_prefills
                or m.num_decode_tokens != tokens
                or m.causal is not True
                or m.token_to_req_indices.data_ptr() != req_ptr
                or any(
                    value is not None
                    for key, value in vars(m).items()
                    if key.startswith("tile_sched_")
                )
                or not replay_ok
            ):
                return result
            template = copy(m)
            if replay_tensor is not None:
                template.replay_start = replay_tensor
            template.flashinfer_sparse_index_cache = {}
            rows.append((kw["slot_mappings"][i], b, template))
            entries.append((names, template))
        try:
            native = NativeRefresh(rows, tokens)
        except UnsupportedLayout:
            return result
        self.plans[plan_key] = (signature, native, entries, req_ptr)
        return result
