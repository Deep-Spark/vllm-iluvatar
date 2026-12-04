# SPDX-License-Identifier: Apache-2.0
"""Build a per-state replay plan over the current SWA metadata buffers."""

from copy import copy

import numpy as np
import torch

from vllm_iluvatar.model_executor.kernels.attention.dsa.grouped_swa import (
    NativeRefresh,
    UnsupportedLayout,
)


def layout(tensor):
    return (tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype)


def eligible_inputs(kw, replay_type):
    n, t, q = kw["num_reqs"], kw["num_tokens"], kw["max_query_len"]
    if (
        not n
        or not q
        or t != n * q
        or any(
            kw[k] is not None
            for k in (
                "fast_prefill",
                "rswa_prefix_lens",
                "dcp_local_seq_lens",
                "dcp_local_seq_lens_cpu_upper_bound",
            )
        )
    ):
        return False
    extra = kw.get("model_specific_attn_metadata")
    if extra is not None and (
        type(extra) is not replay_type or extra.replay_start.numel() < n
    ):
        return False
    qsl = kw["query_start_loc_cpu"].numpy()
    return len(qsl) == n + 1 and qsl[0] == 0 and np.all(np.diff(qsl) == q)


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
        return (
            kw["num_reqs"],
            kw["max_query_len"],
            id(kw["kv_cache_config"]),
            torch.cuda.current_stream(kw["seq_lens"].device).cuda_stream,
            layout(kw["query_start_loc_gpu"]),
            layout(kw["seq_lens"]),
            layout(kw["slot_mappings"]),
            layout(extra.replay_start) if extra is not None else None,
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
                    layout(b.no_replay_start) if extra is None else None,
                )
                for i, _, b in self.selected
            ),
        )

    def run(self, original, kw):
        tokens = kw["num_tokens"]
        if not self.selected:
            return original(**kw)
        signature = self.signature(kw)
        plan = self.plans.get(tokens)
        if plan is not None and signature == plan[0]:
            _, native, entries, req_ptr = plan
            result = original(**dict(kw, attn_groups=self.filtered))
            anchor = result[self.anchor]
            if (
                anchor.causal is True
                and anchor.token_to_req_indices.data_ptr() == req_ptr
            ):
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

        self.plans.pop(tokens, None)
        result = original(**kw)
        anchor = result[self.anchor]
        if anchor.causal is not True:
            return result
        req_ptr = anchor.token_to_req_indices.data_ptr()
        rows, entries = [], []
        extra = kw.get("model_specific_attn_metadata")
        for i, names, b in self.selected:
            m = result[names[0]]
            if (
                m.num_decodes != kw["num_reqs"]
                or m.num_prefills
                or m.num_decode_tokens != tokens
                or m.causal is not True
                or m.token_to_req_indices.data_ptr() != req_ptr
                or any(
                    value is not None
                    for key, value in vars(m).items()
                    if key.startswith("tile_sched_")
                )
                or m.replay_start.data_ptr()
                != (
                    b.no_replay_start if extra is None else extra.replay_start
                ).data_ptr()
            ):
                return result
            rows.append((kw["slot_mappings"][i], b, m))
            template = copy(m)
            template.flashinfer_sparse_index_cache = {}
            entries.append((names, template))
        try:
            native = NativeRefresh(rows, tokens)
        except UnsupportedLayout:
            return result
        self.plans[tokens] = (signature, native, entries, req_ptr)
        return result
