# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) Wo-A TP2 GEMM and batched SWA page-span helpers."""

from __future__ import annotations

from typing import Any

import torch

from . import bs2_enabled, load_ivcore11_kernels


def try_woa_tp2(
    x: torch.Tensor,
    sx: torch.Tensor,
    w: torch.Tensor,
    sw: torch.Tensor,
) -> torch.Tensor | None:
    if not bs2_enabled():
        return None
    if (
        not isinstance(x, torch.Tensor)
        or x.ndim != 3
        or x.shape[0] != 4
        or not (1 <= x.shape[1] <= 16)
        or x.shape[2] != 4096
        or x.dtype != torch.int8
        or not x.is_cuda
        or not x.is_contiguous()
        or x.data_ptr() % 64 != 0
    ):
        return None
    t = x.shape[1]
    if (
        not isinstance(w, torch.Tensor)
        or w.shape != (4, 4096, 1024)
        or w.dtype != torch.int8
        or not w.is_cuda
        or w.device != x.device
        or not w.is_contiguous()
        or w.data_ptr() % 64 != 0
    ):
        return None
    if (
        not isinstance(sx, torch.Tensor)
        or sx.dtype != torch.float32
        or not sx.is_cuda
        or sx.device != x.device
        or not sx.is_contiguous()
        or sx.numel() != 4 * t
        or not isinstance(sw, torch.Tensor)
        or sw.dtype != torch.float32
        or not sw.is_cuda
        or sw.device != x.device
        or not sw.is_contiguous()
        or sw.numel() != 4 * 1024
    ):
        return None
    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return None
    return iv11.attention_reader.wo_a_wide(x, sx, w, sw)


def try_swa_page_spans(
    groups: Any,
    ubatch: Any,
    cm: Any,
    slots: torch.Tensor,
    tables: list[torch.Tensor],
    causal: Any,
    specific: Any,
) -> int:
    if not bs2_enabled():
        return 0
    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return 0
    if (
        len(groups) != 54
        or len(tables) != 54
        or not isinstance(slots, torch.Tensor)
        or slots.ndim != 2
        or slots.size(1) != 12
        or not slots.is_cuda
        or slots.stride(1) != 1
    ):
        return 0
    if cm.query_start_loc_cpu is None or cm.query_start_loc_cpu.tolist() != [0, 6, 12]:
        return 0
    if not groups[0]:
        return 0

    replay = None
    if specific is not None:
        if type(specific).__name__ != "ReplayAttnMetadata":
            return 0
        raw_replay = getattr(specific, "replay_start", None)
        if (
            not isinstance(raw_replay, torch.Tensor)
            or raw_replay.ndim != 1
            or raw_replay.numel() < 2
            or raw_replay.dtype != torch.int32
            or not raw_replay.is_cuda
            or raw_replay.device != slots.device
            or not raw_replay.is_contiguous()
        ):
            return 0
        replay = raw_replay[:2]

    first = groups[0][0].get_metadata_builder(ubatch)
    builders: list[Any] = []
    seen_builders: set[int] = set()
    sig: list[tuple[Any, ...]] = []
    for group in groups[:43]:
        if len(group) != 1:
            break
        b = group[0].get_metadata_builder(ubatch)
        if (
            type(b).__name__ != "IluDeepseekSparseSWAFlashMLAMetadataBuilder"
            or b.window_size != 128
            or b.block_size != 64
            or b.decode_threshold < 6
        ):
            break
        # Reject duplicate builder references across groups so two layers can
        # never alias each other's output buffers or skip recomputation unsafely.
        if id(b) in seen_builders:
            return 0
        seen_builders.add(id(b))
        vs = getattr(b, "_valid_slots", None)
        iv = getattr(b, "is_valid_token", None)
        idx = getattr(b, "decode_swa_indices", None)
        lens = getattr(b, "decode_swa_lens", None)
        if not (
            isinstance(vs, torch.Tensor)
            and isinstance(iv, torch.Tensor)
            and isinstance(idx, torch.Tensor)
            and isinstance(lens, torch.Tensor)
            and vs.device == iv.device == idx.device == lens.device == slots.device
        ):
            return 0
        builders.append(b)
        sig.append(
            (
                b,
                vs,
                vs.data_ptr(),
                tuple(vs.shape),
                vs.stride(),
                vs.dtype,
                iv,
                iv.data_ptr(),
                tuple(iv.shape),
                iv.stride(),
                iv.dtype,
                idx,
                idx.data_ptr(),
                tuple(idx.shape),
                idx.stride(),
                idx.dtype,
                lens,
                lens.data_ptr(),
                tuple(lens.shape),
                lens.stride(),
                lens.dtype,
            )
        )
    if len(builders) < 2:
        return 0

    sig_tuple = tuple(sig)
    plan = getattr(first, "_iv11_swa_plan", None)
    plan_matches = (
        plan is not None
        and len(plan) == 4
        and plan[0] is groups
        and plan[1] == ubatch
        and len(plan[3]) == len(sig_tuple)
        and all(
            cached[0] is cur[0]
            and cached[1] is cur[1]
            and cached[6] is cur[6]
            and cached[11] is cur[11]
            and cached[16] is cur[16]
            and cached[2:6] == cur[2:6]
            and cached[7:11] == cur[7:11]
            and cached[12:16] == cur[12:16]
            and cached[17:21] == cur[17:21]
            for cached, cur in zip(plan[3], sig_tuple)
        )
    )
    if not plan_matches:
        outputs = (
            tuple(entry[1] for entry in sig_tuple),
            tuple(entry[6] for entry in sig_tuple),
            tuple(entry[11] for entry in sig_tuple),
            tuple(entry[16] for entry in sig_tuple),
        )
        plan = (groups, ubatch, outputs, sig_tuple)
        first._iv11_swa_plan = plan

    outs = plan[2]
    n = len(outs[0])
    if isinstance(causal, bool):
        if not causal:
            return 0
    elif isinstance(causal, dict):
        for i in range(n):
            if causal.get(i, True) is not True:
                n = i
                break
    else:
        return 0
    if n < 2 or slots.size(0) < n:
        return 0

    selected_tables = list(tables[:n])
    for tbl in selected_tables:
        if (
            not isinstance(tbl, torch.Tensor)
            or tbl.ndim != 2
            or tbl.shape[0] < 2
            or tbl.shape[1] <= 0
            or tbl.dtype != torch.int32
            or not tbl.is_cuda
            or tbl.device != slots.device
            or tbl.stride(1) != 1
        ):
            return 0

    req = cm.token_to_req_indices(first.token_to_req_indices)
    iv11.attention_writer.swa_page_spans_(
        slots[:n],
        cm.query_start_loc,
        cm.seq_lens,
        req,
        replay,
        selected_tables,
        list(outs[0][:n]),
        list(outs[1][:n]),
        list(outs[2][:n]),
        list(outs[3][:n]),
    )
    return n
