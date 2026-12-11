# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) Wo-A TP2 GEMM and batched SWA page-span helpers."""

from __future__ import annotations

from typing import Any

import torch

from . import ivcore11_bs2_enabled, load_ivcore11_kernels


def try_woa_tp2(
    x: torch.Tensor,
    sx: torch.Tensor,
    w: torch.Tensor,
    sw: torch.Tensor,
    *,
    mode: int = 1,
) -> torch.Tensor | None:
    if not ivcore11_bs2_enabled():
        return None
    if (
        x.ndim != 3
        or x.shape[0] != 4
        or not (1 <= x.shape[1] <= 16)
        or x.shape[2] != 4096
        or x.dtype != torch.int8
        or not x.is_cuda
        or not x.is_contiguous()
        or x.data_ptr() % 64 != 0
    ):
        return None
    if (
        w.shape != (4, 4096, 1024)
        or w.dtype != torch.int8
        or not w.is_contiguous()
        or w.data_ptr() % 64 != 0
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
    if not ivcore11_bs2_enabled():
        return 0
    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return 0
    if len(groups) != 54 or len(tables) != 54 or slots.ndim != 2 or slots.size(1) != 12:
        return 0
    if cm.query_start_loc_cpu is None or cm.query_start_loc_cpu.tolist() != [0, 6, 12]:
        return 0
    if not groups[0]:
        return 0
    replay = None
    if specific is not None:
        if type(specific).__name__ != "ReplayAttnMetadata":
            return 0
        replay = specific.replay_start[:2]
    first = groups[0][0].get_metadata_builder(ubatch)
    plan = getattr(first, "_iv11_swa_plan", None)
    if plan is None or plan[0] is not groups or plan[1] != ubatch:
        builders = []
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
            builders.append(b)
        if len(builders) < 2:
            return 0
        outputs = tuple(
            tuple(getattr(b, name) for b in builders)
            for name in (
                "_valid_slots",
                "is_valid_token",
                "decode_swa_indices",
                "decode_swa_lens",
            )
        )
        plan = (groups, ubatch, outputs)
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
    if n < 2:
        return 0
    req = cm.token_to_req_indices(first.token_to_req_indices)
    iv11.attention_writer.swa_page_spans_(
        slots,
        cm.query_start_loc,
        cm.seq_lens,
        req,
        replay,
        list(tables[:n]),
        list(outs[0][:n]),
        list(outs[1][:n]),
        list(outs[2][:n]),
        list(outs[3][:n]),
    )
    return n
