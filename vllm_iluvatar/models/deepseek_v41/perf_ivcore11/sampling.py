# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) exact BF16 value-domain SMEM top-p sampling fast path."""

from __future__ import annotations

import torch

from vllm_iluvatar import envs

from . import ivcore11_bs2_enabled, load_ivcore11_kernels

_WORKSPACES: dict[tuple[torch.device, int], tuple[torch.Tensor, ...]] = {}


def try_bf16_smem_top_p(
    sampler,
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
) -> torch.Tensor | None:
    if not (ivcore11_bs2_enabled() and envs.VLLM_ILU_DSV41_IVCORE11_SMEM_TOPP):
        return None
    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return None
    rows, cols = int(logits.shape[0]), int(logits.shape[1])
    if rows <= 0 or cols <= 0 or cols > 262144:
        return None
    states = sampler.sampling_states
    temps = states.temperature.gpu
    top_ps = states.top_p.gpu
    idx = expanded_idx_mapping.to(torch.int32).contiguous()
    key = (logits.device, rows)
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws_map = iv11.dspark.make_bf16_smem_top_p_workspaces(rows, logits.device)
        ws = (
            ws_map["chunk_max"],
            ws_map["cut_info"],
            ws_map["chunk_ties"],
            ws_map["hist65k"],
        )
        _WORKSPACES[key] = ws
    out = torch.empty((rows, cols), dtype=torch.float32, device=logits.device)
    iv11.dspark.bf16_smem_top_p(logits, out, idx, temps, top_ps, *ws)
    return out
