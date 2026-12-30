# SPDX-License-Identifier: Apache-2.0
"""Prepare split W2 weights for DeepSeek-V4.1 DP8 prefill."""

from __future__ import annotations

import re

import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv

from ...replay_policy import compact_replay_moe_enabled


def prepare_w2_strips(method, layer) -> None:
    from dataclasses import replace

    from vllm.config import get_current_vllm_config

    from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_config
    from vllm_iluvatar.ilu_util.arch import is_ivcore30

    if not is_ivcore30():
        return
    try:
        vllm_config = get_current_vllm_config()
    except Exception:
        return
    if not is_ilu_dsv41_config(vllm_config):
        return

    nsplit = int(dp8_getenv("DP8_P1_NSPLIT_W2") or dp8_getenv("P1_NSPLIT_W2", "0"))
    split_requested = bool(
        nsplit
        or dp8_getenv("DP8_LARGE_TWO_STRIPS") == "1"
        or dp8_getenv("DP8_SMALL_W2_MODE", "") == "two"
    )
    widths_text = dp8_getenv("DP8_P1_NSPLIT_WIDTHS") or dp8_getenv(
        "P1_NSPLIT_WIDTHS", "2048,1792,1280"
    )

    budget = vllm_config.scheduler_config.max_num_batched_tokens
    large_budget = budget >= 16384
    small_mode = dp8_getenv("DP8_SMALL_W2_MODE", "") if budget <= 2560 else ""
    shared_weight = (
        large_budget and dp8_getenv("DP8_LARGE_W2_VIEW") == "1"
    ) or small_mode == "full"
    if (
        large_budget and dp8_getenv("DP8_LARGE_TWO_STRIPS") == "1"
    ) or small_mode == "two":
        nsplit, widths_text = 2, "2048,3072"

    # L20-39 bounded replay compact MoE (exact_mode=3) never uses 3-strip W2:
    # - budget <= 4096 always runs 1-shot RS -> 1 unsplit [5120] view (0 extra HBM)
    # - budget >= 8192 runs 2-chunk [2048, 3072] RS -> 2 contiguous strips (0 extra HBM)
    layer_name = getattr(layer, "layer_name", "") or ""
    m_layer = re.search(r"\.layers\.(\d+)\.", layer_name)
    layer_idx = int(m_layer.group(1)) if m_layer is not None else -1
    if (
        layer_idx >= 20
        and compact_replay_moe_enabled(vllm_config)
        and int(dp8_getenv("DP8_REPLAY_EXACT_COLLECTIVE", "1")) == 3
    ):
        split_requested = True
        if budget <= 4096:
            nsplit, widths_text, shared_weight = 1, "5120", True
        else:
            nsplit, widths_text, shared_weight = 2, "2048,3072", True

    widths = tuple(int(value) for value in widths_text.split(","))
    if nsplit and (nsplit, widths) not in (
        (1, (5120,)),
        (3, (2048, 1792, 1280)),
        (2, (2048, 3072)),
    ):
        raise ValueError("Unsupported DP8 prefill W2 strip widths")
    if split_requested and nsplit in (1, 2, 3):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_fast_ops

        compact_enabled = dp8_fast_ops.compact_moe_enabled()
    else:
        compact_enabled = False
    if (
        compact_enabled
        and nsplit in (1, 2, 3)
        and method.moe.moe_parallel_config.all2all_backend == "allgather_reducescatter"
        and method.selection.name == "ixmm_fp4fp8"
        and method._runtime_weights is not None
        and method._runtime_weights.w2_weight is not None
        and method._runtime_weights.w2_weight.shape[-1] == 5120
    ):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_moe_backend import (
            register_w2_strips,
        )

        w2 = method._runtime_weights.w2_weight
        s2 = method._runtime_weights.w2_weight_scale
        strips = []
        off = 0
        for width in widths:
            strips.append(
                (
                    w2[:, :, off : off + width]
                    if shared_weight
                    else w2[:, :, off : off + width].contiguous(),
                    s2[:, :, off : off + width]
                    if shared_weight
                    else s2[:, :, off : off + width].contiguous(),
                    off,
                    width,
                )
            )
            off += width
        free_full = (
            dp8_getenv("P1_FREE_FULL_W2", "1") == "1"
            and method.moe.moe_parallel_config.all2all_backend
            == "allgather_reducescatter"
        )
        if free_full and not shared_weight:
            method._runtime_weights = replace(
                method._runtime_weights, w2_weight=None, w2_weight_scale=None
            )
            if hasattr(layer, "_parameters"):
                layer._parameters["w2_weight"] = torch.nn.Parameter(
                    strips[0][0], requires_grad=False
                )
                layer._parameters["w2_weight_scale"] = torch.nn.Parameter(
                    strips[0][1], requires_grad=False
                )
            if hasattr(layer, "_buffers"):
                layer._buffers.pop("w2_weight", None)
                layer._buffers.pop("w2_weight_scale", None)
            del w2, s2
        register_w2_strips(method._runtime_weights, strips)
