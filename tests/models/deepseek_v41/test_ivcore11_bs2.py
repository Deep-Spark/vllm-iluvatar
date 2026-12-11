# SPDX-License-Identifier: Apache-2.0
"""Unit tests for BI-V150S (ivcore11) BS2 env gating, V4 W13 packing, and router policy."""

from __future__ import annotations

import pytest
import torch

from vllm_iluvatar import envs
from vllm_iluvatar.models.deepseek_v41.perf_ivcore11.router import (
    _resolve_prune_params,
)


def test_ivcore11_bs2_env_defaults_are_lossless(monkeypatch):
    monkeypatch.delenv("VLLM_ILU_DSV41_IVCORE11_BS2", raising=False)
    monkeypatch.delenv("VLLM_ILU_DSV41_ROUTER_CORE_MIN_K", raising=False)
    monkeypatch.delenv("VLLM_ILU_DSV41_ROUTER_CORE_THRESH", raising=False)
    monkeypatch.delenv("VLLM_ILU_DSV41_ROUTER_DEEP_MIN_K", raising=False)
    monkeypatch.delenv("VLLM_ILU_DSV41_ROUTER_DEEP_THRESH", raising=False)
    monkeypatch.delenv("VLLM_ILU_DSV41_ROUTER_MID_MIN_K", raising=False)
    monkeypatch.delenv("VLLM_ILU_DSV41_ROUTER_MID_THRESH", raising=False)

    assert envs.VLLM_ILU_DSV41_IVCORE11_BS2 is False
    assert envs.VLLM_ILU_V41_IXMM_W13_V4 is True
    assert envs.VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK is True
    for lid in (0, 1, 2, 5, 10, 32, 35, 36, 39):
        assert _resolve_prune_params(f"model.layers.{lid}.ffn.experts") == (6, 0.0)


def test_ivcore11_router_optin_3tier_pruning_protects_boundary_and_dspark(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_CORE_MIN_K", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_CORE_THRESH", "0.21")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_CORE_LO", "6")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_CORE_HI", "33")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_DEEP_MIN_K", "2")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_DEEP_THRESH", "0.22")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_DEEP_LO", "4")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_DEEP_HI", "35")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_MID_MIN_K", "3")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_MID_THRESH", "0.18")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_MID_LO", "2")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_MID_HI", "36")

    # Early (L0, L1) and DSpark target/aux (L36..L39) stay 100% lossless top-6
    for lid in (0, 1, 36, 37, 38, 39):
        assert _resolve_prune_params(
            f"language_model.model.layers.{lid}.ffn.experts"
        ) == (6, 0.0)
    assert _resolve_prune_params("language_model.model.layers.2.ffn.experts") == (
        3,
        0.18,
    )
    assert _resolve_prune_params("language_model.model.layers.4.ffn.experts") == (
        2,
        0.22,
    )
    assert _resolve_prune_params("language_model.model.layers.15.ffn.experts") == (
        1,
        0.21,
    )
    assert _resolve_prune_params("language_model.model.layers.34.ffn.experts") == (
        2,
        0.22,
    )
    assert _resolve_prune_params("language_model.model.layers.35.ffn.experts") == (
        3,
        0.18,
    )


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("arch", ["ivcore11", "ivcore30", None])
def test_ivcore11_bs2_requires_ivcore11(monkeypatch, raw, arch):
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1" if raw else "0")
    monkeypatch.setattr(envs, "is_ivcore11", lambda: arch == "ivcore11")
    assert envs.VLLM_ILU_DSV41_IVCORE11_BS2 is (raw and arch == "ivcore11")


def test_w13_v4_roundtrip_and_kernel_parity(require_dsv41_ivcore11_kernels):
    from ixmm.gemm.i4_i8_fp16 import (
        gemm_i4_i8_fp16_graph_group_v1,
        pack_w4a8_tiled_weight,
        preswizzle_w4a8_weight,
    )

    from vllm_iluvatar.models.deepseek_v41.perf_ivcore11.w13_v4 import (
        nn_to_v4,
        v4_fc1,
        v4_to_nn,
    )

    dev = torch.device("cuda:0")
    e, k, n = 8, 5120, 2304
    w_log = torch.randint(-8, 8, (e, k, n), dtype=torch.int8)
    w_nn = torch.stack(
        [preswizzle_w4a8_weight(w_log[i], panel_n=0) for i in range(e)]
    ).to(dev)
    w_v4_ref = pack_w4a8_tiled_weight(w_log.to(dev))

    w_v4 = nn_to_v4(w_nn)
    assert torch.equal(w_v4, w_v4_ref)
    assert torch.equal(v4_to_nn(w_v4), w_nn)

    x = torch.randint(-64, 64, (24, k), dtype=torch.int8, device=dev)
    xs = torch.rand(24, dtype=torch.float32, device=dev) * 0.05
    ws = torch.rand((e, n), dtype=torch.float32, device=dev) * 0.05
    layout = torch.zeros((e, 3), dtype=torch.int32, device=dev)
    for i in range(e):
        layout[i, 0] = i * 3
        layout[i, 1] = (i + 1) * 3
        layout[i, 2] = i
    out_v1 = torch.empty((24, n), dtype=torch.bfloat16, device=dev)
    out_v4 = torch.empty_like(out_v1)
    gemm_i4_i8_fp16_graph_group_v1(x, w_nn, xs, ws, layout, out_v1, backend="cpp")
    v4_fc1(x, w_v4, xs, ws, layout, out_v4)
    torch.cuda.synchronize()
    assert torch.equal(out_v4, out_v1)
