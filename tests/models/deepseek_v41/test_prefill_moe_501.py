# SPDX-License-Identifier: Apache-2.0
"""Unit & BI-V150S GPU contract tests for Stage 2 Prefill MoE (prefill_moe_501)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch


def _has_dsv41_ops() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from vllm_iluvatar.ilu_util.arch import is_ivcore11

        if not is_ivcore11():
            return False
        import ixformer.inference.functions  # noqa: F401
        from dsv41_kernels.ivcore11 import prefill_expert  # noqa: F401

        return True
    except Exception:
        return False


def test_bind_prefill_moe_501_hooks_offloaded_quant_method_and_guards_layout():
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        MoEComputeSelection,
        MoEWeightSpec,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.prefill_moe_501 import (
        _supported_tn_v2_contract,
        bind_prefill_moe_501,
    )

    cfg = MoEComputeConfig(
        hidden=5120,
        intermediate=2304,
        local_num_experts=384,
        global_num_experts=384,
        activation="silu",
        limit=10.0,
    )
    bad_compute = SimpleNamespace(
        selection=MoEComputeSelection("ixinfer_w4a8", "NN", "ivcore11"),
        pack_version=2,
        local_num_experts=384,
        global_num_experts=384,
        intermediate=2304,
        hidden=5120,
        limit=10.0,
        output_scale=1.0,
        config=cfg,
        run_standard=lambda *a, **kw: "orig",
    )
    bad_weights = SimpleNamespace(
        spec=MoEWeightSpec("ixinfer_w4a8_nn_v2", "NN", torch.int8)
    )
    assert _supported_tn_v2_contract(bad_compute, bad_weights) is not None

    # Verify deferred _bind_compute hook through an offload wrapper (old_quant_method)
    class DummyBaseMethod:
        def __init__(self):
            self._compute = None
            self._runtime_weights = None

        def _bind_compute(self, layer, weights=None):
            self._compute = bad_compute
            self._runtime_weights = bad_weights

    base = DummyBaseMethod()
    offload_wrapper = SimpleNamespace(old_quant_method=base)
    routed = SimpleNamespace(quant_method=offload_wrapper)
    ffn = SimpleNamespace(
        experts=SimpleNamespace(routed_experts=routed, _quant_method=offload_wrapper)
    )
    bind_prefill_moe_501(ffn, vllm_config=None, layer_id=3)
    assert getattr(base, "_ilu_prefill_moe_501_hooked", False) is True
    base._bind_compute(routed)
    # Non-TN layout must safely keep stock run_standard
    assert getattr(bad_compute, "_ilu_prefill_moe_501_installed", False) is False


@pytest.mark.skipif(
    not _has_dsv41_ops(), reason="Requires BI-V150S CUDA + dsv41_ops + ixformer"
)
@torch.inference_mode()
def test_prefill_moe_501_gpu_bitwise_and_edge_cases(monkeypatch, tmp_path):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        MoEComputeSelection,
        MoEWeights,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixinfer_w4a8 import (
        IxInferW4A8Backend,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.prefill_moe_501 import (
        _install_prefill_run_standard,
    )

    monkeypatch.setenv("VLLM_ILU_DSV41_PREFILL_ATTEST_DIR", str(tmp_path))

    E, H, INTER, TOPK = 384, 5120, 2304, 6
    cfg = MoEComputeConfig(
        hidden=H,
        intermediate=INTER,
        local_num_experts=E,
        global_num_experts=E,
        activation="silu",
        limit=10.0,
        output_scale=1.0,
    )
    sel = MoEComputeSelection("ixinfer_w4a8", "TN", "ivcore11")
    ref_backend = IxInferW4A8Backend(cfg, sel)
    cand_backend = IxInferW4A8Backend(cfg, sel)

    rng = np.random.default_rng(20261206)
    w13 = torch.empty((E, 2 * INTER, H // 2), device="cuda", dtype=torch.int8)
    w2 = torch.empty((E, H, INTER // 2), device="cuda", dtype=torch.int8)
    for t, seed_off in ((w13, 11), (w2, 22)):
        r = np.random.default_rng(20261206 + seed_off)
        flat = t.view(-1)
        chunk = 4 * 1024 * 1024
        for idx in range(0, flat.numel(), chunk):
            sub = flat[idx : idx + chunk]
            sub.copy_(
                torch.from_numpy(r.integers(-128, 128, size=sub.numel(), dtype=np.int8))
            )

    s13 = (
        torch.from_numpy(rng.random((E, 1, 2 * INTER), dtype=np.float32)).cuda() * 0.002
        + 0.0005
    ).contiguous()
    s2 = (
        torch.from_numpy(rng.random((E, 1, H), dtype=np.float32)).cuda() * 0.002
        + 0.0005
    ).contiguous()
    weights = MoEWeights(ref_backend.weight_spec, w13, s13, w2, s2)
    ref_backend.validate_weights(weights)

    assert _install_prefill_run_standard(cand_backend, weights, layer_id=5) is True

    def make_nan_poisoned_workspace(backend, rows: int):
        ws = backend.workspace_spec(rows, torch.bfloat16).allocate(torch.device("cuda"))
        if rows > 0:
            ws.get("gemm1", rows).fill_(float("nan"))
            ws.get("gemm2", rows).fill_(float("nan"))
        return ws

    # 1. Zero-token batch (with/without residual, and output is residual)
    x0 = torch.empty((0, H), device="cuda", dtype=torch.bfloat16)
    r0 = torch.empty((0, H), device="cuda", dtype=torch.bfloat16)
    ids0 = torch.empty((0, TOPK), device="cuda", dtype=torch.int32)
    tw0 = torch.empty((0, TOPK), device="cuda", dtype=torch.float32)
    out0 = cand_backend.run_standard(
        x0,
        weights,
        tw0,
        ids0,
        None,
        workspace=make_nan_poisoned_workspace(cand_backend, 0),
    )
    assert out0.shape == (0, H)
    out0_res = cand_backend.run_standard(
        x0,
        weights,
        tw0,
        ids0,
        None,
        workspace=make_nan_poisoned_workspace(cand_backend, 0),
        output=r0,
        residual=r0,
    )
    assert out0_res is r0

    # 2. Normal shapes T=1, 32, 186, 512 (with and without residual) -> bitwise equal
    torch.manual_seed(20261206)
    from vllm.forward_context import override_forward_context

    dummy_ctx = SimpleNamespace(attn_metadata=None, dp_metadata=None)

    for T in (1, 32, 186, 512):
        x = torch.randn((T, H), device="cuda", dtype=torch.bfloat16)
        res = torch.randn((T, H), device="cuda", dtype=torch.bfloat16)
        logits = torch.randn((T, E), device="cuda", dtype=torch.float32)
        vals, ids = torch.topk(logits, k=TOPK, dim=-1)
        ids = ids.to(torch.int32).contiguous()
        tw = torch.softmax(vals, dim=-1).to(torch.float32).contiguous()

        with override_forward_context(dummy_ctx):
            ref_out = ref_backend.run_standard(
                x,
                weights,
                tw,
                ids,
                None,
                workspace=ref_backend.workspace_spec(ids.numel(), x.dtype).allocate(
                    x.device
                ),
                residual=res,
            )
            cand_out = cand_backend.run_standard(
                x,
                weights,
                tw,
                ids,
                None,
                workspace=make_nan_poisoned_workspace(cand_backend, ids.numel()),
                residual=res,
            )
        assert torch.isfinite(cand_out).all()
        assert torch.equal(cand_out.view(torch.int16), ref_out.view(torch.int16)), (
            f"Mismatch at T={T}"
        )

    # 3. Partial padding + mixed -1 slots AFTER dense T=512 populated _MAP_SCRATCH + NaN workspace poison
    T = 186
    x_p = torch.randn((T, H), device="cuda", dtype=torch.bfloat16)
    res_p = torch.randn((T, H), device="cuda", dtype=torch.bfloat16)
    ids_p = torch.randint(0, E, (T, TOPK), device="cuda", dtype=torch.int32)
    ids_p[140:] = -1
    ids_p[10, 3:] = -1
    tw_p = torch.rand((T, TOPK), device="cuda", dtype=torch.float32)
    tw_p[ids_p == -1] = 0.0

    # Stock reference needs pre-filled -1 src_to_dst when decode=False with negative topk_ids;
    # run valid slice [0:140] for rows 0..139 (except row 10 tested against masked sum) and residual on [140:]
    with override_forward_context(dummy_ctx):
        cand_pad = cand_backend.run_standard(
            x_p,
            weights,
            tw_p,
            ids_p,
            None,
            workspace=make_nan_poisoned_workspace(cand_backend, ids_p.numel()),
            residual=res_p,
        )
        ref_valid = ref_backend.run_standard(
            x_p[:10],
            weights,
            tw_p[:10],
            ids_p[:10],
            None,
            workspace=ref_backend.workspace_spec(10 * TOPK, x_p.dtype).allocate(
                x_p.device
            ),
            residual=res_p[:10],
        )
    assert torch.isfinite(cand_pad).all()
    assert torch.equal(cand_pad[:10].view(torch.int16), ref_valid.view(torch.int16))
    assert torch.equal(cand_pad[140:].view(torch.int16), res_p[140:].view(torch.int16))

    # 4. All-empty topk_ids == -1 with NaN-poisoned gemm1/gemm2 workspaces
    ids_emp = torch.full((29, TOPK), -1, device="cuda", dtype=torch.int32)
    tw_emp = torch.zeros((29, TOPK), device="cuda", dtype=torch.float32)
    x_emp = torch.randn((29, H), device="cuda", dtype=torch.bfloat16)
    res_emp = torch.randn((29, H), device="cuda", dtype=torch.bfloat16)
    with override_forward_context(dummy_ctx):
        cand_emp0 = cand_backend.run_standard(
            x_emp,
            weights,
            tw_emp,
            ids_emp,
            None,
            workspace=make_nan_poisoned_workspace(cand_backend, ids_emp.numel()),
            residual=None,
        )
        cand_emp1 = cand_backend.run_standard(
            x_emp,
            weights,
            tw_emp,
            ids_emp,
            None,
            workspace=make_nan_poisoned_workspace(cand_backend, ids_emp.numel()),
            residual=res_emp,
        )
    assert torch.equal(cand_emp0, torch.zeros_like(x_emp))
    assert torch.equal(cand_emp1.view(torch.int16), res_emp.view(torch.int16))

    # 5. Zero-expert skewness (only boundary experts 0 and 383 active)
    ids_skew = torch.where(
        torch.randint(0, 2, (64, TOPK), device="cuda") == 0,
        torch.zeros((64, TOPK), device="cuda", dtype=torch.int32),
        torch.full((64, TOPK), E - 1, device="cuda", dtype=torch.int32),
    )
    tw_skew = torch.full((64, TOPK), 1.0 / TOPK, device="cuda", dtype=torch.float32)
    x_skew = torch.randn((64, H), device="cuda", dtype=torch.bfloat16)
    with override_forward_context(dummy_ctx):
        ref_skew = ref_backend.run_standard(
            x_skew,
            weights,
            tw_skew,
            ids_skew,
            None,
            workspace=ref_backend.workspace_spec(
                ids_skew.numel(), x_skew.dtype
            ).allocate(x_skew.device),
        )
        cand_skew = cand_backend.run_standard(
            x_skew,
            weights,
            tw_skew,
            ids_skew,
            None,
            workspace=make_nan_poisoned_workspace(cand_backend, ids_skew.numel()),
        )
    assert torch.equal(cand_skew.view(torch.int16), ref_skew.view(torch.int16))

    # 6. Verify attestation file written
    attest_files = list(tmp_path.glob("prefill-moe-pid*-layer05.json"))
    assert len(attest_files) == 1
