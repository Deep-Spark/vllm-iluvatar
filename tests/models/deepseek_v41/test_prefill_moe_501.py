# SPDX-License-Identifier: Apache-2.0
"""Unit & BI-V150S GPU contract tests for Stage 2 Prefill MoE (prefill_moe_501)."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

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


def test_prefill_moe_501_quantized_input_cpu_contract(monkeypatch):
    from vllm.forward_context import override_forward_context

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        MoEComputeSelection,
        MoEWeightSpec,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import prefill_moe_501

    gemm_dtypes: list[torch.dtype] = []
    stub_root = ModuleType("dsv41_kernels")
    stub_iv11 = ModuleType("dsv41_kernels.ivcore11")
    stub_prefill = ModuleType("dsv41_kernels.ivcore11.prefill_expert")

    def _fake_gemm_tn(
        q, w, s_act, s_w, out_dtype, counts_gpu, *, dst_to_src=None, output=None
    ):
        gemm_dtypes.append(out_dtype)
        return output

    stub_prefill.moe_w4a8_group_gemm_tn = _fake_gemm_tn
    stub_iv11.prefill_expert = stub_prefill
    stub_root.ivcore11 = stub_iv11
    monkeypatch.setitem(sys.modules, "dsv41_kernels", stub_root)
    monkeypatch.setitem(sys.modules, "dsv41_kernels.ivcore11", stub_iv11)
    monkeypatch.setitem(
        sys.modules, "dsv41_kernels.ivcore11.prefill_expert", stub_prefill
    )

    def _make_backend(
        *, hidden: int, w13_k_padded: int | None = None, w2_n_padded: int | None = None
    ):
        orig_calls: list[tuple[tuple, dict]] = []

        def _orig_run_standard(*args, **kwargs):
            orig_calls.append((args, kwargs))
            return "orig"

        cfg = MoEComputeConfig(
            hidden=hidden,
            intermediate=256,
            local_num_experts=384,
            global_num_experts=384,
            activation="silu",
            limit=10.0,
            output_scale=1.0,
            w13_k_padded=w13_k_padded,
            w2_n_padded=w2_n_padded,
        )
        compute = SimpleNamespace(
            selection=MoEComputeSelection("ixinfer_w4a8", "TN", "ivcore11"),
            pack_version=2,
            local_num_experts=384,
            global_num_experts=384,
            intermediate=256,
            hidden=hidden,
            limit=10.0,
            output_scale=1.0,
            config=cfg,
            local_range=lambda _em: (0, 384),
            run_standard=_orig_run_standard,
        )
        weights = SimpleNamespace(
            spec=MoEWeightSpec("ixinfer_w4a8_tn_v2", "TN", torch.int8),
            w13_weight=torch.empty((1,), dtype=torch.int8),
            w13_weight_scale=torch.empty((1,), dtype=torch.float32),
            w2_weight=torch.empty((1,), dtype=torch.int8),
            w2_weight_scale=torch.empty((1,), dtype=torch.float32),
        )
        assert (
            prefill_moe_501._install_prefill_run_standard(compute, weights, layer_id=1)
            is True
        )
        return compute, weights, orig_calls

    def _make_ws(dtype: torch.dtype):
        return SimpleNamespace(
            get=lambda name, rows: torch.empty(
                (rows, 512 if name == "gemm1" else 256), dtype=dtype
            ),
            release=lambda *_names: None,
        )

    # 1. w13_pad fallback short-circuits before quantized_input tuple validation
    pad_compute, pad_weights, pad_calls = _make_backend(
        hidden=128, w13_k_padded=256, w2_n_padded=256
    )
    res_pad = pad_compute.run_standard(
        torch.empty((2, 128), dtype=torch.int8),
        pad_weights,
        torch.ones((2, 2), dtype=torch.float32),
        torch.zeros((2, 2), dtype=torch.int32),
        None,
        workspace=_make_ws(torch.bfloat16),
        quantized_input="not-a-tuple",
    )
    assert res_pad == "orig"
    assert len(pad_calls) == 1
    assert pad_calls[0][1]["quantized_input"] == "not-a-tuple"

    # 2. Validation rejections on unpadded contract
    H = 256
    compute, weights, orig_calls = _make_backend(hidden=H)
    q = torch.zeros((4, H), dtype=torch.int8)
    s = torch.ones((4,), dtype=torch.float32)
    tw = torch.ones((4, 2), dtype=torch.float32)
    ti = torch.zeros((4, 2), dtype=torch.int32)
    out_bf16 = torch.empty((4, H), dtype=torch.bfloat16)
    ws_bf16 = _make_ws(torch.bfloat16)

    with pytest.raises(ValueError, match="tuple"):
        compute.run_standard(
            q,
            weights,
            tw,
            ti,
            None,
            workspace=ws_bf16,
            output=out_bf16,
            quantized_input="bad",
        )
    with pytest.raises(ValueError, match="Invalid INT8"):
        compute.run_standard(
            q,
            weights,
            tw,
            ti,
            None,
            workspace=ws_bf16,
            output=out_bf16,
            quantized_input=(torch.zeros((4, H), dtype=torch.bfloat16), s),
        )
    with pytest.raises(ValueError, match="Invalid packed INT8"):
        compute.run_standard(
            q,
            weights,
            tw,
            ti,
            None,
            workspace=ws_bf16,
            output=out_bf16,
            quantized_input=(torch.zeros((4, H + 8), dtype=torch.int8), H),
        )
    with pytest.raises(ValueError, match="Invalid packed INT8"):
        compute.run_standard(
            q,
            weights,
            tw,
            ti,
            None,
            workspace=ws_bf16,
            output=out_bf16,
            quantized_input=(torch.zeros((4, H + 16), dtype=torch.int8), H - 16),
        )
    with pytest.raises(ValueError, match="Invalid unpacked INT8"):
        compute.run_standard(
            q,
            weights,
            tw,
            ti,
            None,
            workspace=ws_bf16,
            output=out_bf16,
            quantized_input=(q, torch.ones((4,), dtype=torch.float16)),
        )
    with pytest.raises(ValueError, match="row count"):
        compute.run_standard(
            q[:2],
            weights,
            tw[:2],
            ti[:2],
            None,
            workspace=ws_bf16,
            output=out_bf16,
            quantized_input=(q, s),
        )
    with pytest.raises(ValueError, match="explicit output"):
        compute.run_standard(
            q, weights, tw, ti, None, workspace=ws_bf16, quantized_input=(q, s)
        )
    with pytest.raises(ValueError, match="BF16/FP16 output"):
        compute.run_standard(
            q,
            weights,
            tw,
            ti,
            None,
            workspace=ws_bf16,
            output=torch.empty((4, H), dtype=torch.int8),
            quantized_input=(q, s),
        )

    # 3. T=0 boundary with quantized_input returns explicit output (not int8 empty_like(x))
    q0 = torch.empty((0, H), dtype=torch.int8)
    s0 = torch.empty((0,), dtype=torch.float32)
    tw0 = torch.empty((0, 2), dtype=torch.float32)
    ti0 = torch.empty((0, 2), dtype=torch.int32)
    out0 = torch.empty((0, H), dtype=torch.bfloat16)
    r0 = torch.empty((0, H), dtype=torch.bfloat16)
    got0 = compute.run_standard(
        q0,
        weights,
        tw0,
        ti0,
        None,
        workspace=ws_bf16,
        output=out0,
        quantized_input=(q0, s0),
    )
    assert got0 is out0 and got0.dtype == torch.bfloat16
    got0_res = compute.run_standard(
        q0,
        weights,
        tw0,
        ti0,
        None,
        workspace=ws_bf16,
        output=out0,
        residual=r0,
        quantized_input=(q0, s0),
    )
    assert got0_res is out0 and got0_res.dtype == torch.bfloat16

    # 4. decode=True fallback forwards quantized_input and output
    decode_ctx = SimpleNamespace(
        attn_metadata=SimpleNamespace(num_prefills=0, num_decodes=4),
        dp_metadata=None,
    )
    with override_forward_context(decode_ctx):
        res_dec = compute.run_standard(
            q,
            weights,
            tw,
            ti,
            None,
            workspace=ws_bf16,
            output=out_bf16,
            quantized_input=(q, s),
        )
    assert res_dec == "orig"
    assert len(orig_calls) == 1
    assert orig_calls[0][1]["quantized_input"] == (q, s)
    assert orig_calls[0][1]["output"] is out_bf16

    # 5. Prefill unpacked & packed dispatch (no output_format kwarg; respects output_dtype)
    expand_ep_kwargs: list[dict] = []
    packed_calls: list[tuple] = []

    def _fake_token_index(**_kwargs):
        m_tot = 4
        return (
            torch.arange(m_tot, dtype=torch.int32),
            torch.arange(m_tot, dtype=torch.int32),
            torch.zeros((384,), dtype=torch.int32),
        )

    def _fake_expand_ep(**kwargs):
        expand_ep_kwargs.append(kwargs)

    def _fake_swiglu(**kwargs):
        rows = kwargs["input"].shape[0]
        return (
            torch.empty((rows, H), dtype=torch.int8),
            torch.empty((rows,), dtype=torch.float32),
        )

    def _fake_reduce(**kwargs):
        return kwargs["output"]

    def _fake_expand_packed(packet, scale_offset, inverse, m_tot, topk):
        packed_calls.append((packet, scale_offset, m_tot, topk))
        return (
            torch.empty((m_tot, H), dtype=torch.int8),
            torch.empty((m_tot,), dtype=torch.float32),
        )

    fake_ops = SimpleNamespace(
        moe_compute_token_index_ep=_fake_token_index,
        moe_expand_input_ep=_fake_expand_ep,
        swiglu_limit_dynamic_scaled_int8=_fake_swiglu,
        moe_output_reduce_sum=_fake_reduce,
    )
    monkeypatch.setattr(prefill_moe_501, "ops", fake_ops)
    monkeypatch.setattr(
        prefill_moe_501, "expand_packed_routed_rows", _fake_expand_packed
    )

    prefill_ctx = SimpleNamespace(attn_metadata=None, dp_metadata=None)
    q2, s2 = q[:2].contiguous(), s[:2].contiguous()
    tw2, ti2 = tw[:2].contiguous(), ti[:2].contiguous()
    out2_bf16 = torch.empty((2, H), dtype=torch.bfloat16)
    with override_forward_context(prefill_ctx):
        res_unpacked = compute.run_standard(
            q2,
            weights,
            tw2,
            ti2,
            None,
            workspace=_make_ws(torch.bfloat16),
            output=out2_bf16,
            quantized_input=(q2, s2),
        )
    assert res_unpacked is out2_bf16
    assert len(expand_ep_kwargs) == 1
    assert "output_format" not in expand_ep_kwargs[0]
    assert gemm_dtypes == [torch.bfloat16, torch.bfloat16]

    gemm_dtypes.clear()
    packet = torch.zeros((2, ((H + 4 + 15) // 16) * 16), dtype=torch.int8)
    out2_fp16 = torch.empty((2, H), dtype=torch.float16)
    with override_forward_context(prefill_ctx):
        res_packed = compute.run_standard(
            packet,
            weights,
            tw2,
            ti2,
            None,
            workspace=_make_ws(torch.float16),
            output=out2_fp16,
            quantized_input=(packet, H),
        )
    assert res_packed is out2_fp16
    assert len(packed_calls) == 1
    assert packed_calls[0] == (packet, H, 4, 2)
    assert gemm_dtypes == [torch.float16, torch.float16]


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


@pytest.mark.skipif(
    not _has_dsv41_ops(), reason="Requires BI-V150S CUDA + dsv41_ops + ixformer"
)
@torch.inference_mode()
def test_prefill_moe_501_prequantized_int8_bitwise():
    from vllm.forward_context import override_forward_context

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

    rng = np.random.default_rng(20261223)
    w13 = torch.empty((E, 2 * INTER, H // 2), device="cuda", dtype=torch.int8)
    w2 = torch.empty((E, H, INTER // 2), device="cuda", dtype=torch.int8)
    for t, seed_off in ((w13, 31), (w2, 42)):
        r = np.random.default_rng(20261223 + seed_off)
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
    assert _install_prefill_run_standard(cand_backend, weights, layer_id=7) is True

    def make_nan_ws(backend, rows: int):
        ws = backend.workspace_spec(rows, torch.bfloat16).allocate(torch.device("cuda"))
        if rows > 0:
            ws.get("gemm1", rows).fill_(float("nan"))
            ws.get("gemm2", rows).fill_(float("nan"))
        return ws

    dummy_ctx = SimpleNamespace(attn_metadata=None, dp_metadata=None)
    torch.manual_seed(20261223)

    # 1. Unpacked INT8 quantized_input=(q, s) for T in (0, 1, 32, 186, 512)
    for T in (0, 1, 32, 186, 512):
        q = torch.randint(
            -127, 128, (T, H), device="cuda", dtype=torch.int8
        ).contiguous()
        s = (
            torch.rand((T,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
        ).contiguous()
        res = torch.randn((T, H), device="cuda", dtype=torch.bfloat16)
        ids = (
            torch.empty((0, TOPK), device="cuda", dtype=torch.int32)
            if T == 0
            else torch.randint(
                0, E, (T, TOPK), device="cuda", dtype=torch.int32
            ).contiguous()
        )
        tw = (
            torch.empty((0, TOPK), device="cuda", dtype=torch.float32)
            if T == 0
            else torch.softmax(
                torch.randn((T, TOPK), device="cuda", dtype=torch.float32), dim=-1
            ).contiguous()
        )
        for use_res in (False, True):
            r_arg = res if use_res else None
            ref_out = torch.full(
                (T, H), float("nan"), device="cuda", dtype=torch.bfloat16
            )
            cand_out = torch.full(
                (T, H), float("nan"), device="cuda", dtype=torch.bfloat16
            )
            with override_forward_context(dummy_ctx):
                ref_backend.run_standard(
                    q,
                    weights,
                    tw,
                    ids,
                    None,
                    workspace=ref_backend.workspace_spec(
                        ids.numel(), torch.bfloat16
                    ).allocate(q.device),
                    output=ref_out,
                    residual=r_arg,
                    quantized_input=(q, s),
                )
                cand_backend.run_standard(
                    q,
                    weights,
                    tw,
                    ids,
                    None,
                    workspace=make_nan_ws(cand_backend, ids.numel()),
                    output=cand_out,
                    residual=r_arg,
                    quantized_input=(q, s),
                )
            assert torch.isfinite(cand_out).all()
            assert torch.equal(cand_out.view(torch.int16), ref_out.view(torch.int16)), (
                f"Unpacked INT8 mismatch at T={T}, use_res={use_res}"
            )

    # 2. Partial -1 and all -1 slots with unpacked INT8 + NaN workspace poison
    T = 186
    q_p = torch.randint(-127, 128, (T, H), device="cuda", dtype=torch.int8).contiguous()
    s_p = (
        torch.rand((T,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    ).contiguous()
    res_p = torch.randn((T, H), device="cuda", dtype=torch.bfloat16)
    ids_p = torch.randint(0, E, (T, TOPK), device="cuda", dtype=torch.int32)
    ids_p[140:] = -1
    ids_p[10, 3:] = -1
    tw_p = torch.rand((T, TOPK), device="cuda", dtype=torch.float32)
    tw_p[ids_p == -1] = 0.0
    cand_pad = torch.full((T, H), float("nan"), device="cuda", dtype=torch.bfloat16)
    ref_valid = torch.full((10, H), float("nan"), device="cuda", dtype=torch.bfloat16)
    with override_forward_context(dummy_ctx):
        cand_backend.run_standard(
            q_p,
            weights,
            tw_p,
            ids_p,
            None,
            workspace=make_nan_ws(cand_backend, ids_p.numel()),
            output=cand_pad,
            residual=res_p,
            quantized_input=(q_p, s_p),
        )
        ref_backend.run_standard(
            q_p[:10],
            weights,
            tw_p[:10],
            ids_p[:10],
            None,
            workspace=ref_backend.workspace_spec(10 * TOPK, torch.bfloat16).allocate(
                q_p.device
            ),
            output=ref_valid,
            residual=res_p[:10],
            quantized_input=(q_p[:10], s_p[:10]),
        )
    assert torch.isfinite(cand_pad).all()
    assert torch.equal(cand_pad[:10].view(torch.int16), ref_valid.view(torch.int16))
    assert torch.equal(cand_pad[140:].view(torch.int16), res_p[140:].view(torch.int16))

    ids_emp = torch.full((29, TOPK), -1, device="cuda", dtype=torch.int32)
    tw_emp = torch.zeros((29, TOPK), device="cuda", dtype=torch.float32)
    q_emp = torch.randint(
        -127, 128, (29, H), device="cuda", dtype=torch.int8
    ).contiguous()
    s_emp = (
        torch.rand((29,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    ).contiguous()
    res_emp = torch.randn((29, H), device="cuda", dtype=torch.bfloat16)
    cand_emp0 = torch.full((29, H), float("nan"), device="cuda", dtype=torch.bfloat16)
    cand_emp1 = torch.full((29, H), float("nan"), device="cuda", dtype=torch.bfloat16)
    with override_forward_context(dummy_ctx):
        cand_backend.run_standard(
            q_emp,
            weights,
            tw_emp,
            ids_emp,
            None,
            workspace=make_nan_ws(cand_backend, ids_emp.numel()),
            output=cand_emp0,
            residual=None,
            quantized_input=(q_emp, s_emp),
        )
        cand_backend.run_standard(
            q_emp,
            weights,
            tw_emp,
            ids_emp,
            None,
            workspace=make_nan_ws(cand_backend, ids_emp.numel()),
            output=cand_emp1,
            residual=res_emp,
            quantized_input=(q_emp, s_emp),
        )
    assert torch.equal(cand_emp0, torch.zeros_like(cand_emp0))
    assert torch.equal(cand_emp1.view(torch.int16), res_emp.view(torch.int16))

    # 3. Packed INT8 quantized_input=(packet, H) for T in (32, 186)
    row_stride = ((H + 4 + 15) // 16) * 16
    for T in (32, 186):
        q = torch.randint(
            -127, 128, (T, H), device="cuda", dtype=torch.int8
        ).contiguous()
        s = (
            torch.rand((T,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
        ).contiguous()
        packet = torch.zeros((T, row_stride), device="cuda", dtype=torch.int8)
        packet[:, :H].copy_(q)
        packet[:, H : H + 4].view(torch.float32).copy_(s.view(T, 1))
        ids = torch.randint(
            0, E, (T, TOPK), device="cuda", dtype=torch.int32
        ).contiguous()
        tw = torch.softmax(
            torch.randn((T, TOPK), device="cuda", dtype=torch.float32), dim=-1
        ).contiguous()
        res = torch.randn((T, H), device="cuda", dtype=torch.bfloat16)
        ref_out = torch.full((T, H), float("nan"), device="cuda", dtype=torch.bfloat16)
        cand_out = torch.full((T, H), float("nan"), device="cuda", dtype=torch.bfloat16)
        with override_forward_context(dummy_ctx):
            ref_backend.run_standard(
                packet,
                weights,
                tw,
                ids,
                None,
                workspace=ref_backend.workspace_spec(
                    ids.numel(), torch.bfloat16
                ).allocate(packet.device),
                output=ref_out,
                residual=res,
                quantized_input=(packet, H),
            )
            cand_backend.run_standard(
                packet,
                weights,
                tw,
                ids,
                None,
                workspace=make_nan_ws(cand_backend, ids.numel()),
                output=cand_out,
                residual=res,
                quantized_input=(packet, H),
            )
        assert torch.isfinite(cand_out).all()
        assert torch.equal(cand_out.view(torch.int16), ref_out.view(torch.int16)), (
            f"Packed INT8 mismatch at T={T}"
        )

    # 4. Contract rejection check (missing explicit output)
    with pytest.raises(ValueError, match="explicit output"):
        cand_backend.run_standard(
            q_p[:4],
            weights,
            tw_p[:4],
            ids_p[:4],
            None,
            workspace=make_nan_ws(cand_backend, 4 * TOPK),
            quantized_input=(q_p[:4], s_p[:4]),
        )
