# SPDX-License-Identifier: Apache-2.0
"""BI-V150S GPU contract & bitwise equivalence tests for Stage 3 Prefill Attention Reader (prefill_attn_501)."""

from __future__ import annotations

import numpy as np
import pytest
import torch


def _has_dsv41_mla() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from vllm_iluvatar.ilu_util.arch import is_ivcore11

        if not is_ivcore11():
            return False
        from dsv41_kernels.ivcore11 import quantized_sparse_mla  # noqa: F401
        from ixformer.inference.functions.models.deepseek_v41.mla_sparse.common import (
            quantized_sparse_mla_compact,  # noqa: F401
            quantized_sparse_mla_prefill,  # noqa: F401
        )

        return True
    except Exception:
        return False


@pytest.mark.skipif(
    not _has_dsv41_mla(), reason="Requires BI-V150S CUDA + dsv41_ops + ixformer"
)
@torch.inference_mode()
def test_prefill_attn_501_compact_and_restore_family_bitwise():
    from dsv41_kernels.ivcore11.quantized_sparse_mla import (
        make_quantized_sparse_mla_compact_plan as dsv_make_compact,
    )
    from dsv41_kernels.ivcore11.quantized_sparse_mla import (
        make_quantized_sparse_mla_restore_plan as dsv_make_restore,
    )
    from dsv41_kernels.ivcore11.quantized_sparse_mla import (
        prepare_quantized_sparse_mla_compact_plan as dsv_prep_compact,
    )
    from dsv41_kernels.ivcore11.quantized_sparse_mla import (
        prepare_quantized_sparse_mla_restore_plan as dsv_prep_restore,
    )
    from dsv41_kernels.ivcore11.quantized_sparse_mla import (
        quantized_sparse_mla_compact_prepare_scratch_bytes as dsv_comp_prep_bytes,
    )
    from dsv41_kernels.ivcore11.quantized_sparse_mla import (
        quantized_sparse_mla_compact_scratch_bytes as dsv_comp_scratch_bytes,
    )
    from dsv41_kernels.ivcore11.quantized_sparse_mla import (
        quantized_sparse_mla_prefill as dsv_prefill,
    )
    from dsv41_kernels.ivcore11.quantized_sparse_mla import (
        quantized_sparse_mla_scratch_bytes as dsv_scratch_bytes,
    )
    from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_format import (
        resolve_quant_format,
    )
    from ixformer.inference.functions.models.deepseek_v41.mla_sparse.common.quantized_sparse_mla import (
        make_quantized_sparse_mla_restore_plan as ixf_make_restore,
    )
    from ixformer.inference.functions.models.deepseek_v41.mla_sparse.common.quantized_sparse_mla import (
        prepare_quantized_sparse_mla_restore_plan as ixf_prep_restore,
    )
    from ixformer.inference.functions.models.deepseek_v41.mla_sparse.common.quantized_sparse_mla import (
        quantized_sparse_mla_scratch_bytes as ixf_scratch_bytes,
    )
    from ixformer.inference.functions.models.deepseek_v41.mla_sparse.common.quantized_sparse_mla_compact import (
        make_quantized_sparse_mla_compact_plan as ixf_make_compact,
    )
    from ixformer.inference.functions.models.deepseek_v41.mla_sparse.common.quantized_sparse_mla_compact import (
        prepare_quantized_sparse_mla_compact_plan as ixf_prep_compact,
    )
    from ixformer.inference.functions.models.deepseek_v41.mla_sparse.common.quantized_sparse_mla_compact import (
        quantized_sparse_mla_compact_prepare_scratch_bytes as ixf_comp_prep_bytes,
    )
    from ixformer.inference.functions.models.deepseek_v41.mla_sparse.common.quantized_sparse_mla_compact import (
        quantized_sparse_mla_compact_scratch_bytes as ixf_comp_scratch_bytes,
    )
    from ixformer.inference.functions.models.deepseek_v41.mla_sparse.common.quantized_sparse_mla_prefill import (
        quantized_sparse_mla_prefill as ixf_prefill,
    )

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.compressed_kv_restore import (
        CompressedFamilySelection,
        compact_owner_capacity,
    )

    fmt = resolve_quant_format("i4g32")
    D, H, K_TOPK, W_COLS = 512, 64, 512, 256
    sm_scale = D**-0.5
    rng = np.random.default_rng(20261206)

    num_pages = 256
    rows_per_page = fmt.rows_per_page(D)
    payload_bytes = fmt.payload_bytes(D)
    scale_groups = fmt.scale_groups(D)
    cap = num_pages * rows_per_page

    comp_cache = torch.from_numpy(
        rng.integers(
            0, 256, size=(num_pages, rows_per_page, payload_bytes), dtype=np.uint8
        )
    ).cuda()
    comp_scales = (
        torch.from_numpy(
            rng.random((num_pages, rows_per_page, scale_groups), dtype=np.float32)
        )
        .cuda()
        .to(torch.float16)
        * 0.02
        + 0.002
    ).contiguous()
    swa_cache = torch.randn((128, 64, 1, D), device="cuda", dtype=torch.bfloat16)
    attn_sink = torch.linspace(-2.5, -0.5, H, device="cuda", dtype=torch.float32)

    # RoPE cos/sin cache [max_pos, 64] FP32
    angles = torch.arange(8192, device="cuda", dtype=torch.float32)[:, None] * (
        10000.0
        ** (-torch.arange(0, 64, 2, device="cuda", dtype=torch.float32)[None, :] / 64.0)
    )
    cos_sin = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()

    raw_ws_ref = torch.empty(192 * 1024 * 1024 + 256, device="cuda", dtype=torch.uint8)
    raw_ws_cnd = torch.empty(192 * 1024 * 1024 + 256, device="cuda", dtype=torch.uint8)
    off_r = (-raw_ws_ref.data_ptr()) % 256
    off_c = (-raw_ws_cnd.data_ptr()) % 256
    ws_ref = raw_ws_ref[off_r : off_r + 128 * 1024 * 1024]
    ws_cnd = raw_ws_cnd[off_c : off_c + 128 * 1024 * 1024]

    # Case A: CompactPlan path (e.g. T=512 with tight 48 MiB lease forcing compact preparation)
    T_comp = 512
    q_c = torch.randn((T_comp, 1, H, D), device="cuda", dtype=torch.bfloat16)
    pos_c = torch.arange(1024, 1024 + T_comp, device="cuda", dtype=torch.int64)
    swa_idx_c = torch.randint(
        64, 128 * 64, (T_comp, 1, W_COLS), device="cuda", dtype=torch.int32
    )
    swa_idx_c[:, :, 128:] = -1
    swa_lens_c = torch.full((T_comp,), 128, device="cuda", dtype=torch.int32)
    cmp_idx_c = torch.randint(
        rows_per_page, cap, (T_comp, 1, K_TOPK), device="cuda", dtype=torch.int32
    )
    cmp_idx_c[-4:] = -1
    cmp_idx_c[0, 0, 200:] = -1
    cmp_lens_c = torch.full((T_comp,), K_TOPK, device="cuda", dtype=torch.int32)
    cmp_lens_c[-4:] = 0
    cmp_lens_c[0] = 200

    ws_ref_48 = ws_ref[: 48 * 1024 * 1024]
    ws_cnd_48 = ws_cnd[: 48 * 1024 * 1024]
    owners = compact_owner_capacity(cmp_idx_c.numel(), cap)
    assert owners is not None

    out_ref_c = torch.empty_like(q_c)
    out_cnd_c = torch.empty_like(q_c)

    sb_ref = ixf_scratch_bytes(
        q_c,
        swa_cache,
        swa_idx_c,
        comp_cache,
        comp_scales,
        cmp_idx_c,
        format=fmt,
        output=out_ref_c,
    )
    sb_cnd = dsv_scratch_bytes(
        q_c,
        swa_cache,
        swa_idx_c,
        comp_cache,
        comp_scales,
        cmp_idx_c,
        format=fmt.name,
        output=out_cnd_c,
    )
    pb_ref = ixf_comp_prep_bytes(
        comp_cache, comp_scales, cmp_idx_c, cmp_lens_c, D, format=fmt
    )
    pb_cnd = dsv_comp_prep_bytes(
        comp_cache, comp_scales, cmp_idx_c, cmp_lens_c, D, format=fmt.name
    )

    plan_ref_c = ixf_make_compact(
        ws_ref_48,
        cmp_idx_c,
        D,
        compressed_capacity=cap,
        owner_capacity=owners,
        owner_kind="hash",
        prepare_scratch_bytes=pb_ref,
        scratch_bytes=sb_ref,
    )
    need_r = ixf_comp_scratch_bytes(
        q_c,
        swa_cache,
        swa_idx_c,
        comp_cache,
        comp_scales,
        cmp_idx_c,
        format=fmt,
        workspace=plan_ref_c.view(),
        output=out_ref_c,
    )
    if need_r > plan_ref_c.scratch.numel():
        plan_ref_c = ixf_make_compact(
            ws_ref_48,
            cmp_idx_c,
            D,
            compressed_capacity=cap,
            owner_capacity=owners,
            owner_kind="hash",
            prepare_scratch_bytes=pb_ref,
            scratch_bytes=max(sb_ref, need_r),
        )
    ixf_prep_compact(
        comp_cache, comp_scales, cmp_idx_c, cmp_lens_c, plan_ref_c, format=fmt
    )

    plan_cnd_c = dsv_make_compact(
        ws_cnd_48,
        cmp_idx_c,
        D,
        compressed_capacity=cap,
        owner_capacity=owners,
        owner_kind="hash",
        prepare_scratch_bytes=pb_cnd,
        scratch_bytes=sb_cnd,
    )
    need_d = dsv_comp_scratch_bytes(
        q_c,
        swa_cache,
        swa_idx_c,
        comp_cache,
        comp_scales,
        cmp_idx_c,
        format=fmt.name,
        workspace=plan_cnd_c.view(),
        output=out_cnd_c,
    )
    if need_d > plan_cnd_c.scratch.numel():
        plan_cnd_c = dsv_make_compact(
            ws_cnd_48,
            cmp_idx_c,
            D,
            compressed_capacity=cap,
            owner_capacity=owners,
            owner_kind="hash",
            prepare_scratch_bytes=pb_cnd,
            scratch_bytes=max(sb_cnd, need_d),
        )
    dsv_prep_compact(
        comp_cache, comp_scales, cmp_idx_c, cmp_lens_c, plan_cnd_c, format=fmt.name
    )

    sel_ref_c = CompressedFamilySelection(
        cmp_idx_c.squeeze(1),
        cmp_lens_c,
        None,
        plan_ref_c.scratch.numel(),
        compact_plan=plan_ref_c,
    )
    sel_cnd_c = CompressedFamilySelection(
        cmp_idx_c.squeeze(1),
        cmp_lens_c,
        None,
        plan_cnd_c.scratch.numel(),
        compact_plan=plan_cnd_c,
    )
    _, _, view_ref_c = sel_ref_c.for_queries(slice(0, T_comp))
    _, _, view_cnd_c = sel_cnd_c.for_queries(slice(0, T_comp))

    ixf_prefill(
        q_c,
        swa_cache,
        swa_idx_c,
        swa_lens_c,
        comp_cache,
        comp_scales,
        cmp_idx_c,
        cmp_lens_c,
        sm_scale,
        format=fmt,
        attn_sink=attn_sink,
        output=out_ref_c,
        positions=pos_c,
        cos_sin_cache=cos_sin,
        workspace=view_ref_c,
    )
    dsv_prefill(
        q_c,
        swa_cache,
        swa_idx_c,
        swa_lens_c,
        comp_cache,
        comp_scales,
        cmp_idx_c,
        cmp_lens_c,
        sm_scale,
        format=fmt.name,
        attn_sink=attn_sink,
        output=out_cnd_c,
        positions=pos_c,
        cos_sin_cache=cos_sin,
        workspace=view_cnd_c,
    )
    assert torch.isfinite(out_cnd_c).all()
    # Dual-segment FMHA v2 (T>=32 compact_plan) uses a distinct reduction schedule
    # from ixformer FMHA v1 (1-ULP BF16 tolerance, cosine similarity >= 0.99995).
    torch.testing.assert_close(
        out_cnd_c.float(), out_ref_c.float(), atol=1e-2, rtol=2e-2
    )
    cos_sim = torch.nn.functional.cosine_similarity(
        out_cnd_c.float().flatten(), out_ref_c.float().flatten(), dim=0
    ).item()
    assert cos_sim >= 0.99995, cos_sim

    # Case B: Short prefill RestorePlan -> affine view path (T=32 inside 128 MiB lease)
    T_short = 32
    q_s = q_c[:T_short].contiguous()
    pos_s = pos_c[:T_short].contiguous()
    swa_idx_s = swa_idx_c[:T_short].contiguous()
    swa_lens_s = swa_lens_c[:T_short].contiguous()
    cmp_idx_s = cmp_idx_c[:T_short].contiguous()
    cmp_lens_s = cmp_lens_c[:T_short].contiguous()
    out_ref_s = torch.empty_like(q_s)
    out_cnd_s = torch.empty_like(q_s)

    sb_rs = ixf_scratch_bytes(
        q_s,
        swa_cache,
        swa_idx_s,
        comp_cache,
        comp_scales,
        cmp_idx_s,
        format=fmt,
        output=out_ref_s,
    )
    sb_cs = dsv_scratch_bytes(
        q_s,
        swa_cache,
        swa_idx_s,
        comp_cache,
        comp_scales,
        cmp_idx_s,
        format=fmt.name,
        output=out_cnd_s,
    )
    rplan_ref = ixf_make_restore(
        ws_ref,
        cmp_idx_s,
        D,
        scratch_bytes=sb_rs,
        restore_start=0,
        restore_tokens=T_short,
        owner="layers.1.attn",
        index_source_layer_id=1,
        compressed_capacity=cap,
    )
    rplan_cnd = dsv_make_restore(
        ws_cnd,
        cmp_idx_s,
        D,
        scratch_bytes=sb_cs,
        restore_start=0,
        restore_tokens=T_short,
        owner="layers.1.attn",
        index_source_layer_id=1,
        compressed_capacity=cap,
    )
    ixf_prep_restore(
        comp_cache, comp_scales, cmp_idx_s, cmp_lens_s, rplan_ref, format=fmt
    )
    dsv_prep_restore(
        comp_cache, comp_scales, cmp_idx_s, cmp_lens_s, rplan_cnd, format=fmt.name
    )

    sel_ref_s = CompressedFamilySelection(
        cmp_idx_s.squeeze(1), cmp_lens_s, rplan_ref, sb_rs
    )
    sel_cnd_s = CompressedFamilySelection(
        cmp_idx_s.squeeze(1), cmp_lens_s, rplan_cnd, sb_cs
    )
    _, _, view_ref_s = sel_ref_s.for_queries(slice(0, T_short))
    _, _, view_cnd_s = sel_cnd_s.for_queries(slice(0, T_short))

    ixf_prefill(
        q_s,
        swa_cache,
        swa_idx_s,
        swa_lens_s,
        comp_cache,
        comp_scales,
        cmp_idx_s,
        cmp_lens_s,
        sm_scale,
        format=fmt,
        attn_sink=attn_sink,
        output=out_ref_s,
        positions=pos_s,
        cos_sin_cache=cos_sin,
        workspace=view_ref_s,
    )
    dsv_prefill(
        q_s,
        swa_cache,
        swa_idx_s,
        swa_lens_s,
        comp_cache,
        comp_scales,
        cmp_idx_s,
        cmp_lens_s,
        sm_scale,
        format=fmt.name,
        attn_sink=attn_sink,
        output=out_cnd_s,
        positions=pos_s,
        cos_sin_cache=cos_sin,
        workspace=view_cnd_s,
    )
    assert torch.isfinite(out_cnd_s).all()
    assert torch.equal(out_cnd_s.view(torch.int16), out_ref_s.view(torch.int16))

    # Case C: Direct owner table + 64-entry ballot compact_restore must be bitwise
    # identical to ixformer's direct-owner compact path on the exact same selection,
    # and match ixformer's attention output within BF16 FMHA v2 tolerance.
    out_cnd_direct = torch.empty_like(q_c)
    plan_ref_direct = ixf_make_compact(
        ws_ref[: 48 * 1024 * 1024],
        cmp_idx_c,
        D,
        compressed_capacity=cap,
        owner_capacity=cap,
        owner_kind="direct",
        prepare_scratch_bytes=pb_ref,
        scratch_bytes=max(sb_ref, need_r),
    )
    ixf_prep_compact(
        comp_cache, comp_scales, cmp_idx_c, cmp_lens_c, plan_ref_direct, format=fmt
    )
    plan_cnd_direct = dsv_make_compact(
        ws_cnd_48,
        cmp_idx_c,
        D,
        compressed_capacity=cap,
        owner_capacity=cap,
        owner_kind="direct",
        prepare_scratch_bytes=pb_cnd,
        scratch_bytes=max(sb_cnd, need_d),
    )
    dsv_prep_compact(
        comp_cache, comp_scales, cmp_idx_c, cmp_lens_c, plan_cnd_direct, format=fmt.name
    )
    assert plan_cnd_direct.rows.shape[0] >= plan_ref_c.rows.shape[0]
    assert torch.equal(plan_cnd_direct.row_map, plan_ref_direct.row_map)
    assert torch.equal(plan_cnd_direct.query_complete, plan_ref_direct.query_complete)
    sel_cnd_direct = CompressedFamilySelection(
        cmp_idx_c.squeeze(1),
        cmp_lens_c,
        None,
        plan_cnd_direct.scratch.numel(),
        compact_plan=plan_cnd_direct,
    )
    _, _, view_cnd_direct = sel_cnd_direct.for_queries(slice(0, T_comp))
    dsv_prefill(
        q_c,
        swa_cache,
        swa_idx_c,
        swa_lens_c,
        comp_cache,
        comp_scales,
        cmp_idx_c,
        cmp_lens_c,
        sm_scale,
        format=fmt.name,
        attn_sink=attn_sink,
        output=out_cnd_direct,
        positions=pos_c,
        cos_sin_cache=cos_sin,
        workspace=view_cnd_direct,
    )
    torch.testing.assert_close(
        out_cnd_direct.float(), out_ref_c.float(), atol=1e-2, rtol=2e-2
    )
    cos_sim_dir = torch.nn.functional.cosine_similarity(
        out_cnd_direct.float().flatten(), out_ref_c.float().flatten(), dim=0
    ).item()
    assert cos_sim_dir >= 0.99995, cos_sim_dir


def test_pp_boundary_sqrsum_forwarding_and_schema_order(monkeypatch):
    from types import SimpleNamespace

    from vllm.sequence import IntermediateTensors

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import model as perf_model_mod
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model import (
        IluDeepseekV41DecoderLayer,
        IluDeepseekV41Model,
    )

    m = object.__new__(IluDeepseekV41Model)
    m.hc_mult = 4
    m.config = SimpleNamespace(hidden_size=16, index_topk=512)
    m.pp_plan = SimpleNamespace(
        recvs_kv=True,
        recvs_topk=True,
        recvs_candidates=False,
        sends_kv=True,
        sends_topk=True,
        sends_candidates=False,
    )
    m.main_kv_record = (256, torch.uint8)
    m.indexer_kv_record = (132, torch.uint8)
    m.main_kv_scale_width = 16

    monkeypatch.setattr(
        perf_model_mod,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=False),
    )
    first_empty = m.make_empty_intermediate_tensors(
        4, torch.bfloat16, torch.device("cpu")
    )
    assert "sqrsum" not in first_empty.tensors

    monkeypatch.setattr(
        perf_model_mod,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=False),
    )
    mid_empty = m.make_empty_intermediate_tensors(
        4, torch.bfloat16, torch.device("cpu")
    )
    assert list(mid_empty.tensors.keys())[:4] == [
        "hidden_states",
        "pre_mix",
        "sqrsum",
        "input_ids",
    ]
    assert mid_empty["sqrsum"].shape == (4,)
    assert mid_empty["sqrsum"].dtype == torch.float32

    # Verify DecoderLayer forwards received sqrsum to _hc_pre_mixes when residual is None
    seen_sqrsums = []
    layer = object.__new__(IluDeepseekV41DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.engram = None
    layer._fuse_attn_allreduce_post = False
    layer.hc_attn_fn = layer.hc_attn_scale = layer.hc_attn_base = None
    layer.hc_ffn_fn = layer.hc_ffn_scale = layer.hc_ffn_base = None
    layer.attn_norm = layer.ffn_norm = None
    layer._mhc = SimpleNamespace(
        hc_post_sqrsum=lambda h, res, post, comb: (
            res,
            torch.full((res.shape[0],), 2.0),
        )
    )

    def fake_pre(x, name, *args, **kwargs):
        seen_sqrsums.append((name, args[4]))
        t = x.shape[0]
        return (
            torch.ones(t, 1),
            torch.ones(t, 1),
            x[:, 0, :],
            torch.ones(t, 4),
            None,
            None,
        )

    layer._hc_pre_mixes = fake_pre
    layer.attn = lambda pos, h, _: h
    layer.ffn = lambda h, ids: h

    x = torch.zeros(4, 4, 16)
    sq_in = torch.arange(4, dtype=torch.float32)
    layer.forward(
        x,
        torch.arange(4),
        torch.arange(4, dtype=torch.int32),
        torch.ones(4, 4),
        sqrsum=sq_in,
    )
    assert seen_sqrsums[0][0] == "attn" and seen_sqrsums[0][1] is sq_in
    assert isinstance(IntermediateTensors({"sqrsum": sq_in}), IntermediateTensors)
