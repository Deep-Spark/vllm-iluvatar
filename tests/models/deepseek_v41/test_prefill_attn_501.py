# SPDX-License-Identifier: Apache-2.0
"""BI-V150S GPU contract & numerical/bitwise parity tests for Stage 3 Prefill Attention Reader (prefill_attn_501)."""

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


def _assert_fmha_v2_parity(actual: torch.Tensor, ref: torch.Tensor) -> None:
    """Check BF16 numerical parity between dual-segment FMHA v2 and ixformer FMHA v1.

    FMHA v2 uses a distinct reduction schedule from FMHA v1, so attention outputs
    are verified with BF16 numerical tolerances (atol=1e-2, rtol=2e-2) and
    cosine similarity >= 0.99995 rather than bitwise equality.
    """
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.float(), ref.float(), atol=1e-2, rtol=2e-2)
    cos_sim = torch.nn.functional.cosine_similarity(
        actual.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos_sim >= 0.99995, cos_sim


@pytest.mark.skipif(
    not _has_dsv41_mla(), reason="Requires BI-V150S CUDA + dsv41_ops + ixformer"
)
@torch.inference_mode()
def test_prefill_attn_501_compact_and_restore_family_parity():
    """Verify RestorePlan and compact metadata bitwise, and FMHA v2 outputs in BF16.

    Case B (RestorePlan) and Case C (row_map/query_complete) assert bitwise
    equality; Case A/C dual-segment FMHA v2 attention outputs assert BF16
    numerical parity (atol=1e-2, rtol=2e-2, cosine similarity >= 0.99995).
    """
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
    _assert_fmha_v2_parity(out_cnd_c, out_ref_c)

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
    _assert_fmha_v2_parity(out_cnd_direct, out_ref_c)


@pytest.mark.parametrize("num_tokens", [4, 24])
def test_pp_boundary_sqrsum_forwarding_and_schema_order(monkeypatch, num_tokens):
    """Exercise two adjacent PP stages through _forward_full for T<=16 and T>16."""
    from types import SimpleNamespace

    from vllm.sequence import IntermediateTensors

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import model as perf_model_mod
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model import (
        IluDeepseekV41DecoderLayer,
        IluDeepseekV41Model,
    )

    hc_mult = 4
    hidden_size = 16
    index_topk = 512
    buf_cap = 32
    candidate_cols = 8
    main_kv_width = 256
    main_kv_scale_width = 16
    indexer_kv_width = 132

    class _FakeMhc:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int]] = []
            self.last_boundary_sqrsum: torch.Tensor | None = None

        def hc_post_with_sqrsum(self, x, res, post, comb):
            t = res.shape[0]
            self.calls.append(("hc_post_with_sqrsum", t))
            sq = res.float().pow(2).sum(dim=(-2, -1)) + torch.arange(
                1, t + 1, dtype=torch.float32
            )
            self.last_boundary_sqrsum = sq
            return res, sq

        def hc_post_sqrsum(self, x, res, post, comb):
            t = res.shape[0]
            self.calls.append(("hc_post_sqrsum", t))
            # Mirror real mhc.hc_post_sqrsum: 2D partials for T<=16, 1D for T>16.
            if t <= 16:
                sq = torch.full((t, hc_mult), 2.0, dtype=torch.float32)
            else:
                sq = torch.full((t,), 2.0, dtype=torch.float32)
            return res, sq

        def hc_post(self, x, res, post, comb):
            self.calls.append(("hc_post", res.shape[0]))
            return res

        def hc_pre(self, x, pre_mix):
            self.calls.append(("hc_pre", x.shape[0]))
            return x[:, 0, :]

    class _FakeAttn:
        def __init__(self) -> None:
            self.accepted_kv_calls = 0

        def __call__(self, pos, h, _):
            return h

        def accept_remote_kv(
            self,
            main_rows,
            indexer_rows,
            topk_rows,
            positions,
            main_scale_rows=None,
        ) -> None:
            self.accepted_kv_calls += 1

    def _make_layer(
        layer_id: int,
        fake_mhc: _FakeMhc,
        seen: list[tuple[int, str, torch.Tensor | None]],
    ) -> IluDeepseekV41DecoderLayer:
        layer = object.__new__(IluDeepseekV41DecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.engram = None
        layer._fuse_attn_allreduce_post = False
        layer.hc_attn_fn = layer.hc_attn_scale = layer.hc_attn_base = None
        layer.hc_ffn_fn = layer.hc_ffn_scale = layer.hc_ffn_base = None
        layer.attn_norm = layer.ffn_norm = None
        layer._mhc = fake_mhc

        def fake_pre(x, name, *args, **kwargs):
            seen.append((layer_id, name, args[4]))
            t = x.shape[0]
            return (
                torch.ones(t, hc_mult, dtype=torch.float32),
                torch.ones(t, hc_mult, hc_mult, dtype=torch.float32),
                x[:, 0, :],
                torch.ones(t, hc_mult, dtype=torch.float32),
                None,
                None,
            )

        layer._hc_pre_mixes = fake_pre
        layer.attn = _FakeAttn()
        layer.ffn = lambda h, ids: h
        return layer

    def _make_stage(
        *,
        pp_plan: SimpleNamespace,
        start_layer: int,
        end_layer: int,
        layers: list[IluDeepseekV41DecoderLayer | None],
        fake_mhc: _FakeMhc,
        candidate_fill: int,
    ) -> IluDeepseekV41Model:
        stage = object.__new__(IluDeepseekV41Model)
        stage.hc_mult = hc_mult
        stage.config = SimpleNamespace(hidden_size=hidden_size, index_topk=index_topk)
        stage.pp_plan = pp_plan
        stage.start_layer = start_layer
        stage.end_layer = end_layer
        stage.layers = layers
        stage.aux_hidden_state_layers = ()
        stage.image_dead_token_id = None
        stage.engram_hash = None
        stage.engram_layout = None
        stage._mhc = fake_mhc
        stage.relays_kv = False
        stage.main_kv_record = (main_kv_width, torch.uint8)
        stage.indexer_kv_record = (indexer_kv_width, torch.uint8)
        stage.main_kv_scale_width = main_kv_scale_width
        stage._initial_pre_mix = torch.zeros(buf_cap, hc_mult, dtype=torch.float32)
        stage._initial_pre_mix[:, 0] = 1.0
        stage.embed_input_ids = (
            lambda ids: torch.arange(ids.shape[0] * hidden_size, dtype=torch.float32)
            .reshape(ids.shape[0], hidden_size)
            .to(torch.bfloat16)
            * 0.01
        )
        stage.main_kv_rows = (
            (torch.arange(buf_cap * main_kv_width, dtype=torch.int64) % 251)
            .to(torch.uint8)
            .reshape(buf_cap, main_kv_width)
        )
        stage.main_kv_scale_rows = torch.full(
            (buf_cap, main_kv_scale_width), 0.5, dtype=torch.float16
        )
        stage.indexer_kv_rows = (
            (torch.arange(buf_cap * indexer_kv_width, dtype=torch.int64) % 241)
            .to(torch.uint8)
            .reshape(buf_cap, indexer_kv_width)
        )
        stage.topk_indices_buffer = torch.arange(
            buf_cap * index_topk, dtype=torch.int32
        ).reshape(buf_cap, index_topk)
        if candidate_fill < 0:
            stage.candidate_idxs_buffer = torch.full(
                (buf_cap, candidate_cols), candidate_fill, dtype=torch.int32
            )
        else:
            stage.candidate_idxs_buffer = torch.arange(
                buf_cap * candidate_cols, dtype=torch.int32
            ).reshape(buf_cap, candidate_cols)
        stage.norm = lambda x: x
        return stage

    seen0: list[tuple[int, str, torch.Tensor | None]] = []
    mhc0 = _FakeMhc()
    layer0 = _make_layer(0, mhc0, seen0)
    stage0 = _make_stage(
        pp_plan=SimpleNamespace(
            recvs_kv=False,
            recvs_topk=False,
            recvs_candidates=False,
            sends_kv=True,
            sends_topk=True,
            sends_candidates=True,
        ),
        start_layer=0,
        end_layer=1,
        layers=[layer0],
        fake_mhc=mhc0,
        candidate_fill=0,
    )

    seen1: list[tuple[int, str, torch.Tensor | None]] = []
    mhc1 = _FakeMhc()
    layer1 = _make_layer(1, mhc1, seen1)
    layer2 = _make_layer(2, mhc1, seen1)
    stage1 = _make_stage(
        pp_plan=SimpleNamespace(
            recvs_kv=True,
            recvs_topk=True,
            recvs_candidates=True,
            sends_kv=False,
            sends_topk=False,
            sends_candidates=False,
            forwarder=1,
        ),
        start_layer=1,
        end_layer=3,
        layers=[None, layer1, layer2],
        fake_mhc=mhc1,
        candidate_fill=-1,
    )

    # Stage 0: sender rank produces full IntermediateTensors contract.
    monkeypatch.setattr(
        perf_model_mod,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=False),
    )
    first_empty = stage0.make_empty_intermediate_tensors(
        num_tokens, torch.bfloat16, torch.device("cpu")
    )
    assert "sqrsum" not in first_empty.tensors
    assert "input_ids" not in first_empty.tensors

    input_ids = torch.arange(num_tokens, dtype=torch.int64)
    positions = torch.arange(num_tokens, dtype=torch.int64)
    sent = stage0._forward_full(input_ids, positions, None)
    assert isinstance(sent, IntermediateTensors)
    assert ("hc_post_with_sqrsum", num_tokens) in mhc0.calls
    assert seen0[0] == (0, "attn", None)
    assert mhc0.last_boundary_sqrsum is not None

    # Stage 1: verify exact key order, shapes, and dtypes against receiver schema.
    monkeypatch.setattr(
        perf_model_mod,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True),
    )
    recv_empty = stage1.make_empty_intermediate_tensors(
        num_tokens, torch.bfloat16, torch.device("cpu")
    )
    expected_keys = [
        "hidden_states",
        "pre_mix",
        "sqrsum",
        "input_ids",
        "main_kv",
        "main_kv_scales",
        "indexer_kv",
        "topk",
        "candidates",
    ]
    assert list(recv_empty.tensors.keys()) == expected_keys
    assert list(sent.tensors.keys()) == list(recv_empty.tensors.keys())
    for key, recv_tensor in recv_empty.tensors.items():
        sent_tensor = sent[key]
        assert sent_tensor.shape == recv_tensor.shape, key
        assert sent_tensor.dtype == recv_tensor.dtype, key
    assert sent["sqrsum"].shape == (num_tokens,)
    assert sent["sqrsum"].dtype == torch.float32
    assert torch.equal(sent["sqrsum"], mhc0.last_boundary_sqrsum)

    # Simulate PP runner copy into receiver buffers and execute Stage 1.
    for key in recv_empty.tensors:
        recv_empty[key].copy_(sent[key])

    out = stage1._forward_full(None, positions, recv_empty)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (num_tokens, hidden_size)
    assert out.dtype == torch.bfloat16
    assert layer1.attn.accepted_kv_calls == 1
    assert torch.equal(stage1.candidate_idxs_buffer[:num_tokens], sent["candidates"])

    # First layer receives sender's sqrsum; second layer gets intra-stage output.
    assert seen1[0][0] == 1 and seen1[0][1] == "attn"
    assert seen1[0][2] is recv_empty["sqrsum"]
    assert torch.equal(seen1[0][2], mhc0.last_boundary_sqrsum)

    expected_intra_shape = (num_tokens, hc_mult) if num_tokens <= 16 else (num_tokens,)
    assert seen1[2][0] == 2 and seen1[2][1] == "attn"
    assert seen1[2][2] is not recv_empty["sqrsum"]
    assert seen1[2][2].shape == expected_intra_shape
