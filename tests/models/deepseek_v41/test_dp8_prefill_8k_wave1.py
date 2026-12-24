# SPDX-License-Identifier: Apache-2.0
"""Regression tests for DeepSeek-V4.1 ivcore30 8K prefill Wave 1 PR #469."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_iluvatar.model_executor.layers.quantization.common import fp8_input
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import (
    dp8_extensions,
    dp8_fast_ops,
    dp8_indexer_metadata,
)


def test_swiglu_quantizer_hook_respects_perf_and_fast_ops_switches(monkeypatch):
    """Disabled perf/fast-ops flags must neither register hooks nor import dsv41_kernels."""
    monkeypatch.setattr(dp8_extensions, "_registered", False)
    fp8_input.unregister_clamped_swiglu_quantizer()

    # Track whether dsv41_kernels is ever imported while switches are off.
    saved_mod = sys.modules.pop("dsv41_kernels", None)
    saved_sub = sys.modules.pop("dsv41_kernels.prefill_dp8_ops", None)
    try:
        # 1. VLLM_ILU_DSV41_PERF=0 -> no hook registered, no dsv41_kernels import
        monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "0")
        monkeypatch.setenv("DP8_FAST_OPS", "1")
        dp8_extensions.register_dp8_extensions()
        assert fp8_input._CLAMPED_SWIGLU_QUANTIZER is None
        assert "dsv41_kernels" not in sys.modules

        # 2. VLLM_ILU_DSV41_PERF=1, DP8_FAST_OPS=0 (another DP8 flag on) -> no hook
        monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
        monkeypatch.setenv("DP8_FAST_OPS", "0")
        monkeypatch.setenv("DP8_T3_CE_AG", "1")
        dp8_extensions.register_dp8_extensions()
        assert fp8_input._CLAMPED_SWIGLU_QUANTIZER is None
        assert "dsv41_kernels" not in sys.modules
        dp8_extensions.unregister_dp8_extensions()

        # 3. VLLM_ILU_DSV41_PERF=1, DP8_FAST_OPS=1 on ivcore30 -> hook registered and unregistered
        monkeypatch.setenv("DP8_FAST_OPS", "1")
        monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.is_ivcore30", lambda: True)
        dp8_extensions.register_dp8_extensions()
        assert (
            fp8_input._CLAMPED_SWIGLU_QUANTIZER is dp8_fast_ops.try_silu_clamp_fp8_fast
        )
        dp8_extensions.unregister_dp8_extensions()
        assert fp8_input._CLAMPED_SWIGLU_QUANTIZER is None
    finally:
        dp8_extensions.unregister_dp8_extensions()
        fp8_input.unregister_clamped_swiglu_quantizer()
        if saved_mod is not None:
            sys.modules["dsv41_kernels"] = saved_mod
        if saved_sub is not None:
            sys.modules["dsv41_kernels.prefill_dp8_ops"] = saved_sub


def test_ffn_strip_output_single_strip_materialize_is_idempotent():
    """Calling materialize() twice on single-strip FfnStripOutput must not double-add shared0."""
    torch.manual_seed(0)
    t_local, hidden = 16, 64
    routed = torch.randn((t_local, hidden), dtype=torch.bfloat16)
    shared0 = torch.randn((t_local, hidden), dtype=torch.bfloat16)
    expected = routed + shared0

    routed_buf = routed.clone()
    out = dp8_fast_ops.FfnStripOutput(
        rs_strips=[routed_buf],
        shared0=shared0,
        shared1=None,
        t_split=t_local,
        t_local=t_local,
        hidden=hidden,
        org_shape=torch.Size((t_local, hidden)),
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )

    with torch.no_grad():
        first = out.materialize()
        second = out.materialize()
    assert first.data_ptr() == routed_buf.data_ptr()
    assert second.data_ptr() == routed_buf.data_ptr()
    torch.testing.assert_close(first, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(second, expected, rtol=0.0, atol=0.0)
    assert out.shared0 is None


def test_paired_prefill_handles_bulk_h1_single_full_strip(monkeypatch):
    """paired_prefill must slice single [8192, 5120] bulk_h1 output into all 3 stripes."""
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import (
        dp8_moe_backend,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import (
        paired_prefill as paired_mod,
    )

    tokens, hidden = 16384, 5120
    widths = (1536, 1792, 1792)
    strips = []
    off = 0
    for w in widths:
        strips.append((None, None, off, w))
        off += w

    hs = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    weights = torch.ones((tokens, 6), dtype=torch.float32)
    ids = torch.zeros((tokens, 6), dtype=torch.int32)
    expected_full = (
        torch.arange(tokens * hidden, dtype=torch.float32)
        .reshape(tokens, hidden)
        .to(torch.bfloat16)
    )

    call_idx = {"n": 0}

    class _FakeComm:
        def prepare_next_ag_input(self, shape, dtype, stream=None):
            return torch.empty(shape, dtype=dtype)

        def launch_ag_zero_copy(self, view, stream=None, input_is_staged=False):
            return view

        def wait_ag_zero_copy(self, handle, stream=None):
            return handle

    def _fake_pack(*args, **kwargs):
        return None

    def _fake_prepare_chunk(*args, **kwargs):
        return None

    def _fake_run_t3_ce_2half_rs(*args, **kwargs):
        idx = call_idx["n"]
        call_idx["n"] += 1
        lo = idx * 8192
        # Simulate bulk_h1=True returning a single full-width [8192, 5120] tensor.
        return [expected_full[lo : lo + 8192].clone()], None

    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: None)
    monkeypatch.setattr(paired_mod.ops, "moe_ep_pack_fp8_routed", _fake_pack)
    monkeypatch.setattr(
        paired_mod.ops, "moe_ep_unpack_fp8_routed_meta", lambda *a, **k: None
    )
    monkeypatch.setattr(paired_mod, "prepare_chunk", _fake_prepare_chunk)
    monkeypatch.setattr(
        dp8_moe_backend.DP8MoEExtension,
        "run_t3_ce_2half_rs",
        staticmethod(_fake_run_t3_ce_2half_rs),
    )

    scratch_pool: dict[str, torch.Tensor] = {}

    def _fake_scratch(device, name, shape, dtype):
        t = torch.empty(shape, dtype=dtype)
        scratch_pool[name] = t
        return t

    monkeypatch.setattr(dp8_fast_ops, "get_scratch", _fake_scratch)

    res = paired_mod.paired_prefill(
        hs=hs,
        weights=weights,
        ids=ids,
        strips=strips,
        compute=SimpleNamespace(local_num_experts=16),
        runtime_weights=None,
        expert_map=None,
        group=None,
        comm=_FakeComm(),
        comm_ctx=None,
        shared_fn=None,
        prequant=False,
        register=lambda *a: None,
        unregister=lambda *a: None,
        deferred=None,
        org_shape=hs.shape,
    )

    assert len(res.rs_strips) == 3
    assert [s.shape for s in res.rs_strips] == [(tokens, w) for w in widths]
    mat = res.materialize()
    torch.testing.assert_close(mat, expected_full, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "max_batched_tokens,query_lens,seq_lens,expect_rect,expect_multi_mb",
    [
        # budget=8191 (<8192): rect stays False
        (8191, [4096, 4095], [4096, 4095], False, False),
        # budget=8192, single request <=8192: rect=True, multi_mb not applied (num_prefills==1)
        (8192, [8192], [8192], True, False),
        # budget=8192, mixed batch (num_prefills>1, max_q<=8192): rect=True + multi_mb applied
        (8192, [4096, 4096], [8192, 8192], True, True),
        # single request max_q > 8192: rect falls back to False
        (16384, [8193], [8193], False, False),
        # mixed batch with max_q > 8192: rect falls back to False BEFORE overriding max_logits_bytes
        (16384, [8193, 2048], [8193, 2048], False, False),
    ],
)
def test_dp8_indexer_bf16_rect_and_max_logits_bytes_gating(
    monkeypatch,
    max_batched_tokens,
    query_lens,
    seq_lens,
    expect_rect,
    expect_multi_mb,
):
    """Verify DP8_INDEXER_BF16_RECT boundary at 8191/8192, max_q>8192 fallback, and mixed batches."""
    monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("DP8_INDEXER_BF16_RECT", "1")
    monkeypatch.setenv("DP8_FAST_OPS", "1")
    monkeypatch.setenv("DP8_INDEXER_MULTI_MB", "384")
    monkeypatch.setattr(
        dp8_indexer_metadata.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 64
    )
    monkeypatch.setattr(
        dp8_indexer_metadata.ilu_envs, "VLLM_ILU_V41_INDEXER_FAST_META", False
    )

    recorded: dict[str, object] = {}
    orig_split = dp8_indexer_metadata.split_indexer_prefill_chunks

    def _spy_split(
        seq_lens_cpu,
        q_lens_cpu,
        max_buf,
        max_logits_bytes,
        request_offset=0,
        bf16_rectangular=False,
    ):
        recorded["max_logits_bytes"] = max_logits_bytes
        recorded["bf16_rectangular"] = bf16_rectangular
        return orig_split(
            seq_lens_cpu,
            q_lens_cpu,
            max_buf,
            max_logits_bytes,
            request_offset=request_offset,
            bf16_rectangular=bf16_rectangular,
        )

    monkeypatch.setattr(
        dp8_indexer_metadata, "split_indexer_prefill_chunks", _spy_split
    )

    builder = object.__new__(dp8_indexer_metadata.DP8IndexerMetadataBuilder)
    builder.pcp_world_size = 1
    builder.dcp_world_size = 1
    builder.cp_kv_cache_interleave_size = 1
    builder.compress_ratio = 1
    builder.use_flattening = False
    builder._use_v41_indexer_fast_meta = False
    builder._fused_glm5next_decode_metadata = True
    builder.max_prefill_buffer_size = 262144
    builder.device = torch.device("cpu")
    builder.kv_cache_spec = SimpleNamespace(num_states=64)
    builder.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_batched_tokens)
    )
    builder.build_one_prefill_chunk = lambda *a, **k: SimpleNamespace(
        req_slice=a[0], query_slice=a[1]
    )

    n_req = len(query_lens)
    total_tok = sum(query_lens)
    builder.req_id_per_token_buffer = torch.empty(total_tok, dtype=torch.int32)
    qsl = torch.tensor(
        [0] + [sum(query_lens[: i + 1]) for i in range(n_req)], dtype=torch.int32
    )
    sl = torch.tensor(seq_lens, dtype=torch.int32)
    bt = torch.zeros((n_req, 256), dtype=torch.int32)
    cm = SimpleNamespace(
        num_reqs=n_req,
        num_actual_tokens=total_tok,
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        query_start_loc_cpu=qsl,
        query_start_loc=qsl,
        seq_lens_cpu_upper_bound=sl,
        seq_lens=sl,
        slot_mapping=torch.arange(total_tok, dtype=torch.int64),
        block_table_tensor=bt,
        is_prefilling=torch.ones(n_req, dtype=torch.bool),
        token_to_req_indices=lambda buf: torch.zeros(total_tok, dtype=torch.int32),
    )

    meta = builder.build(0, cm)
    assert meta.prefill is not None
    assert len(meta.prefill.chunks) >= 1
    assert recorded["bf16_rectangular"] is expect_rect
    expected_bytes = (384 if expect_multi_mb else 64) * 1024 * 1024
    assert recorded["max_logits_bytes"] == expected_bytes


def test_clamped_swiglu_hook_errors_propagate(monkeypatch):
    """Hook exceptions must not be swallowed silently by try_quantize_clamped_swiglu."""
    import types

    fake_ixfops = types.SimpleNamespace(
        clamped_swiglu_bf16_fp8=lambda *a, **k: None,
        alloc_readsafe_scale=lambda n, rows, device=None: torch.empty(
            (n, rows), dtype=torch.float32
        ),
    )
    fake_inf = types.SimpleNamespace(functions=fake_ixfops)
    fake_ixf = types.SimpleNamespace(inference=fake_inf)
    monkeypatch.setitem(sys.modules, "ixformer", fake_ixf)
    monkeypatch.setitem(sys.modules, "ixformer.inference", fake_inf)
    monkeypatch.setitem(sys.modules, "ixformer.inference.functions", fake_ixfops)

    class _FakeTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    gate_up = torch.zeros((4, 4608), dtype=torch.bfloat16).as_subclass(_FakeTensor)
    layer = SimpleNamespace(
        tp_size=1,
        bias=None,
        reduce_results=False,
        weight=SimpleNamespace(dtype=torch.float8_e4m3fn, shape=(5120, 2304)),
    )

    def _boom(g, s, lim):
        raise RuntimeError("synthetic cuda error")

    fp8_input.register_clamped_swiglu_quantizer(_boom)
    try:
        with pytest.raises(RuntimeError, match="synthetic cuda error"):
            fp8_input.try_quantize_clamped_swiglu(layer, gate_up, 7.0)
    finally:
        fp8_input.unregister_clamped_swiglu_quantizer()
