# SPDX-License-Identifier: Apache-2.0
"""Unit tests for zero-sync SWA prefill metadata and duplicate kernel skip."""

from __future__ import annotations

import pytest
import torch
from vllm.v1.attention.backend import CommonAttentionMetadata

from tests.conftest import requires_cuda
from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_swa_metadata import (
    DP8SWAMetadataMixin,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.attn_step_cache import (
    attn_metadata_step_scope,
    replay_start_cpu_scope,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_sparse_swa import (
    IluDeepseekSparseSWAMetadataBuilder,
)


@pytest.fixture(autouse=True)
def enable_model_perf(monkeypatch):
    from vllm_iluvatar.ilu_util import arch

    # CI unit tests run on the ivcore11 image. The TG300 subswitches stay off
    # unless the process reports ivcore30.
    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setattr(arch, "is_ivcore11", lambda: False)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")


class DP8SWAMetadataBuilder(DP8SWAMetadataMixin, IluDeepseekSparseSWAMetadataBuilder):
    """Model-side SWA builder used by the DP8 prefill metadata tests."""

    def build(self, *args, _skip_decode_swa_kernel=False, **kwargs):
        return self._build_prefill_metadata(
            *args, _skip_decode_swa_kernel=_skip_decode_swa_kernel, **kwargs
        )


def _make_stub_swa_builder(
    window_size: int = 512,
    block_size: int = 64,
    max_num_batched_tokens: int = 8192,
    max_num_reqs: int = 32,
    device: torch.device | None = None,
) -> DP8SWAMetadataBuilder:
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    b = object.__new__(DP8SWAMetadataBuilder)
    b.device = device
    b.window_size = window_size
    b.block_size = block_size
    b.max_model_len = 131072
    b.max_num_batched_tokens = max_num_batched_tokens
    b.decode_threshold = 1
    b.is_dspark = False
    b.noncausal_index_width = 0
    b._layer_types = set()
    b.token_to_req_indices = torch.zeros(
        max_num_batched_tokens, dtype=torch.int32, device=device
    )
    b.is_valid_token = torch.zeros(
        max_num_batched_tokens, dtype=torch.bool, device=device
    )
    b.no_replay_start = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
    b._replay_start_buffer = torch.zeros_like(b.no_replay_start)
    b.decode_swa_indices = torch.zeros(
        (max_num_batched_tokens, 1, window_size), dtype=torch.int32, device=device
    )
    b.decode_swa_lens = torch.zeros(
        max_num_batched_tokens, dtype=torch.int32, device=device
    )
    b.decode_swa_indices_noncausal = None
    b.prefill_swa_indices = torch.zeros(
        (max_num_batched_tokens, 1, window_size), dtype=torch.int32, device=device
    )
    b.prefill_swa_lens = torch.zeros(
        max_num_batched_tokens, dtype=torch.int32, device=device
    )
    b._swa_ring_size = 4
    b._swa_ring_idx = 0
    b._swa_pin_ring = None
    # Exercise the V4.1 fast-metadata implementation on the shared builder stub.
    b._use_v41_swa_fast_meta = True
    return b


def _make_common_meta(
    qsl: list[int],
    seq_lens: list[int],
    block_table: torch.Tensor,
    device: torch.device,
) -> CommonAttentionMetadata:
    num_reqs = len(seq_lens)
    num_tokens = qsl[-1]
    qsl_cpu = torch.tensor(qsl, dtype=torch.int32)
    sl_cpu = torch.tensor(seq_lens, dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=qsl_cpu.to(device),
        query_start_loc_cpu=qsl_cpu,
        seq_lens=sl_cpu.to(device),
        seq_lens_cpu_upper_bound=sl_cpu,
        num_reqs=num_reqs,
        num_actual_tokens=num_tokens,
        max_query_len=int(torch.diff(qsl_cpu).max().item()),
        max_seq_len=int(sl_cpu.max().item()),
        block_table_tensor=block_table,
        slot_mapping=torch.arange(
            64, 64 + num_tokens, dtype=torch.int64, device=device
        ),
        causal=True,
    )


@requires_cuda
@pytest.mark.parametrize(
    "qsl,seq_lens,replay_starts",
    [
        # Pure prefill with bounded replay (126976 cached + 4096 new, replay_start=126464)
        ([0, 4096, 8192], [131072, 131072], [126464, 126464]),
        # Pure prefill without replay (replay_start=None -> 0)
        ([0, 512, 1536], [2048, 8192], None),
        # Mixed decode + prefill with asymmetric replay_starts (including rs > prefix)
        ([0, 1, 2, 1026, 2050], [300, 900, 4096, 131072], [0, 0, 4000, 126976]),
    ],
)
def test_swa_fast_meta_matches_gpu_kernel_and_shares_across_groups(
    monkeypatch, cuda_device, qsl, seq_lens, replay_starts
):
    device = torch.device(cuda_device)
    b_ref = _make_stub_swa_builder(window_size=512, block_size=64, device=device)
    b_fast_g0 = _make_stub_swa_builder(window_size=512, block_size=64, device=device)
    b_fast_g1 = _make_stub_swa_builder(window_size=512, block_size=64, device=device)

    num_reqs = len(seq_lens)
    bt0 = torch.arange(num_reqs * 2100, dtype=torch.int32, device=device).view(
        num_reqs, 2100
    )
    bt1 = bt0 + 10000
    rs_cpu = (
        torch.tensor(replay_starts, dtype=torch.int32)
        if replay_starts is not None
        else None
    )
    rs_gpu = rs_cpu.to(device) if rs_cpu is not None else None

    monkeypatch.setenv("VLLM_ILU_DS4_PREFILL_OPT", "1")
    monkeypatch.setenv("VLLM_ILU_DS4_PREFILL_AS_DECODE", "0")

    # Legacy reference (GPU gather_lens kernel + .item() sync).
    monkeypatch.setenv("VLLM_ILU_V41_SWA_FAST_META", "0")
    assert ilu_envs.VLLM_ILU_V41_SWA_FAST_META is False
    cm_ref0 = _make_common_meta(qsl, seq_lens, bt0, device)
    cm_ref1 = _make_common_meta(qsl, seq_lens, bt1, device)
    meta_ref0 = b_ref.build(0, cm_ref0, replay_start=rs_gpu)
    meta_ref1 = b_ref.build(0, cm_ref1, replay_start=rs_gpu)

    # Fast path across two KV-cache groups in the same step.
    monkeypatch.setenv("VLLM_ILU_V41_SWA_FAST_META", "1")
    assert ilu_envs.VLLM_ILU_V41_SWA_FAST_META is True
    cm_fast0 = _make_common_meta(qsl, seq_lens, bt0, device)
    cm_fast1 = _make_common_meta(qsl, seq_lens, bt1, device)
    # Mirror build_attn_metadata sharing the same query/seq tensors across groups.
    cm_fast1.query_start_loc_cpu = cm_fast0.query_start_loc_cpu
    cm_fast1.seq_lens_cpu_upper_bound = cm_fast0.seq_lens_cpu_upper_bound
    cm_fast1.seq_lens = cm_fast0.seq_lens

    with attn_metadata_step_scope(), replay_start_cpu_scope(rs_cpu):
        meta_f0 = b_fast_g0.build(0, cm_fast0, replay_start=rs_gpu)
        meta_f1 = b_fast_g1.build(0, cm_fast1, replay_start=rs_gpu)

    for mf, mr in ((meta_f0, meta_ref0), (meta_f1, meta_ref1)):
        assert torch.equal(mf.prefill_gather_lens.cpu(), mr.prefill_gather_lens.cpu())
        assert torch.equal(mf.prefill_cu_seqlens_q.cpu(), mr.prefill_cu_seqlens_q.cpu())
        assert torch.equal(mf.prefill_cu_seqlens_k.cpu(), mr.prefill_cu_seqlens_k.cpu())
        assert mf.prefill_max_seqlen_q == mr.prefill_max_seqlen_q
        assert mf.prefill_max_seqlen_k == mr.prefill_max_seqlen_k
        assert torch.equal(
            mf.prefill_swa_block_table.cpu(), mr.prefill_swa_block_table.cpu()
        )

    # Second group must have reused the first group's GPU gather/cu_seqlens buffers,
    # while gathering its own distinct block_table.
    assert (
        meta_f0.prefill_gather_lens.data_ptr() == meta_f1.prefill_gather_lens.data_ptr()
    )
    assert not torch.equal(
        meta_f0.prefill_swa_block_table.cpu(), meta_f1.prefill_swa_block_table.cpu()
    )


def test_skip_first_decode_swa_kernel_only_when_prefill_present(monkeypatch):
    device = torch.device("cpu")
    b = _make_stub_swa_builder(window_size=64, block_size=16, device=device)
    calls = []
    b._compute_swa_decode_indices_and_lens = lambda **kw: calls.append(
        kw["num_decode_tokens"]
    )
    b._compute_swa_prefill_gather_lens = lambda **kw: kw["prefill_gather_lens"].fill_(1)

    monkeypatch.setenv("VLLM_ILU_V41_SWA_FAST_META", "1")
    monkeypatch.setenv("VLLM_ILU_DS4_PREFILL_OPT", "0")
    monkeypatch.setenv("VLLM_ILU_DS4_PREFILL_AS_DECODE", "0")

    # 1. Mixed decode + prefill with _skip_decode_swa_kernel=True:
    #    first decode call skipped; caller's _populate_prefill_swa_as_decode runs once.
    bt_mix = torch.zeros((2, 32), dtype=torch.int32, device=device)
    cm_mix = _make_common_meta([0, 1, 65], [10, 128], bt_mix, device)
    cm_mix._token_to_req_indices_cache = torch.zeros(65, dtype=torch.int32)
    meta_mix = b.build(0, cm_mix, _skip_decode_swa_kernel=True)
    assert calls == []
    b._populate_prefill_swa_as_decode(meta_mix)
    assert calls == [65]

    # 2. Pure decode with _skip_decode_swa_kernel=True:
    #    must NOT skip because _populate_prefill_swa_as_decode is a no-op!
    calls.clear()
    bt_dec = torch.zeros((2, 32), dtype=torch.int32, device=device)
    cm_dec = _make_common_meta([0, 1, 2], [10, 20], bt_dec, device)
    cm_dec._token_to_req_indices_cache = torch.tensor([0, 1], dtype=torch.int32)
    meta_dec = b.build(0, cm_dec, _skip_decode_swa_kernel=True)
    assert calls == [2]
    b._populate_prefill_swa_as_decode(meta_dec)
    assert calls == [2]


@requires_cuda
@pytest.mark.parametrize("decode_threshold", [1, 2])
def test_v41_swa_builder_e2e_matches_legacy_on_gpu(
    monkeypatch, cuda_device, decode_threshold
):
    """End-to-end GPU check for IluDeepseekV41SparseSWAMetadataBuilder.build()."""
    from vllm_iluvatar.models.deepseek_v41.sparse_mla import (
        IluDeepseekV41SparseSWAMetadataBuilder,
    )

    device = torch.device(cuda_device)

    def _make_v41_stub():
        b = object.__new__(IluDeepseekV41SparseSWAMetadataBuilder)
        b.device = device
        b.window_size = 512
        b.block_size = 64
        b.max_model_len = 131072
        b.max_num_batched_tokens = 4096
        b.decode_threshold = decode_threshold
        b.is_dspark = False
        b.noncausal_index_width = 0
        b._layer_types = set()
        b.token_to_req_indices = torch.zeros(4096, dtype=torch.int32, device=device)
        b.is_valid_token = torch.zeros(4096, dtype=torch.bool, device=device)
        b.no_replay_start = torch.zeros(16, dtype=torch.int32, device=device)
        b._replay_start_buffer = torch.zeros_like(b.no_replay_start)
        b.decode_swa_indices = torch.zeros(
            (4096, 1, 512), dtype=torch.int32, device=device
        )
        b.decode_swa_lens = torch.zeros(4096, dtype=torch.int32, device=device)
        b.decode_swa_indices_noncausal = None
        b.prefill_swa_indices = torch.zeros(
            (4096, 1, 512), dtype=torch.int32, device=device
        )
        b.prefill_swa_lens = torch.zeros(4096, dtype=torch.int32, device=device)
        b._valid_slots = torch.full((4096,), -1, dtype=torch.int64, device=device)
        b._swa_ring_size = 4
        b._swa_ring_idx = 0
        b._swa_pin_ring = None
        return b

    # Mixed decode (1 or 2 tokens for MTP) + prefill (256 tokens with replay).
    qsl = [0, decode_threshold, decode_threshold + 256]
    seq_lens = [300, 4096]
    rs_cpu = torch.tensor([0, 3584], dtype=torch.int32)
    rs_gpu = rs_cpu.to(device)
    bt = torch.arange(2 * 128, dtype=torch.int32, device=device).view(2, 128)

    monkeypatch.setenv("VLLM_ILU_DS4_PREFILL_OPT", "0")
    monkeypatch.setenv("VLLM_ILU_DS4_PREFILL_AS_DECODE", "0")

    monkeypatch.setenv("VLLM_ILU_V41_SWA_FAST_META", "0")
    m_ref = _make_v41_stub().build(
        0, _make_common_meta(qsl, seq_lens, bt, device), replay_start=rs_gpu
    )

    monkeypatch.setenv("VLLM_ILU_V41_SWA_FAST_META", "1")
    with attn_metadata_step_scope(), replay_start_cpu_scope(rs_cpu):
        m_fast = _make_v41_stub().build(
            0, _make_common_meta(qsl, seq_lens, bt, device), replay_start=rs_gpu
        )

    assert torch.equal(
        m_fast.prefill_gather_lens.cpu(), m_ref.prefill_gather_lens.cpu()
    )
    assert torch.equal(m_fast.decode_swa_lens.cpu(), m_ref.decode_swa_lens.cpu())
    assert torch.equal(m_fast.decode_swa_indices.cpu(), m_ref.decode_swa_indices.cpu())
    assert m_fast.num_decodes == m_ref.num_decodes == 1
    assert m_fast.num_prefills == m_ref.num_prefills == 1
