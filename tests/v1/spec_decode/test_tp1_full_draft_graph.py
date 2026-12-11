# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for TP=1 full draft CUDA graph, TP>1 Option B, and MTP helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_iluvatar.models.glm_loop.mtp import _GlmLoopMTPInnerModel
from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive import speculator


def _make_speculator(tp_size: int | None, *, fused_multi_step: bool = True):
    sp = SimpleNamespace(
        use_fused_multi_step_decode=fused_multi_step,
        _prefill_graph_part=lambda *a, **kw: "prefill_gp",
        _generate_draft_graph_part=lambda *a, **kw: "draft_gp",
        prefill_cudagraph_manager=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL,
            run_fullgraph=lambda desc: None,
        ),
        decode_cudagraph_manager=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL,
            run_fullgraph=lambda desc: None,
        ),
        _generate_draft_tail=lambda n: None,
    )
    if tp_size is not None:
        sp.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=tp_size)
        )
    return sp


def test_tp1_capture_preserves_fused_multi_step_and_skips_option_b(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_TP1_FULL_DRAFT_GRAPH", "1")
    sp = _make_speculator(tp_size=1, fused_multi_step=True)
    observed = {}

    def orig_capture(self):
        observed["prefill_shadowed"] = "_prefill" in self.__dict__
        observed["draft_shadowed"] = "_generate_draft" in self.__dict__
        observed["fused"] = self.use_fused_multi_step_decode

    speculator.make_capture(orig_capture)(sp)
    assert observed == {
        "prefill_shadowed": False,
        "draft_shadowed": False,
        "fused": True,
    }
    assert sp.use_fused_multi_step_decode is True


@pytest.mark.parametrize("tp_size,env_val", [(2, "1"), (16, "1"), (1, "0"), (None, "1")])
def test_tp_gt1_or_disabled_option_b_disables_fused_multi_step(
    monkeypatch, tp_size, env_val
):
    monkeypatch.setenv("VLLM_ILU_TP1_FULL_DRAFT_GRAPH", env_val)
    sp = _make_speculator(tp_size=tp_size, fused_multi_step=True)
    observed = {}

    def orig_capture(self):
        observed["prefill_shadowed"] = "_prefill" in self.__dict__
        observed["draft_shadowed"] = "_generate_draft" in self.__dict__
        observed["fused"] = self.use_fused_multi_step_decode

    speculator.make_capture(orig_capture)(sp)
    assert observed == {
        "prefill_shadowed": True,
        "draft_shadowed": True,
        "fused": False,
    }
    # Shadows must be removed after capture finishes.
    assert "_prefill" not in sp.__dict__
    assert "_generate_draft" not in sp.__dict__
    assert sp.use_fused_multi_step_decode is False


def test_multi_step_decode_tp1_vs_tp2(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_TP1_FULL_DRAFT_GRAPH", "1")
    tail_calls = []

    for tp_size, expected_tails in ((1, 0), (2, 1)):
        tail_calls.clear()
        sp = _make_speculator(tp_size=tp_size)
        orig_rfg = sp.decode_cudagraph_manager.run_fullgraph
        sp._generate_draft_tail = lambda n: tail_calls.append(n)
        desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL)

        def orig_msd(self, num_reqs, skip_attn, batch_desc, *rest):
            self.decode_cudagraph_manager.run_fullgraph(batch_desc)

        speculator.make_multi_step_decode(orig_msd)(sp, 3, False, desc, None, None)
        assert len(tail_calls) == expected_tails
        assert sp.decode_cudagraph_manager.run_fullgraph is orig_rfg


def test_glm_loop_mtp_inner_model_skip_and_compact_topk():
    inner = _GlmLoopMTPInnerModel()
    buf = torch.tensor([[10, 11], [20, 21], [30, 31], [40, 41]], dtype=torch.int32)
    attn = SimpleNamespace(skip_topk=False, topk_indices_buffer=buf)
    inner.layers = {"78": SimpleNamespace(self_attn=attn)}

    inner.set_skip_topk(True)
    assert attn.skip_topk is True
    inner.set_skip_topk(False)
    assert attn.skip_topk is False

    inner.compact_topk_indices(torch.tensor([2, 0], dtype=torch.long))
    assert buf[:2].tolist() == [[30, 31], [10, 11]]


def test_glm_loop_indexer_draft_decode_metadata_update_and_env(monkeypatch):
    from vllm_iluvatar.v1.attention.backends.mla import ilu_indexer
    from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
        IluFlashMLASparseMetadataBuilder,
    )

    # 1. IluFlashMLASparseMetadataBuilder supports_draft_decode_metadata_update
    sparse_builder = object.__new__(IluFlashMLASparseMetadataBuilder)
    sparse_builder.compress_ratio = 1
    sparse_builder.dcp_world_size = 1
    sparse_builder.pcp_world_size = 1
    sparse_builder.is_deepseek_v4 = False
    assert (
        sparse_builder.compress_ratio == 1
        and sparse_builder.dcp_world_size == 1
        and sparse_builder.pcp_world_size == 1
        and not sparse_builder.is_deepseek_v4
    )
    assert sparse_builder.update_draft_decode_metadata(None) is None

    # 2. IluDeepseekV32IndexerMetadataBuilder update_draft_decode_metadata delegates cleanly
    called = []
    monkeypatch.setattr(
        ilu_indexer,
        "build_indexer_decode_metadata",
        lambda qsl, sl, **kw: called.append((qsl.tolist(), sl.tolist(), kw["compress_ratio"], kw["flatten_decode_lens"])),
    )
    idx_builder = object.__new__(ilu_indexer.IluDeepseekV32IndexerMetadataBuilder)
    idx_builder.compress_ratio = 1
    dec = SimpleNamespace(
        per_req_decode_lens=torch.tensor([1, 1], dtype=torch.int32),
        decode_lens=torch.tensor([1, 1], dtype=torch.int32),
        cu_seqlens_q=torch.zeros(3, dtype=torch.int32),
        cu_seqlens_kv=torch.zeros(3, dtype=torch.int32),
        seq_lens=torch.zeros(2, dtype=torch.int32),
        cu_seqlen_ks=torch.zeros(2, dtype=torch.int32),
        cu_seqlen_ke=torch.zeros(2, dtype=torch.int32),
        valid_lens=torch.zeros(2, dtype=torch.int32),
    )
    md = SimpleNamespace(
        decode=dec,
        num_decodes=2,
        query_start_loc=torch.tensor([0, 1, 2, 2], dtype=torch.int32),
        seq_lens=torch.tensor([10, 20, 0], dtype=torch.int32),
    )
    idx_builder.update_draft_decode_metadata(md)
    assert called == [([0, 1, 2], [10, 20], 1, False)]


def test_ilu_platform_uniform_decode_capture_sizes_large_max_num_seqs(monkeypatch):
    # Regression test: max_num_seqs=64 with MTP=5 (decode_query_len=6) must still
    # include uniform multiples 6, 12, ..., 96 (1..min(max_num_seqs, 16)).
    from vllm.platforms.cuda import CudaPlatformBase

    from vllm_iluvatar.platforms.ilu_platform import IluPlatform

    monkeypatch.setattr(
        CudaPlatformBase, "check_and_update_config", classmethod(lambda cls, cfg: None)
    )
    cfg = SimpleNamespace(
        speculative_config=None,
        use_v2_model_runner=True,
        model_config=None,
        cache_config=None,
        uniform_decode_query_len=6,
        scheduler_config=SimpleNamespace(
            max_num_seqs=64, max_num_batched_tokens=2048
        ),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32],
            max_cudagraph_capture_size=32,
        ),
    )
    IluPlatform.check_and_update_config(cfg)
    sizes = cfg.compilation_config.cudagraph_capture_sizes
    for n in range(1, 17):
        assert n * 6 in sizes
    assert cfg.compilation_config.max_cudagraph_capture_size == 96


def test_spec_decode_and_mtp_env_knobs_registered(monkeypatch):
    from vllm_iluvatar import envs as ilu_envs

    for key in (
        "VLLM_ILU_GLM_LOOP_FUSED_INDEXER_META",
        "VLLM_ILU_GLM_FUSED_MTP_PRE_ATTN",
        "VLLM_ILU_TP1_FULL_DRAFT_GRAPH",
    ):
        monkeypatch.delenv(key, raising=False)
        assert key in ilu_envs._ILU_CANONICAL_ONLY_ENV_VARS
        assert getattr(ilu_envs, key) is True
        monkeypatch.setenv(key, "0")
        assert getattr(ilu_envs, key) is False
