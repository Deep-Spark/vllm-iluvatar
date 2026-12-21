# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for TP=1 full draft CUDA graph, TP>1 Option B, and MTP helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from conftest import requires_cuda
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


@pytest.mark.parametrize(
    "tp_size,env_val", [(2, "1"), (16, "1"), (1, "0"), (None, "1")]
)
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

    # 1. IluDeepseekV32IndexerMetadataBuilder sets supports_draft_decode_metadata_update
    #    for glm_loop, glm_loop_text, and glm_loop_mtp on ivcore30.
    monkeypatch.setattr(torch, "corex_arch", "ivcore30", raising=False)
    monkeypatch.setattr(ilu_indexer, "num_compute_units", lambda idx: 64)
    monkeypatch.setattr(ilu_indexer, "get_max_prefill_buffer_size", lambda cfg: 1024)
    monkeypatch.setattr(ilu_indexer, "get_max_decode_context_len", lambda cfg, r: 4096)
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_FUSED_INDEXER_META", "1")
    orig_empty = torch.empty
    orig_zeros = torch.zeros
    orig_arange = torch.arange
    monkeypatch.setattr(
        torch, "empty", lambda *a, device=None, **kw: orig_empty(*a, device="cpu", **kw)
    )
    monkeypatch.setattr(
        torch, "zeros", lambda *a, device=None, **kw: orig_zeros(*a, device="cpu", **kw)
    )
    monkeypatch.setattr(
        torch,
        "arange",
        lambda *a, device=None, **kw: orig_arange(*a, device="cpu", **kw),
    )
    for mtype in ("glm_loop", "glm_loop_text", "glm_loop_mtp"):
        vcfg = SimpleNamespace(
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=64, max_num_seqs=16
            ),
            speculative_config=None,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type=mtype),
                max_model_len=4096,
            ),
            cache_config=SimpleNamespace(block_size=64),
        )
        builder = ilu_indexer.IluDeepseekV32IndexerMetadataBuilder(
            kv_cache_spec=SimpleNamespace(block_size=64),
            layer_names=["l0"],
            vllm_config=vcfg,
            device=torch.device("cuda", 0),
            block_table_width=64,
        )
        assert builder.supports_draft_decode_metadata_update is True

    sparse_builder = object.__new__(IluFlashMLASparseMetadataBuilder)
    assert sparse_builder.update_draft_decode_metadata(None) is None

    # 2. IluDeepseekV32IndexerMetadataBuilder update_draft_decode_metadata delegates cleanly
    called = []
    monkeypatch.setattr(
        ilu_indexer,
        "build_indexer_decode_metadata",
        lambda qsl, sl, **kw: called.append(
            (qsl.tolist(), sl.tolist(), kw["compress_ratio"], kw["flatten_decode_lens"])
        ),
    )
    idx_builder = object.__new__(ilu_indexer.IluDeepseekV32IndexerMetadataBuilder)
    idx_builder._fused_glm5next_decode_metadata = True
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
    default_128 = [1, 2, 4] + list(range(8, 129, 8))
    cfg = SimpleNamespace(
        speculative_config=None,
        use_v2_model_runner=True,
        model_config=None,
        cache_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=1, worker_cls="auto"),
        uniform_decode_query_len=6,
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=list(default_128),
            max_cudagraph_capture_size=128,
            pass_config=SimpleNamespace(enable_sp=False),
        ),
    )
    IluPlatform.check_and_update_config(cfg)
    sizes = cfg.compilation_config.cudagraph_capture_sizes
    for n in range(1, 17):
        assert n * 6 in sizes
    assert cfg.compilation_config.max_cudagraph_capture_size == 128

    # Explicit smaller cap must not be raised.
    default_32 = [1, 2, 4, 8, 16, 24, 32]
    cfg_capped = SimpleNamespace(
        speculative_config=None,
        use_v2_model_runner=True,
        model_config=None,
        cache_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=1, worker_cls="auto"),
        uniform_decode_query_len=6,
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=list(default_32),
            max_cudagraph_capture_size=32,
            pass_config=SimpleNamespace(enable_sp=False),
        ),
    )
    IluPlatform.check_and_update_config(cfg_capped)
    assert cfg_capped.compilation_config.max_cudagraph_capture_size == 32
    assert max(cfg_capped.compilation_config.cudagraph_capture_sizes) == 32
    assert all(
        n * 6 in cfg_capped.compilation_config.cudagraph_capture_sizes
        for n in range(1, 6)
    )

    # Sequence parallelism (TP=4, enable_sp=True): injected sizes must remain TP-divisible.
    sp_default = [s for s in default_128 if s % 4 == 0]
    cfg_sp = SimpleNamespace(
        speculative_config=None,
        use_v2_model_runner=True,
        model_config=None,
        cache_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=4, worker_cls="auto"),
        uniform_decode_query_len=6,
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=list(sp_default),
            max_cudagraph_capture_size=128,
            pass_config=SimpleNamespace(enable_sp=True),
        ),
    )
    IluPlatform.check_and_update_config(cfg_sp)
    assert all(s % 4 == 0 for s in cfg_sp.compilation_config.cudagraph_capture_sizes)
    assert 12 in cfg_sp.compilation_config.cudagraph_capture_sizes
    assert 6 not in cfg_sp.compilation_config.cudagraph_capture_sizes

    # Explicit user sparse capture list must not be overwritten.
    cfg_sparse = SimpleNamespace(
        speculative_config=None,
        use_v2_model_runner=True,
        model_config=None,
        cache_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=1, worker_cls="auto"),
        uniform_decode_query_len=6,
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[4, 8, 16, 32, 64],
            max_cudagraph_capture_size=64,
            pass_config=SimpleNamespace(enable_sp=False),
        ),
    )
    IluPlatform.check_and_update_config(cfg_sparse)
    assert cfg_sparse.compilation_config.cudagraph_capture_sizes == [4, 8, 16, 32, 64]

    # max_cudagraph_capture_size == 0 must not expand.
    cfg_zero = SimpleNamespace(
        speculative_config=None,
        use_v2_model_runner=True,
        model_config=None,
        cache_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=1, worker_cls="auto"),
        uniform_decode_query_len=6,
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[1],
            max_cudagraph_capture_size=0,
            pass_config=SimpleNamespace(enable_sp=False),
        ),
    )
    IluPlatform.check_and_update_config(cfg_zero)
    assert cfg_zero.compilation_config.cudagraph_capture_sizes == [1]

    # VLLM_ILU_FP8_MOE_NATIVE clamps capture sizes to 3D graphable limit upfront.
    from vllm.config import CUDAGraphMode

    monkeypatch.setenv("VLLM_ILU_FP8_MOE_NATIVE", "1")
    block_fp8_qcfg = {"quant_method": "fp8", "weight_block_size": [128, 128]}

    def _make_native_cfg(
        *,
        n_experts_attr="n_routed_experts",
        n_experts=256,
        quant_cfg=block_fp8_qcfg,
        quantization="fp8",
        quant_config=None,
        tp=16,
        dp=1,
        pcp=1,
        use_ep=False,
        compile_sizes=None,
    ):
        hf_text = SimpleNamespace(**{n_experts_attr: n_experts})
        if quant_cfg is not None:
            hf_text.quantization_config = quant_cfg
        return SimpleNamespace(
            speculative_config=None,
            use_v2_model_runner=True,
            quant_config=quant_config,
            additional_config={},
            load_config=SimpleNamespace(load_format="auto"),
            model_config=SimpleNamespace(
                architectures=["GlmLoopForConditionalGeneration"],
                hf_text_config=hf_text,
                hf_config=None,
                quantization=quantization,
                dtype=torch.bfloat16,
                tokenizer_mode="auto",
            ),
            cache_config=None,
            parallel_config=SimpleNamespace(
                tensor_parallel_size=tp,
                data_parallel_size=dp,
                prefill_context_parallel_size=pcp,
                enable_expert_parallel=use_ep,
                worker_cls="auto",
            ),
            uniform_decode_query_len=6,
            scheduler_config=SimpleNamespace(
                max_num_seqs=64, max_num_batched_tokens=2048
            ),
            compilation_config=SimpleNamespace(
                cudagraph_capture_sizes=list(default_128),
                max_cudagraph_capture_size=128,
                cudagraph_mode=CUDAGraphMode.FULL,
                compile_sizes=list(compile_sizes) if compile_sizes is not None else [],
                pass_config=SimpleNamespace(enable_sp=False),
            ),
        )

    # TP=16, DP=1, no EP: n_local=256 -> moe_cap=64 -> per_rank=64.
    cfg_native = _make_native_cfg(compile_sizes=default_128)
    IluPlatform.check_and_update_config(cfg_native)
    assert max(cfg_native.compilation_config.cudagraph_capture_sizes) == 64
    assert cfg_native.compilation_config.max_cudagraph_capture_size == 64
    assert max(cfg_native.compilation_config.compile_sizes) == 64
    assert cfg_native.compilation_config.cudagraph_mode == CUDAGraphMode.FULL

    # TP=1, DP=16, EP=16: n_local=16 -> moe_cap=256 -> per_rank=256//16=16!
    cfg_dp_ep = _make_native_cfg(tp=1, dp=16, use_ep=True, compile_sizes=default_128)
    IluPlatform.check_and_update_config(cfg_dp_ep)
    assert max(cfg_dp_ep.compilation_config.cudagraph_capture_sizes) == 16
    assert cfg_dp_ep.compilation_config.max_cudagraph_capture_size == 16
    assert max(cfg_dp_ep.compilation_config.compile_sizes) == 16

    # TP=1, DP=16, PCP=2, EP=32: n_local=8 -> moe_cap=256 -> per_rank=256//32=8!
    cfg_dp_pcp = _make_native_cfg(tp=1, dp=16, pcp=2, use_ep=True)
    IluPlatform.check_and_update_config(cfg_dp_pcp)
    assert max(cfg_dp_pcp.compilation_config.cudagraph_capture_sizes) == 8
    assert cfg_dp_pcp.compilation_config.max_cudagraph_capture_size == 8

    # Empty filtered list (DP=128, no EP -> moe_cap=64 -> per_rank=0) disables cudagraphs.
    cfg_empty = _make_native_cfg(tp=1, dp=128, use_ep=False)
    IluPlatform.check_and_update_config(cfg_empty)
    assert cfg_empty.compilation_config.cudagraph_capture_sizes == []
    assert cfg_empty.compilation_config.max_cudagraph_capture_size == 0
    assert cfg_empty.compilation_config.cudagraph_mode == CUDAGraphMode.NONE

    # Mixtral-style num_local_experts field is also recognized.
    cfg_mixtral = _make_native_cfg(n_experts_attr="num_local_experts", n_experts=256)
    IluPlatform.check_and_update_config(cfg_mixtral)
    assert cfg_mixtral.compilation_config.max_cudagraph_capture_size == 64

    # Non-block-FP8 models (BF16, per-tensor FP8, MXFP4) must NOT be clamped.
    for qcfg, qname in (
        (None, None),
        ({"quant_method": "fp8", "activation_scheme": "dynamic"}, "fp8"),
        ({"quant_method": "mxfp4"}, "mxfp4"),
    ):
        cfg_other = _make_native_cfg(quant_cfg=qcfg, quantization=qname)
        IluPlatform.check_and_update_config(cfg_other)
        assert cfg_other.compilation_config.max_cudagraph_capture_size == 128
        assert max(cfg_other.compilation_config.cudagraph_capture_sizes) == 128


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


def test_dcp_max_local_len_interleaved_exact():
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import _dcp_max_local_len

    # L=10000, dcp=4, cp_interleave=64 -> group=256, 39*64 + min(16, 64) = 2512 (> cdiv 2500).
    assert _dcp_max_local_len(10000, 4, 64) == 2512
    assert _dcp_max_local_len(10000, 4, 1) == 2500
    assert _dcp_max_local_len(10000, 1, 64) == 10000


def test_tp1_full_draft_graph_ivcore11_and_missing_fused_attr(monkeypatch):
    from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive import speculator

    monkeypatch.setenv("VLLM_ILU_TP1_FULL_DRAFT_GRAPH", "1")
    s = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1, worker_cls="auto")
        )
    )
    assert speculator._use_tp1_full_draft_graph(s) is True

    # Missing use_fused_multi_step_decode must not raise AttributeError.
    called = []
    wrapped_capture = speculator.make_capture(
        lambda self, *a, **k: called.append("orig")
    )
    wrapped_capture(s)
    assert called == ["orig"]


def test_fp8_moe_native_platform_mrv1_mtp_and_mode_dtype_guards(monkeypatch):
    """Verify MRV1+MTP alignment downgrade through real resolve_cudagraph_mode_and_sizes,
    explicit ilu_compute.moe.mode bypass, and FP16 upfront graph disable."""
    from vllm.config import CompilationConfig, CUDAGraphMode
    from vllm.v1.attention.backend import AttentionCGSupport

    from vllm_iluvatar.platforms.ilu_platform import IluPlatform

    monkeypatch.setattr(
        IluPlatform.__mro__[1],
        "check_and_update_config",
        classmethod(lambda cls, cfg: None),
    )
    monkeypatch.setenv("VLLM_ILU_FP8_MOE_NATIVE", "1")
    default_128 = [1, 2, 4, 8, 16, 32, 64, 128]

    def _make_cfg(
        *,
        cg_mode: CUDAGraphMode,
        use_v2_model_runner: bool = False,
        tp: int = 1,
        dp: int = 16,
        use_ep: bool = False,
        decode_query_len: int = 6,
        dtype: torch.dtype = torch.bfloat16,
        additional_config: dict | None = None,
    ):
        comp_cfg = CompilationConfig(
            cudagraph_mode=cg_mode,
            cudagraph_capture_sizes=list(default_128),
            max_cudagraph_capture_size=128,
            compile_sizes=list(default_128),
        )
        return SimpleNamespace(
            speculative_config=None,
            use_v2_model_runner=use_v2_model_runner,
            additional_config=additional_config or {},
            load_config=SimpleNamespace(load_format="auto"),
            quant_config=None,
            model_config=SimpleNamespace(
                architectures=["GlmLoopForCausalLM"],
                model="dummy-glm54",
                hf_config=SimpleNamespace(
                    quantization_config={
                        "quant_method": "fp8",
                        "weight_block_size": [128, 128],
                    },
                    n_routed_experts=256,
                ),
                hf_text_config=SimpleNamespace(n_routed_experts=256),
                quantization="fp8",
                dtype=dtype,
                tokenizer_mode="auto",
            ),
            cache_config=None,
            parallel_config=SimpleNamespace(
                tensor_parallel_size=tp,
                data_parallel_size=dp,
                prefill_context_parallel_size=1,
                enable_expert_parallel=use_ep,
                worker_cls="auto",
            ),
            uniform_decode_query_len=decode_query_len,
            scheduler_config=SimpleNamespace(
                max_num_seqs=64, max_num_batched_tokens=2048
            ),
            compilation_config=comp_cfg,
        )

    # Case 1 (MRV1 + FULL_DECODE_ONLY + MTP=5): 256 experts, TP=1, DP=16, EP=False ->
    # per_rank_moe_cap=4 < uniform_decode_query_len=6. Must disable graphs cleanly so
    # upstream resolve_cudagraph_mode_and_sizes() does NOT raise ValueError.
    cfg_mrv1_full = _make_cfg(
        cg_mode=CUDAGraphMode.FULL_DECODE_ONLY, use_v2_model_runner=False
    )
    IluPlatform.check_and_update_config(cfg_mrv1_full)
    assert cfg_mrv1_full.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
    assert cfg_mrv1_full.compilation_config.cudagraph_capture_sizes == []
    assert cfg_mrv1_full.compilation_config.max_cudagraph_capture_size == 0
    assert cfg_mrv1_full.compilation_config.compile_sizes == []
    resolved = cfg_mrv1_full.compilation_config.resolve_cudagraph_mode_and_sizes(
        min_cg_support=AttentionCGSupport.ALWAYS,
        min_cg_attn_backend="FLASH_ATTN",
        uniform_decode_query_len=6,
        tensor_parallel_size=1,
        use_v2_model_runner=False,
    )
    assert resolved == CUDAGraphMode.NONE

    # Case 2 (MRV1 + FULL_AND_PIECEWISE + MTP=5): degrades to PIECEWISE keeping [1, 2, 4]
    # and passes upstream resolve_cudagraph_mode_and_sizes() cleanly.
    cfg_mrv1_pw = _make_cfg(
        cg_mode=CUDAGraphMode.FULL_AND_PIECEWISE, use_v2_model_runner=False
    )
    IluPlatform.check_and_update_config(cfg_mrv1_pw)
    assert cfg_mrv1_pw.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE
    assert cfg_mrv1_pw.compilation_config.cudagraph_capture_sizes == [1, 2, 4]
    assert cfg_mrv1_pw.compilation_config.max_cudagraph_capture_size == 4
    resolved_pw = cfg_mrv1_pw.compilation_config.resolve_cudagraph_mode_and_sizes(
        min_cg_support=AttentionCGSupport.ALWAYS,
        min_cg_attn_backend="FLASH_ATTN",
        uniform_decode_query_len=6,
        tensor_parallel_size=1,
        use_v2_model_runner=False,
        piecewise_capture_available=True,
    )
    assert resolved_pw == CUDAGraphMode.PIECEWISE

    # Case 3 (explicit ilu_compute.moe.mode != auto): native FP8 MoE is bypassed, so
    # platform must NOT clamp capture sizes.
    cfg_explicit = _make_cfg(
        cg_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        use_v2_model_runner=True,
        additional_config={"ilu_compute": {"moe": {"mode": "ixmm_w4a8_nn"}}},
    )
    IluPlatform.check_and_update_config(cfg_explicit)
    assert cfg_explicit.compilation_config.max_cudagraph_capture_size == 128
    assert (
        cfg_explicit.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    )

    # Case 4 (non-BF16 dtype with VLLM_ILU_FP8_MOE_NATIVE=1): disable CUDA graphs upfront
    # so FP16 runs cleanly in eager mode instead of failing capture at T=1.
    cfg_fp16 = _make_cfg(
        cg_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        use_v2_model_runner=True,
        dp=1,
        dtype=torch.float16,
    )
    IluPlatform.check_and_update_config(cfg_fp16)
    assert cfg_fp16.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
    assert cfg_fp16.compilation_config.cudagraph_capture_sizes == []
    assert cfg_fp16.compilation_config.max_cudagraph_capture_size == 0


def test_local_argmax_reduction_auto_enable_and_safety_guards(monkeypatch):
    monkeypatch.delenv("VLLM_ILU_DRAFT_LOCAL_ARGMAX", raising=False)
    monkeypatch.setattr(speculator, "is_ivcore11", lambda: True)
    model_with_top = SimpleNamespace(
        get_top_tokens=lambda h: h,
        supports_draft_local_argmax=True,
    )

    # Safe greedy draft -> enabled
    sp = SimpleNamespace(
        use_local_argmax_reduction=False,
        draft_logits=None,
        speculative_config=SimpleNamespace(draft_sample_method="greedy"),
        use_acceptance_estimator=False,
        acceptance_estimator=None,
        draft_watermarker=None,
        model=model_with_top,
    )
    assert speculator._maybe_enable_local_argmax_reduction(sp) is True
    assert sp.use_local_argmax_reduction is True

    # Guard: draft_logits present -> disabled
    sp2 = SimpleNamespace(
        **{
            **sp.__dict__,
            "use_local_argmax_reduction": False,
            "draft_logits": torch.empty(1),
        }
    )
    assert speculator._maybe_enable_local_argmax_reduction(sp2) is False
    assert sp2.use_local_argmax_reduction is False

    # Guard: probabilistic draft -> disabled
    sp3 = SimpleNamespace(
        **{
            **sp.__dict__,
            "use_local_argmax_reduction": False,
            "speculative_config": SimpleNamespace(draft_sample_method="probabilistic"),
        }
    )
    assert speculator._maybe_enable_local_argmax_reduction(sp3) is False

    # Guard: acceptance_estimator / draft_watermarker -> disabled
    sp4 = SimpleNamespace(
        **{
            **sp.__dict__,
            "use_local_argmax_reduction": False,
            "acceptance_estimator": object(),
        }
    )
    assert speculator._maybe_enable_local_argmax_reduction(sp4) is False
    sp5 = SimpleNamespace(
        **{
            **sp.__dict__,
            "use_local_argmax_reduction": False,
            "draft_watermarker": object(),
        }
    )
    assert speculator._maybe_enable_local_argmax_reduction(sp5) is False

    # Guard: non-opt-in model -> disabled
    sp_no_optin = SimpleNamespace(
        **{
            **sp.__dict__,
            "use_local_argmax_reduction": False,
            "model": SimpleNamespace(get_top_tokens=lambda h: h),
        }
    )
    assert speculator._maybe_enable_local_argmax_reduction(sp_no_optin) is False

    # Guard: non-ivcore11 architecture -> disabled
    monkeypatch.setattr(speculator, "is_ivcore11", lambda: False)
    sp_v300 = SimpleNamespace(**{**sp.__dict__, "use_local_argmax_reduction": False})
    assert speculator._maybe_enable_local_argmax_reduction(sp_v300) is False
    monkeypatch.setattr(speculator, "is_ivcore11", lambda: True)

    # Guard: env opt-out -> disabled
    monkeypatch.setenv("VLLM_ILU_DRAFT_LOCAL_ARGMAX", "0")
    sp6 = SimpleNamespace(**{**sp.__dict__, "use_local_argmax_reduction": False})
    assert speculator._maybe_enable_local_argmax_reduction(sp6) is False


def test_dcp_fused_multi_step_support_detection(monkeypatch):
    monkeypatch.setattr(speculator, "is_ivcore11", lambda: True)
    from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
        IluFlashMLASparseMetadataBuilder,
    )
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepseekV32IndexerMetadataBuilder,
    )

    sparse_b = object.__new__(IluFlashMLASparseMetadataBuilder)
    sparse_b.compress_ratio = 1
    sparse_b.pcp_world_size = 1
    sparse_b.dcp_world_size = 2
    sparse_b.is_deepseek_v4 = False

    idx_b = object.__new__(IluDeepseekV32IndexerMetadataBuilder)
    idx_b.compress_ratio = 1
    idx_b.pcp_world_size = 1
    idx_b.dcp_world_size = 2
    idx_b.device = torch.device("cuda")
    idx_b.cu_seqlens_kv_buffer = torch.empty(1)

    sp = SimpleNamespace(
        model=SimpleNamespace(supports_fused_all_step_draft_graph=True),
        num_speculative_steps=5,
        attn_groups=[
            [
                SimpleNamespace(
                    supports_draft_decode_metadata_update=False,
                    metadata_builders=[sparse_b],
                    get_metadata_builder=lambda ubatch_id=0: sparse_b,
                ),
                SimpleNamespace(
                    supports_draft_decode_metadata_update=False,
                    metadata_builders=[idx_b],
                    get_metadata_builder=lambda ubatch_id=0: idx_b,
                ),
            ]
        ],
    )
    assert speculator._can_enable_dcp_fused_multi_step_decode(sp) is True

    # Non-opt-in model must be rejected.
    sp_no_optin = SimpleNamespace(**{**sp.__dict__, "model": SimpleNamespace()})
    assert speculator._can_enable_dcp_fused_multi_step_decode(sp_no_optin) is False

    # Non-ivcore11 architecture must be rejected.
    monkeypatch.setattr(speculator, "is_ivcore11", lambda: False)
    assert speculator._can_enable_dcp_fused_multi_step_decode(sp) is False
    monkeypatch.setattr(speculator, "is_ivcore11", lambda: True)

    # PCP > 1 must be rejected.
    idx_b.pcp_world_size = 2
    assert speculator._can_enable_dcp_fused_multi_step_decode(sp) is False


def test_propose_fused_all_steps_copies_num_rejected_and_returns_early(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_NCCL_FULL_DRAFT_GRAPH", "1")
    monkeypatch.setenv("IXFORMER_COMM_ALL_GATHER_ALGO", "NCCL")
    replayed = []
    after_step0_called = []

    def orig_replay(desc):
        replayed.append(desc.num_reqs)

    mgr = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL, run_fullgraph=orig_replay)
    sp = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=16)
        ),
        _fused_all_steps_active=True,
        num_speculative_steps=3,
        prefill_cudagraph_manager=mgr,
        pcp_manager=None,
        _cg_num_rejected=torch.full((4,), -1, dtype=torch.int32),
        draft_tokens=torch.tensor(
            [[10, 11, 12], [20, 21, 22], [30, 31, 32], [0, 0, 0]], dtype=torch.int64
        ),
    )

    def orig_propose(self, input_batch, *args, **kwargs):
        self.prefill_cudagraph_manager.run_fullgraph(SimpleNamespace(num_reqs=4))
        after_step0_called.append(True)
        return self.draft_tokens[: input_batch.num_reqs]

    num_rej = torch.tensor([2, 0, 1], dtype=torch.int32)
    out = speculator.make_propose(orig_propose)(
        sp,
        SimpleNamespace(num_reqs=3),
        None,  # attn_metadata
        None,  # slot_mappings
        None,  # last_hidden_states
        None,  # aux_hidden_states
        None,  # num_sampled
        num_rej,  # num_rejected (positional index 5)
    )
    assert replayed == [4]
    assert after_step0_called == []
    assert mgr.run_fullgraph is orig_replay
    assert sp._cg_num_rejected[:3].tolist() == [2, 0, 1]
    assert out.tolist() == [[10, 11, 12], [20, 21, 22], [30, 31, 32]]


@requires_cuda
@pytest.mark.parametrize("dcp_ws,cp_interleave", [(1, 1), (2, 1), (2, 64)])
@pytest.mark.parametrize("live_reqs,padded_reqs", [(4, 4), (3, 4), (1, 8), (0, 4)])
def test_update_dcp_indexer_decode_metadata_matches_reference(
    dcp_ws, cp_interleave, live_reqs, padded_reqs
):
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        _dcp_local_lengths,
        kv_spans_from_batches_device,
    )

    dev = torch.device("cuda")
    for dcp_rank in range(dcp_ws):
        qsl_list = list(range(live_reqs + 1)) + [live_reqs] * (padded_reqs - live_reqs)
        qsl = torch.tensor(qsl_list, dtype=torch.int32, device=dev)
        # Deliberately set non-zero stale seq_lens on padded rows to simulate
        # _update_draft_inputs_kernel incrementing padded rows in-graph.
        raw_lens = [101 + 37 * i for i in range(live_reqs)] + [3] * (
            padded_reqs - live_reqs
        )
        seq_lens = torch.tensor(raw_lens, dtype=torch.int32, device=dev)
        dcp_local_buf = torch.full((padded_reqs,), -7, dtype=torch.int32, device=dev)

        dec = SimpleNamespace(
            cu_seqlens_q=torch.empty(padded_reqs + 1, dtype=torch.int32, device=dev),
            cu_seqlens_kv=torch.empty(padded_reqs + 1, dtype=torch.int32, device=dev),
            per_req_decode_lens=torch.empty(padded_reqs, dtype=torch.int32, device=dev),
            seq_lens=torch.empty(padded_reqs, dtype=torch.int32, device=dev),
            decode_lens=torch.empty(padded_reqs, dtype=torch.int32, device=dev),
            cu_seqlen_ks=torch.empty(padded_reqs, dtype=torch.int32, device=dev),
            cu_seqlen_ke=torch.empty(padded_reqs, dtype=torch.int32, device=dev),
            valid_lens=torch.empty(padded_reqs, dtype=torch.int32, device=dev),
        )
        md = SimpleNamespace(
            decode=dec,
            num_decodes=padded_reqs,
            query_start_loc=qsl,
            seq_lens=seq_lens,
        )
        builder = SimpleNamespace(
            dcp_world_size=dcp_ws,
            dcp_rank=dcp_rank,
            cp_kv_cache_interleave_size=cp_interleave,
        )

        speculator.update_dcp_indexer_decode_metadata(
            builder, md, dcp_local_seq_lens=dcp_local_buf
        )

        # Expected clean seq_lens (padded rows zeroed)
        clean_seq = torch.tensor(
            raw_lens[:live_reqs] + [0] * (padded_reqs - live_reqs),
            dtype=torch.int32,
            device=dev,
        )
        ref_local = _dcp_local_lengths(clean_seq, dcp_ws, dcp_rank, cp_interleave).to(
            torch.int32
        )
        ref_cu_kv = torch.zeros(padded_reqs + 1, dtype=torch.int32, device=dev)
        torch.cumsum(ref_local, dim=0, dtype=torch.int32, out=ref_cu_kv[1:])
        ref_ks = torch.zeros(padded_reqs, dtype=torch.int32, device=dev)
        ref_ke = torch.zeros(padded_reqs, dtype=torch.int32, device=dev)
        if live_reqs > 0:
            ks_live, ke_live = kv_spans_from_batches_device(
                qsl,
                clean_seq,
                torch.arange(1, padded_reqs + 1, dtype=torch.int32, device=dev),
                live_reqs,
                compress_ratio=1,
                dcp_world_size=dcp_ws,
                dcp_rank=dcp_rank,
                cp_interleave=cp_interleave,
            )
            ref_ks[:live_reqs] = ks_live
            ref_ke[:live_reqs] = ke_live

        assert torch.equal(seq_lens, clean_seq)
        assert torch.equal(dec.cu_seqlens_q, qsl)
        assert torch.equal(dec.seq_lens, ref_local)
        assert torch.equal(dcp_local_buf, ref_local)
        assert torch.equal(dec.cu_seqlens_kv, ref_cu_kv)
        assert torch.equal(dec.cu_seqlen_ks, ref_ks)
        assert torch.equal(dec.cu_seqlen_ke, ref_ke)
        assert torch.equal(dec.valid_lens, ref_ke - ref_ks)
        assert dec.per_req_decode_lens.tolist() == [1] * live_reqs + [0] * (
            padded_reqs - live_reqs
        )


@requires_cuda
@pytest.mark.parametrize("live_reqs,padded_reqs", [(4, 4), (3, 4), (0, 4)])
def test_prepare_fused_step0_to_decode_matches_upstream(live_reqs, padded_reqs):
    from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
        prepare_decode_inputs,
    )

    dev = torch.device("cuda")
    max_model_len = 256
    idx_mapping = torch.tensor(
        [10 + i for i in range(live_reqs)] + [-1] * (padded_reqs - live_reqs),
        dtype=torch.int32,
        device=dev,
    )
    draft_tokens = torch.tensor(
        [[100 + i, 0, 0] for i in range(padded_reqs)], dtype=torch.int64, device=dev
    )
    target_seq_lens = torch.tensor(
        [50, 255, 120, 80][:live_reqs] + [0] * (padded_reqs - live_reqs),
        dtype=torch.int32,
        device=dev,
    )
    num_rejected = torch.tensor(
        [2, 0, 5, 1][:live_reqs] + [0] * (padded_reqs - live_reqs),
        dtype=torch.int32,
        device=dev,
    )
    init_positions = torch.tensor(
        [47, 255, 114, 78][:live_reqs] + [99] * (padded_reqs - live_reqs),
        dtype=torch.int64,
        device=dev,
    )
    init_sample_pos = init_positions + 1

    buf = SimpleNamespace(
        input_ids=torch.zeros(padded_reqs, dtype=torch.int32, device=dev),
        positions=init_positions.clone(),
        query_start_loc=torch.full(
            (padded_reqs + 1,), -1, dtype=torch.int32, device=dev
        ),
        seq_lens=target_seq_lens.clone(),
    )
    sample_src = init_sample_pos.clone()
    req_id_0 = torch.full((padded_reqs,), -1, dtype=torch.int32, device=dev)
    req_id_1 = torch.full((padded_reqs,), -1, dtype=torch.int32, device=dev)

    speculator.prepare_fused_step0_to_decode(
        idx_mapping,
        draft_tokens,
        num_rejected,
        buf,
        sample_src,
        padded_reqs,
        max_model_len,
        advance_draft_positions=True,
        req_id_buffers=[req_id_0, req_id_1],
    )

    ref_buf = SimpleNamespace(
        input_ids=torch.zeros(padded_reqs, dtype=torch.int32, device=dev),
        positions=init_positions.clone(),
        query_start_loc=torch.full(
            (padded_reqs + 1,), -1, dtype=torch.int32, device=dev
        ),
        seq_lens=target_seq_lens.clone(),
    )
    ref_sample_src = init_sample_pos.clone()
    if live_reqs > 0:
        prepare_decode_inputs(
            draft_tokens[:live_reqs, 0],
            target_seq_lens[:live_reqs],
            num_rejected[:live_reqs],
            ref_buf,
            ref_sample_src,
            max_model_len,
            padded_reqs,
            advance_draft_positions=True,
        )
        assert torch.equal(buf.input_ids[:live_reqs], ref_buf.input_ids[:live_reqs])
        assert torch.equal(buf.positions[:live_reqs], ref_buf.positions[:live_reqs])
        assert torch.equal(sample_src[:live_reqs], ref_sample_src[:live_reqs])
        assert torch.equal(buf.seq_lens, ref_buf.seq_lens)
        assert torch.equal(buf.query_start_loc, ref_buf.query_start_loc)
    else:
        assert buf.seq_lens.tolist() == [0] * padded_reqs
        assert buf.query_start_loc.tolist() == [0] * (padded_reqs + 1)

    expected_req_ids = list(range(live_reqs)) + [0] * (padded_reqs - live_reqs)
    assert req_id_0.tolist() == expected_req_ids
    assert req_id_1.tolist() == expected_req_ids
