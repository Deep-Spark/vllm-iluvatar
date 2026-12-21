# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DP-sharded FP8 GLM-Loop MTP lm_head and speculator wiring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from conftest import requires_cuda

from vllm_iluvatar.models.glm_loop.mtp import (
    GlmLoopMTPModel,
    _compute_aligned_vocab_shard,
    _Fp8DraftLMHeadProxy,
)
from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive import speculator


@pytest.mark.parametrize(
    "vocab_size,dp_size,expected_align",
    [
        (154880, 16, 128),
        (154880, 8, 128),
        (154880, 4, 128),
        (129280, 16, 128),
        (1024 + 32, 4, 32),
    ],
)
def test_compute_aligned_vocab_shard_exact_partition(
    vocab_size, dp_size, expected_align
):
    bounds = [
        _compute_aligned_vocab_shard(vocab_size, dp_size, r) for r in range(dp_size)
    ]
    assert all(b is not None for b in bounds)
    assert bounds[0][0] == 0
    assert bounds[-1][1] == vocab_size
    for i, (s, e) in enumerate(bounds):
        assert e > s
        assert (e - s) % expected_align == 0
        if i > 0:
            assert s == bounds[i - 1][1]


def test_compute_aligned_vocab_shard_rejects_invalid():
    assert _compute_aligned_vocab_shard(154880, 1, 0) is None
    assert _compute_aligned_vocab_shard(154880, 16, -1) is None
    assert _compute_aligned_vocab_shard(154880, 16, 16) is None
    assert _compute_aligned_vocab_shard(100, 2, 0) is None
    assert _compute_aligned_vocab_shard(128, 4, 0) is None


def _make_load_speculator(
    *,
    tp_size=1,
    draft_logits=None,
    draft_sample_method="greedy",
    use_acceptance_estimator=False,
    draft_watermarker=None,
    supports_dp_sharded_top_tokens=True,
    use_local_argmax_reduction=False,
    draft_enforce_eager=False,
    model_enforce_eager=False,
):
    validated = []
    sp = SimpleNamespace(
        use_local_argmax_reduction=use_local_argmax_reduction,
        draft_logits=draft_logits,
        speculative_config=SimpleNamespace(
            draft_sample_method=draft_sample_method,
            enforce_eager=draft_enforce_eager,
        ),
        use_acceptance_estimator=use_acceptance_estimator,
        draft_watermarker=draft_watermarker,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
            model_config=SimpleNamespace(enforce_eager=model_enforce_eager),
        ),
        model=SimpleNamespace(
            supports_dp_sharded_top_tokens=supports_dp_sharded_top_tokens,
            get_top_tokens=lambda h: h.argmax(dim=-1),
        ),
        _validate_local_argmax_reduction=lambda: validated.append(True),
    )
    return sp, validated


def test_make_load_model_auto_enables_local_argmax(monkeypatch):
    monkeypatch.setattr(speculator, "_is_ivcore30_fn", lambda: True)
    monkeypatch.setenv("VLLM_ILU_TP1_FULL_DRAFT_GRAPH", "1")
    sp, validated = _make_load_speculator()
    loaded = []
    speculator.make_load_model(lambda self, tgt: loaded.append(tgt))(sp, "target")
    assert loaded == ["target"]
    assert sp.use_local_argmax_reduction is True
    assert validated == [True]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tp_size": 2},
        {"draft_logits": torch.zeros(1)},
        {"draft_sample_method": "probabilistic"},
        {"use_acceptance_estimator": True},
        {"draft_watermarker": object()},
        {"supports_dp_sharded_top_tokens": False},
        {"draft_enforce_eager": True},
        {"model_enforce_eager": True},
    ],
)
def test_make_load_model_respects_all_guards(monkeypatch, kwargs):
    monkeypatch.setattr(speculator, "_is_ivcore30_fn", lambda: True)
    monkeypatch.setenv("VLLM_ILU_TP1_FULL_DRAFT_GRAPH", "1")
    sp, validated = _make_load_speculator(**kwargs)
    speculator.make_load_model(lambda self, tgt: None)(sp, "target")
    assert sp.use_local_argmax_reduction is False
    assert validated == []


def test_patch_autoregressive_speculator_registers_cleanly(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
        AutoRegressiveSpeculator,
    )

    from vllm_iluvatar.ilu_patch.general_patches.spec_decode import (
        patch_autoregressive_speculator,
    )

    attrs = (
        "__init__",
        "load_model",
        "capture",
        "propose",
        "_multi_step_decode",
        "init_cudagraph_manager",
        "_prefill_graph_part",
        "_generate_draft_graph_part",
        "_generate_draft_tail",
    )
    for name in attrs:
        if hasattr(AutoRegressiveSpeculator, name):
            monkeypatch.setattr(
                AutoRegressiveSpeculator,
                name,
                getattr(AutoRegressiveSpeculator, name),
            )
        else:
            monkeypatch.delattr(AutoRegressiveSpeculator, name, raising=False)
    patch_autoregressive_speculator._apply()
    assert callable(AutoRegressiveSpeculator.load_model)


def test_compact_topk_indices_deduplicates_shared_buffer():
    from vllm_iluvatar.models.glm_loop.mtp import _GlmLoopMTPInnerModel

    inner = _GlmLoopMTPInnerModel()
    buf = torch.arange(16, dtype=torch.int32).view(4, 4)
    inner.layers = {
        "0": SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=buf)),
        "1": SimpleNamespace(self_attn=SimpleNamespace(topk_indices_buffer=buf)),
    }
    inner.compact_topk_indices(torch.tensor([3, 1], dtype=torch.long))
    assert buf[0].tolist() == [12, 13, 14, 15]
    assert buf[1].tolist() == [4, 5, 6, 7]


def test_make_capture_enables_lockstep_warmup_flag(monkeypatch):
    monkeypatch.setattr(speculator, "_is_ivcore30_fn", lambda: True)
    monkeypatch.setenv("VLLM_ILU_TP1_FULL_DRAFT_GRAPH", "1")
    seen = []
    model = SimpleNamespace(_in_dp_lockstep_capture=False)
    sp = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1)
        ),
        model=model,
        use_fused_multi_step_decode=False,
    )
    wrapped = speculator.make_capture(
        lambda self: seen.append(self.model._in_dp_lockstep_capture)
    )
    wrapped(sp)
    assert seen == [True]
    assert model._in_dp_lockstep_capture is False


def test_shared_lm_head_defers_fp8_proxy_until_target_attached(monkeypatch):
    from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import (
        IluFp8Config,
    )
    from vllm_iluvatar.models.glm_loop import mtp as mtp_mod

    monkeypatch.setattr(mtp_mod, "is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_GLM_MTP_FP8_LM_HEAD", "1")
    built_heads = []

    class _FakeProxy:
        def __init__(self, head, quant_config, *, dp_group=None):
            built_heads.append(head)
            self.is_dp_sharded = True
            self.vocab_start = 0
            self.vocab_end = head.weight.shape[0]
            self.output_size_per_partition = head.weight.shape[0]
            self.dp_size = 2

    monkeypatch.setattr(mtp_mod, "_Fp8DraftLMHeadProxy", _FakeProxy)

    class _FakeWeight:
        is_cuda = True
        dtype = torch.bfloat16
        ndim = 2
        shape = (128, 64)

    uninit_head = SimpleNamespace(weight=_FakeWeight(), bias=None)
    target_head = SimpleNamespace(weight=_FakeWeight(), bias=None)
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(prepare_absorbed_weights=lambda: None),
        shared_head=SimpleNamespace(head=uninit_head),
    )
    model = object.__new__(GlmLoopMTPModel)
    model.model = SimpleNamespace(layers={"0": layer})
    model.quant_config = object.__new__(IluFp8Config)
    model.logits_processor = SimpleNamespace(
        logits_as_input=False, soft_cap=None, scale=1.0, org_vocab_size=128
    )
    model._load_weights_called = True
    model._loaded_lm_head_layers = set()

    # process_weights_after_loading must NOT quantize uninit_head when load_weights skipped lm_head
    model.process_weights_after_loading()
    assert built_heads == []
    assert model.supports_dp_sharded_top_tokens is False

    # After load_eagle_model attaches target_head, prepare_fp8_draft_lm_head builds from target_head
    layer.shared_head.head = target_head
    model.prepare_fp8_draft_lm_head()
    assert built_heads == [target_head]
    assert model.supports_dp_sharded_top_tokens is True


def test_get_top_tokens_uses_eager_fallback_outside_capture(monkeypatch):
    model = object.__new__(GlmLoopMTPModel)
    calls = []
    fake_proxy = SimpleNamespace(
        is_dp_sharded=True,
        top_tokens_dp_sharded=lambda h: calls.append("sharded") or torch.tensor([7]),
    )
    fake_layer = SimpleNamespace(_fp8_head_proxy=fake_proxy)
    model._layer = lambda idx=0: fake_layer
    model.logits_processor = SimpleNamespace(head_dtype=None)
    model.compute_logits = lambda h, idx=0: (
        calls.append("eager") or torch.tensor([[0.1, 0.9, 0.2]])
    )

    h = torch.zeros(1, 4)
    out = model.get_top_tokens(h)
    assert calls == ["eager"]
    assert out.tolist() == [1]


@requires_cuda
@pytest.mark.parametrize(
    "dp_size,vocab_size,num_local", [(4, 4096, 3), (16, 154880, 2)]
)
def test_dp_sharded_fp8_lm_head_exact_argmax_vs_full_logits(
    dp_size, vocab_size, num_local
):
    from vllm.config import VllmConfig, set_current_vllm_config

    from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import (
        IluFp8Config,
    )

    cfg = VllmConfig()
    cfg.model_config = SimpleNamespace(dtype=torch.bfloat16)

    torch.manual_seed(42 + dp_size)
    device = torch.device("cuda")
    hidden_size = 256 if vocab_size == 4096 else 6144
    weight = (
        torch.randn(vocab_size, hidden_size, device=device, dtype=torch.bfloat16) * 0.05
    )
    head = SimpleNamespace(weight=weight, tp_size=1, shard_indices=(0, vocab_size, 0))
    quant_config = IluFp8Config(is_checkpoint_fp8_serialized=True)

    # Simulated synchronous DP collective across all ranks on a single GPU.
    x_per_rank = [
        torch.randn(num_local, hidden_size, device=device, dtype=torch.bfloat16)
        for _ in range(dp_size)
    ]
    all_x = torch.cat(x_per_rank, dim=0)

    class _SimDPComm:
        def __init__(self, rank):
            self.rank = rank
            self.keys_store = None

        def all_gather_into_tensor(self, output, input_):
            if input_.dtype == torch.int64:
                assert self.keys_store is not None
                output.copy_(self.keys_store.view(-1))
            else:
                output.copy_(all_x)

    comms = [_SimDPComm(r) for r in range(dp_size)]
    with set_current_vllm_config(cfg):
        proxies = [
            _Fp8DraftLMHeadProxy(
                head,
                quant_config,
                dp_group=SimpleNamespace(
                    world_size=dp_size,
                    rank_in_group=r,
                    device_communicator=comms[r],
                ),
            )
            for r in range(dp_size)
        ]
    assert all(p.is_dp_sharded for p in proxies)

    # First compute per-rank shard logits and packed keys to populate simulated key all-gather.
    shard_logits = []
    packed_all = []
    for p in proxies:
        logits_r = p.quant_method.apply(p, all_x)
        shard_logits.append(logits_r)
        packed_all.append(
            p._ixf_ops.vocab_row_argmax_key(logits_r, vocab_offset=p.vocab_start)
        )
    full_fp8_logits = torch.cat(shard_logits, dim=-1)
    expected_all = full_fp8_logits.argmax(dim=-1)
    packed_table = torch.stack(packed_all, dim=0)

    for r in range(dp_size):
        comms[r].keys_store = packed_table
        got = proxies[r].top_tokens_dp_sharded(x_per_rank[r])
        expected_r = expected_all[r * num_local : (r + 1) * num_local]
        assert got.dtype == torch.int64
        torch.testing.assert_close(got, expected_r, rtol=0, atol=0)


@requires_cuda
def test_dp_sharded_fp8_lm_head_cuda_graph_capture_and_replay():
    from vllm.config import VllmConfig, set_current_vllm_config

    from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import (
        IluFp8Config,
    )

    cfg = VllmConfig()
    cfg.model_config = SimpleNamespace(dtype=torch.bfloat16)

    torch.manual_seed(123)
    device = torch.device("cuda")
    dp_size = 4
    vocab_size = 4096
    hidden_size = 256
    num_local = 3

    weight = (
        torch.randn(vocab_size, hidden_size, device=device, dtype=torch.bfloat16) * 0.05
    )
    head = SimpleNamespace(weight=weight, tp_size=1, shard_indices=(0, vocab_size, 0))
    quant_config = IluFp8Config(is_checkpoint_fp8_serialized=True)

    class _GraphSafeMockComm:
        def all_gather_into_tensor(self, output, input_):
            output.view(dp_size, *input_.shape).copy_(
                input_.unsqueeze(0).expand(dp_size, *input_.shape)
            )

    with set_current_vllm_config(cfg):
        proxy = _Fp8DraftLMHeadProxy(
            head,
            quant_config,
            dp_group=SimpleNamespace(
                world_size=dp_size,
                rank_in_group=1,
                device_communicator=_GraphSafeMockComm(),
            ),
        )
    assert proxy.is_dp_sharded

    static_x = torch.randn(num_local, hidden_size, device=device, dtype=torch.bfloat16)
    # Warmup once on default stream before capture
    _ = proxy.top_tokens_dp_sharded(static_x)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_out = proxy.top_tokens_dp_sharded(static_x)

    # Replay with brand-new inputs and compare bit-exact against eager execution.
    for seed in (7, 19):
        torch.manual_seed(seed)
        new_x = torch.randn(num_local, hidden_size, device=device, dtype=torch.bfloat16)
        static_x.copy_(new_x)
        g.replay()
        eager_out = proxy.top_tokens_dp_sharded(new_x)
        torch.cuda.synchronize()
        torch.testing.assert_close(static_out, eager_out, rtol=0, atol=0)


def test_make_load_model_passes_allow_dp_shard_flag(monkeypatch):
    monkeypatch.setattr(speculator, "_is_ivcore30_fn", lambda: True)
    monkeypatch.setenv("VLLM_ILU_TP1_FULL_DRAFT_GRAPH", "1")
    seen = []

    sp_full, _ = _make_load_speculator(draft_enforce_eager=False)
    sp_full.model.prepare_fp8_draft_lm_head = lambda *, allow_dp_shard=True: (
        seen.append(allow_dp_shard)
    )
    speculator.make_load_model(lambda self, tgt: None)(sp_full, "target")

    sp_eager, _ = _make_load_speculator(draft_enforce_eager=True)
    sp_eager.model.prepare_fp8_draft_lm_head = lambda *, allow_dp_shard=True: (
        seen.append(allow_dp_shard)
    )
    speculator.make_load_model(lambda self, tgt: None)(sp_eager, "target")
    assert seen == [True, False]
