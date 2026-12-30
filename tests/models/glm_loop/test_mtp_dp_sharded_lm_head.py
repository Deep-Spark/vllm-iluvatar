# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DP-sharded FP8 GLM-Loop MTP lm_head and speculator wiring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from conftest import requires_corex30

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


def _make_fake_mtp_model(head, *, loaded_layers=None):
    from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import (
        IluFp8Config,
    )

    layer = SimpleNamespace(
        self_attn=SimpleNamespace(prepare_absorbed_weights=lambda: None),
        shared_head=SimpleNamespace(head=head),
    )
    model = object.__new__(GlmLoopMTPModel)
    model.model = SimpleNamespace(layers={"0": layer})
    model.quant_config = object.__new__(IluFp8Config)
    model.logits_processor = SimpleNamespace(
        logits_as_input=False,
        soft_cap=None,
        scale=1.0,
        org_vocab_size=head.weight.shape[0],
    )
    model._load_weights_called = True
    model._loaded_lm_head_layers = set(loaded_layers or ())
    return model, layer


def test_shared_lm_head_defers_fp8_proxy_and_gates_dp_sharding(monkeypatch):
    from vllm.distributed import parallel_state as pstate

    from vllm_iluvatar.models.glm_loop import mtp as mtp_mod

    monkeypatch.setattr(mtp_mod, "is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_GLM_MTP_FP8_LM_HEAD", "1")
    monkeypatch.delenv("VLLM_ILU_GLM_MTP_DP_SHARDED_LM_HEAD", raising=False)
    fake_dp = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        device_communicator=SimpleNamespace(all_gather_into_tensor=lambda *a: None),
    )
    monkeypatch.setattr(pstate, "_DP", fake_dp, raising=False)

    built = []
    refreshed = []

    class _FakeProxy:
        def __init__(self, head, quant_config, *, dp_group=None):
            built.append((head, dp_group))
            self.is_dp_sharded = dp_group is not None
            self.vocab_start = 0
            self.vocab_end = head.weight.shape[0]
            self.output_size_per_partition = head.weight.shape[0]
            self.dp_size = dp_group.world_size if dp_group is not None else 1

        def refresh_from_head(self, head):
            refreshed.append(head)

    monkeypatch.setattr(mtp_mod, "_Fp8DraftLMHeadProxy", _FakeProxy)

    class _FakeWeight:
        is_cuda = True
        dtype = torch.bfloat16
        ndim = 2
        shape = (256, 64)

        def __init__(self, version=0):
            self._version = version

    uninit_head = SimpleNamespace(weight=_FakeWeight(), bias=None, tp_size=1)
    target_head = SimpleNamespace(weight=_FakeWeight(), bias=None, tp_size=1)
    model, layer = _make_fake_mtp_model(uninit_head)

    # process_weights_after_loading must NOT quantize uninit_head when load_weights skipped lm_head.
    model.process_weights_after_loading()
    assert built == []
    assert model.supports_dp_sharded_top_tokens is False

    # Default env (VLLM_ILU_GLM_MTP_DP_SHARDED_LM_HEAD=0) keeps original shared
    # target_lm_head without allocating an extra replicated FP8 copy.
    layer.shared_head.head = target_head
    model.prepare_fp8_draft_lm_head(allow_dp_shard=True)
    assert built == []
    assert model.supports_dp_sharded_top_tokens is False

    # Opt-in env builds replicated proxy when eager fallback (allow_dp_shard=False),
    # and upgrades to DP-sharded when allow_dp_shard=True.
    monkeypatch.setenv("VLLM_ILU_GLM_MTP_DP_SHARDED_LM_HEAD", "1")
    model.prepare_fp8_draft_lm_head(allow_dp_shard=False)
    assert built == [(target_head, None)]
    assert model.supports_dp_sharded_top_tokens is False

    model.prepare_fp8_draft_lm_head(allow_dp_shard=True)
    assert built[-1] == (target_head, fake_dp)
    assert model.supports_dp_sharded_top_tokens is True
    assert len(built) == 2

    # Repeated call with unchanged weight object & version reuses existing proxy.
    model.prepare_fp8_draft_lm_head(allow_dp_shard=True)
    assert len(built) == 2

    # In-place weight update bumps _version and refreshes the FP8 proxy in place.
    target_head.weight._version = 1
    model.prepare_fp8_draft_lm_head(allow_dp_shard=True)
    assert len(built) == 2
    assert refreshed == [target_head]

    # process_weights_after_loading always builds replicated (allow_dp_shard=False) even with opt-in env=1.
    sep_head = SimpleNamespace(weight=_FakeWeight(), bias=None, tp_size=1)
    sep_model, _ = _make_fake_mtp_model(sep_head, loaded_layers={"0"})
    sep_model.process_weights_after_loading()
    assert built[-1] == (sep_head, None)
    assert sep_model.supports_dp_sharded_top_tokens is False


def test_get_top_tokens_uses_eager_fallback_outside_capture(monkeypatch):
    from vllm_iluvatar.models.glm_loop import mtp as mtp_mod

    model = object.__new__(GlmLoopMTPModel)
    calls = []
    fake_proxy = SimpleNamespace(
        is_dp_sharded=True,
        top_tokens_dp_sharded=lambda h: calls.append("sharded") or torch.tensor([7]),
    )
    fake_head = SimpleNamespace(
        tp_size=1,
        shard_indices=SimpleNamespace(
            num_org_vocab_padding=0,
            org_vocab_start_index=0,
            org_vocab_end_index=3,
        ),
    )
    fake_layer = SimpleNamespace(
        _fp8_head_proxy=fake_proxy,
        shared_head=SimpleNamespace(head=fake_head),
    )
    model._layer = lambda idx=0: fake_layer
    model.logits_processor = SimpleNamespace(
        head_dtype=None,
        scale=1.0,
        soft_cap=None,
        _apply_head=lambda head, h, _sm: (
            calls.append(("apply_head", head is fake_head))
            or torch.tensor([[0.1, 0.9, 0.2]], dtype=torch.float32, device=h.device)
        ),
    )
    monkeypatch.setattr(
        mtp_mod,
        "_compute_logits",
        lambda lp, head, h: (
            calls.append(("eager_cpu", head is fake_head))
            or torch.tensor([[0.1, 0.9, 0.2]])
        ),
    )

    h = torch.zeros(1, 4)
    out = model.get_top_tokens(h)
    assert calls == [("eager_cpu", True)]
    assert out.tolist() == [1]

    # Non-capturing CUDA tensor must bypass DP-sharded proxy and use full shared_head.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    if torch.cuda.is_available():
        calls.clear()
        out_cuda = model.get_top_tokens(h.cuda())
        assert calls == [("apply_head", True)]
        assert out_cuda.tolist() == [1]

        # During capture it must dispatch to DP-sharded top_tokens_dp_sharded.
        calls.clear()
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        out_cap = model.get_top_tokens(h.cuda())
        assert calls == ["sharded"]
        assert out_cap.tolist() == [7]

        # During lockstep capture warmup it must also use top_tokens_dp_sharded.
        calls.clear()
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        model._in_dp_lockstep_capture = True
        out_lockstep = model.get_top_tokens(h.cuda())
        assert calls == ["sharded"]
        assert out_lockstep.tolist() == [7]
        model._in_dp_lockstep_capture = False


@requires_corex30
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


@requires_corex30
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
    monkeypatch.setenv("VLLM_ILU_TP1_FULL_DRAFT_GRAPH", "1")
    seen = []

    sp_full, _ = _make_load_speculator(draft_enforce_eager=False)
    sp_full.model.prepare_fp8_draft_lm_head = lambda *, allow_dp_shard=False: (
        seen.append(allow_dp_shard)
    )
    speculator.make_load_model(lambda self, tgt: None)(sp_full, "target")

    sp_eager, _ = _make_load_speculator(draft_enforce_eager=True)
    sp_eager.model.prepare_fp8_draft_lm_head = lambda *, allow_dp_shard=False: (
        seen.append(allow_dp_shard)
    )
    speculator.make_load_model(lambda self, tgt: None)(sp_eager, "target")

    # Explicit use_local_argmax_reduction=True must still receive allow_dp_shard=True
    # without re-running _validate_local_argmax_reduction().
    sp_explicit, validated = _make_load_speculator(
        draft_enforce_eager=False, use_local_argmax_reduction=True
    )
    sp_explicit.model.prepare_fp8_draft_lm_head = lambda *, allow_dp_shard=False: (
        seen.append(allow_dp_shard)
    )
    speculator.make_load_model(lambda self, tgt: None)(sp_explicit, "target")
    assert seen == [True, False, True]
    assert sp_explicit.use_local_argmax_reduction is True
    assert validated == []


def test_load_weights_clears_cached_fp8_head_proxy(monkeypatch):
    from vllm_iluvatar.models.glm_loop import mtp as mtp_mod

    layer = torch.nn.Module()
    layer.shared_head = SimpleNamespace(head=SimpleNamespace())
    layer._fp8_head_proxy = object()
    model = object.__new__(GlmLoopMTPModel)
    model.model = SimpleNamespace(layers=torch.nn.ModuleDict({"0": layer}))
    model.config = SimpleNamespace(n_routed_experts=1)

    monkeypatch.setattr(
        mtp_mod,
        "load_decoder_weights",
        lambda m, weights_iter, n_experts: {name for name, _ in weights_iter},
    )
    loaded = model.load_weights([("lm_head.weight", torch.ones(256, 64))])
    assert "model.layers.0.shared_head.head.weight" in loaded
    assert layer._fp8_head_proxy is None
    assert model._loaded_lm_head_layers == {"0"}

    # Deferred mount (shared_head.head is None) skips head loading cleanly.
    deferred_layer = torch.nn.Module()
    deferred_layer.shared_head = SimpleNamespace(head=None)
    deferred_layer._fp8_head_proxy = None
    deferred_model = object.__new__(GlmLoopMTPModel)
    deferred_model.model = SimpleNamespace(
        layers=torch.nn.ModuleDict({"0": deferred_layer})
    )
    deferred_model.config = SimpleNamespace(n_routed_experts=1)
    loaded_deferred = deferred_model.load_weights(
        [("lm_head.weight", torch.ones(256, 64))]
    )
    assert "model.layers.0.shared_head.head.weight" not in loaded_deferred
    assert deferred_model._loaded_lm_head_layers == set()


def test_prepare_fp8_draft_lm_head_handles_inference_mode_parameter(monkeypatch):
    from vllm_iluvatar.models.glm_loop import mtp as mtp_mod

    monkeypatch.setattr(mtp_mod, "is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_GLM_MTP_FP8_LM_HEAD", "1")
    monkeypatch.setenv("VLLM_ILU_GLM_MTP_DP_SHARDED_LM_HEAD", "1")

    built = []

    class _FakeProxy:
        def __init__(self, head, quant_config, *, dp_group=None):
            built.append((head, dp_group))
            self.is_dp_sharded = dp_group is not None
            self.vocab_start = 0
            self.vocab_end = head.weight.shape[0]
            self.output_size_per_partition = head.weight.shape[0]
            self.dp_size = 1

    monkeypatch.setattr(mtp_mod, "_Fp8DraftLMHeadProxy", _FakeProxy)

    class _CudaInferenceParam(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    with torch.inference_mode():
        uninit_w = torch.nn.Parameter(
            torch.zeros(256, 64, dtype=torch.bfloat16).as_subclass(_CudaInferenceParam),
            requires_grad=False,
        )
        target_w = torch.nn.Parameter(
            torch.ones(256, 64, dtype=torch.bfloat16).as_subclass(_CudaInferenceParam),
            requires_grad=False,
        )
    assert uninit_w.is_inference() and target_w.is_inference()

    uninit_head = SimpleNamespace(weight=uninit_w, bias=None, tp_size=1)
    target_head = SimpleNamespace(weight=target_w, bias=None, tp_size=1)
    model, layer = _make_fake_mtp_model(uninit_head)

    # Deferred before target mount must not raise on inference-mode tensor.
    model.process_weights_after_loading()
    assert built == []

    # After target mount, first prepare builds proxy and repeated prepare reuses it.
    layer.shared_head.head = target_head
    model.prepare_fp8_draft_lm_head(allow_dp_shard=False)
    assert len(built) == 1
    model.prepare_fp8_draft_lm_head(allow_dp_shard=False)
    assert len(built) == 1


def test_mtp_init_defers_embed_tokens_on_cuda_pp1_without_dereferencing_none(
    monkeypatch,
):
    from vllm_iluvatar.models.glm_loop import mtp as mtp_mod

    seen_devices = []

    class _FakeCudaTensor:
        device = torch.device("cuda", 0)

    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: _FakeCudaTensor())
    monkeypatch.setattr(
        "vllm.distributed.get_pp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(
        mtp_mod.GlmLoopLayout,
        "from_config",
        staticmethod(lambda cfg: SimpleNamespace(physical_layers=4)),
    )

    shared_buf = torch.zeros((4, 8), dtype=torch.int32)

    def _fake_alloc_topk(vllm_config, config, device):
        seen_devices.append(("alloc", device))
        return shared_buf

    class _FakeMTPLayer(torch.nn.Module):
        def __init__(
            self,
            vllm_config,
            config,
            prefix,
            physical,
            device,
            *,
            topk_indices_buffer=None,
        ):
            super().__init__()
            seen_devices.append(("layer", physical, device, topk_indices_buffer))

    monkeypatch.setattr(mtp_mod, "_allocate_topk", _fake_alloc_topk)
    monkeypatch.setattr(mtp_mod, "GlmLoopMTPLayer", _FakeMTPLayer)
    monkeypatch.setattr(mtp_mod, "set_glm_loop_moe_layers", lambda m, ls: None)
    monkeypatch.setattr(
        mtp_mod, "GlmLoopRotaryEmbedding", lambda cfg, max_len: object()
    )
    monkeypatch.setattr(mtp_mod, "LogitsProcessor", lambda vocab: object())
    monkeypatch.setattr(
        mtp_mod,
        "make_empty_intermediate_tensors_factory",
        lambda keys, h: (lambda *a: None),
    )

    cfg = SimpleNamespace(
        vocab_size=256,
        hidden_size=64,
        num_nextn_predict_layers=2,
    )
    vllm_config = SimpleNamespace(
        quant_config=None,
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_text_config=cfg, max_model_len=128)
        ),
    )
    model = GlmLoopMTPModel(vllm_config=vllm_config)
    assert model.model.embed_tokens is None
    assert seen_devices[0] == ("alloc", torch.device("cuda", 0))
    assert seen_devices[1] == ("layer", 4, torch.device("cuda", 0), shared_buf)
    assert seen_devices[2] == ("layer", 5, torch.device("cuda", 0), shared_buf)


def test_prepare_fp8_draft_lm_head_refreshes_inplace_on_weight_reload(monkeypatch):
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    from vllm_iluvatar.models.glm_loop import mtp as mtp_mod

    monkeypatch.setattr(mtp_mod, "is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_GLM_MTP_FP8_LM_HEAD", "1")
    monkeypatch.setenv("VLLM_ILU_GLM_MTP_DP_SHARDED_LM_HEAD", "1")

    built = []
    refreshed = []

    class _FakeCudaParam(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    class _FakeProxy:
        def __init__(self, head, quant_config, *, dp_group=None):
            built.append(head)
            self.is_dp_sharded = dp_group is not None
            self.vocab_start = 0
            self.vocab_end = head.weight.shape[0]
            self.output_size_per_partition = head.weight.shape[0]
            self.dp_size = 1
            self.weight = head.weight.detach().clone()
            self.weight_scale = torch.ones(head.weight.shape[0], dtype=torch.float32)

        def refresh_from_head(self, head):
            refreshed.append(head)
            self.weight.copy_(head.weight.data)

    monkeypatch.setattr(mtp_mod, "_Fp8DraftLMHeadProxy", _FakeProxy)

    param = torch.nn.Parameter(
        torch.ones((256, 64), dtype=torch.bfloat16).as_subclass(_FakeCudaParam),
        requires_grad=False,
    )
    head = SimpleNamespace(weight=param, bias=None, tp_size=1, _ilu_load_generation=1)
    model, layer = _make_fake_mtp_model(head)

    model.prepare_fp8_draft_lm_head(allow_dp_shard=False)
    assert len(built) == 1
    assert len(refreshed) == 0
    proxy = layer._fp8_head_proxy
    orig_ptr = proxy.weight.data_ptr()

    # Reload weights via default_weight_loader (.data.copy_ does NOT bump _version)
    # plus GlmLoopForCausalLM's _ilu_load_generation counter.
    default_weight_loader(param, torch.full((256, 64), 3.0, dtype=torch.bfloat16))
    head._ilu_load_generation += 1

    model.prepare_fp8_draft_lm_head(allow_dp_shard=False)
    assert len(built) == 1
    assert len(refreshed) == 1
    assert layer._fp8_head_proxy is proxy
    assert proxy.weight.data_ptr() == orig_ptr
    assert torch.all(proxy.weight == 3.0)

    # Explicit force_refresh also updates in place without rebuilding.
    default_weight_loader(param, torch.full((256, 64), 5.0, dtype=torch.bfloat16))
    model.prepare_fp8_draft_lm_head(allow_dp_shard=False, force_refresh=True)
    assert len(built) == 1
    assert len(refreshed) == 2
    assert proxy.weight.data_ptr() == orig_ptr
    assert torch.all(proxy.weight == 5.0)


def test_target_model_load_weights_auto_refreshes_bound_mtp_fp8_proxy(monkeypatch):
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    from vllm_iluvatar.models.glm_loop import model as glm_model_mod
    from vllm_iluvatar.models.glm_loop import mtp as mtp_mod

    monkeypatch.setattr(mtp_mod, "is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_GLM_MTP_FP8_LM_HEAD", "1")
    monkeypatch.setenv("VLLM_ILU_GLM_MTP_DP_SHARDED_LM_HEAD", "1")

    refreshed = []

    class _FakeCudaParam(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    class _FakeProxy:
        def __init__(self, head, quant_config, *, dp_group=None):
            self.is_dp_sharded = dp_group is not None
            self.vocab_start = 0
            self.vocab_end = head.weight.shape[0]
            self.output_size_per_partition = head.weight.shape[0]
            self.dp_size = 1
            self.weight = head.weight.detach().clone()
            self.weight_scale = torch.ones(head.weight.shape[0], dtype=torch.float32)

        def refresh_from_head(self, head):
            refreshed.append(float(head.weight.data[0, 0].item()))
            self.weight.copy_(head.weight.data)

    monkeypatch.setattr(mtp_mod, "_Fp8DraftLMHeadProxy", _FakeProxy)

    param = torch.nn.Parameter(
        torch.ones((256, 64), dtype=torch.bfloat16).as_subclass(_FakeCudaParam),
        requires_grad=False,
    )
    head = torch.nn.Module()
    head.weight = param
    head.bias = None
    head.tp_size = 1

    mtp_model, layer = _make_fake_mtp_model(head)
    mtp_model.prepare_fp8_draft_lm_head(allow_dp_shard=False)
    proxy = layer._fp8_head_proxy
    orig_ptr = proxy.weight.data_ptr()
    assert torch.all(proxy.weight == 1.0)

    # Simulate target-side GlmLoopForCausalLM.load_weights reloading lm_head.weight
    # WITHOUT calling mtp_model.prepare_fp8_draft_lm_head() again.
    target = object.__new__(glm_model_mod.GlmLoopForCausalLM)
    torch.nn.Module.__init__(target)
    target.lm_head = head
    target.model = SimpleNamespace(layout=SimpleNamespace())

    class _FakeLoader:
        def __init__(self, mod):
            self.mod = mod

        def load_weights(self, weights):
            loaded = set()
            for name, tensor in weights:
                if name == "lm_head.weight":
                    default_weight_loader(self.mod.lm_head.weight, tensor)
                    loaded.add(name)
            return loaded

    monkeypatch.setattr(glm_model_mod, "AutoWeightsLoader", _FakeLoader)
    monkeypatch.setattr(
        glm_model_mod, "remap_glm_loop_weight_name", lambda name, _layout: name
    )

    loaded_1 = target.load_weights(
        [("lm_head.weight", torch.full((256, 64), 4.0, dtype=torch.bfloat16))]
    )
    assert "lm_head.weight" in loaded_1
    assert refreshed == [4.0]
    assert proxy.weight.data_ptr() == orig_ptr
    assert torch.all(proxy.weight == 4.0)

    # Second reload via target entry updates in place again and keeps address stable.
    loaded_2 = target.load_weights(
        [("lm_head.weight", torch.full((256, 64), 7.0, dtype=torch.bfloat16))]
    )
    assert "lm_head.weight" in loaded_2
    assert refreshed == [4.0, 7.0]
    assert proxy.weight.data_ptr() == orig_ptr
    assert torch.all(proxy.weight == 7.0)


def test_target_model_post_weight_reload_refreshes_bound_mtp_fp8_proxy():
    """Kernel-format reload (in-place copy_ + _ilu_post_weight_reload) refreshes bound FP8 proxies."""
    from vllm_iluvatar.models.glm_loop import model as glm_model
    from vllm_iluvatar.models.glm_loop import mtp as mtp_mod

    class _FakeHead(torch.nn.Module):
        def __init__(self, vocab: int, hidden: int, init_val: float):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.full((vocab, hidden), init_val, dtype=torch.bfloat16),
                requires_grad=False,
            )

    class _FakeRefreshableProxy:
        def __init__(self, head: _FakeHead):
            self._source_weight_id = id(head.weight)
            self.weight = head.weight.detach().clone()

        def refresh_from_head(self, head: _FakeHead) -> None:
            with torch.no_grad():
                self.weight.copy_(head.weight.detach())

    target = object.__new__(glm_model.GlmLoopForCausalLM)
    torch.nn.Module.__init__(target)
    head = _FakeHead(256, 64, init_val=1.0)
    target.lm_head = head

    proxy = _FakeRefreshableProxy(head)
    orig_ptr = proxy.weight.data_ptr()
    mtp_mod._register_fp8_head_proxy(head, proxy)

    # Simulate checkpoint-format reload -> 4.0, kernel-format copy_ -> 7.0 -> 9.0,
    # then checkpoint-format reload -> 11.0 (preserving proxy data_ptr throughout).
    with torch.no_grad():
        head.weight.fill_(4.0)
    target._ilu_post_weight_reload()
    assert float(proxy.weight[0, 0]) == 4.0

    with torch.inference_mode():
        head.weight.copy_(torch.full((256, 64), 7.0, dtype=torch.bfloat16))
    target._ilu_post_weight_reload()
    assert float(proxy.weight[0, 0]) == 7.0

    with torch.inference_mode():
        head.weight.copy_(torch.full((256, 64), 9.0, dtype=torch.bfloat16))
    target._ilu_post_weight_reload()
    assert float(proxy.weight[0, 0]) == 9.0

    with torch.no_grad():
        head.weight.fill_(11.0)
    target._ilu_post_weight_reload()
    assert float(proxy.weight[0, 0]) == 11.0
    assert proxy.weight.data_ptr() == orig_ptr


def test_multimodal_post_weight_reload_forwards_and_deduplicates_checkpoint_refresh(
    monkeypatch,
):
    """Outer VLM forwards _ilu_post_weight_reload and checkpoint reload refreshes once."""
    from vllm_iluvatar.models.glm_loop import model as glm_model
    from vllm_iluvatar.models.glm_loop import mtp as mtp_mod
    from vllm_iluvatar.models.glm_loop import multimodal as glm_mm

    class _FakeHead(torch.nn.Module):
        def __init__(self, init_val: float):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.full((64, 32), init_val, dtype=torch.bfloat16),
                requires_grad=False,
            )

    seen_vals: list[float] = []

    class _RecordingProxy:
        def __init__(self, head: _FakeHead):
            self._source_weight_id = id(head.weight)
            self.weight = head.weight.detach().clone()

        def refresh_from_head(self, head: _FakeHead) -> None:
            with torch.no_grad():
                self.weight.copy_(head.weight.detach())
            seen_vals.append(float(self.weight[0, 0]))

    class _FakeLoader:
        def __init__(self, target_model):
            self.target = target_model

        def load_weights(self, weights):
            loaded = set()
            for name, tensor in weights:
                if name == "lm_head.weight":
                    with torch.no_grad():
                        self.target.lm_head.weight.copy_(tensor)
                    loaded.add(name)
            return loaded

    monkeypatch.setattr(glm_model, "AutoWeightsLoader", _FakeLoader)
    monkeypatch.setattr(glm_model, "remap_glm_loop_weight_name", lambda n, _l: n)

    lm = object.__new__(glm_model.GlmLoopForCausalLM)
    torch.nn.Module.__init__(lm)
    lm.model = SimpleNamespace(layout=None)
    head = _FakeHead(1.0)
    lm.lm_head = head

    outer = object.__new__(glm_mm.GlmLoopForConditionalGeneration)
    torch.nn.Module.__init__(outer)
    outer.language_model = lm

    proxy = _RecordingProxy(head)
    orig_ptr = proxy.weight.data_ptr()
    mtp_mod._register_fp8_head_proxy(head, proxy)

    # 1) Checkpoint reload (load_weights + outer._ilu_post_weight_reload) refreshes ONCE.
    lm.load_weights(
        [("lm_head.weight", torch.full((64, 32), 4.0, dtype=torch.bfloat16))]
    )
    outer._ilu_post_weight_reload()

    # 2) Two kernel-format copy_() reloads through outer._ilu_post_weight_reload refresh ONCE each.
    with torch.inference_mode():
        head.weight.copy_(torch.full((64, 32), 7.0, dtype=torch.bfloat16))
    outer._ilu_post_weight_reload()

    with torch.inference_mode():
        head.weight.copy_(torch.full((64, 32), 9.0, dtype=torch.bfloat16))
    outer._ilu_post_weight_reload()

    # 3) Second checkpoint reload refreshes ONCE.
    lm.load_weights(
        [("lm_head.weight", torch.full((64, 32), 11.0, dtype=torch.bfloat16))]
    )
    outer._ilu_post_weight_reload()

    assert seen_vals == [4.0, 7.0, 9.0, 11.0]
    assert proxy.weight.data_ptr() == orig_ptr


def test_independent_draft_weight_update_refreshes_fp8_proxy_inplace_and_invalidates_on_layout_change(
    monkeypatch,
):
    """Independent draft reload (checkpoint or kernel copy_ + finish_weight_update) refreshes
    same-layout FP8 proxies in place (preserving data_ptr for CUDA graphs) and invalidates on
    shape/layout change."""
    from vllm_iluvatar.models.glm_loop import mtp as mtp_mod

    class _FakeHead(torch.nn.Module):
        def __init__(self, vocab: int, hidden: int, init_val: float):
            super().__init__()
            self.tp_size = 1
            self.weight = torch.nn.Parameter(
                torch.full((vocab, hidden), init_val, dtype=torch.bfloat16),
                requires_grad=False,
            )

    seen_vals: list[float] = []

    class _RecordingShardedProxy:
        def __init__(self, head: _FakeHead):
            self.is_dp_sharded = True
            self.dp_size = 2
            self.dp_rank = 0
            self.tp_size = 1
            self.vocab_start = 0
            self.vocab_end = head.weight.shape[0] // 2
            self.output_size_per_partition = head.weight.shape[0] // 2
            self.input_size_per_partition = head.weight.shape[1]
            self.weight = head.weight.detach()[: self.vocab_end].clone()
            self.weight_scale = torch.ones(self.vocab_end, dtype=torch.float32)

        is_compatible_with_head = mtp_mod._Fp8DraftLMHeadProxy.is_compatible_with_head

        def refresh_from_head(self, head: _FakeHead) -> None:
            with torch.no_grad():
                self.weight.copy_(
                    head.weight.detach()[self.vocab_start : self.vocab_end]
                )
                self.weight_scale.fill_(float(head.weight[0, 0]))
            seen_vals.append(float(self.weight[0, 0]))

    def _fake_load_decoder_weights(model, weights, _num_experts):
        loaded = set()
        for name, tensor in weights:
            if name.endswith(".shared_head.head.weight"):
                layer_key = name.split(".")[2]
                with torch.no_grad():
                    model.model.layers[layer_key].shared_head.head.weight.copy_(tensor)
                loaded.add(name)
        return loaded

    monkeypatch.setattr(mtp_mod, "load_decoder_weights", _fake_load_decoder_weights)

    head = _FakeHead(256, 64, init_val=11.0)
    layer = torch.nn.Module()
    layer.shared_head = SimpleNamespace(head=head)
    proxy = _RecordingShardedProxy(head)
    orig_w_ptr = proxy.weight.data_ptr()
    orig_s_ptr = proxy.weight_scale.data_ptr()
    layer._fp8_head_proxy = proxy

    draft = object.__new__(GlmLoopMTPModel)
    torch.nn.Module.__init__(draft)
    draft.model = SimpleNamespace(layers={"0": layer})
    draft.config = SimpleNamespace(n_routed_experts=1)
    draft.supports_dp_sharded_top_tokens = True

    # 1) Independent draft checkpoint update via lm_head.weight + finish_weight_update hook.
    draft.load_weights(
        [("lm_head.weight", torch.full((256, 64), 13.0, dtype=torch.bfloat16))]
    )
    draft._ilu_post_weight_reload()
    assert layer._fp8_head_proxy is proxy
    assert proxy.weight.data_ptr() == orig_w_ptr
    assert proxy.weight_scale.data_ptr() == orig_s_ptr
    assert float(proxy.weight[0, 0]) == 13.0
    assert float(proxy.weight_scale[0]) == 13.0

    # 2) Independent draft checkpoint update via per-layer shared_head.head.weight + hook.
    draft.load_weights(
        [
            (
                "model.layers.0.shared_head.head.weight",
                torch.full((256, 64), 17.0, dtype=torch.bfloat16),
            )
        ]
    )
    draft._ilu_post_weight_reload()
    assert layer._fp8_head_proxy is proxy
    assert proxy.weight.data_ptr() == orig_w_ptr
    assert float(proxy.weight[0, 0]) == 17.0

    # 3) Independent draft kernel-format copy_() in inference_mode + finish_weight_update hook.
    with torch.inference_mode():
        head.weight.copy_(torch.full((256, 64), 19.0, dtype=torch.bfloat16))
    draft._ilu_post_weight_reload()
    assert layer._fp8_head_proxy is proxy
    assert proxy.weight.data_ptr() == orig_w_ptr
    assert float(proxy.weight[0, 0]) == 19.0
    assert seen_vals == [13.0, 17.0, 19.0]

    # 4) Layout change invalidates the cached proxy and disables sharded top-token flag.
    head.weight = torch.nn.Parameter(
        torch.full((512, 64), 23.0, dtype=torch.bfloat16), requires_grad=False
    )
    draft._ilu_post_weight_reload()
    assert layer._fp8_head_proxy is None
    assert draft.supports_dp_sharded_top_tokens is False
