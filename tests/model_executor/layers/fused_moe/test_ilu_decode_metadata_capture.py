# SPDX-License-Identifier: Apache-2.0
"""Metadata-free cudagraph capture classification for the AFD FFN role."""

from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_iluvatar.model_executor.layers.fused_moe import ilu_decode_metadata as mod
from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
    ilu_ixinfer_w4a8 as ixinfer_w4a8_mod,
)
from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
    ilu_compressed_tensors_moe_w4a8_int8 as w4a8_mod,
)


@pytest.fixture
def capturing(monkeypatch):
    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod.torch.cuda, "is_current_stream_capturing", lambda: True)


def _make_ctx(
    *,
    attn_metadata=None,
    mode=CUDAGraphMode.NONE,
    afd_metadata=None,
    dp_metadata=None,
):
    additional_kwargs = {}
    if afd_metadata is not None:
        additional_kwargs["afd_metadata"] = afd_metadata
    return SimpleNamespace(
        attn_metadata=attn_metadata,
        cudagraph_runtime_mode=mode,
        additional_kwargs=additional_kwargs,
        dp_metadata=dp_metadata,
    )


def _set_forward_context(monkeypatch, ctx):
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: ctx)


def test_metadata_present_is_left_to_is_only_decode(monkeypatch, capturing):
    """A batch that carries metadata is never reclassified by capture state."""
    metadata = {"attention": SimpleNamespace(num_prefills=3, num_decodes=0)}
    _set_forward_context(
        monkeypatch,
        _make_ctx(
            attn_metadata=metadata,
            mode=CUDAGraphMode.NONE,
            afd_metadata=object(),
        ),
    )

    assert mod._metadata_free_graph_capture(metadata) is False


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
def test_afd_ffn_capture_without_metadata_is_decode(monkeypatch, capturing, mode):
    """GPUFFNModelRunner captures from its own context (NONE or FULL + afd_metadata)."""
    _set_forward_context(
        monkeypatch,
        _make_ctx(mode=mode, afd_metadata=object()),
    )

    assert mod._metadata_free_graph_capture(None) is True


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
def test_non_afd_capture_without_metadata_fails_closed(monkeypatch, capturing, mode):
    """Without afd_metadata a metadata-free capture must fail closed."""
    _set_forward_context(monkeypatch, _make_ctx(mode=mode))

    assert mod._metadata_free_graph_capture(None) is False


@pytest.mark.parametrize("mode", [None, CUDAGraphMode.FULL_AND_PIECEWISE])
def test_unexpected_runtime_mode_fails_closed(monkeypatch, capturing, mode):
    """Only explicit NONE/FULL runtime modes may treat metadata-free capture as decode."""
    _set_forward_context(
        monkeypatch,
        _make_ctx(mode=mode, afd_metadata=object()),
    )

    assert mod._metadata_free_graph_capture(None) is False


def test_piecewise_capture_without_metadata_is_not_decode(monkeypatch, capturing):
    """vLLM skips metadata for PIECEWISE, where the batch may be a prefill.

    Classifying it as decode would swap a loud _ensure_cuda_graph_safe_dispatch
    failure for a silently wrong kernel choice baked into the captured graph.
    This is the behaviour non-AFD piecewise deployments rely on.
    """
    _set_forward_context(
        monkeypatch,
        _make_ctx(mode=CUDAGraphMode.PIECEWISE, afd_metadata=object()),
    )

    assert mod._metadata_free_graph_capture(None) is False
    with pytest.raises(RuntimeError, match="not CUDA-graph safe"):
        mod._ensure_cuda_graph_safe_dispatch(False, None)


def test_no_forward_context_is_not_decode(monkeypatch, capturing):
    """Outside a forward context the capture cannot be attributed to a role."""

    def _raise():
        raise AssertionError("no forward context")

    monkeypatch.setattr("vllm.forward_context.get_forward_context", _raise)

    assert mod._metadata_free_graph_capture(None) is False


def test_not_capturing_is_not_decode(monkeypatch):
    """Replay and ordinary execution must keep using the real metadata."""
    _set_forward_context(
        monkeypatch,
        _make_ctx(mode=CUDAGraphMode.NONE, afd_metadata=object()),
    )
    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod.torch.cuda, "is_current_stream_capturing", lambda: False)

    assert mod._metadata_free_graph_capture(None) is False


def test_capture_probe_failure_is_not_decode(monkeypatch):
    """A driver that refuses the capture query must not force the GEMV path."""
    _set_forward_context(
        monkeypatch,
        _make_ctx(mode=CUDAGraphMode.NONE, afd_metadata=object()),
    )
    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: True)

    def _raise():
        raise RuntimeError("no cuda context")

    monkeypatch.setattr(mod.torch.cuda, "is_current_stream_capturing", _raise)

    assert mod._metadata_free_graph_capture(None) is False


def test_is_only_decode_fails_closed_without_metadata():
    """Baseline behaviour the capture check sits on top of."""
    assert mod._is_only_decode(None) is False


def _run_offline_w4a8_dispatch(monkeypatch, ctx):
    method = object.__new__(w4a8_mod.IluCompressedTensorsW4A8Int8MoEMethod)
    method._valid_extra_residual = lambda **kwargs: None
    recorded: list[bool] = []

    def _fake_apply_ep(**kwargs):
        recorded.append(kwargs["run_decode"])
        return "offline-ep-result"

    method._apply_ep = _fake_apply_ep
    layer = SimpleNamespace(expert_map=object())
    monkeypatch.setattr(w4a8_mod, "get_forward_context", lambda: ctx)
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: ctx)

    result = method.apply(layer, object(), object(), object(), None, None)
    assert result == "offline-ep-result"
    return recorded


def _run_online_ixinfer_w4a8_dispatch(monkeypatch, ctx):
    class _StopAfterDispatch(Exception):
        pass

    backend = object.__new__(ixinfer_w4a8_mod.IxInferW4A8Backend)
    backend.selection = SimpleNamespace(arch="ivcore11", layout="TN")
    backend.global_num_experts = 8
    backend.local_range = lambda _expert_map: (0, 8)
    recorded: list[bool] = []

    def _fake_token_index_ep(**kwargs):
        recorded.append(kwargs["graph_safe"])
        raise _StopAfterDispatch

    monkeypatch.setattr(ixinfer_w4a8_mod, "get_forward_context", lambda: ctx)
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: ctx)
    monkeypatch.setattr(
        ixinfer_w4a8_mod.ops, "moe_compute_token_index_ep", _fake_token_index_ep
    )

    x = torch.zeros((4, 128), dtype=torch.bfloat16)
    topk_weights = torch.ones((4, 2), dtype=torch.float32)
    topk_ids = torch.zeros((4, 2), dtype=torch.int32)
    with pytest.raises(_StopAfterDispatch):
        backend.run_standard(
            x,
            object(),
            topk_weights,
            topk_ids,
            expert_map=object(),
            workspace=None,
        )
    return recorded


@pytest.mark.parametrize(
    "entry_runner",
    [_run_offline_w4a8_dispatch, _run_online_ixinfer_w4a8_dispatch],
    ids=["offline_compressed_tensors_w4a8", "online_ixinfer_w4a8"],
)
def test_w4a8_offline_and_online_capture_dispatch_parity(
    monkeypatch, capturing, entry_runner
):
    """Offline and online W4A8 agree on AFD capture, normal decode, and rejections."""
    # 1. AFD FFN metadata-free capture with EP + dp_metadata enters decode path.
    afd_ctx = _make_ctx(
        attn_metadata=None,
        mode=CUDAGraphMode.NONE,
        afd_metadata=object(),
        dp_metadata=SimpleNamespace(all_ranks_decode_only=False),
    )
    assert entry_runner(monkeypatch, afd_ctx) == [True]

    # 2. Normal decode metadata without afd_metadata enters decode path.
    decode_ctx = _make_ctx(
        attn_metadata={"attention": SimpleNamespace(num_prefills=0, num_decodes=4)},
        mode=CUDAGraphMode.FULL,
    )
    assert entry_runner(monkeypatch, decode_ctx) == [True]

    # 3. Non-AFD metadata-free capture (missing afd_metadata) must fail loudly.
    non_afd_ctx = _make_ctx(attn_metadata=None, mode=CUDAGraphMode.NONE)
    with pytest.raises(RuntimeError, match="not CUDA-graph safe"):
        entry_runner(monkeypatch, non_afd_ctx)

    # 4. PIECEWISE metadata-free capture must fail loudly even with afd_metadata.
    pw_ctx = _make_ctx(
        attn_metadata=None,
        mode=CUDAGraphMode.PIECEWISE,
        afd_metadata=object(),
    )
    with pytest.raises(RuntimeError, match="not CUDA-graph safe"):
        entry_runner(monkeypatch, pw_ctx)

    # 5. Mixed/prefill metadata must fail loudly even with afd_metadata.
    mixed_ctx = _make_ctx(
        attn_metadata={"attention": SimpleNamespace(num_prefills=1, num_decodes=1)},
        mode=CUDAGraphMode.NONE,
        afd_metadata=object(),
    )
    with pytest.raises(RuntimeError, match="not CUDA-graph safe"):
        entry_runner(monkeypatch, mixed_ctx)
