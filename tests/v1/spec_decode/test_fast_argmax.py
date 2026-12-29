# SPDX-License-Identifier: Apache-2.0
"""Correctness, NaN, tie-breaking, and 64-bit addressing tests for fast_argmax."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_iluvatar.ilu_util import arch
from vllm_iluvatar.v1.worker.gpu.spec_decode import fast_argmax
from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive import speculator
from vllm_iluvatar.v1.worker.gpu.spec_decode.fast_argmax import (
    _MAX_VOCAB_SIZE,
    _MIN_VOCAB_SIZE,
    can_use_fast_vocab_argmax,
    fast_vocab_argmax,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("vocab", [32768, 32769, 129280, 154880, 154883])
def test_fast_vocab_argmax_random_and_ties(dtype: torch.dtype, vocab: int) -> None:
    device = torch.device("cuda")
    x = torch.randn((8, vocab), dtype=dtype, device=device)
    assert torch.equal(fast_vocab_argmax(x), x.argmax(dim=-1))

    # Cross-block ties (2048 & 4096 boundaries) and signed-zero ties (smallest index wins).
    ties = torch.full((6, vocab), -10.0, dtype=dtype, device=device)
    ties[0, 4095] = 5.0
    ties[0, 4096] = 5.0
    ties[1, 0] = 5.0
    ties[1, vocab - 1] = 5.0
    ties[2, 2048] = 5.0
    ties[2, 4096] = 5.0
    ties[3, :] = -0.0
    ties[3, vocab - 1] = 0.0
    ties[4, :] = float("-inf")
    ties[5, :] = 0.0
    ties[5, 5] = -0.0
    assert torch.equal(fast_vocab_argmax(ties), ties.argmax(dim=-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fast_vocab_argmax_nan_and_tail_in_bounds(dtype: torch.dtype) -> None:
    device = torch.device("cuda")
    vocab = 154880
    x = torch.zeros((6, vocab), dtype=dtype, device=device)
    x[0, 100] = float("nan")
    x[1, 4096] = float("nan")
    x[1, 10] = float("inf")
    x[2, vocab - 1] = float("nan")
    x[2, 0] = -100.0
    x[3, :] = float("nan")
    x[4, :] = float("inf")
    x[4, vocab - 1] = -float("nan")
    x[5, :] = float("-inf")
    x[5, vocab - 1] = float("nan")
    got = fast_vocab_argmax(x)
    ref = x.argmax(dim=-1)
    assert torch.equal(got, ref)
    assert bool((got >= 0).all() and (got < vocab).all())

    # Unaligned non-contiguous slice (2-byte/4-byte offset, stride != vocab).
    raw = torch.randn((4, 40000), dtype=dtype, device=device)
    sl = raw[:, 1 : 1 + 32769]
    assert torch.equal(fast_vocab_argmax(sl), sl.argmax(dim=-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fast_vocab_argmax_int64_row_offset() -> None:
    """Rows crossing 2^31 element offset must not wrap int32 or read OOB."""
    device = torch.device("cuda")
    vocab = 154880
    bsz = 14000  # 13866 * 154880 > 2^31 - 1
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < bsz * vocab * 2 + (1 << 30):
        pytest.skip("Insufficient GPU memory for >2^31 element offset test")
    x = torch.zeros((bsz, vocab), dtype=torch.bfloat16, device=device)
    x[13865, 12345] = 10.0
    x[13866, 54321] = 10.0
    x[13999, 99999] = 10.0
    got = fast_vocab_argmax(x)
    assert int(got[13865]) == 12345
    assert int(got[13866]) == 54321
    assert int(got[13999]) == 99999
    assert bool((got < vocab).all())


def _draft(cls=None):
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

    spec_cls = MTPSpeculator if cls is None else cls
    draft = spec_cls.__new__(spec_cls)
    draft.prefill_cudagraph_manager = None
    draft.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1)
    )
    draft.device = torch.device("cuda")
    draft.vocab_size = 154880
    draft.draft_logits = None
    draft.use_local_argmax_reduction = False
    draft.model = SimpleNamespace(compute_logits=lambda x: x)
    draft._maybe_predict_acceptance = Mock()
    return draft


@pytest.mark.parametrize(
    "mode",
    ["greedy", "disabled", "ivcore11", "probabilistic", "local", "eager", "eagle3"],
)
def test_draft_argmax_warmup_policy(monkeypatch, mode):
    from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator

    monkeypatch.setenv("VLLM_ILU_FAST_ARGMAX", "0" if mode == "disabled" else "1")
    monkeypatch.setattr(
        arch, "cuda_arch", lambda: "ivcore11" if mode == "ivcore11" else "ivcore30"
    )
    draft = _draft(EagleSpeculator if mode == "eagle3" else None)
    if mode == "probabilistic":
        draft.draft_logits = torch.empty(1)
    if mode == "local":
        draft.use_local_argmax_reduction = True
    if mode == "eager":
        draft.prefill_cudagraph_manager = SimpleNamespace(
            cudagraph_mode=speculator.CUDAGraphMode.NONE
        )

    events = []
    monkeypatch.setattr(
        fast_argmax,
        "warmup_fast_vocab_argmax",
        lambda device, size: events.append((device, size)),
    )
    speculator.make_capture_eager(lambda _: events.append("capture"))(draft)
    expected = [(draft.device, draft.vocab_size)] if mode == "greedy" else []
    if mode != "eager":
        expected.append("capture")
    assert events == expected
    if mode not in ("greedy", "eager"):
        upstream = Mock()
        args = (draft, None, None, None, None, None, None, draft.draft_logits)
        assert speculator.make_sample_draft(upstream)(*args) is upstream.return_value
        upstream.assert_called_once_with(*args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fast_vocab_argmax_cuda_graph_capture_and_replay(monkeypatch) -> None:
    """Start cold and require both launches during capture, not just warmup."""
    if not arch.is_ivcore30():
        pytest.skip("Fast draft sampling requires ivcore30")
    monkeypatch.setenv("VLLM_ILU_FAST_ARGMAX", "1")
    monkeypatch.setattr(fast_argmax, "_WARMED_KEYS", set())
    upstream = Mock()
    sample = speculator.make_sample_draft(upstream)

    def capture(draft):
        launches = []
        for kernel in (
            fast_argmax._vocab_argmax_stage1_kernel,
            fast_argmax._vocab_argmax_stage2_kernel,
        ):
            spy = Mock(wraps=kernel.run)
            monkeypatch.setattr(kernel, "run", spy)
            launches.append(spy)
        for bsz in (1, 8, 40):
            inp = torch.randn(
                (bsz, draft.vocab_size), dtype=torch.bfloat16, device=draft.device
            )
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = sample(draft, inp, None, None, None, None, None, None)
            for launch in launches:
                launch.assert_called_once()
                launch.reset_mock()
            g.replay()
            assert torch.equal(out, inp.argmax(dim=-1))
            inp.normal_()
            g.replay()
            assert torch.equal(out, inp.argmax(dim=-1))

    monkeypatch.setenv("VLLM_ILU_TP1_FULL_DRAFT_GRAPH", "1")
    speculator.make_capture_eager(speculator.make_capture(capture))(_draft())
    upstream.assert_not_called()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_can_use_fast_vocab_argmax_bounds() -> None:
    buf = torch.empty((1, _MAX_VOCAB_SIZE + 1), dtype=torch.bfloat16, device="cuda")
    assert not can_use_fast_vocab_argmax(buf[:, : _MIN_VOCAB_SIZE - 1])
    assert can_use_fast_vocab_argmax(buf[:, :_MIN_VOCAB_SIZE])
    assert can_use_fast_vocab_argmax(buf[:, :_MAX_VOCAB_SIZE])
    assert not can_use_fast_vocab_argmax(buf)
