# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the compact replay row bound and stream handoff."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_compact_replay import (
    replay_collective_mode,
    replay_gemm_rows,
    run_shared_aux,
)


@pytest.mark.parametrize("mode", [None, "0", "1", "2", "3", "-1", "4", "bad"])
def test_collective_mode(monkeypatch, mode):
    from vllm_iluvatar.ilu_util import arch

    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    key = "DP8_REPLAY_EXACT_COLLECTIVE"
    if mode is None:
        monkeypatch.delenv(key, raising=False)
        assert replay_collective_mode() == 1
    elif mode in ("0", "1", "2", "3"):
        monkeypatch.setenv(key, mode)
        assert replay_collective_mode() == int(mode)
    else:
        monkeypatch.setenv(key, mode)
        with pytest.raises(ValueError, match=key):
            replay_collective_mode()


@pytest.mark.parametrize(
    ("spec", "tokens", "expected"),
    [
        ("legacy", 512, (5120,)),
        ("legacy", 1120, (2048, 3072)),
        ("auto", 1120, (2560, 2560)),
        ("5120", 1120, (5120,)),
        ("2304,2816", 1120, (2304, 2816)),
        ("2304,2816", 512, (5120,)),
    ],
)
def test_replay_rs_widths(monkeypatch, spec, tokens, expected):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_moe_backend

    monkeypatch.setattr(dp8_moe_backend, "dp8_getenv", lambda *_: spec)
    assert dp8_moe_backend.resolve_replay_rs_widths(tokens, 2) == expected


@pytest.mark.parametrize(
    "spec", ["2049,3071", "0,5120", "-32,5152", "2048", "1,,2", "bad"]
)
def test_invalid_replay_rs_widths(monkeypatch, spec):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_moe_backend

    monkeypatch.setattr(dp8_moe_backend, "dp8_getenv", lambda *_: spec)
    with pytest.raises(ValueError, match="DP8_REPLAY_RS_STRIPS"):
        dp8_moe_backend.resolve_replay_rs_widths(1120, 2)


def _rows(sizes, **overrides):
    options = dict(exact_mode=3, gemm_mode=None, decode_limit=768)
    options.update(overrides)
    return replay_gemm_rows(8 * 140 * 6, sizes, 6, **options)


def test_trim_bounds_all_routes_even_on_one_rank():
    sizes = [1, 140, 64, 1, 32, 12, 1, 64]
    # Model the padded packet as packed by each rank, with all valid routes
    # assigned to six experts on the same destination rank.
    ids = torch.full((8, 140, 6), -1)
    for rank, count in enumerate(sizes):
        ids[rank, :count] = torch.arange(6)
    layout = torch.bincount(ids[ids >= 0]).cumsum(0)
    assert _rows(sizes) == layout[-1].item() < ids.numel()


@pytest.mark.parametrize(
    "overrides",
    [
        {"exact_mode": 0},
        {"exact_mode": 1},
        {"exact_mode": 2},
        {"gemm_mode": 1},
        {"gemm_mode": 2},
    ],
)
def test_keep_full_views_for_other_gemm_or_collective_modes(overrides):
    assert _rows([140] + [1] * 7, **overrides) == 8 * 140 * 6


def test_no_padding_or_missing_sizes():
    assert _rows([140] * 8) == _rows(None) == 8 * 140 * 6


@pytest.mark.parametrize(("last", "expected"), [(15, 816), (16, 774)])
def test_keep_decode_dispatch_at_threshold(last, expected):
    assert (
        replay_gemm_rows(
            816,
            [17] + [16] * 6 + [last],
            6,
            decode_limit=768,
            exact_mode=3,
            gemm_mode=None,
        )
        == expected
    )


@pytest.mark.parametrize("prequant", [True, False])
def test_shared_stream_follows_pack_and_reuses_event(monkeypatch, prequant):
    trace = []
    compute = object()
    hidden = SimpleNamespace(device="cuda:3")
    quant, scale = (object(), object()) if prequant else (None, None)
    output = SimpleNamespace(record_stream=lambda s: trace.append(("use", s)))
    aux = SimpleNamespace(wait_stream=lambda s: trace.append(("wait", s)))
    ready = SimpleNamespace(record=lambda s: trace.append(("record", s)))
    new_stream = Mock(return_value=aux)
    new_event = Mock(return_value=ready)

    @contextmanager
    def stream(s):
        trace.append(("enter", s))
        yield
        trace.append(("exit", s))

    def shared(x, q, scale_in):
        assert x is hidden and q is quant and scale_in is scale
        trace.append(("shared", aux))
        return output

    monkeypatch.setattr(torch.cuda, "Stream", new_stream)
    monkeypatch.setattr(torch.cuda, "Event", new_event)
    monkeypatch.setattr(torch.cuda, "stream", stream)
    ctx = {}
    for _ in range(2):
        result, event = run_shared_aux(ctx, compute, shared, hidden, quant, scale)
        assert result is output and event is ready
    new_stream.assert_called_once_with(device=hidden.device)
    new_event.assert_called_once_with(enable_timing=False)
    assert (
        trace
        == [
            ("wait", compute),
            ("enter", aux),
            ("shared", aux),
            ("record", aux),
            ("exit", aux),
            ("use", compute),
        ]
        * 2
    )
