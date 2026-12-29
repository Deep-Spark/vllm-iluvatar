# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the compact replay row bound and stream handoff."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_compact_replay import (
    replay_gemm_rows,
    run_shared_aux,
)


def _rows(sizes, **overrides):
    options = dict(
        exact_mode=3, xlayer_rs=False, w13_mode=None, w2_mode=0, decode_limit=768
    )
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
        {"exact_mode": 2},
        {"xlayer_rs": True},
        {"w13_mode": 1},
        {"w2_mode": 2},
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
            xlayer_rs=False,
            w13_mode=None,
            w2_mode=None,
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
