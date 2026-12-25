# SPDX-License-Identifier: Apache-2.0
"""Heterogeneous P->D push edges and ACK coordinates from real source layers."""

from __future__ import annotations

import pytest

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.dsv41 import (
    Dsv41Layout,
    effective_pp_producer_stages,
    effective_pp_producers,
    evaluate_pre_quorum,
    expected_producer_coordinates,
    pp_leader_for_remote_stage,
    producer_tp_ranks_for_consumer,
    reconcile_seen_producer_coords,
    source_layer_pp_targets,
    tp_leader_for_remote,
    tp_sizes_compatible,
)

P_SPLIT = "2,3,3,3,3,2,3,21"


def _layout() -> Dsv41Layout:
    return Dsv41Layout(
        num_hidden_layers=40,
        kv_source_layers=(2, 8, 14, 20),
        index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
        compress_ratios=tuple([0, 0] + [2] * 18 + [1] * 20),
        swa_bounded_replay=True,
        producer_layer_end=20,
    )


def test_source_layer_stages_skip_forwarders_and_empty_decode_stage():
    layout = _layout()
    assert effective_pp_producer_stages(0, "2,38", P_SPLIT, dsv41_layout=layout) == ()
    assert (
        expected_producer_coordinates(
            0,
            "2,38",
            P_SPLIT,
            dsv41_layout=layout,
        )
        == ()
    )
    assert effective_pp_producer_stages(1, "2,38", P_SPLIT, dsv41_layout=layout) == (
        1,
        3,
        5,
        7,
    )
    assert effective_pp_producers(1, "2,38", P_SPLIT, dsv41_layout=layout) == 4

    # (20,20) and (8,6,6,20) counts match the offline topology evidence.
    assert [
        effective_pp_producer_stages(rank, "20,20", P_SPLIT, dsv41_layout=layout)
        for rank in range(2)
    ] == [(1, 3, 5), (7,)]
    assert [
        effective_pp_producers(rank, "8,6,6,20", P_SPLIT, dsv41_layout=layout)
        for rank in range(4)
    ] == [1, 1, 1, 1]
    assert [
        effective_pp_producers(rank, "2,6,12,20", P_SPLIT, dsv41_layout=layout)
        for rank in range(4)
    ] == [0, 1, 2, 1]


def test_producer_tp_ranks_follow_handshake_target_mapping():
    assert [producer_tp_ranks_for_consumer(r, 4, 2) for r in range(4)] == [
        (0,),
        (0,),
        (1,),
        (1,),
    ]
    assert [producer_tp_ranks_for_consumer(r, 2, 4) for r in range(2)] == [
        (0, 1),
        (2, 3),
    ]
    assert producer_tp_ranks_for_consumer(1, 2, 2) == (1,)

    with pytest.raises(ValueError, match="divide one another"):
        producer_tp_ranks_for_consumer(0, 2, 3)
    with pytest.raises(ValueError, match="divide one another"):
        producer_tp_ranks_for_consumer(0, 3, 2)
    with pytest.raises(ValueError, match="Invalid tensor parallel slice"):
        producer_tp_ranks_for_consumer(2, 2, 1)


def test_expected_coordinates_cover_each_producer_tp_slice_once():
    layout = _layout()
    d0 = expected_producer_coordinates(
        1,
        "2,38",
        P_SPLIT,
        consumer_tp_rank=0,
        consumer_tp_size=2,
        producer_tp_size=4,
        dsv41_layout=layout,
    )
    d1 = expected_producer_coordinates(
        1,
        "2,38",
        P_SPLIT,
        consumer_tp_rank=1,
        consumer_tp_size=2,
        producer_tp_size=4,
        dsv41_layout=layout,
    )
    assert len(d0) == len(set(d0)) == 8
    assert len(d1) == len(set(d1)) == 8
    assert {tp for _, tp in d0} == {0, 1}
    assert {tp for _, tp in d1} == {2, 3}

    # D TP > P TP: each D slice gets exactly one P TP rank per source stage.
    per_rank = {
        rank: expected_producer_coordinates(
            1,
            "2,38",
            P_SPLIT,
            consumer_tp_rank=rank,
            consumer_tp_size=4,
            producer_tp_size=2,
            dsv41_layout=layout,
        )
        for rank in range(4)
    }
    assert per_rank[0] == ((1, 0), (3, 0), (5, 0), (7, 0))
    assert per_rank[1] == per_rank[0]
    assert per_rank[2] == ((1, 1), (3, 1), (5, 1), (7, 1))
    assert per_rank[3] == per_rank[2]
    all_coords = [coord for coords in per_rank.values() for coord in coords]
    assert len(all_coords) == 16
    assert set(all_coords) == {(pp, tp) for pp in (1, 3, 5, 7) for tp in (0, 1)}
    assert all(len(coords) == len(set(coords)) for coords in per_rank.values())
    assert all(0 <= tp < 2 for _, tp in all_coords)


def test_expected_coordinates_reject_non_divisible_tp_even_for_empty_stage():
    layout = _layout()
    with pytest.raises(ValueError, match="divide one another"):
        expected_producer_coordinates(
            0,
            "2,38",
            P_SPLIT,
            consumer_tp_size=3,
            producer_tp_size=2,
            dsv41_layout=layout,
        )


def test_source_layer_handshake_targets_trim_raw_range_overlap():
    layout = _layout()
    # Local [5,15) owns sources 8 and 14; remote stage 0 [0,8) owns none of
    # them, though raw ranges [5,8) overlap.
    assert source_layer_pp_targets(5, 15, "8,32", dsv41_layout=layout) == (1,)
    # Source-free local stage and source-free remote stage share no edge.
    assert source_layer_pp_targets(0, 2, P_SPLIT, dsv41_layout=layout) == ()
    assert source_layer_pp_targets(5, 8, P_SPLIT, dsv41_layout=layout) == ()
    # Single remote PP stage still accepts source-bearing local stages only.
    assert source_layer_pp_targets(0, 2, "40", dsv41_layout=layout) == ()
    assert source_layer_pp_targets(2, 5, "40", dsv41_layout=layout) == (0,)
    # kv_layer_end clips transferable source layers.
    assert (
        source_layer_pp_targets(20, 40, "2,38", dsv41_layout=layout, kv_layer_end=20)
        == ()
    )
    assert source_layer_pp_targets(20, 40, "2,38", dsv41_layout=layout) == (1,)
    # Legacy layout without source layers keeps the old raw overlap decision.
    assert source_layer_pp_targets(5, 15, "8,32") is None
    # Truncated remote_pp_split with kv_layer_end=None must not fabricate end-stage
    # coverage beyond remote_pp_split; matches effective_pp_producer_stages.
    full_layout = Dsv41Layout(
        num_hidden_layers=40,
        kv_source_layers=(2, 8, 14, 20),
        index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
        compress_ratios=tuple([0, 0] + [2] * 18 + [1] * 20),
        swa_bounded_replay=True,
        producer_layer_end=None,
    )
    assert full_layout.kv_layer_end is None
    assert source_layer_pp_targets(20, 40, "2,18", dsv41_layout=full_layout) == ()
    assert (
        effective_pp_producer_stages(1, "20,20", "2,18", dsv41_layout=full_layout) == ()
    )
    assert source_layer_pp_targets(8, 25, "2,18", dsv41_layout=full_layout) == (1,)


def test_tp_leader_rejects_non_divisible_and_elects_leader_per_slice():
    assert tp_leader_for_remote(0, 4, 2) is True
    assert tp_leader_for_remote(1, 4, 2) is False
    assert tp_leader_for_remote(2, 4, 2) is True
    assert tp_leader_for_remote(1, 2, 4) is True
    with pytest.raises(ValueError, match="divide one another"):
        tp_leader_for_remote(0, 3, 2)
    with pytest.raises(ValueError):
        tp_leader_for_remote(0, 2, 3)
    assert tp_sizes_compatible(4, 2) is True
    assert tp_sizes_compatible(2, 4) is True
    assert tp_sizes_compatible(2, 2) is True
    assert tp_sizes_compatible(3, 2) is False
    assert tp_sizes_compatible(0, 2) is False


def test_pre_metadata_coords_are_pruned_against_exact_surface():
    expected = ((1, 0), (3, 0), (5, 0), (7, 0))
    valid, missing = reconcile_seen_producer_coords({(1, 0), (2, 0), (5, 0)}, expected)
    assert valid == frozenset({(1, 0), (5, 0)})
    assert missing == frozenset({(3, 0), (7, 0)})
    valid, missing = reconcile_seen_producer_coords(expected, expected)
    assert valid == frozenset(expected)
    assert not missing
    valid, missing = reconcile_seen_producer_coords((), expected)
    assert not valid
    assert missing == frozenset(expected)


def test_pre_quorum_prefers_exact_coords_and_falls_back_to_anonymous_count():
    expected = ((1, 0), (3, 0))
    matched, valid, missing, dropped = evaluate_pre_quorum(
        {(1, 0), (2, 0)}, 99, expected
    )
    assert matched is False
    assert valid == frozenset({(1, 0)})
    assert missing == frozenset({(3, 0)})
    assert dropped == 1
    matched, valid, missing, dropped = evaluate_pre_quorum(expected, 0, expected)
    assert matched is True and valid == frozenset(expected)
    assert not missing and dropped == 0
    # No coordinates recorded: legacy anonymous count must reach expected size.
    matched, valid, missing, dropped = evaluate_pre_quorum((), 1, expected)
    assert matched is False and not valid and missing == frozenset(expected)
    matched, valid, missing, dropped = evaluate_pre_quorum((), 2, expected)
    assert matched is True and not valid and not missing
    # Empty source slice completes regardless of evidence.
    assert evaluate_pre_quorum((), 0, ()) == (
        True,
        frozenset(),
        frozenset(),
        0,
    )


def test_pp_leader_uses_source_edges_and_preserves_legacy_range_leader():
    layout = _layout()
    # D split [0,8),[8,40); P stage 1 [5,15) owns sources 8,14, all in D stage 1.
    assert (
        pp_leader_for_remote_stage("8,32", 0, "5,10,25", 1, dsv41_layout=layout)
        is False
    )
    assert (
        pp_leader_for_remote_stage("8,32", 1, "5,10,25", 1, dsv41_layout=layout) is True
    )
    # Legacy layout keeps raw-range overlap: D stage 0 [0,8) overlaps [5,15).
    assert pp_leader_for_remote_stage("8,32", 0, "5,10,25", 1) is True
    assert pp_leader_for_remote_stage("8,32", 1, "5,10,25", 1) is False


def _split_bounds(split: str) -> list[tuple[int, int]]:
    bounds = []
    cursor = 0
    for part in split.split(","):
        end = cursor + int(part)
        bounds.append((cursor, end))
        cursor = end
    return bounds


@pytest.mark.parametrize(
    "p_split",
    [P_SPLIT, "40", "20,20", "5,10,25", "3,3,3,3,2,2,2,22"],
)
@pytest.mark.parametrize(
    "d_split",
    ["40", "20,20", "2,38", "8,6,6,20", "2,6,12,20", "8,32", "1,39"],
)
@pytest.mark.parametrize(
    "p_tp,d_tp",
    [(1, 1), (2, 1), (1, 2), (4, 2), (2, 4), (4, 4)],
)
def test_expected_coordinates_cover_sources_once_without_oob(
    p_split, d_split, p_tp, d_tp
):
    layout = _layout()
    p_bounds = _split_bounds(p_split)
    d_bounds = _split_bounds(d_split)
    kv_end = layout.kv_layer_end
    tp_per_consumer = p_tp // d_tp if p_tp >= d_tp else 1
    for d_rank, (d_start, d_end) in enumerate(d_bounds):
        eff_d_end = min(d_end, kv_end)
        d_sources = [s for s in layout.kv_source_layers if d_start <= s < eff_d_end]
        expected_pp = set()
        for source in d_sources:
            for p_rank, (p_start, p_end) in enumerate(p_bounds):
                eff_p_end = min(p_end, kv_end)
                if p_start <= source < eff_p_end:
                    expected_pp.add(p_rank)
        for d_tp_rank in range(d_tp):
            coords = expected_producer_coordinates(
                d_rank,
                d_split,
                p_split,
                consumer_tp_rank=d_tp_rank,
                consumer_tp_size=d_tp,
                producer_tp_size=p_tp,
                dsv41_layout=layout,
            )
            assert len(coords) == len(set(coords))
            pp_ranks = {pp for pp, _ in coords}
            assert pp_ranks == expected_pp
            assert pp_ranks == set(
                effective_pp_producer_stages(
                    d_rank, d_split, p_split, dsv41_layout=layout
                )
            )
            if not expected_pp:
                assert coords == ()
                continue
            if p_tp >= d_tp:
                expected_tp = set(
                    range(
                        d_tp_rank * tp_per_consumer,
                        (d_tp_rank + 1) * tp_per_consumer,
                    )
                )
            else:
                expected_tp = {d_tp_rank // (d_tp // p_tp)}
            assert {tp for _, tp in coords} == expected_tp
            assert len(coords) == len(pp_ranks) * tp_per_consumer
            assert all(0 <= tp < p_tp for _, tp in coords)


def test_legacy_layout_without_source_layers_keeps_range_overlap_path():
    assert effective_pp_producer_stages(0, "2,38", P_SPLIT) == (0,)
    assert effective_pp_producer_stages(1, "2,38", P_SPLIT) == tuple(range(1, 8))
    coords = expected_producer_coordinates(
        1,
        "2,38",
        P_SPLIT,
        consumer_tp_rank=1,
        consumer_tp_size=2,
        producer_tp_size=2,
    )
    assert coords == tuple((pp, 1) for pp in range(1, 8))


def test_looped_pp_quorum_and_leader_use_exact_virtual_layers():
    # Stage 0 has a gap. Inferring a contiguous range would add a false edge.
    producer = "v1:0-2,6-8;2-6"
    consumer = "v1:2-4;0-2,4-8"
    assert effective_pp_producer_stages(0, consumer, producer) == (1,)
    assert effective_pp_producer_stages(1, consumer, producer) == (0, 1)
    assert effective_pp_producers(0, consumer, producer) == 1
    assert expected_producer_coordinates(0, consumer, producer) == ((1, 0),)
    assert not pp_leader_for_remote_stage(consumer, 0, producer, 0)
    assert pp_leader_for_remote_stage(consumer, 1, producer, 0)
    assert pp_leader_for_remote_stage(consumer, 0, producer, 1)
    assert not pp_leader_for_remote_stage(consumer, 1, producer, 1)


def test_logical_kv_capability_registry_lock_and_pre_resolve_override(monkeypatch):
    """#109309: RLock protects _PROVIDERS and preserves pre-resolve overrides/unregisters."""
    import threading

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1 import (
        logical_kv_capability as cap_mod,
    )

    saved_providers = dict(cap_mod._PROVIDERS)
    saved_loaded = cap_mod._BUILTINS_LOADED
    saved_loading = cap_mod._BUILTINS_LOADING
    try:
        # 1. Pre-resolve override of built-in "deepseek_v41" must survive first resolve().
        cap_mod._PROVIDERS.clear()
        cap_mod._BUILTINS_LOADED = False
        cap_mod._BUILTINS_LOADING = False
        custom_cap = cap_mod.LogicalKvCapability(model_family="custom", layout="L")
        cap_mod.register_logical_kv_capability_provider(
            "deepseek_v41", lambda _cfg: custom_cap
        )
        assert cap_mod.resolve_logical_kv_capability(object()) is custom_cap

        # 2. Pre-resolve unregister of "deepseek_v41" must not be re-added by resolve().
        cap_mod._PROVIDERS.clear()
        cap_mod._BUILTINS_LOADED = False
        cap_mod._BUILTINS_LOADING = False
        cap_mod.unregister_logical_kv_capability_provider("deepseek_v41")
        assert "deepseek_v41" not in cap_mod._PROVIDERS
        assert cap_mod.resolve_logical_kv_capability(object()) is None

        # 3. Concurrent register/unregister/resolve must not raise RuntimeError.
        errors: list[BaseException] = []
        stop = threading.Event()

        def _mutator() -> None:
            try:
                i = 0
                while not stop.is_set():
                    name = f"tmp_{i % 5}"
                    cap_mod.register_logical_kv_capability_provider(
                        name, lambda _cfg: None
                    )
                    cap_mod.unregister_logical_kv_capability_provider(name)
                    i += 1
            except BaseException as exc:
                errors.append(exc)

        def _reader() -> None:
            try:
                for _ in range(200):
                    cap_mod.resolve_logical_kv_capability(object())
            except BaseException as exc:
                errors.append(exc)

        mut = threading.Thread(target=_mutator)
        readers = [threading.Thread(target=_reader) for _ in range(3)]
        mut.start()
        for t in readers:
            t.start()
        for t in readers:
            t.join(timeout=5.0)
            assert not t.is_alive()
        stop.set()
        mut.join(timeout=5.0)
        assert not mut.is_alive()
        assert not errors
    finally:
        with cap_mod._BUILTINS_LOCK:
            cap_mod._PROVIDERS.clear()
            cap_mod._PROVIDERS.update(saved_providers)
            cap_mod._BUILTINS_LOADED = saved_loaded
            cap_mod._BUILTINS_LOADING = saved_loading
