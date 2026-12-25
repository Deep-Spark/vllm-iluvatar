# SPDX-License-Identifier: Apache-2.0
"""Exercise real DSv4.1 PP rules, logical keys and strided CPU address plans."""

import json
import sys

import pytest

from scripts import check_dsv41_writeback as probe

P = probe.Side(1, 1, probe.P_SPLIT)
D = probe.Side(16, 1, (40,))
P4 = (5, 6, 5, 24)


@pytest.fixture
def hf():
    return dict(
        model_type="deepseek_v41",
        num_hidden_layers=40,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
        head_dim=512,
        index_head_dim=128,
    )


def test_plane_sizes_owner_and_forwarder_mapping(hf):
    summary = probe.analyze(hf, P, D)
    assert summary["push_producer_counts"] == [4]
    detail = summary["round_trip"]
    assert detail["distinct_pages"] == 15
    assert detail["distinct_bytes"] == 10 * 73728 + 5 * 67584
    assert detail["source_pages_compared"] == 15
    assert detail["target_pages_checked"] == 27
    routes = detail["p_layers"]
    expected = [
        (1, 2, 2),
        (2, 5, 2),
        (3, 8, 8),
        (4, 11, 8),
        (5, 14, 14),
        (6, 16, 14),
        (7, 19, 14),
        (7, 20, 20),
    ]
    assert len(routes) == 2 * len(expected)
    for i, (pp, layer, owner) in enumerate(expected):
        main, index = routes[2 * i : 2 * i + 2]
        assert (main["payload"], main["scale"]) == (65536, 8192)
        assert (index["payload"], index["scale"]) == (65536, 2048)
        assert main["tokens"] == (256 if owner == 20 else 512)
        assert index["tokens"] == main["tokens"] * 2
        for route, suffix in ((main, ""), (index, ".indexer.k_cache")):
            assert (
                route["canonical"]
                == f"language_model.model.layers.{owner}.attn{suffix}"
            )
            assert route["replica"] == (layer != owner)
            assert route["pp"] == pp and route["layer"] == layer
            assert detail["d_owner_pp"][route["canonical"]] == 0


@pytest.mark.parametrize(
    "p,d,rejected,retry",
    [
        (P, D, (), True),
        (probe.Side(2, 1, (40,)), probe.Side(1, 1, (40,)), (), True),
        (probe.Side(4, 1, P4), probe.Side(2, 1, (40,)), (), True),
        (probe.Side(1, 2, P4), probe.Side(8, 2, (40,)), ("P", "D"), True),
        (P, probe.Side(8, 2, (40,)), ("D",), True),
        (probe.Side(1, 2, P4), D, ("P",), True),
        (P, probe.Side(8, 1, (20, 20)), ("D",), True),
        (probe.Side(2, 2, P4), probe.Side(4, 1, (20, 20)), ("P", "D"), True),
    ],
)
def test_policy_is_not_a_synthetic_transfer_result(hf, p, d, rejected, retry):
    result = probe.analyze(hf, p, d)
    assert not result["push_rejections"]
    assert tuple(result["store_rejections"]) == rejected
    assert result["retry_topology_eligible"] == retry
    enabled = probe.analyze(hf, p, d, heterogeneous=True)
    assert not enabled["store_rejections"] and not enabled["push_rejections"]
    assert enabled["round_trip"] == result["round_trip"]
    check = result["round_trip"]
    assert check["distinct_bytes"] == 1075200
    assert check["source_pages_compared"] == 15 * d.tp
    assert check["target_pages_checked"] >= 15 * p.tp
    if len(d.layers) == 2:
        assert set(check["d_owner_pp"].values()) == {0, 1}


@pytest.mark.parametrize(
    "p,d,reason",
    [
        (P, probe.Side(2, 1, (5, 35)), "cannot cut"),
        (probe.Side(2, 2, P4), probe.Side(4, 3, (40,)), "non-divisible"),
    ],
)
def test_push_rejects_before_round_trip(hf, p, d, reason):
    report = probe.analyze(hf, p, d)
    assert reason in report["push_rejections"][0]
    assert report["round_trip"] is None
    assert not report["retry_topology_eligible"]


@pytest.mark.parametrize("plane", [0, 1])
@pytest.mark.parametrize("indexer", [True, False])
def test_corrupt_plane_is_detected(hf, plane, indexer):
    info = probe.model(hf)
    store = {}
    probe.transfer(probe.project(info, D, True), D, store, publish=True)
    key = next(k for k in store if (".indexer.k_cache" in k) == indexer)
    pieces = list(store[key])
    pieces[plane] = bytes([pieces[plane][0] ^ 1]) + pieces[plane][1:]
    store[key] = tuple(pieces)
    with pytest.raises(ValueError, match="payload, scale or padding"):
        probe.transfer(probe.project(info, P, False), P, store, publish=False)
    with pytest.raises(ValueError, match="different TP replicas"):
        probe.transfer(probe.project(info, D, True), D, store, publish=True)


def test_decode_stage_with_no_compressed_source(hf):
    # Layers 0 and 1 are pure SWA. No KV producer should notify this stage.
    result = probe.analyze(hf, P, probe.Side(1, 1, (2, 18, 20)))
    assert not result["push_rejections"]
    assert result["push_producer_counts"] == [0, 3, 1]
    assert set(result["round_trip"]["d_owner_pp"].values()) == {1, 2}
    assert "D" in result["store_rejections"]


def test_real_mtp_tail_and_empty_stage(hf):
    hf.update(num_nextn_predict_layers=3)
    hf["compress_ratios"].extend([0, 0, 0])
    result = probe.analyze(
        hf, probe.Side(2, 4, P4), probe.Side(1, 2, (2, 18, 20)), heterogeneous=True
    )
    assert not result["store_rejections"]
    assert result["push_producer_counts"][0] == 0
    assert result["round_trip"]["distinct_pages"] == 15
    hf["compress_ratios"][-1] = 1
    with pytest.raises(ValueError, match="unsupported"):
        probe.analyze(hf, P, D, heterogeneous=True)


def test_missing_and_short_pages(hf):
    info = probe.model(hf)
    store = {}
    probe.transfer(probe.project(info, D, True), D, store, publish=True)
    key, (payload, scale) = store.popitem()
    with pytest.raises(ValueError, match="missing or short"):
        probe.transfer(probe.project(info, P, False), P, store, publish=False)
    store[key] = (payload, scale[:-1])
    with pytest.raises(ValueError, match="missing or short"):
        probe.transfer(probe.project(info, P, False), P, store, publish=False)


def test_bad_shape_partition_and_invalid_parallel_sizes(hf):
    for name, value in (
        ("compress_ratios", [0] * 40),
        ("compress_ratios", [1] * 10),
        ("head_dim", 130),
        ("head_dim", 0),
        ("index_head_dim", 0),
        ("kv_source_layer_ids", []),
        ("index_source_layer_ids", [2, 8, 14]),
    ):
        with pytest.raises(ValueError, match="unsupported"):
            probe.analyze(dict(hf, **{name: value}), P, D)
    for bad_cfg, match in (
        ({"model_type": "deepseek_v41", "text_config": None}, "text_config"),
        ({"model_type": "deepseek_v41", "num_hidden_layers": 40}, "missing required"),
        (
            {
                "model_type": "deepseek_v41",
                "text_config": {"num_hidden_layers": 40},
            },
            "missing required",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            probe.analyze(bad_cfg, P, D)
    for bad in (
        probe.Side(1, 1, (40, 0)),
        probe.Side(1, 1, (10, 29)),
        probe.Side(1, 0, P4),
        probe.Side(0, 1, P4),
    ):
        with pytest.raises(ValueError, match="invalid DP"):
            probe.analyze(hf, bad, D)


def test_dynamic_geometry_resolved_via_capability():
    """#109326: non-40-layer DSv4.1 geometry resolves dynamically via capability."""
    alt_hf = dict(
        model_type="deepseek_v41",
        num_hidden_layers=24,
        kv_source_layer_ids=[2, 10],
        index_source_layer_ids=[2, 10, 18],
        compress_ratios=[0, 0] + [2] * 8 + [1] * 14,
        head_dim=512,
        index_head_dim=128,
    )
    summary = probe.analyze(
        alt_hf,
        probe.Side(1, 1, (2, 8, 14)),
        probe.Side(1, 1, (24,)),
    )
    assert not summary["push_rejections"]
    assert not summary["store_rejections"]
    assert summary["push_producer_counts"] == [2]
    assert summary["round_trip"]["distinct_pages"] > 0


def test_cli_reports_gate_even_for_valid_replica_geometry(
    hf, tmp_path, monkeypatch, capsys
):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"model_type": hf.pop("model_type"), "text_config": hf}))
    for tp, expected in (("1", 0), ("2", 2)):
        monkeypatch.setattr(sys, "argv", ["check", "--config", str(path), "--d-tp", tp])
        assert probe.main() == expected
        report = json.loads(capsys.readouterr().out)
        assert bool(report["store_rejections"]) == (tp == "2")
        assert report["round_trip"]["distinct_pages"] == 15
