# SPDX-License-Identifier: Apache-2.0
"""Tests for GLM-5.4 Looped-PP + MTP PD adaptation in IluNixlPushConnector."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.dsv41 import (
    effective_pp_producers,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.pp_topology import (
    PPTopologySpec,
    is_mtp_layer_name,
    parse_pp_stage_layer_sets,
    pp_num_stages,
    pp_total_layers,
    resolve_pp_split,
    resolve_pp_topology,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.semantic_pairing import (
    pp_layer_range,
    region_ids_for_layer_set,
    region_ids_for_mtp_layers,
    select_pp_regions_and_pairings,
    target_pp_ranks,
    transfer_identity,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
    SemanticTransferRegion,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.handshake import (
    HandshakeMixin,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
    compute_ilu_push_compatibility_hash,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
    IluNixlPushConnectorWorkerMixin,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration import (
    RegistrationMixin,
)
from vllm_iluvatar.models.glm_loop.config import (
    GlmLoopConfig,
    GlmLoopTextConfig,
    register_configs,
)


def _glm54_indexer_types() -> list[str]:
    types = ["full", "full", "full", "shared", "shared", "shared"]
    for p in range(6, 78):
        types.append("full" if (p - 6) % 4 == 0 else "shared")
    return types


def _glm54_mock_vllm_config(
    *,
    pp_size: int = 1,
    enforce_eager: bool = True,
    num_spec_tokens: int = 0,
    cache_dtype: str = "fp8",
) -> SimpleNamespace:
    register_configs()
    text_cfg = GlmLoopTextConfig(
        num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_coda_layers=24,
        loop_cycles=2,
        indexer_types=_glm54_indexer_types(),
    )
    hf_cfg = GlmLoopConfig(
        text_config=text_cfg,
        quantization_config={"quant_method": "fp8"},
    )
    spec_cfg = (
        SimpleNamespace(method="mtp", num_speculative_tokens=num_spec_tokens)
        if num_spec_tokens > 0
        else None
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model="/data/GLM-5.4-FP8",
            dtype="bfloat16",
            hf_config=hf_cfg,
            hf_text_config=text_cfg,
            enforce_eager=enforce_eager,
            quantization="fp8",
            multimodal_config=SimpleNamespace(is_language_model_only=lambda: True),
            get_total_num_kv_heads=lambda: 1,
            get_head_size=lambda: 576,
            get_total_num_hidden_layers=lambda: 106,
        ),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp_size,
            tensor_parallel_size=1,
            data_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        speculative_config=spec_cfg,
        quant_config=None,
    )


def test_pp_topology_wire_and_model_resolution(monkeypatch):
    # Legacy standard model stays comma-separated counts.
    legacy = PPTopologySpec(
        pp_size=2,
        stage_layer_sets=(frozenset(range(0, 21)), frozenset(range(21, 43))),
        effective_num_layers=43,
        physical_num_layers=43,
    )
    assert legacy.is_standard_contiguous()
    assert legacy.to_wire_string() == "21,22"
    assert parse_pp_stage_layer_sets("21,22") == (
        frozenset(range(0, 21)),
        frozenset(range(21, 43)),
    )

    # GLM-5.4 P=PP16 resolves explicit v1: virtual-layer ranges even when
    # VLLM_PP_LAYER_PARTITION gives 16 physical layer counts.
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "8,6,6,6,4,4,4,4,4,4,4,5,5,5,5,4")
    p_cfg = _glm54_mock_vllm_config(pp_size=16)
    p_topo = resolve_pp_topology(p_cfg)
    assert p_topo is not None
    assert p_topo.physical_num_layers == 78
    assert p_topo.effective_num_layers == 106
    p_wire = resolve_pp_split(p_cfg)
    assert p_wire.startswith("v1:")
    assert pp_num_stages(p_wire) == 16
    assert pp_total_layers(p_wire) == 106
    parsed = parse_pp_stage_layer_sets(p_wire)
    # Loop stage rank 4 owns Cycle 0 [26,30) and Cycle 1 [54,58).
    assert parsed[4] == frozenset(range(26, 30)) | frozenset(range(54, 58))
    # Final Coda rank 15 owns [102,106).
    assert parsed[15] == frozenset(range(102, 106))

    # Decode PP1 emits all 106 virtual layers.
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    d_cfg = _glm54_mock_vllm_config(pp_size=1, enforce_eager=False, num_spec_tokens=5)
    d_wire = resolve_pp_split(d_cfg)
    assert d_wire == "v1:0-106"
    assert pp_total_layers(d_wire) == 106


def _build_engine_kv_layout(
    stage_layers: frozenset[int], *, include_mtp: bool
) -> tuple[
    dict[str, list[int]],
    list[np.ndarray],
    list[SemanticTransferRegion],
]:
    layer_region_ids: dict[str, list[int]] = {}
    regions: list[SemanticTransferRegion] = []
    mla_ids: list[int] = []
    idx_ids: list[int] = []
    rid = 0

    def _add_layer(
        name: str, layer_idx: int, gid: int, bucket: list[int], *, is_mtp: bool = False
    ) -> None:
        nonlocal rid
        layer_region_ids[name] = [rid]
        ident = transfer_identity(name, is_mtp=is_mtp)
        regions.append(
            SemanticTransferRegion(
                region_id=rid,
                block_len=64,
                shared_by=[name],
                layer_indices=[layer_idx],
                group_ids=[gid],
                cache_kinds=[ident.split(":", 1)[1]],
                identities=[ident],
            )
        )
        bucket.append(rid)
        rid += 1

    for layer_idx in sorted(stage_layers):
        _add_layer(f"model.layers.{layer_idx}.self_attn.attn", layer_idx, 0, mla_ids)
        _add_layer(
            f"model.layers.{layer_idx}.self_attn.indexer.k_cache", layer_idx, 1, idx_ids
        )

    if include_mtp:
        _add_layer(
            "model.layers.78.mtp_block.self_attn.attn", 78, 0, mla_ids, is_mtp=True
        )
        _add_layer(
            "model.layers.78.mtp_block.self_attn.indexer.k_cache",
            78,
            1,
            idx_ids,
            is_mtp=True,
        )

    return (
        layer_region_ids,
        [np.asarray(mla_ids, dtype=np.int64), np.asarray(idx_ids, dtype=np.int64)],
        regions,
    )


def test_looped_pp16_p_to_dp1_and_pp2_pairing_and_leader(monkeypatch):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "8,6,6,6,4,4,4,4,4,4,4,5,5,5,5,4")
    p_wire = resolve_pp_split(_glm54_mock_vllm_config(pp_size=16))
    p_sets = parse_pp_stage_layer_sets(p_wire)

    # Case 1: P (PP=16) <-> D (PP=1, MTP=5)
    d_pp1_wire = "v1:0-106"
    d_lrid, d_gids, d_regs = _build_engine_kv_layout(
        frozenset(range(0, 106)), include_mtp=True
    )

    assert effective_pp_producers(0, d_pp1_wire, p_wire) == 16
    assert effective_pp_producers(0, "106", p_wire) == 16

    # Loop rank 4 overlaps D rank 0 with non-contiguous {26..29, 54..57}.
    p4_lrid, p4_gids, p4_regs = _build_engine_kv_layout(p_sets[4], include_mtp=False)
    assert target_pp_ranks(p_wire, 4, d_pp1_wire, p4_lrid) == [0]
    (
        _,
        _,
        sel_l4,
        sel_r4,
        pairings4,
        empty4,
    ) = select_pp_regions_and_pairings(
        local_pp_split=p_wire,
        local_pp_rank=4,
        local_layer_region_ids=p4_lrid,
        local_region_ids_by_group=p4_gids,
        remote_pp_split=d_pp1_wire,
        remote_pp_rank=0,
        remote_layer_region_ids=d_lrid,
        remote_region_ids_by_group=d_gids,
        is_hma_required=True,
        local_transfer_regions=p4_regs,
        remote_transfer_regions=d_regs,
        include_final_stage_extra_layers=False,
    )
    assert not empty4
    assert len(sel_l4) == 16  # 8 virtual layers * 2 groups (MLA + Indexer)
    assert len(sel_r4) == 16
    assert pairings4 is not None and len(pairings4) == 16
    paired_idents = {p.identity for p in pairings4}
    assert paired_idents == {
        f"{idx}:{kind}"
        for idx in (*range(26, 30), *range(54, 58))
        for kind in ("main_mla", "indexer_k_cache")
    }

    # Case 2: P (PP=16) <-> D (PP=2, D0=[0,54), D1=[54,106))
    d_pp2_wire = "54,52"
    assert target_pp_ranks(p_wire, 4, d_pp2_wire, p4_lrid) == [0, 1]
    assert (
        effective_pp_producers(0, d_pp2_wire, p_wire) == 11
    )  # Prelude 0..3 + Loop 4..10 (Cycle 0)
    assert (
        effective_pp_producers(1, d_pp2_wire, p_wire) == 12
    )  # Loop 4..10 (Cycle 1) + Coda 11..15

    d0_hs = SimpleNamespace(pp_world_size=2, pp_rank=0, pp_split=d_pp2_wire)
    d1_hs = SimpleNamespace(pp_world_size=2, pp_rank=1, pp_split=d_pp2_wire)
    # P Rank 4 straddles D0 and D1 -> D0 is deterministic first leader.
    assert HandshakeMixin._is_pp_leader_for_remote_stage(d0_hs, 4, p_wire) is True
    assert HandshakeMixin._is_pp_leader_for_remote_stage(d1_hs, 4, p_wire) is False
    # P Rank 15 [102,106) only overlaps D1 -> D1 is leader.
    assert HandshakeMixin._is_pp_leader_for_remote_stage(d0_hs, 15, p_wire) is False
    assert HandshakeMixin._is_pp_leader_for_remote_stage(d1_hs, 15, p_wire) is True


def test_mtp_layer78_disambiguation_and_ordered_layers(monkeypatch):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "8,6,6,6,4,4,4,4,4,4,4,5,5,5,5,4")
    p_wire = resolve_pp_split(_glm54_mock_vllm_config(pp_size=16))
    p_sets = parse_pp_stage_layer_sets(p_wire)
    d_wire = "v1:0-106"

    assert transfer_identity("model.layers.78.self_attn.attn") == "78:main_mla"
    assert (
        transfer_identity("model.layers.78.mtp_block.self_attn.attn")
        == "78:mtp_main_mla"
    )
    assert (
        transfer_identity("model.layers.78.mtp_block.self_attn.indexer.k_cache")
        == "78:mtp_indexer_k_cache"
    )

    d_lrid, d_gids, d_regs = _build_engine_kv_layout(
        frozenset(range(0, 106)), include_mtp=True
    )

    # P Rank 10 owns Cycle 0 [50..53] + Cycle 1 [78..81] (includes virtual 78!), NO MTP!
    assert 78 in p_sets[10]
    p10_lrid, p10_gids, p10_regs = _build_engine_kv_layout(
        p_sets[10], include_mtp=False
    )
    _, _, _, _, pairings10, _ = select_pp_regions_and_pairings(
        local_pp_split=p_wire,
        local_pp_rank=10,
        local_layer_region_ids=p10_lrid,
        local_region_ids_by_group=p10_gids,
        remote_pp_split=d_wire,
        remote_pp_rank=0,
        remote_layer_region_ids=d_lrid,
        remote_region_ids_by_group=d_gids,
        is_hma_required=True,
        local_transfer_regions=p10_regs,
        remote_transfer_regions=d_regs,
        include_final_stage_extra_layers=False,
    )
    assert pairings10 is not None
    paired_remote_idents_10 = {p.identity for p in pairings10}
    assert "78:main_mla" in paired_remote_idents_10
    assert "78:mtp_main_mla" not in paired_remote_idents_10
    assert len(pairings10) == 16

    # P Rank 15 (Coda + MTP=1) <-> D Rank 0 (0..105 + MTP=5):
    # Main layers 102..105 AND MTP 78:mtp_* pair without touching Loop layer 78!
    p15_lrid, p15_gids, p15_regs = _build_engine_kv_layout(p_sets[15], include_mtp=True)
    _, _, _, _, pairings15, _ = select_pp_regions_and_pairings(
        local_pp_split=p_wire,
        local_pp_rank=15,
        local_layer_region_ids=p15_lrid,
        local_region_ids_by_group=p15_gids,
        remote_pp_split=d_wire,
        remote_pp_rank=0,
        remote_layer_region_ids=d_lrid,
        remote_region_ids_by_group=d_gids,
        is_hma_required=True,
        local_transfer_regions=p15_regs,
        remote_transfer_regions=d_regs,
        include_final_stage_extra_layers=True,
    )
    assert pairings15 is not None
    paired_remote_idents_15 = {p.identity for p in pairings15}
    assert paired_remote_idents_15 == {
        *(
            f"{idx}:{kind}"
            for idx in range(102, 106)
            for kind in ("main_mla", "indexer_k_cache")
        ),
        "78:mtp_main_mla",
        "78:mtp_indexer_k_cache",
    }

    # Verify _ordered_local_layers keeps Loop 78 in main target list and moves MTP 78 to tail.
    fake_worker = SimpleNamespace(
        pp_split=d_wire,
        pp_rank=0,
        layer_region_ids=d_lrid,
        _mtp_enabled=lambda: True,
    )
    ordered = IluNixlPushConnectorWorkerMixin._ordered_local_layers(fake_worker)
    assert ordered[-2:] == [
        "model.layers.78.mtp_block.self_attn.attn",
        "model.layers.78.mtp_block.self_attn.indexer.k_cache",
    ]
    assert ordered.index("model.layers.78.self_attn.attn") < ordered.index(
        "model.layers.79.self_attn.attn"
    )
    assert not is_mtp_layer_name(
        "model.layers.78.self_attn.attn", target_total_layers=106
    )
    assert is_mtp_layer_name(
        "model.layers.78.mtp_block.self_attn.attn", target_total_layers=106
    )
    assert region_ids_for_layer_set(d_lrid, {78}, target_total_layers=106) == [
        d_lrid["model.layers.78.self_attn.attn"][0],
        d_lrid["model.layers.78.self_attn.indexer.k_cache"][0],
    ]
    assert region_ids_for_mtp_layers(d_lrid, 106) == [
        d_lrid["model.layers.78.mtp_block.self_attn.attn"][0],
        d_lrid["model.layers.78.mtp_block.self_attn.indexer.k_cache"][0],
    ]
    # Also check pp_layer_range works seamlessly on Loop stage v1:...
    assert pp_layer_range(p_wire, 4) == (26, 58)


def _write_complete_glm54_scale_table(
    path,
    *,
    prefix: str = "model.",
    include_mtp: bool = True,
    overrides: dict[str, float] | None = None,
    omit: set[str] | None = None,
) -> None:
    import json

    table: dict[str, dict[str, float]] = {}
    omit_set = omit or set()
    override_map = overrides or {}
    for idx in range(106):
        canon = f"layers.{idx}.self_attn.attn"
        if canon in omit_set:
            continue
        val = override_map.get(canon, round(0.1 + 0.001 * idx, 6))
        table[f"{prefix}{canon}"] = {"kv": val}
    if include_mtp:
        mtp_canon = "layers.78.mtp_block.self_attn.attn"
        if mtp_canon not in omit_set:
            table[f"{prefix}{mtp_canon}"] = {
                "kv": override_map.get(mtp_canon, 0.25),
            }
    path.write_text(json.dumps(table), encoding="utf-8")


def _write_complete_glm_dsa_scale_table(
    path,
    *,
    num_layers: int = 78,
    num_mtp_layers: int = 0,
    prefix: str = "model.",
    overrides: dict[str, float] | None = None,
    omit: set[str] | None = None,
) -> None:
    import json

    table: dict[str, dict[str, float]] = {}
    omit_set = omit or set()
    override_map = overrides or {}
    for idx in range(num_layers + num_mtp_layers):
        canon = f"layers.{idx}.self_attn.attn"
        if canon in omit_set:
            continue
        table[f"{prefix}{canon}"] = {
            "kv": override_map.get(canon, round(0.2 + 0.001 * idx, 6))
        }
    path.write_text(json.dumps(table), encoding="utf-8")


def test_compat_hash_asymmetric_p_d_and_fp8_scale_guard(monkeypatch, tmp_path):
    scale_p = tmp_path / "scales_p.json"
    scale_d_no_prefix = tmp_path / "scales_d_no_prefix.json"
    scale_d_vlm_prefix = tmp_path / "scales_d_vlm_prefix.json"
    scale_swapped = tmp_path / "scales_swapped.json"
    scale_missing_mtp = tmp_path / "scales_missing_mtp.json"
    scale_missing_virtual = tmp_path / "scales_missing_virtual.json"
    scale_other = tmp_path / "scales_other.json"

    base_overrides = {
        "layers.0.self_attn.attn": 0.5,
        "layers.78.self_attn.attn": 0.6,
        "layers.78.mtp_block.self_attn.attn": 0.25,
    }
    _write_complete_glm54_scale_table(
        scale_p, prefix="model.", include_mtp=True, overrides=base_overrides
    )
    # Identical scales with optional leading "model." or "language_model.model." match.
    _write_complete_glm54_scale_table(
        scale_d_no_prefix, prefix="", include_mtp=True, overrides=base_overrides
    )
    _write_complete_glm54_scale_table(
        scale_d_vlm_prefix,
        prefix="language_model.model.",
        include_mtp=True,
        overrides=base_overrides,
    )
    # P1-1: Swapping main virtual layer 78 vs MTP physical layer 78 MUST diverge.
    _write_complete_glm54_scale_table(
        scale_swapped,
        prefix="model.",
        include_mtp=True,
        overrides={
            "layers.0.self_attn.attn": 0.5,
            "layers.78.self_attn.attn": 0.25,
            "layers.78.mtp_block.self_attn.attn": 0.6,
        },
    )
    # Missing explicit .mtp_block. entry MUST be rejected when MTP is enabled.
    _write_complete_glm54_scale_table(
        scale_missing_mtp, prefix="model.", include_mtp=False, overrides=base_overrides
    )
    # Missing any virtual layer MUST be rejected fail-closed.
    _write_complete_glm54_scale_table(
        scale_missing_virtual,
        prefix="model.",
        include_mtp=True,
        overrides=base_overrides,
        omit={"layers.105.self_attn.attn"},
    )
    _write_complete_glm54_scale_table(
        scale_other,
        prefix="model.",
        include_mtp=True,
        overrides={
            "layers.0.self_attn.attn": 0.9,
            "layers.78.self_attn.attn": 0.6,
            "layers.78.mtp_block.self_attn.attn": 0.25,
        },
    )

    p_cfg = _glm54_mock_vllm_config(
        pp_size=16, enforce_eager=True, num_spec_tokens=1, cache_dtype="fp8"
    )
    d_cfg = _glm54_mock_vllm_config(
        pp_size=1, enforce_eager=False, num_spec_tokens=5, cache_dtype="fp8"
    )
    d_cfg_no_mtp = _glm54_mock_vllm_config(
        pp_size=1, enforce_eager=False, num_spec_tokens=0, cache_dtype="fp8"
    )

    monkeypatch.delenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", raising=False)
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "8,6,6,6,4,4,4,4,4,4,4,5,5,5,5,4")
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(scale_p))
    p_hash = RegistrationMixin._compute_push_compat_hash(
        SimpleNamespace(
            vllm_config=p_cfg,
            dsv41_layout=None,
            _has_mamba=False,
            _TRANSFER_MODE="push",
        )
    )

    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(scale_d_no_prefix))
    assert p_hash == compute_ilu_push_compatibility_hash(d_cfg, transfer_mode="push")

    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(scale_d_vlm_prefix))
    assert p_hash == compute_ilu_push_compatibility_hash(d_cfg, transfer_mode="push")

    # Swapped layer-78 vs 78.mtp_block scales MUST differ.
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(scale_swapped))
    assert p_hash != compute_ilu_push_compatibility_hash(d_cfg, transfer_mode="push")

    # Incomplete table missing explicit .mtp_block. MUST fail closed when MTP is enabled,
    # while succeeding when MTP is disabled.
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(scale_missing_mtp))
    with pytest.raises(ValueError, match="incomplete.*mtp_block"):
        compute_ilu_push_compatibility_hash(d_cfg, transfer_mode="push")
    assert compute_ilu_push_compatibility_hash(d_cfg_no_mtp, transfer_mode="push")

    # Incomplete table missing a main virtual layer MUST fail closed.
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(scale_missing_virtual))
    with pytest.raises(ValueError, match="incomplete.*layers.105.self_attn.attn"):
        compute_ilu_push_compatibility_hash(d_cfg, transfer_mode="push")

    # Missing file MUST fail closed instead of returning a shared missing_path sentinel.
    monkeypatch.setenv(
        "VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(tmp_path / "does_not_exist.json")
    )
    with pytest.raises(ValueError, match="does not exist"):
        compute_ilu_push_compatibility_hash(d_cfg, transfer_mode="push")

    # Divergent FP8 scale JSON rejects handshake via compat_hash mismatch.
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(scale_other))
    d_hash_bad = compute_ilu_push_compatibility_hash(d_cfg, transfer_mode="push")
    assert p_hash != d_hash_bad

    # Uncalibrated online_amax MUST fail closed in PD mode so P and D cannot
    # pass handshake with silently divergent online scales.
    monkeypatch.delenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", raising=False)
    with pytest.raises(ValueError, match="online amax"):
        compute_ilu_push_compatibility_hash(d_cfg, transfer_mode="push")

    # Explicit shared scalar via VLLM_ILU_GLM_DSA_FP8_KV_SCALE matches when equal
    # and diverges when different; non-positive / non-finite scalars fail closed.
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", "0.03125")
    const_p = compute_ilu_push_compatibility_hash(p_cfg, transfer_mode="push")
    const_d = compute_ilu_push_compatibility_hash(d_cfg, transfer_mode="push")
    assert const_p == const_d
    assert const_p != p_hash
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", "0.0625")
    assert const_p != compute_ilu_push_compatibility_hash(d_cfg, transfer_mode="push")
    for bad_scalar in ("0", "-0.5", "nan", "inf"):
        monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", bad_scalar)
        with pytest.raises(ValueError, match="finite float32 KV scale >= 1e-12"):
            compute_ilu_push_compatibility_hash(d_cfg, transfer_mode="push")
    monkeypatch.delenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", raising=False)

    # BF16 KV cache does not require FP8 scale calibration env vars.
    bf16_cfg = _glm54_mock_vllm_config(
        pp_size=1, enforce_eager=False, num_spec_tokens=5, cache_dtype="bfloat16"
    )
    assert compute_ilu_push_compatibility_hash(bf16_cfg, transfer_mode="push")

    # glm_moe_dsa with FP8 KV also enforces complete tables and rejects online_amax.
    dsa_scale_1 = tmp_path / "dsa_scales_1.json"
    dsa_scale_2 = tmp_path / "dsa_scales_2.json"
    dsa_scale_incomplete = tmp_path / "dsa_scales_incomplete.json"
    _write_complete_glm_dsa_scale_table(dsa_scale_1, num_layers=78, num_mtp_layers=1)
    _write_complete_glm_dsa_scale_table(
        dsa_scale_2,
        num_layers=78,
        num_mtp_layers=1,
        overrides={"layers.0.self_attn.attn": 0.9},
    )
    _write_complete_glm_dsa_scale_table(
        dsa_scale_incomplete, num_layers=78, num_mtp_layers=0
    )
    dsa_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            model="/data/GLM-5-FP8",
            dtype="bfloat16",
            hf_config=SimpleNamespace(
                model_type="glm_moe_dsa",
                num_hidden_layers=78,
                num_nextn_predict_layers=1,
            ),
            hf_text_config=SimpleNamespace(
                model_type="glm_moe_dsa",
                num_hidden_layers=78,
                num_nextn_predict_layers=1,
            ),
            get_total_num_kv_heads=lambda: 1,
            get_head_size=lambda: 576,
            get_total_num_hidden_layers=lambda: 78,
        ),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=1),
    )
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(dsa_scale_1))
    dsa_hash_1 = RegistrationMixin._compute_push_compat_hash(
        SimpleNamespace(
            vllm_config=dsa_cfg,
            dsv41_layout=None,
            _has_mamba=False,
            _TRANSFER_MODE="push",
        )
    )
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(dsa_scale_2))
    dsa_hash_2 = RegistrationMixin._compute_push_compat_hash(
        SimpleNamespace(
            vllm_config=dsa_cfg,
            dsv41_layout=None,
            _has_mamba=False,
            _TRANSFER_MODE="push",
        )
    )
    assert dsa_hash_1 != dsa_hash_2

    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(dsa_scale_incomplete))
    with pytest.raises(ValueError, match="incomplete.*layers.78.self_attn.attn"):
        compute_ilu_push_compatibility_hash(dsa_cfg, transfer_mode="push")

    monkeypatch.delenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", raising=False)
    with pytest.raises(ValueError, match="online amax"):
        compute_ilu_push_compatibility_hash(dsa_cfg, transfer_mode="push")


def test_glm_fp8_kv_scale_validates_local_instantiated_layers(monkeypatch, tmp_path):
    """Runtime _k_scale buffers on local layers must be frozen and match the table/scalar."""
    import torch

    scale_path = tmp_path / "full_glm54.json"
    _write_complete_glm54_scale_table(
        scale_path,
        prefix="model.",
        include_mtp=True,
        overrides={
            "layers.0.self_attn.attn": 0.5,
            "layers.78.mtp_block.self_attn.attn": 0.25,
        },
    )

    def _make_cfg(forward_ctx: dict):
        cfg = _glm54_mock_vllm_config(
            pp_size=16, enforce_eager=True, num_spec_tokens=1, cache_dtype="fp8"
        )
        cfg.compilation_config = SimpleNamespace(static_forward_context=forward_ctx)
        return cfg

    layer_vlm = SimpleNamespace(
        use_fp8_kv=True,
        _fp8_kv_scale_frozen=True,
        _fp8_kv_scale_source=str(scale_path),
        _k_scale=torch.tensor([0.5], dtype=torch.float32),
    )
    layer_mtp = SimpleNamespace(
        use_fp8_kv=True,
        _fp8_kv_scale_frozen=True,
        _fp8_kv_scale_source=str(scale_path),
        _k_scale=torch.tensor([0.25], dtype=torch.float32),
    )
    ctx = {
        "language_model.model.layers.0.self_attn.attn": layer_vlm,
        "model.layers.78.mtp_block.self_attn.attn": layer_mtp,
    }

    monkeypatch.delenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", raising=False)
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(scale_path))
    assert compute_ilu_push_compatibility_hash(_make_cfg(ctx), transfer_mode="push")

    # Unfrozen local layer (e.g. env var set after model init) MUST fail closed.
    layer_vlm._fp8_kv_scale_frozen = False
    with pytest.raises(ValueError, match="not frozen"):
        compute_ilu_push_compatibility_hash(_make_cfg(ctx), transfer_mode="push")
    layer_vlm._fp8_kv_scale_frozen = True

    # Runtime _k_scale diverging from calibrated table MUST fail closed.
    layer_mtp._k_scale = torch.tensor([0.6], dtype=torch.float32)
    with pytest.raises(ValueError, match="diverges"):
        compute_ilu_push_compatibility_hash(_make_cfg(ctx), transfer_mode="push")

    # Shared scalar env also validates runtime _k_scale equality.
    monkeypatch.delenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", raising=False)
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", "0.5")
    with pytest.raises(ValueError, match="diverges"):
        compute_ilu_push_compatibility_hash(_make_cfg(ctx), transfer_mode="push")
    layer_mtp._k_scale = torch.tensor([0.5], dtype=torch.float32)
    assert compute_ilu_push_compatibility_hash(_make_cfg(ctx), transfer_mode="push")


def test_handshake_enforces_compat_hash_under_heterogeneous_pp_hma(
    monkeypatch, tmp_path
):
    """P0-2: GLM-5.4 P(PP=16) <-> D(PP=1) HMA handshake MUST reject compat_hash mismatch."""
    from contextlib import contextmanager

    import msgspec

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        handshake as handshake_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        IluNixlPushAgentMetadata,
        IluNixlPushHandshakePayload,
    )

    scale_p = tmp_path / "hs_p.json"
    scale_d_bad = tmp_path / "hs_d_bad.json"
    _write_complete_glm54_scale_table(
        scale_p,
        prefix="model.",
        include_mtp=True,
        overrides={"layers.0.self_attn.attn": 0.5},
    )
    _write_complete_glm54_scale_table(
        scale_d_bad,
        prefix="model.",
        include_mtp=True,
        overrides={"layers.0.self_attn.attn": 0.9},
    )

    monkeypatch.delenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", raising=False)

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "8,6,6,6,4,4,4,4,4,4,4,5,5,5,5,4")
    p_cfg = _glm54_mock_vllm_config(
        pp_size=16, enforce_eager=True, num_spec_tokens=1, cache_dtype="fp8"
    )
    p_wire = resolve_pp_split(p_cfg)
    d_cfg = _glm54_mock_vllm_config(
        pp_size=1, enforce_eager=False, num_spec_tokens=5, cache_dtype="fp8"
    )
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    d_wire = resolve_pp_split(d_cfg)

    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(scale_p))
    p_hash = compute_ilu_push_compatibility_hash(p_cfg, transfer_mode="push")
    d_hash_ok = compute_ilu_push_compatibility_hash(d_cfg, transfer_mode="push")
    assert p_hash == d_hash_ok

    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(scale_d_bad))
    d_hash_bad = compute_ilu_push_compatibility_hash(d_cfg, transfer_mode="push")
    assert p_hash != d_hash_bad

    def _build_reply(compat_hash: str) -> bytes:
        meta = IluNixlPushAgentMetadata(
            engine_id="decode-engine",
            agent_metadata=b"agent",
            kv_caches_base_addr=[0],
            device_id=0,
            num_blocks=8,
            block_lens=[64],
            block_strides=[64],
            kv_cache_layout="NHD",
            block_size=64,
            ssm_sizes=(0, 0),
            attn_backend_name="FLASHMLA",
            physical_blocks_per_logical_kv_block=1,
            pp_split=d_wire,
            pp_rank=0,
            tp_rank=0,
            main_kv_format="none",
            indexer_kv_layout="legacy",
        )
        payload = IluNixlPushHandshakePayload(
            mtp_depth=1,
            compatibility_hash=compat_hash,
            agent_metadata_bytes=msgspec.msgpack.encode(meta),
            main_kv_format="none",
            indexer_kv_layout="legacy",
        )
        return msgspec.msgpack.encode(payload)

    def _run_fetch(remote_hash: str, *, hetero_enabled: bool = False):
        reply = _build_reply(remote_hash)

        class _FakeSock:
            def setsockopt(self, *_args):
                pass

            def send(self, _msg):
                pass

            def recv(self):
                return reply

        @contextmanager
        def _fake_zmq_ctx(_sock_type, _path):
            yield _FakeSock()

        monkeypatch.setattr(handshake_mod, "zmq_ctx", _fake_zmq_ctx)
        hs = SimpleNamespace(
            use_host_buffer=True,
            _worker_device_id=0,
            transfer_topo=SimpleNamespace(handshake_target_ranks=lambda _tp: [0]),
            pp_split=p_wire,
            pp_rank=0,
            pp_world_size=16,
            _handshake_uses_pp_tuple_protocol=False,
            dsv41_layout=None,
            _host_staging_producer=False,
            _hetero_cfg=SimpleNamespace(enabled=hetero_enabled),
            _is_hma_required=True,
            enforce_compat_hash=True,
            compat_hash=p_hash,
            xfer_handshake_metadata=IluNixlPushHandshakePayload(
                mtp_depth=1,
                compatibility_hash=p_hash,
                agent_metadata_bytes=b"",
                main_kv_format="none",
                indexer_kv_layout="legacy",
            ),
            vllm_config=p_cfg,
            _target_pp_ranks=lambda *_a, **_kw: [0],
            _validate_wire_compatibility=lambda _meta: None,
        )
        hs._registration_stages = (
            lambda rps, rsplit: HandshakeMixin._registration_stages(hs, rps, rsplit)
        )
        return HandshakeMixin._fetch_and_validate_handshake(
            hs,
            "127.0.0.1",
            12345,
            remote_tp_size=1,
            expected_engine_id="decode-engine",
            remote_pp_size=1,
            remote_pp_split=d_wire,
        )

    # Matching compat_hash succeeds across heterogeneous PP=16 <-> PP=1 + HMA.
    fetched = _run_fetch(d_hash_ok)
    assert len(fetched) == 1

    # Divergent FP8 scale hash MUST raise RuntimeError even under heterogeneous_pp_hma!
    with pytest.raises(RuntimeError, match="NIXL compatibility hash mismatch"):
        _run_fetch(d_hash_bad)

    # Heterogeneous FP8/BF16 dtype wire mode still permits different dtype hashes.
    fetched_hetero = _run_fetch(d_hash_bad, hetero_enabled=True)
    assert len(fetched_hetero) == 1


def test_mtp_target_pp_ranks_no_spurious_loop_pairing_and_legacy_mtp_regression(
    monkeypatch,
):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "8,6,6,6,4,4,4,4,4,4,4,5,5,5,5,4")
    p_wire = resolve_pp_split(_glm54_mock_vllm_config(pp_size=16))
    p_sets = parse_pp_stage_layer_sets(p_wire)

    # P Rank 15 (Coda [102..105] + MTP layer 78) paired against PP=16 or PP=2
    # must NEVER spuriously match Loop Rank 10 (which owns virtual layer 78).
    p15_lrid, p15_gids, p15_regs = _build_engine_kv_layout(p_sets[15], include_mtp=True)
    p10_lrid, p10_gids, p10_regs = _build_engine_kv_layout(
        p_sets[10], include_mtp=False
    )
    assert target_pp_ranks(p_wire, 15, p_wire, p15_lrid) == [15]
    assert target_pp_ranks(p_wire, 15, "54,52", p15_lrid) == [1]

    with pytest.raises(RuntimeError, match="no overlapping layers"):
        select_pp_regions_and_pairings(
            local_pp_split=p_wire,
            local_pp_rank=15,
            local_layer_region_ids=p15_lrid,
            local_region_ids_by_group=p15_gids,
            remote_pp_split=p_wire,
            remote_pp_rank=10,
            remote_layer_region_ids=p10_lrid,
            remote_region_ids_by_group=p10_gids,
            is_hma_required=True,
            local_transfer_regions=p15_regs,
            remote_transfer_regions=p10_regs,
            include_final_stage_extra_layers=True,
        )

    # Non-.mtp_block. legacy MTP model (61 target layers, MTP layer named model.layers.61.*)
    # registered with plain "61:main_mla" identity must still be paired on the last stage.
    legacy_split = "30,31"
    legacy_lrid: dict[str, list[int]] = {}
    legacy_regs: list[SemanticTransferRegion] = []
    legacy_ids: list[int] = []
    for rid, layer_idx in enumerate(range(30, 62)):
        name = f"model.layers.{layer_idx}.self_attn.attn"
        legacy_lrid[name] = [rid]
        ident = transfer_identity(name)  # "61:main_mla" (no mtp_ prefix)
        legacy_regs.append(
            SemanticTransferRegion(
                region_id=rid,
                block_len=64,
                shared_by=[name],
                layer_indices=[layer_idx],
                group_ids=[0],
                cache_kinds=["main_mla"],
                identities=[ident],
            )
        )
        legacy_ids.append(rid)

    assert target_pp_ranks(legacy_split, 1, legacy_split, legacy_lrid) == [1]
    _, _, _, _, legacy_pairings, legacy_empty = select_pp_regions_and_pairings(
        local_pp_split=legacy_split,
        local_pp_rank=1,
        local_layer_region_ids=legacy_lrid,
        local_region_ids_by_group=[np.asarray(legacy_ids, dtype=np.int64)],
        remote_pp_split=legacy_split,
        remote_pp_rank=1,
        remote_layer_region_ids=legacy_lrid,
        remote_region_ids_by_group=[np.asarray(legacy_ids, dtype=np.int64)],
        is_hma_required=True,
        local_transfer_regions=legacy_regs,
        remote_transfer_regions=legacy_regs,
        include_final_stage_extra_layers=True,
    )
    assert not legacy_empty
    assert legacy_pairings is not None
    assert "61:main_mla" in {p.identity for p in legacy_pairings}
    assert len(legacy_pairings) == 32


def test_mixed_eagle_group_after_pp_projection_preserves_target_layers(monkeypatch):
    """P1 regression: mixed eagle-annotated HMA group must not tag target layers as MTP."""
    import torch
    from vllm.v1.core.kv_cache_utils import (
        _annotate_eagle_groups,
        _project_kv_cache_groups_to_worker,
    )
    from vllm.v1.kv_cache_interface import (
        KVCacheGroupSpec,
        MLAAttentionSpec,
        SlidingWindowMLASpec,
        UniformTypeKVCacheSpecs,
    )

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.virtual_packed_reg import (
        build_region_ids_by_group,
        is_mtp_layer_in_groups,
        layer_specs_for_config,
        layer_to_groups,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_worker import (
        IluNixlPushWorkerMixin,
    )

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "8,6,6,6,4,4,4,4,4,4,4,5,5,5,5,4")
    p_cfg = _glm54_mock_vllm_config(pp_size=16, num_spec_tokens=5)
    d_cfg = _glm54_mock_vllm_config(pp_size=1, num_spec_tokens=5)
    p_cfg.model_config.hf_text_config.loop_kv_cache_swa = True
    d_cfg.model_config.hf_text_config.loop_kv_cache_swa = True

    p_wire = resolve_pp_split(p_cfg)
    d_wire = resolve_pp_split(d_cfg)
    p_sets = parse_pp_stage_layer_sets(p_wire)
    idx_types = _glm54_indexer_types()

    full_mla_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        cache_dtype_str="fp8",
    )
    swa_mla_spec = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        sliding_window=4096,
        cache_dtype_str="fp8",
    )
    indexer_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.uint8,
        cache_dtype_str="fp8",
    )

    # Global GLM-5.4 (loop_kv_cache_swa=True) specs:
    # - Prelude [0..25], Loop cycle-0 [26..53], Coda [82..105] full MLA + full indexers
    # - Loop cycle-1 [54..81] SWA MLA (separate group)
    # - 5 MTP layers [78..82] (.mtp_block.) sharing full MLA spec in group 0
    global_specs: dict[str, object] = {}
    full_group_layers: list[str] = []
    swa_group_layers: list[str] = []
    for v_idx in range(106):
        mla_name = f"model.layers.{v_idx}.self_attn.attn"
        if 54 <= v_idx < 82:
            global_specs[mla_name] = swa_mla_spec
            swa_group_layers.append(mla_name)
        else:
            global_specs[mla_name] = full_mla_spec
            full_group_layers.append(mla_name)
            p_idx = v_idx if v_idx < 54 else v_idx - 28
            if idx_types[p_idx] == "full":
                idx_name = f"model.layers.{v_idx}.self_attn.indexer.k_cache"
                global_specs[idx_name] = indexer_spec
                full_group_layers.append(idx_name)
    for m in range(5):
        mtp_name = f"model.layers.{78 + m}.mtp_block.self_attn.attn"
        global_specs[mtp_name] = full_mla_spec
        full_group_layers.append(mtp_name)

    global_groups = [
        KVCacheGroupSpec(
            full_group_layers,
            UniformTypeKVCacheSpecs(
                block_size=64,
                kv_cache_specs={n: global_specs[n] for n in full_group_layers},
            ),
        ),
        KVCacheGroupSpec(swa_group_layers, swa_mla_spec),
    ]
    eagle_annot_cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(
            use_eagle_block_drop=lambda: True,
        )
    )
    _annotate_eagle_groups(
        eagle_annot_cfg,
        global_specs,
        global_groups,
        use_trailing_layer_fallback=True,
    )
    # Upstream annotates the entire mixed full-attention group as is_eagle_group=True.
    assert global_groups[0].is_eagle_group is True
    assert global_groups[1].is_eagle_group is False

    def _build_worker_layout(worker_layer_names: list[str]):
        worker_spec = {n: global_specs[n] for n in worker_layer_names}
        projected = _project_kv_cache_groups_to_worker(global_groups, worker_spec)
        kv_cfg = SimpleNamespace(kv_cache_groups=projected)
        lrid = {name: [rid] for rid, name in enumerate(worker_layer_names)}
        r_by_g = build_region_ids_by_group(kv_cfg, lrid, len(worker_layer_names))
        worker_stub = SimpleNamespace(
            kv_cache_config=kv_cfg,
            num_blocks=64,
            region_num_blocks=[64] * len(worker_layer_names),
            block_size=64,
            block_len_per_layer=[4096] * len(worker_layer_names),
            device_kv_caches={},
            vllm_config=None,
            world_size=1,
            _conv_decomp=None,
            _logical_num_blocks=64,
            _physical_blocks_per_logical_kv_block=1,
            _region_page_ratios=(),
            transfer_topo=None,
            _has_mamba=False,
            _is_region_replicated=lambda _rid: True,
        )
        regs = IluNixlPushWorkerMixin._build_hma_transfer_regions(
            worker_stub, lrid, r_by_g
        )
        return projected, lrid, r_by_g, regs

    d_projected, d_lrid, d_gids, d_regs = _build_worker_layout(list(global_specs))
    assert d_projected[0].is_eagle_group is True

    # P Rank 0 (layers 0..7: 8 MLA + 4 full indexers = 12 regions, zero MTP layers)
    # retains is_eagle_group=True after PP projection, yet must pair all 12/12 regions.
    p0_names = [
        n
        for n in global_specs
        if ".mtp_block." not in n and int(n.split(".")[2]) in p_sets[0]
    ]
    p0_proj, p0_lrid, p0_gids, p0_regs = _build_worker_layout(p0_names)
    assert p0_proj[0].is_eagle_group is True
    assert all(
        not ident.split(":", 1)[1].startswith("mtp_")
        for reg in p0_regs
        for ident in reg.identities
    )
    _, _, _, _, p0_pairings, p0_empty = select_pp_regions_and_pairings(
        local_pp_split=p_wire,
        local_pp_rank=0,
        local_layer_region_ids=p0_lrid,
        local_region_ids_by_group=p0_gids,
        remote_pp_split=d_wire,
        remote_pp_rank=0,
        remote_layer_region_ids=d_lrid,
        remote_region_ids_by_group=d_gids,
        is_hma_required=True,
        local_transfer_regions=p0_regs,
        remote_transfer_regions=d_regs,
        include_final_stage_extra_layers=True,
    )
    assert not p0_empty
    assert len(p0_pairings) == len(p0_names) == 12

    # P Rank 4 (virtual layers 26..29 in mixed eagle group + 54..57 in SWA group,
    # plus layer 26 full indexer = 9 regions) must pair all 9/9 regions.
    p4_names = [
        n
        for n in global_specs
        if ".mtp_block." not in n and int(n.split(".")[2]) in p_sets[4]
    ]
    p4_proj, p4_lrid, p4_gids, p4_regs = _build_worker_layout(p4_names)
    assert p4_proj[0].is_eagle_group is True
    _, _, _, _, p4_pairings, p4_empty = select_pp_regions_and_pairings(
        local_pp_split=p_wire,
        local_pp_rank=4,
        local_layer_region_ids=p4_lrid,
        local_region_ids_by_group=p4_gids,
        remote_pp_split=d_wire,
        remote_pp_rank=0,
        remote_layer_region_ids=d_lrid,
        remote_region_ids_by_group=d_gids,
        is_hma_required=True,
        local_transfer_regions=p4_regs,
        remote_transfer_regions=d_regs,
        include_final_stage_extra_layers=True,
    )
    assert not p4_empty
    assert len(p4_pairings) == len(p4_names) == 9
    p4_idents = {p.identity for p in p4_pairings}
    assert {"26:main_mla", "26:indexer_k_cache", "54:main_mla"} <= p4_idents

    # P Rank 15 (Coda layers 102..105 + 1 full indexer + 5 MTP layers) pairs both Coda and MTP.
    p15_names = [
        n
        for n in global_specs
        if ".mtp_block." in n or int(n.split(".")[2]) in p_sets[15]
    ]
    _, p15_lrid, p15_gids, p15_regs = _build_worker_layout(p15_names)
    _, _, _, _, p15_pairings, p15_empty = select_pp_regions_and_pairings(
        local_pp_split=p_wire,
        local_pp_rank=15,
        local_layer_region_ids=p15_lrid,
        local_region_ids_by_group=p15_gids,
        remote_pp_split=d_wire,
        remote_pp_rank=0,
        remote_layer_region_ids=d_lrid,
        remote_region_ids_by_group=d_gids,
        is_hma_required=True,
        local_transfer_regions=p15_regs,
        remote_transfer_regions=d_regs,
        include_final_stage_extra_layers=True,
    )
    assert not p15_empty
    assert len(p15_pairings) == len(p15_names)
    p15_idents = {p.identity for p in p15_pairings}
    assert "102:main_mla" in p15_idents
    assert "78:mtp_main_mla" in p15_idents

    # Pure draft group (non_causal_multi_token_decode=True) still classifies as MTP/draft.
    dspark_spec = SimpleNamespace(non_causal_multi_token_decode=True)
    pure_group = KVCacheGroupSpec(
        ["model.layers.61.self_attn.attn"],
        dspark_spec,
        is_eagle_group=True,
    )
    pure_cfg = SimpleNamespace(kv_cache_groups=[pure_group])
    assert is_mtp_layer_in_groups(
        "model.layers.61.self_attn.attn",
        layer_to_groups(pure_cfg),
        [pure_group],
        layer_specs_for_config(pure_cfg),
    )


def test_model_side_glm_kv_compatibility_contract_and_non_glm_noop(
    monkeypatch, tmp_path
):
    """Model-side GLM KV compat helper isolates GLM rules and leaves non-GLM unchanged."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        compute_nixl_compatibility_hash,
    )

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        requires_glm_or_pp_topology_compat_hash,
    )
    from vllm_iluvatar.models.glm_loop.layout import expected_glm_loop_kv_scale_layers
    from vllm_iluvatar.models.glm_moe_dsa.kv_compatibility import (
        expected_glm_fp8_kv_scale_layers,
        get_glm_kv_compatibility,
        requires_glm_fp8_kv_compat_hash,
    )

    # 1. GLM-Loop layer naming lives in models/glm_loop/layout.py and matches kv_compatibility.
    glm54_cfg = _glm54_mock_vllm_config(
        pp_size=1, enforce_eager=False, num_spec_tokens=5, cache_dtype="fp8"
    )
    loop_layers = expected_glm_loop_kv_scale_layers(
        glm54_cfg.model_config.hf_text_config, num_mtp_layers=1
    )
    assert len(loop_layers) == 107
    assert loop_layers[0] == "layers.0.self_attn.attn"
    assert loop_layers[105] == "layers.105.self_attn.attn"
    assert loop_layers[106] == "layers.78.mtp_block.self_attn.attn"
    assert expected_glm_fp8_kv_scale_layers(glm54_cfg) == loop_layers

    # 2. Complete calibration table yields (True, {"glm_fp8_kv_scale": "table:..."})
    #    while incomplete table fails closed.
    scale_ok = tmp_path / "model_side_ok.json"
    scale_missing = tmp_path / "model_side_missing.json"
    _write_complete_glm54_scale_table(scale_ok, prefix="model.", include_mtp=True)
    _write_complete_glm54_scale_table(
        scale_missing,
        prefix="model.",
        include_mtp=True,
        omit={"layers.0.self_attn.attn"},
    )
    monkeypatch.delenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", raising=False)
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(scale_ok))

    assert requires_glm_fp8_kv_compat_hash(glm54_cfg) is True
    req, factors = get_glm_kv_compatibility(glm54_cfg)
    assert req is True
    assert set(factors.keys()) == {"model_type", "glm_fp8_kv_scale"}
    assert factors["model_type"] == "glm_loop_text"
    assert factors["glm_fp8_kv_scale"].startswith("table:")

    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(scale_missing))
    with pytest.raises(ValueError, match="incomplete.*layers.0.self_attn.attn"):
        get_glm_kv_compatibility(glm54_cfg)

    # 3. GLM-5.4 with BF16 KV returns (False, {}) from FP8 helper while retaining PP topology.
    monkeypatch.delenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", raising=False)
    glm54_bf16 = _glm54_mock_vllm_config(
        pp_size=1, enforce_eager=False, num_spec_tokens=5, cache_dtype="bfloat16"
    )
    assert requires_glm_fp8_kv_compat_hash(glm54_bf16) is False
    assert get_glm_kv_compatibility(glm54_bf16) == (False, {})
    assert requires_glm_or_pp_topology_compat_hash(glm54_bf16) is True

    # 4. Non-GLM model returns (False, {}) and keeps upstream standard NIXL compat hash path.
    non_glm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            model="MiniMax-M3.1-Flash",
            dtype="bfloat16",
            hf_config=SimpleNamespace(model_type="minimax_m3"),
            hf_text_config=SimpleNamespace(model_type="minimax_m3"),
            get_total_num_kv_heads=lambda: 4,
            get_head_size=lambda: 128,
            get_total_num_hidden_layers=lambda: 60,
        ),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        speculative_config=None,
    )
    assert requires_glm_fp8_kv_compat_hash(non_glm_cfg) is False
    assert get_glm_kv_compatibility(non_glm_cfg) == (False, {})
    assert requires_glm_or_pp_topology_compat_hash(non_glm_cfg) is False
    non_glm_worker = SimpleNamespace(
        vllm_config=non_glm_cfg,
        backend_name="FLASH_ATTN",
        dsv41_layout=None,
        _has_mamba=False,
        _TRANSFER_MODE="push",
    )
    assert RegistrationMixin._compute_push_compat_hash(
        non_glm_worker
    ) == compute_nixl_compatibility_hash(
        non_glm_cfg, "FLASH_ATTN", transfer_mode="push"
    )


@pytest.mark.parametrize(
    ("model_name", "model_type", "use_dsv41", "has_mamba"),
    [
        ("DeepSeek-V4.1", "deepseek_v41", True, False),
        ("MiniMax-M3", "minimax_m3", False, True),
    ],
)
def test_non_glm_custom_push_compat_hash_matches_main_baseline(
    model_name: str,
    model_type: str,
    use_dsv41: bool,
    has_mamba: bool,
):
    """DSV4.1 and non-GLM Mamba custom compat hashes must stay bit-compatible with main."""
    from vllm import __version__ as vllm_version
    from vllm.config.utils import hash_factors
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NIXL_CONNECTOR_VERSION,
    )

    from vllm_iluvatar.models.deepseek_v41.compressed_kv import format_factors

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            model=model_name,
            dtype="bfloat16",
            hf_config=SimpleNamespace(model_type=model_type),
            hf_text_config=SimpleNamespace(model_type=model_type),
            get_total_num_kv_heads=lambda: 8,
            get_head_size=lambda: 128,
            get_total_num_hidden_layers=lambda: 60,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        speculative_config=None,
    )

    # Exact factor set computed by main (08448459) before this PR: no model_type key.
    main_factors: dict[str, object] = {
        "vllm_version": vllm_version,
        "nixl_connector_version": NIXL_CONNECTOR_VERSION,
        "model": model_name,
        "dtype": "bfloat16",
        "num_kv_heads": 8,
        "head_size": 128,
        "num_hidden_layers": 60,
        "cache_dtype": "auto",
        "is_hma_enabled": True,
        "transfer_mode": "push",
    }
    main_factors.update(format_factors())
    expected_main_hash = hash_factors(main_factors)

    worker = SimpleNamespace(
        vllm_config=cfg,
        backend_name="FLASH_ATTN",
        dsv41_layout=object() if use_dsv41 else None,
        _has_mamba=has_mamba,
        _TRANSFER_MODE="push",
    )
    assert RegistrationMixin._compute_push_compat_hash(worker) == expected_main_hash
    assert (
        compute_ilu_push_compatibility_hash(cfg, transfer_mode="push")
        == expected_main_hash
    )


def test_glm_loop_loopback_uses_isolated_sibling_device_group():
    """Loopback (last_loop -> first_loop) routes via _loopback_pg; forward hops stay on pp_group."""
    from vllm_iluvatar.models.glm_loop.layout import GlmLoopLayout
    from vllm_iluvatar.models.glm_loop.model import GlmLoopModel
    from vllm_iluvatar.models.glm_loop.pp_plan import build_glm_loop_pp_plan

    layout = GlmLoopLayout(prelude_layers=26, loop_layers=28, coda_layers=24, cycles=2)
    indexer_types = ["full"] * layout.physical_layers
    partition = "8,6,6,6,4,4,4,4,4,4,4,5,5,5,5,4"

    main_pg = object()
    loopback_pg = object()
    seen_send_pgs: list[tuple[int, object]] = []
    seen_recv_pgs: list[tuple[int, object]] = []

    class _FakePPGroup:
        def __init__(self):
            self.device_group = main_pg

        def send_tensor_dict(self, tensor_dict, dst=None, all_gather_group=None):
            seen_send_pgs.append((dst, self.device_group))
            if tensor_dict.get("raise"):
                raise RuntimeError("boom")
            return None

        def recv_tensor_dict(self, src=None, all_gather_group=None):
            seen_recv_pgs.append((src, self.device_group))
            return {"ok": True}

    pp_group = _FakePPGroup()

    # Rank 10 is last_loop_rank (loop ranks 4..10): dst=4 uses loopback_pg, dst=11 stays on main_pg.
    m10 = GlmLoopModel.__new__(GlmLoopModel)
    m10.pp_plan = build_glm_loop_pp_plan(
        layout, indexer_types, pp_rank=10, pp_size=16, partition_str=partition
    )
    m10._loopback_pg = loopback_pg
    assert m10.pp_plan.first_loop_rank == 4
    assert m10.pp_plan.last_loop_rank == 10

    m10._pp_send_tensor_dict(pp_group, {}, dst=4, all_gather_group=None)
    assert pp_group.device_group is main_pg
    m10._pp_send_tensor_dict(pp_group, {}, dst=11, all_gather_group=None)
    assert pp_group.device_group is main_pg
    with pytest.raises(RuntimeError, match="boom"):
        m10._pp_send_tensor_dict(
            pp_group, {"raise": True}, dst=4, all_gather_group=None
        )
    assert pp_group.device_group is main_pg
    assert seen_send_pgs == [(4, loopback_pg), (11, main_pg), (4, loopback_pg)]

    # Rank 4 is first_loop_rank: src=10 uses loopback_pg, src=3 stays on main_pg.
    m4 = GlmLoopModel.__new__(GlmLoopModel)
    m4.pp_plan = build_glm_loop_pp_plan(
        layout, indexer_types, pp_rank=4, pp_size=16, partition_str=partition
    )
    m4._loopback_pg = loopback_pg
    m4._pp_recv_tensor_dict(pp_group, src=10, all_gather_group=None)
    assert pp_group.device_group is main_pg
    m4._pp_recv_tensor_dict(pp_group, src=3, all_gather_group=None)
    assert pp_group.device_group is main_pg
    assert seen_recv_pgs == [(10, loopback_pg), (3, main_pg)]
