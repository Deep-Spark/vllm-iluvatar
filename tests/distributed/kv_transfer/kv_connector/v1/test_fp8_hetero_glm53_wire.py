# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for GLM-5.3 hetero PD (BI150 -> H100 fp8_ds_mla) via IluNixlPush."""

from __future__ import annotations

import contextlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgspec
import numpy as np
import pytest
import torch
from vllm.config import CacheConfig
from vllm.v1.core import kv_cache_utils as upstream_kcu
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    UniformTypeKVCacheSpecs,
)

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.dsv41 import (
    resolve_compat_format_factors,
    resolve_wire_format_tags,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.host_pool import (
    HostKVPool,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.quant import (
    quantize_layer,
    resolve_compute_scales,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.wire_layout import (
    QUANT_INDEXER,
    QUANT_PACK_DS_MLA_656,
    QUANT_PACK_GLM_FP8_640,
    QUANT_PACK_GLM_INT8_624,
    WIRE_DIALECT_DS_MLA_656,
    WIRE_DIALECT_DSV4_584,
    WIRE_DIALECT_DSV41_584,
    WirePlan,
    _indexer_wire_spec,
    _resolve_fp8_wire_dialect,
    _to_wire_spec,
    build_wire_config,
    get_wire_groups,
    quant_kind_for,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.semantic_pairing import (
    cache_kind_from_layer_name,
    select_pp_regions_and_pairings,
    transfer_identity,
    validate_pp_hma_region_lengths,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
    SemanticTransferRegion,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.virtual_packed_reg import (
    build_packed_virtual_layout,
    exclusive_cumsum,
    is_virtual_packed_layout,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_worker import (
    IluNixlPushWorkerMixin,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.handshake import (
    HandshakeMixin,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
    IluNixlPushAgentMetadata,
    IluNixlPushHandshakePayload,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration import (
    RegistrationMixin,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.xfer_plan import (
    align_push_group_blocks,
    compile_xfer_plan,
)
from vllm_iluvatar.v1.core.kv_cache_utils import _local_kv_cache_groups

# GLM-5.3 full indexer layer indices (21 layers in 0..77, plus MTP layer 78).
_GLM53_FULL_INDEXER_LAYERS = frozenset([0, 1, 2] + list(range(6, 78, 4)))


def _make_glm53_specs(
    mode: str,
    *,
    layer_range: range | list[int] | None = None,
    include_mtp: bool = False,
    block_size: int = 64,
) -> dict[str, MLAAttentionSpec]:
    layers = list(range(78)) if layer_range is None else list(layer_range)
    if include_mtp and 78 not in layers:
        layers.append(78)
    specs: dict[str, MLAAttentionSpec] = {}
    for layer_idx in layers:
        is_full = layer_idx in _GLM53_FULL_INDEXER_LAYERS or layer_idx == 78
        if mode == "h100_fp8_ds_mla":
            specs[f"model.layers.{layer_idx}.self_attn.attn"] = MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.uint8,
                cache_dtype_str="fp8_ds_mla",
                state_content_bytes=656,
                is_index_group_leader=is_full,
                cache_role=SparseCacheRole.SPARSE,
            )
            if is_full:
                specs[f"model.layers.{layer_idx}.self_attn.indexer.k_cache"] = (
                    MLAAttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=132,
                        dtype=torch.uint8,
                        cache_role=SparseCacheRole.INDEXER,
                    )
                )
        elif mode == "bi150_bf16":
            specs[f"model.layers.{layer_idx}.self_attn.attn"] = MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
                cache_dtype_str="auto",
                is_index_group_leader=False,
            )
            if is_full:
                specs[f"model.layers.{layer_idx}.self_attn.indexer.k_cache"] = (
                    MLAAttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=128,
                        dtype=torch.bfloat16,
                        cache_role=SparseCacheRole.INDEXER,
                    )
                )
        elif mode == "bi150_fp8_640":
            specs[f"model.layers.{layer_idx}.self_attn.attn"] = MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=640,
                dtype=torch.uint8,
                cache_dtype_str="fp8",
                is_index_group_leader=False,
            )
            if is_full:
                specs[f"model.layers.{layer_idx}.self_attn.indexer.k_cache"] = (
                    MLAAttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=128,
                        dtype=torch.bfloat16,
                        cache_role=SparseCacheRole.INDEXER,
                    )
                )
        elif mode == "bi150_int8_624":
            specs[f"model.layers.{layer_idx}.self_attn.attn"] = MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=624,
                dtype=torch.uint8,
                cache_dtype_str="int8_glm_dsa",
                is_index_group_leader=False,
                block_stride_alignment=2496,
            )
            if is_full:
                specs[f"model.layers.{layer_idx}.self_attn.indexer.k_cache"] = (
                    MLAAttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=132,
                        dtype=torch.uint8,
                        cache_dtype_str="int8_indexer",
                        cache_role=SparseCacheRole.INDEXER,
                    )
                )
        else:
            raise ValueError(f"Unknown mode {mode}")
    return specs


def _make_vllm_config(
    *,
    role: str = "kv_producer",
    kv_cache_dtype: str = "auto",
    layout_name: str = "LBNHC",
    pp_size: int = 1,
    multi_connector: bool = False,
    block_size: int = 64,
    hetero: bool = True,
):
    cc = CacheConfig(
        block_size=block_size,
        cache_dtype=kv_cache_dtype,
        enable_prefix_caching=True,
    )
    cc.kv_cache_layout = layout_name
    extra = {
        "hetero_kv_dtype": hetero,
        "decode_cache_dtype": "fp8_ds_mla",
        "decode_block_size": block_size,
    }
    if multi_connector:
        kv_transfer_config = SimpleNamespace(
            kv_connector="MultiConnector",
            kv_role=role,
            kv_buffer_device="cpu" if role == "kv_producer" else "cuda",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "IluNixlPushConnector",
                        "kv_role": role,
                        "kv_buffer_device": "cpu" if role == "kv_producer" else "cuda",
                        "kv_connector_extra_config": extra,
                    },
                    {
                        "kv_connector": "OffloadingConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {"cpu_bytes_to_use": 1024},
                    },
                ]
            },
        )
    else:
        kv_transfer_config = SimpleNamespace(
            kv_connector="IluNixlPushConnector",
            kv_role=role,
            kv_buffer_device="cpu" if role == "kv_producer" else "cuda",
            kv_connector_extra_config=extra,
            is_kv_producer=(role in ("kv_producer", "kv_both")),
        )

    hf = SimpleNamespace(
        model_type="glm_moe_dsa",
        architectures=["GlmMoeDsaForCausalLM"],
        num_hidden_layers=78,
        index_n_heads=32,
    )
    return SimpleNamespace(
        cache_config=cc,
        model_config=SimpleNamespace(
            max_model_len=4096,
            is_hybrid=False,
            dtype=torch.bfloat16,
            hf_config=hf,
            hf_text_config=hf,
            disable_hybrid_kv_cache_manager=False,
            use_mla=True,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=4096,
            max_num_seqs=64,
            enable_chunked_prefill=True,
            disable_hybrid_kv_cache_manager=False,
            is_encoder_decoder=False,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp_size,
            tensor_parallel_size=8,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            distributed_executor_backend="mp",
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=kv_transfer_config,
        speculative_config=None,
        num_prefill_lookahead_tokens=0,
    )


def _dequant_ds_mla_656_rows(
    packed_bytes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode [N, 656] uint8 fp8_ds_mla into (nope_fp32, scales, rope_bf16)."""
    fp8_vals = (
        packed_bytes[:, :512].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    )
    scales = packed_bytes[:, 512:528].contiguous().view(torch.float32)
    rope = packed_bytes[:, 528:656].contiguous().view(torch.bfloat16)
    nope = (fp8_vals.reshape(-1, 4, 128) * scales.unsqueeze(-1)).reshape(-1, 512)
    return nope, scales, rope


def _assert_exact_power_of_two(scales: torch.Tensor) -> None:
    bits = scales.contiguous().view(torch.int32)
    assert torch.all((bits & 0x7FFFFF) == 0), f"Non power-of-two scales: {scales}"
    assert torch.all(scales > 0)


# ---------------------------------------------------------------------------
# 1. Spec & WirePlan geometry tests
# ---------------------------------------------------------------------------


def test_glm53_bf16_main_and_indexer_wire_specs():
    main_compute = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
    )
    main_wire = _to_wire_spec(main_compute, "model.layers.0.self_attn.attn")
    assert main_wire.dtype == torch.uint8
    assert main_wire.head_size == 576
    assert main_wire.cache_dtype_str == "fp8_ds_mla"
    assert main_wire.state_content_bytes == 656
    assert main_wire.model_version is None
    assert main_wire.alignment is None
    assert main_wire.page_size_bytes == 64 * 656 == 41984
    assert (
        quant_kind_for("model.layers.0.self_attn.attn", main_wire, main_compute)
        == QUANT_PACK_DS_MLA_656
    )

    idx_compute = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        cache_role=SparseCacheRole.INDEXER,
    )
    idx_wire = _to_wire_spec(idx_compute, "model.layers.0.self_attn.indexer.k_cache")
    assert idx_wire.dtype == torch.uint8
    assert idx_wire.head_size == 132
    assert idx_wire.alignment is None
    assert idx_wire.page_size_bytes == 64 * 132 == 8448
    assert (
        quant_kind_for(
            "model.layers.0.self_attn.indexer.k_cache", idx_wire, idx_compute
        )
        == QUANT_INDEXER
    )


def test_glm53_fp8_640_main_wire_spec():
    compute = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=640,
        dtype=torch.uint8,
        cache_dtype_str="fp8",
    )
    wire = _to_wire_spec(compute, "model.layers.3.self_attn.attn")
    assert wire.head_size == 576
    assert wire.cache_dtype_str == "fp8_ds_mla"
    assert wire.state_content_bytes == 656
    assert wire.alignment is None
    assert wire.page_size_bytes == 41984
    assert (
        quant_kind_for("model.layers.3.self_attn.attn", wire, compute)
        == QUANT_PACK_GLM_FP8_640
    )


def _pack_glm_int8_624_rows(
    nope_bf16: torch.Tensor, rope_bf16: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode BF16 [B, BS, 512] + [B, BS, 64] into 624B group-64 INT8 rows.

    Returns ``(packed_u8[B, BS, 624], deq_nope_f32[B, BS, 512], deq_rope_bf16[B, BS, 64])``.
    """
    b, bs, _ = nope_bf16.shape
    nope_g = nope_bf16.float().reshape(b, bs, 8, 64)
    nope_amax = nope_g.abs().amax(dim=-1).clamp(min=1e-12)
    nope_scales = nope_amax / 127.0
    nope_q = torch.clamp(torch.round(nope_g / nope_scales.unsqueeze(-1)), -127, 127).to(
        torch.int8
    )
    deq_nope = (nope_q.float() * nope_scales.unsqueeze(-1)).reshape(b, bs, 512)

    rope_f = rope_bf16.float()
    rope_amax = rope_f.abs().amax(dim=-1).clamp(min=1e-12)
    rope_scale = rope_amax / 127.0
    rope_q = torch.clamp(torch.round(rope_f / rope_scale.unsqueeze(-1)), -127, 127).to(
        torch.int8
    )
    deq_rope = (rope_q.float() * rope_scale.unsqueeze(-1)).to(torch.bfloat16)

    scales9 = torch.cat((nope_scales, rope_scale.unsqueeze(-1)), dim=-1).to(
        torch.float32
    )
    packed = torch.zeros((b, bs, 624), dtype=torch.uint8)
    packed[:, :, :512] = nope_q.reshape(b, bs, 512).view(torch.uint8)
    packed[:, :, 512:576] = rope_q.view(torch.uint8)
    packed[:, :, 576:612] = scales9.contiguous().view(torch.uint8).reshape(b, bs, 36)
    return packed, deq_nope, deq_rope


def _pack_int8_indexer_132b_blocks(
    k_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode BF16 [B, BS, 128] into 132B page-grouped INT8 indexer blocks.

    Layout per block: ``[BS * 128] int8`` followed by ``[BS] fp32`` scales.
    """
    b, bs, d = k_bf16.shape
    assert d == 128
    kf = k_bf16.float()
    amax = kf.abs().amax(dim=-1).clamp(min=1e-12)
    scales = (amax / 127.0).to(torch.float32)
    q = torch.clamp(torch.round(kf / scales.unsqueeze(-1)), -127, 127).to(torch.int8)
    deq = q.float() * scales.unsqueeze(-1)
    packed = torch.zeros((b, bs * 132), dtype=torch.uint8)
    packed[:, : bs * 128] = q.view(torch.uint8).reshape(b, bs * 128)
    packed[:, bs * 128 :] = scales.contiguous().view(torch.uint8).reshape(b, bs * 4)
    return packed.reshape(b, bs, 132), deq


def test_glm53_int8_624_and_int8_indexer_wire_specs():
    main_compute = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=624,
        dtype=torch.uint8,
        cache_dtype_str="int8_glm_dsa",
        block_stride_alignment=2496,
    )
    main_wire = _to_wire_spec(main_compute, "model.layers.0.self_attn.attn")
    assert main_wire.dtype == torch.uint8
    assert main_wire.head_size == 576
    assert main_wire.cache_dtype_str == "fp8_ds_mla"
    assert main_wire.state_content_bytes == 656
    assert main_wire.alignment is None
    assert main_wire.block_stride_alignment is None
    assert main_wire.page_size_bytes == 41984
    assert (
        quant_kind_for("model.layers.0.self_attn.attn", main_wire, main_compute)
        == QUANT_PACK_GLM_INT8_624
    )

    idx_compute = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        cache_dtype_str="int8_indexer",
        cache_role=SparseCacheRole.INDEXER,
    )
    idx_wire = _to_wire_spec(idx_compute, "model.layers.0.self_attn.indexer.k_cache")
    assert idx_wire.dtype == torch.uint8
    assert idx_wire.head_size == 132
    assert idx_wire.alignment is None
    assert idx_wire.block_stride_alignment is None
    assert idx_wire.page_size_bytes == 8448
    assert (
        quant_kind_for(
            "model.layers.0.self_attn.indexer.k_cache", idx_wire, idx_compute
        )
        == QUANT_INDEXER
    )


@pytest.mark.parametrize("include_mtp", [False, True])
def test_glm53_int8_624_wire_plan_full_model_and_pp_pairing(include_mtp: bool):
    vcfg = _make_vllm_config()
    specs = _make_glm53_specs("bi150_int8_624", include_mtp=include_mtp)
    compute_groups = upstream_kcu.get_kv_cache_groups(vcfg, specs)
    wire_groups = get_wire_groups(vcfg, compute_groups, specs)
    wire_cfg = build_wire_config(compute_groups, wire_groups, num_blocks=8)
    compute_cfg = KVCacheConfig(
        num_blocks=8, kv_cache_tensors=[], kv_cache_groups=compute_groups
    )
    compute_cfg.wire_kv_cache_config = wire_cfg
    plan = WirePlan.build(vcfg, compute_cfg)

    expected_main = 79 if include_mtp else 78
    expected_idx = 22 if include_mtp else 21
    assert plan.block_stride == expected_main * 41984 + expected_idx * 8448
    assert (
        sum(1 for k in plan.quant_kind.values() if k == QUANT_PACK_GLM_INT8_624)
        == expected_main
    )
    assert (
        sum(1 for k in plan.quant_kind.values() if k == QUANT_INDEXER) == expected_idx
    )

    # End-to-end PP=4 BI150 INT8 P -> PP=1 H100 FP8 D semantic pairing & plan
    d_lreg, d_gids, d_regions, d_lens = _build_d_h100_virtual_packed_regions(
        layout_name="BLNHC", include_mtp=include_mtp, num_blocks=12
    )
    d_by_id = {r.region_id: r for r in d_regions}
    pp_parts = [20, 20, 20, 18]
    starts = [0, 20, 40, 60]
    covered: set[str] = set()
    for pp_rank, (start, count) in enumerate(zip(starts, pp_parts)):
        p_specs = _make_glm53_specs(
            "bi150_int8_624",
            layer_range=range(start, start + count),
            include_mtp=(include_mtp and pp_rank == 3),
        )
        p_lreg, p_gids, p_regions, p_lens = _build_p_packed_regions(
            _make_vllm_config(pp_size=4), p_specs, num_blocks=8
        )
        p_by_id = {r.region_id: r for r in p_regions}
        l_by_grp, r_by_grp, _, sel_r, pairings, inactive = (
            select_pp_regions_and_pairings(
                local_pp_split="20,20,20,18",
                local_pp_rank=pp_rank,
                local_layer_region_ids=p_lreg,
                local_region_ids_by_group=p_gids,
                remote_pp_split="78",
                remote_pp_rank=0,
                remote_layer_region_ids=d_lreg,
                remote_region_ids_by_group=d_gids,
                is_hma_required=True,
                local_transfer_regions=p_regions,
                remote_transfer_regions=d_regions,
                include_final_stage_extra_layers=include_mtp,
            )
        )
        assert not inactive and pairings is not None
        validate_pp_hma_region_lengths(
            local_block_lens=p_lens,
            remote_block_lens=d_lens,
            local_region_ids_by_group=l_by_grp,
            remote_region_ids_by_group=r_by_grp,
            selected_remote_region_ids=sel_r,
            block_size_ratio=1,
            pairings=pairings,
        )
        for pair in pairings:
            assert (
                p_by_id[pair.local_region_id].block_len
                == d_by_id[pair.remote_region_id].block_len
            )
            covered.add(pair.identity)
    assert len(covered) == (101 if include_mtp else 99)


def test_transcode_glm_int8_624_to_ds_mla_656_accuracy():
    torch.manual_seed(17)
    layer_name = "model.layers.0.self_attn.attn"
    compute_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=624,
        dtype=torch.uint8,
        cache_dtype_str="int8_glm_dsa",
        block_stride_alignment=2496,
    )
    plan = _build_single_layer_plan(layer_name, compute_spec, num_blocks=3)

    raw_nope = torch.randn(3, 64, 512, dtype=torch.bfloat16) * 2.5
    raw_rope = torch.randn(3, 64, 64, dtype=torch.bfloat16) * 1.5
    # Edge cases on block 2: zeros, tiny, large, negative
    raw_nope[2, 0, 0:128] = 0.0
    raw_nope[2, 0, 128:256] = 1e-5
    raw_nope[2, 0, 256:384] = 120.0
    raw_nope[2, 0, 384:512] = -3.75
    raw_nope[2, 1, 0:128] = torch.linspace(-0.005, 0.005, 128, dtype=torch.bfloat16)

    packed_dense, deq_nope, deq_rope = _pack_glm_int8_624_rows(raw_nope, raw_rope)
    # Simulate padded BLNHC block stride (> 64*624 = 39936 bytes)
    padded_stride = 42432  # 17 * 2496
    backing = torch.zeros(3 * padded_stride, dtype=torch.uint8)
    source = torch.as_strided(
        backing, size=(3, 1, 64, 624), stride=(padded_stride, 64 * 624, 624, 1)
    )
    source[:, 0].copy_(packed_dense)

    unit_stride = 41984 + 8448
    scratch = torch.zeros(2 * unit_stride, dtype=torch.uint8)
    dest = torch.as_strided(scratch, size=(2, 41984), stride=(unit_stride, 1))

    block_ids = torch.tensor([2, 1], dtype=torch.int64)
    quantize_layer(
        plan,
        layer_name,
        source,
        dest,
        block_ids,
        first_page=0,
        num_valid_tokens=81,  # 64 + 17 valid rows
    )

    nope_b0, scales_b0, rope_b0 = _dequant_ds_mla_656_rows(dest[0].reshape(64, 656))
    _assert_exact_power_of_two(scales_b0)
    assert torch.equal(rope_b0.view(torch.uint16), deq_rope[2].view(torch.uint16))
    assert torch.equal(nope_b0[0, 0:128], torch.zeros(128))
    cos_b0 = torch.nn.functional.cosine_similarity(
        nope_b0.reshape(-1), deq_nope[2].reshape(-1), dim=0
    )
    assert cos_b0.item() > 0.998

    # Block 1: 17 valid tokens, rows 17..63 untouched zeros
    b1_rows = dest[1].reshape(64, 656)
    nope_b1, scales_b1, rope_b1 = _dequant_ds_mla_656_rows(b1_rows[:17])
    _assert_exact_power_of_two(scales_b1)
    assert torch.equal(rope_b1.view(torch.uint16), deq_rope[1, :17].view(torch.uint16))
    cos_b1 = torch.nn.functional.cosine_similarity(
        nope_b1.reshape(-1), deq_nope[1, :17].reshape(-1), dim=0
    )
    assert cos_b1.item() > 0.998
    assert torch.equal(b1_rows[17:], torch.zeros_like(b1_rows[17:]))


def test_transcode_glm53_int8_indexer_132b_to_fp8_accuracy():
    torch.manual_seed(29)
    layer_name = "model.layers.0.self_attn.indexer.k_cache"
    compute_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        cache_dtype_str="int8_indexer",
        cache_role=SparseCacheRole.INDEXER,
    )
    plan = _build_single_layer_plan(layer_name, compute_spec, num_blocks=2)

    raw_k = torch.randn(2, 64, 128, dtype=torch.bfloat16) * 2.0
    raw_k[1, 0] = 0.0
    packed_dense, deq_k = _pack_int8_indexer_132b_blocks(raw_k)

    # Simulate padded BLNHC block stride (> 8448 bytes)
    padded_stride = 9000
    backing = torch.zeros(2 * padded_stride, dtype=torch.uint8)
    source = torch.as_strided(
        backing, size=(2, 1, 64, 132), stride=(padded_stride, 64 * 132, 132, 1)
    )
    source[:, 0].copy_(packed_dense)

    dest = torch.zeros((1, 8448), dtype=torch.uint8)
    quantize_layer(
        plan,
        layer_name,
        source,
        dest,
        torch.tensor([1], dtype=torch.int64),
        first_page=0,
        num_valid_tokens=30,
    )

    data_fp8 = dest[0, : 64 * 128].reshape(64, 128).view(torch.float8_e4m3fn).float()
    scales = dest[0, 64 * 128 : 64 * 132].contiguous().view(torch.float32)
    _assert_exact_power_of_two(scales[:30])
    reconstructed = data_fp8[:30] * scales[:30].unsqueeze(-1)
    cos = torch.nn.functional.cosine_similarity(
        reconstructed.reshape(-1), deq_k[1, :30].reshape(-1), dim=0
    )
    assert cos.item() > 0.998
    assert torch.equal(reconstructed[0], torch.zeros(128))
    assert torch.equal(
        dest[0, 30 * 128 : 64 * 128], torch.zeros(34 * 128, dtype=torch.uint8)
    )
    assert torch.equal(scales[30:], torch.zeros(34))

    # Negative controls:
    # (a) non-4-byte-aligned block stride fails closed
    bad_stride_backing = torch.zeros(2 * 8450, dtype=torch.uint8)
    bad_stride_src = torch.as_strided(
        bad_stride_backing, size=(2, 1, 64, 132), stride=(8450, 64 * 132, 132, 1)
    )
    with pytest.raises(ValueError, match="4-byte-aligned"):
        quantize_layer(
            plan,
            layer_name,
            bad_stride_src,
            dest,
            torch.tensor([0], dtype=torch.int64),
            first_page=0,
            num_valid_tokens=64,
        )

    # (b) intra-page non-contiguous view fails closed
    bad_page_backing = torch.zeros((2, 1, 64, 136), dtype=torch.uint8)
    bad_page_src = bad_page_backing[..., :132]
    with pytest.raises(ValueError, match="page-contiguous"):
        quantize_layer(
            plan,
            layer_name,
            bad_page_src,
            dest,
            torch.tensor([0], dtype=torch.int64),
            first_page=0,
            num_valid_tokens=64,
        )

    # (c) subpage_ratio != 1 fails closed for packed 132B INT8 indexer
    bad_ratio_plan = WirePlan(
        wire_config=plan.wire_config,
        block_stride=plan.block_stride,
        page_bytes=plan.page_bytes,
        target_page_bytes=plan.target_page_bytes,
        page_ratios=plan.page_ratios,
        byte_offset=plan.byte_offset,
        quant_kind=plan.quant_kind,
        compute_specs=plan.compute_specs,
        wire_specs=plan.wire_specs,
        layer_to_group=plan.layer_to_group,
        group_layers=plan.group_layers,
        decode_block_size=32,
    )
    with pytest.raises(ValueError, match="subpage_ratio=1"):
        quantize_layer(
            bad_ratio_plan,
            layer_name,
            source,
            dest,
            torch.tensor([0], dtype=torch.int64),
            first_page=0,
            num_valid_tokens=64,
        )


@pytest.mark.parametrize("include_mtp", [False, True])
@pytest.mark.parametrize("multi_connector", [False, True])
def test_glm53_wire_plan_full_model(include_mtp: bool, multi_connector: bool):
    vcfg = _make_vllm_config(multi_connector=multi_connector)
    specs = _make_glm53_specs("bi150_bf16", include_mtp=include_mtp)
    compute_groups = upstream_kcu.get_kv_cache_groups(vcfg, specs)
    assert len(compute_groups) == 1
    assert isinstance(compute_groups[0].kv_cache_spec, UniformTypeKVCacheSpecs)

    wire_groups = get_wire_groups(vcfg, compute_groups, specs)
    num_blocks = 8
    wire_cfg = build_wire_config(compute_groups, wire_groups, num_blocks)
    compute_cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=compute_groups,
    )
    compute_cfg.wire_kv_cache_config = wire_cfg

    plan = WirePlan.build(vcfg, compute_cfg)
    expected_main = 79 if include_mtp else 78
    expected_idx = 22 if include_mtp else 21
    expected_stride = expected_main * 41984 + expected_idx * 8448
    assert plan.block_stride == expected_stride
    assert len(plan.page_bytes) == expected_main + expected_idx
    assert all(ratio == 1 for ratio in plan.page_ratios.values())
    assert (
        sum(1 for k in plan.quant_kind.values() if k == QUANT_PACK_DS_MLA_656)
        == expected_main
    )
    assert (
        sum(1 for k in plan.quant_kind.values() if k == QUANT_INDEXER) == expected_idx
    )

    pool = HostKVPool(plan, num_blocks, pinned=False)
    assert len(pool.layer_views) == expected_main + expected_idx
    assert pool.storage().nbytes() == num_blocks * expected_stride


def test_glm53_wire_plan_pp_stage_without_full_indexer():
    """A PP stage owning only shared layers [3, 6) has 0 indexer layers and works."""
    vcfg = _make_vllm_config(pp_size=4)
    all_specs = _make_glm53_specs("bi150_bf16", include_mtp=False)
    global_groups = upstream_kcu.get_kv_cache_groups(vcfg, all_specs)
    stage_specs = _make_glm53_specs("bi150_bf16", layer_range=range(3, 6))
    assert not any("indexer" in name for name in stage_specs)

    projected = upstream_kcu._project_kv_cache_groups_to_worker(
        global_groups, stage_specs
    )
    local_groups = _local_kv_cache_groups(projected)
    assert len(local_groups) == 1
    assert isinstance(local_groups[0].kv_cache_spec, UniformTypeKVCacheSpecs)

    wire_groups = get_wire_groups(
        vcfg, local_groups, stage_specs, global_kv_cache_groups=global_groups
    )
    wire_cfg = build_wire_config(local_groups, wire_groups, num_blocks=4)
    compute_cfg = KVCacheConfig(
        num_blocks=4, kv_cache_tensors=[], kv_cache_groups=local_groups
    )
    compute_cfg.wire_kv_cache_config = wire_cfg
    plan = WirePlan.build(vcfg, compute_cfg)
    assert plan.block_stride == 3 * 41984
    assert set(plan.quant_kind.values()) == {QUANT_PACK_DS_MLA_656}


# ---------------------------------------------------------------------------
# 2. Quantization & transcoding byte-layout / numerical accuracy tests
# ---------------------------------------------------------------------------


def _build_single_layer_plan(
    layer_name: str,
    compute_spec: MLAAttentionSpec,
    num_blocks: int = 4,
) -> WirePlan:
    vcfg = _make_vllm_config()
    specs = {layer_name: compute_spec}
    compute_groups = [KVCacheGroupSpec([layer_name], compute_spec)]
    wire_groups = get_wire_groups(vcfg, compute_groups, specs)
    wire_cfg = build_wire_config(compute_groups, wire_groups, num_blocks)
    compute_cfg = KVCacheConfig(
        num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=compute_groups
    )
    compute_cfg.wire_kv_cache_config = wire_cfg
    return WirePlan.build(vcfg, compute_cfg)


def test_quantize_ds_mla_656_byte_layout_and_dequant_accuracy():
    torch.manual_seed(42)
    layer_name = "model.layers.0.self_attn.attn"
    compute_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
    )
    plan = _build_single_layer_plan(layer_name, compute_spec, num_blocks=4)

    # 4D BI150 shape [num_blocks, 1, block_size, 576]
    source = torch.randn(4, 1, 64, 576, dtype=torch.bfloat16) * 2.5
    # Edge cases on block 2:
    # token 0: all-zero tile 0, tiny values tile 1, large values tile 2, negative tile 3
    source[2, 0, 0, 0:128] = 0.0
    source[2, 0, 0, 128:256] = 1e-5
    source[2, 0, 0, 256:384] = 120.0
    source[2, 0, 0, 384:512] = -3.75
    # token 1 tile 0: small activations (amax=0.005) must not clamp to 2^-13
    source[2, 0, 1, 0:128] = torch.linspace(-0.005, 0.005, 128, dtype=torch.bfloat16)

    # Allocate strided scratch (simulating StagingPipeline unit_stride > page_bytes)
    unit_stride = 41984 + 8448
    scratch = torch.zeros(2 * unit_stride, dtype=torch.uint8)
    dest = torch.as_strided(scratch, size=(2, 41984), stride=(unit_stride, 1))

    # Quantize blocks [2, 1] with partial tail: 64 + 17 = 81 valid tokens
    block_ids = torch.tensor([2, 1], dtype=torch.int64)
    quantize_layer(
        plan,
        layer_name,
        source,
        dest,
        block_ids,
        first_page=0,
        num_valid_tokens=81,
    )

    # Block 0 in dest corresponds to source block 2 (all 64 tokens valid)
    b0_rows = dest[0].reshape(64, 656)
    nope_rec, scales, rope_rec = _dequant_ds_mla_656_rows(b0_rows)
    _assert_exact_power_of_two(scales)
    assert torch.all(scales >= 2.0**-22)
    # Token 1 tile 0 (amax=0.005): scale = 2^ceil(log2(0.005/448)) = 2^-16
    assert scales[1, 0].item() == pytest.approx(2.0**-16)
    small_cos = torch.nn.functional.cosine_similarity(
        nope_rec[1, 0:128], source[2, 0, 1, 0:128].float(), dim=0
    )
    assert small_cos.item() > 0.998

    # RoPE tail must be bit-for-bit identical to source BF16
    assert torch.equal(
        rope_rec.view(torch.uint16), source[2, 0, :, 512:576].view(torch.uint16)
    )
    # Token 0 zero tile -> exact zero
    assert torch.equal(nope_rec[0, 0:128], torch.zeros(128))
    # Overall NoPE reconstruction accuracy (FP8 E4M3 cosine > 0.998)
    ref_nope = source[2, 0, :, :512].float()
    cos = torch.nn.functional.cosine_similarity(
        nope_rec.reshape(-1), ref_nope.reshape(-1), dim=0
    )
    assert cos.item() > 0.998

    # Block 1 in dest corresponds to source block 1 (only first 17 tokens valid)
    b1_rows = dest[1].reshape(64, 656)
    nope_b1, scales_b1, rope_b1 = _dequant_ds_mla_656_rows(b1_rows[:17])
    _assert_exact_power_of_two(scales_b1)
    assert torch.equal(
        rope_b1.view(torch.uint16), source[1, 0, :17, 512:576].view(torch.uint16)
    )
    cos_b1 = torch.nn.functional.cosine_similarity(
        nope_b1.reshape(-1), source[1, 0, :17, :512].float().reshape(-1), dim=0
    )
    assert cos_b1.item() > 0.998
    # Unfilled tail slots [17..63] must remain untouched zeros
    assert torch.equal(b1_rows[17:], torch.zeros_like(b1_rows[17:]))


def test_transcode_glm_fp8_640_to_ds_mla_656_accuracy():
    torch.manual_seed(7)
    layer_name = "model.layers.3.self_attn.attn"
    compute_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=640,
        dtype=torch.uint8,
        cache_dtype_str="fp8",
    )
    plan = _build_single_layer_plan(layer_name, compute_spec, num_blocks=2)

    raw_nope = torch.randn(2, 64, 512, dtype=torch.bfloat16) * 1.5
    raw_rope = torch.randn(2, 64, 64, dtype=torch.bfloat16)
    k_scale = torch.tensor([0.025], dtype=torch.float32)

    nope_fp8_u8 = (
        torch.clamp(raw_nope.float() / k_scale, -448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    rope_u8 = raw_rope.contiguous().view(torch.uint8).reshape(2, 64, 128)
    source = torch.cat((nope_fp8_u8, rope_u8), dim=-1).unsqueeze(1)  # [2, 1, 64, 640]

    dest = torch.zeros((1, 41984), dtype=torch.uint8)
    block_ids = torch.tensor([1], dtype=torch.int64)
    quantize_layer(
        plan,
        layer_name,
        source,
        dest,
        block_ids,
        first_page=0,
        num_valid_tokens=64,
        source_scales=k_scale,
    )

    nope_rec, scales, rope_rec = _dequant_ds_mla_656_rows(dest[0].reshape(64, 656))
    _assert_exact_power_of_two(scales)
    assert torch.equal(rope_rec.view(torch.uint16), raw_rope[1].view(torch.uint16))
    expected_nope = nope_fp8_u8[1].view(torch.float8_e4m3fn).float() * k_scale
    cos = torch.nn.functional.cosine_similarity(
        nope_rec.reshape(-1), expected_nope.reshape(-1), dim=0
    )
    assert cos.item() > 0.998

    with pytest.raises(ValueError, match="_k_scale"):
        quantize_layer(
            plan,
            layer_name,
            source,
            dest,
            block_ids,
            first_page=0,
            num_valid_tokens=64,
            source_scales=None,
        )


def test_quantize_glm53_indexer_132b_layout_and_accuracy():
    torch.manual_seed(13)
    layer_name = "model.layers.0.self_attn.indexer.k_cache"
    compute_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        cache_role=SparseCacheRole.INDEXER,
    )
    plan = _build_single_layer_plan(layer_name, compute_spec, num_blocks=2)
    assert plan.page_bytes[layer_name] == 8448

    source = torch.randn(2, 1, 64, 128, dtype=torch.bfloat16) * 2.0
    dest = torch.zeros((1, 8448), dtype=torch.uint8)
    quantize_layer(
        plan,
        layer_name,
        source,
        dest,
        torch.tensor([0], dtype=torch.int64),
        first_page=0,
        num_valid_tokens=30,
    )

    # Block-major layout: [0..8192) FP8 data, [8192..8448) 64 x FP32 scales
    data_fp8 = dest[0, : 64 * 128].reshape(64, 128).view(torch.float8_e4m3fn).float()
    scales = dest[0, 64 * 128 : 64 * 132].contiguous().view(torch.float32)
    _assert_exact_power_of_two(scales[:30])
    reconstructed = data_fp8[:30] * scales[:30].unsqueeze(-1)
    cos = torch.nn.functional.cosine_similarity(
        reconstructed.reshape(-1), source[0, 0, :30].float().reshape(-1), dim=0
    )
    assert cos.item() > 0.998
    # Tail rows 30..63 untouched zeros
    assert torch.equal(
        dest[0, 30 * 128 : 64 * 128], torch.zeros(34 * 128, dtype=torch.uint8)
    )
    assert torch.equal(scales[30:], torch.zeros(34))


# ---------------------------------------------------------------------------
# 3. HMA restoration, P<->D pairing (LBNHC / BLNHC, PP1 / PP4, MTP), & handshake
# ---------------------------------------------------------------------------


def _build_p_packed_regions(vcfg, specs: dict[str, MLAAttentionSpec], num_blocks: int):
    groups = upstream_kcu.get_kv_cache_groups(vcfg, specs)
    wire_groups = get_wire_groups(vcfg, groups, specs)
    wire_cfg = build_wire_config(groups, wire_groups, num_blocks)
    compute_cfg = KVCacheConfig(
        num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
    )
    compute_cfg.wire_kv_cache_config = wire_cfg
    plan = WirePlan.build(vcfg, compute_cfg)

    layer_region_ids: dict[str, list[int]] = {}
    block_lens: list[int] = []
    regions: list[SemanticTransferRegion] = []
    for rid, layer_name in enumerate(wire_groups[0].layer_names):
        blen = plan.page_bytes[layer_name]
        layer_region_ids[layer_name] = [rid]
        block_lens.append(blen)
        idx = int(layer_name.split(".")[2])
        regions.append(
            SemanticTransferRegion(
                region_id=rid,
                block_len=blen,
                shared_by=[layer_name],
                layer_indices=[idx],
                group_ids=[0],
                cache_kinds=[cache_kind_from_layer_name(layer_name)],
                identities=[transfer_identity(layer_name)],
                physical_backing_id=rid,
                byte_offset=0,
                block_stride=plan.block_stride,
                kernel_blocks=1,
                block_tokens=64,
                num_blocks=num_blocks,
                identity_groups={transfer_identity(layer_name): [0]},
            )
        )
    region_ids_by_group = [np.arange(len(regions), dtype=np.int64)]
    return layer_region_ids, region_ids_by_group, regions, block_lens


def _build_d_h100_virtual_packed_regions(
    *, layout_name: str, include_mtp: bool, num_blocks: int = 12
):
    vcfg = _make_vllm_config(
        role="kv_consumer", kv_cache_dtype="fp8_ds_mla", layout_name=layout_name
    )
    specs = _make_glm53_specs("h100_fp8_ds_mla", include_mtp=include_mtp)
    groups = upstream_kcu.get_kv_cache_groups(vcfg, specs)
    bytes_per_block = groups[0].kv_cache_spec.page_size_bytes
    cfg_out = upstream_kcu.get_kv_cache_config_from_groups(
        vcfg, groups, num_blocks * bytes_per_block
    )
    assert cfg_out.num_blocks == num_blocks
    # H100 splits into 3 tensors (leader MLA, indexer, shared MLA)
    assert len(cfg_out.kv_cache_tensors) == 3

    backing = torch.empty(cfg_out.kv_cache_tensors[0].size, dtype=torch.uint8)
    kv_caches: dict[str, torch.Tensor] = {}
    flat_specs = cfg_out.kv_cache_groups[0].kv_cache_spec.kv_cache_specs
    for tensor_cfg in cfg_out.kv_cache_tensors:
        for li, lname in enumerate(tensor_cfg.layers):
            sp = flat_specs[lname]
            off = tensor_cfg.offset + li * tensor_cfg.layer_stride
            row_bytes = sp.page_size_bytes // sp.block_size
            kv_caches[lname] = torch.as_strided(
                backing,
                size=(num_blocks, sp.block_size, row_bytes),
                stride=(tensor_cfg.block_stride, row_bytes, 1),
                storage_offset=off,
            )

    assert is_virtual_packed_layout(cfg_out, kv_caches)
    layer_region_ids, region_ids_by_group, regions, _ = build_packed_virtual_layout(
        kv_caches, cfg_out, cfg_out
    )
    block_lens = [r.block_len for r in regions]
    return layer_region_ids, region_ids_by_group, regions, block_lens


@pytest.mark.parametrize("layout_name", ["LBNHC", "BLNHC"])
@pytest.mark.parametrize("include_mtp", [False, True])
def test_glm53_p_packed_pairs_with_h100_virtual_packed_pp1_and_pp4(
    layout_name: str, include_mtp: bool
):
    d_lreg, d_gids, d_regions, d_lens = _build_d_h100_virtual_packed_regions(
        layout_name=layout_name, include_mtp=include_mtp, num_blocks=12
    )
    d_by_id = {r.region_id: r for r in d_regions}

    # Verify PP=4 on BI150 P ("20,20,20,18") -> PP=1 on H100 D ("78")
    pp_parts = [20, 20, 20, 18]
    starts = [0, 20, 40, 60]
    p_split = "20,20,20,18"
    d_split = "78"
    covered_identities: set[str] = set()

    for pp_rank, (start, count) in enumerate(zip(starts, pp_parts)):
        vcfg_p = _make_vllm_config(pp_size=4)
        p_specs = _make_glm53_specs(
            "bi150_bf16",
            layer_range=range(start, start + count),
            include_mtp=(include_mtp and pp_rank == 3),
        )
        p_lreg, p_gids, p_regions, p_lens = _build_p_packed_regions(
            vcfg_p, p_specs, num_blocks=8
        )
        p_by_id = {r.region_id: r for r in p_regions}

        (
            l_by_grp,
            r_by_grp,
            sel_l,
            sel_r,
            pairings,
            inactive,
        ) = select_pp_regions_and_pairings(
            local_pp_split=p_split,
            local_pp_rank=pp_rank,
            local_layer_region_ids=p_lreg,
            local_region_ids_by_group=p_gids,
            remote_pp_split=d_split,
            remote_pp_rank=0,
            remote_layer_region_ids=d_lreg,
            remote_region_ids_by_group=d_gids,
            is_hma_required=True,
            local_transfer_regions=p_regions,
            remote_transfer_regions=d_regions,
            include_final_stage_extra_layers=include_mtp,
        )
        assert not inactive
        assert pairings is not None
        assert len(pairings) == len(p_regions)

        validate_pp_hma_region_lengths(
            local_block_lens=p_lens,
            remote_block_lens=d_lens,
            local_region_ids_by_group=l_by_grp,
            remote_region_ids_by_group=r_by_grp,
            selected_remote_region_ids=sel_r,
            block_size_ratio=1,
            pairings=pairings,
        )

        for pair in pairings:
            lp = p_by_id[pair.local_region_id]
            rp = d_by_id[pair.remote_region_id]
            assert lp.identities == rp.identities
            assert lp.block_len == rp.block_len
            expected_len = 8448 if "indexer_k_cache" in pair.identity else 41984
            assert lp.block_len == expected_len
            covered_identities.add(pair.identity)

        compiled = compile_xfer_plan(
            local_num_blocks=8,
            remote_num_blocks=12,
            local_physical_per_logical=1,
            remote_physical_per_logical=1,
            block_size_ratio=1,
            num_local_fa_regions=len(p_regions),
            num_remote_fa_regions=len(sel_r),
            group_spec_types=(),
            conv_decomp=None,
            local_cumsum=exclusive_cumsum([8] * len(p_regions)),
            remote_cumsum=exclusive_cumsum([12] * len(sel_r)),
            wire_desc_offsets=[i * 8 for i in range(len(p_regions))],
            local_region_page_ratios=[1] * len(p_regions),
            pairings=pairings,
        )
        assert compiled.mode == "pairings"
        assert len(compiled.buckets) == 1

        # Chunk 1 (blocks [2, 3, 4], chunk_offset=2) with D prefix hit (d_start=1)
        p_blks, d_blks = align_push_group_blocks(
            [5, 6, 7],
            [10, 11, 12, 13],
            p_chunk_offset=2,
            d_start_offset=1,
            is_ssm=False,
            req_id="req-glm53",
        )
        assert p_blks == [5, 6, 7]
        assert d_blks == [11, 12, 13]
        desc_pair = compiled.buckets[0].compute_desc_pair(p_blks, d_blks)
        assert desc_pair is not None
        assert len(desc_pair[0]) == len(pairings) * 3
        assert len(desc_pair[1]) == len(pairings) * 3

    expected_total = 101 if include_mtp else 99
    assert len(covered_identities) == expected_total
    if include_mtp:
        assert "78:main_mla" in covered_identities
        assert "78:indexer_k_cache" in covered_identities


def test_glm53_requires_hma_logic_restores_worker_flag(monkeypatch):
    """Both Push (P/D/MultiConnector) and Pull workers restore _is_hma_required."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl import (
        base_worker as pull_bw_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        push_worker as pw_mod,
    )

    vcfg = _make_vllm_config()
    vcfg.kv_transfer_config.get_from_extra_config = (
        lambda k, default=None: vcfg.kv_transfer_config.kv_connector_extra_config.get(
            k, default
        )
    )
    specs = _make_glm53_specs("bi150_bf16", include_mtp=False)
    groups = upstream_kcu.get_kv_cache_groups(vcfg, specs)
    kv_cfg = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups)

    # Confirm the exact upstream pitfall: unwrapped specs all subclass
    # FullAttentionSpec, whereas the group spec UniformTypeKVCacheSpecs does not.
    assert all(isinstance(s, FullAttentionSpec) for s in specs.values())

    class _FakeUpstreamWorker:
        def __init__(self, vllm_config, engine_id, kv_cache_config):
            self.vllm_config = vllm_config
            self.engine_id = engine_id
            self.kv_cache_config = kv_cache_config
            self.kv_transfer_config = vllm_config.kv_transfer_config
            self.use_host_buffer = (
                vllm_config.kv_transfer_config.kv_buffer_device == "cpu"
            )
            # Replicate upstream NixlBaseConnectorWorker: unwrapping
            # UniformTypeKVCacheSpecs sees only MLAAttentionSpec -> False!
            self._is_hma_required = False
            self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
            self.tp_rank = 0
            self.world_size = 1

        def _pop_done_transfers(self, transfers, kind=None):
            return set()

        def _nixl_handshake(self, *args, notif_agents_only=False, **kwargs):
            return {}

    class _TestPushWorker(pw_mod.IluNixlPushConnectorWorkerMixin, _FakeUpstreamWorker):
        pass

    class _TestPullWorker(pull_bw_mod.IluNixlWorkerMixin, _FakeUpstreamWorker):
        pass

    fake_pp = SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(pw_mod, "get_pp_group", lambda: fake_pp)
    monkeypatch.setattr(pw_mod, "_infer_pp_split", lambda _cfg: "78")
    monkeypatch.setattr(pull_bw_mod, "get_pp_group", lambda: fake_pp)
    monkeypatch.setattr(pull_bw_mod, "infer_pp_split", lambda _cfg: "78")
    monkeypatch.setattr(
        pw_mod,
        "get_tp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=1),
        raising=False,
    )

    worker = _TestPushWorker(vcfg, "bi150-p0", kv_cfg)
    assert worker._is_hma_required is True
    assert worker._hetero_cfg.enabled is True
    assert worker._host_staging_producer is True

    # D-side (kv_consumer) with UniformTypeKVCacheSpecs also restores HMA.
    vcfg_d = _make_vllm_config(role="kv_consumer", kv_cache_dtype="fp8_ds_mla")
    vcfg_d.kv_transfer_config.get_from_extra_config = (
        lambda k, default=None: vcfg_d.kv_transfer_config.kv_connector_extra_config.get(
            k, default
        )
    )
    d_specs = _make_glm53_specs("h100_fp8_ds_mla", include_mtp=False)
    d_groups = upstream_kcu.get_kv_cache_groups(vcfg_d, d_specs)
    d_kv_cfg = KVCacheConfig(
        num_blocks=4, kv_cache_tensors=[], kv_cache_groups=d_groups
    )
    d_worker = _TestPushWorker(vcfg_d, "h100-d0", d_kv_cfg)
    assert d_worker._is_hma_required is True
    assert d_worker._is_consumer_role is True
    assert d_worker._hetero_cfg.enabled is True

    # MultiConnector wrapping kv_consumer child under outer kv_both resolves
    # is_consumer=True without misclassifying as producer.
    vcfg_d_multi = _make_vllm_config(
        role="kv_consumer", kv_cache_dtype="fp8_ds_mla", multi_connector=True
    )
    vcfg_d_multi.kv_transfer_config.kv_role = "kv_both"
    vcfg_d_multi.kv_transfer_config.get_from_extra_config = lambda k, default=None: (
        vcfg_d_multi.kv_transfer_config.kv_connector_extra_config.get(k, default)
    )
    d_multi_worker = _TestPushWorker(vcfg_d_multi, "h100-d1", d_kv_cfg)
    assert d_multi_worker._is_consumer_role is True
    assert d_multi_worker._is_hma_required is True

    # Sibling Pull worker restores HMA for UniformTypeKVCacheSpecs too.
    pull_worker = _TestPullWorker(vcfg, "bi150-pull0", kv_cfg)
    assert pull_worker._is_hma_required is True

    # Post-planning mutated cache_config.block_size=256 with HMA pages [64, 256]
    # must pass kv_cache_config to HeteroDtypeConfig so GCD=64 matches decode_bs=64.
    vcfg_mutated = _make_vllm_config(block_size=256)
    vcfg_mutated.kv_transfer_config.kv_connector_extra_config["decode_block_size"] = 64
    vcfg_mutated.kv_transfer_config.get_from_extra_config = lambda k, default=None: (
        vcfg_mutated.kv_transfer_config.kv_connector_extra_config.get(k, default)
    )
    mixed_groups = [
        KVCacheGroupSpec(
            ["model.layers.0.self_attn.attn"],
            MLAAttentionSpec(
                block_size=64, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
            ),
        ),
        KVCacheGroupSpec(
            ["model.layers.1.self_attn.attn"],
            MLAAttentionSpec(
                block_size=256, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
            ),
        ),
    ]
    mixed_cfg = KVCacheConfig(
        num_blocks=4, kv_cache_tensors=[], kv_cache_groups=mixed_groups
    )
    mutated_worker = _TestPushWorker(vcfg_mutated, "bi150-p-gcd", mixed_cfg)
    assert mutated_worker._hetero_cfg.enabled is True
    assert mutated_worker._hetero_cfg.decode_block_size == 64

    # Pure FullAttentionSpec (non-UniformType) without hetero stays False.
    pure_spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    pure_cfg = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["model.layers.0.self_attn.attn"], pure_spec)
        ],
    )
    vcfg_non_hetero = _make_vllm_config(hetero=False)
    vcfg_non_hetero.kv_transfer_config.get_from_extra_config = lambda k, default=None: (
        vcfg_non_hetero.kv_transfer_config.kv_connector_extra_config.get(k, default)
    )
    pure_worker = _TestPushWorker(vcfg_non_hetero, "bi150-p1", pure_cfg)
    assert pure_worker._is_hma_required is False

    # Pure MLAAttentionSpec group with hetero_kv_dtype=True keeps
    # _is_hma_required=False (matching scheduler topology) while enabling
    # semantic region pairing orthogonally on both P and D.
    hetero_pure_worker = _TestPushWorker(vcfg, "bi150-p2", pure_cfg)
    assert hetero_pure_worker._is_hma_required is False
    assert (
        IluNixlPushWorkerMixin._uses_semantic_region_pairing(hetero_pure_worker) is True
    )
    hetero_pure_d = _TestPushWorker(vcfg_d, "h100-d2", pure_cfg)
    assert hetero_pure_d._is_hma_required is False
    assert IluNixlPushWorkerMixin._uses_semantic_region_pairing(hetero_pure_d) is True

    # Non-MLA GQA with _is_hma_required=True must NOT skip TP head-splitting
    # in _remote_transfer_regions.
    gqa_stub = SimpleNamespace(
        _is_hma_required=True,
        _has_mamba=False,
        use_mla=False,
        _hetero_cfg=SimpleNamespace(enabled=False),
        _is_region_replicated=lambda _rid: False,
        _group_spec_types=(FullAttentionSpec,),
        transfer_topo=SimpleNamespace(block_size_ratio=lambda _bs: 1),
        tp_mappings={
            "gqa-d": SimpleNamespace(
                source_ranks_per_group=[[0, 1]],
                rank_offset_factor=1,
            )
        },
        block_len_per_layer=[4096],
    )
    gqa_meta = SimpleNamespace(block_lens=[8192], block_size=64)
    gqa_regions = IluNixlPushWorkerMixin._remote_transfer_regions(
        gqa_stub, "gqa-d", gqa_meta, [0], [0]
    )
    assert gqa_regions == [(0, 2048, 4096)]

    # Disabling hybrid KV cache manager must still raise ValueError for hetero.
    vcfg_disabled_hma = _make_vllm_config(hetero=True)
    vcfg_disabled_hma.scheduler_config.disable_hybrid_kv_cache_manager = True
    vcfg_disabled_hma.kv_transfer_config.get_from_extra_config = (
        lambda k, default=None: (
            vcfg_disabled_hma.kv_transfer_config.kv_connector_extra_config.get(
                k, default
            )
        )
    )
    with pytest.raises(ValueError, match="hybrid KV cache manager"):
        _TestPushWorker(vcfg_disabled_hma, "bi150-p3", kv_cfg)


def test_glm53_hetero_wire_format_tags_ignore_stale_dsv41_env(monkeypatch):
    """Leftover DSV4.1 env vars must not poison P or D (even without ixformer)."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        handshake as hs_mod,
    )

    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "i4g32")
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "int8")

    # Block ixformer completely to replicate H100/H200 Decode nodes and count
    # import attempts so explicit wire-tag paths stay zero-attempt.
    class _BlockIxformer:
        def __init__(self) -> None:
            self.attempts = 0

        def find_spec(self, fullname, path, target=None):
            if fullname == "ixformer" or fullname.startswith("ixformer."):
                self.attempts += 1
                raise ModuleNotFoundError(f"Blocked {fullname}")
            return None

    blocker = _BlockIxformer()
    for mod_name in [
        m for m in sys.modules if m == "ixformer" or m.startswith("ixformer.")
    ]:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [blocker, *sys.meta_path])

    assert resolve_wire_format_tags(
        None, host_staging_producer=True, hetero_enabled=True
    ) == ("none", "legacy")
    assert resolve_wire_format_tags(
        None, host_staging_producer=False, hetero_enabled=True
    ) == ("none", "legacy")

    fake_nixl_bindings = MagicMock()
    monkeypatch.setitem(sys.modules, "nixl._bindings", fake_nixl_bindings)

    def _make_worker_stub(*, role: str, host_staging: bool, hetero: bool):
        vcfg = _make_vllm_config(role=role, hetero=hetero)
        vcfg.model_config.model = "glm-5.3"
        vcfg.model_config.get_total_num_kv_heads = lambda: 1
        vcfg.model_config.get_head_size = lambda: 576
        vcfg.model_config.get_total_num_hidden_layers = lambda: 78
        return SimpleNamespace(
            _host_staging_producer=host_staging,
            _hetero_cfg=SimpleNamespace(
                enabled=hetero,
                decode_cache_dtype="fp8_ds_mla" if hetero else "",
                decode_block_size=64 if (hetero and role != "kv_consumer") else 0,
            ),
            dsv41_layout=None,
            kv_transfer_config=SimpleNamespace(kv_role=role),
            nixl_wrapper=SimpleNamespace(
                nixl_mems={"VRAM": 1},
                get_partial_agent_metadata=lambda *a, **kw: b"meta",
                get_agent_metadata=lambda *a, **kw: b"meta",
            ),
            engine_id="bi150-p0" if role != "kv_consumer" else "h100-d0",
            device_id=0,
            _worker_device_id=0,
            kv_caches_base_addr={
                "bi150-p0": {0: [4096]},
                "h100-d0": {0: [8192]},
            },
            tp_rank=0,
            pp_rank=0,
            pp_split="78",
            num_blocks=4,
            block_len_per_layer=[41984],
            block_stride_per_layer=[41984],
            kv_cache_layout="LBNHC",
            host_buffer_kv_cache_layout="LBNHC",
            use_host_buffer=host_staging,
            block_size=64,
            _mamba_ssm_size=(0, 0),
            backend_name="FLASHMLA_SPARSE",
            _physical_blocks_per_logical_kv_block=1,
            nixl_memory_type="DRAM" if host_staging else "VRAM",
            layer_region_ids={"model.layers.0.self_attn.attn": [0]},
            region_ids_by_group=[np.asarray([0], dtype=np.int64)],
            transfer_regions=[],
            packed_block_stride=41984 if host_staging else 0,
            _virtual_packed_regions=not host_staging,
            compat_hash=None,
            enforce_compat_hash=True,
            _is_hma_required=True,
            _handshake_uses_pp_tuple_protocol=False,
            vllm_config=vcfg,
            _wire_plan=None,
            _group_spec_types=(),
            _advertised_block_size=lambda: 64,
            _wire_cache_dtype=lambda: "fp8_ds_mla",
            _is_predictable_empty_producer=lambda: False,
            transfer_topo=SimpleNamespace(handshake_target_ranks=lambda _tp: [0]),
            _registration_stages=lambda _pp, _split: [0],
            _validate_wire_compatibility=lambda meta: (
                HandshakeMixin._validate_wire_compatibility(
                    SimpleNamespace(
                        _hetero_cfg=SimpleNamespace(
                            enabled=hetero,
                            decode_cache_dtype="fp8_ds_mla" if hetero else "",
                        )
                    ),
                    meta,
                )
            ),
        )

    # 1) Both P and D compute compat_hash & advertise none/legacy without ixformer.
    p_stub = _make_worker_stub(role="kv_producer", host_staging=True, hetero=True)
    p_stub.compat_hash = RegistrationMixin._compute_push_compat_hash(p_stub)
    RegistrationMixin._set_push_handshake_metadata(p_stub)
    assert p_stub.xfer_handshake_metadata.main_kv_format == "none"
    assert p_stub.xfer_handshake_metadata.indexer_kv_layout == "legacy"

    d_stub = _make_worker_stub(role="kv_consumer", host_staging=False, hetero=True)
    d_stub.compat_hash = RegistrationMixin._compute_push_compat_hash(d_stub)
    RegistrationMixin._set_push_handshake_metadata(d_stub)
    assert d_stub.xfer_handshake_metadata.main_kv_format == "none"
    assert d_stub.xfer_handshake_metadata.indexer_kv_layout == "legacy"

    # 2) Real HandshakeMixin._fetch_and_validate_handshake succeeds on both P and D
    #    despite stale DSV4.1 env vars and missing ixformer.
    encoded_d_payload = msgspec.msgpack.encode(d_stub.xfer_handshake_metadata)
    encoded_p_payload = msgspec.msgpack.encode(p_stub.xfer_handshake_metadata)

    def _fake_zmq_ctx(reply_bytes: bytes):
        class _FakeSock:
            def setsockopt(self, *_args):
                pass

            def send(self, _msg):
                pass

            def recv(self):
                return reply_bytes

        @contextlib.contextmanager
        def _cm(*_args, **_kwargs):
            yield _FakeSock()

        return _cm

    monkeypatch.setattr(hs_mod, "zmq_ctx", _fake_zmq_ctx(encoded_d_payload))
    fetched_on_p = HandshakeMixin._fetch_and_validate_handshake(
        p_stub, "127.0.0.1", 12345, 1, "h100-d0", remote_pp_size=1, remote_pp_split="78"
    )
    assert len(fetched_on_p) == 1
    assert fetched_on_p[0][3].engine_id == "h100-d0"

    monkeypatch.setattr(hs_mod, "zmq_ctx", _fake_zmq_ctx(encoded_p_payload))
    fetched_on_d = HandshakeMixin._fetch_and_validate_handshake(
        d_stub,
        "127.0.0.1",
        12346,
        1,
        "bi150-p0",
        remote_pp_size=1,
        remote_pp_split="78",
    )
    assert len(fetched_on_d) == 1
    assert fetched_on_d[0][3].engine_id == "bi150-p0"

    # 3) Real IluNixlPushWorkerMixin.add_remote_agent passes wire-tag validation
    #    and hits early return when remote_key is already registered.
    p_stub._remote_agents = {"h100-d0": {0: "agent-d0"}}
    agent_name = IluNixlPushWorkerMixin.add_remote_agent(
        p_stub, fetched_on_p[0][3], remote_tp_rank=0, remote_tp_size=1
    )
    assert agent_name == "agent-d0"

    # Explicit local wire tags must not call resolve_wire_format_tags or trigger
    # any ixformer import attempt even when vllm_config carries a compressed-KV
    # policy and VLLM_ILU_COMPRESSED_KV_FORMAT is set.
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.dsv41 import (
        validate_wire_format_tags,
    )

    monkeypatch.setenv("VLLM_ILU_COMPRESSED_KV_FORMAT", "i4g32")
    glm5_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["Glm5NextForCausalLM"],
            hf_text_config=SimpleNamespace(model_type="glm5_next"),
            hf_config=SimpleNamespace(model_type="glm5_next"),
        )
    )
    assert (
        validate_wire_format_tags(
            None,
            remote_engine_id="peer-d0",
            remote_main_kv_format="none",
            remote_indexer_kv_layout="legacy",
            local_main_kv_format="none",
            local_indexer_kv_layout="legacy",
            vllm_config=glm5_cfg,
        )
        is False
    )
    monkeypatch.delenv("VLLM_ILU_COMPRESSED_KV_FORMAT", raising=False)
    assert blocker.attempts == 0

    # 4) Homogeneous non-DSV4.1 model also ignores stale VLLM_ILU_DS41_* env
    #    vars without importing ixformer, while still catching mismatched
    #    VLLM_ILU_INDEXER_KV_DTYPE=int8 against a "legacy" peer.
    monkeypatch.setenv("VLLM_ILU_DS41_INDEXER_KV_LAYOUT", "split")
    homo_vcfg = _make_vllm_config(role="kv_consumer", hetero=False)
    assert resolve_wire_format_tags(None, hetero_enabled=False) == (
        "none",
        "legacy_int8",
    )
    assert resolve_compat_format_factors(homo_vcfg, hetero_enabled=False) == {
        "glm_indexer_kv_dtype": "int8_page_grouped_132b_v1"
    }
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    assert resolve_wire_format_tags(None, hetero_enabled=False) == ("none", "legacy")
    assert resolve_compat_format_factors(homo_vcfg, hetero_enabled=False) == {}
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "int8")
    non_hetero_stub = _make_worker_stub(
        role="kv_consumer", host_staging=False, hetero=False
    )
    non_hetero_stub.compat_hash = p_stub.compat_hash
    non_hetero_stub.xfer_handshake_metadata = IluNixlPushHandshakePayload(
        mtp_depth=0,
        compatibility_hash=p_stub.compat_hash,
        agent_metadata_bytes=b"",
    )
    monkeypatch.setattr(hs_mod, "zmq_ctx", _fake_zmq_ctx(encoded_p_payload))
    with pytest.raises(RuntimeError, match="indexer KV layout mismatch"):
        HandshakeMixin._fetch_and_validate_handshake(
            non_hetero_stub,
            "127.0.0.1",
            12346,
            1,
            "bi150-p0",
            remote_pp_size=1,
            remote_pp_split="78",
        )


def test_glm53_model_isolation_and_quant_guards():
    """Verify cross-model guards, spec cleanup, and boundary edge cases."""
    # 1) _main_fp8_656_wire_spec clears block_stride_alignment and rejects tps > 1.
    bf16_aligned = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
        block_stride_alignment=1152,
    )
    wire = _to_wire_spec(bf16_aligned, "model.layers.0.self_attn.attn")
    assert wire.block_stride_alignment is None
    assert wire.storage_block_size is None
    assert wire.page_size_bytes == 41984

    compressed_576 = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
        tokens_per_state=2,
    )
    with pytest.raises(ValueError, match="Unsupported MLA cache"):
        _to_wire_spec(compressed_576, "model.layers.0.self_attn.attn")

    # 2) prefer_v41=True takes precedence over prefer_unaligned_indexer=True.
    v41_idx = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        cache_role=SparseCacheRole.INDEXER,
    )
    v41_wire = _indexer_wire_spec(
        v41_idx, prefer_v41=True, prefer_unaligned_indexer=True
    )
    assert v41_wire.alignment == 64

    # 3) Model-declared wire dialect registry accepts registered models and
    #    fails closed on unsupported / unknown model types (including *_text /
    #    *_vl variants), while homogeneous mode skips dialect resolution.
    for ok_model, expected_dialect in (
        ("glm_moe_dsa", WIRE_DIALECT_DS_MLA_656),
        ("GLM_MOE_DSA", WIRE_DIALECT_DS_MLA_656),
        ("deepseek_v32", WIRE_DIALECT_DS_MLA_656),
        ("deepseek_v41", WIRE_DIALECT_DSV41_584),
        ("deepseek_v4", WIRE_DIALECT_DSV4_584),
    ):
        ok_vcfg = _make_vllm_config()
        ok_vcfg.model_config.hf_config.model_type = ok_model
        ok_vcfg.model_config.hf_text_config.model_type = ok_model
        assert _resolve_fp8_wire_dialect(ok_vcfg) == expected_dialect

    for bad_model_type in (
        "glm_loop",
        "glm_loop_text",
        "hy_v4",
        "hy_v4_vl",
        "hy_v4_flash",
        "unknown_future_model",
    ):
        bad_vcfg = _make_vllm_config()
        bad_vcfg.model_config.hf_config.model_type = bad_model_type
        bad_vcfg.model_config.hf_text_config.model_type = bad_model_type
        specs = _make_glm53_specs("bi150_bf16", layer_range=[0])
        groups = upstream_kcu.get_kv_cache_groups(bad_vcfg, specs)
        with pytest.raises(ValueError, match=bad_model_type):
            get_wire_groups(bad_vcfg, groups, specs)
        # Homogeneous mode skips wire dialect resolution cleanly.
        homo_bad_vcfg = _make_vllm_config(hetero=False)
        homo_bad_vcfg.model_config.hf_config.model_type = bad_model_type
        homo_bad_vcfg.model_config.hf_text_config.model_type = bad_model_type
        assert len(get_wire_groups(homo_bad_vcfg, groups, specs)) == len(groups)

    # Model-side explicit config declaration and custom policy registration.
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.wire_dialect_policy import (
        FP8WireDialectPolicy,
        register_fp8_wire_dialect_policy,
        unregister_fp8_wire_dialect_policy,
    )

    declared_vcfg = _make_vllm_config()
    declared_vcfg.model_config.hf_config.model_type = "custom_declared_mla"
    declared_vcfg.model_config.hf_text_config.model_type = "custom_declared_mla"
    declared_vcfg.model_config.hf_text_config.fp8_wire_dialect = WIRE_DIALECT_DS_MLA_656
    assert _resolve_fp8_wire_dialect(declared_vcfg) == WIRE_DIALECT_DS_MLA_656
    declared_vcfg.model_config.hf_text_config.fp8_wire_dialect = "invalid_dialect"
    with pytest.raises(ValueError, match="Invalid model-declared fp8_wire_dialect"):
        _resolve_fp8_wire_dialect(declared_vcfg)

    reg_vcfg = _make_vllm_config()
    reg_vcfg.model_config.hf_config.model_type = "custom_registered_mla"
    reg_vcfg.model_config.hf_text_config.model_type = "custom_registered_mla"
    register_fp8_wire_dialect_policy(
        FP8WireDialectPolicy(
            name="test_custom_registered_mla",
            matches=lambda cfg: (
                getattr(
                    getattr(cfg, "model_config", None), "hf_text_config", None
                ).model_type
                == "custom_registered_mla"
            ),
            dialect=WIRE_DIALECT_DS_MLA_656,
        )
    )
    try:
        assert _resolve_fp8_wire_dialect(reg_vcfg) == WIRE_DIALECT_DS_MLA_656
    finally:
        unregister_fp8_wire_dialect_policy("test_custom_registered_mla")
    with pytest.raises(ValueError, match="custom_registered_mla"):
        _resolve_fp8_wire_dialect(reg_vcfg)

    # 3b) resolve_compute_scales resolves _k_scale fallback and keeps explicit scales.
    fp8_layer = "model.layers.0.self_attn.attn"
    fp8_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=640,
        dtype=torch.uint8,
        cache_dtype_str="fp8",
    )
    fp8_plan = _build_single_layer_plan(fp8_layer, fp8_spec, num_blocks=2)
    k_scale_t = torch.tensor([0.05], dtype=torch.float32)
    scale_vcfg = SimpleNamespace(
        compilation_config=SimpleNamespace(
            static_forward_context={
                fp8_layer: SimpleNamespace(
                    _k_scale=k_scale_t, _fp8_kv_scale_frozen=False
                )
            }
        )
    )
    resolved = resolve_compute_scales(
        scale_vcfg,
        fp8_plan,
        {fp8_layer: torch.zeros((2, 1, 64, 640), dtype=torch.uint8)},
    )
    assert resolved[fp8_layer] is k_scale_t
    explicit_t = torch.tensor([0.02], dtype=torch.float32)
    resolved_explicit = resolve_compute_scales(
        scale_vcfg,
        fp8_plan,
        {fp8_layer: torch.zeros((2, 1, 64, 640), dtype=torch.uint8)},
        kv_cache_scales={fp8_layer: explicit_t},
    )
    assert resolved_explicit[fp8_layer] is explicit_t

    # 4) FP8 132B SparseCacheRole.INDEXER (e.g. HY-V4) must NOT be bitcast as INT8.
    fp8_idx_layer = "model.layers.0.self_attn.indexer.k_cache"
    fp8_idx_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    fp8_idx_plan = _build_single_layer_plan(fp8_idx_layer, fp8_idx_spec, num_blocks=2)
    with pytest.raises(ValueError, match="Refusing to transcode uint8 head_size=132"):
        quantize_layer(
            fp8_idx_plan,
            fp8_idx_layer,
            torch.zeros((2, 1, 64, 132), dtype=torch.uint8),
            torch.zeros((1, 8448), dtype=torch.uint8),
            torch.tensor([0], dtype=torch.int64),
            first_page=0,
            num_valid_tokens=64,
        )

    # 5) QUANT_PACK_DS_MLA_656 / QUANT_PACK_GLM_FP8_640 edge cases:
    #    - num_valid_tokens=0 / first_page past valid tokens leaves dest untouched
    #    - non-positive _k_scale clamped to 1e-12 (no negative scale / NaN)
    #    - subpage_ratio != 1 fails closed
    main_layer = "model.layers.0.self_attn.attn"
    bf16_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
    )
    bf16_plan = _build_single_layer_plan(main_layer, bf16_spec, num_blocks=2)
    sentinel_dest = torch.full((1, 41984), 7, dtype=torch.uint8)
    quantize_layer(
        bf16_plan,
        main_layer,
        torch.ones((2, 1, 64, 576), dtype=torch.bfloat16),
        sentinel_dest,
        torch.tensor([0], dtype=torch.int64),
        first_page=1,
        num_valid_tokens=64,
    )
    assert torch.all(sentinel_dest == 7)

    # Non-prefix first_page=1 with 81 valid tokens -> 17 valid rows written
    dest_partial = torch.zeros((1, 41984), dtype=torch.uint8)
    src_bf16 = torch.randn((2, 1, 64, 576), dtype=torch.bfloat16)
    quantize_layer(
        bf16_plan,
        main_layer,
        src_bf16,
        dest_partial,
        torch.tensor([1], dtype=torch.int64),
        first_page=1,
        num_valid_tokens=81,
    )
    rows_partial = dest_partial[0].reshape(64, 656)
    _, scales_p, rope_p = _dequant_ds_mla_656_rows(rows_partial[:17])
    _assert_exact_power_of_two(scales_p)
    assert torch.equal(
        rope_p.view(torch.uint16), src_bf16[1, 0, :17, 512:576].view(torch.uint16)
    )
    assert torch.equal(rows_partial[17:], torch.zeros_like(rows_partial[17:]))

    # Non-positive _k_scale clamped to 1e-12
    fp8_640_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=640,
        dtype=torch.uint8,
        cache_dtype_str="fp8",
    )
    fp8_640_plan = _build_single_layer_plan(main_layer, fp8_640_spec, num_blocks=2)
    dest_clamp = torch.zeros((1, 41984), dtype=torch.uint8)
    quantize_layer(
        fp8_640_plan,
        main_layer,
        torch.ones((2, 1, 64, 640), dtype=torch.uint8),
        dest_clamp,
        torch.tensor([0], dtype=torch.int64),
        first_page=0,
        num_valid_tokens=4,
        source_scales=torch.tensor([-0.5], dtype=torch.float32),
    )
    nope_c, scales_c, _ = _dequant_ds_mla_656_rows(dest_clamp[0].reshape(64, 656)[:4])
    _assert_exact_power_of_two(scales_c)
    assert torch.isfinite(nope_c).all()
    assert torch.all(nope_c >= 0)

    # subpage_ratio != 1 fails closed for 656B main packer
    bad_ratio_plan = WirePlan(
        wire_config=bf16_plan.wire_config,
        block_stride=bf16_plan.block_stride,
        page_bytes=bf16_plan.page_bytes,
        target_page_bytes=bf16_plan.target_page_bytes,
        page_ratios=bf16_plan.page_ratios,
        byte_offset=bf16_plan.byte_offset,
        quant_kind=bf16_plan.quant_kind,
        compute_specs=bf16_plan.compute_specs,
        wire_specs=bf16_plan.wire_specs,
        layer_to_group=bf16_plan.layer_to_group,
        group_layers=bf16_plan.group_layers,
        decode_block_size=32,
    )
    with pytest.raises(ValueError, match="subpage_ratio=1"):
        quantize_layer(
            bad_ratio_plan,
            main_layer,
            src_bf16,
            dest_partial,
            torch.tensor([0], dtype=torch.int64),
            first_page=0,
            num_valid_tokens=64,
        )

    # Indexer vectorized CPU path with subpage_ratio == 2 + strided destination
    idx_layer = "model.layers.0.self_attn.indexer.k_cache"
    idx_128_spec = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        cache_role=SparseCacheRole.INDEXER,
    )
    vcfg_128 = _make_vllm_config(block_size=128)
    vcfg_128.kv_transfer_config.kv_connector_extra_config["decode_block_size"] = 128
    idx_128_groups = [KVCacheGroupSpec([idx_layer], idx_128_spec)]
    idx_128_wire = get_wire_groups(vcfg_128, idx_128_groups, {idx_layer: idx_128_spec})
    idx_128_wcfg = build_wire_config(idx_128_groups, idx_128_wire, 2)
    idx_128_ccfg = KVCacheConfig(
        num_blocks=2, kv_cache_tensors=[], kv_cache_groups=idx_128_groups
    )
    idx_128_ccfg.wire_kv_cache_config = idx_128_wcfg
    idx_128_plan = WirePlan.build(vcfg_128, idx_128_ccfg)
    idx_sub2_plan = WirePlan(
        wire_config=idx_128_plan.wire_config,
        block_stride=idx_128_plan.block_stride,
        page_bytes=idx_128_plan.page_bytes,
        target_page_bytes=idx_128_plan.target_page_bytes,
        page_ratios=idx_128_plan.page_ratios,
        byte_offset=idx_128_plan.byte_offset,
        quant_kind=idx_128_plan.quant_kind,
        compute_specs=idx_128_plan.compute_specs,
        wire_specs=idx_128_plan.wire_specs,
        layer_to_group=idx_128_plan.layer_to_group,
        group_layers=idx_128_plan.group_layers,
        decode_block_size=64,
    )
    src_idx_128 = torch.randn((2, 1, 128, 128), dtype=torch.bfloat16)
    scratch_sub2 = torch.zeros(2 * 20000, dtype=torch.uint8)
    dest_sub2 = torch.as_strided(
        scratch_sub2, size=(1, 16896), stride=(20000, 1), storage_offset=64
    )
    quantize_layer(
        idx_sub2_plan,
        idx_layer,
        src_idx_128,
        dest_sub2,
        torch.tensor([1], dtype=torch.int64),
        first_page=0,
        num_valid_tokens=80,
    )
    # Subpage 0 (tokens 0..63) full; subpage 1 (tokens 64..79) has 16 valid tokens.
    sp0_data = dest_sub2[0, : 64 * 128].reshape(64, 128).view(torch.float8_e4m3fn)
    sp0_scales = dest_sub2[0, 64 * 128 : 8448].contiguous().view(torch.float32)
    _assert_exact_power_of_two(sp0_scales)
    cos_sp0 = torch.nn.functional.cosine_similarity(
        (sp0_data.float() * sp0_scales.unsqueeze(-1)).reshape(-1),
        src_idx_128[1, 0, :64].float().reshape(-1),
        dim=0,
    )
    assert cos_sp0.item() > 0.998
    sp1 = dest_sub2[0, 8448:16896]
    sp1_data = sp1[: 64 * 128].reshape(64, 128).view(torch.float8_e4m3fn)
    sp1_scales = sp1[64 * 128 : 8448].contiguous().view(torch.float32)
    _assert_exact_power_of_two(sp1_scales[:16])
    cos_sp1 = torch.nn.functional.cosine_similarity(
        (sp1_data[:16].float() * sp1_scales[:16].unsqueeze(-1)).reshape(-1),
        src_idx_128[1, 0, 64:80].float().reshape(-1),
        dim=0,
    )
    assert cos_sp1.item() > 0.998
    assert torch.equal(
        sp1_data[16:].view(torch.uint8), torch.zeros((48, 128), dtype=torch.uint8)
    )
    assert torch.equal(sp1_scales[16:], torch.zeros(48))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/CoreX GPU")
def test_glm53_triton_kernels_match_cpu_reference_on_gpu():
    """Verify GPU Triton kernels match CPU reference packers on strided scratch."""
    torch.manual_seed(123)
    device = torch.device("cuda")

    # 1) QUANT_PACK_DS_MLA_656
    main_layer = "model.layers.0.self_attn.attn"
    bf16_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
    )
    bf16_plan = _build_single_layer_plan(main_layer, bf16_spec, num_blocks=2)
    src_bf16 = torch.randn((2, 1, 64, 576), dtype=torch.bfloat16) * 2.0
    ids = torch.tensor([1, 0], dtype=torch.int64)
    unit_stride = 41984 + 8448
    cpu_scratch = torch.zeros(2 * unit_stride, dtype=torch.uint8)
    gpu_scratch = torch.zeros(2 * unit_stride, dtype=torch.uint8, device=device)
    cpu_dst = torch.as_strided(cpu_scratch, (2, 41984), (unit_stride, 1))
    gpu_dst = torch.as_strided(gpu_scratch, (2, 41984), (unit_stride, 1))
    quantize_layer(bf16_plan, main_layer, src_bf16, cpu_dst, ids, 0, 81)
    quantize_layer(
        bf16_plan, main_layer, src_bf16.to(device), gpu_dst, ids.to(device), 0, 81
    )
    assert torch.equal(gpu_dst.cpu(), cpu_dst)

    # 2) QUANT_PACK_GLM_FP8_640
    fp8_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=640,
        dtype=torch.uint8,
        cache_dtype_str="fp8",
    )
    fp8_plan = _build_single_layer_plan(main_layer, fp8_spec, num_blocks=2)
    k_scale = torch.tensor([0.03], dtype=torch.float32)
    nope_u8 = (
        torch.clamp(src_bf16[:, 0, :, :512].float() / k_scale, -448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    rope_u8 = (
        src_bf16[:, 0, :, 512:576].contiguous().view(torch.uint8).reshape(2, 64, 128)
    )
    src_640 = torch.cat((nope_u8, rope_u8), dim=-1).unsqueeze(1)
    cpu_dst.zero_()
    gpu_dst.zero_()
    quantize_layer(
        fp8_plan, main_layer, src_640, cpu_dst, ids, 0, 81, source_scales=k_scale
    )
    quantize_layer(
        fp8_plan,
        main_layer,
        src_640.to(device),
        gpu_dst,
        ids.to(device),
        0,
        81,
        source_scales=k_scale.to(device),
    )
    assert torch.equal(gpu_dst.cpu(), cpu_dst)

    # Scale device mismatch fails closed
    with pytest.raises(ValueError, match="scale device mismatch"):
        quantize_layer(
            fp8_plan,
            main_layer,
            src_640.to(device),
            gpu_dst,
            ids.to(device),
            0,
            81,
            source_scales=k_scale,
        )

    # 3) QUANT_INDEXER
    idx_layer = "model.layers.0.self_attn.indexer.k_cache"
    idx_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        cache_role=SparseCacheRole.INDEXER,
    )
    idx_plan = _build_single_layer_plan(idx_layer, idx_spec, num_blocks=2)
    src_idx = torch.randn((2, 1, 64, 128), dtype=torch.bfloat16) * 2.0
    cpu_idx_dst = torch.zeros((2, 8448), dtype=torch.uint8)
    gpu_idx_dst = torch.zeros((2, 8448), dtype=torch.uint8, device=device)
    quantize_layer(idx_plan, idx_layer, src_idx, cpu_idx_dst, ids, 0, 81)
    quantize_layer(
        idx_plan, idx_layer, src_idx.to(device), gpu_idx_dst, ids.to(device), 0, 81
    )
    assert torch.equal(gpu_idx_dst.cpu(), cpu_idx_dst)

    # 4) QUANT_PACK_GLM_INT8_624
    int8_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=624,
        dtype=torch.uint8,
        cache_dtype_str="int8_glm_dsa",
        block_stride_alignment=2496,
    )
    int8_plan = _build_single_layer_plan(main_layer, int8_spec, num_blocks=2)
    packed_624, _, _ = _pack_glm_int8_624_rows(
        src_bf16[:, 0, :, :512], src_bf16[:, 0, :, 512:576]
    )
    src_624 = packed_624.unsqueeze(1)
    cpu_dst.zero_()
    gpu_dst.zero_()
    quantize_layer(int8_plan, main_layer, src_624, cpu_dst, ids, 0, 81)
    quantize_layer(
        int8_plan, main_layer, src_624.to(device), gpu_dst, ids.to(device), 0, 81
    )
    assert torch.equal(gpu_dst.cpu(), cpu_dst)

    # 5) QUANT_INDEXER (132B INT8 -> 132B FP8)
    int8_idx_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        cache_dtype_str="int8_indexer",
        cache_role=SparseCacheRole.INDEXER,
    )
    int8_idx_plan = _build_single_layer_plan(idx_layer, int8_idx_spec, num_blocks=2)
    packed_idx, _ = _pack_int8_indexer_132b_blocks(src_idx[:, 0])
    src_int8_idx = packed_idx.unsqueeze(1)
    cpu_idx_dst.zero_()
    gpu_idx_dst.zero_()
    quantize_layer(int8_idx_plan, idx_layer, src_int8_idx, cpu_idx_dst, ids, 0, 81)
    quantize_layer(
        int8_idx_plan,
        idx_layer,
        src_int8_idx.to(device),
        gpu_idx_dst,
        ids.to(device),
        0,
        81,
    )
    assert torch.equal(gpu_idx_dst.cpu(), cpu_idx_dst)


def test_glm53_handshake_negative_controls():
    # 1) wire_cache_dtype mismatch raises RuntimeError
    worker = SimpleNamespace(
        _hetero_cfg=SimpleNamespace(enabled=True, decode_cache_dtype="fp8_ds_mla")
    )
    bad_meta = IluNixlPushAgentMetadata(
        engine_id="wrong-d",
        agent_metadata=b"",
        device_id=0,
        kv_caches_base_addr=[],
        num_blocks=4,
        block_lens=[],
        block_strides=[],
        kv_cache_layout="LBNHC",
        block_size=64,
        ssm_sizes=(0, 0),
        attn_backend_name="FLASHMLA_SPARSE",
        physical_blocks_per_logical_kv_block=1,
        wire_cache_dtype="bfloat16",
    )
    with pytest.raises(RuntimeError, match="Heterogeneous dtype wire mismatch"):
        HandshakeMixin._validate_wire_compatibility(worker, bad_meta)

    # 2) Accidental 576B-aligned indexer (8640B) vs H100 8448B fails length check
    p_lreg, p_gids, p_regions, _ = _build_p_packed_regions(
        _make_vllm_config(),
        _make_glm53_specs("bi150_bf16", layer_range=[0]),
        num_blocks=4,
    )
    d_lreg, d_gids, d_regions, d_lens = _build_d_h100_virtual_packed_regions(
        layout_name="LBNHC", include_mtp=False, num_blocks=4
    )
    l_by_grp, r_by_grp, _, sel_r, pairings, _ = select_pp_regions_and_pairings(
        local_pp_split="78",
        local_pp_rank=0,
        local_layer_region_ids=p_lreg,
        local_region_ids_by_group=p_gids,
        remote_pp_split="78",
        remote_pp_rank=0,
        remote_layer_region_ids=d_lreg,
        remote_region_ids_by_group=d_gids,
        is_hma_required=True,
        local_transfer_regions=p_regions,
        remote_transfer_regions=d_regions,
    )
    wrong_p_lens = [41984, 8640]  # 8640 instead of 8448
    with pytest.raises(AssertionError, match="region size must match"):
        validate_pp_hma_region_lengths(
            local_block_lens=wrong_p_lens,
            remote_block_lens=d_lens,
            local_region_ids_by_group=l_by_grp,
            remote_region_ids_by_group=r_by_grp,
            selected_remote_region_ids=sel_r,
            block_size_ratio=1,
            pairings=pairings,
        )


def test_wire_format_tags_and_compat_factors_follow_compressed_kv_policy(monkeypatch):
    """Verify connector wire tags & compat factors follow compressed_kv_policy.

    Covers:
    1) GLM5Next matched only by ``architectures`` (non-standard ``model_type``),
    2) GLM5Next matched by standard ``model_type="glm5_next"``,
    3) Non-target model (``glm_moe_dsa``) ignoring stale ``VLLM_ILU_DS41_*`` envs,
    4) Hetero wire mode always speaking ``("none", "legacy")`` and ``{}``.
    """
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_GLM_DSA_INT8_KV", raising=False)
    monkeypatch.delenv("VLLM_ILU_DS41_INDEXER_KV_LAYOUT", raising=False)

    arch_only_glm5 = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["Glm5NextForCausalLM"],
            hf_text_config=SimpleNamespace(model_type="custom_glm_alias"),
            hf_config=SimpleNamespace(model_type="custom_glm_alias"),
        )
    )
    model_type_glm5 = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=[],
            hf_text_config=SimpleNamespace(model_type="glm5_next"),
            hf_config=SimpleNamespace(model_type="glm5_next"),
        )
    )
    glm_dsa_cfg = _make_vllm_config(role="kv_consumer", hetero=False)

    # Stale legacy DS41 env must not enable GLM5Next or GLM-5.3.
    monkeypatch.delenv("VLLM_ILU_COMPRESSED_KV_FORMAT", raising=False)
    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "i4g32")
    monkeypatch.setenv("VLLM_ILU_DS41_INDEXER_KV_LAYOUT", "split")
    for cfg in (arch_only_glm5, model_type_glm5, glm_dsa_cfg):
        assert resolve_wire_format_tags(
            None, hetero_enabled=False, vllm_config=cfg
        ) == ("none", "legacy")
        assert resolve_compat_format_factors(cfg, hetero_enabled=False) == {}

    # Explicit generic compressed KV switch applies via compressed_kv_policy for
    # both architecture-only and model_type GLM5Next configs, while hetero mode
    # keeps wire tags neutral.
    from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
        main_kv_format_factors,
        main_kv_format_for_config,
    )

    monkeypatch.setenv("VLLM_ILU_COMPRESSED_KV_FORMAT", "i4g32")
    for cfg in (arch_only_glm5, model_type_glm5):
        assert resolve_wire_format_tags(
            None, hetero_enabled=False, vllm_config=cfg
        ) == ("i4g32", "legacy")
        factors = resolve_compat_format_factors(cfg, hetero_enabled=False)
        assert factors == main_kv_format_factors(main_kv_format_for_config(cfg))
        assert factors["compressed_kv_format"] == "i4g32"
        assert resolve_wire_format_tags(None, hetero_enabled=True, vllm_config=cfg) == (
            "none",
            "legacy",
        )
        assert resolve_compat_format_factors(cfg, hetero_enabled=True) == {}

    # Non-target glm_moe_dsa still stays clean (no compressed_kv_policy match).
    assert resolve_wire_format_tags(
        None, hetero_enabled=False, vllm_config=glm_dsa_cfg
    ) == ("none", "legacy")
    assert resolve_compat_format_factors(glm_dsa_cfg, hetero_enabled=False) == {}

    # Shared model-side GLM INT8 compat factors match across both dsv41.py and
    # compressed_kv.format_factors(), while hetero mode keeps skipping them.
    from vllm_iluvatar.models.deepseek_v41.compressed_kv import format_factors
    from vllm_iluvatar.models.glm_moe_dsa.kv_compatibility import (
        glm_dsa_int8_compat_factors,
    )

    monkeypatch.setenv("VLLM_ILU_GLM_DSA_INT8_KV", "1")
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "int8")
    expected_glm_factors = glm_dsa_int8_compat_factors()
    assert expected_glm_factors == {
        "glm_dsa_int8_kv": "i8g64_624b_v1",
        "glm_indexer_kv_dtype": "int8_page_grouped_132b_v1",
    }
    assert (
        resolve_compat_format_factors(glm_dsa_cfg, hetero_enabled=False)
        == expected_glm_factors
    )
    assert resolve_compat_format_factors(glm_dsa_cfg, hetero_enabled=True) == {}
    dsv41_factors = format_factors(None)
    for k, v in expected_glm_factors.items():
        assert dsv41_factors[k] == v


def test_glm53_int8_indexer_rejects_multi_kernel_page_blocks():
    """Packed 132B INT8 indexer hetero transcoding must fail closed on >64-token
    scheduled blocks or multi-kernel-page views, while 64-token pages preserve
    exact per-token values across block boundaries and partial tails (#108960)."""
    layer = "model.layers.0.self_attn.indexer.k_cache"

    # 1) Planning & wire spec reject 128/256-token packed 132B INT8 indexer specs.
    for bad_bs in (128, 256):
        bad_spec = MLAAttentionSpec(
            block_size=bad_bs,
            num_kv_heads=1,
            head_size=132,
            dtype=torch.uint8,
            cache_dtype_str="int8_indexer",
            cache_role=SparseCacheRole.INDEXER,
        )
        with pytest.raises(ValueError, match="single 64-token kernel page"):
            _to_wire_spec(bad_spec, layer)

        bad_vcfg = _make_vllm_config(block_size=bad_bs)
        specs = {layer: bad_spec}
        groups = upstream_kcu.get_kv_cache_groups(bad_vcfg, specs)
        with pytest.raises(ValueError, match="single 64-token kernel page"):
            get_wire_groups(bad_vcfg, groups, specs)

        # Direct quantize_layer call with a bypassed WirePlan also fails closed.
        bad_wire = MLAAttentionSpec(
            block_size=bad_bs,
            num_kv_heads=1,
            head_size=132,
            dtype=torch.uint8,
            state_content_bytes=132,
            cache_role=SparseCacheRole.INDEXER,
        )
        bad_plan = SimpleNamespace(
            quant_kind={layer: QUANT_INDEXER},
            compute_specs={layer: bad_spec},
            wire_specs={layer: bad_wire},
            page_bytes={layer: bad_bs * 132},
            target_page_bytes={layer: bad_bs * 132},
            page_ratios={layer: 1},
            decode_block_size=bad_bs,
            wire_config=SimpleNamespace(num_blocks=2),
        )
        src = torch.zeros((2, bad_bs, 132), dtype=torch.uint8)
        dst = torch.zeros((2, bad_bs * 132), dtype=torch.uint8)
        with pytest.raises(ValueError, match="single 64-token kernel page"):
            quantize_layer(
                bad_plan, layer, src, dst, torch.tensor([0, 1]), 0, bad_bs + 1
            )

    # 2) Multi-kernel-page cache tensor view (shape[0] = num_blocks * 2) fails closed.
    ok_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        cache_dtype_str="int8_indexer",
        cache_role=SparseCacheRole.INDEXER,
    )
    ok_plan = _build_single_layer_plan(layer, ok_spec, num_blocks=2)
    split_view_src = torch.zeros((4, 32, 132), dtype=torch.uint8)
    dst_64 = torch.zeros((2, 64 * 132), dtype=torch.uint8)
    with pytest.raises(ValueError, match="1:1 manager-block to 64-token kernel-page"):
        quantize_layer(
            ok_plan, layer, split_view_src, dst_64, torch.tensor([0, 1]), 0, 65
        )

    # 3) Single 64-token kernel page transcoding matches independent per-token
    #    values across the 63/64 boundary and leaves partial tail rows untouched.
    torch.manual_seed(2026)
    k_bf16 = torch.randn(2, 64, 128, dtype=torch.bfloat16) * 1.5
    # Distinct sentinel values at token 0, 63 (end of page 0), and 64 (start of page 1).
    k_bf16[0, 0].fill_(0.5)
    k_bf16[0, 63].fill_(1.0)
    k_bf16[1, 0].fill_(2.0)
    packed_src, ref_deq = _pack_int8_indexer_132b_blocks(k_bf16)
    dst_64.zero_()
    quantize_layer(ok_plan, layer, packed_src, dst_64, torch.tensor([0, 1]), 0, 65)

    def _dequant_fp8_idx_page(page_u8: torch.Tensor) -> torch.Tensor:
        fp8_vals = (
            page_u8[: 64 * 128].view(torch.float8_e4m3fn).float().reshape(64, 128)
        )
        scales = page_u8[64 * 128 : 64 * 132].contiguous().view(torch.float32)
        return fp8_vals * scales.unsqueeze(-1)

    got_p0 = _dequant_fp8_idx_page(dst_64[0])
    got_p1 = _dequant_fp8_idx_page(dst_64[1])
    assert torch.allclose(got_p0[0], ref_deq[0, 0], atol=0.1, rtol=0.1)
    assert torch.allclose(got_p0[63], ref_deq[0, 63], atol=0.15, rtol=0.1)
    assert torch.allclose(got_p1[0], ref_deq[1, 0], atol=0.25, rtol=0.1)
    # Token 65..127 (rows 1..63 of block 1) must remain untouched zeros.
    assert torch.equal(
        dst_64[1, 128 : 64 * 128], torch.zeros(63 * 128, dtype=torch.uint8)
    )
    assert torch.equal(
        dst_64[1, 64 * 128 + 4 :], torch.zeros(63 * 4, dtype=torch.uint8)
    )
