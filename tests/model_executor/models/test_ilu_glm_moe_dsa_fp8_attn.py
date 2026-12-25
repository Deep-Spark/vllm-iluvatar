# SPDX-License-Identifier: Apache-2.0
"""GLM DSA FP8 packed MLA tests for scale, cache layout and dispatch."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import ixformer.inference.functions as ixf_ops
import pytest
import torch

from vllm_iluvatar.models.glm_moe_dsa import attention as attn_mod
from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
    IluFlashMLASparseBackend,
)


@pytest.fixture(autouse=True)
def _clear_fp8_scale_cache():
    attn_mod._load_glm_dsa_fp8_kv_scale_table.cache_clear()
    yield
    attn_mod._load_glm_dsa_fp8_kv_scale_table.cache_clear()


def test_backend_supports_bf16_and_fp8_packed_head_sizes():
    assert IluFlashMLASparseBackend.get_supported_head_sizes() == [576, 624, 640]


def test_resolve_fp8_kv_scale_global_env_float(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", "0.03125")
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", "")

    scale, source = attn_mod._resolve_glm_dsa_fp8_kv_scale(
        "model.layers.3.self_attn.attn"
    )

    assert scale == pytest.approx(0.03125)
    assert source == "VLLM_ILU_GLM_DSA_FP8_KV_SCALE"


def test_resolve_fp8_kv_scale_json_table_prefers_prefix(tmp_path, monkeypatch):
    path = tmp_path / "scales.json"
    path.write_text(
        json.dumps(
            {
                "model.layers.1.self_attn.attn": {"kv": 0.02},
                "layers.2.self_attn.attn": 0.04,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", "")
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(path))

    scale1, source1 = attn_mod._resolve_glm_dsa_fp8_kv_scale(
        "model.layers.1.self_attn.attn"
    )
    scale2, source2 = attn_mod._resolve_glm_dsa_fp8_kv_scale(
        "model.layers.2.self_attn.attn"
    )

    assert scale1 == pytest.approx(0.02)
    assert source1.endswith("model.layers.1.self_attn.attn")
    assert scale2 == pytest.approx(0.04)
    assert source2.endswith("layers.2.self_attn.attn")


def test_resolve_fp8_kv_scale_missing_json_key_falls_back(tmp_path, monkeypatch):
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({"other.layer": 0.1}), encoding="utf-8")
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", "")
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(path))

    scale, source = attn_mod._resolve_glm_dsa_fp8_kv_scale(
        "model.layers.0.self_attn.attn"
    )

    assert scale is None
    assert source == "online_amax_missing_json_key"


def test_resolve_fp8_kv_scale_online_default(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", "")
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", "")

    scale, source = attn_mod._resolve_glm_dsa_fp8_kv_scale(
        "model.layers.0.self_attn.attn"
    )

    assert scale is None
    assert source == "online_amax"


@pytest.mark.parametrize(
    "raw", ["0", "-1", "NaN", "inf", "-inf", "1e-50", "1e-39", "1e-14", "1e39", "bad"]
)
def test_fp8_kv_scale_rejects_invalid_override(monkeypatch, raw):
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", raw)
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", "")
    with pytest.raises(ValueError, match="VLLM_ILU_GLM_DSA_FP8_KV_SCALE"):
        attn_mod._resolve_glm_dsa_fp8_kv_scale("model.layers.0.self_attn.attn")


@pytest.mark.parametrize(
    "raw",
    [
        True,
        0,
        -0.1,
        1e-50,
        1e-14,
        {"kv": 1e-14},
        1e39,
        {"kv": False},
        {"kv": None},
        {"kv": "nan"},
        {"kv": "inf"},
        {"kv": 10**400},
    ],
)
def test_fp8_kv_scale_rejects_invalid_table_entry(tmp_path, raw):
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({"layers.0": 0.1, "layers.1": raw}), encoding="utf-8")
    with pytest.raises(
        ValueError, match=r"VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH.*layers\.1"
    ):
        attn_mod._load_glm_dsa_fp8_kv_scale_table(str(path))


def test_load_fp8_kv_scale_table_rejects_bad_shape(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")

    with pytest.raises(ValueError, match="expected a JSON object"):
        attn_mod._load_glm_dsa_fp8_kv_scale_table(str(path))


def _sparse_mla_stub(*, num_heads: int, use_fp8: bool, prefix: str):
    """Minimal stand-in that exercises get_kv_cache_spec / fp8 dispatch flags."""
    mla = object.__new__(attn_mod.IluGlmMoeDsaSparseMLA)
    mla.num_heads = num_heads
    mla.head_size = 576
    mla.use_fp8_attn = use_fp8
    mla.kv_cache_dtype = "fp8" if use_fp8 else "bfloat16"
    mla.is_index_group_leader = False
    mla.hisparse_cache = None
    mla._fp8_q_heads = (
        attn_mod._GLM_DSA_FP8_Q_HEADS
        if num_heads > 32
        else max(16, (num_heads + 15) // 16 * 16)
    )
    mla.prefix = prefix
    return mla


def test_fp8_kv_cache_spec_uses_640_uint8_rows():
    mla = _sparse_mla_stub(
        num_heads=8, use_fp8=True, prefix="model.layers.0.self_attn.attn"
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=64),
        model_config=SimpleNamespace(),
    )

    spec = mla.get_kv_cache_spec(vllm_config)

    assert spec.head_size == attn_mod._GLM_DSA_FP8_ROW_BYTES == 640
    assert spec.dtype == torch.uint8
    assert spec.cache_dtype_str == "fp8"
    assert spec.num_kv_heads == 1


def test_bf16_kv_cache_spec_keeps_576_latent(monkeypatch):
    mla = _sparse_mla_stub(
        num_heads=8, use_fp8=False, prefix="model.layers.0.self_attn.attn"
    )
    monkeypatch.setattr(
        attn_mod,
        "kv_cache_dtype_str_to_dtype",
        lambda *_args, **_kwargs: torch.bfloat16,
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=64, cache_dtype="bfloat16"),
        model_config=SimpleNamespace(),
    )

    spec = mla.get_kv_cache_spec(vllm_config)

    assert spec.head_size == 576
    assert spec.dtype == torch.bfloat16


@pytest.mark.parametrize(
    ("num_heads", "expect_q_heads"),
    [
        (8, 16),  # TP8 local heads, 16-aligned for DSV4
        (32, 32),
        (64, 64),  # fmha 64-head tile
    ],
)
def test_fp8_q_heads_padding(num_heads, expect_q_heads):
    mla = _sparse_mla_stub(
        num_heads=num_heads,
        use_fp8=True,
        prefix="model.layers.0.self_attn.attn",
    )

    assert mla._fp8_q_heads == expect_q_heads


def test_maybe_init_fp8_kv_scale_freezes_from_amax(monkeypatch):
    mla = _sparse_mla_stub(
        num_heads=8, use_fp8=True, prefix="model.layers.0.self_attn.attn"
    )
    mla._fp8_kv_scale_frozen = False
    mla._k_scale = torch.full((1,), 1.0, dtype=torch.float32)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    kv_c = torch.full((4, 512), 89.6, dtype=torch.float32)  # 89.6/448 = 0.2
    mla._maybe_init_fp8_kv_scale(kv_c)

    assert mla._fp8_kv_scale_frozen is True
    assert float(mla._k_scale.item()) == pytest.approx(0.2)


def test_fp8_kv_scale_matches_native_minimum():
    floor = torch.tensor(1e-12, dtype=torch.float32)
    above = torch.nextafter(floor, torch.ones_like(floor))
    below = torch.nextafter(floor, torch.zeros_like(floor))
    for value in (1e-12, floor.item(), above.item()):
        assert attn_mod._checked_fp8_kv_scale(str(value), "test") == value
    with pytest.raises(ValueError, match="KV scale"):
        attn_mod._checked_fp8_kv_scale(below.item(), "test")


@pytest.mark.parametrize("amax", [torch.finfo(torch.float32).tiny, 4.48e-12])
@pytest.mark.parametrize("loop", [False, True])
def test_online_kv_scale_does_not_freeze_underflow(monkeypatch, amax, loop):
    from vllm_iluvatar.models.glm_loop.attention import GlmLoopSparseMLA

    cls = GlmLoopSparseMLA if loop else attn_mod.IluGlmMoeDsaSparseMLA
    mla = object.__new__(cls)
    mla.prefix = "model.layers.0.self_attn.attn"
    mla._fp8_kv_scale_frozen = False
    mla._k_scale = torch.ones(1, dtype=torch.float32)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    mla._maybe_init_fp8_kv_scale(torch.full((1, 512), amax))
    assert not mla._fp8_kv_scale_frozen
    assert mla._k_scale.item() == 1.0
    mla._maybe_init_fp8_kv_scale(torch.full((1, 512), 7.0))
    assert mla._fp8_kv_scale_frozen
    assert mla._k_scale.item() == 7.0 / 448


def test_maybe_init_fp8_kv_scale_skips_during_capture(monkeypatch):
    mla = _sparse_mla_stub(
        num_heads=8, use_fp8=True, prefix="model.layers.0.self_attn.attn"
    )
    mla._fp8_kv_scale_frozen = False
    mla._k_scale = torch.full((1,), 1.0, dtype=torch.float32)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    mla._maybe_init_fp8_kv_scale(torch.ones(2, 512))

    assert mla._fp8_kv_scale_frozen is False
    assert float(mla._k_scale.item()) == pytest.approx(1.0)


@pytest.mark.parametrize("slots, expected", [([-1, -1], None), ([-1, 7], 0.2)])
def test_fp8_scale_ignores_dummy_and_padding_slots(monkeypatch, slots, expected):
    mla = _sparse_mla_stub(
        num_heads=8, use_fp8=True, prefix="model.layers.0.self_attn.attn"
    )
    mla._fp8_kv_scale_frozen = False
    mla._k_scale = torch.ones(1, dtype=torch.float32)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # Nonzero dummy projections must not freeze the scale; an invalid row
    # with a much larger magnitude must not dominate real-token calibration.
    kv_c = torch.tensor([[4480.0] * 512, [89.6] * 512])
    mla._maybe_init_fp8_kv_scale(kv_c, torch.tensor(slots))
    assert mla._fp8_kv_scale_frozen is (expected is not None)
    assert mla._k_scale.item() == pytest.approx(1.0 if expected is None else expected)


@pytest.mark.parametrize("pcp_size", [1, 2])
@pytest.mark.parametrize("slots", [[-1, -1], [-1, 7]])
def test_forward_fp8_calibration_filters_invalid_slots(monkeypatch, pcp_size, slots):
    mla = _sparse_mla_stub(num_heads=1, use_fp8=True, prefix="attn")
    mla.qk_nope_head_dim = mla.kv_lora_rank = mla.v_head_dim = 512
    mla.qk_rope_head_dim = 64
    mla.use_rms_rope_fp8_kv_fusion = False
    mla._fp8_kv_scale_frozen = False
    mla._k_scale = torch.ones(1)
    mla.kv_cache = torch.zeros(1, 64, 640, dtype=torch.uint8)
    mla.rotary_emb = lambda positions, q, k: (q, k)
    mla._k_up_proj = lambda q: q
    mla._decode_prepare_enabled = False
    mla._v_up_proj = lambda x: x
    mla._sparse_mla_kernel_fp8 = lambda q, *args: torch.zeros(len(q), 1, 512)
    metadata = SimpleNamespace(
        num_actual_tokens=2,
        pcp_world_size=pcp_size,
        num_decode_tokens=2,
        slot_mapping=torch.tensor(slots * pcp_size),
        block_size=64,
    )
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"attn": metadata}),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(attn_mod.ixf_ops, "glm_dsa_fp8_kv_insert", Mock())
    mla.forward(
        torch.zeros(2, 1, 576),
        torch.tensor([[4480.0] * 512, [89.6] * 512]),
        torch.zeros(2, 64),
        torch.arange(2),
    )
    expected = 0.2 if slots[1] >= 0 else 1.0
    assert mla._k_scale.item() == pytest.approx(expected)
    assert mla._fp8_kv_scale_frozen is (slots[1] >= 0)


@pytest.mark.parametrize("mirror,rows", [(False, 2), (True, 2), (False, 1)])
def test_hisparse_glm_write_and_mixed_attend(monkeypatch, mirror, rows):
    mla = _sparse_mla_stub(num_heads=16, use_fp8=True, prefix="attn")
    mla.qk_nope_head_dim = mla.kv_lora_rank = mla.v_head_dim = 512
    mla.qk_rope_head_dim = 64
    mla.use_rms_rope_fp8_kv_fusion = True
    mla._decode_prepare_enabled = mla._fp8_kv_scale_frozen = True
    mla._k_scale = torch.ones(1)
    mla.kv_cache = torch.empty(0)
    mla.rotary_emb = Mock(side_effect=lambda pos, q, k: (q + 1, k + 1))
    mla._k_up_proj = mla._v_up_proj = lambda x: x
    mla._sparse_mla_kernel_fp8 = Mock(side_effect=lambda q, *args, **kwargs: q)
    mla.hisparse_read_enabled = lambda: True
    primary = torch.zeros((1, 64, 640), dtype=torch.uint8)
    secondary = torch.zeros_like(primary)
    slots = torch.tensor([3, 4])[:rows]
    mirror_slots = torch.tensor([7, 8])[:rows]
    cache = SimpleNamespace(
        runtime=SimpleNamespace(is_group_leader=False),
        view=SimpleNamespace(cache=primary),
        dummy_batch=False,
        write_target=lambda *_: (primary, slots, rows),
        mirror_write_target=Mock(
            return_value=(secondary, mirror_slots) if mirror else None
        ),
        finish_kv_update=Mock(),
    )
    mla.hisparse_cache = cache
    metadata = SimpleNamespace(
        num_actual_tokens=2,
        pcp_world_size=1,
        num_decode_tokens=1,
        slot_mapping=torch.tensor([0, 1]),
        block_size=64,
    )
    monkeypatch.setattr(
        attn_mod, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata)
    )
    monkeypatch.setattr(attn_mod, "is_ivcore30", lambda: True)
    packed = (torch.arange(2), torch.arange(2) + 5)
    ops = Mock()
    ops.rms_norm.side_effect = lambda x, *_: x + 2
    ops.glm_dsa_prepare.return_value = packed
    monkeypatch.setattr(attn_mod, "ixf_ops", ops)
    q = torch.zeros((2, 16, 576), dtype=torch.bfloat16)
    mla.forward(
        q,
        q.new_zeros((2, 512)),
        q.new_zeros((2, 64)),
        torch.arange(2),
        q.new_ones(512),
        1e-6,
    )
    cache.finish_kv_update.assert_called_once()
    cache.mirror_write_target.assert_called_once_with(rows)
    fused = not mirror and rows == 2
    if fused:
        mla.rotary_emb.assert_not_called()
        ops.glm_dsa_prepare.assert_called_once()
        assert ops.glm_dsa_prepare.call_args.args[5] is primary
        assert ops.glm_dsa_prepare.call_args.args[6] is slots
        ops.glm_dsa_fp8_kv_insert.assert_not_called()
    else:
        mla.rotary_emb.assert_called_once()
        ops.rms_norm.assert_called_once()
        ops.glm_dsa_prepare.assert_not_called()
        ops.fused_glm_dsa_rmsnorm_rope_fp8_kv_insert.assert_not_called()
        writes = ops.glm_dsa_fp8_kv_insert.call_args_list
        assert len(writes) == 1 + int(mirror)
        assert writes[0].args[2] is primary and writes[0].args[3] is slots
        assert writes[0].args[0].size(0) == rows
        assert torch.all(writes[0].args[0] == 2)
        assert torch.all(writes[0].args[1] == 1)
        if mirror:
            assert writes[1].args[2] is secondary and writes[1].args[3] is mirror_slots
            assert writes[1].args[1] is writes[0].args[1]
    calls = mla._sparse_mla_kernel_fp8.call_args_list
    assert len(calls) == 2
    for i, mode in enumerate(("decode", "prefill")):
        assert calls[i].kwargs == {"hisparse": mode, "topk_offset": i}
        assert calls[i].args[2] is primary
        if fused:
            for actual, expected in zip(calls[i].args[4], packed):
                torch.testing.assert_close(actual, expected[i : i + 1])
        else:
            assert calls[i].args[4] is None


@pytest.mark.parametrize("skip", [True, False])
def test_hisparse_glm_topk_ready_including_reuse(monkeypatch, skip):
    layer = Mock()
    layer.skip_topk = skip
    layer.q_lora_rank = layer.kv_lora_rank = layer.qk_rope_head_dim = 1
    layer.num_local_heads = layer.qk_head_dim = 1
    layer.fused_qkv_a_proj.output_padding_size = 0
    layer.fused_qkv_a_proj.return_value = (torch.zeros(2, 3),)
    layer.q_b_proj.return_value = (torch.ones(2, 1),)
    layer.o_proj.return_value = (torch.ones(2, 1),)
    layer.mla_attn.use_rms_rope_fp8_kv_fusion = False
    layer.mla_attn._decode_prepare_enabled = False
    ready = Mock()
    monkeypatch.setattr(attn_mod, "_fuse_q_a_norm_quant", lambda *args: None)
    monkeypatch.setattr(attn_mod, "can_reuse_fp8_gemv_quant", lambda *args: False)
    monkeypatch.setattr(attn_mod, "notify_logical_topk_ready_if_hisparse", ready)
    attn_mod.IluGlmMoeDsaMLAAttention.forward(layer, torch.arange(2), torch.ones(2, 1))
    ready.assert_called_once_with(layer.mla_attn)
    assert layer.indexer.call_count == int(not skip)
    assert layer.topk_convert_cache.invalidate.call_count == int(not skip)


@pytest.mark.parametrize("fail_warmup", [False, True])
@pytest.mark.parametrize("pcp_size", [1, 2])
def test_worker_warmup_calibration_scope(monkeypatch, fail_warmup, pcp_size):
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    mla = _sparse_mla_stub(
        num_heads=8, use_fp8=True, prefix="model.layers.0.self_attn.attn"
    )
    mla._fp8_kv_scale_frozen = False
    mla._k_scale = torch.ones(1, dtype=torch.float32)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    kv = torch.full((2, 512), 89.6)
    slots = torch.tensor([0, 1])  # V2 warmup can use valid slots.

    def warmup(self):
        mla._maybe_init_fp8_kv_scale(kv, slots)
        assert not mla._fp8_kv_scale_frozen
        assert mla._k_scale.item() == pytest.approx(1.0)
        if fail_warmup:
            raise RuntimeError("warmup failed")
        return "ready"

    monkeypatch.setattr(Worker, "compile_or_warm_up_model", warmup)
    worker = object.__new__(IluWorker)
    worker.parallel_config = SimpleNamespace(prefill_context_parallel_size=pcp_size)
    worker.model_runner = SimpleNamespace(model=SimpleNamespace(modules=lambda: [mla]))
    if fail_warmup:
        with pytest.raises(RuntimeError, match="warmup failed"):
            worker.compile_or_warm_up_model()
    else:
        assert worker.compile_or_warm_up_model() == "ready"
    mla._maybe_init_fp8_kv_scale(kv, slots)
    assert mla._fp8_kv_scale_frozen
    assert mla._k_scale.item() == pytest.approx(0.2)


def _make_sparse_mla(
    monkeypatch,
    *,
    env_enabled=True,
    use_fp8_attn=True,
    scale_frozen=True,
    op_available=None,
    num_heads=64,
    pcp_size=1,
    max_batched_tokens=8192,
):
    """Exercise the actual constructor, including TP1's 64 local heads."""
    monkeypatch.setenv(
        "VLLM_ILU_GLM_DSA_RMS_ROPE_FP8_KV", "1" if env_enabled else "0"
    )
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", "0.02" if scale_frozen else "")
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", "")
    monkeypatch.setattr(
        attn_mod,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context={}),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=max_batched_tokens),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=pcp_size, decode_context_parallel_size=1
            ),
        ),
    )
    if op_available is not None:
        native = SimpleNamespace()
        if op_available:
            native.fused_glm_dsa_rmsnorm_rope_fp8_kv_insert = object()
        monkeypatch.setattr(torch.ops, "_ixformer_C", native)
    mla = attn_mod.IluGlmMoeDsaSparseMLA(
        num_heads=num_heads,
        scale=1 / 16,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        q_lora_rank=2048,
        kv_lora_rank=512,
        kv_b_proj=None,
        rotary_emb=torch.nn.Identity(),
        topk_indices_buffer=None,
        cache_config=SimpleNamespace(cache_dtype="fp8" if use_fp8_attn else "bfloat16"),
        prefix="model.layers.0.self_attn.attn",
    )
    return mla


@pytest.mark.parametrize("limit", [1, 65535, 65536])
@pytest.mark.parametrize("available", [True, False])
def test_prefill_q_pack_slot_capacity(monkeypatch, limit, available):
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_PREPARE_FUSION", "0")
    monkeypatch.setattr(attn_mod, "is_ivcore30", lambda: True)
    native = (
        SimpleNamespace(glm_dsa_prepare=object()) if available else SimpleNamespace()
    )
    monkeypatch.setattr(torch.ops, "_ixformer_C", native)
    mla = _make_sparse_mla(monkeypatch, max_batched_tokens=limit, env_enabled=False)
    slots = mla._prefill_q_pack_no_kv_slots
    if not available:
        assert slots is None
        return
    assert slots.shape == (min(limit, 65535),)
    assert slots.device == mla._k_scale.device and slots.dtype == torch.long
    assert (slots == -1).all()
    assert "_prefill_q_pack_no_kv_slots" not in mla.state_dict()


@pytest.mark.parametrize(
    ("env_enabled", "use_fp8", "frozen", "op_ok", "num_heads", "expect"),
    [
        (True, True, True, True, 8, True),
        (True, True, True, True, 16, True),
        (True, True, True, True, 32, True),
        (True, True, True, True, 64, True),
        (True, True, True, True, 4, False),
        (True, True, False, True, 8, False),
        (True, False, True, True, 8, False),
        (False, True, True, True, 8, False),
        (True, True, True, False, 8, False),
    ],
)
def test_rms_rope_fp8_kv_fusion_arm_matrix(
    monkeypatch, env_enabled, use_fp8, frozen, op_ok, num_heads, expect
):
    assert (
        _make_sparse_mla(
            monkeypatch=monkeypatch,
            env_enabled=env_enabled,
            use_fp8_attn=use_fp8,
            scale_frozen=frozen,
            op_available=op_ok,
            num_heads=num_heads,
        ).use_rms_rope_fp8_kv_fusion
        is expect
    )


def test_wrapper_skips_external_kv_rmsnorm_when_fusion_armed():
    """Mirror IluGlmMoeDsaMLAAttention forward branch: fusion skips external RMS."""
    called = {"norm": False, "mla": None}

    class _Norm:
        weight = torch.ones(512)
        variance_epsilon = 1e-6

        def __call__(self, *_args, **_kwargs):
            called["norm"] = True
            raise AssertionError("external kv_a_layernorm must be skipped")

    class _MlaAttn:
        use_rms_rope_fp8_kv_fusion = True

        def __call__(self, q, kv, k_pe, positions, kv_rms_weight=None, kv_rms_eps=None):
            called["mla"] = (
                kv_rms_weight is kv_a_layernorm.weight,
                kv_rms_eps == kv_a_layernorm.variance_epsilon,
                kv is kv_a,
            )
            return torch.zeros(1, 8)

    kv_a_layernorm = _Norm()
    mla_attn = _MlaAttn()
    kv_a = torch.randn(2, 512)
    q = torch.randn(2, 8, 576)
    k_pe = torch.randn(2, 64)
    positions = torch.arange(2)

    if mla_attn.use_rms_rope_fp8_kv_fusion:
        out = mla_attn(
            q,
            kv_a,
            k_pe,
            positions,
            kv_a_layernorm.weight,
            kv_a_layernorm.variance_epsilon,
        )
    else:
        kv_a_layernorm(kv_a)
        out = None
    assert out is not None
    assert called["norm"] is False
    assert called["mla"] == (True, True, True)


@pytest.mark.parametrize("enabled", [False, True])
def test_online_scale_enables_fusion_only_after_real_calibration(monkeypatch, enabled):
    mla = _make_sparse_mla(monkeypatch, scale_frozen=False, env_enabled=enabled)
    assert not mla.use_rms_rope_fp8_kv_fusion
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    mla._maybe_init_fp8_kv_scale(torch.ones(2, 512))
    assert not mla._fp8_kv_scale_frozen
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    mla._maybe_init_fp8_kv_scale(torch.zeros(2, 512))
    assert not mla._fp8_kv_scale_frozen
    mla._maybe_init_fp8_kv_scale(torch.full((2, 512), 2.0))
    assert mla._fp8_kv_scale_frozen
    assert mla.use_rms_rope_fp8_kv_fusion == enabled
    torch.testing.assert_close(mla._k_scale, torch.tensor([2 / 448]))


@torch.inference_mode()
def test_tp1_kv_fusion_forward_and_graph(monkeypatch, cuda_device):
    mla = _make_sparse_mla(monkeypatch).to(cuda_device)
    assert mla.use_rms_rope_fp8_kv_fusion
    tokens = 8
    gen = torch.Generator().manual_seed(47)
    q_src = torch.randn(tokens, 64, 256, generator=gen).bfloat16().to(cuda_device)
    # Preserve the strided views produced by fused_qkv_a_proj.
    latent = torch.randn(tokens, 2624, generator=gen).bfloat16().to(cuda_device)
    kv = latent[:, 2048:2560]
    k_src = latent[:, 2560:]
    weight = torch.randn(512, generator=gen).bfloat16().to(cuda_device)
    angles = torch.randn(16, 32, generator=gen)
    cos_sin = torch.cat((angles.cos(), angles.sin()), -1).bfloat16().to(cuda_device)
    slots = torch.tensor([3, 0, -1, 7, 5, 9, 2, 12], device=cuda_device)
    positions = torch.arange(tokens, device=cuda_device)
    mla.kv_cache = torch.full((4, 4, 640), 123, dtype=torch.uint8, device=cuda_device)
    mla.rotary_emb._match_cos_sin_cache_dtype = lambda q: cos_sin
    mla.rotary_emb.forward = Mock(side_effect=AssertionError("split RoPE called"))
    mla._k_up_proj = lambda q: torch.zeros(tokens, 64, 512, device=cuda_device)
    mla._v_up_proj = lambda x: x[..., :256]
    mla._sparse_mla_kernel_fp8 = lambda q, *a: q
    metadata = SimpleNamespace(
        num_actual_tokens=tokens,
        num_decode_tokens=0,
        slot_mapping=slots,
        block_size=4,
        pcp_world_size=1,
    )
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={mla.prefix: metadata}),
    )
    q, k = q_src.clone(), k_src.clone()
    q_ref, k_ref, cache_ref = q_src.clone(), k_src.clone(), mla.kv_cache.clone()
    ixf_ops.fused_glm_dsa_rmsnorm_rope_fp8_kv_insert(
        q_ref[..., 192:],
        k_ref,
        kv,
        weight,
        1e-6,
        cache_ref,
        slots,
        positions,
        cos_sin,
        mla._k_scale,
        4,
        backend="torch",
    )
    # Any accidental split norm/cache call must fail, even when its numerical
    # result would match the fused path.
    monkeypatch.setattr(
        ixf_ops, "rms_norm", Mock(side_effect=AssertionError("split norm"))
    )
    monkeypatch.setattr(
        ixf_ops,
        "glm_dsa_fp8_kv_insert",
        Mock(side_effect=AssertionError("split cache insert")),
    )
    mla(q, kv, k, positions, weight, 1e-6)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = mla(q, kv, k, positions, weight, 1e-6)
    for _ in range(2):
        q.copy_(q_src)
        k.copy_(k_src)
        mla.kv_cache.fill_(123)
        graph.replay()
        torch.testing.assert_close(q, q_ref, atol=0.01, rtol=0.01)
        torch.testing.assert_close(k, k_ref, atol=0.01, rtol=0.01)
        assert torch.equal(mla.kv_cache, cache_ref)
        assert output.shape == (tokens, 64 * 256)


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("tokens", [1, 17, 129])
@torch.inference_mode()
def test_prefill_q_pack_matches_split_ops(monkeypatch, cuda_device, heads, tokens):
    """Pack Q with negative slots, then insert the normalized KV exactly once."""
    if not attn_mod.is_ivcore30():
        pytest.skip("GLM DSA prefill Q packing requires ivcore30")
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_PREPARE_FUSION", "0")
    mla = _make_sparse_mla(
        monkeypatch, num_heads=heads, max_batched_tokens=tokens, env_enabled=False
    ).to(cuda_device)
    gen = torch.Generator(device=cuda_device).manual_seed(47)

    def rand(*shape):
        return torch.randn(
            shape, generator=gen, device=cuda_device, dtype=torch.bfloat16
        )

    # A quarter turn gives an exact BF16 reference for interleaved RoPE.
    def rotate(x):
        return torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)

    q, k, kv = rand(tokens, heads, 256), rand(tokens, 64), rand(tokens, 512)
    projected = rand(heads, tokens, 512).transpose(0, 1)
    positions = torch.arange(tokens, device=cuda_device)
    slots = positions.flip(0)
    metadata = SimpleNamespace(
        num_actual_tokens=tokens,
        num_prefills=1,
        num_decode_tokens=0,
        pcp_world_size=1,
        block_size=64,
        slot_mapping=slots,
    )
    monkeypatch.setattr(
        attn_mod, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata)
    )
    cos_sin = q.new_zeros((tokens, 64))
    cos_sin[:, 32:] = 1
    mla.rotary_emb._match_cos_sin_cache_dtype = lambda q: cos_sin
    mla._k_up_proj = lambda q: projected
    mla._v_up_proj = lambda x: x[..., :256]
    mla._sparse_mla_kernel_fp8 = Mock(side_effect=lambda q, *args: q)
    mla.kv_cache = q.new_full(((tokens + 63) // 64, 64, 640), 91, dtype=torch.uint8)
    expected_kv = mla.kv_cache.clone()
    packed = q.new_empty((tokens, heads, 640), dtype=torch.uint8)
    scales = q.new_empty((tokens, heads), dtype=torch.float32)
    ixf_ops.glm_dsa_fp8_q_pack(
        projected.contiguous(), rotate(q[..., 192:]), packed, scales
    )
    ixf_ops.glm_dsa_fp8_kv_insert(
        kv, rotate(k).unsqueeze(1), expected_kv, slots, mla._k_scale, 64
    )
    prepare = ixf_ops.glm_dsa_prepare

    def check_prepare(*args, **kwargs):
        assert (args[6] == -1).all()
        result = prepare(*args, **kwargs)
        assert (mla.kv_cache == 91).all()
        return result

    monkeypatch.setattr(ixf_ops, "glm_dsa_prepare", check_prepare)
    mla(q, kv, k, positions, prefill_q_pack_weight=rand(512))
    prepared = mla._sparse_mla_kernel_fp8.call_args.args[4]
    assert prepared is not None
    torch.testing.assert_close(prepared, (packed, scales), atol=0, rtol=0)
    assert torch.equal(mla.kv_cache, expected_kv)


@pytest.mark.parametrize("frozen", [False, True])
def test_pcp_never_arms_local_kv_fusion(monkeypatch, frozen):
    mla = _make_sparse_mla(
        monkeypatch, pcp_size=2, scale_frozen=frozen, op_available=True
    )
    assert not mla.use_rms_rope_fp8_kv_fusion
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    mla._maybe_init_fp8_kv_scale(torch.full((2, 512), 2.0), torch.tensor([0, 1]))
    assert mla._fp8_kv_scale_frozen
    assert not mla.use_rms_rope_fp8_kv_fusion


@pytest.mark.parametrize("heads", [8, 16, 32, 48, 64])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("use_fp8", [False, True])
def test_decode_prepare_head_support(monkeypatch, heads, enabled, use_fp8):
    from vllm import envs as opt

    monkeypatch.setattr(opt, "VLLM_ILU_GLM_DSA_PREPARE_FUSION", enabled)
    monkeypatch.setattr(attn_mod, "is_ivcore30", lambda: True)
    mla = _make_sparse_mla(
        monkeypatch, num_heads=heads, use_fp8_attn=use_fp8, env_enabled=False
    )
    assert mla._decode_prepare_enabled == (
        enabled and use_fp8 and heads in (16, 32, 64)
    )


@pytest.mark.parametrize("all_padding", [False, True])
def test_online_scale_ignores_nonzero_warmup_and_padding(monkeypatch, all_padding):
    mla = _make_sparse_mla(monkeypatch, scale_frozen=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    kv = torch.stack([torch.full((512,), 100.0), torch.full((512,), 2.0)])
    slots = torch.tensor([-1, -1 if all_padding else 0])
    mla._maybe_init_fp8_kv_scale(kv, slots)
    if all_padding:
        assert not mla._fp8_kv_scale_frozen
        # A later real request still performs calibration.
        mla._maybe_init_fp8_kv_scale(kv[1:], torch.tensor([0]))
    assert mla._fp8_kv_scale_frozen
    torch.testing.assert_close(mla._k_scale, torch.tensor([2 / 448]))


@pytest.mark.parametrize("fail_warmup", [False, True])
@pytest.mark.parametrize("initially_enabled", [False, True])
def test_worker_warmup_preserves_calibration_state(
    monkeypatch, fail_warmup, initially_enabled
):
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    target = _make_sparse_mla(monkeypatch, scale_frozen=False)
    draft = _make_sparse_mla(monkeypatch, scale_frozen=False)
    target._fp8_kv_scale_calibration_enabled = initially_enabled
    draft._fp8_kv_scale_calibration_enabled = not initially_enabled
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    kv = torch.full((2, 512), 2.0)
    slots = torch.tensor([0, 1])

    def warmup(self):
        for layer in (target, draft):
            assert not layer._fp8_kv_scale_calibration_enabled
            layer._maybe_init_fp8_kv_scale(kv, slots)
            assert not layer._fp8_kv_scale_frozen
        if fail_warmup:
            raise RuntimeError("warmup failed")
        return "ready"

    monkeypatch.setattr(Worker, "compile_or_warm_up_model", warmup)
    worker = object.__new__(IluWorker)
    worker.parallel_config = SimpleNamespace(
        pipeline_parallel_size=1, tensor_parallel_size=1
    )
    worker.model_runner = SimpleNamespace(
        model=SimpleNamespace(modules=lambda: [target]),
        get_draft_model=lambda: SimpleNamespace(modules=lambda: [target, draft]),
    )
    if fail_warmup:
        with pytest.raises(RuntimeError, match="warmup failed"):
            worker.compile_or_warm_up_model()
    else:
        assert worker.compile_or_warm_up_model() == "ready"
    for layer, enabled in ((target, initially_enabled), (draft, not initially_enabled)):
        assert layer._fp8_kv_scale_calibration_enabled is enabled
        layer._maybe_init_fp8_kv_scale(kv, slots)
        assert layer._fp8_kv_scale_frozen is enabled
        if enabled:
            assert layer._k_scale.item() == pytest.approx(2.0 / 448.0)


def test_resolve_fp8_kv_scale_vlm_prefix_validation_and_strict_mtp(
    tmp_path, monkeypatch
):
    path = tmp_path / "vlm_scales.json"
    path.write_text(
        json.dumps(
            {
                "model.layers.0.self_attn.attn": {"kv": 0.05},
                "language_model.model.layers.1.self_attn.attn": 0.07,
                "model.layers.78.self_attn.attn": {"kv": 0.6},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", "")
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(path))

    # VLM language_model.model. prefix matches model. key and vice versa.
    s0, _ = attn_mod._resolve_glm_dsa_fp8_kv_scale(
        "language_model.model.layers.0.self_attn.attn"
    )
    s1, _ = attn_mod._resolve_glm_dsa_fp8_kv_scale("model.layers.1.self_attn.attn")
    assert s0 == pytest.approx(0.05)
    assert s1 == pytest.approx(0.07)

    # Strict looped mode must NOT borrow virtual layer 78 scale for 78.mtp_block.
    s_mtp, src_mtp = attn_mod._resolve_glm_dsa_fp8_kv_scale(
        "model.layers.78.mtp_block.self_attn.attn", allow_mtp_fallback=False
    )
    assert s_mtp is None
    assert src_mtp == "online_amax_missing_json_key"

    # Conflicting canonical entries and non-positive values must raise ValueError.
    conflict_path = tmp_path / "conflict.json"
    conflict_path.write_text(
        json.dumps(
            {
                "model.layers.0.self_attn.attn": 0.5,
                "language_model.model.layers.0.self_attn.attn": 0.9,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflicting scale entries"):
        attn_mod._load_glm_dsa_fp8_kv_scale_table(str(conflict_path))

    bad_val_path = tmp_path / "bad_val.json"
    bad_val_path.write_text(
        json.dumps({"model.layers.0.self_attn.attn": 0.0}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="expected a finite float32 KV scale >= 1e-12"):
        attn_mod._load_glm_dsa_fp8_kv_scale_table(str(bad_val_path))

    below_min_path = tmp_path / "below_min.json"
    below_min_path.write_text(
        json.dumps({"model.layers.0.self_attn.attn": 9.9e-13}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="expected a finite float32 KV scale >= 1e-12"):
        attn_mod._load_glm_dsa_fp8_kv_scale_table(str(below_min_path))

    exact_min_path = tmp_path / "exact_min.json"
    exact_min_path.write_text(
        json.dumps({"model.layers.0.self_attn.attn": 1e-12}), encoding="utf-8"
    )
    exact_table = attn_mod._load_glm_dsa_fp8_kv_scale_table(str(exact_min_path))
    assert exact_table["model.layers.0.self_attn.attn"] == pytest.approx(
        1e-12, rel=1e-6, abs=0
    )

    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", "9.9e-13")
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", "")
    with pytest.raises(ValueError, match="expected a finite float32 KV scale >= 1e-12"):
        attn_mod._resolve_glm_dsa_fp8_kv_scale("model.layers.0.self_attn.attn")

    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", "1e-12")
    s_min, src_min = attn_mod._resolve_glm_dsa_fp8_kv_scale(
        "model.layers.0.self_attn.attn"
    )
    assert s_min == pytest.approx(1e-12, rel=1e-6, abs=0)
    assert src_min == "VLLM_ILU_GLM_DSA_FP8_KV_SCALE"


@pytest.mark.parametrize("fail_warmup", [False, True])
def test_worker_warmup_preserves_glm_loop_calibration_state(monkeypatch, fail_warmup):
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_iluvatar.models.glm_loop.attention import GlmLoopSparseMLA
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    def _make_loop_mla(prefix: str) -> GlmLoopSparseMLA:
        layer = object.__new__(GlmLoopSparseMLA)
        torch.nn.Module.__init__(layer)
        layer.prefix = prefix
        layer.use_fp8_kv = True
        layer._fp8_kv_scale_frozen = False
        layer._fp8_kv_scale_calibration_enabled = True
        layer.register_buffer("_k_scale", torch.ones((1,), dtype=torch.float32))
        return layer

    target = _make_loop_mla("language_model.model.layers.0.self_attn.attn")
    draft = _make_loop_mla("model.layers.78.mtp_block.self_attn.attn")
    kv = torch.full((2, 512), 2.0)
    slots = torch.tensor([0, 1])

    def warmup(self):
        for layer in (target, draft):
            assert not layer._fp8_kv_scale_calibration_enabled
            layer._maybe_init_fp8_kv_scale(kv, slots)
            assert not layer._fp8_kv_scale_frozen
        if fail_warmup:
            raise RuntimeError("warmup failed")
        return "ready"

    monkeypatch.setattr(Worker, "compile_or_warm_up_model", warmup)
    worker = object.__new__(IluWorker)
    worker.parallel_config = SimpleNamespace(
        pipeline_parallel_size=1, tensor_parallel_size=1
    )
    worker.model_runner = SimpleNamespace(
        model=SimpleNamespace(modules=lambda: [target]),
        get_draft_model=lambda: SimpleNamespace(modules=lambda: [draft]),
    )
    if fail_warmup:
        with pytest.raises(RuntimeError, match="warmup failed"):
            worker.compile_or_warm_up_model()
    else:
        assert worker.compile_or_warm_up_model() == "ready"
    for layer in (target, draft):
        assert layer._fp8_kv_scale_calibration_enabled is True
        layer._maybe_init_fp8_kv_scale(kv, slots)
        assert layer._fp8_kv_scale_frozen is True
        assert layer._k_scale.item() == pytest.approx(2.0 / 448.0)
