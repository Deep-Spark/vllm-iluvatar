# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for GLM-5.3 DCP and IXMM LL decode runtime contracts."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.model_executor.layers import dcp_sparse_utils
from vllm_iluvatar.model_executor.layers.fused_moe import (
    ilu_ixmm_ll_decode as decode,
)


def test_glm53_dcp_and_ixmm_opt_in_envs_default_off(monkeypatch):
    """Shared and GLM-5.3 perf switches added for DP16/DCP decode must default off."""
    opt_in_bools = (
        "VLLM_ILU_IXMM_LL_EAGER",
        "VLLM_ILU_IXMM_COMBINE_V2",
        "VLLM_ILU_FUSED_TP_AR_NORM",
        "VLLM_ILU_MOE_RS_SHARED_OVERLAP",
        "VLLM_ILU_GLM_DSA_HY4_KV_UP_FP8",
        "VLLM_ILU_GLM_TARGET_W8A8_LM_HEAD",
        "VLLM_ILU_GLM_MTP_W4A8_LM_HEAD",
        "VLLM_ILU_GLM_DCP_PACKED_TOPK",
        "VLLM_ILU_GLM_DCP_PACKED_Q",
        "VLLM_ILU_GLM_DCP_FUSED_TOPK",
    )
    for name in opt_in_bools:
        monkeypatch.delenv(name, raising=False)
        assert getattr(ilu_envs, name) is False, f"{name} must default False"
        monkeypatch.setenv(name, "1")
        assert getattr(ilu_envs, name) is True, f"{name} must honor '1'"


@pytest.mark.parametrize(
    "glm_flag, v41_flag, tg300, expected",
    [
        (False, False, True, False),
        (True, False, False, False),
        (False, True, False, False),
        (True, False, True, True),
        (False, True, True, True),
    ],
)
def test_glm_use_ixmm_ll_decode_contract(
    monkeypatch, glm_flag, v41_flag, tg300, expected
):
    from vllm_iluvatar.models.glm_moe_dsa import model as glm

    monkeypatch.setattr(glm.ilu_envs, "VLLM_ILU_GLM_IXMM_LL_DECODE", glm_flag)
    monkeypatch.setattr(glm.ilu_envs, "VLLM_ILU_V41_IXMM_LL_DECODE", v41_flag)
    monkeypatch.setattr(glm, "is_ivcore30", lambda: tg300)
    assert glm.IluGlmMoeDsaForCausalLM.use_ixmm_ll_decode() is expected


def test_worker_passes_extra_models_only_via_capability_attr(monkeypatch):
    import vllm.distributed
    import vllm.envs
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_iluvatar.models.glm_moe_dsa import model as glm
    from vllm_iluvatar.models.glm_moe_dsa.fp8_model import (
        IluGlmMoeDsaFp8ForCausalLM,
    )
    from vllm_iluvatar.v1.worker.gpu import merged_dp_sync
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    monkeypatch.setattr(glm.ilu_envs, "VLLM_ILU_GLM_IXMM_LL_DECODE", True)
    monkeypatch.setattr(glm, "is_ivcore30", lambda: True)
    monkeypatch.setattr(Worker, "load_model", lambda self: None)
    monkeypatch.setattr(
        merged_dp_sync, "validate_dp_sync_config", lambda *a, **kw: None
    )
    monkeypatch.setattr(vllm.envs, "VLLM_ILU_DP_VOCAB_GROUP_SIZE", 0, raising=False)
    ep_group, tp_group = object(), object()
    monkeypatch.setattr(vllm.distributed, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: tp_group)

    model = object.__new__(IluGlmMoeDsaFp8ForCausalLM)
    draft_model = torch.nn.Module()

    worker = object.__new__(IluWorker)
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="glm_moe_dsa", architectures=[]),
            enforce_eager=True,
        ),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True, data_parallel_size=8
        ),
        compilation_config=SimpleNamespace(mode=0, cudagraph_mode=None),
        use_v2_model_runner=False,
        speculative_config=None,
    )
    worker.model_runner = SimpleNamespace(
        get_model=lambda: model,
        speculator=SimpleNamespace(model=draft_model),
    )

    prepare = Mock()
    monkeypatch.setattr(decode, "prepare_model_decode", prepare)
    worker.load_model()
    prepare.assert_called_once_with(
        model, ep_group, tp_group, extra_models=(draft_model,)
    )


def test_active_tp_ar_norm_isolated_by_device_and_cleared_on_close(monkeypatch):
    monkeypatch.setattr(decode, "_ACTIVE_TP_AR_NORM", {})
    ws = torch.empty(16, dtype=torch.int8)
    decode._ACTIVE_TP_AR_NORM[0] = (object(), ws, 4, 512, 64, 7)

    assert decode.can_use_ixmm_fused_tp_ar_resadd_norm(
        16, 512, device=torch.device("cuda:0")
    )
    assert not decode.can_use_ixmm_fused_tp_ar_resadd_norm(
        16, 512, device=torch.device("cuda:1")
    )
    assert not decode.can_use_ixmm_fused_tp_ar_resadd_norm(
        65, 512, device=torch.device("cuda:0")
    )
    assert not decode.can_use_ixmm_fused_tp_ar_resadd_norm(
        16, 256, device=torch.device("cuda:0")
    )
    assert not decode.can_use_ixmm_fused_tp_ar_resadd_norm(
        16, 512, device=torch.device("cpu")
    )

    runtime = object.__new__(decode.IxmmLLRuntime)
    runtime.buffers = {}
    runtime.tp_ar_norm_workspace = ws
    runtime.close()
    assert decode._ACTIVE_TP_AR_NORM == {}


def test_tp_ar_norm_passes_registered_tp_team(monkeypatch):
    seen_kwargs = []

    def fake_op(*args, **kwargs):
        seen_kwargs.append(kwargs)

    ws = torch.empty(16, dtype=torch.int8)
    monkeypatch.setattr(
        decode,
        "_active_tp_ar_norm_for_device",
        lambda device=None: (fake_op, ws, 4, 8, 64, 13),
    )
    x = torch.zeros((2, 8), dtype=torch.bfloat16)
    res = torch.zeros((2, 8), dtype=torch.bfloat16)
    w = torch.ones((8,), dtype=torch.bfloat16)
    decode.run_ixmm_fused_tp_ar_resadd_norm_quant(x, res, w, 1e-5)
    assert len(seen_kwargs) == 1
    assert seen_kwargs[0]["team"] == 13
    assert seen_kwargs[0]["tp_size"] == 4


def test_has_fused_tp1_shared_checks_combine_v2_epilogue():
    runtime = object.__new__(decode.IxmmLLRuntime)
    runtime.tp_size = 1
    runtime.use_combine_v2 = True
    runtime.ops = SimpleNamespace(
        fused_dispatch_send_fc1=object(),
        fused_dispatch_recv_fc2=object(),
        swiglu_quant=object(),
        combine_supports_shared_x=True,
        combine_v2_supports_epilogue=False,
    )
    assert not runtime.has_fused_tp1_shared
    runtime.ops.combine_v2_supports_epilogue = True
    assert runtime.has_fused_tp1_shared
    runtime.use_combine_v2 = False
    runtime.ops.combine_v2_supports_epilogue = False
    assert runtime.has_fused_tp1_shared


def _expected_local_lengths(lengths, world_size, rank, interleave):
    period = world_size * interleave
    return (lengths // period) * interleave + (
        lengths % period - rank * interleave
    ).clamp(min=0, max=interleave)


def test_dcp_sparse_utils_partition_and_remap():
    for world_size in (2, 4):
        for interleave in (1, 16, 64):
            total_len = world_size * interleave * 3 + interleave // 2 + 5
            lens = torch.tensor([0, 1, interleave, total_len], dtype=torch.int64)
            per_rank = [
                _expected_local_lengths(lens, world_size, r, interleave)
                for r in range(world_size)
            ]
            assert torch.equal(sum(per_rank), lens)

            seen_globals = []
            for r in range(world_size):
                cnt = int(per_rank[r][-1])
                local_idx = torch.arange(cnt, dtype=torch.int64)
                seen_globals.append(
                    dcp_sparse_utils.local_to_global(
                        local_idx, world_size, r, interleave
                    )
                )
            merged = torch.cat(seen_globals).sort().values
            assert torch.equal(merged, torch.arange(total_len, dtype=torch.int64))

    # Verify remap_draft_slots routes only owning-rank positions to local slots.
    group = SimpleNamespace(world_size=4, rank_in_group=1)
    positions = torch.tensor([0, 16, 32, 80], dtype=torch.int64)
    block_table = torch.tensor(
        [[10, 11], [20, 21], [30, 31], [40, 41]], dtype=torch.int32
    )
    slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    dcp_sparse_utils.remap_draft_slots(
        positions, block_table, slots, block_size=64, group=group, interleave=16
    )
    # pos=0 -> owner 0 (-1); pos=16 -> owner 1, local 0 -> block 20*64+0=1280
    # pos=32 -> owner 2 (-1); pos=80 -> owner 1, local 16 -> block 40*64+16=2576
    assert slots.tolist() == [-1, 20 * 64 + 0, -1, 40 * 64 + 16]


def test_glm_dcp_make_update_positions_uses_capability_attr(monkeypatch):
    from vllm_iluvatar.v1.spec_decode import glm_dcp

    group = SimpleNamespace(world_size=4, rank_in_group=1)
    monkeypatch.setattr("vllm.distributed.get_dcp_group", lambda: group)

    def fake_orig(self, positions, meta, bs, ibs, block_size):
        return positions

    wrapped = glm_dcp.make_update_positions(fake_orig)
    positions = torch.tensor([0, 16], dtype=torch.int64)
    block_table = torch.tensor([[10], [20]], dtype=torch.int32)

    # Without remap_dcp_draft_slots, slots remain untouched.
    slots_plain = torch.tensor([5, 6], dtype=torch.int64)
    meta_plain = SimpleNamespace(
        block_table_tensor=block_table, slot_mapping=slots_plain
    )
    proposer_plain = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=4, cp_kv_cache_interleave_size=16
            )
        ),
        model=SimpleNamespace(),
    )
    wrapped(proposer_plain, positions, meta_plain, 2, 2, 64)
    assert slots_plain.tolist() == [5, 6]

    # With remap_dcp_draft_slots=True, slots are remapped for DCP.
    slots_glm = torch.tensor([5, 6], dtype=torch.int64)
    meta_glm = SimpleNamespace(block_table_tensor=block_table, slot_mapping=slots_glm)
    proposer_glm = SimpleNamespace(
        vllm_config=proposer_plain.vllm_config,
        model=SimpleNamespace(remap_dcp_draft_slots=True),
    )
    wrapped(proposer_glm, positions, meta_glm, 2, 2, 64)
    assert slots_glm.tolist() == [-1, 20 * 64]


def test_mqa_logits_preserves_default_mask_invalid(monkeypatch):
    from vllm_iluvatar.model_executor.layers import sparse_attn_indexer

    seen = []

    def fake_mqa(*args, **kwargs):
        seen.append(kwargs)
        return "ok"

    monkeypatch.setattr(
        sparse_attn_indexer.ixfops, "dsa_indexer_mqa_logits_with_kvcache", fake_mqa
    )
    monkeypatch.setattr(
        sparse_attn_indexer.envs, "VLLM_ILU_GLM_DSA_NATIVE_MQA_LOGITS", False
    )
    q = torch.empty((1, 32, 128), dtype=torch.bfloat16)
    kv = torch.empty((1, 64, 128), dtype=torch.bfloat16)
    sparse_attn_indexer._mqa_logits(
        q,
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0, 8], dtype=torch.int32),
        kv,
        torch.zeros((1, 1), dtype=torch.int32),
        torch.ones((1, 32), dtype=torch.bfloat16),
        valid_lens=torch.tensor([8], dtype=torch.int32),
    )
    assert len(seen) == 1
    assert "mask_invalid" not in seen[0]


@pytest.mark.parametrize(
    "tg300, q_dtype, has_raw_lse_ht, expect_fused",
    [
        (False, torch.bfloat16, True, False),
        (True, torch.float16, True, False),
        (True, torch.bfloat16, False, False),
        (True, torch.bfloat16, True, True),
    ],
)
def test_dcp_fused_lse_guards_arch_dtype_and_old_ixformer(
    monkeypatch, tg300, q_dtype, has_raw_lse_ht, expect_fused
):
    from vllm.v1.attention.ops import dcp as dcp_ops

    from vllm_iluvatar.models.glm_moe_dsa import attention as attn_mod

    monkeypatch.setattr(attn_mod, "is_ivcore30", lambda: tg300)
    monkeypatch.setattr(attn_mod.envs, "VLLM_ILU_GLM_DCP_FUSED_LSE", True)
    monkeypatch.setattr(attn_mod.envs, "VLLM_ILU_GLM_DCP_PACKED_Q", False)

    seen_lse_kwargs: list[dict] = []
    fused_calls: list[bool] = []
    fallback_calls: list[bool] = []

    if has_raw_lse_ht:

        def fake_dsa_attn(
            query,
            cache,
            indices,
            scale,
            lengths,
            *,
            q_scale=None,
            kv_scale=None,
            raw_lse_ht=False,
        ):
            seen_lse_kwargs.append({"raw_lse_ht": raw_lse_ht})
            t, h = query.shape[0], query.shape[1]
            out = torch.zeros((t, h, 512), dtype=q_dtype)
            lse = torch.zeros((h, t) if raw_lse_ht else (t, h), dtype=torch.float32)
            return out, lse

    else:

        def fake_dsa_attn(
            query, cache, indices, scale, lengths, *, q_scale=None, kv_scale=None
        ):
            seen_lse_kwargs.append({})
            t, h = query.shape[0], query.shape[1]
            return (
                torch.zeros((t, h, 512), dtype=q_dtype),
                torch.zeros((t, h), dtype=torch.float32),
            )

    def fake_fused_lse(out, gathered_lse, rank, world_size, *, lse_head_major=False):
        fused_calls.append(lse_head_major)
        return torch.zeros(
            (world_size, out.shape[0], out.shape[1] // world_size, 512), dtype=out.dtype
        )

    def fake_fallback(out, lse, group, is_lse_base_on_e=False):
        fallback_calls.append(True)
        return torch.zeros(
            (out.shape[0], out.shape[1] // group.world_size, 512), dtype=out.dtype
        )

    monkeypatch.setattr(
        attn_mod.ixf_ops, "dsa_sparse_attention_with_lse", fake_dsa_attn, raising=False
    )
    monkeypatch.setattr(
        attn_mod.ixf_ops, "dcp_lse_scale_transpose_bf16", fake_fused_lse, raising=False
    )
    monkeypatch.setattr(dcp_ops, "cp_lse_ag_out_rs", fake_fallback)

    class _FakeGroup:
        world_size = 2
        rank_in_group = 0

        def all_gather(self, x, dim=0):
            return torch.cat([x, x], dim=dim)

        def reduce_scatter(self, x, dim=0):
            return x[:1]

    layer = object.__new__(attn_mod.IluGlmMoeDsaSparseMLA)
    layer.dcp_group = _FakeGroup()
    layer.use_fp8_attn = False
    layer.head_size = 576
    layer.kv_lora_rank = 512
    layer.softmax_scale = 0.125
    layer.topk_indices_buffer = torch.zeros((2, 4), dtype=torch.int32)
    layer._global_topk = lambda n, m: (
        torch.zeros((n, 1, 4), dtype=torch.int32),
        torch.ones((n,), dtype=torch.int32),
    )

    q_nope = torch.zeros((2, 2, 512), dtype=q_dtype)
    q_pe = torch.zeros((2, 2, 64), dtype=q_dtype)
    kv_cache = torch.zeros((4, 576), dtype=q_dtype)
    layer._dcp_sparse_attention(q_nope, q_pe, kv_cache, metadata=None)

    assert len(seen_lse_kwargs) == 1
    if expect_fused:
        assert seen_lse_kwargs[0] == {"raw_lse_ht": True}
        assert fused_calls == [True]
        assert fallback_calls == []
    else:
        assert seen_lse_kwargs[0] in ({}, {"raw_lse_ht": False})
        assert fused_calls == []
        assert fallback_calls == [True]


@pytest.mark.parametrize(
    "glm_flag, v41_flag, expect_direct_enabled",
    [
        (False, True, False),
        (True, False, True),
    ],
)
def test_decoder_layer_direct_ixmm_ll_gate_excludes_v41_flag(
    monkeypatch, glm_flag, v41_flag, expect_direct_enabled
):
    from vllm_iluvatar.models.glm_moe_dsa import model as glm

    class _FakeAttn(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.o_proj = None

    class _FakeMoE(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.tp_size = 1
            self.shared_experts = torch.nn.Identity()
            self._ixmm_ll_decode_enabled = False
            self.experts = SimpleNamespace(
                moe_config=SimpleNamespace(ep_size=16, pcp_size=1),
                routed_experts=SimpleNamespace(),
            )

    class _FakeNorm(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    enable_calls = []

    monkeypatch.setattr(glm.IluGlmMoeDsaDecoderLayer, "mla_attention_cls", _FakeAttn)
    monkeypatch.setattr(glm, "IluGlmMoeDsaMoE", _FakeMoE)
    monkeypatch.setattr(glm, "RMSNorm", _FakeNorm)
    monkeypatch.setattr(glm, "is_ivcore30", lambda: True)
    monkeypatch.setattr(glm.ilu_envs, "VLLM_ILU_GLM_IXMM_LL_DECODE", glm_flag)
    monkeypatch.setattr(glm.ilu_envs, "VLLM_ILU_V41_IXMM_LL_DECODE", v41_flag)
    monkeypatch.setattr(glm.ilu_envs, "VLLM_ILU_GLM_IXMM_LL_MAX_TOKENS", 0)
    monkeypatch.setattr(glm, "decode_graph_token_capacities", lambda *a, **k: (1, 4))
    monkeypatch.setattr(
        glm,
        "enable_ixmm_ll_decode",
        lambda routed, caps: enable_calls.append((routed, caps)),
    )

    config = SimpleNamespace(
        hidden_size=6144,
        max_position_embeddings=73728,
        num_attention_heads=64,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        q_lora_rank=2048,
        kv_lora_rank=512,
        n_routed_experts=256,
        first_k_dense_replace=3,
        num_hidden_layers=78,
        rms_norm_eps=1e-5,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=config),
        cache_config=SimpleNamespace(),
        quant_config=None,
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            data_parallel_size=16,
            expert_placement_strategy="linear",
            use_ubatching=False,
            enable_eplb=False,
        ),
    )

    layer = glm.IluGlmMoeDsaDecoderLayer(
        vllm_config=vllm_config,
        prefix="model.layers.3",
    )
    assert layer.mlp._ixmm_ll_decode_enabled is expect_direct_enabled
    assert bool(enable_calls) is expect_direct_enabled


def test_merge_topk_empty_shard_and_consistent_dispatch(monkeypatch):
    from vllm_iluvatar.model_executor.layers import sparse_attn_indexer as sai

    class _FakeTwoRankGroup:
        world_size = 2
        rank_in_group = 1

        def all_gather(self, tensor, dim=0):
            peer = (
                torch.tensor([[1.0, 2.0]], dtype=tensor.dtype)
                if tensor.is_floating_point()
                else torch.tensor([[0, 1]], dtype=tensor.dtype)
            )
            return torch.cat([peer, tensor], dim=dim)

    monkeypatch.setattr(dcp_sparse_utils.envs, "VLLM_ILU_GLM_DCP_PACKED_TOPK", True)
    monkeypatch.setattr(dcp_sparse_utils.envs, "VLLM_ILU_GLM_DCP_FUSED_TOPK", False)
    monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.is_ivcore30", lambda: False)

    indices = torch.tensor([[9, 9]], dtype=torch.int32)
    dcp_sparse_utils.merge_topk(
        None,
        indices,
        None,
        _FakeTwoRankGroup(),
        interleave=64,
        score_dtype=torch.bfloat16,
    )
    assert indices.tolist() == [[1, 0]]

    called = []
    monkeypatch.setattr(sai.envs, "VLLM_ILU_GLM_DCP_PACKED_TOPK", True)
    monkeypatch.setattr("vllm.distributed.get_dcp_group", lambda: _FakeTwoRankGroup())
    monkeypatch.setattr(
        dcp_sparse_utils,
        "merge_topk",
        lambda *args, **kwargs: called.append((args[0], kwargs.get("score_dtype"))),
    )
    sai._merge_dcp_topk(
        None,
        torch.empty((2, 4), dtype=torch.int32),
        4,
        dcp_rank=1,
        dcp_world_size=2,
        cp_interleave=64,
        score_dtype=torch.bfloat16,
    )
    assert called == [(None, torch.bfloat16)]


def test_speculator_fast_draft_loop_rejects_dcp_and_single_step():
    from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive import (
        speculator as ilu_spec,
    )

    class _FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mtp_block = SimpleNamespace(self_attn=SimpleNamespace(skip_topk=True))

    def _make_spec(dcp_size: int, num_steps: int):
        return SimpleNamespace(
            dcp_size=dcp_size,
            num_speculative_steps=num_steps,
            model=SimpleNamespace(
                model=SimpleNamespace(layers=torch.nn.ModuleDict({"0": _FakeLayer()}))
            ),
            attn_groups=[
                [
                    SimpleNamespace(
                        backend=SimpleNamespace(get_name=lambda: "FLASHMLA_SPARSE"),
                        metadata_builder=SimpleNamespace(
                            is_deepseek_v4=False, compress_ratio=1
                        ),
                    )
                ]
            ],
        )

    assert ilu_spec._can_skip_subsequent_draft_attn_metadata(_make_spec(1, 4))
    assert not ilu_spec._can_skip_subsequent_draft_attn_metadata(_make_spec(4, 4))
    assert not ilu_spec._can_skip_subsequent_draft_attn_metadata(_make_spec(1, 1))


def test_can_use_v5_fc1_requires_ivcore30(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixmm_w4a8 as w4a8,
    )

    monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.is_ivcore30", lambda: False)
    w = torch.zeros((2, 256, 128), dtype=torch.int8)
    assert not w4a8.can_use_v5_fc1(w, torch.bfloat16)
    assert w4a8._load_ixmm_v5_ops() is None


def test_hy4_fp8_kv_b_proj_capability_check():
    from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.linear.fp8_to_glm_kv_b_w8a16 import (
        IluFp8ToGlmKVBProjW8A16Method,
    )

    full_ops = SimpleNamespace(
        alloc_readsafe_scale=object(),
        fp8_grouped_per_token_quant=object(),
        fp8_per_channel_einsum=object(),
    )
    partial_ops = SimpleNamespace(
        alloc_readsafe_scale=object(),
        fp8_grouped_per_token_quant=object(),
    )
    assert IluFp8ToGlmKVBProjW8A16Method._has_hy4_fp8_ops(full_ops)
    assert not IluFp8ToGlmKVBProjW8A16Method._has_hy4_fp8_ops(partial_ops)


def test_prefill_q_pack_disabled_under_dcp():
    from vllm_iluvatar.models.glm_moe_dsa.attention import IluGlmMoeDsaSparseMLA

    attn = object.__new__(IluGlmMoeDsaSparseMLA)
    attn._prefill_q_pack_no_kv_slots = torch.full((16,), -1, dtype=torch.int64)
    attn._fp8_kv_scale_frozen = True
    attn.kv_cache = torch.empty((1,), dtype=torch.uint8)
    meta = SimpleNamespace(
        num_prefills=1,
        num_decode_tokens=0,
        pcp_world_size=1,
        block_size=64,
        num_actual_tokens=4,
    )
    q = torch.empty((4, 16, 192), dtype=torch.bfloat16)

    attn.dcp_world_size = 1
    assert attn._can_fuse_prefill_q_pack(q, meta)
    attn.dcp_world_size = 4
    assert not attn._can_fuse_prefill_q_pack(q, meta)


def test_can_use_hy4_kv_up_checks_ndim_and_alignment():
    from vllm_iluvatar.models.glm_moe_dsa.attention import IluGlmMoeDsaSparseMLA

    w = torch.empty((16, 512, 192), dtype=torch.float8_e4m3fn)
    x_2d = SimpleNamespace(
        is_cuda=True,
        ndim=2,
        dtype=torch.bfloat16,
        shape=(4, 192),
        stride=lambda d: (192, 1)[d],
        data_ptr=lambda: 0x1000,
    )
    assert not IluGlmMoeDsaSparseMLA._can_use_hy4_kv_up(x_2d, w)

    x_unaligned = SimpleNamespace(
        is_cuda=True,
        ndim=3,
        dtype=torch.bfloat16,
        shape=(4, 16, 192),
        stride=lambda d: (16 * 192, 192, 1)[d],
        data_ptr=lambda: 0x1008,
    )
    assert not IluGlmMoeDsaSparseMLA._can_use_hy4_kv_up(x_unaligned, w)

    x_ok = SimpleNamespace(
        is_cuda=True,
        ndim=3,
        dtype=torch.bfloat16,
        shape=(4, 16, 192),
        stride=lambda d: (16 * 192, 192, 1)[d],
        data_ptr=lambda: 0x1000,
    )
    assert IluGlmMoeDsaSparseMLA._can_use_hy4_kv_up(x_ok, w)


def test_target_w8a8_lm_head_inplace_refresh_and_dp_vocab_guard(monkeypatch):
    import vllm.envs as vllm_envs

    import vllm_iluvatar.envs as ilu_envs
    from vllm_iluvatar.models.glm_moe_dsa import fp8_model

    monkeypatch.setattr(ilu_envs, "VLLM_ILU_GLM_TARGET_W8A8_LM_HEAD", True)
    monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.is_ivcore30", lambda: True)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    head_weight = torch.randn((32, 64), dtype=torch.bfloat16).as_subclass(
        _FakeCudaTensor
    )
    head = SimpleNamespace(weight=head_weight, tp_size=1, shard_indices=(0, 32, 0, 32))
    model = object.__new__(fp8_model.IluGlmMoeDsaFp8ForCausalLM)
    model.lm_head = head
    model._w8a8_lm_head_proxy = None

    # DP vocab projection active -> skip target W8A8 proxy.
    monkeypatch.setattr(vllm_envs, "VLLM_ILU_DP_VOCAB_GROUP_SIZE", 4, raising=False)
    model.refresh_w8a8_target_head()
    assert model._w8a8_lm_head_proxy is None

    # Build once, then reload in place preserving weight/scale addresses.
    monkeypatch.setattr(vllm_envs, "VLLM_ILU_DP_VOCAB_GROUP_SIZE", 0, raising=False)
    model.refresh_w8a8_target_head()
    proxy = model._w8a8_lm_head_proxy
    assert proxy is not None
    w_ptr, s_ptr = proxy.weight.data_ptr(), proxy.weight_scale.data_ptr()
    head.weight.mul_(2.0)
    model.refresh_w8a8_target_head()
    assert model._w8a8_lm_head_proxy is proxy
    assert proxy.weight.data_ptr() == w_ptr
    assert proxy.weight_scale.data_ptr() == s_ptr


def test_mtp_w4a8_lm_head_fallback_on_value_error_and_reload_guard(monkeypatch):
    import vllm.envs as vllm_envs

    from vllm_iluvatar.models.glm_moe_dsa import fp8_mtp

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    monkeypatch.setattr(fp8_mtp, "is_ivcore30", lambda: True)
    monkeypatch.setattr(vllm_envs, "VLLM_ILU_GLM_MTP_W4A8_LM_HEAD", True, raising=False)
    monkeypatch.setattr(vllm_envs, "VLLM_ILU_GLM_MTP_FP8_LM_HEAD", True, raising=False)
    monkeypatch.setattr(
        vllm_envs, "VLLM_ILU_GLM_MTP_W4A8_LM_HEAD_GROUP_SIZE", 128, raising=False
    )

    head_w = torch.randn((32, 128), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    layer = SimpleNamespace(
        shared_head=SimpleNamespace(
            head=SimpleNamespace(weight=head_w, tp_size=1, shard_indices=(0, 32, 0, 32))
        ),
        _fp8_head_proxy=None,
    )
    mtp = object.__new__(fp8_mtp.IluGlmMoeDsaFp8MTP)
    mtp.model = SimpleNamespace(layers={"78": layer})
    mtp.quant_config = object()

    orig_w4a8_cls = fp8_mtp._W4A8DraftLMHeadProxy
    fp8_sentinel = SimpleNamespace(refresh=Mock())
    monkeypatch.setattr(
        fp8_mtp,
        "_W4A8DraftLMHeadProxy",
        Mock(side_effect=ValueError("unsupported N alignment")),
    )
    monkeypatch.setattr(
        fp8_mtp, "_Fp8DraftLMHeadProxy", Mock(return_value=fp8_sentinel)
    )
    mtp.refresh_fp8_draft_heads()
    assert layer._fp8_head_proxy is fp8_sentinel

    # Disabling W4A8 on reload when an active W4A8 proxy exists must raise.
    monkeypatch.setattr(fp8_mtp, "_W4A8DraftLMHeadProxy", orig_w4a8_cls)
    w4a8_proxy = object.__new__(orig_w4a8_cls)
    layer._fp8_head_proxy = w4a8_proxy
    monkeypatch.setattr(
        vllm_envs, "VLLM_ILU_GLM_MTP_W4A8_LM_HEAD", False, raising=False
    )
    with pytest.raises(ValueError, match="Cannot disable"):
        mtp.refresh_fp8_draft_heads()
