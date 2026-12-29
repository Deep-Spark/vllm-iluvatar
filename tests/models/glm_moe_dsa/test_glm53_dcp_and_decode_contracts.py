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
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    monkeypatch.setattr(glm.ilu_envs, "VLLM_ILU_GLM_IXMM_LL_DECODE", True)
    monkeypatch.setattr(glm, "is_ivcore30", lambda: True)
    monkeypatch.setattr(Worker, "load_model", lambda self: None)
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
    decode._ACTIVE_TP_AR_NORM[0] = (object(), ws, 4, 512, 64)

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


def test_dcp_sparse_utils_partition_and_remap():
    for world_size in (2, 4):
        for interleave in (1, 16, 64):
            total_len = world_size * interleave * 3 + interleave // 2 + 5
            lens = torch.tensor([0, 1, interleave, total_len], dtype=torch.int64)
            per_rank = [
                dcp_sparse_utils.local_lengths(lens, world_size, r, interleave)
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
