# SPDX-License-Identifier: Apache-2.0
"""Functional unit tests for HiSparse CoreX patch (runtime + register_layer)."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.hisparse import runtime as hisparse_rt

from vllm_iluvatar.ilu_patch.general_patches.hisparse import patch_hisparse as patch
from vllm_iluvatar.v1.attention.backends.mla.index_group import (
    ilu_hisparse_register_layer,
)
from vllm_iluvatar.v1.hisparse.runtime import IluHiSparseCacheHandle, IluHiSparseRuntime


def test_ilu_runtime_wait_for_staged_swap_is_same_stream() -> None:
    runtime = object.__new__(IluHiSparseRuntime)
    runtime._swap_staged = True
    runtime.wait_for_staged_swap()
    assert runtime._swap_staged is False

    runtime._swap_staged = False
    with pytest.raises(RuntimeError, match="not prefetched"):
        runtime.wait_for_staged_swap()


def test_apply_rebinds_runtime_and_register_layer(monkeypatch) -> None:
    monkeypatch.setattr(patch.p, "_APPLIED", set())

    patch._apply()

    assert hisparse_rt.HiSparseCacheHandle is IluHiSparseCacheHandle
    assert hisparse_rt.HiSparseRuntime is IluHiSparseRuntime
    assert HiSparseMLAIndexGroup.register_layer is ilu_hisparse_register_layer
    assert "HiSparseRuntime" in inspect.getsource(
        hisparse_rt.create_hisparse_cache_handle
    )


def test_mirror_only_with_scheduled_transfer(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed.kv_transfer import kv_transfer_state

    handle = IluHiSparseCacheHandle(Mock())
    mirror = Mock()
    handle.submit_layer_mirror = mirror
    monkeypatch.setattr(
        hisparse_rt,
        "get_forward_context",
        lambda: SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE),
    )
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", None)
    handle.finish_kv_update()
    connector = Mock()
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", connector)
    connector.has_connector_metadata.return_value = False
    handle.finish_kv_update()
    handle.finish_kv_update()
    mirror.assert_not_called()
    connector.has_connector_metadata.return_value = True
    handle.finish_kv_update()
    mirror.assert_called_once()


@pytest.mark.parametrize(
    ("has_indexer", "skip_topk", "expected"),
    [
        (True, False, ["indexer", "invalidate", "notify", "attention"]),
        (True, True, ["notify", "attention"]),
        (False, True, ["attention"]),
    ],
)
@pytest.mark.parametrize("model", ["glm_dsa_fp8", "deepseek_v32", "hyv4"])
def test_topk_notification(monkeypatch, has_indexer, skip_topk, expected, model):
    import torch

    events = []
    x = torch.zeros(1, 3)

    def record_attention(*args, return_fp8_output=False, prefill_q_pack_weight=None):
        # This projection only accepts an ordinary tensor.
        assert return_fp8_output is False
        if model == "glm_dsa_fp8":
            assert prefill_q_pack_weight is layer.kv_a_layernorm.weight
        events.append("attention")

    mla = Mock(side_effect=record_attention)
    mla.use_rms_rope_fp8_kv_fusion = mla._decode_prepare_enabled = (
        mla.use_int8_prepare_fusion
    ) = False
    layer = SimpleNamespace(
        fused_qkv_a_proj=lambda x: (x,),
        q_lora_rank=1,
        kv_lora_rank=1,
        qk_rope_head_dim=1,
        num_local_heads=1,
        qk_head_dim=1,
        q_a_layernorm=lambda x: x,
        q_b_proj=lambda x: (x,),
        indexer=(
            Mock(
                wq_b=torch.nn.Identity(),
                side_effect=lambda *args: events.append("indexer"),
            )
            if has_indexer
            else None
        ),
        skip_topk=skip_topk,
        rotary_emb=None,
        indexer_rope_emb=None,
        is_sparse=True,
        topk_convert_cache=SimpleNamespace(
            invalidate=lambda: events.append("invalidate")
        ),
        mla_attn=mla,
        kv_a_layernorm=Mock(weight=torch.ones(1), side_effect=lambda x: x),
        o_proj=lambda x: (x,),
    )
    if model == "glm_dsa_fp8":
        from vllm_iluvatar.models.glm_moe_dsa import attention
        from vllm_iluvatar.models.glm_moe_dsa.fp8_attention import (
            IluGlmMoeDsaFp8MLAAttention,
        )

        forward = IluGlmMoeDsaFp8MLAAttention.forward
        monkeypatch.setattr(attention, "_fuse_q_a_norm_quant", lambda *args: None)
    elif model == "deepseek_v32":
        from vllm_iluvatar.models.deepseek_v32 import attention

        forward = attention.IluDeepseekV32Attention.forward
    else:
        from vllm_iluvatar.models.hy_v4 import attention

    monkeypatch.setattr(
        attention,
        "notify_logical_topk_ready_if_hisparse",
        lambda _: events.append("notify"),
    )
    if model == "hyv4":
        attention.HYV4MLAAttention._prepare_logical_topk(layer, x, x, torch.zeros(1))
        assert events == [e for e in expected if e in ("indexer", "notify")]
    else:
        forward(layer, torch.zeros(1), x)
        assert events == [
            e for e in expected if model == "glm_dsa_fp8" or e != "invalidate"
        ]


@pytest.mark.parametrize(
    "cq,hisparse,steps,full,tp,capturing,expected",
    [
        (True, True, 3, True, 8, False, True),
        (False, True, 3, True, 8, False, False),
        (True, False, 3, True, 8, False, False),
        (True, True, 1, True, 8, False, False),
        (True, True, 3, False, 8, False, False),
        (True, True, 3, True, 1, False, False),
        (True, True, 3, True, 8, True, False),
    ],
)
def test_hisparse_logits_rendezvous(
    monkeypatch, cq, hisparse, steps, full, tp, capturing, expected
):
    from vllm.config import CUDAGraphMode

    from vllm_iluvatar.model_executor.layers import logits_processor as lp
    from vllm_iluvatar.v1.hisparse import synchronization as sync

    events = []
    config = SimpleNamespace(
        attention_config=SimpleNamespace(
            hisparse_config=object() if hisparse else None
        ),
        num_speculative_tokens=steps,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
            if full
            else CUDAGraphMode.NONE
        ),
    )
    group = SimpleNamespace(world_size=tp, barrier=lambda: events.append("barrier"))
    stream = SimpleNamespace(synchronize=lambda: events.append("sync"))

    def init(self, *args):
        lp.torch.nn.Module.__init__(self)
        self.use_all_gather = True

    def gather(self, logits):
        events.append("gather")
        return logits

    monkeypatch.setattr(lp.LogitsProcessor, "__init__", init)
    monkeypatch.setattr(lp.LogitsProcessor, "_gather_logits", gather)
    monkeypatch.setattr(sync, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(sync, "is_ivcore30", lambda: cq)
    monkeypatch.setattr(sync, "get_tp_group", lambda: group)
    monkeypatch.setattr(lp.torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(lp.torch.cuda, "current_stream", lambda: stream)
    layer = object.__new__(lp.IluLogitsProcessor)
    layer.__init__(128)
    if not cq:
        assert layer._gather_logits.__func__ is gather
    logits = lp.torch.zeros(1, 128)
    assert layer._gather_logits(logits) is logits
    assert events == (["sync", "barrier", "gather"] if expected else ["gather"])
