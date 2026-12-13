# SPDX-License-Identifier: Apache-2.0
"""Functional unit tests for HiSparse CoreX patch (runtime + register_layer)."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.hisparse import runtime as hisparse_rt

from vllm_iluvatar.ilu_patch.general_patches import patch_hisparse as patch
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
    mla = Mock(side_effect=lambda *args: events.append("attention"))
    mla.use_rms_rope_fp8_kv_fusion = mla._decode_prepare_enabled = False
    layer = SimpleNamespace(
        fused_qkv_a_proj=lambda x: (x,),
        q_lora_rank=1,
        kv_lora_rank=1,
        qk_rope_head_dim=1,
        num_local_heads=1,
        qk_head_dim=1,
        q_a_layernorm=lambda x: x,
        q_b_proj=lambda x: (x,),
        indexer=(lambda *args: events.append("indexer")) if has_indexer else None,
        skip_topk=skip_topk,
        rotary_emb=None,
        indexer_rope_emb=None,
        is_sparse=True,
        topk_convert_cache=SimpleNamespace(
            invalidate=lambda: events.append("invalidate")
        ),
        mla_attn=mla,
        kv_a_layernorm=lambda x: x,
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
