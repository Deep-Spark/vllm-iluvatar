# SPDX-License-Identifier: Apache-2.0
"""DP8 prefill options and V4.1 prefill subswitches follow VLLM_ILU_DSV41_PERF."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.model_executor.layers.quantization.configs.deepseek import (
    quant_extensions,
)
from vllm_iluvatar.models.deepseek_v41 import dp8_options
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_extensions

SUBSWITCHES = (
    "VLLM_ILU_V41_SHARE_FP8_QUERY_SCRATCH",
    "VLLM_ILU_V41_OFFLOAD_BULK_KEYS",
    "VLLM_ILU_V41_PREFIX_HASH_MEMO",
    "VLLM_ILU_V41_OFFLOAD_ENGRAM_300",
    "VLLM_ILU_V41_INDEXER_FAST_META",
    "VLLM_ILU_V41_SWA_FAST_META",
    "VLLM_ILU_V41_STAGED_WRITE_OPT",
)


def _set_options(monkeypatch):
    monkeypatch.setenv("DP8_FAST_OPS", "1")
    monkeypatch.setenv("DP8_T3_CE_AG", "1")
    monkeypatch.setenv("P1_NSPLIT_W2", "3")
    for name in SUBSWITCHES:
        monkeypatch.setenv(name, "1")


@pytest.mark.parametrize("master", [None, "0"])
def test_options_stay_off_without_master_switch(monkeypatch, master):
    if master is None:
        monkeypatch.delenv("VLLM_ILU_DSV41_PERF", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_DSV41_PERF", master)
    _set_options(monkeypatch)

    assert dp8_options.dp8_perf_enabled() is False
    assert dp8_options.dp8_getenv("DP8_FAST_OPS") is None
    assert dp8_options.dp8_getenv("P1_NSPLIT_W2", "0") == "0"
    assert dp8_options.dp8_option_set("DP8_T3_CE_AG") is False
    with pytest.raises(KeyError):
        dp8_options.dp8_option_value("DP8_FAST_OPS")
    assert dp8_extensions._dp8_requested() is False
    for name in SUBSWITCHES:
        assert getattr(ilu_envs, name) is False, name


def test_options_apply_with_master_switch(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    _set_options(monkeypatch)

    assert dp8_options.dp8_perf_enabled() is True
    assert dp8_options.dp8_getenv("DP8_FAST_OPS") == "1"
    assert dp8_options.dp8_getenv("P1_NSPLIT_W2", "0") == "3"
    assert dp8_options.dp8_option_set("DP8_T3_CE_AG") is True
    assert dp8_options.dp8_option_value("DP8_FAST_OPS") == "1"
    assert dp8_extensions._dp8_requested() is True
    for name in SUBSWITCHES:
        assert getattr(ilu_envs, name) is True, name


def test_grouped_int8_exclusion_uses_registered_predicate(monkeypatch):
    config = SimpleNamespace(name="config")
    monkeypatch.setattr(quant_extensions, "_GROUPED_INT8_EXCLUSION", None)
    assert quant_extensions.grouped_int8_excluded(config) is False

    quant_extensions.register_grouped_int8_exclusion(lambda cfg: cfg is config)
    assert quant_extensions.grouped_int8_excluded(config) is True
    assert quant_extensions.grouped_int8_excluded(SimpleNamespace()) is False
    assert quant_extensions.grouped_int8_excluded(None) is False


def test_indexer_topk_extension_keeps_original_binding(monkeypatch):
    from vllm_iluvatar.model_executor.layers import sparse_attn_indexer

    original = sparse_attn_indexer.indexer_mqa_topk_fp8
    monkeypatch.setattr(sparse_attn_indexer, "_INDEXER_TOPK_EXTENSION", None)
    assert sparse_attn_indexer._fused_indexer_topk() is original

    def replacement(*args, **kwargs):
        return None

    sparse_attn_indexer.register_indexer_topk(replacement)
    assert sparse_attn_indexer._fused_indexer_topk() is replacement
    assert sparse_attn_indexer.indexer_mqa_topk_fp8 is original


def test_offload_policy_accepts_configs_without_transfer_fields():
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.policy import (
        is_tg300_dp8_offload_producer,
    )

    assert is_tg300_dp8_offload_producer(None) is False
    assert is_tg300_dp8_offload_producer(SimpleNamespace()) is False
    assert (
        is_tg300_dp8_offload_producer(
            SimpleNamespace(kv_transfer_config=None, parallel_config=None)
        )
        is False
    )


def test_offload_worker_state_keeps_archived_behavior(monkeypatch):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb, prefill

    monkeypatch.setattr(prefill, "producer_enabled", lambda _: False)
    monkeypatch.setattr(
        online_eplb, "_CQWorkerState", lambda config: ("cq", config), raising=True
    )
    import vllm_iluvatar.models.deepseek_v41.perf.ivcore30.policy as policy

    config = SimpleNamespace()
    monkeypatch.setattr(policy, "is_tg300_dp8_offload_producer", lambda _: True)
    assert online_eplb.CQWorkerState(config) is None

    monkeypatch.setattr(policy, "is_tg300_dp8_offload_producer", lambda _: False)
    assert online_eplb.CQWorkerState(config) == ("cq", config)
