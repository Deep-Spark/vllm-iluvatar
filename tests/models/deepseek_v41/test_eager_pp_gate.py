# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ivcore30 eager PP exchange gating and mainline default preservation."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.models.deepseek_v41.perf.prefill import producer_enabled


def _make_config(
    *,
    model_type: str = "deepseek_v41",
    pp_size: int = 4,
    kv_role: str | None = "kv_producer",
):
    archs = (
        ("IluDeepseekV41VLForCausalLM",)
        if model_type in ("deepseek_v41", "deepseek_v41_text")
        else ("Qwen3ForCausalLM",)
    )
    hf_cfg = SimpleNamespace(model_type=model_type)
    model_cfg = SimpleNamespace(
        hf_config=hf_cfg, hf_text_config=hf_cfg, architectures=archs
    )
    kv_cfg = (
        None
        if kv_role is None
        else SimpleNamespace(
            kv_role=kv_role,
            kv_connector="IluNixlPushConnector",
            kv_connector_extra_config={},
            is_kv_producer=kv_role in ("kv_producer", "kv_both"),
            is_kv_consumer=kv_role in ("kv_consumer", "kv_both"),
        )
    )
    parallel_cfg = SimpleNamespace(pipeline_parallel_size=pp_size)
    return SimpleNamespace(
        model_config=model_cfg,
        kv_transfer_config=kv_cfg,
        parallel_config=parallel_cfg,
    )


def test_mainline_defaults_preserved(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_ILU_DSV41_PERF", raising=False)
    monkeypatch.delenv("VLLM_ILU_EAGER_PP_EXCHANGE_IVCORE30", raising=False)
    assert ilu_envs.VLLM_ILU_DSV41_PERF is False
    assert ilu_envs.VLLM_ILU_EAGER_PP_EXCHANGE_IVCORE30 is False
    assert not hasattr(ilu_envs, "VLLM_ILU_PREFILL_SUPPLY_SHORT_BUDGET")


def test_eager_pp_exchange_strictly_gated_to_ivcore30_dsv41_pp_producer(
    monkeypatch,
) -> None:
    monkeypatch.setenv("VLLM_ILU_EAGER_PP_EXCHANGE_IVCORE30", "1")
    w_ok = _make_config(model_type="deepseek_v41", pp_size=4, kv_role="kv_producer")
    w_decode = _make_config(model_type="deepseek_v41", pp_size=4, kv_role="kv_consumer")
    w_mixed = _make_config(model_type="deepseek_v41", pp_size=4, kv_role=None)
    w_both = _make_config(model_type="deepseek_v41", pp_size=4, kv_role="kv_both")
    w_pp1 = _make_config(model_type="deepseek_v41", pp_size=1, kv_role="kv_producer")
    w_other = _make_config(model_type="qwen3", pp_size=4, kv_role="kv_producer")

    with patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True):
        assert producer_enabled(w_ok) is True
        assert producer_enabled(w_decode) is False
        assert producer_enabled(w_mixed) is False
        assert producer_enabled(w_both) is False
        assert producer_enabled(w_pp1) is False
        assert producer_enabled(w_other) is False

    with patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=False):
        assert producer_enabled(w_ok) is False

    monkeypatch.setenv("VLLM_ILU_EAGER_PP_EXCHANGE_IVCORE30", "0")
    with patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True):
        assert producer_enabled(w_ok) is False


def test_eager_pp_sends_fresh_buffers_in_receiver_order(monkeypatch):
    import torch
    from vllm.sequence import IntermediateTensors

    from vllm_iluvatar.models.deepseek_v41.model import IluDeepseekV41Model
    from vllm_iluvatar.models.deepseek_v41.perf.producer import ProducerModel

    stage = ProducerModel.__new__(ProducerModel)
    torch.nn.Module.__init__(stage)
    stage.start_layer = stage.end_layer = 0
    keys = (
        "hidden_states",
        "pre_mix",
        "main_kv",
        "main_kv_scales",
        "indexer_kv",
        "topk",
        "candidates",
        "input_ids",
        "aux_hidden_states",
    )
    source = IntermediateTensors({k: torch.tensor([i]) for i, k in enumerate(keys)})
    monkeypatch.setattr(IluDeepseekV41Model, "_forward", lambda *args: source)
    stage.eager_pp_exchange = False
    assert stage(None, None, None) is source
    stage.eager_pp_exchange = True
    sent = stage(None, None, None)
    assert list(sent.tensors) == [*keys[:2], "input_ids", *keys[2:7], keys[-1]]
    for key in keys:
        torch.testing.assert_close(sent[key], source[key])
        assert (sent[key].data_ptr() == source[key].data_ptr()) == (
            key in (*keys[:2], keys[-1])
        )
