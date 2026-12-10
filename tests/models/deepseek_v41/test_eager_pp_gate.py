# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ivcore30 eager PP exchange gating and mainline default preservation."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.v1.worker.gpu_worker import IluWorker


def _make_worker(
    *,
    model_type: str = "deepseek_v41",
    pp_size: int = 4,
    kv_role: str | None = "kv_producer",
):
    worker = object.__new__(IluWorker)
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
            is_kv_producer=kv_role in ("kv_producer", "kv_both"),
            is_kv_consumer=kv_role in ("kv_consumer", "kv_both"),
        )
    )
    parallel_cfg = SimpleNamespace(pipeline_parallel_size=pp_size)
    worker.parallel_config = parallel_cfg
    worker.vllm_config = SimpleNamespace(
        model_config=model_cfg,
        kv_transfer_config=kv_cfg,
        parallel_config=parallel_cfg,
    )
    return worker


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
    w_ok = _make_worker(model_type="deepseek_v41", pp_size=4, kv_role="kv_producer")
    w_decode = _make_worker(model_type="deepseek_v41", pp_size=4, kv_role="kv_consumer")
    w_mixed = _make_worker(model_type="deepseek_v41", pp_size=4, kv_role=None)
    w_both = _make_worker(model_type="deepseek_v41", pp_size=4, kv_role="kv_both")
    w_pp1 = _make_worker(model_type="deepseek_v41", pp_size=1, kv_role="kv_producer")
    w_other = _make_worker(model_type="qwen3", pp_size=4, kv_role="kv_producer")

    with patch("vllm_iluvatar.v1.worker.gpu_worker.is_ivcore30", return_value=True):
        assert w_ok._ivcore30_eager_pp_producer_enabled() is True
        assert w_decode._ivcore30_eager_pp_producer_enabled() is False
        assert w_mixed._ivcore30_eager_pp_producer_enabled() is False
        assert w_both._ivcore30_eager_pp_producer_enabled() is False
        assert w_pp1._ivcore30_eager_pp_producer_enabled() is False
        assert w_other._ivcore30_eager_pp_producer_enabled() is False

    with patch("vllm_iluvatar.v1.worker.gpu_worker.is_ivcore30", return_value=False):
        assert w_ok._ivcore30_eager_pp_producer_enabled() is False

    monkeypatch.setenv("VLLM_ILU_EAGER_PP_EXCHANGE_IVCORE30", "0")
    with patch("vllm_iluvatar.v1.worker.gpu_worker.is_ivcore30", return_value=True):
        assert w_ok._ivcore30_eager_pp_producer_enabled() is False
