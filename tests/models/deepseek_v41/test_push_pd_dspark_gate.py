# SPDX-License-Identifier: Apache-2.0
"""Unit tests for TG300 Push-PD DSpark k=4 gating and text-only consumer compat."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_iluvatar.ilu_patch.general_patches.patch_dsv41_pd_text_consumer import (
    make_resolve_mm_embedding_inputs,
)
from vllm_iluvatar.models.deepseek_v41.perf import (
    cq_decoder_layer,
    cq_pd_consumer_dspark_flex_k_eligible,
    is_tg300_push_pd_role,
)


def _make_vllm_config(
    *,
    model_type: str = "deepseek_v41",
    kv_connector: str | None = "IluNixlPushConnector",
    kv_role: str = "kv_consumer",
    kv_extra: dict | None = None,
    spec_k: int | None = 4,
    language_model_only: bool = True,
    enable_mm_embeds: bool = False,
    ec_transfer_config=None,
):
    hf_cfg = SimpleNamespace(
        model_type=model_type,
        num_hidden_layers=40,
        hidden_size=5120,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
    )
    mm_cfg = SimpleNamespace(
        language_model_only=language_model_only,
        enable_mm_embeds=enable_mm_embeds,
        allow_missing_mm_embeddings=False,
    )
    archs = (
        ("IluDeepseekV41VLForCausalLM",)
        if model_type in ("deepseek_v41", "deepseek_v41_text")
        else ("Qwen3ForCausalLM",)
    )
    model_cfg = SimpleNamespace(
        hf_config=hf_cfg,
        hf_text_config=hf_cfg,
        multimodal_config=mm_cfg,
        supports_multimodal_inputs=False,
        architectures=archs,
    )
    if kv_connector is None:
        kv_cfg = None
    else:
        kv_cfg = SimpleNamespace(
            kv_connector=kv_connector,
            kv_role=kv_role,
            kv_connector_extra_config=kv_extra or {},
            is_kv_producer=kv_role in ("kv_producer", "kv_both"),
            is_kv_consumer=kv_role in ("kv_consumer", "kv_both"),
        )
    parallel_cfg = SimpleNamespace(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=8,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_elastic_ep=False,
        enable_eplb=False,
        expert_placement_strategy="linear",
    )
    spec_cfg = (
        None
        if spec_k is None
        else SimpleNamespace(method="dspark", num_speculative_tokens=spec_k)
    )
    cache_cfg = SimpleNamespace(cache_dtype="fp8_e4m3")
    return SimpleNamespace(
        model_config=model_cfg,
        kv_transfer_config=kv_cfg,
        parallel_config=parallel_cfg,
        speculative_config=spec_cfg,
        cache_config=cache_cfg,
        ec_transfer_config=ec_transfer_config,
    )


def test_push_pd_role_accepts_direct_and_multi_with_push_connector() -> None:
    cfg_consumer = _make_vllm_config(
        kv_connector="IluNixlPushConnector", kv_role="kv_consumer"
    )
    cfg_producer_multi = _make_vllm_config(
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        kv_extra={
            "connectors": [
                {"kv_connector": "IluNixlPushConnector", "kv_role": "kv_producer"},
                {"kv_connector": "IluMooncakeStoreConnector", "kv_role": "kv_both"},
            ]
        },
    )
    with patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True):
        assert is_tg300_push_pd_role(cfg_consumer, role="consumer") is True
        assert is_tg300_push_pd_role(cfg_consumer, role="producer") is False
        assert is_tg300_push_pd_role(cfg_producer_multi, role="producer") is True
        assert is_tg300_push_pd_role(cfg_producer_multi, role="consumer") is False


def test_push_pd_role_rejects_non_push_multiconnector_and_mixed_mode() -> None:
    cfg_mooncake_opt = _make_vllm_config(
        kv_connector="MultiConnector",
        kv_role="kv_consumer",
        kv_extra={
            "connectors": [
                {"kv_connector": "OptNixlConnector", "kv_role": "kv_consumer"},
                {"kv_connector": "IluMooncakeStoreConnector", "kv_role": "kv_both"},
            ]
        },
    )
    cfg_standalone = _make_vllm_config(kv_connector=None)
    cfg_both = _make_vllm_config(kv_connector="IluNixlPushConnector", kv_role="kv_both")
    cfg_other_model = _make_vllm_config(model_type="qwen3")

    with patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True):
        assert is_tg300_push_pd_role(cfg_mooncake_opt, role="consumer") is False
        assert is_tg300_push_pd_role(cfg_standalone, role="consumer") is False
        assert is_tg300_push_pd_role(cfg_both, role="consumer") is False
        assert is_tg300_push_pd_role(cfg_both, role="producer") is False
        assert is_tg300_push_pd_role(cfg_other_model, role="consumer") is False

    with patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=False):
        cfg_ok = _make_vllm_config()
        assert is_tg300_push_pd_role(cfg_ok, role="consumer") is False


def test_dspark_flex_k_gate_and_cq_decoder_layer_bounds(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_ILU_DSV41_PD_DSPARK_FLEX_K", raising=False)
    cfg_push_k4 = _make_vllm_config(spec_k=4)
    cfg_push_k5 = _make_vllm_config(spec_k=5)
    cfg_push_k3 = _make_vllm_config(spec_k=3)
    cfg_mixed_k4 = _make_vllm_config(kv_connector=None, spec_k=4)

    with (
        patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True),
        patch("vllm.envs.VLLM_ILU_DECODE_EP_BACKEND", None, create=True),
    ):
        assert cq_pd_consumer_dspark_flex_k_eligible(cfg_push_k4) is True
        assert cq_pd_consumer_dspark_flex_k_eligible(cfg_mixed_k4) is False

        # k=3 must be rejected even on Push-PD consumer with updated message.
        with pytest.raises(ValueError, match="four- or five-token DSpark"):
            cq_decoder_layer(cfg_push_k3)

        # Ordinary mixed mode must remain strictly locked to k=5.
        with pytest.raises(ValueError, match="five-token DSpark"):
            cq_decoder_layer(cfg_mixed_k4)

        # Explicitly disabling via env=0 blocks k=4 on Push-PD consumer too.
        monkeypatch.setenv("VLLM_ILU_DSV41_PD_DSPARK_FLEX_K", "0")
        assert cq_pd_consumer_dspark_flex_k_eligible(cfg_push_k4) is False
        with pytest.raises(ValueError, match="five-token DSpark"):
            cq_decoder_layer(cfg_push_k4)

        # Re-enabled (default): both k=4 and k=5 pass spec validation (checked via cache error).
        monkeypatch.delenv("VLLM_ILU_DSV41_PD_DSPARK_FLEX_K", raising=False)
        for cfg in (cfg_push_k4, cfg_push_k5):
            cfg.cache_config.cache_dtype = "auto"
            with pytest.raises(ValueError, match="FP8 E4M3 KV cache"):
                cq_decoder_layer(cfg)


def test_text_only_pd_consumer_compat_patch() -> None:
    calls = []

    def fake_original(cfg):
        calls.append(cfg)
        cfg.model_config.multimodal_config.allow_missing_mm_embeddings = True
        cfg.model_config.multimodal_config.enable_mm_embeds = True

    wrapped = make_resolve_mm_embedding_inputs(fake_original)
    assert make_resolve_mm_embedding_inputs(wrapped) is wrapped

    # DeepSeek-V4.1 text-only kv_consumer without ec_transfer_config stays text-only.
    cfg_text_d = _make_vllm_config(
        kv_role="kv_consumer", language_model_only=True, enable_mm_embeds=False
    )
    wrapped(cfg_text_d)
    assert calls == []
    assert (
        cfg_text_d.model_config.multimodal_config.allow_missing_mm_embeddings is False
    )
    assert cfg_text_d.model_config.multimodal_config.enable_mm_embeds is False

    # Other models, multimodal mode, EC transfer, or producers delegate to upstream.
    for cfg in (
        _make_vllm_config(model_type="qwen3", kv_role="kv_consumer"),
        _make_vllm_config(kv_role="kv_consumer", language_model_only=False),
        _make_vllm_config(kv_role="kv_consumer", ec_transfer_config=SimpleNamespace()),
        _make_vllm_config(kv_role="kv_producer"),
    ):
        before = len(calls)
        wrapped(cfg)
        assert len(calls) == before + 1
        assert cfg.model_config.multimodal_config.enable_mm_embeds is True
