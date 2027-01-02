# SPDX-License-Identifier: Apache-2.0
"""Unit tests for TG300 Push-PD DSpark k=4 gating and text-only consumer compat."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import (
    cq_decoder_layer,
    cq_pd_consumer_dspark_flex_k_eligible,
    is_tg300_push_pd_role,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.text_consumer import (
    make_resolve_mm_embedding_inputs,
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
    cfg_mooncake_pull = _make_vllm_config(
        kv_connector="MultiConnector",
        kv_role="kv_consumer",
        kv_extra={
            "connectors": [
                {"kv_connector": "IluNixlPullConnector", "kv_role": "kv_consumer"},
                {"kv_connector": "IluMooncakeStoreConnector", "kv_role": "kv_both"},
            ]
        },
    )
    cfg_standalone = _make_vllm_config(kv_connector=None)
    cfg_both = _make_vllm_config(kv_connector="IluNixlPushConnector", kv_role="kv_both")
    cfg_other_model = _make_vllm_config(model_type="qwen3")

    with patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True):
        assert is_tg300_push_pd_role(cfg_mooncake_pull, role="consumer") is False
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
    cfg_push_k6 = _make_vllm_config(spec_k=6)
    cfg_mixed_k4 = _make_vllm_config(kv_connector=None, spec_k=4)

    with (
        patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True),
        patch("vllm.envs.VLLM_ILU_DECODE_EP_BACKEND", None, create=True),
    ):
        assert cq_pd_consumer_dspark_flex_k_eligible(cfg_push_k4) is True
        assert cq_pd_consumer_dspark_flex_k_eligible(cfg_mixed_k4) is False

        # k=6 must be rejected even on Push-PD consumer with updated message.
        with pytest.raises(ValueError, match="1..5-token DSpark"):
            cq_decoder_layer(cfg_push_k6)

        # Ordinary mixed mode must remain strictly locked to k=5.
        with pytest.raises(ValueError, match="five-token DSpark"):
            cq_decoder_layer(cfg_mixed_k4)

        # Explicitly disabling via env=0 blocks k=4 on Push-PD consumer too.
        monkeypatch.setenv("VLLM_ILU_DSV41_PD_DSPARK_FLEX_K", "0")
        assert cq_pd_consumer_dspark_flex_k_eligible(cfg_push_k4) is False
        with pytest.raises(ValueError, match="five-token DSpark"):
            cq_decoder_layer(cfg_push_k4)

        # Re-enabled (default): k in 1..5 pass spec validation (checked via cache error).
        monkeypatch.delenv("VLLM_ILU_DSV41_PD_DSPARK_FLEX_K", raising=False)
        for cfg in (
            _make_vllm_config(spec_k=1),
            _make_vllm_config(spec_k=2),
            cfg_push_k3,
            cfg_push_k4,
            cfg_push_k5,
        ):
            cfg.cache_config.cache_dtype = "auto"
            with pytest.raises(ValueError, match="FP8 E4M3 KV cache"):
                cq_decoder_layer(cfg)


@patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True)
def test_text_only_pd_consumer_compat_patch(arch) -> None:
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
        _make_vllm_config(kv_connector="IluNixlPullConnector"),
        _make_vllm_config(enable_mm_embeds=True),
        _make_vllm_config(kv_role="kv_consumer", language_model_only=False),
        _make_vllm_config(kv_role="kv_consumer", ec_transfer_config=SimpleNamespace()),
        _make_vllm_config(kv_role="kv_producer"),
    ):
        before = len(calls)
        wrapped(cfg)
        assert len(calls) == before + 1
        assert cfg.model_config.multimodal_config.enable_mm_embeds is True

    arch.return_value = False
    wrapped(cfg_text_d)
    assert calls[-1] is cfg_text_d


def test_worker_config_and_cq_state():
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import settings, wiring
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.online_eplb import (
        CQWorkerState,
    )

    default = "vllm_iluvatar.v1.worker.gpu_worker.IluWorker"
    with (
        patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True),
        patch.object(settings, "VLLM_ILU_EAGER_PP_EXCHANGE_IVCORE30", True),
    ):
        for role in ("kv_producer", "kv_consumer", "kv_both"):
            cfg = _make_vllm_config(kv_role=role)
            cfg.parallel_config.pipeline_parallel_size = 4
            cfg.parallel_config.worker_cls = default
            wiring.select_worker(cfg)
            if role == "kv_producer":
                assert cfg.parallel_config.worker_cls.endswith(
                    ".perf.ivcore30.producer.worker.ProducerWorker"
                )
                assert CQWorkerState(cfg) is None
            else:
                assert cfg.parallel_config.worker_cls == default
            cfg.parallel_config.worker_cls = "my.worker.CustomWorker"
            wiring.select_worker(cfg)
            assert cfg.parallel_config.worker_cls == "my.worker.CustomWorker"


def test_conflicting_push_roles_do_not_route():
    cfg = _make_vllm_config(
        kv_connector="MultiConnector",
        kv_extra={
            "connectors": [
                {"kv_connector": "IluNixlPushConnector"},
                {"kv_connector": "IluNixlPushConnector", "kv_role": "kv_producer"},
            ]
        },
    )
    with patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True):
        assert not is_tg300_push_pd_role(cfg, role="consumer")


def test_perf_registration_once_and_scoped(monkeypatch):
    from vllm import config, envs

    from vllm_iluvatar import ilu_register
    from vllm_iluvatar.ilu_patch import general_patch
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import settings

    calls = []

    class Config:
        def _resolve_mm_embedding_inputs(self):
            calls.append(self)
            return "upstream"

    original = Config._resolve_mm_embedding_inputs
    monkeypatch.setattr(config, "VllmConfig", Config)
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    monkeypatch.setattr(ilu_register, "_OOT_MODEL_PACKAGES", [])
    monkeypatch.setattr(envs, "environment_variables", {})
    monkeypatch.setitem(vars(envs), "VLLM_ILU_DSV41_PERF", False)
    with (
        patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True),
        patch("vllm.ModelRegistry", create=True) as registry,
    ):
        ilu_register._register_models()
        registry.register_model.assert_not_called()
        assert Config._resolve_mm_embedding_inputs is original
        assert not envs.environment_variables
        monkeypatch.setitem(vars(envs), "VLLM_ILU_DSV41_PERF", True)
        ilu_register._register_models()
        wrapped = Config._resolve_mm_embedding_inputs
        assert wrapped is not original
        assert len(registry.register_model.call_args_list) == 5
        ilu_register._register_models()
        assert Config._resolve_mm_embedding_inputs is wrapped
        assert set(settings._READERS) == {
            "VLLM_ILU_DSV41_EP8_RELAY_PROFILE",
            "VLLM_ILU_DSV41_EP8_RELAY_MAX_ROWS",
            "VLLM_ILU_DSV41_STANDALONE_PRODUCER",
            "VLLM_ILU_DSV41_EP_SWAP",
            "VLLM_ILU_DSV41_ALLOW_MTP3",
            "VLLM_ILU_DSV41_EP_P2P",
            "VLLM_ILU_DSV41_PD_DSPARK_FLEX_K",
            "VLLM_ILU_EAGER_PP_EXCHANGE_IVCORE30",
            "VLLM_ILU_PREFILL_OPS_300",
            "VLLM_ILU_PREFILL_OPS_300_STRICT",
            "VLLM_ILU_PREFILL_MHC_FUSE_300",
            "VLLM_ILU_PREFILL_ENGRAM_OPT_300",
            "VLLM_ILU_PREFILL_ENGRAM_CTAS",
            "VLLM_ILU_PREFILL_OPS_300_LIB_DIR",
            "VLLM_ILU_DSV41_SWA_REUSE",
            "VLLM_ILU_DSV41_DECODE_DIRECT_TOPK",
            "VLLM_ILU_DSV41_STEADY_DRAFT",
            "VLLM_ILU_DSV41_EP16_DISP_MAX_TOK",
            "VLLM_ILU_DSV41_EP16_OWNER_MAX_TOK",
            "VLLM_ILU_DSV41_EP16_DRAFT_VOCAB",
            "VLLM_ILU_DSV41_EXTENDED_INDEXER",
            "VLLM_ILU_DSV41_PREFILL_ADAPTIVE_GEMM",
            "VLLM_ILU_W4A8_PREFILL_W2_V2",
            "DSV41_SERIAL_ENGRAM",
            "DSV41_FORCE_COLLECTIVE_EP",
            "VLLM_ILU_DSV41_EPLB_EXTRA_SLOTS",
        }
        assert envs.environment_variables == settings._READERS

    default = "vllm_iluvatar.v1.worker.gpu_worker.IluWorker"
    prod = _make_vllm_config(kv_role="kv_producer")
    prod.parallel_config.pipeline_parallel_size = 4
    consumer = _make_vllm_config()
    other = _make_vllm_config(model_type="qwen3")
    with (
        patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True),
        patch.object(settings, "VLLM_ILU_EAGER_PP_EXCHANGE_IVCORE30", True),
    ):
        for cfg in (prod, consumer, other):
            cfg.parallel_config.worker_cls = default
        assert wrapped(prod) == "upstream"
        assert wrapped(consumer) is None
        assert wrapped(other) == "upstream"
        assert calls == [prod, other]
        assert prod.parallel_config.worker_cls.endswith(
            ".producer.worker.ProducerWorker"
        )
        assert (
            consumer.parallel_config.worker_cls
            == other.parallel_config.worker_cls
            == default
        )


def test_target_model_and_state_are_selected_per_instance(monkeypatch):
    import sys
    from contextlib import nullcontext

    import torch

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import target
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.producer import model

    wrapper = target.CQForCausalLM
    for name in (
        "_mark_tower_model",
        "_tower_on_first_pp_stage_only",
        "_mark_language_model",
    ):
        monkeypatch.setattr(wrapper, name, lambda *a: nullcontext())
    for name in ("DeepseekV4ViT", "DeepseekV4Aligner"):
        monkeypatch.setattr(target, name, lambda cfg: torch.nn.Identity())
    monkeypatch.setattr(target, "is_vit_use_data_parallel", lambda n: False)
    monkeypatch.setattr(target, "_make_vl_weights_mapper", lambda: None)

    class Producer:
        def __init__(self, **kw):
            self.make_empty_intermediate_tensors = object()

        @staticmethod
        def get_model_state_cls():
            return "p-state"

    class Consumer(Producer):
        pass

    monkeypatch.setattr(model, "ProducerTextModel", Producer)
    monkeypatch.setitem(
        sys.modules,
        target.__package__ + ".model",
        SimpleNamespace(CQTextModel=Consumer),
    )
    monkeypatch.setitem(
        sys.modules,
        target.__package__ + ".model_state",
        SimpleNamespace(CQModelState="d-state"),
    )

    def make(role):
        cfg = _make_vllm_config(kv_role=role)
        cfg.model_config.hf_config.vision_n_heads = 1
        cfg.model_config.dtype = torch.bfloat16
        if role == "kv_producer":
            cfg.parallel_config.pipeline_parallel_size = 4
        return wrapper(vllm_config=cfg)

    with patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True):
        prod = make("kv_producer")
        for other in ("kv_consumer", "kv_both"):
            cq = make(other)
            assert type(cq.language_model) is Consumer
            assert cq.get_model_state_cls() == "d-state"
        assert type(prod.language_model) is Producer
        assert prod.get_model_state_cls() == "p-state"
        assert (
            prod.make_empty_intermediate_tensors
            is prod.language_model.make_empty_intermediate_tensors
        )


def test_allow_mtp3_ep8_standalone_policy(monkeypatch) -> None:
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.policy import dspark_steps

    cfg_ep8_k3 = _make_vllm_config(kv_connector=None, spec_k=3)
    cfg_ep8_k4 = _make_vllm_config(kv_connector=None, spec_k=4)
    cfg_ep16_k3 = _make_vllm_config(kv_connector=None, spec_k=3)
    cfg_ep16_k3.parallel_config.data_parallel_size = 16
    cfg_tp2_k3 = _make_vllm_config(kv_connector=None, spec_k=3)
    cfg_tp2_k3.parallel_config.tensor_parallel_size = 2
    cfg_pp2_k3 = _make_vllm_config(kv_connector=None, spec_k=3)
    cfg_pp2_k3.parallel_config.pipeline_parallel_size = 2
    cfg_no_ep_k3 = _make_vllm_config(kv_connector=None, spec_k=3)
    cfg_no_ep_k3.parallel_config.enable_expert_parallel = False
    cfg_pd_k3 = _make_vllm_config(spec_k=3)

    monkeypatch.delenv("VLLM_ILU_DSV41_ALLOW_MTP3", raising=False)
    assert dspark_steps(cfg_ep8_k3) == (5,)

    monkeypatch.setenv("VLLM_ILU_DSV41_ALLOW_MTP3", "true")
    with (
        patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True),
        patch("vllm.envs.VLLM_ILU_DECODE_EP_BACKEND", None, create=True),
    ):
        assert dspark_steps(cfg_ep8_k3) == (3, 5)
        assert dspark_steps(cfg_ep16_k3) == (5,)
        assert dspark_steps(cfg_tp2_k3) == (5,)
        assert dspark_steps(cfg_pp2_k3) == (5,)
        assert dspark_steps(cfg_no_ep_k3) == (5,)
        assert dspark_steps(cfg_pd_k3) == (1, 2, 3, 4, 5)

        cfg_ep8_k3.cache_config.cache_dtype = "auto"
        with pytest.raises(ValueError, match="FP8 E4M3 KV cache"):
            cq_decoder_layer(cfg_ep8_k3)

        with pytest.raises(ValueError, match="three- or five-token DSpark"):
            cq_decoder_layer(cfg_ep8_k4)


@pytest.mark.usefixtures("require_dsv41_kernels")
def test_ep_p2p_defaults_to_ep8_only(monkeypatch) -> None:
    from unittest.mock import Mock

    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import (
        cq_ep8_p2p_auto_eligible,
        dspark,
        ep_p2p,
    )

    def _make_cfg(
        *,
        dp=8,
        tp=1,
        pp=1,
        ep=True,
        ubatch=False,
        v2=True,
        cg=CUDAGraphMode.FULL_DECODE_ONLY,
        method="dspark",
        steps=5,
    ):
        return SimpleNamespace(
            use_v2_model_runner=v2,
            parallel_config=SimpleNamespace(
                data_parallel_size=dp,
                tensor_parallel_size=tp,
                pipeline_parallel_size=pp,
                enable_expert_parallel=ep,
                use_ubatching=ubatch,
                enable_elastic_ep=False,
                enable_eplb=False,
            ),
            compilation_config=SimpleNamespace(cudagraph_mode=cg),
            speculative_config=SimpleNamespace(
                method=method, num_speculative_tokens=steps
            ),
        )

    cfg_ep8_k5 = _make_cfg(steps=5)
    cfg_ep8_k3 = _make_cfg(steps=3)
    cfg_ep8_k4 = _make_cfg(steps=4)
    cfg_ep8_ubatch = _make_cfg(ubatch=True)
    cfg_ep8_no_cg = _make_cfg(cg=CUDAGraphMode.NONE)
    cfg_ep8_v1 = _make_cfg(v2=False)
    cfg_ep16_k5 = _make_cfg(dp=16, steps=5)

    assert cq_ep8_p2p_auto_eligible(cfg_ep8_k5) is True
    for bad_cfg in (
        cfg_ep8_k3,
        cfg_ep8_k4,
        cfg_ep8_ubatch,
        cfg_ep8_no_cg,
        cfg_ep8_v1,
        cfg_ep16_k5,
        None,
    ):
        assert cq_ep8_p2p_auto_eligible(bad_cfg) is False

    monkeypatch.delenv("VLLM_ILU_DSV41_EP_P2P", raising=False)
    assert ep_p2p.load_ep_p2p_ops(8, cfg_ep8_k5) is ep_p2p.ep_comm
    assert ep_p2p.load_ep_p2p_ops(8, cfg_ep8_k3) is None
    assert ep_p2p.load_ep_p2p_ops(8, cfg_ep8_k4) is None
    assert ep_p2p.load_ep_p2p_ops(8, cfg_ep8_ubatch) is None
    assert ep_p2p.load_ep_p2p_ops(8, cfg_ep8_no_cg) is None
    assert ep_p2p.load_ep_p2p_ops(16, cfg_ep16_k5) is None

    monkeypatch.setenv("VLLM_ILU_DSV41_EP_P2P", "0")
    assert ep_p2p.load_ep_p2p_ops(8, cfg_ep8_k5) is None

    monkeypatch.setenv("VLLM_ILU_DSV41_EP_P2P", "1")
    assert ep_p2p.load_ep_p2p_ops(16, cfg_ep16_k5) is ep_p2p.ep_comm
    assert ep_p2p.load_ep_p2p_ops(8, cfg_ep8_k3) is ep_p2p.ep_comm
    assert ep_p2p.load_ep_p2p_ops(8, cfg_ep8_k4) is ep_p2p.ep_comm

    # Draft process_weights_after_loading must obey the same full-graph/ubatching/auto scope as Target.
    monkeypatch.delenv("VLLM_ILU_DSV41_EP_P2P", raising=False)
    dp_group = SimpleNamespace(world_size=8, cpu_group=object())
    monkeypatch.setattr(dspark, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(
        "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.layer.prepare_cq_layer_weights",
        lambda layers: None,
    )
    get_ctx = Mock()
    monkeypatch.setattr(ep_p2p, "get_ep_p2p_context", get_ctx)

    for blocked_cfg in (cfg_ep8_no_cg, cfg_ep8_ubatch):
        draft = dspark.CQDraftModel.__new__(dspark.CQDraftModel)
        draft._vllm_config = blocked_cfg
        draft.model = SimpleNamespace(layers=[])
        draft.process_weights_after_loading()
    get_ctx.assert_not_called()

    draft_ok = dspark.CQDraftModel.__new__(dspark.CQDraftModel)
    draft_ok._vllm_config = cfg_ep8_k5
    draft_ok.model = SimpleNamespace(layers=[])
    draft_ok.process_weights_after_loading()
    get_ctx.assert_called_once_with(dp_group, 16, 3, vllm_config=cfg_ep8_k5)


@pytest.mark.usefixtures("require_dsv41_kernels")
def test_cq_decode_meta_backends_are_scoped_to_cq_subclasses() -> None:
    from vllm_iluvatar.models.deepseek_v41.attention import IluDeepseekV41Attention
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.attention import CQAttention
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.decode_meta import (
        CQFlashMLABackend,
        CQFlashMLAMetadataBuilder,
        CQIndexerBackend,
        CQIndexerMetadataBuilder,
        CQIndexerRatio2Backend,
        bind_cq_indexer_backend,
    )
    from vllm_iluvatar.models.deepseek_v41.sparse_mla import (
        IluDeepseekV4FlashMLABackend,
        IluDeepseekV4FlashMLAMetadataBuilder,
    )
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepseekV41IndexerBackend,
        IluDeepseekV41IndexerMetadataBuilder,
        IluDeepseekV41IndexerRatio2Backend,
    )

    # Default V4.1 attention / indexer stay strictly on baseline builders (no PERF coupling).
    assert IluDeepseekV41Attention.backend_cls is IluDeepseekV4FlashMLABackend
    assert (
        IluDeepseekV4FlashMLABackend.get_builder_cls()
        is IluDeepseekV4FlashMLAMetadataBuilder
    )
    assert (
        IluDeepseekV41IndexerBackend.get_builder_cls()
        is IluDeepseekV41IndexerMetadataBuilder
    )
    assert (
        IluDeepseekV41IndexerRatio2Backend.get_builder_cls()
        is IluDeepseekV41IndexerMetadataBuilder
    )

    # CQAttention uses CQ-scoped backend & metadata builder subclasses.
    assert CQAttention.backend_cls is CQFlashMLABackend
    assert CQFlashMLABackend.get_builder_cls() is CQFlashMLAMetadataBuilder
    assert issubclass(CQFlashMLABackend, IluDeepseekV4FlashMLABackend)
    assert CQIndexerBackend.get_builder_cls() is CQIndexerMetadataBuilder
    assert CQIndexerRatio2Backend.get_builder_cls() is CQIndexerMetadataBuilder
    assert issubclass(CQIndexerBackend, IluDeepseekV41IndexerBackend)
    assert issubclass(CQIndexerRatio2Backend, IluDeepseekV41IndexerRatio2Backend)

    # bind_cq_indexer_backend binds per-instance k_cache.get_attn_backend cleanly.
    k_cache_r1 = SimpleNamespace(
        compress_ratio=1, get_attn_backend=lambda: IluDeepseekV41IndexerBackend
    )
    k_cache_r2 = SimpleNamespace(
        compress_ratio=2, get_attn_backend=lambda: IluDeepseekV41IndexerRatio2Backend
    )
    bind_cq_indexer_backend(k_cache_r1)
    bind_cq_indexer_backend(k_cache_r2)
    with patch(
        "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.decode_meta.indexer_kv_dtype",
        return_value="fp8",
    ):
        assert k_cache_r1.get_attn_backend() is CQIndexerBackend
        assert k_cache_r2.get_attn_backend() is CQIndexerBackend
    with patch(
        "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.decode_meta.indexer_kv_dtype",
        return_value="int8",
    ):
        assert k_cache_r1.get_attn_backend() is CQIndexerBackend
        assert k_cache_r2.get_attn_backend() is CQIndexerRatio2Backend
