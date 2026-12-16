# SPDX-License-Identifier: Apache-2.0
"""Exercise target and MTP HiSparse registration without a device or weights."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.attention.backends.mla import index_group as upstream

from vllm_iluvatar.v1.attention.backends.mla import hisparse_helper as helper
from vllm_iluvatar.v1.attention.backends.mla import index_group as impl


@pytest.fixture
def registered_layouts(monkeypatch):
    """Run the real patch twice with isolated upstream bindings."""
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker
    from vllm.v1.hisparse import runtime

    from vllm_iluvatar.ilu_patch import general_patch
    from vllm_iluvatar.ilu_patch.general_patches.hisparse import patch_hisparse
    from vllm_iluvatar.v1.hisparse.runtime import (
        IluHiSparseCacheHandle,
        IluHiSparseRuntime,
    )

    # Unique sentinels keep rebind_module_func from touching other test imports.
    monkeypatch.setattr(runtime, "HiSparseRuntime", object())
    monkeypatch.setattr(runtime, "HiSparseCacheHandle", object())
    monkeypatch.setattr(
        worker,
        "HiSparseConnectorWorker",
        NS(
            initialize=Mock(),
            start_step=Mock(),
            _enqueue_layer_mirror=Mock(),
            _finish_mirror_phase=Mock(),
        ),
    )
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    monkeypatch.setattr(impl, "_ORIGINAL_REGISTER_LAYER", None)
    original = Mock(return_value=0)
    group = upstream.HiSparseMLAIndexGroup
    monkeypatch.setattr(group, "register_layer", original)
    monkeypatch.setattr(upstream, "_create_side_stream", lambda _: object())
    monkeypatch.setattr(upstream, "_create_event", object)
    patch_hisparse.register()
    patch_hisparse.register()
    assert group.register_layer is impl.ilu_hisparse_register_layer
    assert impl._ORIGINAL_REGISTER_LAYER is original
    assert runtime.HiSparseRuntime is IluHiSparseRuntime
    assert runtime.HiSparseCacheHandle is IluHiSparseCacheHandle
    assert worker.HiSparseConnectorWorker._ilu_in_step_patched
    return original


def _config():
    draft = NS(hidden_size=8, rms_norm_eps=1e-6, index_topk=4, index_kpool=4)
    return NS(
        attention_config=NS(hisparse_config=object()),
        cache_config=NS(cache_dtype="fp8"),
        scheduler_config=NS(max_num_batched_tokens=2),
        speculative_config=NS(draft_model_config=NS(hf_config=draft)),
        quant_config=None,
    )


def _mtp_builder(monkeypatch, model, config, indices):
    # Capture the actual builder handed to the draft decoder.
    decoder = Mock(return_value=torch.nn.Identity())
    if model == "glm5next":
        from vllm_iluvatar.models.glm5next import mtp

        monkeypatch.setattr(mtp, "current_platform", NS(device_type="cpu"))
        monkeypatch.setattr(mtp, "glm5next_topk_buffer_width", lambda *_: 4)
        monkeypatch.setattr(mtp, "RMSNorm", torch.nn.Identity)
        monkeypatch.setattr(mtp, "IluGlm5NextSharedHead", torch.nn.Identity)
        monkeypatch.setattr(mtp, "IluGlm5NextEhProj", torch.nn.Identity)
        monkeypatch.setattr(mtp, "IluGlm5NextDecoderLayer", decoder)
        mtp.IluGlm5NextMultiTokenPredictorLayer(config, "layers.1")
        assert decoder.call_args.kwargs["is_mtp_layer"]
    else:
        from vllm_iluvatar.models.glm_moe_dsa import mtp

        layer = mtp.IluGlmMoeDsaMultiTokenPredictorLayer
        if model == "hy_v4":
            from vllm_iluvatar.models.hy_v4.mtp import HYV4MultiTokenPredictorLayer

            layer = HYV4MultiTokenPredictorLayer
        for name in ("RMSNorm", "ReplicatedLinear", "SharedHead"):
            monkeypatch.setattr(mtp, name, torch.nn.Identity)
        monkeypatch.setattr(layer, "decoder_layer_cls", decoder)
        layer(config, indices, "layers.1")
    return decoder.call_args.kwargs["index_group_builder"]


@pytest.mark.parametrize("mtp", [False, True], ids=["target", "mtp"])
@pytest.mark.parametrize("model", ["glm_moe_dsa", "hy_v4", "glm5next"])
def test_hisparse_fp8_registration(monkeypatch, registered_layouts, model, mtp):
    config = _config()
    indices = torch.empty((2, 4), dtype=torch.int32, device="cpu")
    monkeypatch.setattr(helper, "get_sparse_mla_index_group_max_rows", lambda _: 2)
    if model == "glm5next":
        from vllm_iluvatar.models.glm5next import attention

        monkeypatch.setattr(
            attention, "glm5next_fp8_attn_enabled_for_config", lambda _: True
        )
        monkeypatch.setattr(
            attention, "get_sparse_mla_index_group_max_rows", lambda _: 2
        )
        make_builder = attention.glm5next_index_group_builder
        # The NoPE builder runs before installation of the public FP8 spec.
        width, tag = 512, "auto"
        expected = (512, torch.float8_e4m3fn)
    else:
        make_builder = helper.make_hisparse_index_group_builder
        # HYV4 exposes an auto facade even for packed FP8.
        width, tag = impl.hisparse_register_layout(
            use_fp8_packed=True,
            head_size=576,
            kv_cache_dtype="auto" if model == "hy_v4" else "fp8",
        )
        assert (width, tag) == (640, "fp8_glm_dsa")
        expected = (640, torch.uint8)

    builder = (
        _mtp_builder(monkeypatch, model, config, indices)
        if mtp
        else make_builder(config, indices)
    )
    factory = Mock(side_effect=lambda *a, **kw: NS())
    monkeypatch.setattr(impl, "create_hisparse_cache_handle", factory)
    registered_layouts.side_effect = AssertionError("unexpected fallback")
    for i in range(2):
        group, idx = builder.register_layer(
            i == 0, config, head_size=width, kv_cache_dtype=tag
        )
        assert idx == i
        assert len(group.caches) == i + 1
        kwargs = factory.call_args.kwargs
        assert (kwargs["row_width"], kwargs["kv_dtype"]) == expected
        assert kwargs["is_index_group_leader"] == (i == 0)
    assert factory.call_count == 2
    assert config.cache_config.cache_dtype == "fp8"


@pytest.mark.parametrize("mtp", [False, True], ids=["target", "mtp"])
def test_glm5next_disabled_keeps_public_dtype(monkeypatch, registered_layouts, mtp):
    from vllm_iluvatar.models.glm5next import attention

    monkeypatch.setattr(
        attention, "glm5next_fp8_attn_enabled_for_config", lambda _: False
    )
    monkeypatch.setattr(attention, "get_sparse_mla_index_group_max_rows", lambda _: 2)
    config = _config()
    config.model_config = NS(architectures=["Glm5NextForCausalLM"])
    indices = torch.empty((2, 4), dtype=torch.int32, device="cpu")
    builder = (
        _mtp_builder(monkeypatch, "glm5next", config, indices)
        if mtp
        else attention.glm5next_index_group_builder(config, indices)
    )
    original = registered_layouts
    group, _ = builder.register_layer(
        True, config, head_size=512, kv_cache_dtype="fp8_e4m3"
    )
    original.assert_called_once_with(
        group, config, head_size=512, kv_cache_dtype="fp8_e4m3"
    )


@pytest.mark.parametrize(
    "dtype,width",
    [
        ("fp8", 640),
        ("fp8_e4m3", 640),
        ("fp8_e4m3", 512),
        ("auto", 576),
        ("fp8_ds_mla", 576),
    ],
)
def test_hisparse_standard_layout_delegates(monkeypatch, dtype, width):
    original = Mock()
    monkeypatch.setattr(impl, "_ORIGINAL_REGISTER_LAYER", original)
    config = NS(model_config=NS(architectures=["OtherModel"]))
    group = object()
    result = impl.ilu_hisparse_register_layer(
        group, config, head_size=width, kv_cache_dtype=dtype
    )
    assert result is original.return_value
    original.assert_called_once_with(
        group, config, head_size=width, kv_cache_dtype=dtype
    )
