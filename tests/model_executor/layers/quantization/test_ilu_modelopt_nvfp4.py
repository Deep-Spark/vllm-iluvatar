# SPDX-License-Identifier: Apache-2.0
"""NVFP4 dispatch, host staging, local-expert coverage and activation contracts."""

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config

import vllm_iluvatar.model_executor.layers.quantization.backends.fp4.nvfp4_moe as impl
import vllm_iluvatar.model_executor.layers.quantization.configs.modelopt.nvfp4 as pure
import vllm_iluvatar.model_executor.layers.quantization.configs.mxfp8 as mixed
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    MoEComputeSelection,
)

# The conversion tests pin the ix30 target, which is selected on ivcore30; the
# method reaches it from any host because selection is an explicit field.
IX30 = MoEComputeSelection("ixmm_fp4fp8", "fp4fp8", "ivcore30")
_REQUIRES_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="dummy contract weights are allocated on the compute device",
)
IX11 = MoEComputeSelection("ixinfer_w4a8", "NN", "ivcore11")

NUM_EXPERTS = 2
HIDDEN = 256
INTERMEDIATE = 256
# ixinfer NN pads w13 N 192 -> 256 and w2 K 96 -> 128.
PAD_INTERMEDIATE = 96
NVFP4_GROUP = 16


def method(selection=IX30, **kwargs):
    m = impl.IluModelOptNvFp4MoEMethod(
        ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=16),
        MagicMock(),
        **kwargs,
    )
    m.selection = selection
    return m


def weights(intermediate=INTERMEDIATE):
    layer = torch.nn.Module()
    layer.num_experts = NUM_EXPERTS
    layer.moe_config = SimpleNamespace(
        hidden_dim=HIDDEN,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=intermediate,
        ep_rank=0,
    )
    layer.local_num_experts = layer.global_num_experts = NUM_EXPERTS
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    w13_n = 2 * intermediate
    packed_hidden = HIDDEN // 2
    packed_inter = intermediate // 2
    for name, shape, dtype in (
        ("w13_weight", (NUM_EXPERTS, w13_n, packed_hidden), torch.uint8),
        ("w2_weight", (NUM_EXPERTS, HIDDEN, packed_inter), torch.uint8),
        (
            "w13_weight_scale",
            (NUM_EXPERTS, w13_n, HIDDEN // NVFP4_GROUP),
            torch.float8_e4m3fn,
        ),
        (
            "w2_weight_scale",
            (NUM_EXPERTS, HIDDEN, intermediate // NVFP4_GROUP),
            torch.float8_e4m3fn,
        ),
        ("w13_weight_scale_2", (NUM_EXPERTS, 2), torch.float32),
        ("w2_weight_scale_2", (NUM_EXPERTS,), torch.float32),
        ("w13_input_scale", (NUM_EXPERTS, 2), torch.float32),
        ("w2_input_scale", (NUM_EXPERTS,), torch.float32),
    ):
        layer.register_parameter(
            name,
            torch.nn.Parameter(
                torch.ones(shape).to(dtype),
                requires_grad=False,
            ),
        )
    return layer


def mock_ixmm(monkeypatch):
    def convert(w, s, g):
        e, n, k = w.shape
        return torch.full((e, k, n), 7, dtype=torch.uint8, device=w.device), torch.ones(
            e, k * 2 // impl._IXMM_GROUP_SIZE, n, device=w.device
        )

    monkeypatch.setattr(impl, "preprocess_nvfp4_weight_for_ixmm", convert)


def mock_w4a8(monkeypatch):
    from vllm_iluvatar.model_executor.layers.quantization.conversions import (
        nvfp4_to_w4a8 as conv,
    )

    def convert(weight, scale, global_scale, out_weight, out_scale, *, weight_format):
        out_weight.fill_(7)
        out_scale.fill_(1)

    monkeypatch.setattr(conv, "convert_nvfp4_to_w4a8", convert)
    monkeypatch.setattr(impl, "convert_nvfp4_to_w4a8", convert)


def fill_created_weights(layer):
    for param in layer.parameters():
        param.data.fill_(1)


def test_method_defaults_keep_the_nvfp4_source_off_gpu():
    m = method()
    assert m.stage_on_cpu
    assert m.requires_device_loading is False


def test_pure_config_host_stages_the_same_method(monkeypatch):
    class Experts(torch.nn.Module):
        moe_config = MagicMock()

    monkeypatch.setattr(pure, "RoutedExperts", Experts)
    fallback = object()
    monkeypatch.setattr(
        pure.ModelOptNvFp4Config, "get_quant_method", lambda *args: fallback
    )
    cfg = pure.IluModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        group_size=16,
        exclude_modules=["ignored"],
    )
    selected = cfg.get_quant_method(Experts(), "experts")
    assert type(selected) is impl.IluModelOptNvFp4MoEMethod
    assert selected.stage_on_cpu
    assert selected.requires_device_loading is False
    assert cfg.get_quant_method(Experts(), "ignored") is fallback
    assert cfg.get_quant_method(torch.nn.Linear(2, 2), "dense") is fallback


@pytest.mark.parametrize("stage_on_cpu", [False, True])
def test_conversion_is_bounded_and_idempotent(monkeypatch, stage_on_cpu):
    calls = []

    def convert(w, s, g):
        calls.append(w.shape[0])
        e, n, k = w.shape
        return torch.full((e, k, n), 7, dtype=torch.uint8), torch.ones(
            e, k * 2 // impl._IXMM_GROUP_SIZE, n
        )

    monkeypatch.setattr(impl, "preprocess_nvfp4_weight_for_ixmm", convert)
    layer = weights()
    m = method(stage_on_cpu=stage_on_cpu, expert_chunk_size=1)
    m.process_weights_after_loading(layer)
    assert calls == [1, 1, 1, 1]
    assert layer.w13_weight.shape == (NUM_EXPERTS, HIDDEN // 2, 2 * INTERMEDIATE)
    assert layer.w2_weight_scale.shape == (
        NUM_EXPERTS,
        INTERMEDIATE // impl._IXMM_GROUP_SIZE,
        HIDDEN,
    )
    assert torch.all(layer.w13_weight == 7)
    assert not hasattr(layer, "w13_weight_scale_2")
    exported = {
        "w13_weight",
        "w13_weight_scale",
        "w2_weight",
        "w2_weight_scale",
    }
    assert exported <= set(layer.state_dict())
    assert exported <= set(layer._parameters)
    assert not exported & set(layer._buffers)
    m.process_weights_after_loading(layer)
    assert len(calls) == 4


@pytest.mark.parametrize("stage_on_cpu", [False, True])
def test_previous_group_source_is_released_before_next_alloc(monkeypatch, stage_on_cpu):
    """w2 destination alloc must not overlap the w13 GPU source."""
    if not torch.cuda.is_available():
        pytest.skip("NVFP4 conversion uploads the source to CUDA")

    mock_ixmm(monkeypatch)
    layer = weights()
    src_w13_n = layer.w13_weight.shape[1]
    if not stage_on_cpu:
        for param in layer.parameters():
            param.data = param.data.cuda()

    w13_storages = []
    real_to = torch.Tensor.to
    real_empty = torch.empty
    w2_dest_started = {"v": False}
    w2_upload_started = {"v": False}
    w13_released_before_w2 = []

    def w13_sources_released():
        gc.collect()
        return bool(w13_storages) and all(ref() is None for ref in w13_storages)

    def tracking_to(self, *args, **kwargs):
        out = real_to(self, *args, **kwargs)
        if out.device.type == "cuda" and out.ndim == 3:
            if self.shape[1] == src_w13_n:
                assert out.shape[0] == 1
                w13_storages.append(weakref.ref(out.untyped_storage()))
            elif not w2_upload_started["v"]:
                w2_upload_started["v"] = True
                w13_released_before_w2.append(w13_sources_released())
        return out

    def tracking_empty(*args, **kwargs):
        out = real_empty(*args, **kwargs)
        # Conversion allocates the w2 destination before the first w2 upload.
        if (
            not w2_dest_started["v"]
            and w13_storages
            and out.device.type == "cuda"
            and out.ndim == 3
        ):
            w2_dest_started["v"] = True
            w13_released_before_w2.append(w13_sources_released())
        return out

    monkeypatch.setattr(torch.Tensor, "to", tracking_to)
    monkeypatch.setattr(torch, "empty", tracking_empty)
    m = method(stage_on_cpu=stage_on_cpu, expert_chunk_size=1)
    m.process_weights_after_loading(layer)
    assert w13_released_before_w2 == [True, True]


@pytest.mark.parametrize("stage_on_cpu", [False, True])
@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("group", ["w13", "w2"])
def test_previous_chunk_source_is_released_before_next_chunk(
    monkeypatch, stage_on_cpu, pad, group
):
    """The next chunk must not overlap the previous chunk's temporary GPU image."""
    if not torch.cuda.is_available():
        pytest.skip("NVFP4 conversion uploads the source to CUDA")

    intermediate = PAD_INTERMEDIATE if pad else INTERMEDIATE
    selection = IX11 if pad else IX30
    if pad:
        mock_w4a8(monkeypatch)
    else:
        mock_ixmm(monkeypatch)

    layer = weights(intermediate)
    resident = {param.untyped_storage().data_ptr() for param in layer.parameters()}
    if not stage_on_cpu:
        for param in layer.parameters():
            param.data = param.data.cuda()
        resident = {param.untyped_storage().data_ptr() for param in layer.parameters()}

    checkpoint_chunk_shapes = {
        "w13": {
            (1, *layer.w13_weight.shape[1:]),
            (1, *layer.w13_weight_scale.shape[1:]),
        },
        "w2": {
            (1, *layer.w2_weight.shape[1:]),
            (1, *layer.w2_weight_scale.shape[1:]),
        },
    }
    uploads_per_group = NUM_EXPERTS * 2
    group_index = 0 if group == "w13" else 1
    seen = {"n": 0}
    prev_storages = []
    released_before_next = []
    resident_views = []
    real_to = torch.Tensor.to

    def tracking_to(self, *args, **kwargs):
        out = real_to(self, *args, **kwargs)
        if out.device.type != "cuda" or out.ndim != 3:
            return out
        in_group = (
            group_index * uploads_per_group
            <= seen["n"]
            < (group_index + 1) * uploads_per_group
        )
        seen["n"] += 1
        if not in_group:
            return out
        if pad and stage_on_cpu:
            # Host-staged padding must finish before the H2D copy.
            assert tuple(self.shape) not in checkpoint_chunk_shapes[group]
        storage_ptr = out.untyped_storage().data_ptr()
        if storage_ptr in resident:
            resident_views.append(storage_ptr)
            return out
        # Weight starts each chunk; scale follows on the same chunk.
        starts_chunk = len(prev_storages) % 2 == 0
        if starts_chunk and prev_storages:
            gc.collect()
            released_before_next.append(all(ref() is None for ref in prev_storages))
            prev_storages.clear()
        prev_storages.append(weakref.ref(out.untyped_storage()))
        return out

    monkeypatch.setattr(torch.Tensor, "to", tracking_to)
    method(
        selection, stage_on_cpu=stage_on_cpu, expert_chunk_size=1
    ).process_weights_after_loading(layer)
    if stage_on_cpu or pad:
        assert released_before_next == [True] * (NUM_EXPERTS - 1)
    else:
        # Device-resident sources are sliced in place; conversion must not
        # allocate a second full copy of the checkpoint group.
        assert resident_views
        assert released_before_next == []
    assert layer.w13_weight.device.type == "cuda"


def test_loader_skips_device_loading_context_for_nvfp4(monkeypatch):
    """create_weights host-stages NVFP4; loader post-process must not hoist it."""
    if not torch.cuda.is_available():
        pytest.skip("NVFP4 conversion uploads the source to CUDA")

    from vllm.model_executor.model_loader import utils as loader_utils

    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1
    )
    mock_ixmm(monkeypatch)
    contexts = []
    real_context = loader_utils.device_loading_context

    def tracking_context(module, target_device):
        contexts.append(module)
        return real_context(module, target_device)

    monkeypatch.setattr(loader_utils, "device_loading_context", tracking_context)

    quant_method = method(stage_on_cpu=True, expert_chunk_size=1)
    quant_method.moe.is_act_and_mul = True
    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace(
        hidden_dim=HIDDEN,
        intermediate_size_per_partition=INTERMEDIATE,
        intermediate_size_per_partition_unpadded=INTERMEDIATE,
        ep_rank=0,
    )
    layer.local_num_experts = layer.global_num_experts = NUM_EXPERTS
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    quant_method.create_weights(
        layer,
        NUM_EXPERTS,
        HIDDEN,
        INTERMEDIATE,
        torch.bfloat16,
        weight_loader=lambda *args, **kwargs: True,
    )
    assert all(param.device.type == "cpu" for param in layer.parameters())
    fill_created_weights(layer)
    layer.quant_method = quant_method
    entered = []
    real_process = quant_method.process_weights_after_loading

    def capture(module):
        entered.append(module.w13_weight.device.type)
        return real_process(module)

    quant_method.process_weights_after_loading = capture
    model = torch.nn.Module()
    model.experts = layer
    loader_utils.process_weights_after_loading(
        model,
        SimpleNamespace(
            word_embeddings_untied_by_checkpoint=False,
            quantization=None,
        ),
        torch.device("cuda", torch.cuda.current_device()),
    )
    assert contexts == []
    assert entered == ["cpu"]
    assert layer.w13_weight.device.type == "cuda"


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_global_scales_fail_before_conversion(bad):
    layer = weights()
    layer.w13_weight_scale_2.data.fill_(bad)
    with pytest.raises(ValueError, match="global scales"):
        method().process_weights_after_loading(layer)


def test_gate_up_scales_must_match():
    layer = weights()
    layer.w13_weight_scale_2.data[:, 1] = 2
    with pytest.raises(ValueError, match="gate/up"):
        method().process_weights_after_loading(layer)


def test_an_activation_the_backend_cannot_run_fails_before_conversion():
    """The conversion target also decides which activations are runnable."""
    layer = weights()
    layer.activation = "gelu"
    with pytest.raises(ValueError, match="activation gelu"):
        method().process_weights_after_loading(layer)


def test_loader_tracks_only_successful_local_experts(monkeypatch):
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1
    )
    m = method(stage_on_cpu=True, validate_checkpoint=True)
    m.moe.is_act_and_mul = True
    layer = torch.nn.Module()
    seen = []

    def loader(param, weight, name, *, shard_id, expert_id, return_success):
        seen.append((shard_id, expert_id, return_success))
        return expert_id in (5, 9)

    m.create_weights(
        layer, NUM_EXPERTS, HIDDEN, INTERMEDIATE, torch.bfloat16, weight_loader=loader
    )
    assert layer.w13_weight.device.type == "cpu"
    checked = layer.w13_weight.weight_loader
    for kind in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
        for shard in ("w1", "w2", "w3"):
            for expert in (5, 9, 10):
                assert checked(
                    layer.w13_weight,
                    None,
                    f"experts.{'w2' if shard == 'w2' else 'w13'}_{kind}",
                    shard,
                    expert,
                    return_success=True,
                ) is (expert != 10)
    m._validate_loaded_experts(layer)
    assert all(row[2] for row in seen)
    # A correct total count is insufficient if the wrong expert was loaded.
    layer._ilu_nvfp4_loaded[("w13_input_scale", "w3")] = {5, 10}
    with pytest.raises(ValueError, match="Incomplete"):
        m._validate_loaded_experts(layer)
    del layer._ilu_nvfp4_loaded[("w13_input_scale", "w3")]
    with pytest.raises(ValueError, match="Incomplete"):
        m._validate_loaded_experts(layer)


def test_swigluoai_needs_an_explicit_clamp():
    """It has no unclamped form, and ``requires_activation_limit`` is off."""
    layer = weights()
    layer.activation = "swigluoai_uninterleave"
    layer.swiglu_alpha, layer.swiglu_beta = 1.702, 1.0
    with pytest.raises(ValueError, match="clamp limit"):
        method().process_weights_after_loading(layer)


def test_mixed_config_dispatch_and_exclusions(monkeypatch):
    class Experts(torch.nn.Module):
        moe_config = MagicMock()

    monkeypatch.setattr(mixed, "RoutedExperts", Experts)
    fallback = object()
    monkeypatch.setattr(
        mixed.ModelOptMxFp8Config, "get_quant_method", lambda *args: fallback
    )
    cfg = mixed.IluMxFp8Config.from_config(
        dict(
            quant_method="mxfp8",
            moe_quant_algo="NVFP4",
            moe_quant_format="nvfp4-pack-quantized",
            group_size=16,
            ignored_layers=["ignored"],
        )
    )
    # One method on both architectures; the conversion target is its own
    # decision, so the config does not branch on the arch any more.
    selected = cfg.get_quant_method(Experts(), "experts")
    assert type(selected) is impl.IluModelOptNvFp4MoEMethod
    assert selected.stage_on_cpu and selected.validate_checkpoint
    assert selected.requires_device_loading is False
    assert cfg.get_quant_method(Experts(), "ignored") is fallback
    assert cfg.get_quant_method(torch.nn.Linear(2, 2), "dense") is fallback
    normal = mixed.IluMxFp8Config.from_config({"quant_method": "mxfp8"})
    assert normal.get_quant_method(Experts(), "experts") is fallback


@pytest.mark.parametrize(
    "field,value",
    [
        ("group_size", 32),
        ("moe_quant_format", "unknown"),
        ("moe_quant_algo", "NVFP4_typo"),
        ("moe_quant_algo", ""),
        ("moe_quant_algo", None),
    ],
)
def test_mixed_format_is_validated(field, value):
    cfg = dict(
        quant_method="mxfp8",
        moe_quant_algo="NVFP4",
        moe_quant_format="nvfp4-pack-quantized",
        group_size=16,
    )
    cfg[field] = value
    with pytest.raises(ValueError, match="checkpoint format|moe_quant_algo"):
        mixed.IluMxFp8Config.from_config(cfg)


def _dummy_nvfp4_layer():
    layer = torch.nn.Module()
    layer.hidden_size = 256
    layer.intermediate_size_per_partition = 256
    layer.moe_config = SimpleNamespace(
        hidden_dim=256,
        intermediate_size_per_partition=256,
        intermediate_size_per_partition_unpadded=256,
        ep_rank=0,
    )
    layer.local_num_experts = layer.global_num_experts = 2
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    return layer


def test_nvfp4_dummy_allocates_contract_and_binds(monkeypatch):
    from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils

    monkeypatch.setattr(weight_utils, "is_dummy_load", lambda: True)
    m = method(validate_checkpoint=True)
    m.moe.is_act_and_mul = True
    layer = _dummy_nvfp4_layer()
    m.create_weights(layer, 2, 256, 256, torch.bfloat16)
    assert not hasattr(layer, "w13_weight_scale_2")
    layer.w13_weight_scale.data.fill_(float("nan"))
    m.process_weights_after_loading(layer)
    assert m._compute is not None
    assert torch.isfinite(layer.w13_weight_scale).all()


def test_nvfp4_real_validate_checkpoint_still_rejects_missing_shards(monkeypatch):
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1
    )
    m = method(stage_on_cpu=True, validate_checkpoint=True)
    m.moe.is_act_and_mul = True
    layer = _dummy_nvfp4_layer()
    m.create_weights(
        layer, 2, 256, 256, torch.bfloat16, weight_loader=lambda *a, **k: True
    )
    with pytest.raises(ValueError, match="Incomplete"):
        m.process_weights_after_loading(layer)


def test_nvfp4_ix30_rejects_runtime_projections_not_aligned_to_256(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_fp4fp8 import (
        IxMMFP4FP8Backend,
    )

    monkeypatch.setattr(
        IxMMFP4FP8Backend, "padded_config", classmethod(lambda cls, config: config)
    )
    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace(
        hidden_dim=256,
        intermediate_size_per_partition=224,
        intermediate_size_per_partition_unpadded=224,
        ep_rank=0,
    )
    layer.local_num_experts = layer.global_num_experts = 2
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    with pytest.raises(ValueError, match="256-aligned runtime projections"):
        method()._compute_config(layer)


@_REQUIRES_CUDA
def test_dummy_stage_on_cpu_stays_on_cuda_after_device_loading_context(monkeypatch):
    """``stage_on_cpu`` dummy must survive ``device_loading_context`` exit."""
    from vllm.model_executor.model_loader.utils import device_loading_context

    from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils

    monkeypatch.setattr(weight_utils, "is_dummy_load", lambda: True)
    layer = torch.nn.Module()
    layer.num_experts = 2
    layer.moe_config = SimpleNamespace(
        hidden_dim=256,
        intermediate_size_per_partition=256,
        intermediate_size_per_partition_unpadded=256,
        ep_rank=0,
    )
    layer.local_num_experts = layer.global_num_experts = 2
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    m = method(stage_on_cpu=True, validate_checkpoint=True, expert_chunk_size=2)
    with torch.device("cuda"):
        m.create_weights(
            layer,
            num_experts=2,
            hidden_size=256,
            intermediate_size_per_partition=256,
            params_dtype=torch.bfloat16,
        )
    assert layer.w13_weight.device.type == "cuda"
    with device_loading_context(
        layer, torch.device("cuda", torch.cuda.current_device())
    ):
        m.process_weights_after_loading(layer)
    assert layer.w13_weight.device.type == "cuda"
    assert layer.w13_weight_scale.device.type == "cuda"
    assert m._compute is not None


@_REQUIRES_CUDA
def test_dummy_ixinfer_w4a8_allocates_padded_contract_and_binds(monkeypatch):
    """ivcore11 dummy create must match the same pad ``_bind_compute`` validates."""
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        select_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils

    monkeypatch.setattr(weight_utils, "is_dummy_load", lambda: True)
    hidden, intermediate, experts = 256, 160, 2
    selection = select_moe_backend("ivcore11", name="ixinfer_w4a8", layout="NN")
    layer = torch.nn.Module()
    layer.num_experts = experts
    layer.moe_config = SimpleNamespace(
        hidden_dim=hidden,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=intermediate,
        ep_rank=0,
    )
    layer.local_num_experts = layer.global_num_experts = experts
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    m = method(selection=selection, stage_on_cpu=True)
    with torch.device("cuda"):
        m.create_weights(
            layer,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size_per_partition=intermediate,
            params_dtype=torch.bfloat16,
        )
    compute = m._compute_config(layer)
    spec = m._target_spec()
    for group, n, k in (
        ("w13", 2 * compute.intermediate, compute.w13_k),
        ("w2", compute.w2_n, compute.w2_k),
    ):
        weight_shape, scale_shape = spec.shapes(experts, n, k)
        assert tuple(getattr(layer, f"{group}_weight").shape) == weight_shape
        assert tuple(getattr(layer, f"{group}_weight_scale").shape) == scale_shape
    # Per-channel IxInfer NN: W13 N 320 aligns to 384, so each half is 192.
    # Hidden 256 is already K-aligned; per-channel kernels do not lift K to 256.
    assert compute.intermediate == 192
    assert compute.w13_k == 256
    m.process_weights_after_loading(layer)
    assert m._compute is not None
    assert (
        tuple(layer.w13_weight.shape)
        == spec.shapes(experts, 2 * compute.intermediate, compute.w13_k)[0]
    )


@_REQUIRES_CUDA
def test_dummy_ixmm_w4a8_allocates_padded_contract(monkeypatch):
    """ivcore30 NVFP4 dummy create must allocate the W4A8 padded rectangle."""
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        select_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils

    monkeypatch.setattr(weight_utils, "is_dummy_load", lambda: True)
    hidden, intermediate, experts = 256, 160, 2
    selection = select_moe_backend("ivcore30", name="ixmm_w4a8", layout="NN")
    layer = torch.nn.Module()
    layer.num_experts = experts
    layer.moe_config = SimpleNamespace(
        hidden_dim=hidden,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=intermediate,
        ep_rank=0,
        ep_size=1,
    )
    layer.local_num_experts = layer.global_num_experts = experts
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    m = method(selection=selection, stage_on_cpu=True)
    with torch.device("cuda"):
        m.create_weights(
            layer,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size_per_partition=intermediate,
            params_dtype=torch.bfloat16,
        )
    compute = m._compute_config(layer)
    spec = m._target_spec()
    assert compute.intermediate == 192
    for group, n, k in (
        ("w13", 2 * compute.intermediate, compute.w13_k),
        ("w2", compute.w2_n, compute.w2_k),
    ):
        weight_shape, scale_shape = spec.shapes(experts, n, k)
        assert tuple(getattr(layer, f"{group}_weight").shape) == weight_shape
        assert tuple(getattr(layer, f"{group}_weight_scale").shape) == scale_shape


@_REQUIRES_CUDA
def test_dummy_ixmm_fp4fp8_keeps_minimax_w13_n(monkeypatch):
    """Dummy MiniMax TP8 must allocate w13 N=768 and w2 K=512, not N=1024."""
    from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils

    monkeypatch.setattr(weight_utils, "is_dummy_load", lambda: True)
    hidden, intermediate, experts = 6144, 384, 2
    layer = torch.nn.Module()
    layer.num_experts = experts
    layer.moe_config = SimpleNamespace(
        hidden_dim=hidden,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=intermediate,
        ep_rank=0,
    )
    layer.local_num_experts = layer.global_num_experts = experts
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    m = method(stage_on_cpu=True)
    with torch.device("cuda"):
        m.create_weights(
            layer,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size_per_partition=intermediate,
            params_dtype=torch.bfloat16,
        )
    compute = m._compute_config(layer)
    spec = m._target_spec()
    assert compute.intermediate == 384
    assert compute.w2_k == 512
    assert tuple(layer.w13_weight.shape) == spec.shapes(experts, 768, hidden)[0]
    assert tuple(layer.w2_weight.shape) == spec.shapes(experts, hidden, 512)[0]
    m.process_weights_after_loading(layer)
    assert m._compute is not None
    assert m._compute.intermediate == 384
