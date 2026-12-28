# SPDX-License-Identifier: Apache-2.0
"""Execution preferences must not confuse architecture defaults with overrides."""

from types import SimpleNamespace

import pytest

from vllm_iluvatar.config import ilu_compute
from vllm_iluvatar.ilu_util import arch


@pytest.mark.parametrize(
    "device,setting,expected",
    [
        ("ivcore11", "auto", "w8a8_int8"),
        ("ivcore30", "auto", "fp8"),
        ("ivcore30", "w8a8_int8", "w8a8_int8"),
        ("ivcore11", "w8a8_int8", "w8a8_int8"),
    ],
)
def test_linear_selection(monkeypatch, device, setting, expected):
    monkeypatch.setattr(arch, "cuda_arch", lambda: device)
    monkeypatch.setattr(
        ilu_compute,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            additional_config={"ilu_compute": {"linear": {"fp8_backend": setting}}}
        ),
    )
    assert ilu_compute.fp8_linear_backend() == expected


@pytest.mark.parametrize(
    "raw",
    [
        {"linear": {"fp8_backend": "int9"}},
        {"linear": {"backend": "fp8"}},
        {"schema_version": True},
        {"moe": {"quant_method": "unknown"}},
        {"moe": {"quant_method": None}},
    ],
)
def test_invalid_compute_config(monkeypatch, raw):
    monkeypatch.setattr(
        ilu_compute,
        "get_current_vllm_config",
        lambda: SimpleNamespace(additional_config={"ilu_compute": raw}),
    )
    with pytest.raises(ValueError):
        ilu_compute.fp8_linear_backend()


def test_explicit_fp8_rejects_ivcore11(monkeypatch):
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setattr(
        ilu_compute,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            additional_config={"ilu_compute": {"linear": {"fp8_backend": "fp8"}}}
        ),
    )
    with pytest.raises(ValueError, match="not supported"):
        ilu_compute.fp8_linear_backend()


@pytest.mark.parametrize(
    "device,mode,expected",
    [
        ("ivcore11", "auto", "ixinfer_w4a8_nn_v2"),
        ("ivcore11", "ixinfer_w4a8_nn_v2", "ixinfer_w4a8_nn_v2"),
        ("ivcore11", "ixinfer_w4a8_tn_v2", "ixinfer_w4a8_tn_v2"),
        ("ivcore30", "auto", "ixmm_fp4fp8"),
        ("ivcore30", "ixmm_fp4fp8", "ixmm_fp4fp8"),
        ("ivcore30", "ixmm_mxfp4fp8", "ixmm_mxfp4fp8"),
        ("ivcore30", "ixmm_w4a8_nn", "ixmm_w4a8_nn"),
    ],
)
def test_mxfp4_public_modes(monkeypatch, device, mode, expected):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        get_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.mxfp4_moe import (
        select_mxfp4_compute,
    )

    monkeypatch.setattr(
        ilu_compute,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            additional_config={"ilu_compute": {"moe": {"mode": mode}}}
        ),
    )
    selection = select_mxfp4_compute(device, ilu_compute.compute_options("moe")["mode"])
    assert (
        get_moe_backend(selection).get_weight_spec(selection.layout).format_id
        == expected
    )


@pytest.mark.parametrize(
    "device,mode",
    [
        ("ivcore11", "ixmm_fp4fp8"),
        ("ivcore11", "ixmm_mxfp4fp8"),
        ("ivcore30", "ixinfer_w4a8_tn_v2"),
        ("ivcore30", "ixinfer_w4a8_nn_v2"),
        ("ivcore11", "NN"),
        ("ivcore30", None),
        ("ivcore30", {}),
    ],
)
def test_mxfp4_public_modes_reject_cross_architecture(device, mode):
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.mxfp4_moe import (
        select_mxfp4_compute,
    )

    with pytest.raises(ValueError, match="Unsupported MXFP4 mode"):
        select_mxfp4_compute(device, mode)


def test_mxfp4_explicit_mode_overrides_legacy_env(monkeypatch):
    from vllm_iluvatar import envs
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4 import (
        mxfp4_moe as mod,
    )

    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setattr(envs, "VLLM_ILU_MOE_RUNTIME_LAYOUT", "NN")
    monkeypatch.setattr(
        ilu_compute,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            additional_config={"ilu_compute": {"moe": {"mode": "ixinfer_w4a8_tn_v2"}}}
        ),
    )
    monkeypatch.setattr(
        mod, "IluMxfp4MoEMethod", lambda config, selection, *, quant_method: selection
    )
    selected = mod.make_mxfp4_method(SimpleNamespace(moe_config=None))
    assert selected.layout == "TN"


@pytest.mark.parametrize("moe", [{}, {"mode": "ixinfer_w4a8_tn_v2"}])
def test_mxfp4_rejects_the_retired_backend_env(monkeypatch, moe):
    """A launch script still selecting a kernel must hear that it cannot."""
    from vllm_iluvatar import envs
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4 import (
        mxfp4_moe as mod,
    )

    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore30")
    monkeypatch.setattr(envs, "VLLM_ILU_MXFP4_MOE_BACKEND", "torch")
    monkeypatch.setattr(
        ilu_compute,
        "get_current_vllm_config",
        lambda: SimpleNamespace(additional_config={"ilu_compute": {"moe": moe}}),
    )
    with pytest.raises(ValueError, match="no longer"):
        mod.make_mxfp4_method(SimpleNamespace(moe_config=None))


@pytest.mark.parametrize(
    "device,mode,backend,layout",
    [
        ("ivcore11", "auto", "ixinfer_w4a8", "NN"),
        ("ivcore11", "ixmm_w4a8_nn", "ixmm_w4a8", "NN"),
        ("ivcore11", "ixinfer_w4a8_tn_v2", "ixinfer_w4a8", "TN"),
        ("ivcore30", "auto", "ixmm_fp4fp8", "fp4fp8"),
        ("ivcore30", "ixmm_w4a8_nn", "ixmm_w4a8", "NN"),
    ],
)
def test_fp8_compute_modes(device, mode, backend, layout):
    """The public mode table every converted expert source resolves through."""
    selection = ilu_compute.select_four_bit_expert_compute(
        device, mode, source="block-FP8"
    )
    assert (selection.name, selection.layout) == (backend, layout)


@pytest.mark.parametrize("mode", ["ixmm_mxfp4fp8"])
def test_mxfp4_only_modes_reject_block_fp8(mode):
    with pytest.raises(ValueError, match="Unsupported block-FP8 mode"):
        ilu_compute.select_four_bit_expert_compute("ivcore30", mode, source="block-FP8")


@pytest.mark.parametrize(
    "device,mode",
    [
        ("ivcore11", "ixinfer_w4a8_nn_v1"),
        ("ivcore11", "ixmm_w4a8_nn"),
        ("ivcore30", "ixmm_w4a8_nn"),
    ],
)
def test_int4_selection_preserves_converted_weight_specs(device, mode):
    from dataclasses import replace

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        make_moe_compute,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.packed_int4_moe import (
        IluPackedInt4Group128MoE,
    )

    required_spec = IluPackedInt4Group128MoE.required_weight_spec
    select = ilu_compute.select_four_bit_expert_compute
    config = MoEComputeConfig(1536, 1536, 2, 2)
    direct = select(device, mode, source="Packed INT4", required_spec=required_spec)
    grouped = make_moe_compute(config, direct)
    converted = select(device, mode, source="block-FP8")
    plain = make_moe_compute(config, converted)
    assert type(grouped) is type(plain)
    assert plain.weight_spec.scale_group_size == -1
    assert grouped.weight_spec.format_id == f"{mode}_group128"
    assert required_spec.is_compatible(grouped.weight_spec)
    assert required_spec.is_compatible(
        replace(grouped.weight_spec, alignment=64, min_k=128)
    )
    assert grouped.weight_spec.is_compatible(required_spec)
    assert grouped.weight_spec != required_spec
    assert not required_spec.is_compatible(replace(grouped.weight_spec, layout="TN"))
    assert not required_spec.is_compatible(plain.weight_spec)
    assert not required_spec.is_compatible(
        replace(grouped.weight_spec, scale_dtype=grouped.weight_spec.weight_dtype)
    )
    assert not required_spec.is_compatible(
        replace(grouped.weight_spec, weight_dtype=grouped.weight_spec.scale_dtype)
    )
    # Selection checks encoding. Only the backend validates the layer dimensions.
    small = MoEComputeConfig(128, 128, 2, 2)
    assert "K dimensions >= 256" in grouped.support_error(small, direct)
    assert plain.get_weight_spec("NN", -1) == plain.weight_spec
    with pytest.raises(ValueError, match="group_size=64"):
        grouped.get_weight_spec("NN", 64)
    if mode == "ixinfer_w4a8_nn_v1":
        assert not grouped.supports_ixmm_decode
    # A matching group size is insufficient if the scale unit differs.
    with pytest.raises(ValueError, match="Unsupported"):
        select(
            device,
            mode,
            source="Packed INT4",
            required_spec=replace(required_spec, code_multiplier=18),
        )


@pytest.mark.parametrize("source", ["block-FP8", "MXFP4", "MXFP8"])
def test_bi150_ixmm_w4a8_sources(source):
    selection = ilu_compute.select_four_bit_expert_compute(
        "ivcore11", "ixmm_w4a8_nn", source=source
    )
    assert (selection.name, selection.layout) == ("ixmm_w4a8", "NN")


@pytest.mark.parametrize("source", ["block-FP8", "MXFP4", "MXFP8"])
def test_bi150_nn_v1_sources(source):
    select = ilu_compute.select_four_bit_expert_compute
    selection = select("ivcore11", "ixinfer_w4a8_nn_v1", source=source)
    assert (selection.name, selection.layout) == ("ixinfer_w4a8_nn_v1", "NN")
    with pytest.raises(ValueError, match="Unsupported"):
        select("ivcore30", "ixinfer_w4a8_nn_v1", source=source)


@pytest.mark.parametrize("mode", ["ixinfer_w4a8_nn_v1", "ixmm_w4a8_nn"])
@pytest.mark.parametrize("source", ["native BF16/FP16", "NVFP4"])
def test_bi150_converted_modes_reject_other_sources(mode, source):
    with pytest.raises(ValueError, match="requires one of"):
        ilu_compute.select_four_bit_expert_compute("ivcore11", mode, source=source)


@pytest.mark.parametrize("source", ["fp8", "mxfp4"])
@pytest.mark.parametrize(
    "options",
    [
        {"mode": "ixmm_fp4fp8"},
        {"quant_method": "humming"},
        {"quant_method": "mse"},
        {"quant_method": "mse_rescaled"},
    ],
)
def test_runtime_compute_conflict(monkeypatch, source, options):
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.fp8_moe import (
        select_fp8_method,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.mxfp4_moe import (
        select_mxfp4_method,
    )

    select = select_fp8_method if source == "fp8" else select_mxfp4_method
    original, runtime = object(), object()
    monkeypatch.setattr(ilu_compute, "compute_options", lambda section: options)
    with pytest.raises(ValueError, match="cannot be combined"):
        select(original, runtime)
    monkeypatch.setattr(
        ilu_compute,
        "compute_options",
        lambda section: {"mode": "auto", "quant_method": "legacy"},
    )
    assert select(original, runtime) is runtime
    assert select(original, None) is original


@pytest.mark.parametrize("method", ["humming", "mse", "mse_rescaled"])
@pytest.mark.parametrize("source", ["native BF16/FP16", "NVFP4"])
def test_quant_method_rejects_other_sources(monkeypatch, method, source):
    from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
        MoEComputeBindingMixin,
    )

    monkeypatch.setattr(
        ilu_compute,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            additional_config={"ilu_compute": {"moe": {"quant_method": method}}}
        ),
    )
    with pytest.raises(ValueError, match="is not supported"):
        if source == "native BF16/FP16":
            ilu_compute.native_moe_compute()
        else:
            MoEComputeBindingMixin._select_compute(
                SimpleNamespace(selection=None, compute_source=source)
            )


@pytest.mark.parametrize("source", ["block-FP8", "MXFP8"])
@pytest.mark.parametrize(
    "device_arch,mode,method,allowed",
    [
        ("ivcore30", "ixmm_w4a8_nn", "humming", True),
        ("ivcore30", "ixmm_w4a8_nn", "mse", True),
        ("ivcore30", "ixmm_w4a8_nn", "mse_rescaled", False),
        ("ivcore30", "auto", "mse", False),
        ("ivcore11", "auto", "humming", True),
        ("ivcore11", "auto", "mse", True),
        ("ivcore11", "ixinfer_w4a8_tn_v2", "mse", True),
        ("ivcore11", "ixinfer_w4a8_nn_v1", "mse", True),
        ("ivcore11", "ixmm_w4a8_nn", "mse", True),
        ("ivcore11", "auto", "mse_rescaled", False),
    ],
)
def test_block_fp8_and_mxfp8_quant_method_matrix(
    monkeypatch, source, device_arch, mode, method, allowed
):
    from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
        MoEComputeBindingMixin,
    )

    monkeypatch.setattr(arch, "cuda_arch", lambda: device_arch)
    monkeypatch.setattr(
        ilu_compute,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            additional_config={
                "ilu_compute": {"moe": {"mode": mode, "quant_method": method}}
            }
        ),
    )
    holder = SimpleNamespace(selection=None, compute_source=source)
    if allowed:
        MoEComputeBindingMixin._select_compute(holder)
        assert holder.quant_method == method
    else:
        with pytest.raises(ValueError, match="quant_method"):
            MoEComputeBindingMixin._select_compute(holder)


@pytest.mark.parametrize(
    "linear,moe,expected_linear,expected_layout",
    [
        ({}, {}, "w8a8_int8", "NN"),
        (
            {"native_backend": "w8a8_int8"},
            {"mode": "ixinfer_w4a8_nn_v2"},
            "w8a8_int8",
            "NN",
        ),
        (
            {"native_backend": "original"},
            {"mode": "ixinfer_w4a8_tn_v2"},
            "original",
            "TN",
        ),
        (
            {"native_backend": "original"},
            {"mode": "original"},
            "original",
            None,
        ),
    ],
)
def test_native_compute_modes(
    monkeypatch, linear, moe, expected_linear, expected_layout
):
    monkeypatch.setattr(
        ilu_compute,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            additional_config={"ilu_compute": {"linear": linear, "moe": moe}}
        ),
    )
    assert ilu_compute.native_linear_backend() == expected_linear
    selection = ilu_compute.native_moe_compute()
    if expected_layout is None:
        assert selection is None
    else:
        assert (selection.name, selection.layout) == ("ixinfer_w4a8", expected_layout)


@pytest.mark.parametrize(
    "mode", ["bf16.fp16", "bf16", "fp16", "ixinfer_w4a8_nn", "w8a8_int8", ""]
)
def test_native_modes_take_only_their_canonical_spelling(monkeypatch, mode):
    """``original`` is the only way to ask for the model's own precision."""
    monkeypatch.setattr(
        ilu_compute,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            additional_config={
                "ilu_compute": {
                    "linear": {"native_backend": mode},
                    "moe": {"mode": mode},
                }
            }
        ),
    )
    if mode != "w8a8_int8":
        with pytest.raises(ValueError, match="native_backend"):
            ilu_compute.native_linear_backend()
    with pytest.raises(ValueError, match="native BF16/FP16 mode"):
        ilu_compute.native_moe_compute()


@pytest.mark.parametrize("setting", ["fp8", "", None, ["int8"], {"mode": "int8"}])
def test_invalid_native_ple_backend(monkeypatch, setting):
    monkeypatch.setattr(
        ilu_compute,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            additional_config={"ilu_compute": {"ple": {"backend": setting}}}
        ),
    )
    with pytest.raises(ValueError, match=r"ilu_compute[.]ple[.]backend"):
        ilu_compute.native_ple_backend()
