# SPDX-License-Identifier: Apache-2.0
"""Native BF16 -> ix30 FP4 routed-expert loading (MiniMax-M3)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)

from vllm_iluvatar.model_executor.layers.quantization.conversions.fp8_to_fp4 import (
    Fp8SourceLayout,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.base_config import (
    IluRuntimeQuantBaseConfig,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.config import (
    parse_ilu_runtime_quant_config,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.fp16_to_fp4 import (
    IluFp16ToFp4OnlineMoEMethod,
    convert_native_to_ix30_fp4,
)

BLOCK = (128, 128)
HIDDEN = 256
INTERMEDIATE = 256
NUM_EXPERTS = 4
EXAMPLE_DIR = (
    Path(__file__).resolve().parents[4]
    / "examples"
    / "iluvatar-runtime-quant"
    / "MiniMaxAI"
    / "MiniMax-M3"
)


class _ExpertMapManager:
    def __init__(self, global_to_local: dict[int, int]):
        self._map = global_to_local

    def map_global_to_local(self, expert_id: int) -> int:
        return self._map.get(expert_id, -1)


class _StubRoutedExperts(RoutedExperts):
    def __init__(
        self,
        tp_size: int,
        tp_rank: int,
        local_experts: dict[int, int],
        hidden: int = HIDDEN,
        intermediate: int = INTERMEDIATE,
    ):
        torch.nn.Module.__init__(self)
        self.moe_config = SimpleNamespace(
            is_act_and_mul=True,
            w13_num_shards=2,
            tp_shard_with_padding=False,
            intermediate_size=intermediate,
            intermediate_size_per_partition=intermediate // tp_size,
            moe_backend="auto",
            has_bias=False,
            hidden_dim=hidden,
            hidden_dim_unpadded=hidden,
            intermediate_size_per_partition_unpadded=None,
            num_local_experts=len(local_experts),
            tp_rank=tp_rank,
            tp_size=tp_size,
            ep_rank=0,
            moe_parallel_config=SimpleNamespace(tp_size=tp_size),
        )
        self.expert_map_manager = _ExpertMapManager(local_experts)
        self._expert_map = None
        self.rocm_aiter_fmoe_enabled = False
        self.quant_config = None
        self.quant_method = None
        self.activation = "swigluoai_uninterleave"
        # Bind-time ``_compute_config`` / ``run_standard`` need MiniMax clamp.
        self.swiglu_limit = 7.0
        self.swiglu_alpha = 1.702
        self.swiglu_beta = 1.0
        self.local_num_experts = len(local_experts)
        self.global_num_experts = max(local_experts, default=-1) + 1
        self.apply_router_weight_on_input = False
        self.prefix = "language_model.model.layers.3.block_sparse_moe.experts"
        self._loaded_expert_biases = set()


def _minimax_payload():
    import json

    return json.loads((EXAMPLE_DIR / "fp8-fp4-runtime.json").read_text())


def _moe_group(**overrides):
    payload = _minimax_payload()
    group = payload["config_groups"]["minimax_m3_bf16_moe_to_ix30_fp4"]
    for path, value in overrides.items():
        node = group
        *parents, leaf = path.split(".")
        for part in parents:
            node = node[part]
        if value is None:
            node.pop(leaf, None)
        else:
            node[leaf] = value
    config = parse_ilu_runtime_quant_config(
        {"source": "inline", **payload},
        model_type="minimax_m3_text",
        quant_method="ilu_runtime",
    )
    return [g for g in config.config_groups if g.group_id.endswith("moe_to_ix30_fp4")][
        0
    ]


def _context(group, layer):
    return SimpleNamespace(
        group=group,
        layer=layer,
        original_method=object.__new__(UnquantizedFusedMoEMethod),
        base_quant_config=IluRuntimeQuantBaseConfig(),
        record_shape_result=lambda **_: None,
    )


def test_example_config_builds_the_method():
    layer = _StubRoutedExperts(1, 0, {e: e for e in range(NUM_EXPERTS)})
    method = IluFp16ToFp4OnlineMoEMethod.from_ilu_runtime_config(
        _context(_moe_group(), layer)
    )
    assert type(method) is IluFp16ToFp4OnlineMoEMethod
    assert method.source.format == "fp8-block"
    assert method.source.block_shape == BLOCK
    assert method.converter_backend is None
    assert method.max_pending_shards == 8
    assert method.maybe_make_prepare_finalize() is None
    assert method.get_fused_moe_quant_config(layer) is None


def test_compute_config_forwards_swigluoai_clamp():
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeSelection,
    )

    layer = _StubRoutedExperts(1, 0, {e: e for e in range(NUM_EXPERTS)})
    method = IluFp16ToFp4OnlineMoEMethod.from_ilu_runtime_config(
        _context(_moe_group(), layer)
    )
    method.selection = MoEComputeSelection("ixmm_fp4fp8", "fp4fp8", "ivcore30")
    cfg = method._compute_config(layer)
    assert cfg.activation == "swigluoai_uninterleave"
    assert cfg.limit == 7.0
    assert cfg.alpha == 1.702
    assert cfg.beta == 1.0
    assert not cfg.quantize_before_expand
    layer.ilu_quantize_before_expand = True
    assert method._compute_config(layer).quantize_before_expand


def test_apply_delegates_to_bound_run_standard():
    """apply must go through the bound IxMMFP4FP8Backend, not call ops itself."""
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    layer = _StubRoutedExperts(1, 0, {0: 0})
    method = IluFp16ToFp4OnlineMoEMethod(
        Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=list(BLOCK),
        ),
        layer,
        source=Fp8SourceLayout(format="fp8-block", block_shape=BLOCK),
    )
    calls = []

    class _Compute:
        supports_prequantized_fp8 = True
        supports_prequantized_int8 = False
        hidden = HIDDEN

        def workspace_spec(self, n, dtype, *, batched=False, skip_sort=False):
            class _Spec:
                def allocate(self, device):
                    return {"layout": None}

            return _Spec()

        def run_standard(self, *args, **kwargs):
            calls.append((args, kwargs))
            return torch.zeros(1, HIDDEN)

    method._compute = _Compute()
    method._runtime_weights = object()
    x = torch.zeros(1, HIDDEN)
    topk_w = torch.ones(1, 1)
    topk_ids = torch.zeros(1, 1, dtype=torch.int32)
    out = method.apply(layer, x, topk_w, topk_ids, None, None)
    assert out.shape == (1, HIDDEN)
    assert len(calls) == 1


def test_factory_requires_unquantized_original_method():
    layer = _StubRoutedExperts(1, 0, {0: 0})
    ctx = _context(_moe_group(), layer)
    ctx.original_method = object()
    with pytest.raises(TypeError, match="UnquantizedFusedMoEMethod"):
        IluFp16ToFp4OnlineMoEMethod.from_ilu_runtime_config(ctx)


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"weights.loading.stage": "process_weights_after_loading"}, "weight_load"),
        ({"weights.source.format": "fp8-block"}, "weights.source.format"),
        ({"weights.source.dtypes": ["float16"]}, "weights.source.dtypes"),
        ({"require.original_disposition": "quantized"}, "original_disposition"),
        ({"weights.target.group_size": 32}, "group_size"),
        ({"iluvatar.converter_backend": "cuda"}, "converter_backend"),
        ({"iluvatar.fp8_block_shape": [128]}, "fp8_block_shape"),
    ],
)
def test_invalid_contracts_are_rejected(overrides, message):
    layer = _StubRoutedExperts(1, 0, {0: 0})
    with pytest.raises((ValueError, TypeError), match=message):
        IluFp16ToFp4OnlineMoEMethod.from_ilu_runtime_config(
            _context(_moe_group(**overrides), layer)
        )


def test_example_file_yaml_sha256_matches_the_shipped_json():
    import hashlib

    import yaml

    payload = yaml.safe_load((EXAMPLE_DIR / "fp8-fp4-file.yaml").read_text())
    declared = payload["additional-config"]["ilu_quant"]["sha256"]
    actual = hashlib.sha256(
        (EXAMPLE_DIR / "fp8-fp4-runtime.json").read_bytes()
    ).hexdigest()
    assert declared == f"sha256:{actual}"


def test_inline_and_file_examples_describe_the_same_groups():
    import json

    import yaml

    inline = yaml.safe_load((EXAMPLE_DIR / "fp8-fp4-inline.yaml").read_text())
    inline_quant = dict(inline["additional-config"]["ilu_quant"])
    inline_quant.pop("source")
    from_json = json.loads((EXAMPLE_DIR / "fp8-fp4-runtime.json").read_text())
    assert inline_quant == from_json


def _has_ixmm_ivcore30() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from vllm_iluvatar.ilu_util.arch import is_ivcore30
        from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.fp8_moe import (
            _ixmm_backend_available,
        )

        return is_ivcore30() and _ixmm_backend_available()
    except Exception:
        return False


@pytest.mark.skipif(
    not _has_ixmm_ivcore30(),
    reason="requires an ivcore30 GPU with ixmm backend",
)
@pytest.mark.parametrize("backend", ["torch", "ixformer_native"])
@pytest.mark.usefixtures("default_vllm_config")
def test_load_time_bf16_matches_explicit_native_to_fp4(backend, monkeypatch):
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.fp8_moe import (
        _ixmm_backend_available,
    )

    if not _ixmm_backend_available():
        pytest.skip("ixmm backend unavailable")

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.fp8."
        "get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    local = {e: e for e in range(NUM_EXPERTS)}
    layer = _StubRoutedExperts(1, 0, local)
    quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=list(BLOCK),
    )
    method = IluFp16ToFp4OnlineMoEMethod(
        quant_config,
        layer,
        source=Fp8SourceLayout(format="fp8-block", block_shape=BLOCK),
        converter_backend=backend,
    )
    layer.quant_method = method
    with torch.device("cuda"):
        method.create_weights(
            layer=layer,
            num_experts=len(local),
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE,
            params_dtype=torch.bfloat16,
            weight_loader=layer.weight_loader,
        )

    g = torch.Generator(device="cuda").manual_seed(7)
    ckpt = {}
    for e in range(NUM_EXPERTS):
        ckpt[(e, "w1")] = torch.randn(
            INTERMEDIATE, HIDDEN, generator=g, dtype=torch.bfloat16, device="cuda"
        )
        ckpt[(e, "w3")] = torch.randn(
            INTERMEDIATE, HIDDEN, generator=g, dtype=torch.bfloat16, device="cuda"
        )
        ckpt[(e, "w2")] = torch.randn(
            HIDDEN, INTERMEDIATE, generator=g, dtype=torch.bfloat16, device="cuda"
        )

    for e in range(NUM_EXPERTS):
        for shard in ("w1", "w3", "w2"):
            param_name = "w13_weight" if shard in ("w1", "w3") else "w2_weight"
            param = getattr(layer, param_name)
            param.weight_loader(
                param=param,
                loaded_weight=ckpt[(e, shard)],
                weight_name=f"experts.{param_name}",
                shard_id=shard,
                expert_id=e,
                return_success=True,
            )
    # Community can invoke the loader twice for the same shard. A second
    # convert from a fresh zeros staging used to poison FP4 scales with Inf.
    for e in range(NUM_EXPERTS):
        for shard in ("w1", "w3", "w2"):
            param_name = "w13_weight" if shard in ("w1", "w3") else "w2_weight"
            param = getattr(layer, param_name)
            param.weight_loader(
                param=param,
                loaded_weight=ckpt[(e, shard)],
                weight_name=f"experts.{param_name}",
                shard_id=shard,
                expert_id=e,
                return_success=True,
            )
    method.process_weights_after_loading(layer)
    assert not hasattr(layer, "w13_weight_scale_inv")

    for e in range(NUM_EXPERTS):
        for shard, native in (
            ("w1", ckpt[(e, "w1")]),
            ("w3", ckpt[(e, "w3")]),
            ("w2", ckpt[(e, "w2")]),
        ):
            ref_w, ref_s = convert_native_to_ix30_fp4(native, backend=backend)
            if shard == "w2":
                got_w = layer.w2_weight.data[e]
                got_s = layer.w2_weight_scale.data[e]
            else:
                size = INTERMEDIATE
                offset = 0 if shard == "w1" else size
                got_w = layer.w13_weight.data[e].narrow(1, offset, size)
                got_s = layer.w13_weight_scale.data[e].narrow(1, offset, size)
            assert torch.equal(got_w, ref_w), shard
            assert torch.equal(got_s, ref_s), shard


def _pad_native(native, runtime_n, runtime_k):
    n, k = native.shape
    if n == runtime_n and k == runtime_k:
        return native
    padded = native.new_zeros((runtime_n, runtime_k))
    padded[:n, :k].copy_(native)
    return padded


@pytest.mark.skipif(
    not _has_ixmm_ivcore30(),
    reason="requires an ivcore30 GPU with ixmm backend",
)
@pytest.mark.parametrize("backend", ["torch", "ixformer_native"])
@pytest.mark.usefixtures("default_vllm_config")
def test_load_time_bf16_i384_crops_converted_weight_and_scale(backend, monkeypatch):
    """MiniMax TP8 I=384: converter pads N to 512, loader crops weight and scale."""
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.fp8."
        "get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    hidden, intermediate, experts = HIDDEN, 384, NUM_EXPERTS
    local = {e: e for e in range(experts)}
    layer = _StubRoutedExperts(1, 0, local, hidden=hidden, intermediate=intermediate)
    method = IluFp16ToFp4OnlineMoEMethod(
        Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=list(BLOCK),
        ),
        layer,
        source=Fp8SourceLayout(format="fp8-block", block_shape=BLOCK),
        converter_backend=backend,
    )
    layer.quant_method = method
    with torch.device("cuda"):
        method.create_weights(
            layer=layer,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size_per_partition=intermediate,
            params_dtype=torch.bfloat16,
            weight_loader=layer.weight_loader,
        )

    runtime = _align_up(intermediate, 128)
    w13_k = _align_up(hidden, 256)
    w2_n = _align_up(hidden, 256)
    w2_k = _align_up(runtime, 256)
    assert runtime == 384
    assert tuple(layer.w13_weight.shape[-1:]) == (2 * runtime,)

    g = torch.Generator(device="cuda").manual_seed(11)
    ckpt = {}
    for e in range(experts):
        ckpt[(e, "w1")] = torch.randn(
            intermediate, hidden, generator=g, dtype=torch.bfloat16, device="cuda"
        )
        ckpt[(e, "w3")] = torch.randn(
            intermediate, hidden, generator=g, dtype=torch.bfloat16, device="cuda"
        )
        ckpt[(e, "w2")] = torch.randn(
            hidden, intermediate, generator=g, dtype=torch.bfloat16, device="cuda"
        )
        for shard in ("w1", "w3", "w2"):
            param_name = "w13_weight" if shard in ("w1", "w3") else "w2_weight"
            param = getattr(layer, param_name)
            param.weight_loader(
                param=param,
                loaded_weight=ckpt[(e, shard)],
                weight_name=f"experts.{param_name}",
                shard_id=shard,
                expert_id=e,
                return_success=True,
            )
    method.process_weights_after_loading(layer)

    for e in range(experts):
        for shard, native in (("w1", ckpt[(e, "w1")]), ("w3", ckpt[(e, "w3")])):
            padded = _pad_native(native, runtime, w13_k)
            ref_w, ref_s = convert_native_to_ix30_fp4(padded, backend=backend)
            assert ref_w.shape[-1] == 512
            assert ref_s.shape[-1] == 512
            offset = 0 if shard == "w1" else runtime
            got_w = layer.w13_weight.data[e].narrow(1, offset, runtime)
            got_s = layer.w13_weight_scale.data[e].narrow(1, offset, runtime)
            assert torch.equal(got_w, ref_w.narrow(-1, 0, runtime)), shard
            assert torch.equal(got_s, ref_s.narrow(-1, 0, runtime)), shard
            assert not torch.equal(got_w, ref_w.narrow(-1, 128, runtime)), shard
        padded_w2 = _pad_native(ckpt[(e, "w2")], w2_n, w2_k)
        ref_w, ref_s = convert_native_to_ix30_fp4(padded_w2, backend=backend)
        assert torch.equal(layer.w2_weight.data[e], ref_w)
        assert torch.equal(layer.w2_weight_scale.data[e], ref_s)


def _swigluoai_ref(gate_up, limit, alpha, beta):
    """Reference for the uninterleaved SwiGLU-OAI used by MiniMax-M3."""
    d = gate_up.shape[-1] // 2
    gate, up = gate_up[..., :d], gate_up[..., d:]
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return gate * torch.sigmoid(alpha * gate) * (up + beta)


def _bf16_moe_reference(x, ckpt, topk_weights, topk_ids, limit, alpha, beta):
    """Dense BF16 MoE using the original (un-quantized) expert weights."""
    out = torch.zeros_like(x, dtype=torch.float32)
    for t in range(x.shape[0]):
        for k in range(topk_ids.shape[1]):
            e = int(topk_ids[t, k])
            w = float(topk_weights[t, k])
            gate_up = torch.cat(
                [
                    x[t].float() @ ckpt[(e, "w1")].float().T,
                    x[t].float() @ ckpt[(e, "w3")].float().T,
                ],
                dim=-1,
            )
            act = _swigluoai_ref(gate_up, limit, alpha, beta)
            out[t] += w * (act @ ckpt[(e, "w2")].float().T)
    return out


@pytest.mark.skipif(
    not _has_ixmm_ivcore30(),
    reason="requires an ivcore30 GPU with ixmm backend",
)
@pytest.mark.parametrize(
    "hidden,inter,experts",
    [
        (HIDDEN, INTERMEDIATE, NUM_EXPERTS),
        # MiniMax TP8 local intermediate is 384: converter pads N to 512
        # and the loader crops weight/scale back before apply().
        (HIDDEN, 384, NUM_EXPERTS),
        # MiniMax-M3 routed-expert shapes (config hidden_size /
        # intermediate_size); EP keeps intermediate un-sharded.
        (6144, 3072, 2),
    ],
    ids=["small", "i384", "m3_shapes"],
)
@pytest.mark.usefixtures("default_vllm_config")
def test_load_time_fp4_moe_matches_bf16_reference(hidden, inter, experts, monkeypatch):
    """The served FP4 MoE must track a BF16 reference, not just be self-consistent.

    ``test_load_time_bf16_matches_explicit_fp8_then_fp4`` only proves the loader
    reproduces ``convert_native_to_ix30_fp4`` byte for byte. That stays green even when
    the served numerics are wrong, which is how a garbage-output regression can
    hide. This drives the real ``apply()`` and compares against the original
    BF16 weights.
    """
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.fp8."
        "get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    torch.manual_seed(0)
    local = {e: e for e in range(experts)}
    layer = _StubRoutedExperts(1, 0, local, hidden=hidden, intermediate=inter)
    quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=list(BLOCK),
    )
    method = IluFp16ToFp4OnlineMoEMethod(
        quant_config,
        layer,
        source=Fp8SourceLayout(format="fp8-block", block_shape=BLOCK),
    )
    layer.quant_method = method
    with torch.device("cuda"):
        method.create_weights(
            layer=layer,
            num_experts=len(local),
            hidden_size=hidden,
            intermediate_size_per_partition=inter,
            params_dtype=torch.bfloat16,
            weight_loader=layer.weight_loader,
        )

    g = torch.Generator(device="cuda").manual_seed(7)
    ckpt = {}
    for e in range(experts):
        for shard, shape in (
            ("w1", (inter, hidden)),
            ("w3", (inter, hidden)),
            ("w2", (hidden, inter)),
        ):
            ckpt[(e, shard)] = (
                torch.randn(shape, generator=g, dtype=torch.bfloat16, device="cuda")
                * 0.05
            )

    for e in range(experts):
        for shard in ("w1", "w3", "w2"):
            param_name = "w13_weight" if shard in ("w1", "w3") else "w2_weight"
            param = getattr(layer, param_name)
            param.weight_loader(
                param=param,
                loaded_weight=ckpt[(e, shard)],
                weight_name=f"experts.{param_name}",
                shard_id=shard,
                expert_id=e,
                return_success=True,
            )
    # MiniMax-M3 activation parameters must be on the layer before bind
    # (``process_weights_after_loading`` -> ``_compute_config``).
    layer.swiglu_limit, layer.swiglu_alpha, layer.swiglu_beta = 7.0, 1.702, 1.0
    layer.local_num_experts = experts
    layer.global_num_experts = experts
    layer.apply_router_weight_on_input = False
    method.process_weights_after_loading(layer)

    layer._expert_map = None
    layer._ilu_output_scale = 1.0

    num_tokens, top_k = 8, 2
    x = torch.randn(
        num_tokens, hidden, generator=g, dtype=torch.bfloat16, device="cuda"
    )
    topk_ids = torch.randint(
        0,
        experts,
        (num_tokens, top_k),
        generator=g,
        device="cuda",
        dtype=torch.int32,
    )
    topk_weights = torch.rand(
        num_tokens, top_k, generator=g, dtype=torch.float32, device="cuda"
    )
    topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)

    got = method.apply(layer, x, topk_weights, topk_ids, None, None).float()
    ref = _bf16_moe_reference(
        x,
        ckpt,
        topk_weights,
        topk_ids,
        layer.swiglu_limit,
        layer.swiglu_alpha,
        layer.swiglu_beta,
    )

    assert torch.isfinite(got).all(), "FP4 MoE produced non-finite output"
    cos = torch.nn.functional.cosine_similarity(
        got.flatten(), ref.flatten(), dim=0
    ).item()
    rel = ((got - ref).norm() / ref.norm().clamp(min=1e-6)).item()
    assert cos > 0.95, f"FP4 MoE decorrelated from BF16 reference: cos={cos:.4f}"
    assert rel < 0.35, f"FP4 MoE relative error too large: {rel:.4f}"


def _fp4_dummy_layer(*, bf16: bool):
    layer = _StubRoutedExperts(1, 0, {i: i for i in range(NUM_EXPERTS)})
    if not bf16:
        layer.activation = "silu"
        layer.swiglu_limit = None
    return layer


def _patch_fp4_dummy_env(monkeypatch):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils
    from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe import (
        fp8_to_fp4,
    )

    monkeypatch.setattr(weight_utils, "is_dummy_load", lambda: True)
    monkeypatch.setattr(fp8_to_fp4, "_ixmm_backend_available", lambda: True)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore30")


@pytest.mark.parametrize("bf16", [False, True])
def test_fp4_dummy_create_and_finalize(bf16, monkeypatch):
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.fp8_to_fp4 import (
        IluFp8ToFp4OnlineMoEMethod,
    )

    _patch_fp4_dummy_env(monkeypatch)
    layer = _fp4_dummy_layer(bf16=bf16)
    quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=list(BLOCK),
    )
    method_cls = IluFp16ToFp4OnlineMoEMethod if bf16 else IluFp8ToFp4OnlineMoEMethod
    method = method_cls(quant_config, layer)
    method.create_weights(layer, NUM_EXPERTS, HIDDEN, INTERMEDIATE, torch.bfloat16)
    method.process_weights_after_loading(layer)
    assert method._compute is not None
    assert torch.isfinite(layer.w13_weight_scale).all()


def test_fp4_real_load_still_requires_converted_shards(monkeypatch):
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe import (
        fp8_to_fp4,
    )
    from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.fp8_to_fp4 import (
        IluFp8ToFp4OnlineMoEMethod,
    )

    monkeypatch.setattr(fp8_to_fp4, "_ixmm_backend_available", lambda: True)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore30")
    layer = _fp4_dummy_layer(bf16=False)
    method = IluFp8ToFp4OnlineMoEMethod(
        Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=list(BLOCK),
        ),
        layer,
    )
    method.create_weights(layer, NUM_EXPERTS, HIDDEN, INTERMEDIATE, torch.bfloat16)
    with pytest.raises(RuntimeError, match="never converted"):
        method.process_weights_after_loading(layer)


def test_convert_native_pads_unaligned_n_and_k(monkeypatch):
    """Native preprocess wants N and K on 256; convert pads first."""
    ixfops = pytest.importorskip("ixformer.functions")
    seen = {}

    def fake_preprocess(packed, scale, backend=None):
        seen["packed"] = tuple(packed.shape)
        seen["scale"] = tuple(scale.shape)
        n = packed.shape[-2]
        k = packed.shape[-1] * 2
        return (
            torch.zeros(packed.shape[0], k // 2, n, dtype=torch.uint8),
            torch.ones(packed.shape[0], k // 256, n),
        )

    monkeypatch.setattr(ixfops, "preprocess_weight_for_ixmm", fake_preprocess)
    weight = torch.ones(200, 192, dtype=torch.bfloat16)
    converted, scale = convert_native_to_ix30_fp4(weight, backend="torch")
    assert seen["packed"] == (1, 256, 128)
    assert seen["scale"] == (1, 256, 8)
    assert tuple(converted.shape) == (128, 256)
    assert tuple(scale.shape) == (1, 256)


def _align_up(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def _bf16_convert_layer(hidden=256, intermediate=256, experts=1):
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    layer = torch.nn.Module()
    layer.layer_name = "experts"
    layer.moe_config = SimpleNamespace(
        is_act_and_mul=True,
        intermediate_size=intermediate,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=None,
        moe_backend="auto",
        has_bias=False,
        hidden_dim=hidden,
        hidden_dim_unpadded=hidden,
        tp_rank=0,
        tp_size=1,
        ep_rank=0,
        moe_parallel_config=SimpleNamespace(tp_size=1),
    )
    method = IluFp16ToFp4OnlineMoEMethod(
        Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=list(BLOCK),
        ),
        layer,
        source=Fp8SourceLayout(format="fp8-block", block_shape=BLOCK),
    )
    method.converter_backend = "torch"
    method._hidden_size = hidden
    method._intermediate_size = intermediate
    runtime = _align_up(intermediate, 128)
    w13_k = _align_up(hidden, 256)
    w2_n = _align_up(hidden, 256)
    w2_k = _align_up(runtime, 256)
    method._runtime_intermediate = runtime
    method._w13_k = w13_k
    method._w2_n = w2_n
    method._w2_k = w2_k
    layer.register_parameter(
        "w13_weight",
        torch.nn.Parameter(
            torch.zeros(experts, w13_k // 2, 2 * runtime, dtype=torch.uint8),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "w13_weight_scale",
        torch.nn.Parameter(
            torch.ones(experts, w13_k // 256, 2 * runtime),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "w2_weight",
        torch.nn.Parameter(
            torch.zeros(experts, w2_k // 2, w2_n, dtype=torch.uint8),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "w2_weight_scale",
        torch.nn.Parameter(
            torch.ones(experts, w2_k // 256, w2_n),
            requires_grad=False,
        ),
    )
    return method, layer


def test_bf16_w13_converts_each_half_and_clears_scale_ready(monkeypatch):
    # MiniMax TP8 half N=384 is not 256-aligned; convert pads then crops.
    intermediate = 384
    method, layer = _bf16_convert_layer(hidden=HIDDEN, intermediate=intermediate)
    converted = []

    def fake_convert(native, backend=None):
        converted.append(tuple(native.shape))
        n, k = native.shape
        padded_n = (n + 255) // 256 * 256
        padded_k = (k + 255) // 256 * 256
        return (
            torch.zeros(padded_k // 2, padded_n, dtype=torch.uint8),
            torch.ones(padded_k // 256, padded_n),
        )

    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.fp16_to_fp4.convert_native_to_ix30_fp4",
        fake_convert,
    )
    staging = method._get_staging(layer, "w13", 0)
    staging[:intermediate].fill_(1)
    method._scale_ready.add(("w13", 0, "w1"))
    method._mark_ready(layer, method._weight_ready, "w13", 0, "w1")
    runtime = _align_up(intermediate, 128)
    w13_k = _align_up(HIDDEN, 256)
    assert converted == [(runtime, w13_k)]
    assert ("w13", 0, "w1") in method._converted
    assert ("w13", 0, "w1") not in method._weight_ready
    assert ("w13", 0) in method._staging
    staging[intermediate:].fill_(2)
    method._mark_ready(layer, method._weight_ready, "w13", 0, "w3")
    assert converted == [(runtime, w13_k), (runtime, w13_k)]
    assert method._converted >= {("w13", 0, "w1"), ("w13", 0, "w3")}
    assert not method._weight_ready
    assert not method._scale_ready
    assert ("w13", 0) not in method._staging
    assert tuple(layer.w13_weight.data[0].shape[-1:]) == (2 * runtime,)


def test_bf16_i384_crops_padded_convert_weight_and_scale(monkeypatch):
    # Converter pads N=384 to 512; dest halves stay 384. Markers make a
    # crop from the wrong end visible on both weight and scale.
    intermediate = 384
    method, layer = _bf16_convert_layer(hidden=HIDDEN, intermediate=intermediate)
    runtime = method._runtime_intermediate
    assert runtime == 384

    def fake_convert(native, backend=None):
        n, k = native.shape
        padded_n = (n + 255) // 256 * 256
        cols = torch.arange(padded_n, dtype=torch.int32)
        weight = (cols % 251).to(torch.uint8).unsqueeze(0).expand(k // 2, padded_n)
        scale = cols.to(torch.float32).unsqueeze(0).expand(max(k // 256, 1), padded_n)
        return weight.contiguous(), scale.contiguous()

    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.fp16_to_fp4.convert_native_to_ix30_fp4",
        fake_convert,
    )
    staging = method._get_staging(layer, "w13", 0)
    staging[:intermediate].fill_(1)
    staging[intermediate:].fill_(2)
    method._mark_ready(layer, method._weight_ready, "w13", 0, "w1")
    method._mark_ready(layer, method._weight_ready, "w13", 0, "w3")
    staging_w2 = method._get_staging(layer, "w2", 0)
    staging_w2.fill_(3)
    method._mark_ready(layer, method._weight_ready, "w2", 0, "w2")

    expected_w, expected_s = fake_convert(
        method._pad_native_shard(staging[:intermediate], runtime, method._w13_k)
    )
    assert expected_w.shape[-1] == 512
    cropped_w = expected_w.narrow(-1, 0, runtime)
    cropped_s = expected_s.narrow(-1, 0, runtime)
    assert torch.equal(layer.w13_weight.data[0][:, :runtime], cropped_w)
    assert torch.equal(layer.w13_weight.data[0][:, runtime:], cropped_w)
    assert torch.equal(layer.w13_weight_scale.data[0][:, :runtime], cropped_s)
    assert torch.equal(layer.w13_weight_scale.data[0][:, runtime:], cropped_s)
    assert int(layer.w13_weight.data[0][0, 0]) == 0
    assert int(layer.w13_weight.data[0][0, runtime - 1]) == (runtime - 1) % 251
    assert float(layer.w13_weight_scale.data[0][0, runtime - 1]) == float(runtime - 1)
    padded_w2 = method._pad_native_shard(staging_w2, method._w2_n, method._w2_k)
    expected_w2, expected_s2 = fake_convert(padded_w2)
    assert torch.equal(layer.w2_weight.data[0], expected_w2.narrow(-1, 0, method._w2_n))
    assert torch.equal(
        layer.w2_weight_scale.data[0], expected_s2.narrow(-1, 0, method._w2_n)
    )


def test_bf16_expert_adjacent_w1_w3_converts(monkeypatch):
    method, layer = _bf16_convert_layer(hidden=HIDDEN, intermediate=384)

    def fake_convert(native, backend=None):
        n, k = native.shape
        padded_n = (n + 255) // 256 * 256
        padded_k = (k + 255) // 256 * 256
        return (
            torch.zeros(padded_k // 2, padded_n, dtype=torch.uint8),
            torch.ones(padded_k // 256, padded_n),
        )

    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.fp16_to_fp4.convert_native_to_ix30_fp4",
        fake_convert,
    )
    method.max_pending_shards = 2
    method._get_staging(layer, "w13", 0)
    method._mark_ready(layer, method._weight_ready, "w13", 0, "w1")
    method._mark_ready(layer, method._weight_ready, "w13", 0, "w3")
    assert method._converted >= {("w13", 0, "w1"), ("w13", 0, "w3")}
    assert not method._weight_ready


@pytest.mark.parametrize("intermediate", [HIDDEN, 384])
def test_bf16_all_w1_before_any_w3_converts(intermediate, monkeypatch):
    experts = 5
    method, layer = _bf16_convert_layer(
        hidden=HIDDEN, intermediate=intermediate, experts=experts
    )
    method.max_pending_shards = 8

    def fake_convert(native, backend=None):
        n, k = native.shape
        padded_n = (n + 255) // 256 * 256
        padded_k = (k + 255) // 256 * 256
        return (
            torch.zeros(padded_k // 2, padded_n, dtype=torch.uint8),
            torch.ones(padded_k // 256, padded_n),
        )

    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.fp16_to_fp4.convert_native_to_ix30_fp4",
        fake_convert,
    )
    for expert in range(experts):
        staging = method._get_staging(layer, "w13", expert)
        staging[:intermediate].fill_(1)
        method._mark_ready(layer, method._weight_ready, "w13", expert, "w1")
        assert ("w13", expert, "w1") in method._converted
        assert ("w13", expert) in method._staging
    for expert in range(experts):
        staging = method._staging[("w13", expert)]
        staging[intermediate:].fill_(2)
        method._mark_ready(layer, method._weight_ready, "w13", expert, "w3")
    assert method._converted >= {
        ("w13", expert, shard) for expert in range(experts) for shard in ("w1", "w3")
    }
    assert not method._weight_ready
    assert not method._staging


def test_bf16_w13_places_halves_on_runtime_boundary(monkeypatch):
    hidden, intermediate = 256, 192
    method, layer = _bf16_convert_layer(hidden=hidden, intermediate=intermediate)
    runtime = method._runtime_intermediate
    assert runtime == 256

    def fake_convert(native, backend=None):
        n, k = native.shape
        # Encode the native row index in the packed image so the test can
        # see which staging rows landed in each runtime half.
        rows = torch.arange(n, dtype=torch.int32).unsqueeze(1).expand(n, k // 2)
        weight = (rows % 251).to(torch.uint8).transpose(0, 1).contiguous()
        scale = torch.arange(n, dtype=torch.float32).unsqueeze(0).expand(k // 256, n)
        return weight, scale.contiguous()

    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.fp16_to_fp4.convert_native_to_ix30_fp4",
        fake_convert,
    )
    staging = method._get_staging(layer, "w13", 0)
    staging[:intermediate].fill_(1)
    staging[intermediate:].fill_(2)
    method._mark_ready(layer, method._weight_ready, "w13", 0, "w1")
    method._mark_ready(layer, method._weight_ready, "w13", 0, "w3")

    w1_native = method._pad_native_shard(staging[:intermediate], runtime, method._w13_k)
    w3_native = method._pad_native_shard(staging[intermediate:], runtime, method._w13_k)
    assert torch.equal(w1_native[:intermediate], staging[:intermediate])
    assert torch.count_nonzero(w1_native[intermediate:]) == 0
    assert torch.equal(w3_native[:intermediate], staging[intermediate:])
    assert torch.count_nonzero(w3_native[intermediate:]) == 0

    expected_w1, expected_s1 = fake_convert(w1_native)
    expected_w3, expected_s3 = fake_convert(w3_native)
    assert torch.equal(layer.w13_weight.data[0][:, :runtime], expected_w1)
    assert torch.equal(layer.w13_weight.data[0][:, runtime:], expected_w3)
    assert torch.equal(layer.w13_weight_scale.data[0][:, :runtime], expected_s1)
    assert torch.equal(layer.w13_weight_scale.data[0][:, runtime:], expected_s3)
    # Gate half occupies [0:runtime]; up half starts at runtime, not at I=192.
    assert int(layer.w13_weight.data[0][0, 0]) == 0
    assert int(layer.w13_weight.data[0][0, runtime]) == 0
    assert int(layer.w13_weight.data[0][0, intermediate]) == intermediate % 251


def test_bf16_w2_pads_native_shard_to_runtime(monkeypatch):
    hidden, intermediate = 256, 192
    method, layer = _bf16_convert_layer(hidden=hidden, intermediate=intermediate)

    def fake_convert(native, backend=None):
        n, k = native.shape
        rows = torch.arange(n, dtype=torch.int32).unsqueeze(1).expand(n, k // 2)
        weight = (rows % 251).to(torch.uint8).transpose(0, 1).contiguous()
        scale = (
            torch.arange(n, dtype=torch.float32)
            .unsqueeze(0)
            .expand(max(k // 256, 1), n)
        )
        return weight, scale.contiguous()

    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.fp16_to_fp4.convert_native_to_ix30_fp4",
        fake_convert,
    )
    staging = method._get_staging(layer, "w2", 0)
    staging.copy_(
        torch.arange(hidden * intermediate, dtype=torch.bfloat16).reshape(
            hidden, intermediate
        )
    )
    method._mark_ready(layer, method._weight_ready, "w2", 0, "w2")

    padded = method._pad_native_shard(staging, method._w2_n, method._w2_k)
    assert padded.shape == (method._w2_n, method._w2_k)
    assert torch.equal(padded[:hidden, :intermediate], staging)
    assert torch.count_nonzero(padded[:, intermediate:]) == 0
    expected_w, expected_s = fake_convert(padded)
    assert torch.equal(layer.w2_weight.data[0], expected_w)
    assert torch.equal(layer.w2_weight_scale.data[0], expected_s)
