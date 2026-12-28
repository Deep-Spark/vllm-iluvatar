# SPDX-License-Identifier: Apache-2.0
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from conftest import requires_cuda
from vllm import ModelRegistry
from vllm import distributed as dist
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.config.speculative import SpeculativeConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.utils.torch_utils import set_default_torch_dtype

from tests.conftest import requires_corex30
from vllm_iluvatar.models.glm_loop.attention import (
    GlmLoopRotaryEmbedding,
    _attend_ixattn,
    _attend_ixattn_dual,
    _attend_torch,
    _can_use_fused_dual_ixattn,
    _ixattn_extra_pool_supported,
    _pad_query_heads,
    apply_glm_mrope,
    build_window_indices,
    merge_banks,
    sequence_positions,
)
from vllm_iluvatar.models.glm_loop.config import GlmLoopConfig, GlmLoopTextConfig
from vllm_iluvatar.models.glm_loop.layout import (
    build_glm_mrope_axis_map,
    expand_glm_loop_config,
)
from vllm_iluvatar.models.glm_loop.model import GlmLoopRegionState, _enter_region
from vllm_iluvatar.models.glm_loop.mtp import GlmLoopMTPModel
from vllm_iluvatar.models.glm_loop.multimodal import GlmLoopForConditionalGeneration


def _write_synthetic_checkpoint_config(tmp_path: Path) -> Path:
    """Create a self-contained GLM-5.4 config.json fixture with no external weights."""
    cfg = GlmLoopConfig()
    data = cfg.to_dict()
    data["architectures"] = ["GlmLoopForConditionalGeneration"]
    cfg_dir = tmp_path / "glm_loop_cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.json").write_text(json.dumps(data))
    return cfg_dir


@pytest.fixture(scope="module")
def synthetic_checkpoint(tmp_path_factory) -> Path:
    return _write_synthetic_checkpoint_config(tmp_path_factory.mktemp("glm_loop_ckpt"))


@contextlib.contextmanager
def _glm_loop_registration():
    from typing import Literal, get_args

    import vllm.config.speculative as community_speculative
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        CompressedTensorsMoEMethod,
    )
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

    from vllm_iluvatar.config.speculative import make_hf_config_override
    from vllm_iluvatar.envs import apply as apply_ilu_envs
    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_routed_experts as _ilu_routed_experts,  # noqa: F401
    )
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.ilu_compressed_tensors_moe import (
        IluCompressedTensorsMoEMethod,
    )
    from vllm_iluvatar.models.glm_loop import (
        config as glm_config_mod,
    )
    from vllm_iluvatar.models.glm_loop import (
        model as glm_model_mod,
    )
    from vllm_iluvatar.models.glm_loop import (
        mtp as glm_mtp_mod,
    )
    from vllm_iluvatar.models.glm_loop import (
        multimodal as glm_mm_mod,
    )
    from vllm_iluvatar.v1.worker.gpu.pcp_manager import make_validate_config

    apply_ilu_envs()
    glm_config_mod.register_model()
    glm_model_mod.register_model()
    glm_mtp_mod.register_model()
    glm_mm_mod.register_model()

    # Use scoped monkeypatches instead of global register_general(), which
    # irreversibly patches unrelated vLLM modules (e.g. kv_cache_utils) for
    # subsequent tests in the same pytest process.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            SpeculativeConfig,
            "hf_config_override",
            staticmethod(make_hf_config_override(SpeculativeConfig.hf_config_override)),
        )
        if "glm_loop_mtp" not in get_args(community_speculative.MTPModelTypes):
            mp.setattr(
                community_speculative,
                "MTPModelTypes",
                Literal[
                    (*get_args(community_speculative.MTPModelTypes), "glm_loop_mtp")
                ],
            )
        mp.setattr(
            PCPManager,
            "validate_config",
            staticmethod(make_validate_config(PCPManager.validate_config)),
        )
        mp.setattr(
            CompressedTensorsMoEMethod,
            "get_moe_method",
            staticmethod(IluCompressedTensorsMoEMethod.get_moe_method),
        )
        # Assert lazy string registration before overriding with concrete classes
        # so ModelConfig avoids spawning subprocesses during unit tests.
        assert "GlmLoopForConditionalGeneration" in ModelRegistry.models
        assert "GlmLoopMTPModel" in ModelRegistry.models
        saved_models = {
            name: ModelRegistry.models[name]
            for name in ("GlmLoopForConditionalGeneration", "GlmLoopMTPModel")
        }
        assert (
            saved_models["GlmLoopForConditionalGeneration"].load_model_cls()
            is GlmLoopForConditionalGeneration
        )
        assert saved_models["GlmLoopMTPModel"].load_model_cls() is GlmLoopMTPModel
        try:
            ModelRegistry.register_model(
                "GlmLoopForConditionalGeneration", GlmLoopForConditionalGeneration
            )
            ModelRegistry.register_model("GlmLoopMTPModel", GlmLoopMTPModel)
            yield
        finally:
            for name, entry in saved_models.items():
                ModelRegistry.models[name] = entry


@pytest.fixture(scope="module")
def registration():
    with _glm_loop_registration():
        yield


@pytest.fixture(scope="module")
def hf_reference(tmp_path_factory):
    if fixture_path := os.environ.get("GLM_LOOP_REFERENCE_DATA"):
        return torch.load(fixture_path, weights_only=True)
    ref_env = os.environ.get("GLM_LOOP_REFERENCE")
    if not ref_env:
        pytest.skip(
            "Set GLM_LOOP_REFERENCE_DATA or GLM_LOOP_REFERENCE for HF parity tests"
        )
    source = Path(ref_env) / "transformers/src"
    if not source.is_dir():
        pytest.skip(f"GLM_LOOP_REFERENCE transformers source not found at {source}")
    result = tmp_path_factory.mktemp("glm_loop_reference") / "tensors.pt"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(
            None,
            (
                str(source),
                env.get("GLM_LOOP_HF_DEPS"),
                env.get("PYTHONPATH"),
            ),
        )
    )
    env["OMP_NUM_THREADS"] = "2"
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("hf_reference.py")), str(result)],
        env=env,
        check=True,
    )
    return torch.load(result, weights_only=True)


def _metric(name, actual, expected, threshold):
    error = (actual.float() - expected.float()).abs().max().item()
    assert error < threshold, f"{name} max_abs_error={error:.9g} >= {threshold:.9g}"


def test_registration_failure_restores_public_patches_and_registry(monkeypatch):
    import vllm.config.speculative as community_speculative
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        CompressedTensorsMoEMethod,
    )
    from vllm.model_executor.models.registry import _LazyRegisteredModel
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

    from vllm_iluvatar.models.glm_loop import (
        config as glm_config_mod,
    )
    from vllm_iluvatar.models.glm_loop import (
        model as glm_model_mod,
    )
    from vllm_iluvatar.models.glm_loop import (
        mtp as glm_mtp_mod,
    )
    from vllm_iluvatar.models.glm_loop import (
        multimodal as glm_mm_mod,
    )

    glm_config_mod.register_model()
    glm_model_mod.register_model()
    glm_mtp_mod.register_model()
    glm_mm_mod.register_model()

    orig_hf_override = SpeculativeConfig.hf_config_override
    orig_mtp_types = community_speculative.MTPModelTypes
    orig_validate_config = PCPManager.validate_config
    orig_get_moe_method = CompressedTensorsMoEMethod.get_moe_method
    orig_entries = {
        name: ModelRegistry.models[name]
        for name in ("GlmLoopForConditionalGeneration", "GlmLoopMTPModel")
    }

    def assert_restored():
        assert SpeculativeConfig.hf_config_override is orig_hf_override
        assert community_speculative.MTPModelTypes is orig_mtp_types
        assert PCPManager.validate_config is orig_validate_config
        assert CompressedTensorsMoEMethod.get_moe_method is orig_get_moe_method
        for name, entry in orig_entries.items():
            assert type(ModelRegistry.models[name]) is type(entry)
            assert ModelRegistry.models[name] == entry

    with monkeypatch.context() as sub_mp:
        sub_mp.setattr(_LazyRegisteredModel, "load_model_cls", lambda _self: object)
        with pytest.raises(AssertionError), _glm_loop_registration():
            pytest.fail("registration should have failed on wrong load_model_cls")
    assert_restored()

    real_register_model = ModelRegistry.register_model

    def fail_on_second_model(model_arch, model_cls):
        if model_arch == "GlmLoopMTPModel":
            raise RuntimeError("injected second register_model failure")
        return real_register_model(model_arch, model_cls)

    with monkeypatch.context() as sub_mp:
        sub_mp.setattr(ModelRegistry, "register_model", fail_on_second_model)
        with (
            pytest.raises(RuntimeError, match="second register_model failure"),
            _glm_loop_registration(),
        ):
            pytest.fail("registration should have failed on second register_model")
    assert_restored()


def test_checkpoint_registration(registration, synthetic_checkpoint):
    model = ModelConfig(model=str(synthetic_checkpoint), skip_tokenizer_init=True)
    main = model.hf_text_config
    draft_model = ModelConfig(
        model=str(synthetic_checkpoint),
        runner="draft",
        skip_tokenizer_init=True,
        hf_overrides=SpeculativeConfig.hf_config_override,
    )
    draft = draft_model.hf_text_config
    assert draft_model.get_total_num_hidden_layers() == 78
    assert draft_model.is_deepseek_mla
    assert set(
        (
            "GlmLoopForCausalLM",
            "GlmLoopForConditionalGeneration",
            "GlmLoopMTPModel",
        )
    ).issubset(ModelRegistry.get_supported_archs())
    assert main._glm_loop_physical_num_hidden_layers == draft.num_hidden_layers == 78
    assert main.num_hidden_layers == model.get_total_num_hidden_layers() == 106
    assert model.is_deepseek_mla and model.get_head_size() == 576
    assert draft.architectures == ["GlmLoopMTPModel"]
    assert draft.model_type == "glm_loop_mtp"
    assert not main.loop_kv_cache_swa


def test_checkpoint_layout():
    config = GlmLoopConfig()
    text = config.text_config
    actual = expand_glm_loop_config(config)
    slots = tuple(actual.slot_to_physical(i) for i in range(actual.effective_layers))
    expected_slots = tuple(range(26)) + tuple(range(26, 54)) * 2 + tuple(range(54, 78))
    assert slots == expected_slots
    assert actual.region_boundaries == (26, 54, 82)
    for physical in range(78):
        assert actual.physical_to_slots(physical) == tuple(
            slot for slot, src in enumerate(slots) if physical == src
        )
    actual_anchors = actual.index_anchors(text.indexer_types)
    retained = sorted(set(actual_anchors[54:82]))
    assert retained == [26, 30, 34, 38, 42, 46, 50]
    assert text.indexer_types.count("full") == 21


def test_mrope(hf_reference):
    axes = build_glm_mrope_axis_map([8, 12, 12])
    assert [axes.count(axis) for axis in range(3)] == [8, 12, 12]
    rotary = GlmLoopRotaryEmbedding(GlmLoopTextConfig(), 128)
    positions = hf_reference["real_positions"]
    cos, sin = rotary(positions)
    _metric("M-RoPE cosine", cos, hf_reference["cos"][..., :32], 1e-6)
    _metric("M-RoPE sine", sin, hf_reference["sin"][..., :32], 1e-6)
    sample = torch.randn(positions.size(1), 2, 64)
    cos_interleaved = hf_reference["cos"][..., :32].repeat_interleave(2, dim=-1)[
        :, None
    ]
    sin_interleaved = hf_reference["sin"][..., :32].repeat_interleave(2, dim=-1)[
        :, None
    ]
    rotated = torch.stack((-sample[..., 1::2], sample[..., ::2]), dim=-1).flatten(-2)
    _metric(
        "M-RoPE application",
        apply_glm_mrope(sample, (cos, sin)),
        sample * cos_interleaved + rotated * sin_interleaved,
        1e-6,
    )
    for one_axis, three_axes in zip(
        rotary(positions[0]), rotary(positions[0].expand(3, -1))
    ):
        torch.testing.assert_close(one_axis, three_axes, atol=0, rtol=0)


def test_region_damp_math():
    torch.manual_seed(892)
    hidden, update, residual = (torch.randn(5, 16) for _ in range(3))
    gate = torch.nn.Linear(16, 1)
    state = GlmLoopRegionState()
    first = _enter_region(hidden, None, state, gate)
    expected_beta = torch.sigmoid(gate(torch.nn.functional.rms_norm(hidden, (16,))))
    _metric("damp beta", state.beta, expected_beta, 1e-6)
    expected = hidden + expected_beta * (update + residual - hidden)
    first.detach().zero_()
    _metric(
        "damp blend",
        _enter_region(update, residual, state, None),
        expected,
        1e-6,
    )


@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
def test_dual_bank_math(dtype, atol):
    md = SimpleNamespace(
        req_id_per_token=torch.tensor([0, 0, 1, 1, 1]),
        query_start_loc=torch.tensor([0, 2, 5]),
        seq_lens=torch.tensor([5, 3]),
    )
    positions = sequence_positions(md, 5)
    assert positions.tolist() == [3, 4, 0, 1, 2]
    indices, lengths = build_window_indices(positions, -torch.arange(4))
    assert indices.tolist()[2:] == [[0, -1, -1, -1], [1, 0, -1, -1], [2, 1, 0, -1]]
    assert lengths.tolist() == [4, 4, 1, 2, 3]
    torch.manual_seed(3728)
    q = (torch.randn(5, 3, 10) * 0.5).to(dtype)
    kv_a = (torch.randn(5, 10) * 0.5).to(dtype)
    kv_b = (torch.randn(5, 10) * 0.5).to(dtype)
    prefix = torch.tensor([[-1, -1], [3, 0], [0, -1], [0, 1], [2, 0]])
    count_a = (prefix >= 0).sum(-1)
    outputs = [
        _attend_torch(q, kv_a, prefix, count_a, 0.25, 6),
        _attend_torch(q, kv_b, indices, lengths, 0.25, 6),
    ]
    actual = merge_banks(*outputs[0], *outputs[1])
    expected = []
    for row, (length_a, length_b) in enumerate(zip(count_a, lengths)):
        keys = torch.cat(
            (kv_a[prefix[row, :length_a]], kv_b[indices[row, :length_b]])
        ).float()
        values = keys[:, :6]
        expected.append(
            torch.softmax((q[row].float() @ keys.T) * 0.25, dim=-1) @ values
        )
    _metric(f"dual bank {dtype}", actual, torch.stack(expected), atol)


def _build_tiny_glm_loop_config() -> dict:
    from vllm_iluvatar.models.glm_loop.config import (
        GlmLoopTextConfig,
        GlmLoopVisionConfig,
    )

    text = GlmLoopTextConfig(
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        vocab_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=16,
        kv_lora_rank=12,
        qk_rope_head_dim=8,
        qk_nope_head_dim=4,
        v_head_dim=4,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        index_n_heads=2,
        index_head_dim=16,
        index_topk=3,
        indexer_types=["full", "full", "shared", "full"],
        loop_prelude_layers=1,
        loop_layers=2,
        loop_cycles=2,
        loop_coda_layers=1,
        loop_swa_window=2,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [1, 2, 1],
        },
        max_position_embeddings=128,
        pad_token_id=0,
    )
    vision = GlmLoopVisionConfig(
        depth=2,
        hidden_size=32,
        num_heads=4,
        intermediate_size=48,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=32,
        projection_intermediate_size=48,
        image_size=8,
    )
    cfg = GlmLoopConfig(
        text_config=text,
        vision_config=vision,
        image_token_id=50,
        video_token_id=51,
        image_start_token_id=52,
        image_end_token_id=53,
        video_start_token_id=54,
        video_end_token_id=55,
        vocab_size=64,
    )
    data = cfg.to_dict()
    data["architectures"] = ["GlmLoopForConditionalGeneration"]
    return data


@pytest.fixture(scope="module")
def _tiny_distributed_env(tmp_path_factory, registration):
    tmp_path = tmp_path_factory.mktemp("glm_loop_dist")
    runtime = VllmConfig()
    with set_current_vllm_config(runtime):
        dist.init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            backend="gloo",
            distributed_init_method=f"file://{tmp_path / 'distributed'}",
        )
        dist.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        try:
            yield
        finally:
            dist.destroy_model_parallel()
            dist.destroy_distributed_environment()


@pytest.fixture
def tiny_engine_config(tmp_path, registration, _tiny_distributed_env):
    config = _build_tiny_glm_loop_config()
    (tmp_path / "config.json").write_text(json.dumps(config))
    model = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=128,
        enforce_eager=True,
    )
    runtime = VllmConfig()
    runtime.model_config = model
    runtime.cache_config.block_size = 64
    draft = SpeculativeConfig.hf_config_override(model.hf_config)
    runtime.speculative_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_text_config=draft, max_model_len=128)
    )
    with set_current_vllm_config(runtime), set_forward_context(None, runtime):
        yield runtime


@pytest.mark.parametrize(
    "converted_gates,dtype",
    [
        (False, torch.float32),
        (True, torch.float32),
        (False, torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_multimodal_and_draft(hf_reference, tiny_engine_config, converted_gates, dtype):
    ref = hf_reference
    runtime = tiny_engine_config
    bf16 = dtype == torch.bfloat16
    suffix = "_bf16" if bf16 else ""
    atol = 1e-2 if bf16 else 1e-4
    if bf16:
        runtime.model_config.hf_text_config.index_topk = ref["ids"].numel()
        runtime.speculative_config.draft_model_config.hf_text_config.index_topk = ref[
            "ids"
        ].numel()
    with set_default_torch_dtype(dtype):
        target = GlmLoopForConditionalGeneration(vllm_config=runtime)
    target.configure_mm_token_handling(64, [50, 51])
    weights = ref["weights"]
    if converted_gates:
        weights = {
            name.replace(
                "model.language_model.loop_damp_gates.", "loop_region_gate_1_"
            ): value
            for name, value in weights.items()
        }
    loaded = target.load_weights(weights.items())
    assert {name for name, _ in target.named_parameters()} <= loaded
    process_weights_after_loading(target, runtime.model_config, torch.device("cpu"))
    layers = target.language_model.model.layers
    assert layers[1].mlp is layers[3].mlp
    assert layers[1].self_attn.kv_b_proj is layers[3].self_attn.kv_b_proj
    assert not hasattr(layers[1].self_attn.kv_b_proj, "weight")
    assert layers[1].self_attn.attn is not layers[3].self_attn.attn

    vision = target.get_multimodal_embeddings(
        pixel_values=ref["pixel_values"], image_grid_thw=ref["grid"]
    )
    _metric(f"vision {dtype}", torch.cat(vision), ref[f"vision_embeds{suffix}"], atol)
    embeds = target.embed_input_ids(
        ref["ids"], vision, is_multimodal=(ref["ids"] == 50)
    )
    hidden = target(None, ref["positions"], inputs_embeds=embeds)
    _metric(
        f"multimodal {dtype} target logits",
        target.compute_logits(hidden),
        ref[f"target_logits{suffix}"],
        atol,
    )

    with set_default_torch_dtype(dtype):
        draft = GlmLoopMTPModel(vllm_config=runtime, prefix="draft")
    draft_source = dict(ref["draft_weights"])
    draft_source["model.language_model.embed_tokens.weight"] = ref["weights"][
        "model.language_model.embed_tokens.weight"
    ]
    draft_source["lm_head.weight"] = ref["weights"]["lm_head.weight"]
    assert {name for name, _ in draft.named_parameters()} <= draft.load_weights(
        draft_source.items()
    )
    process_weights_after_loading(draft, runtime.model_config, torch.device("cpu"))
    draft_hidden, _ = draft(ref["draft_ids"], ref["positions"], hidden)
    _metric(
        f"multimodal {dtype} draft logits",
        draft.compute_logits(draft_hidden),
        ref[f"draft_logits{suffix}"],
        atol,
    )


@requires_corex30
@pytest.mark.parametrize("heads", [8, 16, 32, 64])
@torch.inference_mode()
def test_native_dual_bank(heads):
    torch.manual_seed(811)
    q = (torch.randn(3, heads, 576) * 0.5).bfloat16().cuda()
    a = (torch.randn(16, 576) * 0.5).bfloat16().cuda()
    b = (torch.randn(8, 576) * 0.5).bfloat16().cuda()
    indices_a = torch.tensor([[-1, -1], [4, -1], [7, 1]], dtype=torch.int32).cuda()
    indices_b = torch.tensor([[1, -1], [2, 1], [4, 2]], dtype=torch.int32).cuda()
    counts_a = (indices_a >= 0).sum(-1).int()
    counts_b = (indices_b >= 0).sum(-1).int()
    padded = _pad_query_heads(q)
    out_a, lse_a = _attend_ixattn(
        padded, a, indices_a, counts_a, 1 / 16, return_lse=True
    )
    out_b, lse_b = _attend_ixattn(
        padded, b, indices_b, counts_b, 1 / 16, return_lse=True
    )
    output = merge_banks(out_a, lse_a, out_b, lse_b)
    ref_a = _attend_torch(
        q.cpu(), a.cpu(), indices_a.cpu(), counts_a.cpu(), 1 / 16, 512
    )
    ref_b = _attend_torch(
        q.cpu(), b.cpu(), indices_b.cpu(), counts_b.cpu(), 1 / 16, 512
    )
    actual = output[:, :heads].cpu()
    expected = merge_banks(*ref_a, *ref_b)
    _metric("native dual bank", actual, expected, 0.016)
    rel_l2 = (
        actual.float() - expected.float()
    ).norm() / expected.float().norm().clamp_min(1e-12)
    assert rel_l2.item() < 5e-3, f"native dual bank rel_l2={rel_l2.item():.6f}"


@requires_corex30
@pytest.mark.parametrize("heads", [4, 8, 16, 32, 64])
@torch.inference_mode()
def test_native_fused_dual_bank_bf16(heads):
    assert _ixattn_extra_pool_supported()
    torch.manual_seed(812)
    q = (torch.randn(5, heads, 576) * 0.5).bfloat16().cuda()
    a = (torch.randn(64, 576) * 0.5).bfloat16().cuda()
    b = (torch.randn(32, 576) * 0.5).bfloat16().cuda()
    # Row 0: empty A, non-empty B; Row 1: non-empty A, empty B;
    # Row 2: both empty; Row 3-4: both non-empty (non-64-aligned topk).
    indices_a = torch.tensor(
        [[-1, -1], [4, -1], [-1, -1], [7, 1], [15, 3]], dtype=torch.int32
    ).cuda()
    indices_b = torch.tensor(
        [[1, -1], [-1, -1], [-1, -1], [4, 2], [9, 6]], dtype=torch.int32
    ).cuda()
    counts_a = (indices_a >= 0).sum(-1).int()
    counts_b = (indices_b >= 0).sum(-1).int()
    padded = _pad_query_heads(q)
    assert _can_use_fused_dual_ixattn(padded, a, b, 1 / 16)

    fused = _attend_ixattn_dual(
        padded, a, indices_a, counts_a, b, indices_b, counts_b, 1 / 16
    )
    actual = fused[:, :heads].cpu()

    ref_a = _attend_torch(
        q.cpu(), a.cpu(), indices_a.cpu(), counts_a.cpu(), 1 / 16, 512
    )
    ref_b = _attend_torch(
        q.cpu(), b.cpu(), indices_b.cpu(), counts_b.cpu(), 1 / 16, 512
    )
    expected = merge_banks(*ref_a, *ref_b)
    assert torch.isfinite(actual).all()
    assert (actual[2] == 0).all()
    _metric("fused dual bank bf16", actual, expected, 0.016)
    rel_l2 = (
        actual.float() - expected.float()
    ).norm() / expected.float().norm().clamp_min(1e-12)
    assert rel_l2.item() < 5e-3, f"fused dual bank bf16 rel_l2={rel_l2.item():.6f}"


@requires_corex30
@pytest.mark.parametrize("heads", [4, 16, 32, 64])
@pytest.mark.parametrize("scale_ratio", [1.0, 2.75, 0.35])
@torch.inference_mode()
def test_native_fused_dual_bank_fp8(heads, scale_ratio):
    assert _ixattn_extra_pool_supported()
    torch.manual_seed(813 + heads + int(scale_ratio * 100))
    s_q, s_a, s_b, topk_a, topk_b = 6, 512, 192, 256, 128

    q_c = torch.randn(s_q, heads, 512) / (512**0.5)
    q_r = torch.randn(s_q, heads, 64).bfloat16()
    h_pad = _pad_query_heads(q_c).shape[1]
    q_c_pad = torch.nn.functional.pad(q_c, (0, 0, 0, h_pad - heads))
    q_r_pad = torch.nn.functional.pad(q_r, (0, 0, 0, h_pad - heads))
    q_scale = (q_c_pad.abs().amax(-1).clamp(min=1e-6) / 448.0).float().contiguous()
    q_fp8 = (q_c_pad / q_scale[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    q_packed = torch.cat(
        [q_fp8.view(torch.uint8), q_r_pad.view(torch.uint8)], dim=-1
    ).cuda()

    kv_a_c = torch.randn(s_a, 512)
    kv_a_r = torch.randn(s_a, 64).bfloat16()
    kv_b_c = torch.randn(s_b, 512) * scale_ratio
    kv_b_r = torch.randn(s_b, 64).bfloat16()
    max_base = max(kv_a_c.abs().max().item(), kv_b_c.abs().max().item() / scale_ratio)
    kv_scale_a = torch.tensor([max_base / 448.0], dtype=torch.float32)
    kv_scale_b = kv_scale_a * scale_ratio
    kv_a_fp8 = (kv_a_c / kv_scale_a).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    kv_b_fp8 = (kv_b_c / kv_scale_b).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    kv_a_packed = torch.cat(
        [kv_a_fp8.view(torch.uint8), kv_a_r.view(torch.uint8)], dim=-1
    ).cuda()
    kv_b_packed = torch.cat(
        [kv_b_fp8.view(torch.uint8), kv_b_r.view(torch.uint8)], dim=-1
    ).cuda()

    indices_a = torch.randint(0, s_a, (s_q, topk_a), dtype=torch.int32).cuda()
    indices_b = torch.randint(0, s_b, (s_q, topk_b), dtype=torch.int32).cuda()
    counts_a = torch.tensor([0, topk_a, 0, 17, topk_a, 64], dtype=torch.int32).cuda()
    counts_b = torch.tensor([64, 0, 0, topk_b, topk_b, 33], dtype=torch.int32).cuda()

    qs_cuda = q_scale.cuda()
    ksa_cuda = kv_scale_a.cuda()
    ksb_cuda = kv_scale_b.cuda()
    assert _can_use_fused_dual_ixattn(
        q_packed,
        kv_a_packed,
        kv_b_packed,
        1 / 16,
        q_scale=qs_cuda,
        kv_scale_a=ksa_cuda,
        kv_scale_b=ksb_cuda,
    )

    fused = _attend_ixattn_dual(
        q_packed,
        kv_a_packed,
        indices_a,
        counts_a,
        kv_b_packed,
        indices_b,
        counts_b,
        1 / 16,
        q_scale=qs_cuda,
        kv_scale_a=ksa_cuda,
        kv_scale_b=ksb_cuda,
    )
    actual = fused[:, :heads].cpu()

    q_ref = torch.cat(
        [(q_fp8[:, :heads].float() * q_scale[:, :heads, None]), q_r.float()], dim=-1
    )
    kv_a_ref = torch.cat([kv_a_fp8.float() * kv_scale_a, kv_a_r.float()], dim=-1)
    kv_b_ref = torch.cat([kv_b_fp8.float() * kv_scale_b, kv_b_r.float()], dim=-1)
    ref_a = _attend_torch(q_ref, kv_a_ref, indices_a.cpu(), counts_a.cpu(), 1 / 16, 512)
    ref_b = _attend_torch(q_ref, kv_b_ref, indices_b.cpu(), counts_b.cpu(), 1 / 16, 512)
    expected = merge_banks(*ref_a, *ref_b).bfloat16()
    assert torch.isfinite(actual).all()
    assert (actual[2] == 0).all()
    cos = torch.nn.functional.cosine_similarity(
        actual.float().reshape(-1), expected.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.999, f"fused dual bank fp8 cos={cos:.6f}"
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.12, atol=0.12)


def test_later_cycle_fused_dual_bank_routing(monkeypatch):
    from vllm_iluvatar.models.glm_loop import attention

    runtime = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=2),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    config = SimpleNamespace(
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        loop_kv_cache_swa=True,
        loop_swa_window=2,
    )
    buffer = torch.tensor([[0, 2, -1]], dtype=torch.int32)
    source = attention.GlmLoopSparseMLA(runtime, config, "source_route", buffer)
    window = attention.GlmLoopLaterCycleSparseMLA(
        runtime, config, "window_route", source
    )
    width = source.head_size
    source.bind_kv_cache(torch.zeros(3, 2, width))
    window.bind_kv_cache(torch.zeros(3, 2, width))
    md = SimpleNamespace(
        block_size=2,
        num_actual_tokens=1,
        req_id_per_token=torch.zeros(1, dtype=torch.int32),
        block_table=torch.tensor([[0, 2]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([3]),
    )
    monkeypatch.setattr(
        window,
        "_insert_and_pack_local",
        lambda q_nope, q_pe, raw_c, pe, md_, step_, **kw: (None, None, q_pe),
    )

    def paged_indices(
        req_ids, table, logical, *, BLOCK_SIZE, BLOCK_STRIDE_ROWS, **kwargs
    ):
        pages = table[req_ids[:, None], logical.clamp_min(0) // BLOCK_SIZE]
        indices = pages * BLOCK_STRIDE_ROWS + logical % BLOCK_SIZE
        return indices.masked_fill(logical < 0, -1), (logical >= 0).sum(-1)

    fused_calls = []
    single_calls = []
    monkeypatch.setattr(
        attention, "triton_convert_req_index_to_global_index", paged_indices
    )
    monkeypatch.setattr(
        attention,
        "_attend_ixattn_dual",
        lambda q, kv_a, idx_a, len_a, kv_b, idx_b, len_b, scale, **kw: (
            fused_calls.append((tuple(idx_a.shape), tuple(idx_b.shape))),
            q.new_zeros((*q.shape[:2], config.kv_lora_rank)),
        )[1],
    )
    monkeypatch.setattr(
        attention,
        "_attend_ixattn",
        lambda *a, **kw: (
            single_calls.append(1),
            (
                a[0].new_zeros((*a[0].shape[:2], config.kv_lora_rank)),
                a[0].new_zeros((a[0].size(1), a[0].size(0))),
            ),
        )[1],
    )

    q_nope = torch.zeros(1, 16, config.kv_lora_rank)
    q_pe = torch.zeros(1, 16, config.qk_rope_head_dim)

    # 1) When fused dual-pool ixattn is eligible -> single fused call, zero single-pool calls.
    monkeypatch.setattr(attention, "_can_use_fused_dual_ixattn", lambda *a, **kw: True)
    window._forward_cuda(
        q_nope,
        q_pe,
        None,
        None,
        md,
        {"source_route": md},
        attention.GlmLoopAttentionStep(None),
    )
    assert len(fused_calls) == 1
    assert len(single_calls) == 0

    # 2) When disabled (or CPU / older ixattn) -> cleanly falls back to 2 single-pool calls + merge_banks.
    monkeypatch.setattr(attention, "_can_use_fused_dual_ixattn", lambda *a, **kw: False)
    window._forward_cuda(
        q_nope,
        q_pe,
        None,
        None,
        md,
        {"source_route": md},
        attention.GlmLoopAttentionStep(None),
    )
    assert len(fused_calls) == 1
    assert len(single_calls) == 2


def test_expert_only_nn_quantization(registration, monkeypatch):
    from torch.nn import Linear
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import (
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )

    from tests.model_executor.layers.quantization.test_ilu_w4a8_nn import (
        _select_static_nn,
        _static_nn_checkpoint_config,
    )
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8 import nn_moe
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        IluQuantConfig,
    )

    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore30")
    monkeypatch.setattr(nn_moe.registry, "available_backends", lambda op: ["ixmm"])
    payload = _static_nn_checkpoint_config()
    for path in (
        "language_model.model.layers.26.mlp.experts",
        "model.layers.78.mlp.experts",
    ):
        method = _select_static_nn(prefix=path, source=payload)
        assert isinstance(method, nn_moe.IluW4A8NNMoEMethod)
    quant = IluQuantConfig.from_config(payload)
    with set_current_vllm_config(VllmConfig()):
        probe = MagicMock(spec=ReplicatedLinear)
        assert not isinstance(probe, RoutedExperts)
        for suffix in (
            "self_attn.fused_qkv_a_proj",
            "self_attn.q_b_proj",
            "self_attn.kv_b_proj",
            "self_attn.o_proj",
            "self_attn.indexer.wq_b",
            "self_attn.indexer.wk",
            "self_attn.indexer.weights_proj",
            "mlp.gate_up_proj",
            "mlp.down_proj",
            "mlp.shared_experts.gate_up_proj",
            "mlp.shared_experts.down_proj",
            "eh_proj",
            "shared_head.head",
        ):
            method = quant.get_quant_method(probe, f"model.layers.78.{suffix}")
            assert method is None or isinstance(method, UnquantizedLinearMethod)
        for prefix in ("model.loop_damp_gates.0", "visual.blocks.0.mlp.gate_up_proj"):
            assert quant.get_quant_method(Linear(32, 32), prefix) is None


@torch.inference_mode()
def test_vision_bf16(hf_reference, tiny_engine_config):
    from vllm_iluvatar.models.glm_loop.multimodal import GlmLoopVisionTransformer

    ref = hf_reference
    config = tiny_engine_config.model_config.hf_config.vision_config
    vision = GlmLoopVisionTransformer(config).bfloat16()
    prefix = "model.visual."
    weights = (
        (name.removeprefix(prefix), tensor)
        for name, tensor in ref["weights"].items()
        if name.startswith(prefix)
    )
    assert {name for name, _ in vision.named_parameters()} <= vision.load_weights(
        weights
    )
    actual = vision(ref["pixel_values"], ref["grid"])
    assert actual.dtype == torch.bfloat16
    _metric("vision BF16", actual, ref["vision_embeds_bf16"], 1e-2)


@pytest.mark.parametrize("pp", [1, 2])
def test_mrv2_pcp_validation(registration, synthetic_checkpoint, pp):
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

    model = ModelConfig(
        model=str(synthetic_checkpoint), skip_tokenizer_init=True, enforce_eager=True
    )
    cfg = SimpleNamespace(
        model_config=model,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2,
            pipeline_parallel_size=pp,
            decode_context_parallel_size=1,
        ),
        lora_config=None,
        speculative_config=None,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
    )
    assert model.use_mla
    PCPManager.validate_config(cfg, supports_mm_inputs=True)


def test_partitioned_mrope():
    from vllm_iluvatar.models.glm_loop.model_state import GlmLoopModelState

    state = object.__new__(GlmLoopModelState)
    state.use_pcp = True
    absolute = torch.arange(12)
    values = torch.stack((absolute, absolute + 10, absolute + 20))
    output = torch.empty((3, 5), dtype=torch.long)
    state.rope_state = SimpleNamespace(
        num_dims=3,
        max_model_len=12,
        prefill_positions=SimpleNamespace(gpu=values),
        prefill_delta=SimpleNamespace(gpu=torch.tensor([2])),
        get_positions=lambda length: output[:, :length],
    )
    batch = SimpleNamespace(
        num_reqs=2,
        num_tokens_after_padding=5,
        query_start_loc=torch.tensor([0, 2, 4]),
        idx_mapping=torch.tensor([0, 0]),
        positions=torch.tensor([1, 2, 6, 7, 0]),
    )
    requests = SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.tensor([7])))
    state.prepare_inputs(batch, requests)
    expected = torch.cat(
        (values[:, [1, 2, 6]], torch.full((3, 1), 9), torch.zeros(3, 1)), 1
    )
    torch.testing.assert_close(output, expected.long(), rtol=0, atol=0)


def test_multimodal_sparse_metadata_builder(tiny_engine_config, monkeypatch):
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from vllm_iluvatar.v1.attention.backends.mla import ilu_flashmla_sparse

    runtime = tiny_engine_config
    runtime.speculative_config = None
    # The production builder stages IDs in pinned host memory.
    torch_proxy = MagicMock(wraps=torch)
    torch_proxy.int32 = torch.int32
    torch_proxy.zeros.side_effect = lambda *a, pin_memory=False, **kw: torch.zeros(
        *a, **kw
    )
    monkeypatch.setattr(ilu_flashmla_sparse, "torch", torch_proxy)

    model_config = runtime.model_config
    assert model_config.architecture == "GlmLoopForConditionalGeneration"
    assert not hasattr(model_config.hf_config, "index_topk")
    spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=model_config.get_head_size(),
        dtype=torch.bfloat16,
    )
    builder = ilu_flashmla_sparse.IluFlashMLASparseMetadataBuilder(
        spec,
        ["language_model.model.layers.0.self_attn.attn"],
        runtime,
        torch.device("cpu"),
    )
    assert builder.topk_tokens == model_config.hf_text_config.index_topk
    assert builder.topk_tokens_tensor.eq(builder.topk_tokens).all()
    assert not builder.is_deepseek_v4


@torch.inference_mode()
def test_fp8_indexer_prefill_after_workspace_lock(tiny_engine_config, monkeypatch):
    import ixformer.inference.functions as ops
    from vllm.v1.worker import workspace

    from vllm_iluvatar.model_executor.layers import sparse_attn_indexer as sparse
    from vllm_iluvatar.models.glm_loop.attention import (
        GlmLoopAttentionStep,
        GlmLoopIndexer,
    )
    from vllm_iluvatar.v1.attention.backends.mla import ilu_indexer as backend

    runtime = tiny_engine_config
    rows, context = 2048, 65536
    runtime.model_config.max_model_len = 131072
    runtime.scheduler_config.max_num_batched_tokens = rows
    cfg = runtime.model_config.hf_text_config
    cfg.index_head_dim, cfg.qk_rope_head_dim = 128, 64
    cfg.index_topk = 2048
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "fp8")
    buffer = torch.empty(rows, cfg.index_topk, dtype=torch.int32)
    indexer = GlmLoopIndexer(runtime, cfg, buffer, "indexer")
    assert indexer.use_fp8_indexer

    # Keep the FP8 control flow and shared indexer, replacing device kernels on CPU.
    monkeypatch.setattr(ops, "linear", torch.nn.functional.linear)
    monkeypatch.setattr(
        ops, "fused_indexer_q_rope_quant", lambda q, p, c, w, *a: (q, w)
    )
    monkeypatch.setattr(ops, "hy4_indexer_k_norm_rope_fp8_insert", MagicMock())
    monkeypatch.setattr(
        torch.ops.vllm, "ilu_sparse_attn_indexer", sparse.ilu_sparse_attn_indexer
    )
    score = MagicMock()
    monkeypatch.setattr(sparse, "_indexer_logits_and_topk", score)
    manager = workspace.WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(workspace, "_manager", manager)
    manager.get_simultaneous(((128 * 1024**2,), torch.uint8))

    hidden = torch.zeros(rows, cfg.hidden_size)
    qr = torch.zeros(rows, cfg.q_lora_rank)
    slots = torch.arange(context - rows, context)
    step = GlmLoopAttentionStep(None, cos_sin=torch.zeros(rows, 64), token_pos=slots)
    # GLM Loop returns before the shared op during metadata-free profiling.
    indexer._forward_cuda_fp8(hidden, qr, step)
    score.assert_not_called()
    manager.lock()

    cache = indexer.k_cache
    cache.bind_kv_cache(torch.empty(context // 64, 1, 64, 132, dtype=torch.uint8))
    lengths = (slots + 1).int()
    chunk = backend.IluDeepseekV32IndexerPrefillChunkMetadata(
        block_table=torch.arange(context // 64, dtype=torch.int32)[None, :],
        cu_seqlen_ks=torch.zeros_like(lengths),
        cu_seqlen_ke=lengths,
        valid_lens=lengths,
        cu_seq_lens=torch.tensor([0, context], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, rows], dtype=torch.int32),
        token_to_seq=torch.empty(0, dtype=torch.int32),
        total_seq_lens=context,
        token_start=0,
        token_end=rows,
        num_reqs=1,
        max_context_len=context,
        max_q_len=rows,
        max_kv_len=context,
    )
    md = backend.IluDeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([context], dtype=torch.int32),
        max_seq_len=context,
        slot_mapping=slots,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        num_prefill_tokens=rows,
        prefill=backend.IluDeepseekV32IndexerPrefillMetadata([chunk]),
    )
    with set_forward_context({cache.prefix: md}, runtime):
        indexer._forward_cuda_fp8(hidden, qr, step)
    score.assert_called_once()
    assert score.call_args.kwargs["is_prefill"]
    # A shared BF16 output would need 256 MiB in the locked 128 MiB slot.
    assert score.call_args.kwargs.get("logits") is None
    assert score.call_args.kwargs["prefill_workspace"] is None


@torch.inference_mode()
def test_indexer_cuda_dispatch_weights_are_bf16(tiny_engine_config, monkeypatch):
    from vllm_iluvatar.models.glm_loop.attention import GlmLoopIndexer

    class CudaBranchTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    runtime = tiny_engine_config
    cfg = runtime.model_config.hf_text_config
    buffer = torch.full((2, cfg.index_topk), -1, dtype=torch.int32)
    with set_default_torch_dtype(torch.bfloat16):
        indexer = GlmLoopIndexer(runtime, cfg, buffer, "indexer")
    projection = indexer.weights_proj.weight
    projection.fill_(0.125)
    hidden = torch.ones(2, cfg.hidden_size, dtype=torch.bfloat16).as_subclass(
        CudaBranchTensor
    )
    qr = torch.ones(2, cfg.q_lora_rank, dtype=torch.bfloat16)
    rotary = GlmLoopRotaryEmbedding(cfg, 2)
    call = MagicMock()
    monkeypatch.setattr(indexer.indexer_op, "forward", call)

    indexer(hidden, qr, rotary(torch.arange(2)))
    call.assert_called_once()
    _, q, _, weights = call.call_args.args
    assert weights.dtype == q.dtype == torch.bfloat16
    assert weights.is_contiguous()
    expected = (
        torch.nn.functional.linear(
            hidden.as_subclass(torch.Tensor).float(),
            projection.float(),
        )
        * cfg.index_n_heads**-0.5
        * cfg.index_head_dim**-0.5
    )
    torch.testing.assert_close(weights.as_subclass(torch.Tensor), expected.bfloat16())


def test_strided_kv_remapping_uses_each_bank_stride(tiny_engine_config, monkeypatch):
    from vllm_iluvatar.models.glm_loop import attention

    runtime = tiny_engine_config
    config = runtime.model_config.hf_text_config
    config.loop_kv_cache_swa = True
    buffer = torch.tensor([[0, 2, -1]], dtype=torch.int32)
    source = attention.GlmLoopSparseMLA(runtime, config, "source", buffer)
    window = attention.GlmLoopLaterCycleSparseMLA(runtime, config, "window", source)
    width = source.head_size
    source.bind_kv_cache(torch.arange(3 * 3 * 2 * width).view(3, 3, 2, width)[:, 0])
    window.bind_kv_cache(torch.arange(3 * 2 * 2 * width).view(3, 2, 2, width)[:, 0])
    md = SimpleNamespace(
        block_size=2,
        num_actual_tokens=1,
        req_id_per_token=torch.zeros(1, dtype=torch.int32),
        block_table=torch.tensor([[0, 2]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([3]),
    )
    monkeypatch.setattr(
        window,
        "_insert_and_pack_local",
        lambda q_nope, q_pe, raw_c, pe, md_, step_, **kw: (None, None, q_pe),
    )

    def paged_indices(
        req_ids, table, logical, *, BLOCK_SIZE, BLOCK_STRIDE_ROWS, **kwargs
    ):
        pages = table[req_ids[:, None], logical.clamp_min(0) // BLOCK_SIZE]
        indices = pages * BLOCK_STRIDE_ROWS + logical % BLOCK_SIZE
        return indices.masked_fill(logical < 0, -1), (logical >= 0).sum(-1)

    calls = []

    def attend(
        q,
        rows,
        ids,
        lengths,
        scale,
        *,
        return_lse,
        q_scale=None,
        kv_scale=None,
        **_kwargs,
    ):
        calls.append(rows[ids[0, : lengths[0]], 0].tolist())
        return q.new_zeros((*q.shape[:2], config.kv_lora_rank)), q.new_zeros(
            (q.size(1), q.size(0))
        )

    monkeypatch.setattr(
        attention, "triton_convert_req_index_to_global_index", paged_indices
    )
    monkeypatch.setattr(attention, "_attend_ixattn", attend)
    step = attention.GlmLoopAttentionStep(None)
    q_nope = torch.zeros(1, 16, config.kv_lora_rank)
    q_pe = torch.zeros(1, 16, config.qk_rope_head_dim)
    window._forward_cuda(q_nope, q_pe, None, None, md, {"source": md}, step)
    assert calls == [[0, 12 * width], [8 * width, width]]
    assert set(step.indices[id(buffer)]) == {(id(md), 6, 1, 0)}
    assert set(step.window_indices) == {(id(md), 4)}


@torch.inference_mode()
def test_nn_expert_checkpoint_loads_target_and_mtp(tiny_engine_config, monkeypatch):
    from vllm.model_executor.models.interfaces import is_mixture_of_experts

    from tests.model_executor.layers.quantization.test_ilu_w4a8_nn import (
        _static_nn_checkpoint_config,
    )
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8 import nn_moe
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        IluQuantConfig,
    )

    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore30")
    monkeypatch.setattr(nn_moe.registry, "available_backends", lambda op: ["ixmm"])
    runtime = tiny_engine_config
    draft_config = runtime.speculative_config.draft_model_config.hf_text_config
    for config in (runtime.model_config.hf_text_config, draft_config):
        config.hidden_size = config.moe_intermediate_size = 256
    draft_config.loop_coda_layers += 78 - draft_config.num_hidden_layers
    draft_config.num_hidden_layers = 78
    runtime.quant_config = IluQuantConfig.from_config(_static_nn_checkpoint_config())
    with set_default_torch_dtype(torch.bfloat16):
        target = GlmLoopForConditionalGeneration(vllm_config=runtime)
        draft = GlmLoopMTPModel(vllm_config=runtime, prefix="draft")

    text = target.language_model
    for model, count in ((text, 3), (target, 3), (draft, 1)):
        assert is_mixture_of_experts(model)
        assert model.num_moe_layers == len(set(model.moe_layers)) == count
        assert model.num_expert_groups == model.num_shared_experts == 1
        assert model.num_logical_experts == model.num_routed_experts == 4
        assert model.num_physical_experts == model.num_local_physical_experts == 4
        assert model.num_redundant_experts == 0
        for runner in model.moe_layers:
            assert isinstance(
                runner.routed_experts.quant_method, nn_moe.IluW4A8NNMoEMethod
            )
            assert runner.moe_config.skip_final_all_reduce is False

    assert target.moe_layers is text.moe_layers
    assert text.model.layers[0].mlp.down_proj.reduce_results
    assert not text.model.layers[1].mlp.shared_experts.down_proj.reduce_results
    assert text.model.layers[3].mlp is text.model.layers[1].mlp

    target_layer = text.model.layers[1]
    assert draft.physical_layers == 78
    draft_layer = draft.model.layers["78"]
    for model, layer, physical in (
        (target, target_layer, 1),
        (draft, draft_layer, draft.physical_layers),
    ):
        experts = layer.mlp.experts.routed_experts
        topk = layer.self_attn.attn.topk_indices
        assert topk.device == layer.self_attn.q_b_proj.weight.device
        assert topk.eq(-1).all()

        prefix = f"model.language_model.layers.{physical}.mlp.experts.2"
        weights = {}
        for i, proj in enumerate(("gate_proj", "up_proj", "down_proj"), start=1):
            weights[f"{prefix}.{proj}.weight"] = torch.full(
                (256, 128), i, dtype=torch.int8
            )
            weights[f"{prefix}.{proj}.weight_scale"] = torch.full((1, 256), i / 8)
        loaded = model.load_weights(weights.items())
        assert len(loaded) == 4
        for field, dims, expected in (
            ("w13_weight", (256, 256), (1, 2)),
            ("w13_weight_scale", (1, 512), (1 / 8, 2 / 8)),
            ("w2_weight", (256, 128), (3,)),
            ("w2_weight_scale", (1, 256), (3 / 8,)),
        ):
            param = getattr(experts, field)[2]
            assert param.shape == dims
            for tensor, value in zip(param.chunk(len(expected), dim=-1), expected):
                assert tensor.eq(value).all()


def test_block_fp8_dense_and_online_w4a8_nn_experts(
    registration, tiny_engine_config, monkeypatch
):
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.fp8_moe import (
        IluFp8MoEMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp8.linear import (
        IluFp8LinearMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common import (
        block_fp8_loader,
    )
    from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import (
        IluFp8Config,
    )

    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore30")

    def _fake_fp8_converter(
        weight,
        scale,
        target,
        target_scale,
        *,
        block_shape,
        weight_format,
        backend,
        quant_method="legacy",
    ):
        pass

    monkeypatch.setattr(
        block_fp8_loader, "_native_converter", lambda name: _fake_fp8_converter
    )
    runtime = tiny_engine_config
    draft_config = runtime.speculative_config.draft_model_config.hf_text_config
    for config in (runtime.model_config.hf_text_config, draft_config):
        config.hidden_size = 256
        config.intermediate_size = 256
        config.moe_intermediate_size = 256
        config.q_lora_rank = 128
        config.kv_lora_rank = 128
        config.qk_nope_head_dim = 64
        config.qk_rope_head_dim = 64
        config.v_head_dim = 64
        config.num_attention_heads = 4
        config.index_n_heads = 2
        config.index_head_dim = 128
    # Coda physical layer 3 lives at logical slot 5 (2 prelude/cycle + 2 loop*2 + 1 coda).
    draft_config.loop_coda_layers += 78 - draft_config.num_hidden_layers
    draft_config.num_hidden_layers = 78

    mixed_qc = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": [
            "lm_head",
            "model.language_model.embed_tokens",
            "model.language_model.layers.0.self_attn.indexer.weights_proj",
            "model.language_model.layers.1.self_attn.indexer.weights_proj",
            "model.language_model.layers.3.self_attn.indexer.weights_proj",
            "model.language_model.layers.78.self_attn.indexer.weights_proj",
            "model.language_model.layers.78.eh_proj",
            "visual",
        ],
    }
    runtime.additional_config = {
        **(runtime.additional_config or {}),
        "ilu_compute": {
            "schema_version": 1,
            "moe": {"mode": "ixmm_w4a8_nn", "quant_method": "mse"},
        },
    }
    runtime.quant_config = IluFp8Config.from_config(mixed_qc)
    with set_current_vllm_config(runtime), set_default_torch_dtype(torch.bfloat16):
        target = GlmLoopForConditionalGeneration(vllm_config=runtime)
        draft = GlmLoopMTPModel(vllm_config=runtime, prefix="draft")

    text = target.language_model
    # Layer 0 (dense prelude)
    l0 = text.model.layers[0]
    assert isinstance(l0.self_attn.fused_qkv_a_proj.quant_method, IluFp8LinearMethod)
    assert isinstance(l0.self_attn.q_b_proj.quant_method, IluFp8LinearMethod)
    assert isinstance(l0.self_attn.kv_b_proj.quant_method, IluFp8LinearMethod)
    assert isinstance(l0.self_attn.o_proj.quant_method, IluFp8LinearMethod)
    assert isinstance(l0.self_attn.indexer.wq_b.quant_method, IluFp8LinearMethod)
    assert isinstance(l0.self_attn.indexer.wk.quant_method, IluFp8LinearMethod)
    assert isinstance(
        l0.self_attn.indexer.weights_proj.quant_method, UnquantizedLinearMethod
    )
    assert isinstance(l0.mlp.gate_up_proj.quant_method, IluFp8LinearMethod)
    assert isinstance(l0.mlp.down_proj.quant_method, IluFp8LinearMethod)

    # Layer 1 (MoE Cycle 0) & Layer 5 (Coda physical 3)
    l1 = text.model.layers[1]
    assert isinstance(l1.mlp.experts.routed_experts.quant_method, IluFp8MoEMethod)
    assert l1.mlp.experts.routed_experts.quant_method.selection.name == "ixmm_w4a8"
    assert l1.mlp.experts.routed_experts.quant_method.quant_method == "mse"
    assert isinstance(
        l1.mlp.shared_experts.gate_up_proj.quant_method, IluFp8LinearMethod
    )
    assert isinstance(l1.mlp.shared_experts.down_proj.quant_method, IluFp8LinearMethod)
    l_coda = text.model.layers[5]
    if l_coda.self_attn.indexer is not None:
        assert isinstance(
            l_coda.self_attn.indexer.weights_proj.quant_method, UnquantizedLinearMethod
        )

    # MTP layer 78
    draft_l = draft.model.layers["78"]
    assert isinstance(draft_l.eh_proj.quant_method, UnquantizedLinearMethod)
    assert isinstance(
        draft_l.self_attn.fused_qkv_a_proj.quant_method, IluFp8LinearMethod
    )
    assert isinstance(
        draft_l.self_attn.indexer.weights_proj.quant_method, UnquantizedLinearMethod
    )
    assert isinstance(draft_l.mlp.experts.routed_experts.quant_method, IluFp8MoEMethod)
    assert draft_l.mlp.experts.routed_experts.quant_method.selection.name == "ixmm_w4a8"
    assert draft_l.mlp.experts.routed_experts.quant_method.quant_method == "mse"

    # Verify loading fused_qkv_a_proj block-FP8 weights + weight_scale_inv + kv_b_proj absorb
    fp8_weights = {
        "model.language_model.layers.0.self_attn.q_a_proj.weight": torch.zeros(
            (128, 256), dtype=torch.float8_e4m3fn
        ),
        "model.language_model.layers.0.self_attn.q_a_proj.weight_scale_inv": torch.full(
            (1, 2), 0.25, dtype=torch.float32
        ),
        "model.language_model.layers.0.self_attn.kv_a_proj_with_mqa.weight": torch.zeros(
            (192, 256), dtype=torch.float8_e4m3fn
        ),
        "model.language_model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale_inv": torch.full(
            (2, 2), 0.5, dtype=torch.float32
        ),
        "model.language_model.layers.0.self_attn.kv_b_proj.weight": torch.ones(
            (512, 128), dtype=torch.float8_e4m3fn
        ),
        "model.language_model.layers.0.self_attn.kv_b_proj.weight_scale_inv": torch.full(
            (4, 1), 0.125, dtype=torch.float32
        ),
    }
    loaded = target.load_weights(fp8_weights.items())
    assert "language_model.model.layers.0.self_attn.fused_qkv_a_proj.weight" in loaded
    assert (
        "language_model.model.layers.0.self_attn.fused_qkv_a_proj.weight_scale_inv"
        in loaded
    )
    assert l0.self_attn.fused_qkv_a_proj.weight_scale_inv.shape == (3, 2)
    assert torch.allclose(
        l0.self_attn.fused_qkv_a_proj.weight_scale_inv[0], torch.full((2,), 0.25)
    )
    assert torch.allclose(
        l0.self_attn.fused_qkv_a_proj.weight_scale_inv[1:], torch.full((2, 2), 0.5)
    )
    l0.self_attn.prepare_absorbed_weights()
    assert hasattr(l0.self_attn.kv_b_proj, "W_UK_T")
    assert not hasattr(l0.self_attn.kv_b_proj, "weight")
    assert not hasattr(l0.self_attn.kv_b_proj, "weight_scale_inv")


@torch.inference_mode()
def test_ivcore11_int8_kv_b_proj_prepare_absorbed_weights():
    """Verify ivcore11 w8a8_int8 transposed [K, N] kv_b_proj dequantization."""
    from vllm_iluvatar.models.glm_loop.attention import GlmLoopAttention

    torch.manual_seed(1111)
    heads, nope, value, kv_rank = 4, 192, 256, 512
    n_out = heads * (nope + value)
    w_nk_int8 = torch.randint(-120, 121, (n_out, kv_rank), dtype=torch.int8)
    scale = torch.rand(n_out, dtype=torch.float32) * 0.02 + 1e-4
    expected_bf16 = (w_nk_int8.float() * scale.unsqueeze(-1)).to(torch.bfloat16)
    exp_k, exp_v = expected_bf16.view(heads, nope + value, kv_rank).split(
        (nope, value), dim=1
    )

    proj = torch.nn.Module()
    proj.weight = torch.nn.Parameter(w_nk_int8.t().contiguous(), requires_grad=False)
    proj.register_buffer("weight_scale", scale.clone())

    stub = SimpleNamespace(
        indexer=None,
        kv_b_proj=proj,
        heads=heads,
        nope=nope,
        value=value,
        kv_rank=kv_rank,
        prepare_indexer_weights=lambda: None,
    )
    GlmLoopAttention.prepare_absorbed_weights(stub)
    assert not hasattr(proj, "weight")
    assert not hasattr(proj, "weight_scale")
    assert proj.W_UK_T.dtype == torch.bfloat16
    assert proj.W_UV.dtype == torch.bfloat16
    assert torch.equal(proj.W_UK_T, exp_k.contiguous())
    assert torch.equal(proj.W_UV, exp_v.transpose(1, 2).contiguous())


def test_int8_prefill_compact_deduplicates_shared_prefix():
    from vllm_iluvatar.models.glm_loop.attention import (
        GlmLoopAttentionStep,
        _get_int8_prefill_compact,
    )

    # 4 concurrent requests sharing 60 prefix blocks + 4 unique suffix blocks each
    # (total 256 logical blocks -> 76 unique physical blocks).
    shared = torch.arange(10, 70, dtype=torch.int32)
    bt = torch.zeros((4, 68), dtype=torch.int32)
    for r in range(4):
        bt[r, :60] = shared
        bt[r, 60:64] = torch.arange(100 + r * 4, 104 + r * 4, dtype=torch.int32)
    md = SimpleNamespace(
        block_size=64,
        block_table=bt,
        seq_lens=torch.full((4,), 64 * 64, dtype=torch.int32),
    )

    res = _get_int8_prefill_compact(md, torch.device("cpu"), skip_zero_blocks=False)
    total_blks, unique_ids, compact_bt = res
    assert total_blks == 76
    assert unique_ids.numel() == 76
    for r in range(4):
        reconstructed = unique_ids[compact_bt[r, :64].long()]
        assert torch.equal(reconstructed, bt[r, :64])

    # Cached reuse returns the exact same tuple without recomputing.
    assert _get_int8_prefill_compact(md, torch.device("cpu")) is res

    # SWA skip_zero_blocks=True skips block 0 and deduplicates non-zero blocks.
    bt_swa = torch.zeros((2, 16), dtype=torch.int32)
    bt_swa[0, 10:14] = torch.tensor([5, 6, 7, 8], dtype=torch.int32)
    bt_swa[1, 10:14] = torch.tensor([5, 6, 9, 10], dtype=torch.int32)
    md_swa = SimpleNamespace(
        block_size=64,
        block_table=bt_swa,
        seq_lens=torch.full((2,), 14 * 64, dtype=torch.int32),
    )
    n_swa, ids_swa, cbt_swa = _get_int8_prefill_compact(
        md_swa, torch.device("cpu"), skip_zero_blocks=True
    )
    assert n_swa == 6
    assert torch.equal(ids_swa[cbt_swa[0, 10:14].long()], bt_swa[0, 10:14])
    assert torch.equal(ids_swa[cbt_swa[1, 10:14].long()], bt_swa[1, 10:14])

    step = GlmLoopAttentionStep(rope=None)
    assert isinstance(step.int8_prefill_indices, dict)
    assert isinstance(step.int8_dual_prefill_indices, dict)


@requires_cuda
def test_int8_prefill_indices_step_cache_cuda(cuda_device):
    from vllm_iluvatar.models.glm_loop.attention import (
        GlmLoopAttentionStep,
        _get_int8_prefill_compact,
        _get_int8_prefill_indices,
    )

    bs = 64
    bt = torch.tensor(
        [[10, 11, 12], [10, 11, 15]], dtype=torch.int32, device=cuda_device
    )
    md = SimpleNamespace(
        block_size=bs,
        block_table=bt,
        seq_lens=torch.tensor([192, 192], dtype=torch.int32, device=cuda_device),
        req_id_per_token=torch.tensor(
            [0, 0, 1, 1], dtype=torch.int32, device=cuda_device
        ),
    )
    n_blks, unique_ids, compact_bt = _get_int8_prefill_compact(md, cuda_device)
    assert n_blks == 4  # blocks {10, 11, 12, 15} deduplicated from 6 -> 4

    topk_buf = torch.tensor(
        [
            [0, 64, 128, 191, -1, -1, -1, -1],
            [1, 65, 129, 190, 2, 66, 130, 189],
            [0, 64, 128, 191, -1, -1, -1, -1],
            [3, 67, 131, 188, 4, 68, 132, 187],
        ],
        dtype=torch.int32,
        device=cuda_device,
    )
    step = GlmLoopAttentionStep(rope=None)
    idx1, len1, full1 = _get_int8_prefill_indices(
        md, compact_bt, topk_buf, 4, bs, step, need_all_full=False
    )
    assert full1 is None
    assert len1.tolist() == [4, 8, 4, 8]
    # Verify physical block correspondence for req 0 & req 1
    assert unique_ids[idx1[0, :4] // bs].tolist() == [10, 11, 12, 12]
    assert unique_ids[idx1[2, :4] // bs].tolist() == [10, 11, 15, 15]

    # Second call with same topk_buf reuses cached tensors and lazily populates all_full
    idx2, len2, full2 = _get_int8_prefill_indices(
        md, compact_bt, topk_buf, 4, bs, step, need_all_full=True
    )
    assert idx2 is idx1
    assert len2 is len1
    assert full2 is False


@requires_cuda
def test_int8_prefill_fused_direct_read_matches_fallback_cuda(cuda_device):
    import ixformer.inference.functions as ixf_ops

    from vllm_iluvatar.models.glm_loop.attention import (
        _GLM_DSA_INT8_ROW_BYTES,
        _INT8_PREFILL_BF16_SCRATCH,
        GlmLoopAttentionStep,
        _get_int8_prefill_compact,
        _get_int8_prefill_indices,
        flat_kv_row_view,
    )

    if not hasattr(ixf_ops, "sparse_flash_attn_int8_kv"):
        pytest.skip("sparse_flash_attn_int8_kv not available in ixformer")

    torch.manual_seed(123)
    bs = 64
    num_blocks = 8
    tokens = 64
    h_q = 32
    topk = 128
    sm_scale = 1.0 / (576**0.5)

    # Pack random BF16 KV into [num_blocks, bs, 624] uint8 group-64 INT8 cache
    kv_bf16_raw = torch.randn(
        num_blocks * bs, 576, dtype=torch.bfloat16, device=cuda_device
    )
    kv_f = kv_bf16_raw.float().view(num_blocks * bs, 9, 64)
    scales = (kv_f.abs().amax(dim=-1).clamp(min=1e-12) / 127.0).float()
    q_i8 = torch.clamp(torch.round(kv_f / scales.unsqueeze(-1)), -127, 127).to(
        torch.int8
    )
    kv_cache = torch.zeros(
        (num_blocks, bs, _GLM_DSA_INT8_ROW_BYTES), dtype=torch.uint8, device=cuda_device
    )
    kv_flat = kv_cache.view(num_blocks * bs, _GLM_DSA_INT8_ROW_BYTES)
    kv_flat[:, :576] = q_i8.view(num_blocks * bs, 576).view(torch.uint8)
    kv_flat[:, 576:612] = scales.view(torch.uint8)

    # Non-contiguous physical block table
    bt = torch.tensor([[5, 2, 7, 1, 4, 0]], dtype=torch.int32, device=cuda_device)
    md = SimpleNamespace(
        block_size=bs,
        block_table=bt,
        seq_lens=torch.tensor([6 * bs], dtype=torch.int32, device=cuda_device),
        req_id_per_token=torch.zeros(tokens, dtype=torch.int32, device=cuda_device),
    )
    raw_idx = torch.randint(
        0, 6 * bs, (tokens, topk), dtype=torch.int32, device=cuda_device
    )
    raw_idx[0, 48:] = -1  # partial valid prefix
    q_in = torch.randn(tokens, h_q, 576, dtype=torch.bfloat16, device=cuda_device)

    # Direct-read fused path via flat_kv_row_view (zero BF16 scratch allocation)
    _INT8_PREFILL_BF16_SCRATCH.clear()
    kv_rows, stride = flat_kv_row_view(kv_cache, bs)
    from vllm_iluvatar.models.glm_loop.attention import _global_indices

    phys_idx, phys_lens = _global_indices(md, raw_idx, stride)
    out_fused = ixf_ops.sparse_flash_attn_int8_kv(
        q_in,
        kv_rows.unsqueeze(1),
        phys_idx.unsqueeze(1),
        sm_scale,
        topk_length=phys_lens,
    )
    assert cuda_device not in _INT8_PREFILL_BF16_SCRATCH

    # Fallback dequant + BF16 sparse_flash_attn path
    step = GlmLoopAttentionStep(rope=None)
    total_blks, block_ids, compact_bt = _get_int8_prefill_compact(md, cuda_device)
    kv_deq = ixf_ops.glm_dsa_dequant_paged_int8(kv_cache, block_ids).view(
        total_blks * bs, 1, 576
    )
    c_idx, c_lens, _ = _get_int8_prefill_indices(
        md, compact_bt, raw_idx, tokens, bs, step, need_all_full=False
    )
    out_fallback = ixf_ops.sparse_flash_attn(
        q_in,
        kv_deq,
        c_idx.unsqueeze(1),
        sm_scale,
        v_head_dim=512,
        topk_length=c_lens,
    )
    assert (out_fused.float() - out_fallback.float()).abs().max().item() < 0.05

    # Cycle-1 dual-bank fused direct-read with partial Bank-A prefix (all_full_a=False)
    kv_cache_b = kv_cache.flip(0).contiguous()
    kv_b, stride_b = flat_kv_row_view(kv_cache_b, bs)
    raw_idx_b = torch.randint(
        0, 6 * bs, (tokens, 64), dtype=torch.int32, device=cuda_device
    )
    phys_idx_b, phys_lens_b = _global_indices(md, raw_idx_b, stride_b)
    out_dual = ixf_ops.sparse_flash_attn_int8_kv(
        q_in,
        kv_rows.unsqueeze(1),
        phys_idx.unsqueeze(1),
        sm_scale,
        topk_length=phys_lens,
        extra_kv=kv_b.unsqueeze(1),
        extra_indices=phys_idx_b.unsqueeze(1),
        extra_topk_length=phys_lens_b,
    )
    out_dual_ref = ixf_ops.ref_sparse_flash_attn_int8_kv(
        q_in,
        kv_rows.unsqueeze(1),
        phys_idx.unsqueeze(1),
        sm_scale,
        topk_length=phys_lens,
        extra_kv=kv_b.unsqueeze(1),
        extra_indices=phys_idx_b.unsqueeze(1),
        extra_topk_length=phys_lens_b,
    )
    assert (out_dual.float() - out_dual_ref.float()).abs().max().item() < 0.05


def test_mxfp8_modules_to_not_convert_weight_scale_inv_and_kv_b_absorb(
    registration, tiny_engine_config, monkeypatch
):
    """Open-source GLM-5.4 MXFP8 uses ``modules_to_not_convert`` and UE8M0
    ``weight_scale_inv`` tensors across direct, packed, routed-expert, and MTP
    projections while vLLM's MXFP8 contracts register ``weight_scale``."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.model_loader.utils import configure_quant_config

    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.quantization.backends.mxfp8.linear import (
        IluMxFp8ToW8A8Int8LinearMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.mxfp8.moe import (
        IluMxFp8MoEMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common import (
        block_fp8_loader,
        paired_moe_loader,
    )
    from vllm_iluvatar.model_executor.layers.quantization.configs.mxfp8 import (
        IluMxFp8Config,
    )

    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")

    def _fake_mxfp8_converter(
        weight,
        scale,
        target,
        target_scale,
        *,
        block_shape,
        weight_format,
        backend,
        quant_method="legacy",
    ):
        assert block_shape == (1, 32)
        target_scale.fill_(1.0)

    monkeypatch.setattr(
        block_fp8_loader, "_native_converter", lambda name: _fake_mxfp8_converter
    )
    runtime = tiny_engine_config
    draft_config = runtime.speculative_config.draft_model_config.hf_text_config
    for config in (runtime.model_config.hf_text_config, draft_config):
        config.hidden_size = 256
        config.intermediate_size = 256
        config.moe_intermediate_size = 256
        config.q_lora_rank = 128
        config.kv_lora_rank = 128
        config.qk_nope_head_dim = 64
        config.qk_rope_head_dim = 64
        config.v_head_dim = 64
        config.num_attention_heads = 4
        config.index_n_heads = 2
        config.index_head_dim = 128
    draft_config.loop_coda_layers += 78 - draft_config.num_hidden_layers
    draft_config.num_hidden_layers = 78

    mxfp8_qc = {
        "quant_method": "mxfp8",
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "scale_fmt": "ue8m0",
        "weight_block_size": [1, 32],
        "modules_to_not_convert": [
            "lm_head",
            "model.language_model.embed_tokens",
            "model.language_model.layers.0.self_attn.indexer.weights_proj",
            "model.language_model.layers.1.self_attn.indexer.weights_proj",
            "model.language_model.layers.1.mlp.gate",
            "model.language_model.layers.3.self_attn.indexer.weights_proj",
            "model.language_model.layers.78.self_attn.indexer.weights_proj",
            "model.language_model.layers.78.mlp.gate",
            "model.language_model.layers.78.eh_proj",
            "visual",
        ],
    }
    runtime.quant_config = IluMxFp8Config.from_config(mxfp8_qc)
    configure_quant_config(runtime.quant_config, GlmLoopForConditionalGeneration)
    with set_current_vllm_config(runtime), set_default_torch_dtype(torch.bfloat16):
        target = GlmLoopForConditionalGeneration(vllm_config=runtime)
        draft = GlmLoopMTPModel(vllm_config=runtime, prefix="draft")

    text = target.language_model
    l0 = text.model.layers[0]
    assert isinstance(
        l0.self_attn.fused_qkv_a_proj.quant_method, IluMxFp8ToW8A8Int8LinearMethod
    )
    assert isinstance(
        l0.self_attn.kv_b_proj.quant_method, IluMxFp8ToW8A8Int8LinearMethod
    )
    assert isinstance(
        l0.self_attn.indexer.wk.quant_method, IluMxFp8ToW8A8Int8LinearMethod
    )
    assert isinstance(
        l0.self_attn.indexer.weights_proj.quant_method, UnquantizedLinearMethod
    )
    assert isinstance(l0.mlp.gate_up_proj.quant_method, IluMxFp8ToW8A8Int8LinearMethod)

    l1 = text.model.layers[1]
    assert isinstance(l1.mlp.experts.routed_experts.quant_method, IluMxFp8MoEMethod)
    assert isinstance(
        l1.mlp.shared_experts.gate_up_proj.quant_method, IluMxFp8ToW8A8Int8LinearMethod
    )

    draft_l = draft.model.layers["78"]
    assert isinstance(draft_l.eh_proj.quant_method, UnquantizedLinearMethod)
    assert isinstance(
        draft_l.self_attn.kv_b_proj.quant_method, IluMxFp8ToW8A8Int8LinearMethod
    )
    assert isinstance(
        draft_l.self_attn.indexer.weights_proj.quant_method, UnquantizedLinearMethod
    )
    assert isinstance(
        draft_l.mlp.experts.routed_experts.quant_method, IluMxFp8MoEMethod
    )

    expert_loader = l1.mlp.experts.routed_experts.quant_method._checkpoint_loader
    expert_loader.bind_upload_buffer(
        paired_moe_loader.ExpertUploadBuffer(
            expert_loader.staging_bytes,
            l1.mlp.experts.routed_experts.w13_weight.device,
            conversion_capacity=expert_loader.conversion_bytes,
        )
    )

    # Load packed, direct, and routed-expert MXFP8 ``weight_scale_inv`` tensors
    # into target parameters registered as ``weight_scale``.
    kv_b_scale = torch.full((512, 4), 0x7F, dtype=torch.uint8)
    kv_b_scale[256:, :] = 0x80  # UE8M0: 0x7F -> 1.0, 0x80 -> 2.0
    mxfp8_weights = {
        "model.language_model.layers.0.self_attn.q_a_proj.weight": torch.zeros(
            (128, 256), dtype=torch.float8_e4m3fn
        ),
        "model.language_model.layers.0.self_attn.q_a_proj.weight_scale_inv": torch.full(
            (128, 8), 0x7F, dtype=torch.uint8
        ),
        "model.language_model.layers.0.self_attn.kv_a_proj_with_mqa.weight": torch.zeros(
            (192, 256), dtype=torch.float8_e4m3fn
        ),
        "model.language_model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale_inv": torch.full(
            (192, 8), 0x80, dtype=torch.uint8
        ),
        "model.language_model.layers.0.self_attn.kv_b_proj.weight": torch.ones(
            (512, 128), dtype=torch.float8_e4m3fn
        ),
        "model.language_model.layers.0.self_attn.kv_b_proj.weight_scale_inv": kv_b_scale,
        "model.language_model.layers.1.mlp.experts.0.gate_proj.weight": torch.zeros(
            (256, 256), dtype=torch.float8_e4m3fn
        ),
        "model.language_model.layers.1.mlp.experts.0.gate_proj.weight_scale_inv": torch.full(
            (256, 8), 0x7F, dtype=torch.uint8
        ),
        "model.language_model.layers.1.mlp.experts.0.up_proj.weight": torch.zeros(
            (256, 256), dtype=torch.float8_e4m3fn
        ),
        "model.language_model.layers.1.mlp.experts.0.up_proj.weight_scale_inv": torch.full(
            (256, 8), 0x7F, dtype=torch.uint8
        ),
        "model.language_model.layers.1.mlp.experts.0.down_proj.weight": torch.zeros(
            (256, 256), dtype=torch.float8_e4m3fn
        ),
        "model.language_model.layers.1.mlp.experts.0.down_proj.weight_scale_inv": torch.full(
            (256, 8), 0x7F, dtype=torch.uint8
        ),
    }
    loaded = target.load_weights(mxfp8_weights.items())
    assert "language_model.model.layers.0.self_attn.fused_qkv_a_proj.weight" in loaded
    assert (
        "language_model.model.layers.0.self_attn.fused_qkv_a_proj.weight_scale"
        in loaded
    )
    assert "language_model.model.layers.0.self_attn.kv_b_proj.weight_scale" in loaded
    assert (
        "language_model.model.layers.1.mlp.experts.routed_experts.w13_weight_scale"
        in loaded
    )
    assert (
        "language_model.model.layers.1.mlp.experts.routed_experts.w2_weight_scale"
        in loaded
    )
    assert l0.self_attn.fused_qkv_a_proj.weight_scale.shape == (320, 8)
    assert l0.self_attn.fused_qkv_a_proj.weight_scale[:128].eq(0x7F).all()
    assert l0.self_attn.fused_qkv_a_proj.weight_scale[128:].eq(0x80).all()

    # Verify MTP draft layer loads BF16 eh_proj + MXFP8 kv_b_proj.weight_scale_inv.
    draft_loaded = draft.load_weights(
        [
            (
                "model.language_model.layers.78.eh_proj.weight",
                torch.ones((256, 512), dtype=torch.bfloat16),
            ),
            (
                "model.language_model.layers.78.self_attn.kv_b_proj.weight",
                torch.ones((512, 128), dtype=torch.float8_e4m3fn),
            ),
            (
                "model.language_model.layers.78.self_attn.kv_b_proj.weight_scale_inv",
                kv_b_scale,
            ),
        ]
    )
    assert "model.layers.78.eh_proj.weight" in draft_loaded
    assert "model.layers.78.self_attn.kv_b_proj.weight_scale" in draft_loaded

    # Verify 2D uint8 UE8M0 [1, 32] kv_b_proj absorption decodes exponents
    # (0x7F -> 1.0, 0x80 -> 2.0) rather than casting bytes to 127.0 / 128.0.
    l0.self_attn.prepare_absorbed_weights()
    assert hasattr(l0.self_attn.kv_b_proj, "W_UK_T")
    assert not hasattr(l0.self_attn.kv_b_proj, "weight_scale")
    assert torch.equal(
        l0.self_attn.kv_b_proj.W_UK_T[:2],
        torch.ones((2, 64, 128), dtype=torch.bfloat16),
    )
    assert torch.equal(
        l0.self_attn.kv_b_proj.W_UK_T[2:],
        torch.full((2, 64, 128), 2.0, dtype=torch.bfloat16),
    )


def test_glm_loop_attention_prequant_caps_requires_consuming_kernel(monkeypatch):
    """``GlmLoopAttention._check_prequant_caps`` must verify kernel consumption,
    not raw ``float8_e4m3fn`` weight dtype (e.g. ``--linear-backend emulation``)."""
    from vllm_iluvatar.model_executor.kernels.linear.mxfp8.ilu_mxfp8_linear import (
        IluMxfp8LinearKernel,
    )
    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm import (
        ilu_fp8_block_scaled_mm as mm,
    )
    from vllm_iluvatar.models.glm_loop import attention as glm_attn

    monkeypatch.setattr(glm_attn, "is_ivcore30", lambda: True)
    monkeypatch.setattr(mm.ilu_envs, "VLLM_ILU_FP8_BLOCK_SCALED_NATIVE", False)

    def _make_fp8_proj(kernel_obj):
        proj = torch.nn.Module()
        proj.weight = torch.nn.Parameter(
            torch.ones((64, 64), dtype=torch.float8_e4m3fn), requires_grad=False
        )
        proj.weight_scale = torch.nn.Parameter(
            torch.ones(64, dtype=torch.float32), requires_grad=False
        )
        proj.quant_method = SimpleNamespace(kernel=kernel_obj)
        return proj

    mxfp8_kernel = object.__new__(IluMxfp8LinearKernel)
    attn = object.__new__(glm_attn.GlmLoopAttention)
    torch.nn.Module.__init__(attn)
    attn._fp8_qa_prequant_ok = None
    attn._fp8_h_prequant_ok = None
    attn._int8_qa_prequant_ok = None
    attn.fused_qkv_a_proj = _make_fp8_proj(mxfp8_kernel)
    attn.q_b_proj = _make_fp8_proj(mxfp8_kernel)
    attn.indexer = SimpleNamespace(
        wq_b=_make_fp8_proj(mxfp8_kernel),
        wk=_make_fp8_proj(mxfp8_kernel),
    )

    attn._check_prequant_caps()
    assert attn._fp8_qa_prequant_ok is True
    assert attn._fp8_h_prequant_ok is True
    assert attn._int8_qa_prequant_ok is False

    # If indexer.wq_b uses a non-consuming kernel (e.g. emulation), placeholder
    # qr_key prequant must stay disabled so wq_b never receives un-normed qkv.
    attn._fp8_qa_prequant_ok = None
    attn.indexer.wq_b = _make_fp8_proj(object())
    attn._check_prequant_caps()
    assert attn._fp8_qa_prequant_ok is False
    assert attn._fp8_h_prequant_ok is True


@requires_cuda
def test_glm_loop_attention_piecewise_break_materializes_normed_qr(
    cuda_device, monkeypatch
):
    """Under PIECEWISE breakable capture with an active indexer, ``GlmLoopAttention``
    must pass real ``q_a_layernorm(qr_raw)`` into ``_indexer_and_attn_eager`` rather
    than an un-normed ``qr_key`` placeholder whose prequant entry is unregistered."""
    from vllm.config import CUDAGraphMode

    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
        clear_activation_prequant,
        lookup_activation_prequant,
    )
    from vllm_iluvatar.models.glm_loop import attention as glm_attn

    tokens, hidden_dim, q_rank, kv_rank, rope_dim = 4, 64, 64, 32, 16
    heads, nope, value = 2, 16, 16

    attn = object.__new__(glm_attn.GlmLoopAttention)
    torch.nn.Module.__init__(attn)
    attn.q_rank = q_rank
    attn.kv_rank = kv_rank
    attn.rope = rope_dim
    attn.heads = heads
    attn.nope = nope
    attn.value = value
    attn.skip_topk = False
    attn._fp8_qa_prequant_ok = True
    attn._fp8_h_prequant_ok = False
    attn._int8_qa_prequant_ok = False
    with set_current_vllm_config(VllmConfig()):
        attn.q_a_layernorm = glm_attn.GlmLoopRMSNorm(q_rank, eps=1e-6).to(
            device=cuda_device, dtype=torch.bfloat16
        )
        attn.kv_a_layernorm = glm_attn.GlmLoopRMSNorm(kv_rank, eps=1e-6).to(
            device=cuda_device, dtype=torch.bfloat16
        )

    qkv_const = torch.full(
        (tokens, q_rank + kv_rank + rope_dim),
        3.0,
        device=cuda_device,
        dtype=torch.bfloat16,
    )
    # RMSNorm(all 3.0, weight=1.0) == all 1.0, clearly distinct from raw 3.0.
    expected_normed = attn.q_a_layernorm(qkv_const[:, :q_rank])
    assert torch.allclose(
        expected_normed, torch.ones_like(expected_normed), atol=1e-2, rtol=1e-2
    )

    class _FnLinear(torch.nn.Module):
        return_bias = True

        def __init__(self, fn):
            super().__init__()
            self._fn = fn

        def forward(self, x):
            return self._fn(x)

    attn.fused_qkv_a_proj = _FnLinear(lambda x: (qkv_const.clone(), None))
    seen_qb = []

    def _fake_qb(x):
        hit = lookup_activation_prequant(x)
        seen_qb.append((x.detach().clone(), hit is not None))
        return (
            torch.zeros(
                (tokens, heads * (nope + rope_dim)),
                device=cuda_device,
                dtype=torch.bfloat16,
            ),
            None,
        )

    attn.q_b_proj = _FnLinear(_fake_qb)
    attn._k_up_proj = lambda q_nope: torch.zeros(
        (tokens, heads, kv_rank), device=cuda_device, dtype=torch.bfloat16
    )
    attn._v_up_proj = lambda latent: torch.zeros(
        (tokens, heads, value), device=cuda_device, dtype=torch.bfloat16
    )
    attn.o_proj = _FnLinear(
        lambda x: (
            torch.zeros((tokens, hidden_dim), device=cuda_device, dtype=torch.bfloat16),
            None,
        )
    )
    attn.attn = lambda *args, **kwargs: torch.zeros(
        (tokens, heads, kv_rank), device=cuda_device, dtype=torch.bfloat16
    )

    seen_eager_qr = []
    seen_inline_indexer = []

    class _FakeIndexer:
        topk_indices = torch.zeros((tokens, 4), dtype=torch.int32, device=cuda_device)

        def __call__(self, h, qr, st):
            seen_inline_indexer.append(
                (qr.detach().clone(), lookup_activation_prequant(qr) is not None)
            )

    attn.indexer = _FakeIndexer()

    def _fake_eager_break(
        hidden, qr_in, q_nope, c_raw, pe, q_pe, cos_sin, cos_sin_fp32, token_pos, latent
    ):
        seen_eager_qr.append(
            (qr_in.detach().clone(), lookup_activation_prequant(qr_in) is not None)
        )
        latent.zero_()

    attn._indexer_and_attn_eager = _fake_eager_break

    import ixformer.inference.functions as ixf_ops

    fused_quant_calls = []

    def _fake_fp8_quant(x, rms_weight=None, rms_eps=1e-6):
        fused_quant_calls.append(rms_weight is not None)
        return (
            torch.ones((tokens, q_rank), device=cuda_device, dtype=torch.float8_e4m3fn),
            torch.ones((tokens,), device=cuda_device, dtype=torch.float32),
        )

    monkeypatch.setattr(ixf_ops, "fp8_per_token_dynamic_scaled", _fake_fp8_quant)
    monkeypatch.setattr(
        glm_attn, "row_parallel_fp8_block_scaled_fp32", lambda *a, **kw: None
    )

    hidden = torch.ones((tokens, hidden_dim), device=cuda_device, dtype=torch.bfloat16)
    step = glm_attn.GlmLoopAttentionStep(
        None, cos_sin=None, cos_sin_fp32=None, token_pos=None
    )
    fake_cap = SimpleNamespace(_capturing=True, _ilu_loop_break_only=False)

    try:
        # 1) PIECEWISE capture with active indexer: must bypass qr_key placeholder
        # and deliver real q_a_layernorm(qr_raw) (~1.0, not raw 3.0) to eager break.
        monkeypatch.setattr(
            glm_attn.BreakableCUDAGraphCapture,
            "current",
            classmethod(lambda cls: fake_cap),
        )
        monkeypatch.setattr(
            glm_attn,
            "get_forward_context",
            lambda: SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE),
        )
        attn.forward(hidden, step)
        assert len(fused_quant_calls) == 0, (
            "must not use qr_key placeholder in PIECEWISE"
        )
        assert len(seen_eager_qr) == 1
        qr_passed, prequant_alive = seen_eager_qr[0]
        assert prequant_alive is False
        torch.testing.assert_close(qr_passed, expected_normed, atol=1e-2, rtol=1e-2)
        assert seen_qb[-1][1] is False
        torch.testing.assert_close(
            seen_qb[-1][0], expected_normed, atol=1e-2, rtol=1e-2
        )

        # 2) FULL capture: indexer runs inline before unregister, so fused qr_key
        # prequant remains active for both q_b_proj and indexer.
        monkeypatch.setattr(
            glm_attn,
            "get_forward_context",
            lambda: SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL),
        )
        attn.forward(hidden, step)
        assert len(fused_quant_calls) == 1 and fused_quant_calls[0] is True
        assert seen_qb[-1][1] is True
        assert len(seen_inline_indexer) == 1 and seen_inline_indexer[0][1] is True
    finally:
        clear_activation_prequant()


@requires_corex30
def test_glm_loop_attention_mxfp8_piecewise_cudagraph_capture_replay_matches_eager():
    """Real TG-V300 PIECEWISE BreakableCUDAGraphCapture + replay with MXFP8
    ``IluMxfp8LinearKernel`` must match eager on both ``wq_b`` outputs and Top-K."""
    repo_root = Path(__file__).resolve().parents[3]
    script = """
import torch
from types import SimpleNamespace
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    MXFP8_VALUE_DTYPE,
)
from vllm_iluvatar.model_executor.kernels.linear.mxfp8.ilu_mxfp8_linear import (
    IluMxfp8LinearKernel,
)
from vllm_iluvatar.models.glm_loop import attention as glm_attn

torch.manual_seed(0)
device = torch.device("cuda:0")
tokens = 8
hidden_dim = 256
q_rank = 1536
kv_rank = 128
rope_dim = 64
heads = 2
nope = 64
value = 64
idx_n = 256
topk_k = 4


def _make_mxfp8_linear(n: int, k: int, fill_val: float = 1.0):
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight",
        torch.nn.Parameter(
            torch.full((n, k), fill_val, dtype=torch.float32, device=device).to(
                MXFP8_VALUE_DTYPE
            ),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "weight_scale",
        torch.nn.Parameter(
            torch.full(
                (n, k // MXFP8_BLOCK_SIZE), 0x7F, dtype=MXFP8_SCALE_DTYPE, device=device
            ),
            requires_grad=False,
        ),
    )
    kernel = object.__new__(IluMxfp8LinearKernel)
    kernel.process_weights_after_loading(layer)
    layer.return_bias = True
    layer.quant_method = SimpleNamespace(
        kernel=kernel,
        apply=lambda lyr, x, bias=None: kernel.apply_weights(lyr, x, bias),
    )
    layer.forward = lambda x: (kernel.apply_weights(layer, x, None), None)
    return layer


attn = object.__new__(glm_attn.GlmLoopAttention)
torch.nn.Module.__init__(attn)
attn.q_rank = q_rank
attn.kv_rank = kv_rank
attn.rope = rope_dim
attn.heads = heads
attn.nope = nope
attn.value = value
attn.skip_topk = False
attn._fp8_qa_prequant_ok = None
attn._fp8_h_prequant_ok = None
attn._int8_qa_prequant_ok = None
with set_current_vllm_config(VllmConfig()):
    attn.q_a_layernorm = glm_attn.GlmLoopRMSNorm(q_rank, eps=1e-6).to(
        device=device, dtype=torch.bfloat16
    )
    attn.kv_a_layernorm = glm_attn.GlmLoopRMSNorm(kv_rank, eps=1e-6).to(
        device=device, dtype=torch.bfloat16
    )

# Linear fused_qkv_a_proj scales hidden into [q_rank + kv_rank + rope_dim] so
# changing static_hidden between capture and replay changes qr_raw deterministically.
w_qkv = torch.zeros(
    (q_rank + kv_rank + rope_dim, hidden_dim), device=device, dtype=torch.bfloat16
)
for i in range(q_rank):
    w_qkv[i, i % hidden_dim] = 3.0
class _FnLinear(torch.nn.Module):
    return_bias = True

    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def forward(self, x):
        return self._fn(x)


attn.fused_qkv_a_proj = _FnLinear(lambda x: (torch.matmul(x, w_qkv.t()), None))

attn.q_b_proj = _make_mxfp8_linear(heads * (nope + rope_dim), q_rank, fill_val=1.0)
wq_b = _make_mxfp8_linear(idx_n, q_rank, fill_val=1.0)
# Distinct per-channel scales give deterministic, sensitive Top-K ordering.
with torch.no_grad():
    channel_ramp = torch.linspace(0.5, 2.0, idx_n, device=device, dtype=torch.float32)
    wq_b.weight_scale.mul_(channel_ramp)

wk = _make_mxfp8_linear(128, hidden_dim, fill_val=1.0)
topk_buf = torch.full((tokens, topk_k), -1, dtype=torch.int32, device=device)
last_wq_b_out = torch.empty((tokens, idx_n), device=device, dtype=torch.bfloat16)


class _Indexer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.wq_b = wq_b
        self.wk = wk
        self.topk_indices = topk_buf

    def forward(self, hidden, qr_in, step):
        out, _ = self.wq_b(qr_in)
        last_wq_b_out.copy_(out)
        # Compute deterministic Top-K scores from wq_b output against fixed keys.
        scores = out.float() @ key_bank.t()
        topk_buf.copy_(scores.topk(topk_k, dim=-1).indices.to(torch.int32))


key_bank = torch.randn((16, idx_n), device=device, dtype=torch.float32)
attn.indexer = _Indexer()
attn._k_up_proj = lambda q_nope: torch.zeros(
    (tokens, heads, kv_rank), device=device, dtype=torch.bfloat16
)
attn._v_up_proj = lambda latent: torch.zeros(
    (tokens, heads, value), device=device, dtype=torch.bfloat16
)
attn.o_proj = _FnLinear(
    lambda x: (
        torch.zeros((tokens, hidden_dim), device=device, dtype=torch.bfloat16),
        None,
    )
)
attn.attn = lambda *args, **kwargs: torch.zeros(
    (tokens, heads, kv_rank), device=device, dtype=torch.bfloat16
)

# Ensure _check_prequant_caps enables FP8 prequant on TG-V300 MXFP8 linears.
attn._check_prequant_caps()
assert attn._fp8_qa_prequant_ok is True

# Patch get_forward_context to PIECEWISE for breakable capture.
glm_attn.get_forward_context = lambda: SimpleNamespace(
    cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE
)
import vllm.compilation.breakable_cudagraph as bcg

bcg.is_forward_context_available = lambda: True
bcg.get_forward_context = lambda: SimpleNamespace(
    cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE
)

step = glm_attn.GlmLoopAttentionStep(None, cos_sin=None, cos_sin_fp32=None, token_pos=None)

x_capture = torch.ones((tokens, hidden_dim), device=device, dtype=torch.bfloat16)
# Replay input with varied positive magnitudes (3x-9x before RMSNorm -> ~1.0 after).
x_replay = (
    torch.arange(1, hidden_dim + 1, device=device, dtype=torch.float32)
    .remainder(7)
    .add(1.0)
    .unsqueeze(0)
    .expand(tokens, hidden_dim)
    .to(torch.bfloat16)
    .contiguous()
)

# 1. Eager references (capture & replay inputs).
attn.forward(x_capture, step)
eager_cap_wqb = last_wq_b_out.clone()
eager_cap_topk = topk_buf.clone()

attn.forward(x_replay, step)
eager_rep_wqb = last_wq_b_out.clone()
eager_rep_topk = topk_buf.clone()

# 2. PIECEWISE BreakableCUDAGraphCapture + replay on real TG-V300 non-default stream.
static_hidden = x_capture.clone()
capture_stream = torch.cuda.Stream(device=device)
capture_stream.wait_stream(torch.cuda.current_stream(device=device))
with torch.cuda.stream(capture_stream):
    attn.forward(static_hidden, step)
torch.cuda.current_stream(device=device).wait_stream(capture_stream)
torch.cuda.synchronize()

cap = BreakableCUDAGraphCapture()
with torch.cuda.stream(capture_stream), cap:
    attn.forward(static_hidden, step)
torch.cuda.current_stream(device=device).wait_stream(capture_stream)
torch.cuda.synchronize()
assert cap._num_eager_breaks == 1, f"expected 1 eager break, got {cap._num_eager_breaks}"

# Replay #1 with capture input (capture only records segment 0 without executing it).
static_hidden.copy_(x_capture)
cap.replay()
torch.cuda.synchronize()
cap_wqb = last_wq_b_out.clone()
cap_topk = topk_buf.clone()
# Without the fix, cap_wqb is ~3x larger because wq_b quantizes raw un-normed qkv.
torch.testing.assert_close(cap_wqb, eager_cap_wqb, rtol=2e-2, atol=2.0)
assert torch.equal(cap_topk, eager_cap_topk)

# Replay with a brand-new input written into static_hidden.
static_hidden.copy_(x_replay)
cap.replay()
torch.cuda.synchronize()
rep_wqb = last_wq_b_out.clone()
rep_topk = topk_buf.clone()
torch.testing.assert_close(rep_wqb, eager_rep_wqb, rtol=2e-2, atol=2.0)
assert torch.equal(rep_topk, eager_rep_topk)
print("PIECEWISE_CAPTURE_REPLAY_OK", cap_wqb[0, 0].item(), eager_cap_wqb[0, 0].item(), rep_wqb[0, 0].item(), eager_rep_wqb[0, 0].item())
"""
    env = os.environ.copy()
    env["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, (
        "TG-V300 PIECEWISE capture/replay check failed.\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
