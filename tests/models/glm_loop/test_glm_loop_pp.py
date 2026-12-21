# SPDX-License-Identifier: Apache-2.0
"""Tests for GLM-5.4 Looped-PP partition planning, model sharding, and MTP PP."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import threading
import time
from types import SimpleNamespace

import pytest
import torch
import vllm.distributed as dist
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.models.interfaces import supports_pp
from vllm.model_executor.models.utils import PPMissingLayer

from vllm_iluvatar.models.glm_loop import (
    attention as glm_loop_attn_mod,
)
from vllm_iluvatar.models.glm_loop import (
    config as glm_loop_config_mod,
)
from vllm_iluvatar.models.glm_loop import (
    model as glm_loop_model_mod,
)
from vllm_iluvatar.models.glm_loop import (
    mtp as glm_loop_mtp_mod,
)
from vllm_iluvatar.models.glm_loop import (
    multimodal as glm_loop_mm_mod,
)
from vllm_iluvatar.models.glm_loop import (
    pp_plan as pp_plan_mod,
)
from vllm_iluvatar.models.glm_loop import (
    pp_transport as pp_transport_mod,
)
from vllm_iluvatar.models.glm_loop.config import (
    GlmLoopModelConfig,
    GlmLoopTextConfig,
)
from vllm_iluvatar.models.glm_loop.layout import GlmLoopLayout
from vllm_iluvatar.models.glm_loop.model import GlmLoopForCausalLM
from vllm_iluvatar.models.glm_loop.mtp import GlmLoopMTPLayer, GlmLoopMTPModel
from vllm_iluvatar.models.glm_loop.multimodal import GlmLoopForConditionalGeneration
from vllm_iluvatar.models.glm_loop.pp_plan import (
    GlmLoopModelMemoryModel,
    build_glm_loop_pp_plan,
    compute_glm_loop_pp_partition,
    expand_physical_range_to_virtual_spans,
    format_glm_loop_pp_split,
)
from vllm_iluvatar.models.glm_moe_dsa.attention import _resolve_glm_dsa_fp8_kv_scale
from vllm_iluvatar.models.glm_moe_dsa.mtp_prefix_cache import uses_glm_mtp


def _register_all_glm_loop() -> None:
    glm_loop_config_mod.register_model()
    glm_loop_model_mod.register_model()
    glm_loop_mm_mod.register_model()
    glm_loop_mtp_mod.register_model()


_GIB = 1024**3


def _glm54_indexer_types() -> list[str]:
    types = ["full", "full", "full", "shared", "shared", "shared"]
    for p in range(6, 78):
        types.append("full" if (p - 6) % 4 == 0 else "shared")
    return types


def _glm54_layout() -> GlmLoopLayout:
    return GlmLoopLayout(
        prelude_layers=26,
        loop_layers=28,
        coda_layers=24,
        cycles=2,
    )


def _glm54_fp8_memory_model(*, has_mtp: bool = False) -> GlmLoopModelMemoryModel:
    return GlmLoopModelMemoryModel.from_configs(
        GlmLoopTextConfig(
            num_hidden_layers=78,
            loop_prelude_layers=26,
            loop_layers=28,
            loop_coda_layers=24,
            loop_cycles=2,
        ),
        quant_config="fp8",
        has_mtp=has_mtp,
        language_model_only=True,
    )


def test_auto_partition_tiers_and_diagnostics(caplog):
    pp_plan_mod._LOGGED_PLAN_KEYS.clear()
    layout = _glm54_layout()
    idx_types = _glm54_indexer_types()
    fp8_mem = _glm54_fp8_memory_model()

    # All standard PP sizes divide aligned regions.
    for pp_size in (1, 2, 4, 8, 16):
        ranges = compute_glm_loop_pp_partition(
            layout,
            pp_size,
            indexer_types=idx_types,
            memory_model=fp8_mem,
            vram_bytes=80 * _GIB,
            gpu_memory_utilization=0.90,
            emit_diagnostics=False,
        )
        assert len(ranges) == pp_size
        assert ranges[0][0] == 0
        assert ranges[-1][1] == 78

    # >=80 GiB picks exact 4-stage shared-indexer alignment in Loop (0 crossings).
    with caplog.at_level(logging.INFO):
        ranges_80 = compute_glm_loop_pp_partition(
            layout,
            16,
            indexer_types=idx_types,
            memory_model=fp8_mem,
            vram_bytes=80 * _GIB,
            gpu_memory_utilization=0.90,
        )
    assert [e - s for s, e in ranges_80] == [8, 6, 6, 6] + [4] * 7 + [5, 5, 5, 5, 4]
    assert "[GlmLoopPPPlan]" in caplog.text
    assert "kv 不足" not in caplog.text.lower()
    assert "oom risk" not in caplog.text.lower()

    # 72 GiB (TG-V300) fits under 0.90 utilization = 64.8 GiB budget.
    caplog.clear()
    with caplog.at_level(logging.INFO):
        ranges_72 = compute_glm_loop_pp_partition(
            layout,
            16,
            indexer_types=idx_types,
            memory_model=fp8_mem,
            vram_bytes=72 * _GIB,
            gpu_memory_utilization=0.90,
        )
    assert all(e - s <= 6 for s, e in ranges_72)

    # 48 GiB cannot hold 705 GiB weights in 16 GPUs -> fail fast.
    with pytest.raises(ValueError, match="preflight memory check failed"):
        compute_glm_loop_pp_partition(
            layout,
            16,
            indexer_types=idx_types,
            memory_model=fp8_mem,
            vram_bytes=48 * _GIB,
            gpu_memory_utilization=0.90,
        )


def test_explicit_partition_validation_and_warnings(monkeypatch, caplog):
    pp_plan_mod._LOGGED_PLAN_KEYS.clear()
    layout = _glm54_layout()
    idx_types = _glm54_indexer_types()
    fp8_mem = _glm54_fp8_memory_model()

    # Wrong rank count.
    with pytest.raises(
        ValueError, match="has 3 entries, expected pipeline_parallel_size=4"
    ):
        compute_glm_loop_pp_partition(
            layout,
            4,
            "26,28,24",
            indexer_types=idx_types,
            memory_model=fp8_mem,
            emit_diagnostics=False,
        )

    # Virtual sum 106 rejected with helpful hint.
    with pytest.raises(ValueError, match="physical_layers=78"):
        compute_glm_loop_pp_partition(
            layout,
            4,
            "26,28,28,24",
            indexer_types=idx_types,
            memory_model=fp8_mem,
            emit_diagnostics=False,
        )

    # MTP extra count 79 rejected with helpful hint.
    with pytest.raises(ValueError, match="MTP"):
        compute_glm_loop_pp_partition(
            layout,
            4,
            "26,28,24,1",
            indexer_types=idx_types,
            memory_model=fp8_mem,
            num_mtp_layers=1,
            emit_diagnostics=False,
        )

    # Misaligned multi-stage Loop boundary (Rank 0 [0, 28) crosses Prelude/Loop 26).
    with pytest.raises(ValueError, match="loop region boundaries"):
        compute_glm_loop_pp_partition(
            layout,
            3,
            "28,26,24",
            indexer_types=idx_types,
            memory_model=fp8_mem,
            emit_diagnostics=False,
        )

    # Over-budget explicit partition raises ValueError and recommends auto string.
    # sum = (8+6+6+6=26) + (8+4*5=28) + (4*6=24) = 78 across 16 ranks; 8 MoE layers ~ 73.7 GiB > 64.8 GiB.
    over_part = "8,6,6,6,8,4,4,4,4,4,4,4,4,4,4,4"
    with pytest.raises(ValueError, match="VLLM_PP_LAYER_PARTITION="):
        compute_glm_loop_pp_partition(
            layout,
            16,
            over_part,
            indexer_types=idx_types,
            memory_model=fp8_mem,
            vram_bytes=72 * _GIB,
            gpu_memory_utilization=0.90,
        )

    # Skip env var allows debugging bypass.
    monkeypatch.setenv("VLLM_ILU_PP_SKIP_MEMORY_CHECK", "1")
    ranges = compute_glm_loop_pp_partition(
        layout,
        16,
        over_part,
        indexer_types=idx_types,
        memory_model=fp8_mem,
        vram_bytes=72 * _GIB,
        gpu_memory_utilization=0.90,
    )
    assert len(ranges) == 16
    monkeypatch.delenv("VLLM_ILU_PP_SKIP_MEMORY_CHECK", raising=False)

    # Loop splitting across shared indexer emits soft warning (once).
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        ranges_warn = compute_glm_loop_pp_partition(
            layout,
            16,
            "6,5,5,5,5,6,6,6,5,5,4,4,4,4,4,4",
            indexer_types=idx_types,
            memory_model=fp8_mem,
            vram_bytes=80 * _GIB,
            gpu_memory_utilization=0.90,
        )
    assert "Shared Indexer group" in caplog.text
    assert len(ranges_warn) == 16
    assert (
        format_glm_loop_pp_split(
            layout,
            16,
            "6,5,5,5,5,6,6,6,5,5,4,4,4,4,4,4",
            indexer_types=idx_types,
            vram_bytes=80 * _GIB,
            gpu_memory_utilization=0.90,
        )
        == "6,5,5,5,5,6,6,6,5,5,4,4,4,4,4,4"
    )


def test_verify_config_requires_eager_for_multistage_loop(monkeypatch):
    _register_all_glm_loop()
    text_cfg = GlmLoopTextConfig(
        num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_coda_layers=24,
        loop_cycles=2,
        indexer_types=_glm54_indexer_types(),
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(quantization_config={"quant_method": "fp8"}),
            hf_text_config=text_cfg,
            quantization="fp8",
            enforce_eager=False,
            multimodal_config=None,
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=16),
        additional_config={},
        speculative_config=None,
        quant_config=None,
    )

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "8,6,6,6,4,4,4,4,4,4,4,5,5,5,5,4")
    with pytest.raises(ValueError, match="--enforce-eager"):
        GlmLoopModelConfig.verify_and_update_config(cfg)

    cfg.model_config.enforce_eager = True
    GlmLoopModelConfig.verify_and_update_config(cfg)


@pytest.fixture
def tiny_pp_runtime(tmp_path):
    _register_all_glm_loop()
    cfg_dict = {
        "architectures": ["GlmLoopForConditionalGeneration"],
        "model_type": "glm_loop",
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "glm_loop_text",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 48,
            "moe_intermediate_size": 16,
            "num_hidden_layers": 6,
            "loop_prelude_layers": 2,
            "loop_layers": 2,
            "loop_coda_layers": 2,
            "loop_cycles": 2,
            "first_k_dense_replace": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "q_lora_rank": 16,
            "kv_lora_rank": 8,
            "qk_nope_head_dim": 8,
            "qk_rope_head_dim": 8,
            "v_head_dim": 8,
            "index_n_heads": 2,
            "index_head_dim": 8,
            "index_topk": 4,
            "mlp_layer_types": [
                "dense",
                "sparse",
                "sparse",
                "sparse",
                "sparse",
                "sparse",
            ],
            "indexer_types": ["full", "shared", "full", "shared", "full", "shared"],
            "rope_parameters": {
                "rope_type": "default",
                "mrope_section": [1, 1, 2],
                "rope_theta": 10000.0,
            },
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "n_group": 1,
            "topk_group": 1,
            "num_nextn_predict_layers": 1,
            "max_position_embeddings": 64,
        },
        "vision_config": {
            "model_type": "glm_loop_vision",
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "out_hidden_size": 32,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "depth": 1,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg_dict))
    model_cfg = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=64,
        enforce_eager=True,
    )
    runtime = VllmConfig()
    runtime.model_config = model_cfg
    runtime.cache_config.block_size = 64
    runtime.scheduler_config.max_num_batched_tokens = 16
    runtime.scheduler_config.max_num_seqs = 4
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
            with set_forward_context({"test_pp": True}, runtime):
                yield runtime
        finally:
            dist.destroy_model_parallel()
            dist.destroy_distributed_environment()


def _clone_vllm_config_for_pp(runtime: VllmConfig, pp_size: int) -> VllmConfig:
    import copy

    cfg = copy.copy(runtime)
    cfg.parallel_config = copy.copy(runtime.parallel_config)
    cfg.parallel_config.pipeline_parallel_size = pp_size
    cfg.compilation_config = copy.copy(runtime.compilation_config)
    cfg.compilation_config.static_forward_context = {}
    return cfg


class _DummyPPGroup:
    def __init__(self, rank: int, world_size: int, mailboxes=None, cond=None):
        self.rank_in_group = rank
        self.world_size = world_size
        self.is_first_rank = rank == 0
        self.is_last_rank = rank == world_size - 1
        self.ranks = list(range(world_size))
        self._mailboxes = mailboxes if mailboxes is not None else {}
        self._cond = cond

    def send_tensor_dict(
        self, tensors, dst=None, all_gather_group=None, all_gather_tensors=None
    ):
        target = self.rank_in_group + 1 if dst is None else dst
        cloned = {k: v.clone() for k, v in tensors.items()}
        if self._cond is None:
            self._mailboxes.setdefault((self.rank_in_group, target), []).append(cloned)
            return
        with self._cond:
            self._mailboxes.setdefault((self.rank_in_group, target), []).append(cloned)
            self._cond.notify_all()

    def recv_tensor_dict(
        self, src=None, all_gather_group=None, all_gather_tensors=None
    ):
        source = self.rank_in_group - 1 if src is None else src
        if self._cond is None:
            queue = self._mailboxes.get((source, self.rank_in_group), [])
            assert queue, f"Missing PP message {source} -> {self.rank_in_group}"
            return queue.pop(0)
        deadline = time.monotonic() + 5.0
        with self._cond:
            while not self._mailboxes.get((source, self.rank_in_group)):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for PP message {source} -> {self.rank_in_group}"
                    )
                self._cond.wait(timeout=remaining)
            return self._mailboxes[(source, self.rank_in_group)].pop(0)


def _patch_pp_env(monkeypatch, group_getter):
    monkeypatch.setattr(glm_loop_model_mod, "get_pp_group", group_getter)
    monkeypatch.setattr(glm_loop_mm_mod, "get_pp_group", group_getter)
    monkeypatch.setattr(pp_transport_mod, "get_pp_group", group_getter)
    monkeypatch.setattr(pp_transport_mod, "get_tp_group", lambda: None)

    def _cpu_attn_forward(self, q_nope, c_raw, pe, step, **kwargs):
        # Include c_raw, pe, q_nope, and topk_indices so any broken cross-rank
        # topk_indices relay or Cycle-0 buffer retention immediately breaks parity.
        tk = self.topk_indices[: q_nope.shape[0]].float().mean(dim=-1, keepdim=True)
        val = (
            q_nope.mean(dim=-1, keepdim=True)
            + c_raw.mean(dim=-1, keepdim=True).unsqueeze(1)
            + pe.mean(dim=-1, keepdim=True).unsqueeze(1)
            + 0.01 * tk.unsqueeze(1)
        )
        return val.expand(
            q_nope.shape[0], q_nope.shape[1], c_raw.shape[-1]
        ).contiguous()

    monkeypatch.setattr(
        glm_loop_attn_mod.GlmLoopSparseMLA, "forward", _cpu_attn_forward
    )


def _run_threaded_pp(monkeypatch, rank_models, input_ids, positions):
    pp_size = len(rank_models)
    mailboxes: dict[tuple[int, int], list] = {}
    cond = threading.Condition()
    groups = [_DummyPPGroup(r, pp_size, mailboxes, cond) for r in range(pp_size)]
    tls = threading.local()
    _patch_pp_env(monkeypatch, lambda: groups[tls.rank])

    def _worker(r: int):
        tls.rank = r
        m = rank_models[r]
        with torch.no_grad():
            inp = None if r == 0 else groups[r].recv_tensor_dict()
            out = m(input_ids if r == 0 else None, positions, intermediate_tensors=inp)
            if r < pp_size - 1:
                groups[r].send_tensor_dict(out.tensors)
                return None
            return m.compute_logits(out)

    with concurrent.futures.ThreadPoolExecutor(max_workers=pp_size) as pool:
        futs = [pool.submit(_worker, r) for r in range(pp_size)]
        results = [fut.result(timeout=10) for fut in futs]
    return results[-1]


@pytest.mark.parametrize(
    "pp_size,partition_str",
    [
        (3, "2,2,2"),  # Prelude | Single-stage Loop | Coda
        (4, "2,1,1,2"),  # Prelude | Multi-stage Loop (cuts shared 2->3!) | Coda
        (2, "4,2"),  # Hybrid Prelude+Loop | Coda
        (2, "2,4"),  # Prelude | Hybrid Loop+Coda
    ],
)
def test_tiny_cpu_pp_equivalence_and_weight_loading(
    monkeypatch, tiny_pp_runtime, pp_size, partition_str
):
    torch.manual_seed(42)
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)

    ref_group = _DummyPPGroup(0, 1)
    _patch_pp_env(monkeypatch, lambda: ref_group)
    ref_cfg = _clone_vllm_config_for_pp(tiny_pp_runtime, 1)
    ref_model = GlmLoopForCausalLM(vllm_config=ref_cfg, prefix="")
    ref_model.eval()
    with torch.no_grad():
        for name, param in ref_model.named_parameters():
            if param.is_floating_point():
                param.normal_(mean=0.0, std=0.05)
    ref_params = {
        name: param.detach().clone() for name, param in ref_model.named_parameters()
    }
    ref_model.process_weights_after_loading()

    input_ids = torch.tensor([1, 5, 11, 23], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.long)
    with torch.no_grad():
        ref_hidden = ref_model(input_ids, positions)
        ref_logits = ref_model.compute_logits(ref_hidden)

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition_str)
    cur = {"r": 0}
    init_groups = [_DummyPPGroup(r, pp_size) for r in range(pp_size)]
    _patch_pp_env(monkeypatch, lambda: init_groups[cur["r"]])

    rank_models: list[GlmLoopForCausalLM] = []
    for r in range(pp_size):
        cur["r"] = r
        cfg_r = _clone_vllm_config_for_pp(tiny_pp_runtime, pp_size)
        with set_current_vllm_config(cfg_r):
            m_r = GlmLoopForCausalLM(vllm_config=cfg_r, prefix="")
        m_r.eval()
        with torch.no_grad():
            for name, param in m_r.named_parameters():
                assert name in ref_params
                param.copy_(ref_params[name])
        # Verify HF-style load_weights safely skips unowned layers, experts, and lm_head/embed.
        skipped_weights = []
        owned_phys = range(
            m_r.model.pp_plan.start_physical, m_r.model.pp_plan.end_physical
        )
        for p_idx in range(6):
            if p_idx not in owned_phys:
                skipped_weights.append(
                    (f"model.layers.{p_idx}.input_layernorm.weight", torch.ones(32))
                )
                skipped_weights.append(
                    (
                        f"model.layers.{p_idx}.self_attn.q_a_proj.weight",
                        torch.ones(16, 32),
                    )
                )
                if p_idx >= 1:
                    skipped_weights.append(
                        (
                            f"model.layers.{p_idx}.mlp.experts.0.gate_proj.weight",
                            torch.ones(16, 32),
                        )
                    )
        if not m_r.model.pp_plan.is_first_rank:
            skipped_weights.append(("model.embed_tokens.weight", torch.ones(64, 32)))
        if not m_r.model.pp_plan.is_last_rank:
            skipped_weights.append(("model.norm.weight", torch.ones(32)))
            skipped_weights.append(("lm_head.weight", torch.ones(64, 32)))
        m_r.load_weights(skipped_weights)
        m_r.process_weights_after_loading()
        rank_models.append(m_r)

    for r in range(1, pp_size):
        cur["r"] = r
        empty = rank_models[r].make_empty_intermediate_tensors(
            4, torch.float32, torch.device("cpu")
        )
        in_hop = rank_models[r].model.pp_plan.outer_in_hop
        expected_keys = {"hidden_states"}
        if in_hop.carries_residual:
            expected_keys.add("residual")
        if in_hop.carries_topk:
            expected_keys.add("topk_indices")
        assert set(empty.tensors.keys()) == expected_keys

    with torch.no_grad():
        pp_logits = _run_threaded_pp(monkeypatch, rank_models, input_ids, positions)

    assert torch.allclose(pp_logits, ref_logits, atol=1e-5, rtol=1e-5)


def test_multimodal_and_mtp_pp_contracts(monkeypatch, tiny_pp_runtime, tmp_path):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "2,2,2")
    groups = [_DummyPPGroup(r, 3) for r in range(3)]
    cur = {"r": 0}
    _patch_pp_env(monkeypatch, lambda: groups[cur["r"]])

    assert supports_pp(GlmLoopForCausalLM)
    assert supports_pp(GlmLoopForConditionalGeneration)
    assert supports_pp(GlmLoopMTPModel)

    cur["r"] = 0
    cfg_mm0 = _clone_vllm_config_for_pp(tiny_pp_runtime, 3)
    with set_current_vllm_config(cfg_mm0):
        mm_r0 = GlmLoopForConditionalGeneration(vllm_config=cfg_mm0, prefix="")
    assert not isinstance(mm_r0.visual, PPMissingLayer)
    assert not mm_r0.is_looped_pp

    cur["r"] = 1
    cfg_mm1 = _clone_vllm_config_for_pp(tiny_pp_runtime, 3)
    with set_current_vllm_config(cfg_mm1):
        mm_r1 = GlmLoopForConditionalGeneration(vllm_config=cfg_mm1, prefix="")
    assert isinstance(mm_r1.visual, PPMissingLayer)
    empty = mm_r1.make_empty_intermediate_tensors(2, torch.float32, torch.device("cpu"))
    assert "hidden_states" in empty.tensors

    # MTP KV prefix includes .mtp_block. and FP8 scale fallback handles both keys.
    cfg = _clone_vllm_config_for_pp(tiny_pp_runtime, 1)
    with set_current_vllm_config(cfg):
        mtp_layer = GlmLoopMTPLayer(
            cfg,
            cfg.model_config.hf_text_config,
            "model.layers.6",
            6,
            torch.device("cpu"),
        )
    assert mtp_layer.self_attn.attn.prefix == "model.layers.6.mtp_block.self_attn.attn"

    scale_file = tmp_path / "scales.json"
    scale_file.write_text('{"model.layers.6.self_attn.attn": {"kv": 0.25}}')
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", str(scale_file))
    val, src = _resolve_glm_dsa_fp8_kv_scale("model.layers.6.mtp_block.self_attn.attn")
    assert val == pytest.approx(0.25)
    assert "model.layers.6.self_attn.attn" in src

    layout = _glm54_layout()
    assert expand_physical_range_to_virtual_spans(layout, 26, 30) == (
        (26, 30),
        (54, 58),
    )
    assert uses_glm_mtp(
        SimpleNamespace(
            speculative_config=SimpleNamespace(method="mtp"),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type="glm_loop")
            ),
        )
    )


def test_multistage_collective_guards_tp_memory_and_cycles1(monkeypatch):
    layout = _glm54_layout()
    idx_types = _glm54_indexer_types()

    # 1. Global has_multi_stage_loop and sibling group creation must agree across
    #    ALL ranks (Prelude, Loop, Coda) to prevent distributed deadlocks.
    part_4 = "26,14,14,24"
    called_ranks: list[int] = []
    for r in range(4):
        plan_r = build_glm_loop_pp_plan(
            layout,
            idx_types,
            pp_rank=r,
            pp_size=4,
            partition_str=part_4,
            vram_bytes=None,
            emit_diagnostics=False,
        )
        assert plan_r.has_multi_stage_loop is True
        assert plan_r.in_multi_stage_loop == (r in (1, 2))
        if r == 1:
            # Physical 40 has (40 - 6) % 4 == 2 -> "shared", so rank 1 sends topk on Cycle 0.
            assert plan_r.sends_topk is True
            assert plan_r.exit_anchor is not None

        fake_pg = SimpleNamespace(
            world_size=4,
            make_sibling_device_group=lambda group_desc=None, _r=r: (
                called_ranks.append(_r) or f"pg-{_r}"
            ),
        )
        monkeypatch.setattr(pp_transport_mod, "get_pp_group", lambda _pg=fake_pg: _pg)
        monkeypatch.setattr(pp_transport_mod.dist, "is_initialized", lambda: True)
        transport = pp_transport_mod.LoopedPPTransport(plan_r)
        assert transport._loopback_pg == f"pg-{r}"
    assert called_ranks == [0, 1, 2, 3]

    # 2. cycles == 1 never activates multi-stage loopback (no empty cycle_out_hops[0]).
    layout_c1 = GlmLoopLayout(prelude_layers=2, loop_layers=2, coda_layers=2, cycles=1)
    plan_c1 = build_glm_loop_pp_plan(
        layout_c1,
        ["full", "shared", "full", "shared", "full", "shared"],
        pp_rank=1,
        pp_size=4,
        partition_str="2,1,1,2",
        vram_bytes=None,
        emit_diagnostics=False,
    )
    assert plan_c1.has_multi_stage_loop is False
    assert plan_c1.in_multi_stage_loop is False
    assert plan_c1.cycle_out_hops == ()

    # 3. Hybrid TP=8 + PP=2 on 72 GiB GPUs (and TP=2 + PP=8 on 64 GiB) pass preflight
    #    cleanly once weights are sharded by TP/EP (previously falsely failed using TP=1 bytes).
    text_cfg = GlmLoopTextConfig(
        num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_coda_layers=24,
        loop_cycles=2,
        indexer_types=idx_types,
    )
    hybrid_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(quantization_config={"quant_method": "fp8"}),
            hf_text_config=text_cfg,
            quantization="fp8",
            enforce_eager=True,
            multimodal_config=None,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=2,
            tensor_parallel_size=8,
            data_parallel_size=1,
            enable_expert_parallel=False,
        ),
        cache_config=SimpleNamespace(gpu_memory_utilization=0.90),
        additional_config={},
        speculative_config=None,
        quant_config=None,
    )
    ranges_tp8_pp2 = compute_glm_loop_pp_partition(
        layout,
        2,
        indexer_types=idx_types,
        vllm_config=hybrid_cfg,
        vram_bytes=72 * _GIB,
        gpu_memory_utilization=0.90,
        emit_diagnostics=True,
    )
    assert len(ranges_tp8_pp2) == 2

    hybrid_tp2_pp8 = SimpleNamespace(
        model_config=hybrid_cfg.model_config,
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=8,
            tensor_parallel_size=2,
            data_parallel_size=1,
            enable_expert_parallel=False,
        ),
        cache_config=hybrid_cfg.cache_config,
        additional_config={},
        speculative_config=None,
        quant_config=None,
    )
    ranges_tp2_pp8 = compute_glm_loop_pp_partition(
        layout,
        8,
        indexer_types=idx_types,
        vllm_config=hybrid_tp2_pp8,
        vram_bytes=64 * _GIB,
        gpu_memory_utilization=0.90,
        emit_diagnostics=True,
    )
    assert len(ranges_tp2_pp8) == 8

    # 4. verify_and_update_config pins auto partition in additional_config when VRAM is known.
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    monkeypatch.setattr(
        pp_plan_mod,
        "_query_device_total_memory_no_ctx",
        lambda: 72 * _GIB,
    )
    auto_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(quantization_config={"quant_method": "fp8"}),
            hf_text_config=text_cfg,
            quantization="fp8",
            enforce_eager=True,
            multimodal_config=None,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=16,
            tensor_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
        ),
        cache_config=SimpleNamespace(gpu_memory_utilization=0.90),
        additional_config={},
        speculative_config=None,
        quant_config=None,
    )
    GlmLoopModelConfig.verify_and_update_config(auto_cfg)
    pinned = auto_cfg.additional_config.get("glm_loop_pp_partition")
    assert isinstance(pinned, str) and len(pinned.split(",")) == 16
    # Even if a CPU-only scheduler process cannot detect GPU VRAM, it resolves the pinned split.
    monkeypatch.setattr(pp_plan_mod, "_query_device_total_memory_no_ctx", lambda: None)
    assert (
        format_glm_loop_pp_split(
            layout, 16, indexer_types=idx_types, vllm_config=auto_cfg
        )
        == pinned
    )


def test_query_device_total_memory_uses_vllm_third_party_pynvml(monkeypatch):
    """P0-3: CoreX containers use vllm.third_party.pynvml (patched to libixml.so)."""
    import builtins
    import sys
    import types

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

    calls: list[str] = []
    fake_pynvml = types.ModuleType("vllm.third_party.pynvml")
    fake_pynvml.nvmlInit = lambda: calls.append("init")
    fake_pynvml.nvmlShutdown = lambda: calls.append("shutdown")
    fake_pynvml.nvmlDeviceGetHandleByIndex = lambda idx: f"handle-{idx}"
    fake_pynvml.nvmlDeviceGetMemoryInfo = lambda h: SimpleNamespace(total=72 * _GIB)

    fake_third_party = types.ModuleType("vllm.third_party")
    fake_third_party.pynvml = fake_pynvml
    monkeypatch.setitem(sys.modules, "vllm.third_party", fake_third_party)
    monkeypatch.setitem(sys.modules, "vllm.third_party.pynvml", fake_pynvml)

    orig_import = builtins.__import__

    def _block_standalone_pynvml(name, *args, **kwargs):
        if name == "pynvml":
            raise ModuleNotFoundError("No module named 'pynvml'")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_standalone_pynvml)
    assert pp_plan_mod._query_device_total_memory_no_ctx() == 72 * _GIB
    assert calls == ["init", "shutdown"]


def test_loop_comm_skipped_in_dummy_and_idle_scopes(monkeypatch, tiny_pp_runtime):
    """P0-1 & P2-1: dummy/idle runs skip internal P2P even when attn_metadata != None."""
    from vllm_iluvatar.v1.worker.idle_dummy_state import idle_dummy_batch_scope

    t = torch.zeros((4, 32), dtype=torch.float32)

    # Active forward context with non-None attn_metadata and a multi-element bool Tensor
    # for is_padding (matching V2 InputBatch.is_padding) must NOT crash or skip real steps.
    with set_forward_context(
        {"layer0": object()},
        tiny_pp_runtime,
        is_padding=torch.zeros(4, dtype=torch.bool),
    ):
        assert pp_transport_mod._should_skip_loop_comm(t) is False

        with pp_transport_mod.suppress_loop_comm_scope():
            assert pp_transport_mod._should_skip_loop_comm(t) is True

        with idle_dummy_batch_scope():
            assert pp_transport_mod._should_skip_loop_comm(t) is True

    # Real multi-stage Loop rank forward under suppress_loop_comm_scope must not touch pp_group.
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "2,1,1,2")

    class _FailOnCommGroup(_DummyPPGroup):
        def send_tensor_dict(self, *args, **kwargs):
            raise AssertionError("send_tensor_dict must not run under dummy scope")

        def recv_tensor_dict(self, *args, **kwargs):
            raise AssertionError("recv_tensor_dict must not run under dummy scope")

    fail_grp = _FailOnCommGroup(1, 4)
    _patch_pp_env(monkeypatch, lambda: fail_grp)
    cfg_r1 = _clone_vllm_config_for_pp(tiny_pp_runtime, 4)
    with set_current_vllm_config(cfg_r1):
        m_r1 = GlmLoopForCausalLM(vllm_config=cfg_r1, prefix="")
    m_r1.eval()
    m_r1.process_weights_after_loading()

    inter = m_r1.make_empty_intermediate_tensors(4, torch.float32, torch.device("cpu"))
    positions = torch.arange(4, dtype=torch.long)
    with (
        torch.no_grad(),
        set_forward_context({"layer2": object()}, cfg_r1),
        m_r1.dummy_run_context(),
    ):
        assert pp_transport_mod.is_loop_comm_suppressed() is True
        out = m_r1(None, positions, intermediate_tensors=inter)
    assert "hidden_states" in out.tensors
    assert pp_transport_mod.is_loop_comm_suppressed() is False

    # Exception inside dummy_run_context must restore comm state for subsequent real forward.
    with pytest.raises(RuntimeError, match="dummy failure"), m_r1.dummy_run_context():
        assert pp_transport_mod.is_loop_comm_suppressed() is True
        raise RuntimeError("dummy failure")
    assert pp_transport_mod.is_loop_comm_suppressed() is False
    # Next real forward outside dummy_run_context performs send_hop/recv_hop normally.
    sent_hops: list[int] = []
    recvd_hops: list[int] = []
    monkeypatch.setattr(
        fail_grp,
        "send_tensor_dict",
        lambda payload, dst, **kw: sent_hops.append(dst),
    )

    def _recv_hop_stub(src, **kw):
        recvd_hops.append(src)
        return {
            "hidden_states": torch.zeros((4, 32), dtype=torch.float32),
            "residual": torch.zeros((4, 32), dtype=torch.float32),
        }

    monkeypatch.setattr(fail_grp, "recv_tensor_dict", _recv_hop_stub)
    with torch.no_grad(), set_forward_context({"layer2": object()}, cfg_r1):
        out_real = m_r1(None, positions, intermediate_tensors=inter)
    assert "hidden_states" in out_real.tensors
    assert sent_hops == [2]
    assert recvd_hops == [2]

    # P2-1: loopback fast-path with carries_residual=True and missing residual must fail
    # loudly rather than silently diverging onto a different communicator.
    plan_r2 = build_glm_loop_pp_plan(
        GlmLoopLayout(prelude_layers=2, loop_layers=2, coda_layers=2, cycles=2),
        ["full", "shared", "full", "shared", "full", "shared"],
        pp_rank=2,
        pp_size=4,
        partition_str="2,1,1,2",
        vram_bytes=None,
        emit_diagnostics=False,
    )
    transport = pp_transport_mod.LoopedPPTransport(plan_r2)
    transport._loopback_pg = object()
    fake_cuda_hidden = SimpleNamespace(
        is_cuda=True,
        shape=(4, 32),
        contiguous=lambda: None,
    )
    monkeypatch.setattr(pp_transport_mod, "_should_skip_loop_comm", lambda _t: False)
    with pytest.raises(ValueError, match="missing required 'residual'"):
        transport.send_hop(
            plan_r2.cycle_out_hops[0],
            fake_cuda_hidden,
            None,
            is_loopback=True,
        )


def test_multistage_loopback_shared_first_loop_indexer_and_cloned_outer_topk(
    monkeypatch, tiny_pp_runtime
):
    """P1-2 & P1-3: shared first-loop indexer never relays topk on loopback; outer topk is cloned."""
    torch.manual_seed(123)
    # Override indexer_types so physical layer 2 (first loop layer) is "shared"!
    shared_idx_types = ["full", "shared", "shared", "shared", "full", "shared"]

    import copy

    ref_cfg = _clone_vllm_config_for_pp(tiny_pp_runtime, 1)
    ref_cfg.model_config = copy.copy(tiny_pp_runtime.model_config)
    ref_cfg.model_config.hf_text_config = copy.copy(
        tiny_pp_runtime.model_config.hf_text_config
    )
    ref_cfg.model_config.hf_text_config.indexer_types = list(shared_idx_types)

    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    ref_group = _DummyPPGroup(0, 1)
    _patch_pp_env(monkeypatch, lambda: ref_group)
    with set_current_vllm_config(ref_cfg):
        ref_model = GlmLoopForCausalLM(vllm_config=ref_cfg, prefix="")
    ref_model.eval()
    with torch.no_grad():
        for _, param in ref_model.named_parameters():
            if param.is_floating_point():
                param.normal_(mean=0.0, std=0.05)
    ref_params = {n: p.detach().clone() for n, p in ref_model.named_parameters()}
    ref_model.process_weights_after_loading()

    input_ids = torch.tensor([2, 7, 13, 19], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.long)
    with torch.no_grad():
        ref_logits = ref_model.compute_logits(ref_model(input_ids, positions))

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "2,1,1,2")
    cur = {"r": 0}
    init_groups = [_DummyPPGroup(r, 4) for r in range(4)]
    _patch_pp_env(monkeypatch, lambda: init_groups[cur["r"]])

    rank_models: list[GlmLoopForCausalLM] = []
    for r in range(4):
        cur["r"] = r
        cfg_r = _clone_vllm_config_for_pp(tiny_pp_runtime, 4)
        cfg_r.model_config = copy.copy(tiny_pp_runtime.model_config)
        cfg_r.model_config.hf_text_config = copy.copy(
            tiny_pp_runtime.model_config.hf_text_config
        )
        cfg_r.model_config.hf_text_config.indexer_types = list(shared_idx_types)
        with set_current_vllm_config(cfg_r):
            m_r = GlmLoopForCausalLM(vllm_config=cfg_r, prefix="")
        m_r.eval()
        with torch.no_grad():
            for n, p in m_r.named_parameters():
                p.copy_(ref_params[n])
        m_r.process_weights_after_loading()
        rank_models.append(m_r)

    # P1-2 assertions: Cycle 0 Prelude->Loop carries topk, loopback L1->L0 does NOT.
    assert rank_models[0].model.pp_plan.outer_out_hop.carries_topk is True
    assert rank_models[1].model.pp_plan.outer_in_hop.carries_topk is True
    assert rank_models[2].model.pp_plan.cycle_out_hops[0].carries_topk is False
    assert rank_models[1].model.pp_plan.cycle_in_hops[0].carries_topk is False

    # P1-3 assertion: outer_out_hop topk_indices is cloned (distinct storage from persistent buffer).
    with torch.no_grad():
        out_r0 = rank_models[0](input_ids, positions)
    anchor_r0 = rank_models[0].model.pp_plan.outer_out_hop.topk_anchor_slot
    persistent_buf = rank_models[0].model.buffers_by_anchor[anchor_r0]
    assert out_r0["topk_indices"].data_ptr() != persistent_buf.data_ptr()

    # End-to-end 4-rank PP equivalence with shared first-loop indexer.
    with torch.no_grad():
        pp_logits = _run_threaded_pp(monkeypatch, rank_models, input_ids, positions)
    assert torch.allclose(pp_logits, ref_logits, atol=1e-5, rtol=1e-5)


def test_non_mtp_speculative_config_does_not_add_mtp_weight_budget():
    """P2-3: non-MTP speculative methods (e.g. ngram) must not inflate last-rank budget."""
    text_cfg = GlmLoopTextConfig(
        num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_coda_layers=24,
        loop_cycles=2,
        indexer_types=_glm54_indexer_types(),
    )
    mem_no_spec = GlmLoopModelMemoryModel.from_configs(
        text_cfg, quant_config="fp8", has_mtp=False, language_model_only=True
    )
    mem_with_mtp = GlmLoopModelMemoryModel.from_configs(
        text_cfg, quant_config="fp8", has_mtp=True, language_model_only=True
    )
    assert mem_with_mtp.mtp_bytes > mem_with_mtp.moe_layer_bytes
    _, _, w_no_spec, extras_no_spec = mem_no_spec.estimate_stage(74, 78, 15, 16)
    _, _, w_with_mtp, extras_with_mtp = mem_with_mtp.estimate_stage(74, 78, 15, 16)
    assert "mtp" not in extras_no_spec
    assert "mtp" in extras_with_mtp
    assert w_with_mtp > w_no_spec

    # Passing method="ngram" should resolve identically to speculative_config=None.
    ngram_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(quantization_config={"quant_method": "fp8"}),
            hf_text_config=text_cfg,
            quantization="fp8",
            multimodal_config=None,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=16,
            tensor_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
        ),
        cache_config=SimpleNamespace(gpu_memory_utilization=0.90),
        additional_config={},
        speculative_config=SimpleNamespace(method="ngram", num_speculative_tokens=3),
        quant_config=None,
    )
    none_cfg = SimpleNamespace(**vars(ngram_cfg))
    none_cfg.speculative_config = None
    layout = _glm54_layout()
    idx_types = _glm54_indexer_types()
    assert compute_glm_loop_pp_partition(
        layout,
        16,
        indexer_types=idx_types,
        vllm_config=ngram_cfg,
        vram_bytes=72 * _GIB,
        gpu_memory_utilization=0.90,
        emit_diagnostics=False,
    ) == compute_glm_loop_pp_partition(
        layout,
        16,
        indexer_types=idx_types,
        vllm_config=none_cfg,
        vram_bytes=72 * _GIB,
        gpu_memory_utilization=0.90,
        emit_diagnostics=False,
    )


def test_looped_pp_transport_sibling_group_failure_fails_fast(monkeypatch):
    """P2: sibling loopback group creation failure must fail fast instead of one-sided fallback."""
    import torch.distributed as dist

    from vllm_iluvatar.models.glm_loop import pp_transport as pp_transport_mod

    plan = build_glm_loop_pp_plan(
        _glm54_layout(),
        _glm54_indexer_types(),
        pp_rank=4,
        pp_size=16,
        partition_str="8,6,6,6,4,4,4,4,4,4,4,5,5,5,5,4",
        vram_bytes=None,
        emit_diagnostics=False,
    )
    assert plan.has_multi_stage_loop

    def _fail_sibling(group_desc=None):
        raise RuntimeError("injected nccl group error")

    failing_group = SimpleNamespace(
        rank=4,
        rank_in_group=4,
        world_size=16,
        make_sibling_device_group=_fail_sibling,
    )
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(pp_transport_mod, "get_pp_group", lambda: failing_group)

    with pytest.raises(
        RuntimeError,
        match=r"glm_loop_back.*PP rank 4/16.*global rank 4.*injected nccl group error",
    ):
        pp_transport_mod.LoopedPPTransport(plan)

    # Groups without make_sibling_device_group still cleanly leave _loopback_pg as None.
    no_sibling_group = SimpleNamespace(rank=4, rank_in_group=4, world_size=16)
    monkeypatch.setattr(pp_transport_mod, "get_pp_group", lambda: no_sibling_group)
    transport = pp_transport_mod.LoopedPPTransport(plan)
    assert transport._loopback_pg is None


def test_verify_and_update_config_pins_partition_when_vram_probe_unavailable(
    monkeypatch,
):
    """P2: frontend without GPU VRAM probe and GPU worker must resolve the same PP topology."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.pp_topology import (
        resolve_pp_split,
    )
    from vllm_iluvatar.models.glm_loop import pp_plan as pp_plan_mod
    from vllm_iluvatar.models.glm_loop.config import (
        GlmLoopConfig,
        GlmLoopModelConfig,
        register_configs,
    )

    register_configs()
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    layout = _glm54_layout()
    idx_types = _glm54_indexer_types()
    text_cfg = GlmLoopTextConfig(
        num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_coda_layers=24,
        loop_cycles=2,
        indexer_types=idx_types,
    )
    hf_cfg = GlmLoopConfig(
        text_config=text_cfg,
        quantization_config={"quant_method": "fp8"},
    )

    for initial_additional_config in (None, {}):
        # Step 1: Frontend / Scheduler runs verify_and_update_config without GPU visibility.
        monkeypatch.setattr(
            pp_plan_mod, "_query_device_total_memory_no_ctx", lambda: None
        )
        cfg = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=hf_cfg,
                hf_text_config=text_cfg,
                quantization="fp8",
                enforce_eager=True,
                multimodal_config=None,
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=16,
                tensor_parallel_size=1,
                data_parallel_size=1,
                enable_expert_parallel=False,
            ),
            cache_config=SimpleNamespace(gpu_memory_utilization=0.90),
            additional_config=initial_additional_config,
            speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=5),
            quant_config=None,
        )
        GlmLoopModelConfig.verify_and_update_config(cfg)
        assert isinstance(cfg.additional_config, dict)
        pinned = cfg.additional_config.get("glm_loop_pp_partition")
        assert isinstance(pinned, str) and len(pinned.split(",")) == 16

        scheduler_wire = resolve_pp_split(cfg)
        scheduler_plan = build_glm_loop_pp_plan(
            layout,
            idx_types,
            pp_rank=4,
            pp_size=16,
            vllm_config=cfg,
            num_mtp_layers=5,
            emit_diagnostics=False,
        )

        # Step 2: Worker runs with 72 GiB GPU visibility and must keep identical topology.
        monkeypatch.setattr(
            pp_plan_mod, "_query_device_total_memory_no_ctx", lambda: 72 * _GIB
        )
        worker_wire = resolve_pp_split(cfg)
        worker_plan = build_glm_loop_pp_plan(
            layout,
            idx_types,
            pp_rank=4,
            pp_size=16,
            vllm_config=cfg,
            num_mtp_layers=5,
            emit_diagnostics=False,
        )
        assert worker_wire == scheduler_wire
        assert worker_plan.stage_ranges == scheduler_plan.stage_ranges
        assert worker_plan.first_loop_rank == scheduler_plan.first_loop_rank
        assert worker_plan.owned_slots == scheduler_plan.owned_slots
