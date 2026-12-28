# SPDX-License-Identifier: Apache-2.0
"""Unit and GPU tests for BI-V150S (ivcore11) BS2 decode fastpaths under perf.ivcore11."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import requires_corex11
from tests.models.deepseek_v41.conftest import _has_module
from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_util import arch
from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import bs2
from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import config as iv11_config
from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import (
    attention as bs2_attn,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import (
    attention_indexer as bs2_idx,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import (
    candidate_gumbel as bs2_gumbel,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import (
    mhc_post as bs2_mhc,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import (
    router as bs2_router,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import (
    runtime as bs2_rt,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import (
    sampling as bs2_sampling,
)

_ALL_BS2_ENVS = (
    "VLLM_ILU_DSV41_PERF",
    "VLLM_ILU_DSV41_IVCORE11_BS2",
    "VLLM_ILU_DSV41_IVCORE11_DIRECT_WOB_POST",
    "VLLM_ILU_DSV41_IVCORE11_SMEM_TOPP",
    "VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN",
    "VLLM_ILU_DSV41_ROUTER_CORE_MIN_K",
    "VLLM_ILU_DSV41_ROUTER_CORE_THRESH",
    "VLLM_ILU_DSV41_ROUTER_CORE_LO",
    "VLLM_ILU_DSV41_ROUTER_CORE_HI",
    "VLLM_ILU_DSV41_ROUTER_DEEP_MIN_K",
    "VLLM_ILU_DSV41_ROUTER_DEEP_THRESH",
    "VLLM_ILU_DSV41_ROUTER_DEEP_LO",
    "VLLM_ILU_DSV41_ROUTER_DEEP_HI",
    "VLLM_ILU_DSV41_ROUTER_MID_MIN_K",
    "VLLM_ILU_DSV41_ROUTER_MID_THRESH",
    "VLLM_ILU_DSV41_ROUTER_MID_LO",
    "VLLM_ILU_DSV41_ROUTER_MID_HI",
)


def _clear_bs2_envs(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _ALL_BS2_ENVS:
        monkeypatch.delenv(key, raising=False)
    ilu_envs.disable_envs_cache()


def test_conftest_has_module_handles_missing_parent_without_crashing():
    assert _has_module("nonexistent_parent_pkg_xyz_123.child") is False


def test_bs2_env_defaults_are_lossless_and_pass_validate_environ(monkeypatch):
    from vllm_iluvatar.platforms.ilu_platform import IluPlatform

    _clear_bs2_envs(monkeypatch)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    assert bs2.bs2_enabled() is False
    assert bs2.bs2_replica_plan_path() == ""
    assert bs2.bs2_direct_wob_post_enabled() is True
    assert bs2.bs2_smem_topp_enabled() is True
    for lid in range(40):
        assert bs2_router._resolve_prune_params(f"model.layers.{lid}.ffn") == (6, 0.0)

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import config as iv11_cfg

    expected_scoped = (set(_ALL_BS2_ENVS) - {"VLLM_ILU_DSV41_PERF"}) | {
        bs2.BS2_DSPARK_IXMM_LL_DECODE_ENV
    }
    assert set(bs2.BS2_SCOPED_ENV_VARS) == expected_scoped
    assert expected_scoped.issubset(set(iv11_cfg._DYNAMIC_SCOPED_ENV_VARS))
    # Registering ivcore11 scoped env vars via origin/main's official dynamic
    # registration hook lets IluPlatform.validate_environ accept all BS2 keys
    # without modifying vllm_iluvatar/envs.py, while unknown keys still fail.
    iv11_cfg.register_scoped_envs()
    for key in bs2.BS2_SCOPED_ENV_VARS:
        monkeypatch.setenv(
            key, "1" if "THRESH" not in key and "PLAN" not in key else "0"
        )
    IluPlatform.validate_environ(hard_fail=True)
    monkeypatch.setenv("VLLM_ILU_DSV41_UNKNOWN_BS2_KEY", "1")
    with pytest.raises(ValueError, match="VLLM_ILU_DSV41_UNKNOWN_BS2_KEY"):
        IluPlatform.validate_environ(hard_fail=True)


@pytest.mark.parametrize(
    ("perf", "bs2_flag", "detected", "expected"),
    [
        ("0", "1", "ivcore11", False),
        ("1", "0", "ivcore11", False),
        ("1", "1", "ivcore11", True),
        ("1", "1", "ivcore30", False),
        ("1", "1", None, False),
    ],
)
def test_bs2_requires_perf_flag_and_ivcore11(
    monkeypatch, perf, bs2_flag, detected, expected
):
    _clear_bs2_envs(monkeypatch)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", perf)
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", bs2_flag)
    monkeypatch.setattr(arch, "cuda_arch", lambda: detected)
    assert bs2.bs2_enabled() is expected


def test_bs2_defers_501_decode_bindings_and_keeps_gpu_worker_decoupled(monkeypatch):
    import vllm_iluvatar

    _clear_bs2_envs(monkeypatch)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    hf_cfg = SimpleNamespace(
        n_routed_experts=384,
        num_experts_per_tok=6,
        hidden_size=5120,
        moe_intermediate_size=2304,
        n_shared_experts=1,
        swiglu_limit=10,
        hc_mult=4,
        num_hidden_layers=40,
        num_nextn_predict_layers=3,
    )
    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=8,
            enable_expert_parallel=True,
            use_ubatching=False,
            enable_eplb=False,
        ),
        model_config=SimpleNamespace(hf_config=hf_cfg),
    )

    # Positive control: with BS2 disabled, all 5 decode-501 bindings are active.
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "0")
    assert iv11_config.should_bind_decode_indexer_501(cfg, "layers.1", hf_cfg) is True
    assert iv11_config.should_bind_decode_attn_501(cfg, "layers.1", hf_cfg) is True
    assert iv11_config.should_bind_decode_wqb_501(cfg, "layers.1", hf_cfg) is True
    assert iv11_config.should_bind_decode_mhc_501(cfg, "layers.1", hf_cfg) is True
    assert iv11_config.should_bind_decode_mhc_501_model(cfg, hf_cfg) is True

    # Negative control: enabling BS2 defers all 5 decode-501 bindings.
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    assert iv11_config.should_bind_decode_indexer_501(cfg, "layers.1", hf_cfg) is False
    assert iv11_config.should_bind_decode_attn_501(cfg, "layers.1", hf_cfg) is False
    assert iv11_config.should_bind_decode_wqb_501(cfg, "layers.1", hf_cfg) is False
    assert iv11_config.should_bind_decode_mhc_501(cfg, "layers.1", hf_cfg) is False
    assert iv11_config.should_bind_decode_mhc_501_model(cfg, hf_cfg) is False

    gpu_worker_src = (
        Path(vllm_iluvatar.__file__).resolve().parent
        / "v1"
        / "worker"
        / "gpu_worker.py"
    ).read_text(encoding="utf-8")
    assert "perf.ivcore11" not in gpu_worker_src
    assert "perf_ivcore11" not in gpu_worker_src
    assert "VLLM_ILU_DSV41_IVCORE11_BS2" not in gpu_worker_src
    assert "VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK" not in gpu_worker_src
    assert "on_model_loaded" not in gpu_worker_src

    pkg_root = Path(vllm_iluvatar.__file__).resolve().parent
    ll_decode_src = (
        pkg_root / "model_executor" / "layers" / "fused_moe" / "ilu_ixmm_ll_decode.py"
    ).read_text(encoding="utf-8")
    assert "replica_hook" not in ll_decode_src
    assert "rebind_layer_weights" not in ll_decode_src
    assert "pending_shared" not in ll_decode_src

    w4a8_src = (
        pkg_root
        / "model_executor"
        / "layers"
        / "fused_moe"
        / "experts"
        / "ilu_ixmm_w4a8.py"
    ).read_text(encoding="utf-8")
    assert "register_v4_weight" not in w4a8_src
    assert "v4_ops_available" not in w4a8_src

    # Shared envs.py must not hardcode V4.1 BS2 / DSpark / Router env names.
    envs_src = (pkg_root / "envs.py").read_text(encoding="utf-8")
    assert "VLLM_ILU_DSV41_IVCORE11_BS2" not in envs_src
    assert "VLLM_ILU_DSV41_ROUTER_" not in envs_src
    assert "VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK" not in envs_src


def test_validate_bs2_config_fail_fast_checks(monkeypatch):
    _clear_bs2_envs(monkeypatch)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setattr(
        bs2, "load_ivcore11_kernels", lambda strict=False: SimpleNamespace()
    )

    def make_cfg(**overrides):
        p = dict(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=8,
            enable_expert_parallel=True,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        )
        p.update(overrides.get("parallel", {}))
        return SimpleNamespace(
            parallel_config=SimpleNamespace(**p),
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    hidden_size=overrides.get("hidden_size", 5120),
                    hc_mult=overrides.get("hc_mult", 4),
                )
            ),
            cache_config=SimpleNamespace(
                cache_dtype=overrides.get("cache_dtype", "bfloat16")
            ),
            speculative_config=SimpleNamespace(
                num_speculative_tokens=overrides.get("n_spec", 5)
            ),
        )

    bs2.validate_bs2_config(make_cfg())
    with pytest.raises(ValueError, match="TP=2, PP=1, DP=8"):
        bs2.validate_bs2_config(make_cfg(parallel={"pipeline_parallel_size": 2}))
    with pytest.raises(ValueError, match="DCP=1"):
        bs2.validate_bs2_config(make_cfg(parallel={"decode_context_parallel_size": 2}))
    with pytest.raises(ValueError, match="bfloat16"):
        bs2.validate_bs2_config(make_cfg(cache_dtype="fp8_e4m3"))
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        bs2.validate_bs2_config(make_cfg(n_spec=8))

    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore30")
    with pytest.raises(RuntimeError, match="ivcore11"):
        bs2.validate_bs2_config(make_cfg())


def test_router_3tier_pruning_and_vl_image_guards(monkeypatch):
    _clear_bs2_envs(monkeypatch)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_CORE_MIN_K", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_CORE_THRESH", "0.19")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_DEEP_MIN_K", "2")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_DEEP_THRESH", "0.22")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_MID_MIN_K", "3")
    monkeypatch.setenv("VLLM_ILU_DSV41_ROUTER_MID_THRESH", "0.17")

    assert bs2_router._resolve_prune_params("model.layers.0.ffn") == (6, 0.0)
    assert bs2_router._resolve_prune_params("model.layers.1.ffn") == (6, 0.0)
    assert bs2_router._resolve_prune_params("model.layers.3.ffn") == (3, 0.17)
    assert bs2_router._resolve_prune_params("model.layers.6.ffn") == (2, 0.22)
    assert bs2_router._resolve_prune_params("model.layers.20.ffn") == (1, 0.19)
    assert bs2_router._resolve_prune_params("model.layers.33.ffn") == (2, 0.22)
    assert bs2_router._resolve_prune_params("model.layers.36.ffn") == (3, 0.17)
    assert bs2_router._resolve_prune_params("model.layers.37.ffn") == (6, 0.0)
    assert bs2_router._resolve_prune_params("model.layers.39.ffn") == (6, 0.0)

    # VL multimodal guard must inspect ilu_v41_has_image_tokens (not nonexistent has_v41_image_tokens).
    # Verify on CPU via mocked CUDA check: non-CUDA returns None cleanly first,
    # and we test the VL attribute check directly when tensors are rejected only at VL.
    fake_t = SimpleNamespace(
        shape=(12, 5120),
        dtype=torch.bfloat16,
        is_cuda=True,
        device=torch.device("cpu"),
        is_contiguous=lambda: True,
    )
    gate = SimpleNamespace(
        weight=SimpleNamespace(
            shape=(384, 5120),
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
            is_contiguous=lambda: True,
        ),
        bias=None,
    )
    bias_t = SimpleNamespace(
        shape=(384,),
        dtype=torch.float32,
        device=torch.device("cpu"),
        is_contiguous=lambda: True,
    )
    router = SimpleNamespace(
        renormalize=True,
        routed_scaling_factor=1.5,
        _hash_indices_table=None,
        e_score_correction_bias=bias_t,
        bias_vl=None,
    )
    called = []
    monkeypatch.setattr(
        bs2_router, "load_ivcore11_kernels", lambda: called.append(1) or None
    )
    # Image tokens present -> returns None BEFORE even loading kernels.
    assert (
        bs2_router.try_fused_gate_route(
            fake_t,
            gate,
            router,
            SimpleNamespace(ilu_v41_has_image_tokens=True),
            "model.layers.10.ffn",
        )
        is None
    )
    assert called == []
    assert (
        bs2_router.try_fused_gate_route(
            fake_t,
            gate,
            router,
            SimpleNamespace(ilu_v41_image_token_pred=torch.zeros(12, dtype=torch.bool)),
            "model.layers.10.ffn",
        )
        is None
    )
    assert called == []
    # bias_vl present without input_ids -> must fall back.
    router_vl = SimpleNamespace(**vars(router))
    router_vl.bias_vl = bias_t
    assert (
        bs2_router.try_fused_gate_route(
            fake_t,
            gate,
            router_vl,
            SimpleNamespace(ilu_v41_has_image_tokens=False),
            "model.layers.10.ffn",
            input_ids=None,
        )
        is None
    )
    assert called == []


def test_direct_wob_reset_layer_and_pad_n_guard(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    wob = object.__new__(bs2_mhc.DirectWobPost)
    wob._closed = False
    wob.enabled_layer = 3
    wob.pending_layer = 3
    wob.arena = SimpleNamespace(device=torch.device("cpu"))
    wob.output_addr = 12345

    # reset_layer clears both markers (preventing exception poisoning).
    wob.reset_layer()
    assert wob.enabled_layer is None
    assert wob.pending_layer is None

    res = torch.zeros((12, 4, 5120), dtype=torch.bfloat16)
    post = torch.zeros((12, 4), dtype=torch.float32)
    comb = torch.zeros((12, 4, 4), dtype=torch.float32)

    # Positive control: unpadded wo_b (n == pad_n == 5120) enables direct_wob.
    good_linear = SimpleNamespace(
        scheme=SimpleNamespace(
            gemm_info=SimpleNamespace(get_n=lambda: 5120, get_pad_n=lambda: 5120)
        )
    )
    wob.begin(5, res, post, comb, wo_b_linear=good_linear)
    assert wob.enabled_layer == 5

    # Negative control: padded wo_b (pad_n != 5120) must not enable direct_wob.
    bad_linear = SimpleNamespace(
        scheme=SimpleNamespace(
            gemm_info=SimpleNamespace(get_n=lambda: 5120, get_pad_n=lambda: 5184)
        )
    )
    wob.begin(5, res, post, comb, wo_b_linear=bad_linear)
    assert wob.enabled_layer is None


def test_indexer_dcp_guard_and_bounds_checks(monkeypatch):
    _clear_bs2_envs(monkeypatch)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setattr(bs2_idx, "load_ivcore11_kernels", lambda: SimpleNamespace())

    # DCP > 1 must reject candidate_mqa_split_topk immediately.
    z = torch.zeros(1)
    assert (
        bs2_idx.try_candidate_mqa_split_topk(
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            max_q_len=6,
            max_kv_len=128,
            group=8,
            topk=512,
            dcp_world_size=2,
        )
        is False
    )

    # Empty candidate_gumbel returns empty tensor cleanly.
    empty = torch.empty((0, 64), dtype=torch.bfloat16)
    res = bs2_gumbel.gumbel_sample(
        empty,
        torch.empty((0,), dtype=torch.int32),
        torch.ones((1,), dtype=torch.float32),
        torch.zeros((1,), dtype=torch.int64),
        torch.empty((0,), dtype=torch.int64),
        apply_temperature=True,
        is_drafting=True,
    )
    assert res.shape == (0,) and res.dtype == torch.int64

    # Invalid lane_keys must raise ValueError.
    with pytest.raises(ValueError, match="lane_keys"):
        bs2_gumbel.gumbel_sample(
            torch.zeros((1, 64), dtype=torch.bfloat16),
            torch.zeros((1,), dtype=torch.int32),
            torch.ones((1,), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.int64),
            apply_temperature=True,
            is_drafting=True,
            lane_keys=torch.arange(16, dtype=torch.int32),
        )

    # Non-CUDA wo_a_tp2 returns None cleanly.
    assert (
        bs2_attn.try_woa_tp2(
            torch.zeros((4, 12, 4096), dtype=torch.int8),
            torch.ones((4, 12), dtype=torch.float32),
            torch.zeros((4, 4096, 1024), dtype=torch.int8),
            torch.ones((4, 1024), dtype=torch.float32),
        )
        is None
    )


def test_target_lm_head_contract_prompt_logprobs_and_parity_sync(monkeypatch):
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def _fake_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    rt = bs2_rt.get_bs2_runtime()
    saved_active = rt.active
    saved_in_sample = rt.in_sample_logits
    saved_valid_t = rt.target_logits_valid_t
    saved_idx = rt.cur_logits_indices
    saved_sorted = rt.cur_sorted_indices
    saved_bufs = dict(rt.target_bufs)
    try:
        # Use genuine torch.Tensor subclasses with is_cuda=True so every
        # isinstance(t, torch.Tensor) check in runtime.py is actually exercised.
        hs = _fake_cuda(torch.zeros((2, 16), dtype=torch.bfloat16))
        good_w = _fake_cuda(torch.zeros((64, 16), dtype=torch.bfloat16))
        good_lm = SimpleNamespace(
            lm_head=SimpleNamespace(
                weight=good_w,
                bias=None,
                weight_scale=None,
                dtype=torch.bfloat16,
            ),
            logits_processor=SimpleNamespace(
                scale=1.0, soft_cap=None, logits_as_input=False
            ),
        )
        assert bs2_rt._target_lm_head_contract_ok(good_lm, hs) is True

        # 1. prompt_logprobs guard: with identical valid buffers + indices,
        # in_sample_logits=True consumes precomputed local_out while
        # in_sample_logits=False returns None.
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        local_out = torch.arange(12 * 64, dtype=torch.bfloat16).view(12, 64)
        buf_key = (0, 12, 64, 16, torch.bfloat16)
        rt.active = True
        rt.cur_sorted_indices = None
        rt.cur_logits_indices = torch.tensor([3, 7], dtype=torch.int64)
        rt.target_bufs[buf_key] = {"local_out": local_out}

        rt.in_sample_logits = False
        rt.target_logits_valid_t = 12
        assert (
            bs2_rt.consume_precomputed_target_local_logits(good_lm, hs, local_only=True)
            is None
        )

        rt.in_sample_logits = True
        rt.target_logits_valid_t = 12
        consumed = bs2_rt.consume_precomputed_target_local_logits(
            good_lm, hs, local_only=True
        )
        assert consumed is not None
        assert torch.equal(consumed, local_out.index_select(0, rt.cur_logits_indices))
        assert rt.target_logits_valid_t == 0

        # 2. _target_lm_head_contract_ok rejects bias / FP8 / scale != 1.0 / soft_cap / logits_as_input.
        for bad_lm in (
            SimpleNamespace(
                lm_head=SimpleNamespace(
                    weight=good_w,
                    bias=torch.zeros(64),
                    weight_scale=None,
                    dtype=torch.bfloat16,
                ),
                logits_processor=None,
            ),
            SimpleNamespace(
                lm_head=SimpleNamespace(
                    weight=good_w,
                    bias=None,
                    weight_scale=torch.ones(64),
                    dtype=torch.bfloat16,
                ),
                logits_processor=None,
            ),
            SimpleNamespace(
                lm_head=SimpleNamespace(
                    weight=good_w, bias=None, weight_scale=None, dtype=torch.bfloat16
                ),
                logits_processor=SimpleNamespace(
                    scale=0.5, soft_cap=None, logits_as_input=False
                ),
            ),
            SimpleNamespace(
                lm_head=SimpleNamespace(
                    weight=good_w, bias=None, weight_scale=None, dtype=torch.bfloat16
                ),
                logits_processor=SimpleNamespace(
                    scale=1.0, soft_cap=30.0, logits_as_input=False
                ),
            ),
            SimpleNamespace(
                lm_head=SimpleNamespace(
                    weight=good_w, bias=None, weight_scale=None, dtype=torch.bfloat16
                ),
                logits_processor=SimpleNamespace(
                    scale=1.0, soft_cap=None, logits_as_input=True
                ),
            ),
            # BF16 lm_head.weight (no .dtype attr) + FP32 LogitsProcessor.head_dtype MUST reject.
            SimpleNamespace(
                lm_head=SimpleNamespace(weight=good_w, bias=None, weight_scale=None),
                logits_processor=SimpleNamespace(
                    head_dtype=torch.float32,
                    scale=1.0,
                    soft_cap=None,
                    logits_as_input=False,
                ),
            ),
        ):
            assert bs2_rt._target_lm_head_contract_ok(bad_lm, hs) is False

        # Positive control: BF16 lm_head.weight + head_dtype in (None, bf16) passes.
        for ok_hd in (None, torch.bfloat16):
            ok_lm = SimpleNamespace(
                lm_head=SimpleNamespace(weight=good_w, bias=None, weight_scale=None),
                logits_processor=SimpleNamespace(
                    head_dtype=ok_hd,
                    scale=1.0,
                    soft_cap=None,
                    logits_as_input=False,
                ),
            )
            assert bs2_rt._target_lm_head_contract_ok(ok_lm, hs) is True

        # Draft logits_processor contract rejects FP32 head_dtype, scale != 1, soft_cap, logits_as_input.
        for bad_draft_lp in (
            SimpleNamespace(
                head_dtype=torch.float32,
                scale=1.0,
                soft_cap=None,
                logits_as_input=False,
            ),
            SimpleNamespace(
                head_dtype=None, scale=0.5, soft_cap=None, logits_as_input=False
            ),
            SimpleNamespace(
                head_dtype=None, scale=1.0, soft_cap=30.0, logits_as_input=False
            ),
            SimpleNamespace(
                head_dtype=None, scale=1.0, soft_cap=None, logits_as_input=True
            ),
        ):
            bad_draft = SimpleNamespace(
                lm_head=SimpleNamespace(weight=good_w, bias=None, weight_scale=None),
                logits_processor=bad_draft_lp,
            )
            assert bs2_rt._draft_logits_processor_contract_ok(bad_draft) is False
            # Socket-8 rejects BEFORE any collective call when draft contract fails.
            fake_spec = SimpleNamespace(model=bad_draft, num_speculative_steps=5)
            assert (
                bs2_rt._run_socket8_markov(fake_spec, 2, hs, SimpleNamespace()) is False
            )
        good_draft = SimpleNamespace(
            lm_head=SimpleNamespace(weight=good_w, bias=None, weight_scale=None),
            logits_processor=SimpleNamespace(
                head_dtype=torch.bfloat16,
                scale=1.0,
                soft_cap=None,
                logits_as_input=False,
            ),
        )
        assert bs2_rt._draft_logits_processor_contract_ok(good_draft) is True

        # 3. Same-parity producer sync broadcasts only the missing slot; single-req
        # batches (len==1) need no broadcast because do_swap routes r0 to r0&1.
        bcast_calls: list[tuple[int, int]] = []
        monkeypatch.setattr(
            "vllm.distributed.get_tp_group",
            lambda: SimpleNamespace(
                world_size=2, ranks=[10, 11], device_group="tp_dev"
            ),
        )
        monkeypatch.setattr(
            torch.distributed,
            "broadcast",
            lambda tensor, src, group: bcast_calls.append((int(tensor[0].item()), src)),
        )
        draft_logits = torch.arange(4, dtype=torch.float32).unsqueeze(-1)
        spec = SimpleNamespace(draft_logits=draft_logits)
        bs2_rt._sync_same_parity_draft_logits_after_propose(spec, [0])
        bs2_rt._sync_same_parity_draft_logits_after_propose(spec, [1])
        assert bcast_calls == []

        # Different parity [0, 1] -> no broadcast.
        bs2_rt._sync_same_parity_draft_logits_after_propose(spec, [0, 1])
        assert bcast_calls == []

        # Same even parity [0, 2] -> owner_tp=0 needs slot 2 from TP1 (rank 11).
        bs2_rt._sync_same_parity_draft_logits_after_propose(spec, [0, 2])
        assert bcast_calls == [(2, 11)]

        # Same odd parity [1, 3] -> owner_tp=1 needs slot 1 from TP0 (rank 10).
        bcast_calls.clear()
        bs2_rt._sync_same_parity_draft_logits_after_propose(spec, [1, 3])
        assert bcast_calls == [(1, 10)]
    finally:
        rt.active = saved_active
        rt.in_sample_logits = saved_in_sample
        rt.target_logits_valid_t = saved_valid_t
        rt.cur_logits_indices = saved_idx
        rt.cur_sorted_indices = saved_sorted
        rt.target_bufs.clear()
        rt.target_bufs.update(saved_bufs)


def test_sampling_guard_rejects_non_bf16_and_cpu(monkeypatch):
    _clear_bs2_envs(monkeypatch)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(gpu=torch.ones(4)),
            top_p=SimpleNamespace(gpu=torch.full((4,), 0.95)),
        )
    )
    assert (
        bs2_sampling.try_bf16_smem_top_p(
            sampler,
            torch.zeros((2, 128), dtype=torch.float32),
            torch.zeros((2,), dtype=torch.int32),
        )
        is None
    )
    assert (
        bs2_sampling.try_bf16_smem_top_p(
            sampler,
            torch.zeros((2, 128), dtype=torch.bfloat16),
            torch.zeros((2,), dtype=torch.int32),
        )
        is None
    )


@requires_corex11
def test_bs2_sampling_high_water_workspace_on_gpu(
    monkeypatch, require_dsv41_kernels_ivcore11
):
    _clear_bs2_envs(monkeypatch)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    dev = torch.device("cuda:0")
    bs2_sampling.release_sampling_workspaces()
    try:
        bs2_sampling.preallocate_sampling_workspace(dev, 12)
        gen = torch.Generator(device=dev).manual_seed(7)
        logits = (
            torch.randn((4, 1024), dtype=torch.bfloat16, device=dev, generator=gen)
            * 2.0
        )
        # Non-identity idx mapping + distinct per-request temperature & top_p.
        idx = torch.tensor([2, 0, 3, 1], dtype=torch.int32, device=dev)
        temps = torch.tensor([0.7, 1.0, 1.3, 0.5], dtype=torch.float32, device=dev)
        top_ps = torch.tensor([0.8, 0.9, 0.95, 0.5], dtype=torch.float32, device=dev)
        sampler = SimpleNamespace(
            sampling_states=SimpleNamespace(
                temperature=SimpleNamespace(gpu=temps),
                top_p=SimpleNamespace(gpu=top_ps),
            )
        )
        out = bs2_sampling.try_bf16_smem_top_p(sampler, logits, idx)
        assert out is not None and out.shape == (4, 1024) and out.dtype == torch.float32
        # Verify numerical parity against exact FP32 reference per row.
        for r in range(4):
            req = int(idx[r].item())
            scaled = logits[r].float() / temps[req]
            probs = torch.softmax(scaled, dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_p, dim=-1)
            keep_sorted = (cum - sorted_p) < top_ps[req]
            keep_sorted[0] = True
            keep = torch.zeros_like(keep_sorted)
            keep[sorted_idx] = keep_sorted
            ref = torch.where(keep, scaled, torch.full_like(scaled, float("-inf")))
            kept_mask = torch.isfinite(out[r])
            assert kept_mask.any()
            torch.testing.assert_close(
                out[r][kept_mask], scaled[kept_mask], rtol=1e-4, atol=1e-4
            )
            # Kept probability mass must meet or exceed top_p (exact nucleus cut).
            assert (
                float(probs[kept_mask].sum().item()) >= float(top_ps[req].item()) - 1e-4
            )
            # Unmasked positions must closely match FP32 reference (within tie tolerance).
            mismatch = (kept_mask != keep).sum().item()
            assert mismatch <= 2, f"row {r}: unexpected top-p cut mismatch={mismatch}"
            del ref
        # Single high-water entry per device (no unbounded (device, rows) dict).
        assert len(bs2_sampling._HIGH_WATER) == 1
        assert bs2_sampling._HIGH_WATER[0][0] == 12

        # Also verify 12-row BS2 5-step decode hits SMEM top-p directly through
        # ModelState._wrap_sampler_bf16_smem_top_p even when BF16_SORT/HIST=0.
        import numpy as np

        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import (
            model_state as iv11_ms,
        )

        monkeypatch.setenv("VLLM_ILU_TOP_P_BF16_SORT", "0")
        monkeypatch.setenv("VLLM_ILU_TOP_P_BF16_HIST", "0")
        logits12 = (
            torch.randn((12, 1024), dtype=torch.bfloat16, device=dev, generator=gen)
            * 2.0
        )
        exp_idx12 = torch.tensor([0] * 6 + [1] * 6, dtype=torch.int32, device=dev)
        idx_np2 = np.array([0, 1], dtype=np.int32)
        temps2 = torch.tensor([0.8, 1.0], dtype=torch.float32, device=dev)
        top_ps2 = torch.tensor([0.9, 0.95], dtype=torch.float32, device=dev)
        fallback_called = False

        def _fail_fallback(*args, **kwargs):
            nonlocal fallback_called
            fallback_called = True
            raise AssertionError("12-row BS2 decode must hit SMEM top-p, not fallback")

        wrapped_sampler = SimpleNamespace(
            logitsprocs=SimpleNamespace(all=()),
            needs_logits_processing=np.array([True, True], dtype=bool),
            sampling_states=SimpleNamespace(
                vocab_size=1024,
                temperature=SimpleNamespace(
                    gpu=temps2, np=np.array([0.8, 1.0], dtype=np.float32)
                ),
                min_p=SimpleNamespace(np=np.array([0.0, 0.0], dtype=np.float32)),
                top_k=SimpleNamespace(np=np.array([1024, 1024], dtype=np.int32)),
                top_p=SimpleNamespace(
                    gpu=top_ps2, np=np.array([0.9, 0.95], dtype=np.float32)
                ),
            ),
            apply_sampling_params=_fail_fallback,
        )
        monkeypatch.setattr(
            bs2_sampling, "can_skip_logits_processors", lambda s, idx: True
        )
        iv11_ms.IluDeepseekV41ModelState._wrap_sampler_bf16_smem_top_p(wrapped_sampler)
        out12 = wrapped_sampler.apply_sampling_params(
            logits12,
            exp_idx12,
            torch.tensor([0, 1], dtype=torch.int32, device=dev),
            idx_np2,
            None,
            None,
            None,
            None,
            skip_top_k_top_p=False,
        )
        assert not fallback_called
        assert out12.shape == (12, 1024) and out12.dtype == torch.float32
        assert torch.isfinite(out12).any(dim=-1).all()
    finally:
        bs2_sampling.release_sampling_workspaces()


@requires_corex11
def test_mhc_collapse_boundary_records_event_on_exception_and_record_stream(
    monkeypatch, require_dsv41_kernels_ivcore11
):
    dev = torch.device("cuda:0")
    bs2_mhc.preallocate_mhc_side_stream(dev)
    try:
        gen = torch.Generator(device=dev).manual_seed(13)
        x = torch.randn((12, 4, 5120), dtype=torch.bfloat16, device=dev, generator=gen)
        pre = torch.randn((12, 4), dtype=torch.float32, device=dev, generator=gen)
        sqr = torch.ones((12,), dtype=torch.float32, device=dev)
        nw = torch.ones((5120,), dtype=torch.bfloat16, device=dev)

        # Simulate capturing check so start() executes on the side stream.
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        wait_events: list[Any] = []
        real_cur = torch.cuda.current_stream(dev)
        orig_wait = real_cur.wait_event

        def _spy_wait(ev):
            wait_events.append(ev)
            return orig_wait(ev)

        monkeypatch.setattr(real_cur, "wait_event", _spy_wait)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: real_cur)
        boundary = bs2_mhc.MhcCollapseBoundary()
        with pytest.raises(RuntimeError, match="boom"):
            boundary.start(
                Mock(side_effect=RuntimeError("boom")),
                x,
                pre,
                sqr,
                nw,
                1e-6,
            )
        # start() itself MUST wait on the forked side stream before propagating
        # the exception (callers never assign boundary when start() raises).
        assert len(wait_events) == 1
        assert boundary._done is None
    finally:
        bs2_mhc.release_mhc_side_streams()


def test_w8a8_scheme_lookup_supports_online_quant_method():
    sentinel = object()
    assert bs2_idx._w8a8_scheme(SimpleNamespace(scheme=sentinel)) is sentinel
    assert (
        bs2_idx._w8a8_scheme(
            SimpleNamespace(quant_method=SimpleNamespace(scheme=sentinel))
        )
        is sentinel
    )
    assert bs2_idx._w8a8_scheme(SimpleNamespace()) is None


def test_bs2_indexer_reads_kv_cache_scales_and_dec_max_kv_len(monkeypatch):
    _clear_bs2_envs(monkeypatch)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")

    import vllm.distributed as vllm_dist
    import vllm.forward_context as fc_mod

    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepseekV32IndexerMetadata,
    )

    scales_sentinel = torch.ones((4, 64), dtype=torch.float32)
    dec = SimpleNamespace(
        requires_padding=False,
        max_context_len=32768,
        max_kv_len=32768,
        max_q_len=6,
        block_table=torch.zeros((2, 512), dtype=torch.int32),
        cu_seqlen_ks=torch.zeros((12,), dtype=torch.int32),
        cu_seqlen_ke=torch.zeros((12,), dtype=torch.int32),
        cu_seqlens_kv=torch.zeros((3,), dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 6, 12], dtype=torch.int32),
        valid_lens=torch.zeros((12,), dtype=torch.int32),
    )
    md = IluDeepseekV32IndexerMetadata.__new__(IluDeepseekV32IndexerMetadata)
    md.num_prefills = 0
    md.num_decodes = 2
    md.num_decode_tokens = 12
    md.decode = dec

    captured: dict[str, object] = {}

    def _fake_split(*args, **kwargs):
        captured["scales"] = args[4]
        captured["max_kv_len"] = kwargs["max_kv_len"]
        return True

    monkeypatch.setattr(bs2_idx, "try_candidate_mqa_split_topk", _fake_split)
    monkeypatch.setattr(
        vllm_dist, "get_dcp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(
        fc_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"idx0": md}),
    )

    cls = bs2_idx.Bs2SparseAttnIndexer.build_cls()
    inst = cls.__new__(cls)
    torch.nn.Module.__init__(inst)
    inst.k_cache = SimpleNamespace(
        prefix="idx0",
        split_indexer=True,
        kv_cache=torch.zeros((4, 64, 128), dtype=torch.uint8),
        kv_cache_scales=scales_sentinel,
    )
    inst.skip_k_cache_insert = True
    inst.candidate_blocks = torch.zeros((12, 2048), dtype=torch.int32)
    inst.candidate_write = False
    inst.candidate_block_size = 8
    inst.topk_indices_buffer = torch.full((12, 512), -1, dtype=torch.int32)
    inst.topk_tokens = 512
    inst.max_model_len = 262144

    out = inst.forward_cuda(
        torch.zeros((12, 5120), dtype=torch.bfloat16),
        torch.zeros((12, 32, 128), dtype=torch.int8),
        None,
        torch.ones((12, 32), dtype=torch.float32),
    )
    assert out is inst.topk_indices_buffer
    assert captured["scales"] is scales_sentinel
    assert captured["max_kv_len"] == 32768


def test_runtime_records_s8_parity_graphs_weakref_and_clears_on_shutdown():
    import gc

    class _DummyMgr:
        pass

    rt = bs2_rt.Bs2RuntimeState()
    rt.active = True
    mgr1 = _DummyMgr()
    rt.record_target_graph(mgr1, "desc_t12")
    rt.record_s8_parity_graph(mgr1, "desc_bs2")
    rt.last_s8_parity_used = True
    assert rt.has_target_graph(mgr1, "desc_t12") is True
    assert rt.has_s8_parity_graph(mgr1, "desc_bs2") is True

    # Destroying temporary manager (as in profile_cudagraph_memory) evicts entries
    # so a new manager never collides via recycled id() addresses.
    del mgr1
    gc.collect()
    mgr2 = _DummyMgr()
    assert rt.has_target_graph(mgr2, "desc_t12") is False
    assert rt.has_s8_parity_graph(mgr2, "desc_bs2") is False

    rt.record_s8_parity_graph(mgr2, "desc_bs2")
    rt.shutdown()
    assert rt.has_s8_parity_graph(mgr2, "desc_bs2") is False
    assert rt.last_s8_parity_used is False


def test_dspark_ll_decode_default_off_and_rebind_and_v4_registry_guards(monkeypatch):
    from dataclasses import replace

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEWeights,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 import (
        IxMMW4A8Backend,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
        IxmmLLLayerState,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2.replica import (
        rebind_layer_weights,
        register_v4_weight,
    )

    monkeypatch.delenv("VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK", raising=False)
    assert bs2.bs2_dspark_ixmm_ll_decode_enabled() is False
    # Kept out of global envs.py readers so default compile_factors() stay untouched.
    assert "VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK" not in (
        ilu_envs._ILU_CANONICAL_ONLY_ENV_VARS
    )

    # register_v4_weight rejects CPU / invalid tensors.
    with pytest.raises(ValueError, match="CUDA"):
        register_v4_weight(
            torch.zeros((24, 8, 8), dtype=torch.int8),
            torch.ones((24, 16), dtype=torch.float32),
        )

    spec = IxMMW4A8Backend.get_weight_spec("NN")
    p13 = torch.nn.Parameter(
        torch.zeros((24, 8, 8), dtype=torch.int8), requires_grad=False
    )
    loader_sentinel = object()
    p13.weight_loader = loader_sentinel
    p2 = torch.nn.Parameter(
        torch.zeros((24, 8, 8), dtype=torch.int8), requires_grad=False
    )
    s13 = torch.ones((24, 16), dtype=torch.float32)
    s2 = torch.ones((24, 16), dtype=torch.float32)

    base = MoEWeights(spec, p13, s13, p2, s2)
    fe_std = SimpleNamespace(weights=base)
    fe_batched = SimpleNamespace(weights=replace(base))
    method = SimpleNamespace(
        _runtime_weights=base,
        moe_kernel=SimpleNamespace(fused_experts=fe_std),
    )
    wrapper = SimpleNamespace(moe_kernel=SimpleNamespace(fused_experts=fe_batched))
    layer = SimpleNamespace(
        w13_weight=p13,
        w2_weight=p2,
        _ilu_ixmm_ll_nvsm_weights=replace(base),
    )
    state = IxmmLLLayerState(
        runtime=None,  # type: ignore[arg-type]
        compute=None,  # type: ignore[arg-type]
        weights=base,
        v4_packed=True,
    )

    old_ptr = p13.data_ptr()
    w28 = torch.ones((28, 8, 8), dtype=torch.int8)
    layer.w13_weight.data = w28[:24]
    new_state = rebind_layer_weights(
        layer,
        state,
        owner_method=method,
        quant_wrapper=wrapper,
        w13_weight=layer.w13_weight,
        old_w13_ptr=old_ptr,
    )
    assert layer.w13_weight is p13
    assert layer.w13_weight.weight_loader is loader_sentinel
    assert layer._ilu_ixmm_ll_state is new_state
    for w in (
        new_state.weights,
        method._runtime_weights,
        layer._ilu_ixmm_ll_nvsm_weights,
        fe_std.weights,
        fe_batched.weights,
    ):
        assert w.w13_weight.data_ptr() == w28.data_ptr()
        assert w.w13_weight.shape == (24, 8, 8)


def test_replica_plan_validation_pair_routes_and_close_cleanup(monkeypatch):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import replica as bs2_rep

    good_plan = {
        "layers": [1],
        "plans": {
            "1": {
                "copies": [[0, 1] for _ in range(16)],
                "table": [19] + [0] * (384 + 16 * 19),
            }
        },
    }
    assert bs2_rep._validate_plan(good_plan, {1}) is True
    # Missing layer key / >4 copies / out-of-range expert id / bad CSR table rejected.
    assert bs2_rep._validate_plan(good_plan, {1, 2}) is False
    bad_copies = {
        "layers": [1],
        "plans": {
            "1": {
                "copies": [[0, 1, 2, 3, 4] for _ in range(16)],
                "table": [0] * 385,
            }
        },
    }
    assert bs2_rep._validate_plan(bad_copies, {1}) is False
    bad_expert = {
        "layers": [1],
        "plans": {"1": {"copies": [[384] for _ in range(16)], "table": [0] * 385}},
    }
    assert bs2_rep._validate_plan(bad_expert, {1}) is False

    # CSR inventory length & levels contract (matches replica_planner.cu):
    for bad_tbl in (
        [0] * 384,  # too short (< 385)
        [-1] + [0] * 384,  # negative levels
        [2] + [0] * (384 + 16 * 2 - 1),  # 385 + 16 * levels > len(table)
    ):
        bad_csr = {
            "layers": [1],
            "plans": {"1": {"copies": [[0] for _ in range(16)], "table": bad_tbl}},
        }
        assert bs2_rep._validate_plan(bad_csr, {1}) is False

    # int32 table bounds: exact min/max accepted (at index 1), out-of-range rejected.
    for val, expected in (
        (-(1 << 31), True),
        ((1 << 31) - 1, True),
        (-(1 << 31) - 1, False),
        (1 << 31, False),
    ):
        tbl = [0] * 385
        tbl[1] = val
        tbl_plan = {
            "layers": [1],
            "plans": {"1": {"copies": [[0] for _ in range(16)], "table": tbl}},
        }
        assert bs2_rep._validate_plan(tbl_plan, {1}) is expected

    # _pack_pair_routes slices exact right chunk and rejects out-of-bounds chunks.
    full_ids = torch.arange(10 * 6, dtype=torch.int32).view(10, 6)
    padded = torch.zeros((12, 6), dtype=torch.int32)
    out = bs2_rep._pack_pair_routes(full_ids, (4, 3), padded)
    assert torch.equal(out[:4], full_ids[:4])
    assert torch.equal(out[4:6], torch.full((2, 6), -1, dtype=torch.int32))
    assert torch.equal(out[6:9], full_ids[4:7])
    assert torch.equal(out[9:12], torch.full((3, 6), -1, dtype=torch.int32))
    with pytest.raises(ValueError, match="Invalid pair route chunks"):
        bs2_rep._pack_pair_routes(full_ids, (7, 2), padded)
    with pytest.raises(ValueError, match="Invalid pair route chunks"):
        bs2_rep._pack_pair_routes(full_ids, (6, 5), padded)

    # ReplicaArena.close clears all views and respects collective flag.
    freed: list[int] = []
    arena = object.__new__(bs2_rep.ReplicaArena)
    arena._closed = False
    arena._device = torch.device("cpu")
    arena.addr = 0x1000
    arena.comm = SimpleNamespace(shmem_free=lambda addr: freed.append(addr))
    arena.base = torch.zeros(8)
    arena.dw = arena.base
    arena.cw = arena.base
    arena.mail = arena.base
    arena.close(collective=False)
    assert freed == []
    assert (
        arena.base is None
        and arena.dw is None
        and arena.cw is None
        and arena.mail is None
    )
    assert arena.addr == 0

    arena2 = object.__new__(bs2_rep.ReplicaArena)
    arena2._closed = False
    arena2._device = torch.device("cpu")
    arena2.addr = 0x2000
    arena2.comm = SimpleNamespace(shmem_free=lambda addr: freed.append(addr))
    arena2.base = arena2.dw = arena2.cw = arena2.mail = torch.zeros(8)
    arena2.close(collective=True)
    assert freed == [0x2000]
    assert arena2.base is None and arena2.addr == 0


def test_validate_bs2_config_rejects_v1_runner(monkeypatch):
    _clear_bs2_envs(monkeypatch)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setattr(
        bs2, "load_ivcore11_kernels", lambda strict=False: SimpleNamespace()
    )
    cfg = SimpleNamespace(
        use_v2_model_runner=False,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=8,
            enable_expert_parallel=True,
        ),
    )
    with pytest.raises(ValueError, match="use_v2_model_runner"):
        bs2.validate_bs2_config(cfg)


@requires_corex11
def test_candidate_gumbel_gpu_clamps_u1_safe_lane_keys_noncontig_and_padding():
    dev = torch.device("cuda:0")
    try:
        # 1. Exact reproducer & large-vocab finite noise check (u == 1.0 never -> -inf).
        vocab = 4096
        logits = torch.zeros((2, vocab), dtype=torch.bfloat16, device=dev)
        logits[0, 3014] = 100.0
        logits[1, 123] = 100.0
        idx = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        temps = torch.tensor([1.0, 1.0], dtype=torch.float32, device=dev)
        seeds = torch.tensor([198, 42], dtype=torch.int64, device=dev)
        pos = torch.tensor([0, 5], dtype=torch.int64, device=dev)
        lanes = torch.arange(64, dtype=torch.int32, device=dev)

        out_explicit = bs2_gumbel.gumbel_sample(
            logits, idx, temps, seeds, pos, True, False, lane_keys=lanes
        )
        out_default = bs2_gumbel.gumbel_sample(
            logits, idx, temps, seeds, pos, True, False, lane_keys=None
        )
        assert out_explicit.tolist() == [3014, 123]
        assert out_default.tolist() == [3014, 123]

        # 2. Equal logits with lane_keys=None vs explicit arange(64) must agree bit-for-bit.
        flat_logits = torch.zeros((4, 8192), dtype=torch.bfloat16, device=dev)
        idx4 = torch.arange(4, dtype=torch.int32, device=dev)
        temps4 = torch.ones((4,), dtype=torch.float32, device=dev)
        seeds4 = torch.tensor([198, 7, 13, 99], dtype=torch.int64, device=dev)
        pos4 = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=dev)
        a = bs2_gumbel.gumbel_sample(
            flat_logits, idx4, temps4, seeds4, pos4, True, True, lane_keys=lanes
        )
        b = bs2_gumbel.gumbel_sample(
            flat_logits, idx4, temps4, seeds4, pos4, True, True, lane_keys=None
        )
        assert torch.equal(a, b)

        # 3. FP64 path finite & selects dominant logit (including non-multiple-of-1024 vocab & negative logits).
        out_fp64 = bs2_gumbel.gumbel_sample(
            logits, idx, temps, seeds, pos, True, False, use_fp64=True
        )
        assert out_fp64.tolist() == [3014, 123]
        neg_logits = torch.full((2, 3500), -50.0, dtype=torch.bfloat16, device=dev)
        neg_logits[0, 3014] = -1.0
        neg_logits[1, 2500] = -2.0
        out_fp64_neg = bs2_gumbel.gumbel_sample(
            neg_logits, idx, temps, seeds, pos, True, False, use_fp64=True
        )
        assert out_fp64_neg.tolist() == [3014, 2500]

        # 4. Non-contiguous stride(-1) != 1 logits handled cleanly (e.g. [:, ::2]).
        wide = torch.zeros((1, 512), dtype=torch.bfloat16, device=dev)
        wide[0, 200] = 50.0  # becomes index 100 after [:, ::2]
        strided = wide[:, ::2]
        assert strided.stride(-1) == 2
        out_strided = bs2_gumbel.gumbel_sample(
            strided,
            torch.tensor([0], dtype=torch.int32, device=dev),
            torch.tensor([0.0], dtype=torch.float32, device=dev),
            torch.tensor([0], dtype=torch.int64, device=dev),
            torch.tensor([0], dtype=torch.int64, device=dev),
            apply_temperature=False,
            is_drafting=False,
        )
        assert out_strided.tolist() == [100]

        # 5. -1 padding row never writes into logits_cache; non-unit cache stride raises.
        cache = torch.full((2, 2, vocab), -7.0, dtype=torch.bfloat16, device=dev)
        bs2_gumbel.gumbel_sample(
            logits,
            torch.tensor([0, -1], dtype=torch.int32, device=dev),
            temps,
            seeds,
            pos,
            True,
            True,
            logits_cache=cache,
            logits_cache_col=torch.tensor([1, 1], dtype=torch.int32, device=dev),
        )
        assert float(cache[0, 1, 3014].item()) == 100.0
        assert torch.all(cache[1, 1] == -7.0)
        with pytest.raises(ValueError, match="logits_cache"):
            bs2_gumbel.gumbel_sample(
                strided,
                torch.tensor([0], dtype=torch.int32, device=dev),
                torch.tensor([1.0], dtype=torch.float32, device=dev),
                torch.tensor([0], dtype=torch.int64, device=dev),
                torch.tensor([0], dtype=torch.int64, device=dev),
                True,
                True,
                logits_cache=torch.zeros((1, 1, 512), dtype=torch.bfloat16, device=dev)[
                    :, :, ::2
                ],
                logits_cache_col=torch.tensor([0], dtype=torch.int32, device=dev),
            )
    finally:
        bs2_gumbel.release_default_lane_keys()


@requires_corex11
def test_mhc_final_collapse_norm_none_weight_and_v4_rebind_on_gpu(
    monkeypatch, require_dsv41_kernels_ivcore11
):
    from dataclasses import replace

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEWeights,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 import (
        IxMMW4A8Backend,
        invalidate_v4_weight,
        is_v4_weight,
        is_v4_weight_stale,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
        IxmmLLLayerState,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2.replica import (
        rebind_layer_weights,
        register_v4_weight,
    )

    _clear_bs2_envs(monkeypatch)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    dev = torch.device("cuda:0")

    # 1. Verify mhc_final_collapse_norm with norm_weight=None, aux_out=None (DSpark path).
    gen = torch.Generator(device=dev).manual_seed(29)
    x = torch.randn((12, 5120), dtype=torch.bfloat16, device=dev, generator=gen)
    residual = torch.randn(
        (12, 4, 5120), dtype=torch.bfloat16, device=dev, generator=gen
    )
    post = torch.rand((12, 4), dtype=torch.float32, device=dev, generator=gen)
    comb = torch.rand((12, 4, 4), dtype=torch.float32, device=dev, generator=gen)
    pre = torch.rand((12, 4), dtype=torch.float32, device=dev, generator=gen)
    fused = bs2_idx.try_mhc_final_collapse(
        x, residual, post, comb, pre, None, 1e-6, want_aux=False
    )
    assert fused is not None and fused[1] is None
    # FP32 reference matching mhc_final_collapse.cu / mhc.hc_post:
    # post_ref[t, o, k] = sum_i comb[t, i, o] * residual[t, i, k] + post[t, o] * x[t, k]
    post_ref = torch.einsum("tji,tjk->tik", comb, residual.float()) + (
        post.unsqueeze(-1) * x.float().unsqueeze(1)
    )
    ref = torch.einsum("ti,tik->tk", pre, post_ref).to(torch.bfloat16)
    torch.testing.assert_close(fused[0], ref, rtol=2e-2, atol=2e-2)
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import mhc as iv11_mhc

    ref_mhc = iv11_mhc.hc_pre(iv11_mhc.hc_post(x, residual, post, comb), pre)
    torch.testing.assert_close(fused[0], ref_mhc, rtol=2e-2, atol=2e-2)

    # 2. Verify CUDA register_v4_weight + rebind_layer_weights across Parameter.data swap.
    spec = IxMMW4A8Backend.get_weight_spec("NN")
    p13 = torch.nn.Parameter(
        torch.zeros((24, 64, 128), dtype=torch.int8, device=dev), requires_grad=False
    )
    p2 = torch.nn.Parameter(
        torch.zeros((24, 64, 128), dtype=torch.int8, device=dev), requires_grad=False
    )
    s13 = torch.ones((24, 256), dtype=torch.float32, device=dev)
    s2 = torch.ones((24, 256), dtype=torch.float32, device=dev)
    base = MoEWeights(spec, p13, s13, p2, s2)
    layer = SimpleNamespace(w13_weight=p13, w2_weight=p2)
    state = IxmmLLLayerState(
        runtime=None,  # type: ignore[arg-type]
        compute=None,  # type: ignore[arg-type]
        weights=replace(base),
        v4_packed=True,
    )
    old_ptr = p13.data_ptr()
    register_v4_weight(p13, s13)
    assert is_v4_weight(p13) is True
    try:
        w28 = torch.ones((28, 64, 128), dtype=torch.int8, device=dev)
        p13.data = w28[:24]
        rebind_layer_weights(layer, state, w13_weight=p13, old_w13_ptr=old_ptr)
        assert is_v4_weight(p13) is True
        assert is_v4_weight_stale(p13) is False
        assert p13.data_ptr() == w28.data_ptr()
    finally:
        invalidate_v4_weight(p13)


def test_model_state_dspark_ixmm_ll_decode_lifecycle_and_ordering(monkeypatch):
    import torch.distributed as dist
    from vllm import distributed as vllm_dist

    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_ixmm_ll_decode as ll_mod,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import (
        model_state as iv11_ms,
    )

    class IluDSparkV41DraftModel:
        pass

    class OtherDraftModel:
        pass

    events: list[tuple[str, Any]] = []
    ep_group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group="CPU_GRP")
    monkeypatch.setattr(vllm_dist, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(vllm_dist, "get_tp_group", lambda: "TP")
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(
        ll_mod,
        "prepare_model_decode",
        lambda model, ep, tp: events.append(("prepare_model_decode", model, ep, tp)),
    )
    monkeypatch.setattr(
        bs2_rt,
        "initialize_bs2_runtime",
        lambda runner: events.append(("initialize_bs2_runtime", runner)),
    )

    def make_runner(
        *,
        ep: bool = True,
        dp: int = 8,
        draft_model: Any = None,
        spec_method: str = "dspark",
    ):
        return SimpleNamespace(
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(
                    enable_expert_parallel=ep,
                    data_parallel_size=dp,
                ),
                speculative_config=SimpleNamespace(
                    method=spec_method,
                    use_dspark=lambda: spec_method == "dspark",
                ),
            ),
            speculator=SimpleNamespace(model=draft_model)
            if draft_model is not None
            else None,
            get_model=lambda: None,
        )

    draft = IluDSparkV41DraftModel()
    iv11_state = object.__new__(iv11_ms.IluDeepseekV41ModelState)

    # 1. BS2=1 + DSPARK=1: DSpark IXMM LL decode MUST run strictly BEFORE BS2 init.
    _clear_bs2_envs(monkeypatch)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK", "1")
    events.clear()
    runner = make_runner(draft_model=draft)
    iv11_state.on_model_loaded(runner)
    assert events == [
        ("prepare_model_decode", draft, ep_group, "TP"),
        ("initialize_bs2_runtime", runner),
    ]

    # 2. Standalone DSPARK=1 with BS2=0: MUST NOT be skipped by BS2 early return.
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "0")
    events.clear()
    iv11_state.on_model_loaded(runner)
    assert events == [("prepare_model_decode", draft, ep_group, "TP")]

    # 3. Full EP consensus: even when local rank is disabled (DSPARK=0 or missing
    #    draft), it MUST still enter all_gather_object; when peer disagrees, no
    #    rank enters prepare_model_decode (zero deadlock).
    vote_log: list[bool] = []

    def fake_all_gather_mismatch(out_list, local_val, group=None):
        vote_log.append(bool(local_val))
        out_list[0] = bool(local_val)
        out_list[1] = not bool(local_val)

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_mismatch)
    for dspark_flag, dm in (("1", draft), ("0", draft), ("1", None)):
        monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK", dspark_flag)
        events.clear()
        vote_log.clear()
        assert (
            iv11_ms.prepare_dspark_ixmm_ll_decode(make_runner(draft_model=dm)) is False
        )
        assert len(vote_log) == 1
        assert events == []

    # When all EP ranks agree True, prepare_model_decode runs.
    def fake_all_gather_agree(out_list, local_val, group=None):
        vote_log.append(bool(local_val))
        for i in range(len(out_list)):
            out_list[i] = bool(local_val)

    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_agree)
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK", "1")
    events.clear()
    vote_log.clear()
    assert iv11_ms.prepare_dspark_ixmm_ll_decode(runner) is True
    assert vote_log == [True]
    assert events == [("prepare_model_decode", draft, ep_group, "TP")]

    # 4. Negative controls (non-distributed): EP off, DP<=1, IXMM off, DSPARK off, non-DSpark draft/spec.
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    for kw, env_override in (
        ({"ep": False, "draft_model": draft}, {}),
        ({"dp": 1, "draft_model": draft}, {}),
        ({"draft_model": draft}, {"VLLM_ILU_V41_IXMM_LL_DECODE": "0"}),
        ({"draft_model": draft}, {"VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK": "0"}),
        ({"draft_model": OtherDraftModel()}, {}),
        ({"draft_model": draft, "spec_method": "mtp"}, {}),
    ):
        monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
        monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK", "1")
        for k, v in env_override.items():
            monkeypatch.setenv(k, v)
        events.clear()
        iv11_state.on_model_loaded(make_runner(**kw))
        assert events == [], f"unexpected events for {kw} / {env_override}: {events}"


def test_replica_collective_consensus_and_staged_warmup_prevent_deadlock(
    monkeypatch, tmp_path
):
    import json

    import torch.distributed as dist

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import replica as bs2_rep

    _clear_bs2_envs(monkeypatch)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")

    plan_a = {
        "layers": [4],
        "plans": {"4": {"copies": [[0, 1] for _ in range(16)], "table": [0] * 385}},
    }
    plan_b = {
        "layers": [4],
        "plans": {"4": {"copies": [[2, 3] for _ in range(16)], "table": [0] * 385}},
    }
    path_a = tmp_path / "plan_a.json"
    path_a.write_text(json.dumps(plan_a), encoding="utf-8")

    # 1. Empty replica plan MUST still participate in all_gather_object vote
    #    (no single-rank early return before collective consensus).
    ep_group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group="CPU_GRP")
    votes_seen: list[Any] = []

    def gather_empty_vs_valid(out_list, payload, group=None):
        votes_seen.append(payload)
        out_list[0] = payload
        out_list[1] = (
            True,
            (4,),
            bs2_rep._plan_content_digest(plan_a, {4}),
            5120,
            2304,
            10.0,
        )

    monkeypatch.setattr(dist, "all_gather_object", gather_empty_vs_valid)
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN", "")
    assert bs2_rep.attach_replica_controller({}, ep_group) is None
    assert len(votes_seen) == 1 and votes_seen[0][0] is False

    # 2. Same layer ID {4} but different `copies` across ranks -> digest mismatch
    #    rejects cleanly BEFORE ReplicaArena allocation / exchange().
    assert bs2_rep._plan_content_digest(plan_a, {4}) != bs2_rep._plan_content_digest(
        plan_b, {4}
    )
    fake_w = SimpleNamespace(
        ndim=3, shape=(24, 8, 8), is_cuda=True, device=torch.device("cpu")
    )
    fake_state = SimpleNamespace(
        v4_packed=True,
        weights=SimpleNamespace(w13_weight=fake_w, w2_weight=fake_w),
        compute=SimpleNamespace(
            config=SimpleNamespace(hidden=5120, intermediate=2304, limit=10.0)
        ),
    )
    arena_called = False

    def fail_if_arena(*args, **kwargs):
        nonlocal arena_called
        arena_called = True
        raise AssertionError("ReplicaArena must not be constructed on plan mismatch")

    monkeypatch.setattr(bs2_rep, "ReplicaArena", fail_if_arena)
    monkeypatch.setattr(bs2_rep, "v4_ops_available", lambda: True)
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN", str(path_a))

    def gather_copies_mismatch(out_list, payload, group=None):
        votes_seen.append(payload)
        out_list[0] = payload
        out_list[1] = (
            True,
            (4,),
            bs2_rep._plan_content_digest(plan_b, {4}),
            5120,
            2304,
            10.0,
        )

    monkeypatch.setattr(dist, "all_gather_object", gather_copies_mismatch)
    votes_seen.clear()
    res = bs2_rep.attach_replica_controller(
        {"layers.4.mlp": (object(),)}, ep_group, lookup=lambda _: fake_state
    )
    assert res is None
    assert arena_called is False
    assert len(votes_seen) == 1 and votes_seen[0][0] is True

    # 3. Real ReplicaArena._init_and_warmup_workspaces 3-stage voting:
    #    restore real ReplicaArena class and test Stage 1, Stage 2, and full success.
    monkeypatch.undo()
    _clear_bs2_envs(monkeypatch)
    stage_ops: list[str] = []
    closed_calls: list[tuple[bool, bool]] = []
    barriers: list[Any] = []

    def make_test_arena(fail_dispatch: bool, fail_combine: bool) -> Any:
        arena = object.__new__(bs2_rep.ReplicaArena)
        arena._closed = False
        arena._device = torch.device("cpu")
        arena.addr = 0x4000
        arena.control = "CPU_GRP"
        arena.dw = arena.cw = arena.act = arena.sa = arena.hot = arena.route = (
            arena.out
        ) = None

        def _combine(*args, **kwargs):
            stage_ops.append("combine")
            if fail_combine:
                raise RuntimeError("combine launch boom")

        arena.combine = _combine
        arena.close = lambda *, collective=True, sync=True: closed_calls.append(
            (collective, sync)
        )

        def _disp_init(dw):
            stage_ops.append("dispatch_init")
            if fail_dispatch:
                raise RuntimeError("dispatch init boom")

        disp = SimpleNamespace(dispatch_low_latency_v2_init=_disp_init)
        return arena, disp

    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda dev=None: SimpleNamespace(
            synchronize=lambda: stage_ops.append("synchronize")
        ),
    )
    monkeypatch.setattr(dist, "barrier", lambda group=None: barriers.append(group))

    # Stage 1 partial failure (dispatch_init invokes nvshmemx_barrier_on_stream):
    # BOTH the failing rank (ok=False, peer=True) AND the succeeding rank
    # (ok=True, peer=False) MUST abort with close(collective=False, sync=False)
    # without calling combine or synchronize.
    for local_fail, peer_ok in ((True, True), (False, False)):
        monkeypatch.setattr(
            dist,
            "all_gather_object",
            lambda out_list, ok, group=None, _p=peer_ok: out_list.__setitem__(
                slice(None), [bool(ok), _p]
            ),
        )
        stage_ops.clear()
        closed_calls.clear()
        arena1, disp1 = make_test_arena(fail_dispatch=local_fail, fail_combine=False)
        with pytest.raises(RuntimeError, match="dispatch_init"):
            arena1._init_and_warmup_workspaces(
                ep_group, torch.device("cpu"), disp1, torch.empty(1), torch.empty(1)
            )
        assert stage_ops == ["dispatch_init"]
        assert closed_calls == [(False, False)]

    # Stage 2 partial failure (both failing rank and succeeding peer):
    # synchronize MUST NOT be called and close(collective=False, sync=False) runs.
    for local_fail, peer_ok in ((True, True), (False, False)):
        stage_num = {"i": 0}

        def _gather_stage2(out_list, ok, group=None, _p=peer_ok, _sn=stage_num):
            _sn["i"] += 1
            if _sn["i"] == 1:
                out_list[:] = [True, True]
            else:
                out_list[:] = [bool(ok), _p]

        monkeypatch.setattr(dist, "all_gather_object", _gather_stage2)
        stage_ops.clear()
        closed_calls.clear()
        arena2, disp2 = make_test_arena(fail_dispatch=False, fail_combine=local_fail)
        with pytest.raises(RuntimeError, match="combine warmup launch"):
            arena2._init_and_warmup_workspaces(
                ep_group, torch.device("cpu"), disp2, torch.empty(1), torch.empty(1)
            )
        assert stage_ops == ["dispatch_init", "combine"]
        assert closed_calls == [(False, False)]

    # All 3 stages succeed -> dispatch_init, combine, synchronize, barrier in exact order.
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out_list, ok, group=None: out_list.__setitem__(
            slice(None), [bool(ok), True]
        ),
    )
    stage_ops.clear()
    closed_calls.clear()
    barriers.clear()
    arena3, disp3 = make_test_arena(fail_dispatch=False, fail_combine=False)
    arena3._init_and_warmup_workspaces(
        ep_group, torch.device("cpu"), disp3, torch.empty(1), torch.empty(1)
    )
    assert stage_ops == ["dispatch_init", "combine", "synchronize"]
    assert closed_calls == []
    assert barriers == ["CPU_GRP"]
    bs2_rt.get_bs2_runtime().abort_session = False

    # 4. Real ReplicaArena(...) constructor OOM during Phase 0 (local scratch /
    #    warmup tensor allocation) MUST fail cleanly via collective vote BEFORE
    #    entering dist.barrier or shmem_alloc.
    import sys

    shmem_called = False
    barrier_called = False
    fake_dispatch = SimpleNamespace(
        dispatch_low_latency_v2_workspace_size=lambda *args: 4096,
        dispatch_low_latency_v2_init=lambda dw: None,
    )
    fake_combine = SimpleNamespace(
        groupgemm_combine_token_w4i_a8i_bf16=lambda *args: None,
        groupgemm_combine_token_workspace_size=lambda *args: 4096,
    )
    fake_swiglu = SimpleNamespace(swiglu_quant=lambda *args: None)
    fake_fc1 = SimpleNamespace(gemm_i4_i8_fp16_graph_group_v4=lambda *args: None)
    fake_comm = SimpleNamespace(
        shmem_alloc=lambda size: (
            (_ for _ in ()).throw(AssertionError("shmem_alloc must not run"))
        ),
        shmem_free=lambda addr: None,
        dispatch_low_latency_v2=fake_dispatch,
        groupgemm_combine_token=fake_combine,
    )
    fake_ixmm = SimpleNamespace(comm=fake_comm)
    monkeypatch.setitem(sys.modules, "ixmm", fake_ixmm)
    monkeypatch.setitem(sys.modules, "ixmm.comm", fake_ixmm.comm)
    monkeypatch.setitem(sys.modules, "ixmm.comm.dispatch_low_latency_v2", fake_dispatch)
    monkeypatch.setitem(sys.modules, "ixmm.comm.groupgemm_combine_token", fake_combine)
    monkeypatch.setitem(
        sys.modules, "ixmm.fused", SimpleNamespace(swiglu_quant=fake_swiglu)
    )
    monkeypatch.setitem(sys.modules, "ixmm.fused.swiglu_quant", fake_swiglu)
    monkeypatch.setitem(sys.modules, "ixmm.gemm", SimpleNamespace(i4_i8_fp16=fake_fc1))
    monkeypatch.setitem(sys.modules, "ixmm.gemm.i4_i8_fp16", fake_fc1)
    monkeypatch.setattr(
        bs2_rep, "load_ivcore11_kernels", lambda strict=False: SimpleNamespace()
    )

    ep16 = SimpleNamespace(
        world_size=16, rank_in_group=0, ranks=list(range(16)), cpu_group="CPU16"
    )
    orig_zeros = torch.zeros
    phase0_votes: list[bool] = []

    def _oom_on_warmup(shape, *args, **kwargs):
        if tuple(shape) == (28, 4, 4):
            raise RuntimeError("simulated warmup_w2 OOM")
        return orig_zeros(shape, *args, **kwargs)

    def _gather_phase0(out_list, ok, group=None):
        phase0_votes.append(bool(ok))
        out_list[:] = [bool(ok)] + [True] * (len(out_list) - 1)

    def _fail_barrier(group=None):
        nonlocal barrier_called
        barrier_called = True
        raise AssertionError("barrier must not run after Phase 0 OOM")

    monkeypatch.setattr(torch, "zeros", _oom_on_warmup)
    monkeypatch.setattr(dist, "all_gather_object", _gather_phase0)
    monkeypatch.setattr(dist, "barrier", _fail_barrier)
    with pytest.raises(RuntimeError, match="local workspace allocation failed"):
        bs2_rep.ReplicaArena(
            ep16,
            torch.device("cpu"),
            hidden=16,
            intermediate=16,
            limit=10.0,
            warmup_w2_shape=(28, 4, 4),
            warmup_w2_dtype=torch.int8,
            warmup_w2_scale_shape=(28, 4),
            warmup_w2_scale_dtype=torch.float32,
        )
    assert phase0_votes == [False]
    assert not shmem_called and not barrier_called


def test_direct_wob_post_two_rank_negotiation_on_alloc_and_open_failures(monkeypatch):
    import torch.distributed as dist

    freed: list[int] = []
    closed_peers: list[int] = []
    barriers: list[Any] = []

    def make_fake_iv11(*, fail_alloc: bool = False, fail_open: bool = False):
        def _alloc(dev_idx):
            if fail_alloc:
                raise RuntimeError("alloc boom")
            return 0x100, 0x200, torch.tensor([1, 2, 3, 4], dtype=torch.uint8)

        def _open(peer_bytes, dev_idx):
            if fail_open:
                raise RuntimeError("open peer boom")
            return 0x300

        return SimpleNamespace(
            ep_comm=SimpleNamespace(
                direct_wob_alloc=_alloc,
                direct_wob_open_peer=_open,
                direct_wob_reset=lambda ptr, val, dev: None,
                direct_wob_close_peer=lambda ptr, dev: closed_peers.append(ptr),
                direct_wob_free=lambda ptr, dev: freed.append(ptr),
            )
        )

    tp_coord = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group="TP_CPU")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: None)
    monkeypatch.setattr(dist, "barrier", lambda group=None: barriers.append(group))

    # 1. Rank 0 alloc succeeds, peer rank 1 alloc fails -> rank 0 frees local_ptr
    #    cleanly and raises without blocking in open_peer or barrier.
    monkeypatch.setattr(
        bs2_mhc, "load_ivcore11_kernels", lambda strict=False: make_fake_iv11()
    )
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out_list, payload, group=None: out_list.__setitem__(
            slice(None), [payload, (False, b"")]
        ),
    )
    freed.clear()
    closed_peers.clear()
    barriers.clear()
    with pytest.raises(RuntimeError, match="DirectWobPost allocation failed"):
        bs2_mhc.DirectWobPost(tp_coord)
    assert freed == [0x100]
    assert closed_peers == []
    assert barriers == []

    # 2. Rank 0 alloc fails, peer rank 1 alloc succeeds -> rank 0 still exchanges
    #    failure over cpu_group so peer does not hang in all_gather_object.
    monkeypatch.setattr(
        bs2_mhc,
        "load_ivcore11_kernels",
        lambda strict=False: make_fake_iv11(fail_alloc=True),
    )
    seen_groups: list[Any] = []

    def _gather_alloc_fail(out_list, payload, group=None):
        seen_groups.append(group)
        out_list[:] = [payload, (True, b"\x01\x02\x03\x04")]

    monkeypatch.setattr(dist, "all_gather_object", _gather_alloc_fail)
    freed.clear()
    with pytest.raises(RuntimeError, match="DirectWobPost allocation failed"):
        bs2_mhc.DirectWobPost(tp_coord)
    assert seen_groups == ["TP_CPU"]
    assert freed == []

    # 3. Both allocs succeed, peer open_peer fails -> rank 0 closes opened peer,
    #    crosses TP barrier so peer cannot free prematurely, then frees local_ptr.
    order: list[str] = []

    def make_ordered_iv11(*, fail_open: bool = False):
        def _alloc(dev_idx):
            return 0x100, 0x200, torch.tensor([1, 2, 3, 4], dtype=torch.uint8)

        def _open(peer_bytes, dev_idx):
            if fail_open:
                raise RuntimeError("open peer boom")
            return 0x300

        return SimpleNamespace(
            ep_comm=SimpleNamespace(
                direct_wob_alloc=_alloc,
                direct_wob_open_peer=_open,
                direct_wob_reset=lambda ptr, val, dev: None,
                direct_wob_close_peer=lambda ptr, dev: (
                    closed_peers.append(ptr) or order.append("close_peer")
                ),
                direct_wob_free=lambda ptr, dev: (
                    freed.append(ptr) or order.append("free")
                ),
            )
        )

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda dev=None: order.append("sync")
    )
    monkeypatch.setattr(
        dist,
        "barrier",
        lambda group=None: (barriers.append(group) or order.append("barrier")),
    )
    monkeypatch.setattr(
        torch,
        "as_tensor",
        lambda backing, device=None: SimpleNamespace(
            view=lambda *a: SimpleNamespace(
                view=lambda *b: SimpleNamespace(data_ptr=lambda: 0x200)
            )
        ),
    )

    # 3a. Succeeding rank (peer failed open_peer):
    #     sync -> sync_vote -> close_peer -> close_vote -> free.
    monkeypatch.setattr(
        bs2_mhc,
        "load_ivcore11_kernels",
        lambda strict=False: make_ordered_iv11(fail_open=False),
    )
    call_idx = {"n": 0}

    def _gather_open_peer_fail(out_list, payload, group=None):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            out_list[:] = [payload, (True, b"\x01\x02\x03\x04")]
        elif call_idx["n"] == 2:
            out_list[:] = [payload, False]
        elif call_idx["n"] == 3:
            barriers.append((group, "sync_vote"))
            order.append("sync_vote")
            out_list[:] = [payload, True]
        else:
            barriers.append((group, "close_vote"))
            order.append("close_vote")
            out_list[:] = [payload, True]

    monkeypatch.setattr(dist, "all_gather_object", _gather_open_peer_fail)
    freed.clear()
    closed_peers.clear()
    barriers.clear()
    order.clear()
    with pytest.raises(RuntimeError, match="DirectWobPost peer open/reset failed"):
        bs2_mhc.DirectWobPost(tp_coord)
    assert closed_peers == [0x300]
    assert freed == [0x100]
    assert barriers == [("TP_CPU", "sync_vote"), ("TP_CPU", "close_vote")]
    # First sync is inside open/reset; close() executes 2-stage collective teardown.
    assert order[-5:] == ["sync", "sync_vote", "close_peer", "close_vote", "free"]

    # 3b. Failing rank (open_peer failed while peer succeeded): MUST participate in
    #     both sync_vote and close_vote BEFORE freeing local_ptr.
    monkeypatch.setattr(
        bs2_mhc,
        "load_ivcore11_kernels",
        lambda strict=False: make_ordered_iv11(fail_open=True),
    )
    call_idx["n"] = 0

    def _gather_local_open_fail(out_list, payload, group=None):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            out_list[:] = [payload, (True, b"\x01\x02\x03\x04")]
        elif call_idx["n"] == 2:
            out_list[:] = [payload, True]
        elif call_idx["n"] == 3:
            barriers.append((group, "sync_vote"))
            order.append("sync_vote")
            out_list[:] = [payload, True]
        else:
            barriers.append((group, "close_vote"))
            order.append("close_vote")
            out_list[:] = [payload, True]

    monkeypatch.setattr(dist, "all_gather_object", _gather_local_open_fail)
    freed.clear()
    closed_peers.clear()
    barriers.clear()
    order.clear()
    with pytest.raises(RuntimeError, match="DirectWobPost peer open/reset failed"):
        bs2_mhc.DirectWobPost(tp_coord)
    assert closed_peers == []
    assert freed == [0x100]
    assert barriers == [("TP_CPU", "sync_vote"), ("TP_CPU", "close_vote")]
    assert order == ["sync", "sync_vote", "close_vote", "free"]


def test_replica_per_layer_expansion_and_send_prep_consensus_avoids_irecv_hang(
    monkeypatch, tmp_path
):
    import json

    import torch.distributed as dist

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import replica as bs2_rep

    _clear_bs2_envs(monkeypatch)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")

    # 1. ReplicaArena.exchange: single-rank CPU send-buffer prep failure MUST
    #    abort via EP vote BEFORE any rank calls dist.irecv / dist.isend.
    p2p_calls: list[str] = []
    monkeypatch.setattr(dist, "irecv", lambda *a, **kw: p2p_calls.append("irecv"))
    monkeypatch.setattr(dist, "isend", lambda *a, **kw: p2p_calls.append("isend"))
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 16)
    monkeypatch.setattr(dist, "get_global_rank", lambda group, r: r)

    arena = object.__new__(bs2_rep.ReplicaArena)
    arena.rank = 0
    arena.control = "EP_CPU"
    inv = {
        "copies": [[24] if r == 0 else [0] for r in range(16)],
        "table": [0] * 385,
    }

    # Simulate peer failing CPU send buffer prep while rank 0 succeeds.
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out_list, ok, group=None: out_list.__setitem__(
            slice(None), [bool(ok)] + [False] + [True] * 14
        ),
    )
    buf = torch.zeros((28, 4, 4), dtype=torch.int8)
    with pytest.raises(RuntimeError, match="local buffer preparation failed"):
        arena.exchange(buf, inv)
    assert p2p_calls == []

    # Simulate rank 0 failing CPU send buffer prep while peers succeed.
    monkeypatch.setattr(
        arena,
        "prepare_exchange",
        lambda b, i: (_ for _ in ()).throw(RuntimeError("cpu send OOM")),
    )
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out_list, ok, group=None: out_list.__setitem__(
            slice(None), [bool(ok)] + [True] * 15
        ),
    )
    with pytest.raises(RuntimeError, match="cpu send OOM"):
        arena.exchange(buf, inv)
    assert p2p_calls == []

    # 2. attach_replica_controller: single-rank w28 expansion OOM MUST fail in
    #    _vote_prep and close symmetrically WITHOUT calling commit_exchange / irecv.
    plan = {"layers": [4], "plans": {"4": inv}}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN", str(plan_path))
    monkeypatch.setattr(bs2_rep, "v4_ops_available", lambda: True)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    w_src = torch.zeros((24, 4, 4), dtype=torch.int8).as_subclass(_FakeCudaTensor)
    s_src = torch.ones((24, 4), dtype=torch.float32).as_subclass(_FakeCudaTensor)
    fake_state = SimpleNamespace(
        v4_packed=True,
        weights=SimpleNamespace(
            w13_weight=w_src,
            w2_weight=w_src,
            w13_weight_scale=s_src,
            w2_weight_scale=s_src,
        ),
        compute=SimpleNamespace(
            config=SimpleNamespace(hidden=5120, intermediate=2304, limit=10.0)
        ),
    )
    closed_flags: list[bool] = []
    commit_called = False

    class _StubArena:
        def __init__(self, *args, **kwargs):
            pass

        def prepare_exchange(self, b, i):
            return ([], [], [])

        def commit_exchange(self, b, prep):
            nonlocal commit_called
            commit_called = True

        def close(self, *, collective=True, sync=True):
            closed_flags.append(collective)

    monkeypatch.setattr(bs2_rep, "ReplicaArena", _StubArena)
    orig_empty = torch.empty

    def _oom_on_w28(shape, *args, **kwargs):
        if tuple(shape) == (28, 4, 4):
            raise RuntimeError("simulated w28 OOM")
        return orig_empty(shape, *args, **kwargs)

    monkeypatch.setattr(torch, "empty", _oom_on_w28)
    vote_idx = {"i": 0}

    def _gather_attach(out_list, payload, group=None):
        vote_idx["i"] += 1
        if vote_idx["i"] == 1:
            # Initial plan vote succeeds across all 16 ranks.
            out_list[:] = [payload] * len(out_list)
        else:
            # Per-layer w13 prep vote reports local False while peers report True.
            out_list[:] = [bool(payload)] + [True] * (len(out_list) - 1)

    monkeypatch.setattr(dist, "all_gather_object", _gather_attach)
    ep16 = SimpleNamespace(world_size=16, rank_in_group=0, cpu_group="EP16")
    with pytest.raises(RuntimeError, match="layer 4 w13 expansion/prep failed"):
        bs2_rep.attach_replica_controller(
            {"layers.4.mlp": (SimpleNamespace(),)}, ep16, lookup=lambda _: fake_state
        )
    assert commit_called is False
    assert p2p_calls == []
    assert closed_flags == [True]

    # 3. Single-rank _v4_weight_fingerprint failure during w13 rebind MUST abort
    #    via the w13 rebind _vote_prep BEFORE any rank calls commit_exchange / P2P.
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixmm_w4a8 as w4a8_mod,
    )

    monkeypatch.setattr(torch, "empty", orig_empty)
    if torch.cuda.is_available():
        dev_fp = torch.device("cuda:0")
        w_fp = torch.zeros((24, 4, 4), dtype=torch.int8, device=dev_fp)
        s_fp = torch.ones((24, 4), dtype=torch.float32, device=dev_fp)
        state_fp = SimpleNamespace(
            v4_packed=True,
            weights=SimpleNamespace(
                w13_weight=w_fp,
                w2_weight=w_fp,
                w13_weight_scale=s_fp,
                w2_weight_scale=s_fp,
            ),
            compute=fake_state.compute,
        )
    else:
        state_fp = fake_state
        orig_rebind = bs2_rep.rebind_layer_weights

        def _rebind_call_fp(layer, state=None, **kw):
            res = orig_rebind(layer, state, **kw)
            if kw.get("w13_weight") is not None:
                w4a8_mod._v4_weight_fingerprint(kw["w13_weight"])
            return res

        monkeypatch.setattr(bs2_rep, "rebind_layer_weights", _rebind_call_fp)

    monkeypatch.setattr(
        w4a8_mod,
        "_v4_weight_fingerprint",
        lambda w: (_ for _ in ()).throw(RuntimeError("simulated fingerprint OOM")),
    )
    vote_idx["i"] = 0
    closed_flags.clear()
    commit_called = False

    def _gather_rebind_fail(out_list, payload, group=None):
        vote_idx["i"] += 1
        if vote_idx["i"] == 1:
            # Initial plan vote succeeds across all 16 ranks.
            out_list[:] = [payload] * len(out_list)
        elif vote_idx["i"] == 2:
            # Sub-phase 1 w13 expansion/prep succeeds across all 16 ranks.
            out_list[:] = [True] * len(out_list)
        else:
            # Sub-phase 1 w13 rebind vote reports local False while peers report True.
            out_list[:] = [bool(payload)] + [True] * (len(out_list) - 1)

    monkeypatch.setattr(dist, "all_gather_object", _gather_rebind_fail)
    with pytest.raises(RuntimeError, match="layer 4 w13 rebind failed"):
        bs2_rep.attach_replica_controller(
            {"layers.4.mlp": (SimpleNamespace(),)}, ep16, lookup=lambda _: state_fp
        )
    assert commit_called is False
    assert p2p_calls == []
    assert closed_flags == [True]


def test_dspark_moe_init_uses_scoped_reader_without_attribute_error(monkeypatch):
    """Regression test for P0 AttributeError on DSpark layers.40..42 MoE init."""
    from vllm import envs as community_envs

    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_ixmm_ll_decode as ll_mod,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import (
        model as iv11_model,
    )

    _clear_bs2_envs(monkeypatch)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "0")
    monkeypatch.setenv("VLLM_ILU_DECODE_EP_BACKEND", "deepep_low_latency")
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    monkeypatch.setattr(iv11_model, "_DECODE_EP_BACKEND", "deepep_low_latency")
    monkeypatch.setattr(iv11_model, "decode_ll_uses_nvsm", lambda: True)
    monkeypatch.setattr(iv11_model, "is_producer", lambda cfg: False)
    monkeypatch.setattr(iv11_model, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        iv11_model, "decode_graph_token_capacities", lambda cfg, tp: (6, 12)
    )
    monkeypatch.setattr(
        iv11_model, "resolve_moe_role_backend", lambda cfg, pfx, hf: "ixmm_ll_decode"
    )

    hf_cfg = SimpleNamespace(
        n_routed_experts=384,
        num_experts_per_tok=6,
        hidden_size=5120,
        moe_intermediate_size=2304,
        n_shared_experts=1,
        hidden_act="silu",
        norm_topk_prob=True,
        swiglu_limit=10,
        hc_mult=4,
        num_hidden_layers=40,
        num_nextn_predict_layers=3,
    )
    parallel_cfg = SimpleNamespace(
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        data_parallel_size=8,
        enable_expert_parallel=True,
        expert_placement_strategy="linear",
        use_ubatching=False,
        enable_eplb=False,
        eplb_config=SimpleNamespace(num_redundant_experts=0),
        all2all_backend="deepep_low_latency",
    )
    vllm_cfg = SimpleNamespace(
        parallel_config=parallel_cfg,
        quant_config=None,
        kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"),
        model_config=SimpleNamespace(hf_config=hf_cfg),
    )

    enabled_calls: list[tuple[Any, tuple[int, ...]]] = []
    monkeypatch.setattr(
        iv11_model,
        "enable_ixmm_ll_decode",
        lambda routed, caps: enabled_calls.append((routed, tuple(caps))),
    )
    monkeypatch.setattr(
        ll_mod,
        "enable_ixmm_ll_decode",
        lambda routed, caps: enabled_calls.append((routed, tuple(caps))),
    )
    monkeypatch.setattr(iv11_model, "make_moe_gate", lambda cfg, pfx: torch.nn.Module())
    monkeypatch.setattr(
        iv11_model,
        "IluDeepseekV4Fp8MLP",
        lambda **kw: SimpleNamespace(
            down_proj=SimpleNamespace(scheme=None),
            gate_up_proj=SimpleNamespace(scheme=None),
            act_fn=SimpleNamespace(enable_fuse_quant=lambda: None),
            forward=lambda x: x,
        ),
    )

    def _fake_factory(**kw):
        routed = SimpleNamespace(name=kw["prefix"])
        return SimpleNamespace(
            _quant_method=None,
            routed_experts=routed,
            moe_config=SimpleNamespace(
                ep_size=16,
                pcp_size=1,
                moe_parallel_config=SimpleNamespace(
                    all2all_backend="deepep_low_latency"
                ),
            ),
        )

    monkeypatch.setattr(iv11_model, "FusedMoEFactory", _fake_factory)
    monkeypatch.setattr(iv11_model.IluDeepseekV41MoE, "init_ep", lambda self: None)
    monkeypatch.setattr(
        iv11_model.IluDeepseekV41MoE, "_uses_forward_dp_ep", lambda self: True
    )

    # 1. Draft layer (model.layers.40.ffn): unset / "0" -> NO AttributeError and NOT enabled.
    for val in (None, "0"):
        if val is None:
            monkeypatch.delenv("VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK", raising=False)
        else:
            monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK", val)
        enabled_calls.clear()
        iv11_model.IluDeepseekV41MoE(vllm_cfg, prefix="model.layers.40.ffn")
        assert enabled_calls == []

    # 2. Draft layer with DSPARK="1" -> enables IXMM LL decode with draft capacities.
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK", "1")
    enabled_calls.clear()
    iv11_model.IluDeepseekV41MoE(vllm_cfg, prefix="model.layers.40.ffn")
    assert len(enabled_calls) == 1
    assert enabled_calls[0][1] == (1, 2, 3, 4, 6, 9, 12)

    # 3. Target backbone layer keeps decode_graph_token_capacities regardless of DSPARK flag.
    enabled_calls.clear()
    iv11_model.IluDeepseekV41MoE(vllm_cfg, prefix="language_model.model.layers.1.ffn")
    assert len(enabled_calls) == 1
    assert enabled_calls[0][1] == (6, 12)

    # 4. register_compile_factor registers DSPARK reader when explicitly set (even BS2=0).
    saved_env_vars = dict(community_envs.environment_variables)
    monkeypatch.setattr(community_envs, "environment_variables", dict(saved_env_vars))
    iv11_config.register_compile_factor(None)
    assert bs2.BS2_DSPARK_IXMM_LL_DECODE_ENV in community_envs.compile_factors()
    assert community_envs.compile_factors()[bs2.BS2_DSPARK_IXMM_LL_DECODE_ENV] is True


def test_smem_top_p_workspace_budget_and_12_row_sampling_entry(monkeypatch):
    import numpy as np

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import (
        model_state as iv11_ms,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import (
        sampling as bs2_samp,
    )

    _clear_bs2_envs(monkeypatch)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")

    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_seqs=4,
            max_num_batched_tokens=8192,
        ),
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(num_speculative_tokens=5)
        ),
    )

    # 1. SMEM_TOPP=0 -> 0 rows preallocated (no wasted hist65k VRAM).
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_SMEM_TOPP", "0")
    assert bs2_samp.resolve_sampling_workspace_rows(runner) == 0

    # 2. SMEM_TOPP=1 -> bounded by max_num_seqs * (1 + n_spec) = 24, NOT 8192.
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_SMEM_TOPP", "1")
    assert bs2_samp.resolve_sampling_workspace_rows(runner) == 24

    # 3. With default VLLM_ILU_TOP_P_BF16_SORT=0 & VLLM_ILU_TOP_P_BF16_HIST=0,
    #    12-row BS2 5-step decode MUST enter try_bf16_smem_top_p through the
    #    wrapped sampler.apply_sampling_params entrypoint.
    monkeypatch.setenv("VLLM_ILU_TOP_P_BF16_SORT", "0")
    monkeypatch.setenv("VLLM_ILU_TOP_P_BF16_HIST", "0")

    class _FakeCudaBf16Tensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    fake_logits = torch.zeros((12, 65536), dtype=torch.bfloat16).as_subclass(
        _FakeCudaBf16Tensor
    )
    vocab = 65536
    idx_np = np.array([0, 1], dtype=np.int32)
    sampler = SimpleNamespace(
        logitsprocs=SimpleNamespace(all=()),
        needs_logits_processing=np.array([True, True], dtype=bool),
        sampling_states=SimpleNamespace(
            vocab_size=vocab,
            temperature=SimpleNamespace(np=np.array([0.8, 1.0], dtype=np.float32)),
            min_p=SimpleNamespace(np=np.array([0.0, 0.0], dtype=np.float32)),
            top_k=SimpleNamespace(np=np.array([vocab, vocab], dtype=np.int32)),
            top_p=SimpleNamespace(np=np.array([0.9, 0.95], dtype=np.float32)),
        ),
        apply_sampling_params=lambda *args, **kwargs: "FALLBACK",
    )
    monkeypatch.setattr(bs2_samp, "can_skip_logits_processors", lambda s, idx: True)
    hit_rows: list[int] = []
    monkeypatch.setattr(
        bs2_samp,
        "try_bf16_smem_top_p",
        lambda s, logits, exp_idx: (hit_rows.append(logits.shape[0]) or "SMEM_HIT"),
    )
    iv11_ms.IluDeepseekV41ModelState._wrap_sampler_bf16_smem_top_p(sampler)
    out = sampler.apply_sampling_params(
        fake_logits,
        torch.zeros((12,), dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        idx_np,
        None,
        None,
        None,
        None,
        skip_top_k_top_p=False,
    )
    assert out == "SMEM_HIT"
    assert hit_rows == [12]

    # Negative control: SMEM_TOPP=0 falls back cleanly to orig_apply.
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_SMEM_TOPP", "0")
    out_off = sampler.apply_sampling_params(
        fake_logits,
        torch.zeros((12,), dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        idx_np,
        None,
        None,
        None,
        None,
        skip_top_k_top_p=False,
    )
    assert out_off == "FALLBACK"


def test_bs2_router_pruning_compile_factors_isolate_cache_keys(monkeypatch, tmp_path):
    import hashlib
    import json

    from vllm import envs as community_envs

    def factors_digest() -> tuple[dict[str, Any], str]:
        factors = community_envs.compile_factors()
        digest = hashlib.sha256(
            json.dumps(factors, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        return factors, digest

    saved_env_vars = dict(community_envs.environment_variables)
    monkeypatch.setattr(community_envs, "environment_variables", dict(saved_env_vars))
    _clear_bs2_envs(monkeypatch)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))

    # 1. With BS2 disabled, register_compile_factor leaves BS2 & router keys absent.
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "0")
    iv11_config.register_compile_factor(None)
    off_factors, _ = factors_digest()
    assert bs2.BS2_ENABLED_ENV not in off_factors
    assert bs2.BS2_ROUTER_CORE_MIN_K_ENV not in off_factors

    # 2. With BS2 enabled, all 12 router pruning env vars participate in compile_factors().
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    bs2.register_bs2_compile_factors()
    default_factors, default_digest = factors_digest()
    expected_router_keys = (
        bs2.BS2_ROUTER_CORE_MIN_K_ENV,
        bs2.BS2_ROUTER_CORE_THRESH_ENV,
        bs2.BS2_ROUTER_CORE_LO_ENV,
        bs2.BS2_ROUTER_CORE_HI_ENV,
        bs2.BS2_ROUTER_DEEP_MIN_K_ENV,
        bs2.BS2_ROUTER_DEEP_THRESH_ENV,
        bs2.BS2_ROUTER_DEEP_LO_ENV,
        bs2.BS2_ROUTER_DEEP_HI_ENV,
        bs2.BS2_ROUTER_MID_MIN_K_ENV,
        bs2.BS2_ROUTER_MID_THRESH_ENV,
        bs2.BS2_ROUTER_MID_LO_ENV,
        bs2.BS2_ROUTER_MID_HI_ENV,
    )
    for key in expected_router_keys:
        assert key in default_factors

    # Explicit lossless defaults share the same cache key as unset defaults.
    monkeypatch.setenv(bs2.BS2_ROUTER_CORE_MIN_K_ENV, "6")
    monkeypatch.setenv(bs2.BS2_ROUTER_CORE_THRESH_ENV, "0.0")
    _, explicit_default_digest = factors_digest()
    assert explicit_default_digest == default_digest

    # Switching pruning configs while sharing the same VLLM_CACHE_ROOT yields
    # distinct compile-cache keys (preventing stale cache hits).
    digests = {"default": default_digest}
    for label, overrides in (
        (
            "core_prune",
            {
                bs2.BS2_ROUTER_CORE_MIN_K_ENV: "4",
                bs2.BS2_ROUTER_CORE_THRESH_ENV: "0.05",
            },
        ),
        (
            "core_range",
            {
                bs2.BS2_ROUTER_CORE_MIN_K_ENV: "4",
                bs2.BS2_ROUTER_CORE_THRESH_ENV: "0.05",
                bs2.BS2_ROUTER_CORE_LO_ENV: "6",
                bs2.BS2_ROUTER_CORE_HI_ENV: "24",
            },
        ),
        (
            "deep_prune",
            {
                bs2.BS2_ROUTER_DEEP_MIN_K_ENV: "3",
                bs2.BS2_ROUTER_DEEP_THRESH_ENV: "0.02",
            },
        ),
        (
            "mid_prune",
            {
                bs2.BS2_ROUTER_MID_MIN_K_ENV: "4",
                bs2.BS2_ROUTER_MID_THRESH_ENV: "0.03",
            },
        ),
    ):
        for k in expected_router_keys:
            monkeypatch.delenv(k, raising=False)
        for k, v in overrides.items():
            monkeypatch.setenv(k, v)
        _, d = factors_digest()
        digests[label] = d
    assert len(set(digests.values())) == len(digests)


@requires_corex11
def test_weight_reload_preserves_cudagraph_buffers_for_shared_panel_and_dspark_on_gpu(
    monkeypatch, require_dsv41_kernels_ivcore11
):
    from vllm_iluvatar.model_executor.layers.quantization.backends.w8a8.linear import (
        IluW8A8Int8LinearBackend,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import (
        dspark as iv11_dspark,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import (
        model as iv11_model,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import (
        shared_expert as bs2_shared,
    )

    _clear_bs2_envs(monkeypatch)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    dev = torch.device("cuda:0")

    def make_w8a8_linear(
        weight: torch.Tensor, scale: torch.Tensor, *, fmt: str, **extra
    ) -> torch.nn.Module:
        mod = torch.nn.Module()
        mod.weight = torch.nn.Parameter(weight, requires_grad=False)
        mod.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
        mod.bias = None
        scheme = object.__new__(IluW8A8Int8LinearBackend)
        scheme.is_static_input_scheme = False
        scheme.input_symmetric = True
        scheme.format = fmt
        scheme._get_layer_params = lambda layer: (
            layer.weight,
            layer.weight_scale,
            None,
            None,
            None,
        )
        mod.scheme = scheme
        for k, v in extra.items():
            setattr(mod, k, v)
        return mod

    def make_shared_container(seed: int) -> tuple[torch.nn.Module, torch.nn.Module]:
        gen = torch.Generator(device=dev).manual_seed(seed)
        g_w = torch.randint(
            -40, 41, (5120, 2304), dtype=torch.int8, device=dev, generator=gen
        )
        g_s = torch.rand((2304,), dtype=torch.float32, device=dev, generator=gen) * 0.02
        d_w = torch.randint(
            -40, 41, (1152, 5120), dtype=torch.int8, device=dev, generator=gen
        )
        d_s = torch.rand((5120,), dtype=torch.float32, device=dev, generator=gen) * 0.02
        shared = torch.nn.Module()
        shared.gate_up_proj = make_w8a8_linear(g_w, g_s, fmt="NN")
        shared.down_proj = make_w8a8_linear(
            d_w, d_s, fmt="NN", reduce_results=False, input_is_parallel=True
        )
        shared.act_fn = SimpleNamespace(fuse_quant=True, swiglu_limit=10.0)
        wrapper = torch.nn.Module()
        wrapper.shared_experts = shared
        return wrapper, shared

    # 1. Target shared-expert panel: capture CUDA Graph -> hot weight reload -> replay SAME graph.
    target_mod, shared = make_shared_container(seed=101)
    assert bs2_shared.prepare_shared_panels(target_mod) == 1
    orig_ptrs = tuple(t.data_ptr() for t in shared._iv11_panel_buffers)

    gen_x = torch.Generator(device=dev).manual_seed(7)
    x_static = torch.randn(
        (12, 5120), dtype=torch.bfloat16, device=dev, generator=gen_x
    )
    eager_before = bs2_shared.forward_shared_panel(shared, x_static)
    assert eager_before is not None
    eager_before = eager_before.clone()

    # Warm up and capture FULL CUDA Graph over forward_shared_panel.
    torch.cuda.synchronize(dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_out = bs2_shared.forward_shared_panel(shared, x_static)
    assert graph_out is not None
    g.replay()
    torch.cuda.synchronize(dev)
    torch.testing.assert_close(graph_out, eager_before, rtol=0, atol=0)

    # Simulate hot weight update (in-place parameter copy) + _ilu_on_weight_reload().
    gen_new = torch.Generator(device=dev).manual_seed(202)
    shared.gate_up_proj.weight.data.copy_(
        torch.randint(
            -40, 41, (5120, 2304), dtype=torch.int8, device=dev, generator=gen_new
        )
    )
    shared.down_proj.weight.data.copy_(
        torch.randint(
            -40, 41, (1152, 5120), dtype=torch.int8, device=dev, generator=gen_new
        )
    )
    shared.gate_up_proj.weight_scale.data.copy_(
        torch.rand((2304,), dtype=torch.float32, device=dev, generator=gen_new) * 0.03
    )
    shared.down_proj.weight_scale.data.copy_(
        torch.rand((5120,), dtype=torch.float32, device=dev, generator=gen_new) * 0.03
    )
    iv11_model.IluDeepseekV41ForCausalLM._ilu_on_weight_reload(target_mod)

    # Device addresses of packed weights and scratch buffers must be preserved.
    assert tuple(t.data_ptr() for t in shared._iv11_panel_buffers) == orig_ptrs

    # Replay the EXACT SAME captured graph (no recapture) and compare to new eager output.
    g.replay()
    torch.cuda.synchronize(dev)
    graph_after = graph_out.clone()
    eager_after = bs2_shared.forward_shared_panel(shared, x_static)
    assert eager_after is not None
    eager_after = eager_after.clone()
    assert not torch.allclose(graph_after, eager_before, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(graph_after, eager_after, rtol=0, atol=0)

    # 2. DSpark draft reload: shared panel + TN _iv11_w_nn + _iv11_ctx_kv_pack keep addresses
    #    and update contents in place.
    draft_shared_wrap, draft_shared = make_shared_container(seed=303)
    draft_inner = torch.nn.Module()
    draft_inner.layers = torch.nn.ModuleList()
    gen_d = torch.Generator(device=dev).manual_seed(404)
    for _ in range(3):
        layer = torch.nn.Module()
        w_tn = torch.randint(
            -30, 31, (1792, 5120), dtype=torch.int8, device=dev, generator=gen_d
        )
        ws = torch.rand((1792,), dtype=torch.float32, device=dev, generator=gen_d)
        attn = torch.nn.Module()
        attn.kv_cache_dtype = "auto"
        attn.hidden_size = 5120
        attn.q_lora_rank = 1280
        attn.head_dim = 512
        attn.fused_wqa_wkv = make_w8a8_linear(w_tn, ws, fmt="TN")
        attn.kv_norm = torch.nn.Module()
        attn.kv_norm.weight = torch.nn.Parameter(
            torch.randn((512,), dtype=torch.bfloat16, device=dev, generator=gen_d),
            requires_grad=False,
        )
        layer.attn = attn
        draft_inner.layers.append(layer)
    draft_outer = torch.nn.Module()
    draft_outer.model = draft_inner
    draft_outer.moe = draft_shared_wrap

    # Create all derived caches inside torch.inference_mode() (exact serving
    # warmup/capture condition -> inference tensors!), then exit inference_mode()
    # before invoking the worker hot-reload path.
    with torch.inference_mode():
        assert bs2_shared.prepare_shared_panels(draft_outer) == 1
        assert bs2_idx.prepare_dspark_context_kv_pack(draft_outer) is True
    assert draft_shared._iv11_panel_buffers[0].is_inference() is True
    assert draft_inner.layers[0].attn.fused_wqa_wkv._iv11_w_nn.is_inference() is True
    assert draft_inner._iv11_ctx_kv_pack[0].is_inference() is True
    draft_panel_ptrs = tuple(t.data_ptr() for t in draft_shared._iv11_panel_buffers)
    draft_wnn_ptrs = tuple(
        layer.attn.fused_wqa_wkv._iv11_w_nn.data_ptr() for layer in draft_inner.layers
    )
    draft_pack_ptrs = tuple(t.data_ptr() for t in draft_inner._iv11_ctx_kv_pack)

    # Update DSpark weights in place OUTSIDE inference_mode() and trigger reload
    # via the real IluWorker._refresh_reloaded_model_weights() entrypoint.
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import mhc as iv11_mhc
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    draft_outer._ilu_on_weight_reload = (
        iv11_dspark.IluDSparkV41DraftModel._ilu_on_weight_reload.__get__(draft_outer)
    )
    iv11_mhc.bind_ivcore11_post_weight_reload(draft_outer)
    worker_stub = object.__new__(IluWorker)
    for idx_l, layer in enumerate(draft_inner.layers):
        layer.attn.fused_wqa_wkv.weight.data.fill_(idx_l + 7)
        layer.attn.fused_wqa_wkv.weight_scale.data.fill_(float(idx_l + 2))
        layer.attn.kv_norm.weight.data.fill_(float(idx_l + 3))
    draft_shared.gate_up_proj.weight.data.fill_(5)
    draft_shared.down_proj.weight.data.fill_(3)
    assert not torch.is_inference_mode_enabled()
    worker_stub._refresh_reloaded_model_weights(draft_outer)

    assert (
        tuple(t.data_ptr() for t in draft_shared._iv11_panel_buffers)
        == draft_panel_ptrs
    )
    assert (
        tuple(
            layer.attn.fused_wqa_wkv._iv11_w_nn.data_ptr()
            for layer in draft_inner.layers
        )
        == draft_wnn_ptrs
    )
    assert tuple(t.data_ptr() for t in draft_inner._iv11_ctx_kv_pack) == draft_pack_ptrs
    wkv_joined, ws_joined, norm_joined = draft_inner._iv11_ctx_kv_pack
    for idx_l, layer in enumerate(draft_inner.layers):
        assert torch.all(layer.attn.fused_wqa_wkv._iv11_w_nn == (idx_l + 7))
        assert torch.all(wkv_joined[:, idx_l * 512 : (idx_l + 1) * 512] == (idx_l + 7))
        assert torch.all(ws_joined[idx_l * 512 : (idx_l + 1) * 512] == float(idx_l + 2))
        assert torch.all(norm_joined[idx_l] == float(idx_l + 3))


def test_bs2_lifecycle_rejects_inconsistent_bs2_flag_before_runtime_or_replica(
    monkeypatch,
):
    import torch.distributed as dist
    from vllm import distributed as vllm_dist

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import (
        model_state as iv11_ms,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import replica as bs2_rep

    _clear_bs2_envs(monkeypatch)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")

    ep_group = SimpleNamespace(world_size=16, rank_in_group=0, cpu_group="EP_CPU")
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(
                enable_expert_parallel=True,
                data_parallel_size=8,
            )
        ),
        get_model=lambda: SimpleNamespace(),
    )
    events: list[str] = []
    monkeypatch.setattr(iv11_ms, "prepare_dspark_ixmm_ll_decode", lambda r: False)
    monkeypatch.setattr(vllm_dist, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 16)
    monkeypatch.setattr(
        bs2_rt,
        "initialize_bs2_runtime",
        lambda r: (
            events.append("runtime") or SimpleNamespace(replica_controller=None)
        ),
    )
    monkeypatch.setattr(
        bs2_rt,
        "get_bs2_runtime",
        lambda: SimpleNamespace(replica_controller=None),
    )
    monkeypatch.setattr(
        bs2_rep,
        "attach_replica_controller",
        lambda m, ep: (events.append("replica") or None),
    )

    state = object.__new__(iv11_ms.IluDeepseekV41ModelState)

    # 1. Single rank disabled (rank 15 BS2=0, ranks 0..14 BS2=1): BOTH an enabled
    #    rank and the disabled rank MUST raise before runtime/world or replica/EP.
    for local_flag, remote_votes in (
        ("1", [(True, False, False)] * 14 + [(False, False, False)]),
        ("0", [(True, False, False)] * 15),
    ):
        monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", local_flag)
        events.clear()

        def _gather_mismatch(out_list, local_val, group=None, _rem=remote_votes):
            events.append("world_bs2_vote")
            out_list[:] = [local_val] + list(_rem)

        monkeypatch.setattr(dist, "all_gather_object", _gather_mismatch)
        with pytest.raises(
            RuntimeError, match="Inconsistent VLLM_ILU_DSV41_IVCORE11_BS2"
        ):
            state._initialize_bs2_lifecycle(runner)
        assert events == ["world_bs2_vote"]

    # 2. All ranks enabled with replica plan -> single vote -> runtime -> replica.
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN", "/tmp/fake_plan.json")
    events.clear()
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out_list, local_val, group=None: (
            events.append("world_bs2_vote")
            or out_list.__setitem__(slice(None), [local_val] * len(out_list))
        ),
    )
    state._initialize_bs2_lifecycle(runner)
    assert events == ["world_bs2_vote", "runtime", "replica"]

    # 3. All ranks disabled (BS2=0, DSPARK=0, REPLICA="") -> skips runtime & replica.
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "0")
    monkeypatch.delenv("VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN", raising=False)
    events.clear()
    state._initialize_bs2_lifecycle(runner)
    assert events == ["world_bs2_vote"]

    # 4. Shared vote from prepare_model_decode(): when all ranks agree everything
    #    is OFF, _initialize_bs2_lifecycle() adds ZERO new collectives and skips
    #    all BS2/DSpark/Replica init; heterogeneous BS2 flags still raise cleanly
    #    with ZERO new collectives (zero deadlock).
    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_ixmm_ll_decode as ll_mod,
    )

    ep_group = SimpleNamespace(world_size=16, rank_in_group=0, cpu_group="EP_CPU")
    shared_model = SimpleNamespace(
        named_modules=lambda: [],
        _ilu_decode_prepare_vote=iv11_ms.ivcore11_decode_prepare_vote,
    )
    runner_shared = SimpleNamespace(
        vllm_config=runner.vllm_config,
        get_model=lambda: shared_model,
        speculator=None,
    )
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "0")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "0")
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK", "0")
    collectives: list[str] = []

    def _gather_all_off(out_list, payload, group=None):
        collectives.append("prepare_model_decode")
        out_list[:] = [payload] * len(out_list)

    monkeypatch.setattr(dist, "all_gather_object", _gather_all_off)
    events.clear()
    ll_mod.prepare_model_decode(shared_model, ep_group, None)
    assert collectives == ["prepare_model_decode"]
    state._initialize_bs2_lifecycle(runner_shared)
    # Exactly 1 collective total (the existing prepare_model_decode vote);
    # ZERO new collectives added in BS2-off state!
    assert collectives == ["prepare_model_decode"]
    assert events == []

    # Asymmetric BS2=1 on rank 0 vs BS2=0 on rank 15 via shared vote: still raises
    # cleanly on both sides with ZERO extra collectives and zero deadlock.
    collectives.clear()

    def _gather_shared_mismatch(out_list, payload, group=None):
        collectives.append("prepare_model_decode")
        out_list[:] = [
            (payload[0], payload[1], (True, False, False)),
            *[(payload[0], payload[1], (False, False, False))] * 15,
        ]

    monkeypatch.setattr(dist, "all_gather_object", _gather_shared_mismatch)
    ll_mod.prepare_model_decode(shared_model, ep_group, None)
    with pytest.raises(RuntimeError, match="Inconsistent VLLM_ILU_DSV41_IVCORE11_BS2"):
        state._initialize_bs2_lifecycle(runner_shared)
    assert collectives == ["prepare_model_decode"]
    assert events == []

    # 5. Ineligible cluster-uniform topologies/roles (e.g. PP8/DP1 kv_producer,
    #    standalone PP8/DP1, or TP2/PP1/DP8 kv_producer) with NO shared vote
    #    and all switches OFF MUST skip _initialize_bs2_lifecycle() with ZERO
    #    WORLD collectives.
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "0")
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK", "0")
    monkeypatch.delenv("VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN", raising=False)
    for role, tp, pp, dp, ep in (
        ("kv_producer", 1, 8, 1, True),
        (None, 1, 8, 1, True),
        ("kv_producer", 2, 1, 8, True),
        (None, 2, 1, 8, False),
    ):
        collectives.clear()
        events.clear()
        monkeypatch.setattr(dist, "get_world_size", lambda _n=tp * pp * dp: _n)
        monkeypatch.setattr(
            dist,
            "all_gather_object",
            lambda out_list, payload, group=None: collectives.append(
                f"unexpected:{group}"
            ),
        )
        ineligible_runner = SimpleNamespace(
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=tp,
                    pipeline_parallel_size=pp,
                    data_parallel_size=dp,
                    enable_expert_parallel=ep,
                ),
                kv_transfer_config=(
                    SimpleNamespace(kv_role=role) if role is not None else None
                ),
            ),
            get_model=lambda: SimpleNamespace(),
            speculator=None,
        )
        state._initialize_bs2_lifecycle(ineligible_runner)
        assert collectives == [], f"unexpected collectives for {(role, tp, pp, dp, ep)}"
        assert events == []

    # validate_bs2_config also explicitly rejects kv_producer when BS2=1.
    producer_cfg = SimpleNamespace(
        use_v2_model_runner=True,
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=8,
            enable_expert_parallel=True,
        ),
    )
    with pytest.raises(ValueError, match="kv_producer"):
        bs2.validate_bs2_config(producer_cfg)


def test_router_capture_fn_bypasses_fused_gate_route_and_executes_callback(
    monkeypatch,
):
    _clear_bs2_envs(monkeypatch)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def as_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    hs = as_cuda(torch.zeros((12, 5120), dtype=torch.bfloat16))
    gate_mod = SimpleNamespace(
        weight=as_cuda(torch.zeros((384, 5120), dtype=torch.bfloat16)),
        bias=None,
    )
    bias = as_cuda(torch.zeros((384,), dtype=torch.float32))
    fused_calls: list[str] = []
    fake_iv11 = SimpleNamespace(
        router=SimpleNamespace(
            make_router_partials=lambda n, dev: torch.zeros((n, 384)),
            router_gate_project_bs2=lambda *args: fused_calls.append("project"),
            router_select_bs2=lambda *args: fused_calls.append("select"),
            router_select_pruned_bs2=lambda *args: fused_calls.append("select_pruned"),
        )
    )
    monkeypatch.setattr(
        bs2_router, "load_ivcore11_kernels", lambda strict=False: fake_iv11
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setitem(
        bs2_router._PREALLOC_BUFS,
        0,
        (
            torch.zeros((12, 384)),
            torch.ones((12, 6), dtype=torch.float32),
            torch.zeros((12, 6), dtype=torch.int32),
            torch.zeros((12, 6), dtype=torch.int32),
        ),
    )

    try:
        # 1. Positive control: capture_fn=None hits fused gate+route kernel.
        router_no_cap = SimpleNamespace(
            renormalize=True,
            routed_scaling_factor=1.5,
            _hash_indices_table=None,
            e_score_correction_bias=bias,
            bias_vl=None,
            capture_fn=None,
        )
        fused_calls.clear()
        res_fused = bs2_router.try_fused_gate_route(
            hs, gate_mod, router_no_cap, None, "model.layers.1.ffn"
        )
        assert res_fused is not None
        assert fused_calls == ["project", "select"]

        # 2. Negative control: capture_fn set MUST bypass fused op and execute callback
        #    via select_experts fallback.
        captured: list[tuple[torch.Tensor, torch.Tensor]] = []

        def _capture_cb(w: torch.Tensor, ids: torch.Tensor) -> None:
            captured.append((w, ids))

        def _fallback_select_experts(**kw):
            w_out = torch.full((12, 6), 0.25, dtype=torch.float32)
            ids_out = torch.arange(6, dtype=torch.int32).unsqueeze(0).expand(12, 6)
            router_with_cap.capture_fn(w_out, ids_out)
            return w_out, ids_out

        router_with_cap = SimpleNamespace(
            renormalize=True,
            routed_scaling_factor=1.5,
            _hash_indices_table=None,
            e_score_correction_bias=bias,
            bias_vl=None,
            capture_fn=_capture_cb,
            select_experts=_fallback_select_experts,
        )
        fused_calls.clear()
        res_cap = bs2_router.try_fused_gate_route(
            hs, gate_mod, router_with_cap, None, "model.layers.1.ffn"
        )
        assert res_cap is None
        assert fused_calls == []
        # Fallback path runs select_experts and triggers capture_fn.
        w_fb, ids_fb = router_with_cap.select_experts(hidden_states=hs)
        assert len(captured) == 1
        assert torch.equal(captured[0][0], w_fb) and torch.equal(captured[0][1], ids_fb)
    finally:
        bs2_router.release_router_buffers()


@requires_corex11
def test_mhc_fn_io_cache_inplace_reload_preserves_cudagraph_on_gpu(
    monkeypatch, require_dsv41_kernels_ivcore11
):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import (
        dspark as iv11_dspark,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import mhc as iv11_mhc
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import (
        model as iv11_model,
    )

    _clear_bs2_envs(monkeypatch)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    dev = torch.device("cuda:0")

    hc_mult, hidden = 4, 5120
    mix_hc, hc_dim = (2 + hc_mult) * hc_mult, hc_mult * hidden
    gen = torch.Generator(device=dev).manual_seed(77)

    layer = torch.nn.Module()
    layer.hc_attn_fn = torch.nn.Parameter(
        torch.randn((mix_hc, hc_dim), dtype=torch.float32, device=dev, generator=gen)
        * 0.05,
        requires_grad=False,
    )
    layer.hc_ffn_fn = torch.nn.Parameter(
        torch.randn((mix_hc, hc_dim), dtype=torch.float32, device=dev, generator=gen)
        * 0.05,
        requires_grad=False,
    )
    layer.hc_attn_scale = torch.nn.Parameter(
        torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32, device=dev),
        requires_grad=False,
    )
    layer.hc_ffn_scale = torch.nn.Parameter(
        torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32, device=dev),
        requires_grad=False,
    )
    layer.hc_attn_base = torch.nn.Parameter(
        torch.zeros((mix_hc,), dtype=torch.float32, device=dev), requires_grad=False
    )
    layer.hc_ffn_base = torch.nn.Parameter(
        torch.zeros((mix_hc,), dtype=torch.float32, device=dev), requires_grad=False
    )
    # Populate _hc_fn_io_cache strictly INSIDE torch.inference_mode() (exact
    # serving warmup condition -> inference tensors!), then exit inference_mode().
    with torch.inference_mode():
        layer._hc_fn_io_cache = {
            "attn": layer.hc_attn_fn.to(torch.bfloat16).contiguous(),
            "ffn": layer.hc_ffn_fn.to(torch.bfloat16).contiguous(),
        }
    assert layer._hc_fn_io_cache["attn"].is_inference() is True
    assert layer._hc_fn_io_cache["ffn"].is_inference() is True
    assert not torch.is_inference_mode_enabled()
    container = torch.nn.Module()
    container.layer0 = layer

    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    worker_stub = object.__new__(IluWorker)
    container._ilu_on_weight_reload = (
        iv11_model.IluDeepseekV41ForCausalLM._ilu_on_weight_reload.__get__(container)
    )
    iv11_mhc.bind_ivcore11_post_weight_reload(container)

    orig_attn_ptr = layer._hc_fn_io_cache["attn"].data_ptr()
    orig_ffn_ptr = layer._hc_fn_io_cache["ffn"].data_ptr()

    x = torch.randn(
        (12, hc_mult, hidden), dtype=torch.bfloat16, device=dev, generator=gen
    )
    pre_in = torch.full((12, hc_mult), 0.25, dtype=torch.float32, device=dev)

    def run_pair(attn_io: torch.Tensor, ffn_io: torch.Tensor):
        a = iv11_mhc.hc_pre_mixes(
            x,
            layer.hc_attn_fn,
            layer.hc_attn_scale,
            layer.hc_attn_base,
            pre_in,
            norm_eps=1e-6,
            hc_mult=hc_mult,
            sinkhorn_iters=20,
            hc_eps=1e-6,
            post_mult=2.0,
            hc_fn_io=attn_io,
        )
        f = iv11_mhc.hc_pre_mixes(
            x,
            layer.hc_ffn_fn,
            layer.hc_ffn_scale,
            layer.hc_ffn_base,
            pre_in,
            norm_eps=1e-6,
            hc_mult=hc_mult,
            sinkhorn_iters=20,
            hc_eps=1e-6,
            post_mult=2.0,
            hc_fn_io=ffn_io,
        )
        return a, f

    # Warm up and capture FULL CUDA Graph reading cached attn & ffn io buffers.
    eager_before = run_pair(layer._hc_fn_io_cache["attn"], layer._hc_fn_io_cache["ffn"])
    eager_before = tuple(tuple(t.clone() for t in grp) for grp in eager_before)

    torch.cuda.synchronize(dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_out = run_pair(
            layer._hc_fn_io_cache["attn"], layer._hc_fn_io_cache["ffn"]
        )
    g.replay()
    torch.cuda.synchronize(dev)
    for g_grp, e_grp in zip(graph_out, eager_before):
        for gt, et in zip(g_grp, e_grp):
            torch.testing.assert_close(gt, et, rtol=0, atol=0)

    # Update BOTH hc_attn_fn and hc_ffn_fn in place -> reload -> replay SAME graph.
    gen2 = torch.Generator(device=dev).manual_seed(99)
    layer.hc_attn_fn.data.copy_(
        torch.randn((mix_hc, hc_dim), dtype=torch.float32, device=dev, generator=gen2)
        * 0.15
        + 0.1
    )
    layer.hc_ffn_fn.data.copy_(
        torch.randn((mix_hc, hc_dim), dtype=torch.float32, device=dev, generator=gen2)
        * 0.15
        - 0.1
    )
    # Trigger reload OUTSIDE inference_mode() via IluWorker._refresh_reloaded_model_weights
    # (exact IluWorker.reload_weights / finish_weight_update path, BS2=1 Target).
    assert not torch.is_inference_mode_enabled()
    worker_stub._refresh_reloaded_model_weights(container)

    # Device addresses MUST be preserved and cache contents MUST match updated weights.
    assert layer._hc_fn_io_cache["attn"].data_ptr() == orig_attn_ptr
    assert layer._hc_fn_io_cache["ffn"].data_ptr() == orig_ffn_ptr
    assert torch.equal(
        layer._hc_fn_io_cache["attn"], layer.hc_attn_fn.to(torch.bfloat16)
    )
    assert torch.equal(layer._hc_fn_io_cache["ffn"], layer.hc_ffn_fn.to(torch.bfloat16))

    # Replay the EXACT SAME CUDA Graph without recapturing and compare to fresh eager.
    g.replay()
    torch.cuda.synchronize(dev)
    graph_after = tuple(tuple(t.clone() for t in grp) for grp in graph_out)
    eager_fresh = run_pair(
        layer.hc_attn_fn.to(torch.bfloat16).contiguous(),
        layer.hc_ffn_fn.to(torch.bfloat16).contiguous(),
    )
    for g_grp, b_grp, f_grp in zip(graph_after, eager_before, eager_fresh):
        # post_mix (index 0) and comb_mix (index 1) depend directly on hc_*_fn.
        assert not torch.allclose(g_grp[0], b_grp[0], rtol=1e-2, atol=1e-2)
        for gt, ft in zip(g_grp, f_grp):
            torch.testing.assert_close(gt, ft, rtol=0, atol=0)

    # Also verify DSpark reload OUTSIDE inference_mode() via IluWorker entrypoint
    # refreshes inference-tensor _hc_fn_io_cache in place for both BS2=1 and BS2=0.
    container._ilu_on_weight_reload = (
        iv11_dspark.IluDSparkV41DraftModel._ilu_on_weight_reload.__get__(container)
    )
    for bs2_flag, fill_val in (("1", 0.25), ("0", -0.25)):
        monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", bs2_flag)
        layer.hc_attn_fn.data.fill_(fill_val)
        layer.hc_ffn_fn.data.fill_(-fill_val)
        assert not torch.is_inference_mode_enabled()
        worker_stub._refresh_reloaded_model_weights(container)
        assert layer._hc_fn_io_cache["attn"].data_ptr() == orig_attn_ptr
        assert layer._hc_fn_io_cache["ffn"].data_ptr() == orig_ffn_ptr
        assert torch.all(layer._hc_fn_io_cache["attn"] == fill_val)
        assert torch.all(layer._hc_fn_io_cache["ffn"] == -fill_val)

    # BS2=0 Target regression (PERF=1, BS2=0): go through the ACTUAL Worker
    # hot-reload entrypoint OUTSIDE inference_mode(), WITHOUT calling
    # refresh_mhc_fn_io_caches directly, and replay the SAME graph.
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "0")
    assert bs2.bs2_enabled() is False

    container._ilu_on_weight_reload = (
        iv11_model.IluDeepseekV41ForCausalLM._ilu_on_weight_reload.__get__(container)
    )
    bs2_panel_called = False
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import (
        shared_expert as bs2_shared,
    )

    def _fail_bs2_panel(*args, **kwargs):
        nonlocal bs2_panel_called
        bs2_panel_called = True
        raise AssertionError("BS2-only prepare_shared_panels must not run when BS2=0")

    monkeypatch.setattr(bs2_shared, "prepare_shared_panels", _fail_bs2_panel)

    gen3 = torch.Generator(device=dev).manual_seed(314)
    layer.hc_attn_fn.data.copy_(
        torch.randn((mix_hc, hc_dim), dtype=torch.float32, device=dev, generator=gen3)
        * 0.12
        - 0.05
    )
    layer.hc_ffn_fn.data.copy_(
        torch.randn((mix_hc, hc_dim), dtype=torch.float32, device=dev, generator=gen3)
        * 0.12
        + 0.05
    )
    # Invoke the real Worker reload entrypoint.
    assert not torch.is_inference_mode_enabled()
    worker_stub._refresh_reloaded_model_weights(container)
    assert bs2_panel_called is False
    assert layer._hc_fn_io_cache["attn"].data_ptr() == orig_attn_ptr
    assert layer._hc_fn_io_cache["ffn"].data_ptr() == orig_ffn_ptr

    # Replay the EXACT SAME CUDA Graph without recapturing and match fresh eager.
    g.replay()
    torch.cuda.synchronize(dev)
    graph_bs2_off = tuple(tuple(t.clone() for t in grp) for grp in graph_out)
    eager_bs2_off = run_pair(
        layer.hc_attn_fn.to(torch.bfloat16).contiguous(),
        layer.hc_ffn_fn.to(torch.bfloat16).contiguous(),
    )
    for g_grp, prev_grp, f_grp in zip(graph_bs2_off, graph_after, eager_bs2_off):
        assert not torch.allclose(g_grp[0], prev_grp[0], rtol=1e-2, atol=1e-2)
        for gt, ft in zip(g_grp, f_grp):
            torch.testing.assert_close(gt, ft, rtol=0, atol=0)


def test_initialize_bs2_runtime_staged_ep_consensus_prevents_collective_hang(
    monkeypatch,
):
    import torch.distributed as dist
    from vllm import distributed as vllm_dist

    _clear_bs2_envs(monkeypatch)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")

    rt = bs2_rt.get_bs2_runtime()
    rt.shutdown()

    ep_group = SimpleNamespace(world_size=16, rank_in_group=0, cpu_group="EP_CPU")
    tp_group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group="TP_CPU")
    events: list[str] = []
    shutdown_count = {"n": 0}
    orig_shutdown = rt.shutdown

    def _spy_shutdown():
        shutdown_count["n"] += 1
        return orig_shutdown()

    monkeypatch.setattr(rt, "shutdown", _spy_shutdown)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(vllm_dist, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(vllm_dist, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        bs2_rt, "load_ivcore11_kernels", lambda strict=False: SimpleNamespace()
    )
    monkeypatch.setattr(
        bs2_rt, "preallocate_router_buffers", lambda dev: events.append("router")
    )
    monkeypatch.setattr(
        rt, "preallocate_warmup_buffers", lambda dev: events.append("warmup_bufs")
    )
    monkeypatch.setattr(
        bs2_rt,
        "preallocate_sampling_workspace",
        lambda dev, rows: events.append(f"sampling:{rows}"),
    )
    monkeypatch.setattr(
        bs2_rt, "prepare_shared_panels", lambda m: events.append("panels")
    )
    monkeypatch.setattr(
        bs2_rt, "prepare_dspark_context_kv_pack", lambda m: events.append("ctx_kv")
    )
    monkeypatch.setattr(
        bs2_rt, "_bind_runner_hooks", lambda _rt, _r: events.append("patches")
    )
    monkeypatch.setattr(rt, "ensure_groups", lambda: events.append("ensure_groups"))
    monkeypatch.setattr(
        rt, "preallocate_target_buffers", lambda m: events.append("target_bufs")
    )
    monkeypatch.setattr(
        rt, "preallocate_engram_buffers", lambda m: events.append("engram_bufs")
    )
    monkeypatch.setattr(
        rt,
        "preallocate_draft_buffers",
        lambda s, fallback_lm_head=None: events.append("draft_bufs"),
    )
    monkeypatch.setattr(
        bs2_rt,
        "DirectWobPost",
        lambda grp: (
            events.append("direct_wob") or SimpleNamespace(close=lambda: None)
        ),
    )

    dummy_model = torch.nn.Module()
    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=128),
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(num_speculative_tokens=5)
        ),
        get_model=lambda: dummy_model,
        speculator=None,
    )

    try:
        # 1. Stage 1 failure on a remote rank while rank 0 succeeds:
        #    rank 0 MUST NOT enter ensure_groups(), rolls back via shutdown(), rt.active stays False.
        events.clear()
        shutdown_count["n"] = 0
        monkeypatch.setattr(
            dist,
            "all_gather_object",
            lambda out_list, ok, group=None: (
                events.append(f"vote:{group}:{ok}")
                or out_list.__setitem__(slice(None), [bool(ok), False] + [True] * 14)
            ),
        )
        with pytest.raises(RuntimeError, match="local preallocation failed"):
            bs2_rt.initialize_bs2_runtime(runner)
        assert "ensure_groups" not in events
        assert "direct_wob" not in events
        assert "vote:EP_CPU:True" in events
        assert shutdown_count["n"] == 1
        assert rt.active is False and rt.model_runner is None

        # 2. Stage 1 failure on rank 0 while remote ranks succeed:
        #    rank 0 still votes False on EP_CPU so peers never enter ensure_groups().
        events.clear()
        shutdown_count["n"] = 0
        monkeypatch.setattr(
            bs2_rt,
            "preallocate_router_buffers",
            lambda dev: (_ for _ in ()).throw(RuntimeError("router OOM")),
        )
        monkeypatch.setattr(
            dist,
            "all_gather_object",
            lambda out_list, ok, group=None: (
                events.append(f"vote:{group}:{ok}")
                or out_list.__setitem__(slice(None), [bool(ok)] + [True] * 15)
            ),
        )
        with pytest.raises(RuntimeError, match="router OOM"):
            bs2_rt.initialize_bs2_runtime(runner)
        assert "ensure_groups" not in events
        assert "vote:EP_CPU:False" in events
        assert shutdown_count["n"] == 1
        assert rt.active is False and rt.model_runner is None

        # 3. Stage 2 failure (prepare_shared_panels OOM on 1 rank):
        #    MUST abort via Stage 2 EP_CPU vote BEFORE any rank enters DirectWobPost.
        monkeypatch.setattr(
            bs2_rt, "preallocate_router_buffers", lambda dev: events.append("router")
        )
        monkeypatch.setattr(
            bs2_rt,
            "prepare_shared_panels",
            lambda m: (_ for _ in ()).throw(RuntimeError("shared panel OOM")),
        )
        events.clear()
        shutdown_count["n"] = 0
        stage_num = {"i": 0}

        def _gather_stage2_fail(out_list, ok, group=None):
            stage_num["i"] += 1
            events.append(f"vote{stage_num['i']}:{group}:{ok}")
            if stage_num["i"] == 1:
                out_list[:] = [True] * 16
            else:
                out_list[:] = [bool(ok)] + [True] * 15

        monkeypatch.setattr(dist, "all_gather_object", _gather_stage2_fail)
        with pytest.raises(RuntimeError, match="shared panel OOM"):
            bs2_rt.initialize_bs2_runtime(runner)
        assert "ensure_groups" in events
        assert "direct_wob" not in events
        assert "vote2:EP_CPU:False" in events
        assert shutdown_count["n"] == 1
        assert rt.active is False and rt.model_runner is None

        # 4. All stages succeed -> rt.active becomes True only after Stage 3 + patches.
        monkeypatch.setattr(
            bs2_rt, "prepare_shared_panels", lambda m: events.append("panels")
        )
        events.clear()
        shutdown_count["n"] = 0
        monkeypatch.setattr(
            dist,
            "all_gather_object",
            lambda out_list, ok, group=None: (
                events.append(f"vote:{group}:{ok}")
                or out_list.__setitem__(slice(None), [bool(ok)] * 16)
            ),
        )
        out_rt = bs2_rt.initialize_bs2_runtime(runner)
        assert out_rt is rt and rt.active is True
        assert shutdown_count["n"] == 0
        assert events.index("ensure_groups") < events.index("panels")
        assert events.index("panels") < events.index("direct_wob")
        assert events.index("direct_wob") < events.index("patches")
    finally:
        orig_shutdown()


def test_ensure_groups_warmup_buffer_alloc_failure_avoids_collective_hang(monkeypatch):
    import torch.distributed as dist
    from vllm import distributed as vllm_dist

    rt = bs2_rt.Bs2RuntimeState()
    rt.g4_group = "G4_GRP"
    rt.g4_rank = 0
    rt.socket8_group = "S8_GRP"
    rt.socket8_rank = 0
    ep_group = SimpleNamespace(world_size=16, rank_in_group=0, cpu_group="EP_CPU")
    collectives_called: list[str] = []

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 16)
    monkeypatch.setattr(vllm_dist, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(
        vllm_dist,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=2, rank_in_group=0),
    )
    monkeypatch.setattr(
        vllm_dist,
        "get_dp_group",
        lambda: SimpleNamespace(world_size=8, rank_in_group=0),
    )
    monkeypatch.setattr(
        vllm_dist,
        "get_pp_group",
        lambda: SimpleNamespace(world_size=1, rank_in_group=0),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda dev=None: SimpleNamespace(cuda_stream=101),
    )
    monkeypatch.setattr(
        dist,
        "all_gather_into_tensor",
        lambda *a, **kw: collectives_called.append("all_gather"),
    )
    monkeypatch.setattr(
        dist,
        "all_to_all_single",
        lambda *a, **kw: collectives_called.append("all_to_all"),
    )

    # 1. Single-rank OOM during standalone ensure_groups() warmup buffer alloc:
    #    both failing rank and succeeding peer MUST abort BEFORE G=4/Socket-8 collectives.
    monkeypatch.setattr(
        rt,
        "preallocate_warmup_buffers",
        lambda dev: (_ for _ in ()).throw(RuntimeError("warmup tensor OOM")),
    )
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out_list, ok, group=None: out_list.__setitem__(
            slice(None), [bool(ok)] + [True] * 15
        ),
    )
    with pytest.raises(RuntimeError, match="warmup tensor OOM"):
        rt.ensure_groups()
    assert collectives_called == []

    # 2. Peer rank failed warmup buffer alloc while local rank succeeded:
    #    local rank MUST NOT submit G=4 or Socket-8 collectives.
    fake_bufs = tuple(torch.zeros((1,)) for _ in range(7))
    monkeypatch.setattr(
        rt,
        "preallocate_warmup_buffers",
        lambda dev: (
            rt.lane_keys.__setitem__(0, torch.zeros((64,), dtype=torch.int32))
            or rt.warmup_bufs.__setitem__(0, fake_bufs)
            or fake_bufs
        ),
    )
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out_list, ok, group=None: out_list.__setitem__(
            slice(None), [bool(ok), False] + [True] * 14
        ),
    )
    rt.warmup_bufs.clear()
    rt.lane_keys.clear()
    with pytest.raises(RuntimeError, match="remote rank failed"):
        rt.ensure_groups()
    assert collectives_called == []


def test_worker_weight_reload_instance_isolation_and_alternating_target_draft(
    monkeypatch,
):
    from vllm.v1.worker.gpu_worker import Worker as BaseWorker

    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_ixmm_ll_decode as ll_mod,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import mhc as iv11_mhc
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    # 1. Shared refresh_model_decode_scales must remain the original unmodified function.
    assert ll_mod.refresh_model_decode_scales.__module__ == ll_mod.__name__
    assert ll_mod.refresh_model_decode_scales.__name__ == "refresh_model_decode_scales"

    reload_log: list[tuple[str, bool]] = []

    def make_iv11_model(tag: str) -> torch.nn.Module:
        m = torch.nn.Module()
        m._ilu_on_weight_reload = lambda: reload_log.append(
            (tag, torch.is_inference_mode_enabled())
        )
        iv11_mhc.bind_ivcore11_post_weight_reload(m)
        return m

    class _NonTargetModel(torch.nn.Module):
        pass

    monkeypatch.setattr(BaseWorker, "reload_weights", lambda self, *a, **kw: None)
    monkeypatch.setattr(BaseWorker, "finish_weight_update", lambda self: None)
    monkeypatch.setattr(ll_mod, "refresh_model_decode_scales", lambda m: None)
    from vllm_iluvatar.model_executor.layers import utils as layer_utils

    monkeypatch.setattr(layer_utils, "invalidate_fp8_weight_cache", lambda m: None)

    # Test BOTH initialization orders in the same process:
    #   (iv11 first, non-target second) AND (non-target first, iv11 second).
    for init_order in ("iv11_first", "other_first"):
        reload_log.clear()
        if init_order == "iv11_first":
            target_m = make_iv11_model("target")
            draft_m = make_iv11_model("draft")
            other_m = _NonTargetModel()
        else:
            other_m = _NonTargetModel()
            target_m = make_iv11_model("target")
            draft_m = make_iv11_model("draft")

        assert not hasattr(other_m, "_ilu_post_weight_reload")

        worker = object.__new__(IluWorker)
        worker._cq_worker_state = None
        worker._weight_update_is_draft = False
        worker.get_model = lambda _m=target_m: _m
        worker.get_draft_model = lambda _d=draft_m: _d

        # Alternating Target (reload_weights) -> Draft (finish_weight_update)
        # -> Target (finish_weight_update) refreshes ONLY the selected instance once.
        worker.reload_weights()
        assert reload_log == [("target", True)]

        worker._weight_update_is_draft = True
        worker.finish_weight_update()
        assert reload_log == [("target", True), ("draft", True)]

        worker._weight_update_is_draft = False
        worker.finish_weight_update()
        assert reload_log == [("target", True), ("draft", True), ("target", True)]

        # Non-target model in the same process NEVER triggers ivcore11 callback.
        worker_other = object.__new__(IluWorker)
        worker_other._cq_worker_state = None
        worker_other._weight_update_is_draft = False
        worker_other.get_model = lambda _o=other_m: _o
        worker_other.get_draft_model = lambda _o=other_m: _o
        worker_other.reload_weights()
        worker_other.finish_weight_update()
        assert reload_log == [("target", True), ("draft", True), ("target", True)]


def test_bs2_side_streams_disabled_on_corex5_and_enabled_on_corex4(monkeypatch):
    import sys

    for ver, expected in (
        ("0.8.0+corex.4.4.4.1", True),
        ("0.9.0+corex.5.0.1", False),
    ):
        monkeypatch.setattr(bs2, "_COREX5_SIDE_STREAM_BUG", None)
        monkeypatch.setitem(sys.modules, "ixformer", SimpleNamespace(__version__=ver))
        assert bs2.bs2_side_streams_enabled() is expected
    monkeypatch.setattr(bs2, "_COREX5_SIDE_STREAM_BUG", None)


@requires_corex11
def test_dspark_fallback_context_wkv_cache_inplace_reload_on_gpu(
    monkeypatch, require_dsv41_kernels_ivcore11
):
    import ixformer.inference.functions as ixfshared
    from vllm import _custom_ops as ops
    from vllm.v1.worker.gpu_worker import Worker as BaseWorker

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import (
        dspark as iv11_dspark,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import mhc as iv11_mhc
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    _clear_bs2_envs(monkeypatch)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setattr(BaseWorker, "finish_weight_update", lambda self: None)
    dev = torch.device("cuda:0")

    def make_draft_stub(w_data: torch.Tensor, s_data: torch.Tensor):
        attn = torch.nn.Module()
        attn.hidden_size = 5120
        attn.q_lora_rank = 1280
        attn.head_dim = 512
        attn.kv_cache_dtype = "auto"
        attn.eps = 1e-6
        attn.cos_sin = torch.zeros((128, 64), dtype=torch.float32, device=dev)
        fused = torch.nn.Module()
        fused.weight = torch.nn.Parameter(w_data.clone(), requires_grad=False)
        fused.weight_scale = torch.nn.Parameter(s_data.clone(), requires_grad=False)
        fused.input_scale = None
        fused.bias = None
        attn.fused_wqa_wkv = fused
        attn.kv_norm = lambda t: t
        layer = torch.nn.Module()
        layer.attn = attn
        inner = torch.nn.Module()
        inner.layers = torch.nn.ModuleList([layer])
        inner.precompute_and_store_context_kv = (
            iv11_dspark.IluDSparkV41Model.precompute_and_store_context_kv.__get__(inner)
        )
        outer = torch.nn.Module()
        outer.model = inner
        outer._ilu_on_weight_reload = (
            iv11_dspark.IluDSparkV41DraftModel._ilu_on_weight_reload.__get__(outer)
        )
        iv11_mhc.bind_ivcore11_post_weight_reload(outer)
        return outer, inner, attn

    captured_kvs: list[torch.Tensor] = []
    monkeypatch.setattr(
        iv11_dspark,
        "_insert_context_kv",
        lambda attn, kv, pos, slot: captured_kvs.append(kv.clone()),
    )

    gen = torch.Generator(device=dev).manual_seed(55)
    w_init = torch.randint(
        -20, 21, (5120, 1792), dtype=torch.int8, device=dev, generator=gen
    )
    s_init = torch.rand((1792,), dtype=torch.float32, device=dev, generator=gen) * 0.02

    # Test BOTH BS2=0 (8 rows) AND BS2=1 with >64 rows (72 rows -> fallback path).
    for bs2_flag, n_rows in (("0", 8), ("1", 72)):
        monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", bs2_flag)
        outer, inner, attn = make_draft_stub(w_init, s_init)
        x = torch.randn((n_rows, 5120), dtype=torch.bfloat16, device=dev, generator=gen)
        pos = torch.arange(n_rows, dtype=torch.int32, device=dev)
        slots = torch.arange(n_rows, dtype=torch.int32, device=dev)

        # 1. First call populates inference-tensor _context_wkv_weight/_scale (NN slice).
        captured_kvs.clear()
        inner.precompute_and_store_context_kv(x, pos, slots)
        kv_before = captured_kvs[-1]
        assert attn._context_wkv_weight.is_inference() is True
        assert attn._context_wkv_fmt == "NN"
        assert (
            attn._context_wkv_weight.data_ptr() != attn.fused_wqa_wkv.weight.data_ptr()
        )
        orig_w_ptr = attn._context_wkv_weight.data_ptr()
        orig_s_ptr = attn._context_wkv_scale.data_ptr()

        # 2. Capture CUDA Graph reading the cached _context_wkv_weight / _context_wkv_scale.
        x_q, x_s, _ = ops.scaled_int8_quant(x.contiguous(), None, None, symmetric=True)
        kv_graph = torch.empty((n_rows, 512), dtype=torch.bfloat16, device=dev)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ixfshared.w8a8(
                x_q,
                attn._context_wkv_weight,
                x_s,
                attn._context_wkv_scale,
                None,
                format=attn._context_wkv_fmt,
                output=kv_graph,
                out_dtype=torch.bfloat16,
            )
        g.replay()
        torch.cuda.synchronize(dev)
        torch.testing.assert_close(kv_graph, kv_before, rtol=0, atol=0)

        # 3. Mutate weights in place OUTSIDE inference_mode() and trigger reload
        #    through the real IluWorker.finish_weight_update() draft entrypoint.
        w_new = torch.randint(
            -30, 31, (5120, 1792), dtype=torch.int8, device=dev, generator=gen
        )
        s_new = (
            torch.rand((1792,), dtype=torch.float32, device=dev, generator=gen) * 0.03
        )
        attn.fused_wqa_wkv.weight.data.copy_(w_new)
        attn.fused_wqa_wkv.weight_scale.data.copy_(s_new)

        worker = object.__new__(IluWorker)
        worker._cq_worker_state = None
        worker._weight_update_is_draft = True
        worker.get_draft_model = lambda _m=outer: _m
        worker.get_model = lambda: None
        assert not torch.is_inference_mode_enabled()
        worker.finish_weight_update()

        # Addresses must be preserved and contents must match the new NN slice.
        assert attn._context_wkv_weight.data_ptr() == orig_w_ptr
        assert attn._context_wkv_scale.data_ptr() == orig_s_ptr
        assert torch.equal(attn._context_wkv_weight, w_new[:, 1280:])
        assert torch.equal(attn._context_wkv_scale, s_new[1280:])

        # 4. Replay the EXACT SAME CUDA Graph AND call fallback precompute, and
        #    compare both against a freshly constructed model with the new weights.
        g.replay()
        torch.cuda.synchronize(dev)
        captured_kvs.clear()
        inner.precompute_and_store_context_kv(x, pos, slots)
        kv_after_fallback = captured_kvs[-1]

        _, fresh_inner, _ = make_draft_stub(w_new, s_new)
        captured_kvs.clear()
        fresh_inner.precompute_and_store_context_kv(x, pos, slots)
        kv_fresh = captured_kvs[-1]

        assert not torch.allclose(kv_graph, kv_before, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(kv_graph, kv_fresh, rtol=0, atol=0)
        torch.testing.assert_close(kv_after_fallback, kv_fresh, rtol=0, atol=0)


def test_direct_wob_post_close_two_stage_fault_isolation_and_retry(monkeypatch):
    """Verify DirectWobPost.close() 2-stage collective consensus across TP ranks.

    Covers single-rank synchronize failure, single-rank close_peer failure,
    and collective vote failure across both ranks, proving neither rank calls
    direct_wob_free before peer safety is confirmed and retries never double-free.
    """
    import threading

    import torch.distributed as dist

    def _make_pair(
        *,
        fail_sync_ranks: set[int] | None = None,
        fail_close_ranks: set[int] | None = None,
        fail_vote_stage: int | None = None,
        peer_ptrs: tuple[int, int] = (0x300, 0x400),
    ):
        fail_sync = set(fail_sync_ranks or ())
        fail_close = set(fail_close_ranks or ())
        events: list[tuple[int, str]] = []
        sync_calls = {0: 0, 1: 0}
        close_calls = {0: 0, 1: 0}
        free_calls = {0: 0, 1: 0}
        vote_lock = threading.Lock()
        vote_round = {"idx": 0}
        round_payloads: dict[int, list[Any]] = {}
        round_barriers: dict[int, threading.Barrier] = {}

        def _make_wob(rank: int) -> bs2_mhc.DirectWobPost:
            w = object.__new__(bs2_mhc.DirectWobPost)
            w.rank = rank
            w.dev_idx = rank
            w.local_ptr = 0x100 + rank
            w.peer_ptr = peer_ptrs[rank]
            w._cpu_group = "TP_CPU"
            w._closed = False
            w._closing = False
            w._gpu_synced = False
            w.enabled_layer = 3
            w.pending_layer = 3

            def _close_peer(ptr, dev, _r=rank):
                close_calls[_r] += 1
                events.append((_r, f"close_peer:{ptr:#x}"))
                if _r in fail_close:
                    raise RuntimeError(f"rank {_r} close_peer boom")

            def _free(ptr, dev, _r=rank):
                free_calls[_r] += 1
                events.append((_r, f"free:{ptr:#x}"))

            w._iv11 = SimpleNamespace(
                ep_comm=SimpleNamespace(
                    direct_wob_close_peer=_close_peer,
                    direct_wob_free=_free,
                )
            )
            return w

        def _sync(dev):
            r = dev.index
            sync_calls[r] += 1
            events.append((r, "sync"))
            if r in fail_sync:
                raise RuntimeError(f"rank {r} sync boom")

        tl = threading.local()

        def _all_gather_object(out_list, obj, group=None):
            rank = tl.rank
            with vote_lock:
                ridx = tl.vote_idx
                tl.vote_idx += 1
                if ridx not in round_barriers:
                    round_barriers[ridx] = threading.Barrier(2, timeout=5.0)
                    round_payloads[ridx] = [None, None]
                b = round_barriers[ridx]
                buf = round_payloads[ridx]
            buf[rank] = obj
            b.wait()
            if fail_vote_stage is not None and ridx == fail_vote_stage:
                raise RuntimeError(f"vote stage {ridx} timeout")
            out_list[:] = list(buf)

        def _run_both(wobs):
            errs: dict[int, Exception | None] = {0: None, 1: None}

            def _worker(r):
                tl.rank = r
                tl.vote_idx = vote_round["idx"]
                try:
                    wobs[r].close(collective=True)
                except Exception as exc:
                    errs[r] = exc

            t0 = threading.Thread(target=_worker, args=(0,))
            t1 = threading.Thread(target=_worker, args=(1,))
            t0.start()
            t1.start()
            t0.join(timeout=5.0)
            t1.join(timeout=5.0)
            assert not t0.is_alive() and not t1.is_alive()
            vote_round["idx"] = max(round_barriers.keys(), default=-1) + 1
            return errs

        return (
            [_make_wob(0), _make_wob(1)],
            _sync,
            _all_gather_object,
            _run_both,
            fail_sync,
            fail_close,
            sync_calls,
            close_calls,
            free_calls,
            events,
        )

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    # 1. Single-rank synchronize failure: NEITHER rank unmaps peer or frees local;
    #    handles stay preserved; once fault clears, retry finishes cleanly without
    #    re-syncing the already-synced rank or double-freeing.
    wobs, _sync, _ago, _run_both, fail_sync, _, sync_c, close_c, free_c, _ = _make_pair(
        fail_sync_ranks={1}
    )
    monkeypatch.setattr(torch.cuda, "synchronize", _sync)
    monkeypatch.setattr(dist, "all_gather_object", _ago)
    errs = _run_both(wobs)
    assert isinstance(errs[0], RuntimeError) and "synchronize" in str(errs[0])
    assert isinstance(errs[1], RuntimeError) and "synchronize" in str(errs[1])
    assert close_c == {0: 0, 1: 0}
    assert free_c == {0: 0, 1: 0}
    assert wobs[0].peer_ptr == 0x300 and wobs[1].peer_ptr == 0x400
    assert wobs[0].local_ptr == 0x100 and wobs[1].local_ptr == 0x101
    assert not wobs[0]._closed and not wobs[1]._closed
    assert wobs[0]._closing and wobs[1]._closing
    assert wobs[0]._gpu_synced and not wobs[1]._gpu_synced
    # Retry after fault clears: rank 0 skips redundant sync, both close & free once.
    fail_sync.clear()
    errs = _run_both(wobs)
    assert errs == {0: None, 1: None}
    assert sync_c == {0: 1, 1: 2}
    assert close_c == {0: 1, 1: 1}
    assert free_c == {0: 1, 1: 1}
    assert wobs[0]._closed and wobs[1]._closed
    # Repeated close after completion is a strict no-op (no double-free).
    assert _run_both(wobs) == {0: None, 1: None}
    assert free_c == {0: 1, 1: 1}

    # 2. Single-rank close_peer failure: rank 0 unmaps peer (peer_ptr -> 0),
    #    rank 1 keeps peer_ptr intact; NEITHER rank frees local_ptr.
    #    On retry, rank 0 does NOT double-close peer, rank 1 closes peer once,
    #    and both ranks then free local_ptr exactly once.
    wobs, _sync, _ago, _run_both, _, fail_close, sync_c, close_c, free_c, _ = (
        _make_pair(fail_close_ranks={1})
    )
    monkeypatch.setattr(torch.cuda, "synchronize", _sync)
    monkeypatch.setattr(dist, "all_gather_object", _ago)
    errs = _run_both(wobs)
    assert isinstance(errs[0], RuntimeError) and "peer unmap" in str(errs[0])
    assert isinstance(errs[1], RuntimeError) and "peer unmap" in str(errs[1])
    assert wobs[0].peer_ptr == 0 and wobs[1].peer_ptr == 0x400
    assert wobs[0].local_ptr == 0x100 and wobs[1].local_ptr == 0x101
    assert free_c == {0: 0, 1: 0}
    assert not wobs[0]._closed and not wobs[1]._closed
    fail_close.clear()
    errs = _run_both(wobs)
    assert errs == {0: None, 1: None}
    assert sync_c == {0: 1, 1: 1}
    assert close_c == {0: 1, 1: 2}
    assert free_c == {0: 1, 1: 1}
    assert wobs[0].peer_ptr == 0 and wobs[1].peer_ptr == 0
    assert wobs[0].local_ptr == 0 and wobs[1].local_ptr == 0
    assert wobs[0]._closed and wobs[1]._closed

    # 3. Collective vote failure (Stage B timeout): NEITHER rank frees local_ptr.
    wobs, _sync, _ago, _run_both, _, _, _, close_c, free_c, _ = _make_pair(
        fail_vote_stage=1
    )
    monkeypatch.setattr(torch.cuda, "synchronize", _sync)
    monkeypatch.setattr(dist, "all_gather_object", _ago)
    errs = _run_both(wobs)
    assert isinstance(errs[0], RuntimeError) and "timeout" in str(errs[0])
    assert isinstance(errs[1], RuntimeError) and "timeout" in str(errs[1])
    assert close_c == {0: 1, 1: 1}
    assert free_c == {0: 0, 1: 0}
    assert wobs[0].local_ptr == 0x100 and wobs[1].local_ptr == 0x101
    assert not wobs[0]._closed and not wobs[1]._closed


def test_bs2_instance_scoped_runner_hooks_isolate_instances_and_unbind_on_shutdown(
    monkeypatch,
):
    """Verify BS2 hooks reuse existing public wrappers via instance callbacks only.

    - CudaGraphManager.capture, GPUModelRunner.execute_model, and
      DSparkSpeculator.propose class methods are NOT re-patched.
    - Interleaved calls on a non-target manager/runner/speculator in the same
      process never trigger ensure_groups(), logits state resets, or parity sync.
    - shutdown() unbinds all callbacks cleanly (including sp_mod.gumbel_sample),
      so post-shutdown calls on the target instances do not invoke BS2 logic.
    - Repeat init -> shutdown cycles bind and unbind cleanly.
    """
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.dspark import speculator as sp_mod
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    from vllm_iluvatar.v1.worker.gpu import cudagraph_utils as ilu_cg
    from vllm_iluvatar.v1.worker.gpu import model_runner as ilu_mr
    from vllm_iluvatar.v1.worker.gpu.spec_decode.dspark import speculator as ilu_spec

    _clear_bs2_envs(monkeypatch)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")

    # Record class methods before binding: they MUST remain identical objects.
    orig_cg_cls_capture = CudaGraphManager.capture
    orig_mr_cls_exec = GPUModelRunner.execute_model
    orig_sp_cls_propose = DSparkSpeculator.propose
    orig_gumbel_fn = sp_mod.gumbel_sample

    # Build minimal public-wrapper harnesses matching origin/main's general patches.
    captured_streams: list[Any] = []
    parity_sync_calls: list[Any] = []

    rt = bs2_rt.Bs2RuntimeState()
    monkeypatch.setattr(
        rt, "ensure_groups", lambda st=None: captured_streams.append(st)
    )
    monkeypatch.setattr(
        bs2_rt,
        "_sync_same_parity_draft_logits_after_propose",
        lambda spec, idx_np: parity_sync_calls.append((spec, idx_np)),
    )

    def _raw_capture(self, create_forward_fn, progress_bar_desc="Capturing"):
        desc = SimpleNamespace(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=12,
            num_reqs=2,
            uniform_token_count=6,
        )
        fn = create_forward_fn(desc, warmup=False)
        fn(CUDAGraphMode.FULL)

    wrapped_capture = ilu_cg.make_capture(_raw_capture)
    wrapped_exec = ilu_mr.make_idle_dummy_short_circuit_execute_model(
        lambda self, scheduler_output, *a, **kw: "exec_ok"
    )

    class _FakeMgr:
        decode_query_len = 6

        def __init__(self, stream_tag: str):
            self._stream_tag = stream_tag
            self.rfg_calls = 0

        def _capture_stream(self, _desc):
            return self._stream_tag

        def capture(self, create_forward_fn, progress_bar_desc="Capturing"):
            return wrapped_capture(self, create_forward_fn, progress_bar_desc)

        def run_fullgraph(self, desc):
            self.rfg_calls += 1
            return "rfg_ok"

    class _FakeCudaLogits(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    fake_logits = torch.zeros((2, 8), dtype=torch.bfloat16).as_subclass(_FakeCudaLogits)
    fake_idx = torch.tensor([0, 1], dtype=torch.int32)
    fake_pos = torch.tensor([5, 6], dtype=torch.int32)
    sample_events: list[tuple[str, Any]] = []
    cand_gumbel_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(
        bs2_gumbel,
        "gumbel_sample",
        lambda logits, idx, temp, seeds, pos, **kw: (
            cand_gumbel_calls.append(kw) or torch.zeros(2, dtype=torch.int64)
        ),
    )

    class _FakeSpec:
        def __init__(
            self,
            name: str,
            mgr: _FakeMgr,
            *,
            set_parity_on_propose: bool = False,
            interleave_other: Any = None,
        ):
            self._name = name
            self.query_cudagraph_manager = mgr
            self._set_parity = set_parity_on_propose
            self._interleave_other = interleave_other
            self.draft_logits = torch.zeros((2, 5, 8), dtype=torch.bfloat16)
            self._d2t_scatter_index = None
            self.draft_watermarker = None
            self.use_acceptance_estimator = False
            self.use_fp64_gumbel = False
            self.temperature = torch.ones(2, dtype=torch.float32)
            self.seeds = torch.zeros(2, dtype=torch.int64)
            self._step_cols = [0, 1, 2, 3, 4]

        def _sample_logits(self, logits, idx_map, sample_pos, step):
            sample_events.append((f"stock_{self._name}", step))
            return torch.ones(2, dtype=torch.int64)

        def _ilu_community_propose(
            self,
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            *args,
            **kwargs,
        ):
            # Verify shared module symbol identity stays untouched even inside propose().
            assert sp_mod.gumbel_sample is orig_gumbel_fn
            if self._interleave_other is not None:
                # Interleave a non-target speculator call right inside target propose()!
                other = self._interleave_other
                other.propose(SimpleNamespace(idx_mapping_np=[0, 2]))
                other._sample_logits(fake_logits, fake_idx, fake_pos, 0)
                self._sample_logits(fake_logits, fake_idx, fake_pos, 0)
            if self._set_parity:
                rt.last_s8_parity_used = True
            return "propose_ok"

        def propose(self, input_batch, *args, **kwargs):
            return ilu_spec.propose(self, input_batch, None, None, None, None)

    class _FakeRunner:
        def __init__(self, mgr: _FakeMgr, spec: _FakeSpec):
            self.cudagraph_manager = mgr
            self.speculator = spec
            self.batch_sharder = SimpleNamespace(
                shard_sampler_inputs=lambda ib, go: ("sharded", "SORTED_IDX")
            )
            self.execute_model_state = "active"
            self.attn_groups = ()

        def execute_model(self, scheduler_output):
            return wrapped_exec(self, scheduler_output)

        def sample(self, hidden_states, input_batch):
            return ("sampled", rt.in_sample_logits)

    mgr_other = _FakeMgr("STREAM_OTHER_TARGET")
    dmgr_other = _FakeMgr("STREAM_OTHER_DRAFT")
    spec_other = _FakeSpec("other", dmgr_other, set_parity_on_propose=False)
    runner_other = _FakeRunner(mgr_other, spec_other)

    mgr_bs2 = _FakeMgr("STREAM_BS2_TARGET")
    dmgr_bs2 = _FakeMgr("STREAM_BS2_DRAFT")
    spec_bs2 = _FakeSpec(
        "bs2", dmgr_bs2, set_parity_on_propose=True, interleave_other=spec_other
    )
    runner_bs2 = _FakeRunner(mgr_bs2, spec_bs2)

    monkeypatch.setattr(
        "vllm_iluvatar.distributed.device_communicators.ilu_communicator.begin_multinode_graph_capture",
        lambda throwaway=False: False,
    )
    monkeypatch.setattr(
        "vllm_iluvatar.distributed.device_communicators.ilu_communicator.end_multinode_graph_capture",
        lambda: None,
    )
    monkeypatch.setattr(
        "vllm_iluvatar.v1.worker.dp_utils.set_last_all_ranks_decode_only",
        lambda _flag: None,
    )

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    # Bind strictly onto runner_bs2 (cycle 1), interleave with runner_other,
    # then shutdown and verify cycle 2 repeat init/shutdown.
    observed_t: list[tuple[str, int]] = []
    for _cycle in range(2):
        rt.model_runner = runner_bs2
        rt.lane_keys[0] = torch.arange(64, dtype=torch.int32)
        bs2_rt._bind_runner_hooks(rt, runner_bs2)
        rt.active = True

        # Shared class & module symbols MUST remain identical objects while bound.
        assert CudaGraphManager.capture is orig_cg_cls_capture
        assert GPUModelRunner.execute_model is orig_mr_cls_exec
        assert DSparkSpeculator.propose is orig_sp_cls_propose
        assert sp_mod.gumbel_sample is orig_gumbel_fn

        # 1. Capture isolation: mgr_bs2 warms its actual stream & scopes rt.in_target_cg_t;
        #    mgr_other does NOT call ensure_groups or touch rt.in_target_cg_t.
        observed_t.clear()
        captured_streams.clear()
        mgr_other.capture(
            lambda desc, warmup=False: (
                lambda mode: observed_t.append(("other", rt.in_target_cg_t))
            )
        )
        mgr_bs2.capture(
            lambda desc, warmup=False: (
                lambda mode: observed_t.append(("bs2", rt.in_target_cg_t))
            )
        )
        assert captured_streams == ["STREAM_BS2_TARGET"]
        assert observed_t == [("other", 0), ("bs2", 12)]
        assert rt.in_target_cg_t == 0

        # Replacing target manager during initialize_kv_cache binds the new manager only.
        mgr_bs2_v2 = _FakeMgr("STREAM_BS2_TARGET_V2")
        runner_bs2.cudagraph_manager = mgr_bs2_v2
        runner_bs2._ilu_on_cudagraph_managers_ready(runner_bs2)
        captured_streams.clear()
        mgr_bs2_v2.capture(
            lambda desc, warmup=False: (
                lambda mode: observed_t.append(("bs2_v2", rt.in_target_cg_t))
            )
        )
        assert captured_streams == ["STREAM_BS2_TARGET_V2"]
        assert observed_t[-1] == ("bs2_v2", 12)
        runner_bs2.cudagraph_manager = mgr_bs2

        # 2. execute_model isolation: runner_other MUST NOT clear rt logits state;
        #    runner_bs2 MUST clear it.
        rt.target_logits_valid_t = 12
        rt.in_sample_logits = True
        runner_other.execute_model("sched_other")
        assert rt.target_logits_valid_t == 12
        assert rt.in_sample_logits is True
        runner_bs2.execute_model("sched_bs2")
        assert rt.target_logits_valid_t == 0
        assert rt.in_sample_logits is False

        # 3. propose & _sample_logits isolation: spec_other MUST NOT reset
        #    last_s8_parity_used or trigger parity sync; interleaving spec_other
        #    INSIDE spec_bs2.propose() keeps spec_other on stock sampling while
        #    spec_bs2 uses instance-bound candidate Gumbel with rt.lane_keys.
        parity_sync_calls.clear()
        sample_events.clear()
        cand_gumbel_calls.clear()
        rt.last_s8_parity_used = True
        spec_other.propose(SimpleNamespace(idx_mapping_np=[0, 2]))
        assert rt.last_s8_parity_used is True
        assert parity_sync_calls == []

        spec_bs2.propose(SimpleNamespace(idx_mapping_np=[0, 2]))
        assert len(parity_sync_calls) == 1
        assert parity_sync_calls[0][0] is spec_bs2
        assert sample_events == [("stock_other", 0)]
        assert len(cand_gumbel_calls) == 1
        assert cand_gumbel_calls[0]["lane_keys"] is rt.lane_keys[0]
        assert sp_mod.gumbel_sample is orig_gumbel_fn

        # 4. Shutdown unbinds every callback and restores _sample_logits.
        rt.shutdown()
        assert sp_mod.gumbel_sample is orig_gumbel_fn
        assert not hasattr(runner_bs2, "_ilu_pre_execute_model")
        assert not hasattr(runner_bs2, "_ilu_on_cudagraph_managers_ready")
        assert not hasattr(mgr_bs2, "_ilu_cg_capture_hook")
        assert not hasattr(mgr_bs2_v2, "_ilu_cg_capture_hook")
        assert not hasattr(spec_bs2, "_ilu_pre_propose")
        assert not hasattr(spec_bs2, "_ilu_post_propose")
        assert not hasattr(spec_bs2, "_ilu_sample_sequential_override")

        # Post-shutdown calls on target instances MUST NOT invoke BS2 callbacks.
        captured_streams.clear()
        parity_sync_calls.clear()
        sample_events.clear()
        cand_gumbel_calls.clear()
        rt.target_logits_valid_t = 12
        mgr_bs2.capture(lambda desc, warmup=False: (lambda mode: None))
        mgr_bs2_v2.capture(lambda desc, warmup=False: (lambda mode: None))
        runner_bs2.execute_model("sched_post_shutdown")
        spec_bs2._sample_logits(fake_logits, fake_idx, fake_pos, 0)
        assert captured_streams == []
        assert rt.target_logits_valid_t == 12
        assert parity_sync_calls == []
        assert sample_events == [("stock_bs2", 0)]
        assert cand_gumbel_calls == []


@pytest.mark.parametrize(
    "change",
    [
        "_valid_slots",
        "is_valid_token",
        "decode_swa_indices",
        "decode_swa_lens",
        "builder",
    ],
)
@pytest.mark.parametrize("target_idx", [0, 1])
def test_bs2_try_swa_page_spans_rebuilds_on_buffer_or_builder_change_and_rejects_duplicates(
    monkeypatch, change, target_idx
):
    """Verify try_swa_page_spans detects buffer/builder mutations and rejects duplicates."""
    from copy import copy

    _clear_bs2_envs(monkeypatch)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def as_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    class IluDeepseekSparseSWAFlashMLAMetadataBuilder:
        def __init__(self) -> None:
            self.window_size = 128
            self.block_size = 64
            self.decode_threshold = 6
            self.token_to_req_indices = as_cuda(torch.zeros(12, dtype=torch.int32))
            self._valid_slots = as_cuda(torch.zeros(12, dtype=torch.int64))
            self.is_valid_token = as_cuda(torch.ones(12, dtype=torch.bool))
            self.decode_swa_indices = as_cuda(
                torch.zeros((12, 1, 128), dtype=torch.int32)
            )
            self.decode_swa_lens = as_cuda(torch.zeros(12, dtype=torch.int32))

    class _OtherBuilder:
        pass

    recorded_calls: list[tuple[list[torch.Tensor], ...]] = []
    fake_iv11 = SimpleNamespace(
        attention_writer=SimpleNamespace(
            swa_page_spans_=lambda slots, qsl, sl, req, rep, tbls, vs, iv, idx, lens: (
                recorded_calls.append((vs, iv, idx, lens))
            )
        )
    )
    monkeypatch.setattr(
        bs2_attn, "load_ivcore11_kernels", lambda strict=False: fake_iv11
    )

    builders = [IluDeepseekSparseSWAFlashMLAMetadataBuilder() for _ in range(3)]
    groups: list[list[Any]] = []
    for i in range(54):
        if i < 3:
            b = builders[i]
            groups.append([SimpleNamespace(get_metadata_builder=lambda _, _b=b: _b)])
        else:
            ob = _OtherBuilder()
            groups.append([SimpleNamespace(get_metadata_builder=lambda _, _b=ob: _b)])

    slots = as_cuda(torch.zeros((54, 12), dtype=torch.int64))
    tables = [as_cuda(torch.ones((2, 4), dtype=torch.int32)) for _ in range(54)]
    cm = SimpleNamespace(
        query_start_loc_cpu=torch.tensor([0, 6, 12], dtype=torch.int32),
        query_start_loc=as_cuda(torch.tensor([0, 6, 12], dtype=torch.int32)),
        seq_lens=as_cuda(torch.tensor([120, 50], dtype=torch.int32)),
        token_to_req_indices=lambda buf: buf,
    )

    # 1. Initial call populates cached plan for all 3 SWA builders.
    assert bs2_attn.try_swa_page_spans(groups, 0, cm, slots, tables, True, None) == 3
    first_plan = builders[0]._iv11_swa_plan
    assert len(recorded_calls) == 1

    # 2. Stable call reuses cached plan identically.
    assert bs2_attn.try_swa_page_spans(groups, 0, cm, slots, tables, True, None) == 3
    assert builders[0]._iv11_swa_plan is first_plan

    # 3. Mutate either an output buffer or builder identity on builder 0 or 1.
    b_mut = groups[target_idx][0].get_metadata_builder(0)
    if change == "builder":
        b_new = copy(b_mut)
        if target_idx == 0 and hasattr(b_new, "_iv11_swa_plan"):
            delattr(b_new, "_iv11_swa_plan")
        groups[target_idx][0].get_metadata_builder = lambda _, _b=b_new: _b
    else:
        new_buf = as_cuda(getattr(b_mut, change).clone())
        setattr(b_mut, change, new_buf)

    assert bs2_attn.try_swa_page_spans(groups, 0, cm, slots, tables, True, None) == 3
    active_first = groups[0][0].get_metadata_builder(0)
    assert active_first._iv11_swa_plan is not first_plan
    if change != "builder":
        field_idx = {
            "_valid_slots": 0,
            "is_valid_token": 1,
            "decode_swa_indices": 2,
            "decode_swa_lens": 3,
        }[change]
        assert recorded_calls[-1][field_idx][target_idx] is getattr(b_mut, change)

    # 4. Duplicate builder across two groups MUST be rejected cleanly (returns 0).
    calls_before = len(recorded_calls)
    dup_b = groups[0][0].get_metadata_builder(0)
    groups[2][0].get_metadata_builder = lambda _, _b=dup_b: _b
    assert bs2_attn.try_swa_page_spans(groups, 0, cm, slots, tables, True, None) == 0
    assert len(recorded_calls) == calls_before


def test_replica_arena_sync_and_shmem_free_fault_isolation(monkeypatch):
    """Verify ReplicaArena / ReplicaController sync & shmem_free fault isolation.

    Covers:
    1. Stage 3 warmup stream-sync failure -> close(collective=False, sync=False),
       never calling collective shmem_free when GPU completion is unconfirmed.
    2. ReplicaArena.close(collective=True, sync=True) single-rank GPU sync failure,
       collective sync-vote failure, shmem_free exception, and idempotent retry.
    3. Phase 1 pre-alloc synchronize single-rank failure aborts symmetrically
       before shmem_alloc without hanging peers.
    4. ReplicaController.refresh() single-rank synchronize failure aborts via
       EP vote without hanging peers in barrier.
    """
    import sys
    import threading

    import torch.distributed as dist

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import replica as bs2_rep

    # --- 1. Stage 3 warmup completion synchronize failure -> NO shmem_free ---
    closed_calls: list[tuple[bool, bool]] = []
    ep_group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group="EP_CPU")

    for local_sync_fail, peer_ok in ((True, True), (False, False)):
        arena = object.__new__(bs2_rep.ReplicaArena)
        arena._closed = False
        arena._closing = False
        arena._gpu_synced = False
        arena._device = torch.device("cpu")
        arena.addr = 0x5000
        arena.control = "EP_CPU"
        arena.dw = arena.cw = arena.act = arena.sa = arena.hot = arena.route = (
            arena.out
        ) = None
        arena.combine = lambda *a, **kw: None
        arena.close = lambda *, collective=True, sync=True: closed_calls.append(
            (collective, sync)
        )
        disp = SimpleNamespace(dispatch_low_latency_v2_init=lambda dw: None)

        def _stream_sync(_fail=local_sync_fail):
            if _fail:
                raise RuntimeError("warmup stream sync boom")

        monkeypatch.setattr(
            torch.cuda,
            "current_stream",
            lambda dev=None: SimpleNamespace(synchronize=_stream_sync),
        )
        stage_n = {"i": 0}

        def _gather_s3(out_list, ok, group=None, _p=peer_ok, _sn=stage_n):
            _sn["i"] += 1
            if _sn["i"] < 3:
                out_list[:] = [True, True]
            else:
                out_list[:] = [bool(ok), _p]

        monkeypatch.setattr(dist, "all_gather_object", _gather_s3)
        closed_calls.clear()
        with pytest.raises(RuntimeError, match="combine warmup completion"):
            arena._init_and_warmup_workspaces(
                ep_group, torch.device("cpu"), disp, torch.empty(1), torch.empty(1)
            )
        assert closed_calls == [(False, False)]

    # --- 2. ReplicaArena.close() 2-stage EP sync consensus & handle safety ---
    def _make_close_pair(
        *,
        fail_sync_ranks: set[int] | None = None,
        fail_vote: bool = False,
        fail_free_ranks: set[int] | None = None,
    ):
        fail_sync = set(fail_sync_ranks or ())
        fail_free = set(fail_free_ranks or ())
        sync_calls = {0: 0, 1: 0}
        free_calls = {0: 0, 1: 0}
        vote_lock = threading.Lock()
        vote_round = {"idx": 0}
        round_payloads: dict[int, list[Any]] = {}
        round_barriers: dict[int, threading.Barrier] = {}
        tl = threading.local()

        def _make_arena(rank: int):
            a = object.__new__(bs2_rep.ReplicaArena)
            a._closed = False
            a._closing = False
            a._gpu_synced = False
            a._device = torch.device("cuda", rank)
            a.addr = 0x8000 + rank
            a.control = "EP_CPU"
            a.base = a.dw = a.cw = a.mail = torch.zeros(4)

            def _free(addr, _r=rank):
                free_calls[_r] += 1
                if _r in fail_free:
                    raise RuntimeError(f"rank {_r} shmem_free boom")

            a.comm = SimpleNamespace(shmem_free=_free)
            return a

        def _sync(dev):
            r = dev.index
            sync_calls[r] += 1
            if r in fail_sync:
                raise RuntimeError(f"rank {r} sync boom")

        def _ago(out_list, obj, group=None):
            rank = tl.rank
            with vote_lock:
                ridx = tl.vote_idx
                tl.vote_idx += 1
                if ridx not in round_barriers:
                    round_barriers[ridx] = threading.Barrier(2, timeout=5.0)
                    round_payloads[ridx] = [None, None]
                b = round_barriers[ridx]
                buf = round_payloads[ridx]
            buf[rank] = obj
            b.wait()
            if fail_vote:
                raise RuntimeError("close sync vote timeout")
            out_list[:] = list(buf)

        def _run_both(ctrls):
            errs: dict[int, Exception | None] = {0: None, 1: None}

            def _worker(r):
                tl.rank = r
                tl.vote_idx = vote_round["idx"]
                try:
                    ctrls[r].close(collective=True, sync=True)
                except Exception as exc:
                    errs[r] = exc

            t0 = threading.Thread(target=_worker, args=(0,))
            t1 = threading.Thread(target=_worker, args=(1,))
            t0.start()
            t1.start()
            t0.join(timeout=5.0)
            t1.join(timeout=5.0)
            assert not t0.is_alive() and not t1.is_alive()
            vote_round["idx"] = max(round_barriers.keys(), default=-1) + 1
            return errs

        arenas = [_make_arena(0), _make_arena(1)]
        ctrls = [
            bs2_rep.ReplicaController(ep_group, {}, arenas[0]),
            bs2_rep.ReplicaController(ep_group, {}, arenas[1]),
        ]
        return (
            arenas,
            ctrls,
            _sync,
            _ago,
            _run_both,
            fail_sync,
            fail_free,
            sync_calls,
            free_calls,
        )

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    # 2a. Single-rank synchronize failure -> NEITHER rank calls shmem_free,
    #     handles & controller._arena preserved; retry after fault clears
    #     skips re-sync on healthy rank and frees once on both ranks.
    arenas, ctrls, _sync, _ago, _run_both, fail_sync, _, sync_c, free_c = (
        _make_close_pair(fail_sync_ranks={1})
    )
    monkeypatch.setattr(torch.cuda, "synchronize", _sync)
    monkeypatch.setattr(dist, "all_gather_object", _ago)
    dummy_mod = object()
    table_t = torch.zeros(385, dtype=torch.int32)
    w28 = torch.zeros((28, 4), dtype=torch.int8)
    s13_28 = torch.ones((28, 2), dtype=torch.float32)
    v28 = torch.zeros((28, 4), dtype=torch.int8)
    s2_28 = torch.ones((28, 2), dtype=torch.float32)
    entry = (table_t, w28, s13_28, v28, s2_28)
    ctrls[0].bind(0, dummy_mod, entry)
    errs = _run_both(ctrls)
    assert isinstance(errs[0], RuntimeError) and "synchronize" in str(errs[0])
    assert isinstance(errs[1], RuntimeError) and "synchronize" in str(errs[1])
    assert free_c == {0: 0, 1: 0}
    assert arenas[0].addr == 0x8000 and arenas[1].addr == 0x8001
    assert not arenas[0]._closed and not arenas[1]._closed
    assert arenas[0]._gpu_synced and not arenas[1]._gpu_synced
    assert ctrls[0]._arena is arenas[0] and ctrls[1]._arena is arenas[1]
    # Bindings (table_t, s13_28, s2_28, w28, v28) MUST remain alive until GPU
    # sync and arena.close() succeed, while active_entry rejects new work.
    assert id(dummy_mod) in ctrls[0]._bindings
    assert ctrls[0]._bindings[id(dummy_mod)][2] is entry
    assert (
        ctrls[0].active_entry(dummy_mod, torch.zeros((6, 6), dtype=torch.int32)) is None
    )

    fail_sync.clear()
    errs = _run_both(ctrls)
    assert errs == {0: None, 1: None}
    assert sync_c == {0: 1, 1: 2}
    assert free_c == {0: 1, 1: 1}
    assert arenas[0].addr == 0 and arenas[1].addr == 0
    assert arenas[0]._closed and arenas[1]._closed
    assert ctrls[0]._arena is None and ctrls[1]._arena is None
    assert ctrls[0]._bindings == {}
    # Repeat close is a strict no-op.
    assert _run_both(ctrls) == {0: None, 1: None}
    assert free_c == {0: 1, 1: 1}

    # 2b. Sync vote failure -> NEITHER rank calls shmem_free.
    arenas, ctrls, _sync, _ago, _run_both, _, _, _, free_c = _make_close_pair(
        fail_vote=True
    )
    monkeypatch.setattr(torch.cuda, "synchronize", _sync)
    monkeypatch.setattr(dist, "all_gather_object", _ago)
    errs = _run_both(ctrls)
    assert isinstance(errs[0], RuntimeError) and "timeout" in str(errs[0])
    assert isinstance(errs[1], RuntimeError) and "timeout" in str(errs[1])
    assert free_c == {0: 0, 1: 0}
    assert arenas[0].addr == 0x8000 and arenas[1].addr == 0x8001
    assert not arenas[0]._closed and not arenas[1]._closed

    # 2c. shmem_free exception -> preserves addr and _closed=False on failing rank.
    arenas, ctrls, _sync, _ago, _run_both, _, fail_free, _, free_c = _make_close_pair(
        fail_free_ranks={0}
    )
    monkeypatch.setattr(torch.cuda, "synchronize", _sync)
    monkeypatch.setattr(dist, "all_gather_object", _ago)
    errs = _run_both(ctrls)
    assert isinstance(errs[0], RuntimeError) and "shmem_free boom" in str(errs[0])
    assert errs[1] is None
    assert arenas[0].addr == 0x8000 and not arenas[0]._closed
    assert arenas[1].addr == 0 and arenas[1]._closed

    # --- 3. Phase 1 pre-alloc synchronize single-rank failure -> no shmem_alloc ---
    fake_dispatch = SimpleNamespace(
        dispatch_low_latency_v2_workspace_size=lambda *a: 4096,
        dispatch_low_latency_v2_init=lambda dw: None,
    )
    fake_combine = SimpleNamespace(
        groupgemm_combine_token_w4i_a8i_bf16=lambda *a: None,
        groupgemm_combine_token_workspace_size=lambda *a: 4096,
    )
    fake_comm = SimpleNamespace(
        dispatch_low_latency_v2=fake_dispatch,
        groupgemm_combine_token=fake_combine,
        shmem_alloc=lambda sz: (_ for _ in ()).throw(
            AssertionError("shmem_alloc must not run after pre-alloc sync failure")
        ),
        shmem_free=lambda addr: None,
    )
    fake_ixmm = SimpleNamespace(
        comm=fake_comm,
        fused=SimpleNamespace(swiglu_quant=SimpleNamespace(swiglu_quant=None)),
        gemm=SimpleNamespace(
            i4_i8_fp16=SimpleNamespace(gemm_i4_i8_fp16_graph_group_v4=None)
        ),
    )
    monkeypatch.setitem(sys.modules, "ixmm", fake_ixmm)
    monkeypatch.setitem(sys.modules, "ixmm.comm", fake_comm)
    monkeypatch.setitem(sys.modules, "ixmm.comm.groupgemm_combine_token", fake_combine)
    monkeypatch.setitem(sys.modules, "ixmm.fused", fake_ixmm.fused)
    monkeypatch.setitem(
        sys.modules, "ixmm.fused.swiglu_quant", fake_ixmm.fused.swiglu_quant
    )
    monkeypatch.setitem(sys.modules, "ixmm.gemm", fake_ixmm.gemm)
    monkeypatch.setitem(sys.modules, "ixmm.gemm.i4_i8_fp16", fake_ixmm.gemm.i4_i8_fp16)
    monkeypatch.setattr(
        bs2_rep, "load_ivcore11_kernels", lambda strict=False: SimpleNamespace()
    )
    orig_zeros = torch.zeros
    orig_full = torch.full
    orig_arange = torch.arange
    monkeypatch.setattr(
        torch, "zeros", lambda *a, **kw: orig_zeros(*a, **{**kw, "device": "cpu"})
    )
    monkeypatch.setattr(
        torch, "full", lambda *a, **kw: orig_full(*a, **{**kw, "device": "cpu"})
    )
    monkeypatch.setattr(
        torch, "arange", lambda *a, **kw: orig_arange(*a, **{**kw, "device": "cpu"})
    )
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda dev=None: (_ for _ in ()).throw(RuntimeError("pre-alloc sync boom")),
    )
    phase_n = {"i": 0}

    def _gather_phase1(out_list, ok, group=None):
        phase_n["i"] += 1
        if phase_n["i"] == 1:
            out_list[:] = [True] * 16
        else:
            out_list[:] = [bool(ok)] + [True] * 15

    monkeypatch.setattr(dist, "all_gather_object", _gather_phase1)
    ep16 = SimpleNamespace(world_size=16, rank_in_group=0, cpu_group="EP16_CPU")
    with pytest.raises(RuntimeError, match="pre-alloc GPU synchronize failed"):
        bs2_rep.ReplicaArena(
            ep16,
            torch.device("cuda", 0),
            hidden=16,
            intermediate=16,
            limit=10.0,
            warmup_w2=orig_zeros((2, 2)),
            warmup_w2_scale=torch.ones((2,)),
        )

    # --- 4. ReplicaController.refresh() single-rank sync failure -> EP vote aborts ---
    ref_arena = object.__new__(bs2_rep.ReplicaArena)
    ref_ctrl = bs2_rep.ReplicaController(ep_group, {"plans": {}}, ref_arena)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out_list, ok, group=None: out_list.__setitem__(
            slice(None), [bool(ok), True]
        ),
    )
    with pytest.raises(RuntimeError, match="ReplicaController.refresh GPU synchronize"):
        ref_ctrl.refresh()
    bs2_rt.get_bs2_runtime().abort_session = False


@pytest.mark.parametrize(
    "failure_stage",
    [
        "stage1_dispatch_init",
        "stage2_combine_launch",
        "stage3_warmup_sync",
        "stage1_vote_timeout",
        "stage2_vote_timeout",
        "stage3_vote_timeout",
    ],
)
def test_replica_arena_partial_collective_abort_propagates_to_ep_destroy(
    monkeypatch, failure_stage
):
    """End-to-end fault injection through ep_group.destroy() after partial collective.

    Verifies that when ReplicaArena._init_and_warmup_workspaces hits a partial
    NVSHMEM collective launch or unconfirmed warmup stream sync, abort_session
    propagates to both Bs2RuntimeState (DirectWobPost / ReplicaController) and
    _IxmmLLGroupCache so subsequent ep_group.destroy() skips ALL unsafe device
    synchronization, collective shmem_free, team destroy, and DirectWob IPC
    teardown.
    """
    import torch.distributed as dist

    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_ixmm_ll_decode as ll_mod,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import replica as bs2_rep

    rt = bs2_rt.get_bs2_runtime()
    orig_abort = rt.abort_session
    orig_wob = rt.direct_wob
    orig_rc = rt.replica_controller
    orig_g4 = rt.g4_group
    orig_s8 = rt.socket8_group
    unsafe_ops: list[str] = []
    orig_destroy_called = {"n": 0}

    class _FakeEpGroup:
        world_size = 2
        rank_in_group = 0
        cpu_group = "EP_CPU"

        def destroy(self) -> None:
            orig_destroy_called["n"] += 1

    ep_group = _FakeEpGroup()

    # 1. Attach a populated IXMM group cache + its ep_group.destroy hook.
    ixmm_cache = ll_mod._group_cache(ep_group)
    ixmm_cache.ops = SimpleNamespace(
        shmem_free=lambda ptr: unsafe_ops.append(f"ixmm_shmem_free:{ptr:#x}")
    )
    ixmm_cache.allocated_ptrs.append(0xAA00)
    ixmm_cache.tp_teams[2] = 7
    ixmm_cache.devices.add(torch.device("cuda", 0))

    # 2. Attach live DirectWobPost + G4/S8 groups on Bs2RuntimeState + EP destroy hook.
    wob = object.__new__(bs2_mhc.DirectWobPost)
    wob.rank = 0
    wob.dev_idx = 0
    wob.local_ptr = 0x100
    wob.peer_ptr = 0x300
    wob._cpu_group = "TP_CPU"
    wob._closed = False
    wob._closing = False
    wob._gpu_synced = False
    wob.enabled_layer = None
    wob.pending_layer = None
    wob._iv11 = SimpleNamespace(
        ep_comm=SimpleNamespace(
            direct_wob_close_peer=lambda ptr, dev: unsafe_ops.append(
                f"wob_close_peer:{ptr:#x}"
            ),
            direct_wob_free=lambda ptr, dev: unsafe_ops.append(f"wob_free:{ptr:#x}"),
        )
    )
    rt.abort_session = False
    rt.direct_wob = wob
    rt.replica_controller = None
    rt.g4_group = "G4_GRP"
    rt.socket8_group = "S8_GRP"
    bs2_rt._install_ep_destroy_hook(ep_group)

    # 3. Build ReplicaArena and inject partial-collective / Stage-3 sync fault.
    arena = object.__new__(bs2_rep.ReplicaArena)
    arena._group = ep_group
    arena._closed = False
    arena._closing = False
    arena._gpu_synced = False
    arena._device = torch.device("cuda", 0)
    arena.addr = 0x9000
    arena.control = ep_group.cpu_group
    arena.comm = SimpleNamespace(
        shmem_free=lambda addr: unsafe_ops.append(f"arena_shmem_free:{addr:#x}")
    )
    arena.base = arena.dw = arena.cw = arena.mail = torch.zeros(4)
    arena.act = arena.sa = arena.hot = arena.route = arena.out = None
    arena.combine = lambda *a, **kw: None
    disp = SimpleNamespace(dispatch_low_latency_v2_init=lambda dw: None)

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda dev=None: unsafe_ops.append("cuda_synchronize"),
    )
    monkeypatch.setattr(
        dist, "barrier", lambda group=None: unsafe_ops.append("dist_barrier")
    )
    monkeypatch.setattr(
        dist,
        "destroy_process_group",
        lambda grp=None: unsafe_ops.append(f"destroy_pg:{grp}"),
    )

    def _stream_sync():
        if failure_stage == "stage3_warmup_sync":
            raise RuntimeError("warmup sync boom")

    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda dev=None: SimpleNamespace(synchronize=_stream_sync),
    )

    stage_idx = {"i": 0}

    def _gather_fault(out_list, ok, group=None):
        stage_idx["i"] += 1
        if failure_stage == "stage1_dispatch_init":
            # This rank succeeded (submitted nvshmemx_barrier_on_stream), peer failed!
            out_list[:] = [True, False]
        elif failure_stage == "stage2_combine_launch":
            if stage_idx["i"] == 1:
                out_list[:] = [True, True]
            else:
                out_list[:] = [True, False]
        elif failure_stage == "stage1_vote_timeout":
            raise RuntimeError("stage1 EP CPU vote timeout")
        elif failure_stage == "stage2_vote_timeout":
            if stage_idx["i"] == 1:
                out_list[:] = [True, True]
            else:
                raise RuntimeError("stage2 EP CPU vote timeout")
        elif failure_stage == "stage3_vote_timeout":
            if stage_idx["i"] < 3:
                out_list[:] = [True, True]
            else:
                raise RuntimeError("stage3 EP CPU vote timeout")
        else:
            if stage_idx["i"] < 3:
                out_list[:] = [True, True]
            else:
                out_list[:] = [bool(ok), True]

    monkeypatch.setattr(dist, "all_gather_object", _gather_fault)

    try:
        with pytest.raises(RuntimeError):
            arena._init_and_warmup_workspaces(
                ep_group,
                torch.device("cuda", 0),
                disp,
                torch.empty(1),
                torch.empty(1),
                empty_ids=torch.full((6, 6), -1, dtype=torch.int32),
                empty_gates=torch.zeros((6, 6), dtype=torch.float32),
            )
        assert rt.abort_session is True
        assert ixmm_cache.abort_session is True
        assert arena._closed is True

        # Now execute the real ep_group.destroy() teardown chain.
        monkeypatch.setattr(
            dist,
            "all_gather_object",
            lambda *a, **kw: unsafe_ops.append("teardown_all_gather_object"),
        )
        ep_group.destroy()
        assert orig_destroy_called["n"] == 1
        assert unsafe_ops == []
        assert wob._closed is True
        assert rt.direct_wob is None
    finally:
        rt.abort_session = orig_abort
        rt.direct_wob = orig_wob
        rt.replica_controller = orig_rc
        rt.g4_group = orig_g4
        rt.socket8_group = orig_s8


@pytest.mark.parametrize("failing_owner", ["replica_controller", "direct_wob"])
def test_bs2_runtime_shutdown_preserves_buffers_on_sync_failure_and_releases_on_retry(
    monkeypatch, failing_owner
):
    """Verify Bs2RuntimeState.shutdown() keeps captured replay buffers and model_runner
    alive when replica_controller.close() or direct_wob.close() fails GPU sync,
    then releases everything cleanly on retry once the fault clears.
    """
    rt = bs2_rt.Bs2RuntimeState()

    # Build minimal target & draft modules with live panel and indexer caches.
    shared_mod = torch.nn.Module()
    panel_sentinel = (torch.zeros(4),)
    shared_mod._iv11_panel_buffers = panel_sentinel
    target_mod = torch.nn.Module()
    target_mod.shared_experts = shared_mod
    w_nn_sentinel = torch.zeros(4)
    target_mod._iv11_w_nn = w_nn_sentinel

    draft_mod = torch.nn.Module()
    draft_mod._iv11_w_nn = torch.zeros(4)
    runner = SimpleNamespace(
        get_model=lambda: target_mod,
        speculator=SimpleNamespace(model=draft_mod),
    )

    rt.active = True
    rt.model_runner = runner
    rt.target_bufs[("k",)] = {"buf": torch.zeros(4)}
    rt.engram_bufs[("k",)] = {"buf": torch.zeros(4)}
    rt.s8_draft_bufs[("k",)] = {"buf": torch.zeros(4)}
    rt.tp2_markov_bufs[("k",)] = {"buf": torch.zeros(4)}
    rt.lane_keys[0] = torch.zeros(64, dtype=torch.int32)
    rt.warmup_bufs[0] = (torch.zeros(4),)

    fault = {"active": True}
    close_counts = {"replica": 0, "wob": 0}

    def _close_replica():
        close_counts["replica"] += 1
        if failing_owner == "replica_controller" and fault["active"]:
            raise RuntimeError("replica sync boom")

    def _close_wob():
        close_counts["wob"] += 1
        if failing_owner == "direct_wob" and fault["active"]:
            raise RuntimeError("wob sync boom")

    rc = SimpleNamespace(close=_close_replica)
    wob = SimpleNamespace(close=_close_wob)
    rt.replica_controller = rc
    rt.direct_wob = wob

    released_globals: list[str] = []
    monkeypatch.setattr(
        bs2_rt,
        "release_router_buffers",
        lambda: released_globals.append("router"),
    )
    monkeypatch.setattr(
        bs2_rt,
        "release_sampling_workspaces",
        lambda: released_globals.append("sampling"),
    )

    # 1. Sync failure during shutdown(): ALL replay buffers, model caches, and
    #    model_runner MUST remain intact for in-flight graphs and safe retry.
    with pytest.raises(RuntimeError, match="sync boom"):
        rt.shutdown()

    assert rt.active is False
    assert rt.model_runner is runner
    assert shared_mod._iv11_panel_buffers is panel_sentinel
    assert target_mod._iv11_w_nn is w_nn_sentinel
    assert hasattr(draft_mod, "_iv11_w_nn")
    assert len(rt.target_bufs) == 1
    assert len(rt.engram_bufs) == 1
    assert len(rt.s8_draft_bufs) == 1
    assert len(rt.tp2_markov_bufs) == 1
    assert len(rt.lane_keys) == 1
    assert len(rt.warmup_bufs) == 1
    assert released_globals == []
    if failing_owner == "replica_controller":
        assert rt.replica_controller is rc
        assert rt.direct_wob is None
    else:
        assert rt.replica_controller is None
        assert rt.direct_wob is wob

    # 2. Retry after fault clears: everything closes and releases cleanly.
    fault["active"] = False
    rt.shutdown()
    assert rt.replica_controller is None
    assert rt.direct_wob is None
    assert rt.model_runner is None
    assert not hasattr(shared_mod, "_iv11_panel_buffers")
    assert not hasattr(target_mod, "_iv11_w_nn")
    assert not hasattr(draft_mod, "_iv11_w_nn")
    assert rt.target_bufs == {}
    assert rt.engram_bufs == {}
    assert rt.s8_draft_bufs == {}
    assert rt.tp2_markov_bufs == {}
    assert rt.lane_keys == {}
    assert rt.warmup_bufs == {}
    assert released_globals == ["router", "sampling"]


def test_bs2_ixmm_ll_forward_skips_redundant_padding_when_no_replica_or_pending_shared(
    monkeypatch,
):
    """Verify bs2_ixmm_ll_forward delegates raw tensors to common forward without
    redundant dtype conversion or padding when controller is None (or non-6
    capacity) and pending_shared is None.
    """
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import moe as bs2_moe

    pad_calls: list[Any] = []
    orig_pad = torch.nn.functional.pad
    monkeypatch.setattr(
        torch.nn.functional,
        "pad",
        lambda *a, **kw: (pad_calls.append(a[0].shape) or orig_pad(*a, **kw)),
    )

    forwarded: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []

    def _fake_base_forward(
        state,
        capacity,
        hidden,
        ids,
        weights,
        shared_layer,
        shared_input,
        routed_scale,
        tp_chunk_sizes,
        tp_group,
        *,
        use_fused_ag_ar=True,
    ):
        forwarded.append((hidden, ids, weights, capacity))
        return hidden

    monkeypatch.setattr(bs2_moe, "ixmm_ll_forward_base", _fake_base_forward)

    # Non-full TP shard (rows=4 < capacity=6) with controller=None & pending_shared=None
    rt = SimpleNamespace(replica_controller=None)
    monkeypatch.setattr(bs2_moe, "get_bs2_runtime", lambda: rt)

    hidden = torch.randn((4, 16), dtype=torch.bfloat16)
    ids = torch.zeros((4, 6), dtype=torch.int64)
    weights = torch.ones((4, 6), dtype=torch.bfloat16)
    out = bs2_moe.bs2_ixmm_ll_forward(
        object(),
        SimpleNamespace(),
        6,
        hidden,
        ids,
        weights,
        lambda x: x,
        hidden,
        1.0,
        (4, 4),
        SimpleNamespace(world_size=2),
        pending_shared=None,
    )
    assert out is hidden
    assert pad_calls == []
    assert len(forwarded) == 1
    assert forwarded[0][0] is hidden
    assert forwarded[0][1] is ids
    assert forwarded[0][2] is weights
    assert forwarded[0][3] == 6

    # Also verify non-6 capacity with an active controller skips redundant padding.
    forwarded.clear()
    rt.replica_controller = SimpleNamespace(has_binding=lambda _r: True)
    out2 = bs2_moe.bs2_ixmm_ll_forward(
        object(),
        SimpleNamespace(),
        9,
        hidden,
        ids,
        weights,
        lambda x: x,
        hidden,
        1.0,
        (4, 4),
        SimpleNamespace(world_size=2),
        pending_shared=None,
    )
    assert out2 is hidden
    assert pad_calls == []
    assert len(forwarded) == 1
    assert forwarded[0][0] is hidden
    assert forwarded[0][1] is ids
    assert forwarded[0][2] is weights
    assert forwarded[0][3] == 9
