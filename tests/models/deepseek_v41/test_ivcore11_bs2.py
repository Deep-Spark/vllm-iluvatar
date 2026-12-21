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

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.bs2 import (
        scoped_envs as bs2_scoped_envs,
    )

    assert set(bs2_scoped_envs.SCOPED_ENV_VARS) == (
        set(_ALL_BS2_ENVS) - {"VLLM_ILU_DSV41_PERF"}
    ) | {bs2.BS2_DSPARK_IXMM_LL_DECODE_ENV}
    # All BS2 scoped env vars must be accepted by IluPlatform.validate_environ
    # via generic model scoped-env discovery, while unknown keys still fail.
    for key in bs2_scoped_envs.SCOPED_ENV_VARS:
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

    spec = IxMMW4A8Backend.weight_specs["NN"]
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
            "1": {"copies": [[0, 1] for _ in range(16)], "table": list(range(384))}
        },
    }
    assert bs2_rep._validate_plan(good_plan, {1}) is True
    # Missing layer key / >4 copies / out-of-range expert id / bad table rejected.
    assert bs2_rep._validate_plan(good_plan, {1, 2}) is False
    bad_copies = {
        "layers": [1],
        "plans": {
            "1": {
                "copies": [[0, 1, 2, 3, 4] for _ in range(16)],
                "table": list(range(384)),
            }
        },
    }
    assert bs2_rep._validate_plan(bad_copies, {1}) is False
    bad_expert = {
        "layers": [1],
        "plans": {
            "1": {"copies": [[384] for _ in range(16)], "table": list(range(384))}
        },
    }
    assert bs2_rep._validate_plan(bad_expert, {1}) is False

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
    spec = IxMMW4A8Backend.weight_specs["NN"]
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
        "plans": {
            "4": {"copies": [[0, 1] for _ in range(16)], "table": list(range(384))}
        },
    }
    plan_b = {
        "layers": [4],
        "plans": {
            "4": {"copies": [[2, 3] for _ in range(16)], "table": list(range(384))}
        },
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

    # 3. Both allocs succeed, peer open_peer fails -> rank 0 closes opened peer
    #    and frees local_ptr without entering barrier.
    monkeypatch.setattr(
        bs2_mhc, "load_ivcore11_kernels", lambda strict=False: make_fake_iv11()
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
    call_idx = {"n": 0}

    def _gather_open_peer_fail(out_list, payload, group=None):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            out_list[:] = [payload, (True, b"\x01\x02\x03\x04")]
        else:
            out_list[:] = [payload, False]

    monkeypatch.setattr(dist, "all_gather_object", _gather_open_peer_fail)
    freed.clear()
    closed_peers.clear()
    barriers.clear()
    with pytest.raises(RuntimeError, match="DirectWobPost peer open/reset failed"):
        bs2_mhc.DirectWobPost(tp_coord)
    assert closed_peers == [0x300]
    assert freed == [0x100]
    assert barriers == []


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
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.schemes.ilu_compressed_tensors_w8a8_int8 import (  # noqa: E501
        IluCompressedTensorsW8A8Int8,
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
        scheme = object.__new__(IluCompressedTensorsW8A8Int8)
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

    assert bs2_shared.prepare_shared_panels(draft_outer) == 1
    assert bs2_idx.prepare_dspark_context_kv_pack(draft_outer) is True
    draft_panel_ptrs = tuple(t.data_ptr() for t in draft_shared._iv11_panel_buffers)
    draft_wnn_ptrs = tuple(
        layer.attn.fused_wqa_wkv._iv11_w_nn.data_ptr() for layer in draft_inner.layers
    )
    draft_pack_ptrs = tuple(t.data_ptr() for t in draft_inner._iv11_ctx_kv_pack)

    # Update DSpark weights in place and call DSpark _ilu_on_weight_reload().
    for idx_l, layer in enumerate(draft_inner.layers):
        layer.attn.fused_wqa_wkv.weight.data.fill_(idx_l + 7)
        layer.attn.fused_wqa_wkv.weight_scale.data.fill_(float(idx_l + 2))
        layer.attn.kv_norm.weight.data.fill_(float(idx_l + 3))
    draft_shared.gate_up_proj.weight.data.fill_(5)
    draft_shared.down_proj.weight.data.fill_(3)
    iv11_dspark.IluDSparkV41DraftModel._ilu_on_weight_reload(draft_outer)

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
        ("1", [True] * 14 + [False]),
        ("0", [True] * 15),
    ):
        monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", local_flag)
        events.clear()

        def _gather_mismatch(out_list, local_val, group=None, _rem=remote_votes):
            events.append("world_bs2_vote")
            out_list[:] = [bool(local_val)] + list(_rem)

        monkeypatch.setattr(dist, "all_gather_object", _gather_mismatch)
        with pytest.raises(
            RuntimeError, match="Inconsistent VLLM_ILU_DSV41_IVCORE11_BS2"
        ):
            state._initialize_bs2_lifecycle(runner)
        assert events == ["world_bs2_vote"]

    # 2. All ranks enabled -> world_bs2_vote -> runtime -> replica.
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    events.clear()
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out_list, local_val, group=None: (
            events.append("world_bs2_vote")
            or out_list.__setitem__(slice(None), [bool(local_val)] * len(out_list))
        ),
    )
    state._initialize_bs2_lifecycle(runner)
    assert events == ["world_bs2_vote", "runtime", "replica"]

    # 3. All ranks disabled -> world_bs2_vote -> replica (no runtime init).
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "0")
    events.clear()
    state._initialize_bs2_lifecycle(runner)
    assert events == ["world_bs2_vote", "replica"]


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
    layer._hc_fn_io_cache = {
        "attn": layer.hc_attn_fn.to(torch.bfloat16).contiguous(),
        "ffn": layer.hc_ffn_fn.to(torch.bfloat16).contiguous(),
    }
    container = torch.nn.Module()
    container.layer0 = layer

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
    iv11_model.IluDeepseekV41ForCausalLM._ilu_on_weight_reload(container)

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

    # Also verify DSpark _ilu_on_weight_reload refreshes _hc_fn_io_cache in place.
    layer.hc_attn_fn.data.fill_(0.25)
    layer.hc_ffn_fn.data.fill_(-0.25)
    iv11_dspark.IluDSparkV41DraftModel._ilu_on_weight_reload(container)
    assert layer._hc_fn_io_cache["attn"].data_ptr() == orig_attn_ptr
    assert layer._hc_fn_io_cache["ffn"].data_ptr() == orig_ffn_ptr
    assert torch.all(layer._hc_fn_io_cache["attn"] == 0.25)
    assert torch.all(layer._hc_fn_io_cache["ffn"] == -0.25)
