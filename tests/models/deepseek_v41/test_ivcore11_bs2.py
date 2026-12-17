# SPDX-License-Identifier: Apache-2.0
"""Unit and GPU tests for BI-V150S (ivcore11) BS2 decode fastpaths under perf.ivcore11."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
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

    # All BS2 scoped env vars must be accepted by IluPlatform.validate_environ.
    for key in _ALL_BS2_ENVS:
        monkeypatch.setenv(
            key, "1" if "THRESH" not in key and "PLAN" not in key else "0"
        )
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
    monkeypatch.setenv("VLLM_ILU_DSV41_IVCORE11_BS2", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    dummy_cfg = SimpleNamespace()
    dummy_hf = SimpleNamespace()
    assert (
        iv11_config.should_bind_decode_indexer_501(dummy_cfg, "layers.1", dummy_hf)
        is False
    )
    assert (
        iv11_config.should_bind_decode_attn_501(dummy_cfg, "layers.1", dummy_hf)
        is False
    )
    assert (
        iv11_config.should_bind_decode_wqb_501(dummy_cfg, "layers.1", dummy_hf) is False
    )
    assert (
        iv11_config.should_bind_decode_mhc_501(dummy_cfg, "layers.1", dummy_hf) is False
    )
    assert iv11_config.should_bind_decode_mhc_501_model(dummy_cfg, dummy_hf) is False

    gpu_worker_src = (
        Path(vllm_iluvatar.__file__).resolve().parent
        / "v1"
        / "worker"
        / "gpu_worker.py"
    ).read_text(encoding="utf-8")
    assert "perf.ivcore11" not in gpu_worker_src
    assert "perf_ivcore11" not in gpu_worker_src
    assert "VLLM_ILU_DSV41_IVCORE11_BS2" not in gpu_worker_src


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


def test_direct_wob_reset_layer_and_pad_n_guard():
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

    # Padded wo_b (pad_n != 5120) must not enable direct_wob.
    bad_linear = SimpleNamespace(
        scheme=SimpleNamespace(
            gemm_info=SimpleNamespace(get_n=lambda: 5120, get_pad_n=lambda: 5184)
        )
    )
    wob.begin(
        5,
        torch.zeros((12, 4, 5120), dtype=torch.bfloat16),
        torch.zeros((12, 4), dtype=torch.float32),
        torch.zeros((12, 4, 4), dtype=torch.float32),
        wo_b_linear=bad_linear,
    )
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
    rt = bs2_rt.get_bs2_runtime()
    saved_active = rt.active
    saved_in_sample = rt.in_sample_logits
    saved_valid_t = rt.target_logits_valid_t
    try:
        # 1. prompt_logprobs guard: in_sample_logits=False must never consume precomputed logits.
        rt.active = True
        rt.in_sample_logits = False
        rt.target_logits_valid_t = 12
        dummy_lm = SimpleNamespace(
            lm_head=SimpleNamespace(
                weight=torch.zeros((64, 16), dtype=torch.bfloat16),
                bias=None,
                weight_scale=None,
                dtype=torch.bfloat16,
            ),
            logits_processor=SimpleNamespace(
                scale=1.0, soft_cap=None, logits_as_input=False
            ),
        )
        assert (
            bs2_rt.consume_precomputed_target_local_logits(
                dummy_lm, torch.zeros((2, 16), dtype=torch.bfloat16), local_only=True
            )
            is None
        )

        # 2. _target_lm_head_contract_ok rejects bias / FP8 / soft_cap / scale != 1.0.
        hs = SimpleNamespace(
            ndim=2,
            dtype=torch.bfloat16,
            is_cuda=True,
            device=torch.device("cpu"),
            shape=(12, 16),
        )
        good_w = SimpleNamespace(
            ndim=2,
            dtype=torch.bfloat16,
            is_cuda=True,
            device=torch.device("cpu"),
            shape=(64, 16),
        )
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
        ):
            assert bs2_rt._target_lm_head_contract_ok(bad_lm, hs) is False

        # 3. Same-parity producer sync broadcasts only the missing slot.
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
        logits = torch.randn((4, 1024), dtype=torch.bfloat16, device=dev, generator=gen)
        idx = torch.arange(4, dtype=torch.int32, device=dev)
        sampler = SimpleNamespace(
            sampling_states=SimpleNamespace(
                temperature=SimpleNamespace(
                    gpu=torch.full((4,), 1.0, dtype=torch.float32, device=dev)
                ),
                top_p=SimpleNamespace(
                    gpu=torch.full((4,), 0.95, dtype=torch.float32, device=dev)
                ),
            )
        )
        out = bs2_sampling.try_bf16_smem_top_p(sampler, logits, idx)
        assert out is not None and out.shape == (4, 1024) and out.dtype == torch.float32
        # Single high-water entry per device (no unbounded (device, rows) dict).
        assert len(bs2_sampling._HIGH_WATER) == 1
        assert bs2_sampling._HIGH_WATER[0][0] == 12
    finally:
        bs2_sampling.release_sampling_workspaces()


@requires_corex11
def test_mhc_collapse_boundary_records_event_on_exception_and_record_stream(
    monkeypatch, require_dsv41_kernels_ivcore11
):
    dev = torch.device("cuda:0")
    bs2_mhc.preallocate_mhc_side_stream(dev)
    x = torch.randn((12, 4, 5120), dtype=torch.bfloat16, device=dev)
    pre = torch.randn((12, 4), dtype=torch.float32, device=dev)
    sqr = torch.ones((12,), dtype=torch.float32, device=dev)
    nw = torch.ones((5120,), dtype=torch.bfloat16, device=dev)

    # Simulate capturing check so start() executes on the side stream.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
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
    # Even after project_fn raised, _done must be recorded so join() can synchronize side.
    assert boundary._done is not None
    boundary.join()
    assert boundary._done is None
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


def test_runtime_records_s8_parity_graphs_and_clears_on_shutdown():
    rt = bs2_rt.Bs2RuntimeState()
    rt.active = True
    key = (123, "desc_bs2")
    rt.recorded_s8_parity_graphs.add(key)
    rt.last_s8_parity_used = True
    assert key in rt.recorded_s8_parity_graphs
    rt.shutdown()
    assert not rt.recorded_s8_parity_graphs
    assert rt.last_s8_parity_used is False


def test_dspark_ll_decode_default_off_and_rebind_updates_v4_registry(monkeypatch):
    from dataclasses import replace

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEWeights,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 import (
        IxMMW4A8Backend,
        invalidate_v4_weight,
        is_v4_weight,
        is_v4_weight_stale,
        register_v4_weight,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
        IxmmLLLayerState,
        rebind_layer_weights,
    )

    monkeypatch.delenv("VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK", raising=False)
    assert ilu_envs.VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK is False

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
        owner_method=method,
        quant_wrapper=wrapper,
    )

    old_ptr = p13.data_ptr()
    register_v4_weight(p13, s13)
    assert is_v4_weight(p13) is True
    try:
        w28 = torch.ones((28, 8, 8), dtype=torch.int8)
        layer.w13_weight.data = w28[:24]
        rebind_layer_weights(
            layer, state, w13_weight=layer.w13_weight, old_w13_ptr=old_ptr
        )
        assert layer.w13_weight is p13
        assert layer.w13_weight.weight_loader is loader_sentinel
        assert is_v4_weight(layer.w13_weight) is True
        assert is_v4_weight_stale(layer.w13_weight) is False
        for w in (
            state.weights,
            method._runtime_weights,
            layer._ilu_ixmm_ll_nvsm_weights,
            fe_std.weights,
            fe_batched.weights,
        ):
            assert w.w13_weight.data_ptr() == w28.data_ptr()
            assert w.w13_weight.shape == (24, 8, 8)
    finally:
        invalidate_v4_weight(p13)
