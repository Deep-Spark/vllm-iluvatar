# SPDX-License-Identifier: Apache-2.0
"""DP8 prefill options and V4.1 prefill subswitches follow VLLM_ILU_DSV41_PERF."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.model_executor.layers.quantization.configs.deepseek import (
    quant_extensions,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_extensions, dp8_options

SUBSWITCHES = (
    "VLLM_ILU_V41_DECODER_REPLAY",
    "VLLM_ILU_V41_SHARE_FP8_QUERY_SCRATCH",
    "VLLM_ILU_V41_OFFLOAD_BULK_KEYS",
    "VLLM_ILU_V41_PREFIX_HASH_MEMO",
    "VLLM_ILU_V41_OFFLOAD_ENGRAM_300",
    "VLLM_ILU_V41_INDEXER_FAST_META",
    "VLLM_ILU_V41_SWA_FAST_META",
    "VLLM_ILU_V41_STAGED_WRITE_OPT",
)


def _set_options(monkeypatch):
    monkeypatch.setenv("DP8_FAST_OPS", "1")
    monkeypatch.setenv("DP8_T3_CE_AG", "1")
    monkeypatch.setenv("P1_NSPLIT_W2", "3")
    for name in SUBSWITCHES:
        monkeypatch.setenv(name, "1")


@pytest.mark.parametrize("master", [None, "0"])
def test_options_stay_off_without_master_switch(monkeypatch, master):
    from vllm_iluvatar.ilu_util import arch

    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setattr(arch, "is_ivcore11", lambda: False)
    if master is None:
        monkeypatch.delenv("VLLM_ILU_DSV41_PERF", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_DSV41_PERF", master)
    _set_options(monkeypatch)

    assert dp8_options.dp8_perf_enabled() is False
    assert dp8_options.dp8_getenv("DP8_FAST_OPS") is None
    assert dp8_options.dp8_getenv("P1_NSPLIT_W2", "0") == "0"
    assert dp8_options.dp8_option_set("DP8_T3_CE_AG") is False
    with pytest.raises(KeyError):
        dp8_options.dp8_option_value("DP8_FAST_OPS")
    assert dp8_extensions._dp8_requested() is False
    for name in SUBSWITCHES:
        assert getattr(ilu_envs, name) is False, name


def test_options_stay_off_on_ivcore11(monkeypatch):
    from vllm_iluvatar.ilu_util import arch

    monkeypatch.setattr(arch, "is_ivcore30", lambda: False)
    monkeypatch.setattr(arch, "is_ivcore11", lambda: True)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    _set_options(monkeypatch)

    assert dp8_options.dp8_perf_enabled() is False
    assert dp8_options.dp8_getenv("DP8_FAST_OPS") is None
    assert dp8_extensions._dp8_requested() is False
    for name in SUBSWITCHES:
        assert getattr(ilu_envs, name) is False, name


def test_options_apply_with_master_switch(monkeypatch):
    from vllm_iluvatar.ilu_util import arch

    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setattr(arch, "is_ivcore11", lambda: False)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    _set_options(monkeypatch)

    assert dp8_options.dp8_perf_enabled() is True
    assert dp8_options.dp8_getenv("DP8_FAST_OPS") == "1"
    assert dp8_options.dp8_getenv("P1_NSPLIT_W2", "0") == "3"
    assert dp8_options.dp8_option_set("DP8_T3_CE_AG") is True
    assert dp8_options.dp8_option_value("DP8_FAST_OPS") == "1"
    assert dp8_extensions._dp8_requested() is True
    for name in SUBSWITCHES:
        assert getattr(ilu_envs, name) is True, name


def test_register_entries_do_not_import_dp8_modules_when_disabled(monkeypatch):
    import sys

    from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
        patch_async_row_guard,
        patch_dp8_runtime,
    )
    from vllm_iluvatar.ilu_util import arch

    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.delenv("VLLM_ILU_DSV41_PERF", raising=False)
    _set_options(monkeypatch)
    monkeypatch.setenv("DP8_16K_SYNC_GC", "hi")
    monkeypatch.setenv("DP8_RAGGED_TILE_MB", "64")
    monkeypatch.setenv("DP8_16K_FIXED_ROW_CAP_PCT", "110")

    guarded = (
        "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_static_placement",
        "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.cq_gc_sync",
        "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.tiled_ragged",
    )
    before = {m for m in guarded if m in sys.modules}
    patch_dp8_runtime.register()
    patch_async_row_guard.register()
    after = {m for m in guarded if m in sys.modules}
    assert after == before


def test_grouped_int8_exclusion_uses_registered_predicate(monkeypatch):
    config = SimpleNamespace(name="config")
    monkeypatch.setattr(quant_extensions, "_GROUPED_INT8_EXCLUSION", None)
    assert quant_extensions.grouped_int8_excluded(config) is False

    quant_extensions.register_grouped_int8_exclusion(lambda cfg: cfg is config)
    assert quant_extensions.grouped_int8_excluded(config) is True
    assert quant_extensions.grouped_int8_excluded(SimpleNamespace()) is False
    assert quant_extensions.grouped_int8_excluded(None) is False


def test_indexer_topk_extension_keeps_original_binding(monkeypatch):
    from vllm_iluvatar.model_executor.layers import sparse_attn_indexer

    original = sparse_attn_indexer.indexer_mqa_topk_fp8
    monkeypatch.setattr(sparse_attn_indexer, "_INDEXER_TOPK_EXTENSION", None)
    assert sparse_attn_indexer._fused_indexer_topk() is original

    def replacement(*args, **kwargs):
        return None

    sparse_attn_indexer.register_indexer_topk(replacement)
    assert sparse_attn_indexer._fused_indexer_topk() is replacement
    assert sparse_attn_indexer.indexer_mqa_topk_fp8 is original


def test_offload_policy_accepts_configs_without_transfer_fields():
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.policy import (
        is_tg300_dp8_offload_producer,
    )

    assert is_tg300_dp8_offload_producer(None) is False
    assert is_tg300_dp8_offload_producer(SimpleNamespace()) is False
    assert (
        is_tg300_dp8_offload_producer(
            SimpleNamespace(kv_transfer_config=None, parallel_config=None)
        )
        is False
    )


def test_offload_worker_state_keeps_archived_behavior(monkeypatch):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb, prefill

    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setattr(prefill, "producer_enabled", lambda _: False)
    monkeypatch.setattr(
        online_eplb, "_CQWorkerState", lambda config: ("cq", config), raising=True
    )

    offload_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v41",
                architectures=["DeepseekV41ForCausalLM"],
            )
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector="OffloadingConnector",
            is_kv_producer=True,
            is_kv_consumer=False,
        ),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            data_parallel_size=8,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
        ),
    )
    assert online_eplb.CQWorkerState(offload_cfg) is None

    other_model_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="qwen3",
                architectures=["Qwen3ForCausalLM"],
            )
        ),
        kv_transfer_config=offload_cfg.kv_transfer_config,
        parallel_config=offload_cfg.parallel_config,
    )
    assert online_eplb.CQWorkerState(other_model_cfg) == ("cq", other_model_cfg)

    monkeypatch.setattr(arch, "is_ivcore30", lambda: False)
    assert online_eplb.CQWorkerState(offload_cfg) == ("cq", offload_cfg)


def test_shm_fence_timeout_raises(monkeypatch, tmp_path):
    import os

    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import hypercube_ce_comm

    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("DP8_CE_FENCE_TIMEOUT_S", "0.02")
    monkeypatch.setattr(hypercube_ce_comm.dist, "barrier", lambda group=None: None)

    fence = hypercube_ce_comm._ShmFence(
        shm_path=str(tmp_path / "fence.shm"),
        rank=0,
        world_size=2,
        num_slots=2,
        gloo_pg=None,
    )
    try:
        with pytest.raises(TimeoutError, match="rank=0.*peer=1.*slot=0"):
            fence.wait_peer(1, 0, 1)
    finally:
        del fence.arr
        fence.mm.close()
        os.close(fence.fd)


def test_small_schedule_rejects_negative_uint32():
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import small_schedule

    with pytest.raises(ValueError, match="uint32"), small_schedule.small_schedule(-1):
        pass
    with (
        pytest.raises(ValueError, match="uint32"),
        small_schedule.small_schedule(1 << 32),
    ):
        pass


def test_dp8_extensions_unregister_clears_hooks(monkeypatch):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm import (
        linear_extensions,
    )
    from vllm_iluvatar.model_executor.layers import sparse_attn_indexer
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_compute_backend,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.router import (
        router_extensions,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4 import (
        mxfp4_moe,
    )

    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("DP8_FAST_OPS", "1")
    monkeypatch.setenv("DP8_INDEXER_SHORTLIST", "1")

    try:
        dp8_extensions.register_dp8_extensions()
        assert linear_extensions._LINEAR_EXTENSION is not None
        assert router_extensions._ROUTER_EXTENSION is not None
        assert "ixmm_fp4fp8" in ilu_compute_backend._COMPUTE_EXTENSIONS
        assert len(mxfp4_moe._WEIGHT_FINALIZE_HOOKS) > 0
        assert sparse_attn_indexer._INDEXER_TOPK_EXTENSION is not None
    finally:
        dp8_extensions.unregister_dp8_extensions()

    assert linear_extensions._LINEAR_EXTENSION is None
    assert router_extensions._ROUTER_EXTENSION is None
    assert "ixmm_fp4fp8" not in ilu_compute_backend._COMPUTE_EXTENSIONS
    assert len(mxfp4_moe._WEIGHT_FINALIZE_HOOKS) == 0
    assert sparse_attn_indexer._INDEXER_TOPK_EXTENSION is None


def test_dp_consume_restores_idle_bit_without_callback():
    import torch

    from vllm_iluvatar import runtime_extensions

    runtime_extensions.reset_runtime_extensions()
    # Mixed config: one rank voted GC (bit 1) while all ranks are idle (bit 0).
    packed = torch.tensor([3, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int32)
    runtime_extensions.dp_consume(packed)
    assert bool(torch.all(packed == 1).item()) is True


def test_sync_gc_binds_only_eligible_worker_instance_and_unbinds_on_shutdown(
    monkeypatch,
):
    from vllm_iluvatar import runtime_extensions
    from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
        patch_dp8_runtime,
    )
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime import cq_gc_sync

    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("DP8_16K_SYNC_GC", "hi")

    class DummyWorker:
        def __init__(self, vllm_config):
            self.vllm_config = vllm_config
            self.exec_calls = 0
            self.shutdown_calls = 0

        def execute_model(self, *args, **kwargs):
            self.exec_calls += 1
            return "ok"

        def shutdown(self):
            self.shutdown_calls += 1

    orig_cls_exec = DummyWorker.execute_model
    orig_cls_shutdown = DummyWorker.shutdown

    target_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v41",
                architectures=["DeepseekV41ForCausalLM"],
            )
        ),
        parallel_config=SimpleNamespace(data_parallel_size=8),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16384),
    )
    other_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="qwen3",
                architectures=["Qwen3ForCausalLM"],
            )
        ),
        parallel_config=SimpleNamespace(data_parallel_size=8),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16384),
    )

    runtime_extensions.reset_runtime_extensions()
    runtime_extensions.register_worker_init_hook(patch_dp8_runtime._install_sync_gc)
    try:
        target_worker = DummyWorker(target_cfg)
        other_worker = DummyWorker(other_cfg)

        runtime_extensions.run_worker_init_hooks(target_cfg, worker=target_worker)
        runtime_extensions.run_worker_init_hooks(other_cfg, worker=other_worker)

        # Shared worker class methods are never monkey-patched.
        assert DummyWorker.execute_model is orig_cls_exec
        assert DummyWorker.shutdown is orig_cls_shutdown

        # Only the eligible worker instance receives instance-level wrappers.
        assert "execute_model" in target_worker.__dict__
        assert "shutdown" in target_worker.__dict__
        assert "execute_model" not in other_worker.__dict__
        assert "shutdown" not in other_worker.__dict__

        assert target_worker.execute_model() == "ok"
        assert other_worker.execute_model() == "ok"
        assert target_worker.exec_calls == 1
        assert other_worker.exec_calls == 1
        assert runtime_extensions._DP_CONSUME is cq_gc_sync.consume

        target_worker.shutdown()
        assert target_worker.shutdown_calls == 1
        assert "execute_model" not in target_worker.__dict__
        assert "shutdown" not in target_worker.__dict__
        assert cq_gc_sync.owners == 0
        assert runtime_extensions._DP_CONSUME is None
    finally:
        cq_gc_sync.restore()
        runtime_extensions.reset_runtime_extensions()


def test_sync_gc_telemetry_creates_missing_parents_and_handles_oserror(
    monkeypatch, tmp_path
):
    import torch

    from vllm_iluvatar import runtime_extensions
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime import cq_gc_sync

    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("DP8_16K_SYNC_GC", "hi")
    monkeypatch.setenv("DP8_GC_SAMPLE", "1")
    trace_dir = tmp_path / "missing-parent" / "nested" / "trace"
    monkeypatch.setenv("DP8_STEP_TRACE_DIR", str(trace_dir))

    class DummyWorker:
        def execute_model(self):
            return "ok"

        def shutdown(self):
            pass

    target_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v41",
                architectures=["DeepseekV41ForCausalLM"],
            )
        ),
        parallel_config=SimpleNamespace(data_parallel_size=8),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16384),
    )

    worker = DummyWorker()
    try:
        assert cq_gc_sync.attach_worker(worker, target_cfg) is True
        assert (trace_dir.parent / "gc-samples").is_dir()

        def _boom(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(cq_gc_sync, "sample", _boom)
        assert worker.execute_model() == "ok"
        assert worker._cq_gc_path is None

        # Simulate collect logfile write failure: must not raise and must disable logfile.
        class _BadPath:
            def open(self, *args, **kwargs):
                raise OSError("read-only fs")

        cq_gc_sync.logfile = _BadPath()
        packed = torch.tensor([3, 1], dtype=torch.int32)
        cq_gc_sync.consume(packed)
        assert bool(torch.all(packed == 1).item()) is True
        assert cq_gc_sync.logfile is None
    finally:
        worker.shutdown()
        cq_gc_sync.restore()
        runtime_extensions.reset_runtime_extensions()


@pytest.mark.parametrize("master", [None, "0"])
def test_default_on_attention_options_stay_off_without_master(monkeypatch, master):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41 import attention

    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setattr(attention, "is_ivcore30", lambda: True)
    monkeypatch.setattr(attention.ilu_envs, "VLLM_ILU_DSV41_PERF", False)
    if master is None:
        monkeypatch.delenv("VLLM_ILU_DSV41_PERF", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_DSV41_PERF", master)
    monkeypatch.delenv("DP8_REPLAY_L20_KV_ONLY_PROJ", raising=False)
    monkeypatch.delenv("DP8_UNIFY_MIXED_MLA", raising=False)
    monkeypatch.delenv("DP8_REPLAY_MERGE_O_PROJ", raising=False)
    monkeypatch.delenv("DP8_REPLAY_XLAYER_SPLIT_ATTN", raising=False)

    assert attention._dp8_option_enabled("DP8_REPLAY_L20_KV_ONLY_PROJ", "1") is False
    assert attention._dp8_option_enabled("DP8_UNIFY_MIXED_MLA", "1") is False
    assert attention._dp8_option_enabled("DP8_REPLAY_MERGE_O_PROJ", "1") is False
    assert attention._dp8_option_enabled("DP8_REPLAY_XLAYER_SPLIT_ATTN", "1") is False

    attn = attention.IluDeepseekV41Attention.__new__(attention.IluDeepseekV41Attention)
    assert attn._project_kv_only_and_norm(None) is None


def test_default_on_attention_options_follow_master_switch(monkeypatch):
    from vllm_iluvatar.models.deepseek_v41 import attention

    monkeypatch.setattr(attention, "is_ivcore30", lambda: True)
    monkeypatch.setattr(attention.ilu_envs, "VLLM_ILU_DSV41_PERF", True)
    monkeypatch.delenv("DP8_REPLAY_L20_KV_ONLY_PROJ", raising=False)
    monkeypatch.delenv("DP8_UNIFY_MIXED_MLA", raising=False)
    assert attention._dp8_option_enabled("DP8_REPLAY_L20_KV_ONLY_PROJ", "1") is True
    assert attention._dp8_option_enabled("DP8_UNIFY_MIXED_MLA", "1") is True

    monkeypatch.setenv("DP8_REPLAY_L20_KV_ONLY_PROJ", "0")
    monkeypatch.setenv("DP8_UNIFY_MIXED_MLA", "0")
    assert attention._dp8_option_enabled("DP8_REPLAY_L20_KV_ONLY_PROJ", "1") is False
    assert attention._dp8_option_enabled("DP8_UNIFY_MIXED_MLA", "1") is False


def test_indexer_keeps_one_fused_topk_helper():
    from vllm_iluvatar.model_executor.layers import sparse_attn_indexer

    names = [
        name
        for name, value in vars(sparse_attn_indexer).items()
        if callable(value)
        and name
        in {"_should_use_fused_fp8_mqa_topk", "_fp8_mqa_supports_skip_exterior"}
    ]
    assert sorted(names) == [
        "_fp8_mqa_supports_skip_exterior",
        "_should_use_fused_fp8_mqa_topk",
    ]
    source = sparse_attn_indexer.__loader__.get_source(sparse_attn_indexer.__name__)
    assert source.count("def _should_use_fused_fp8_mqa_topk") == 1
    assert source.count("def _fp8_mqa_supports_skip_exterior") == 1


def test_offload_replay_policy_and_cache_owner(monkeypatch):
    import torch

    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41 import attention, replay_policy
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_candidate_topk import (
        try_candidate_topk,
    )

    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="OffloadingConnector",
            is_kv_producer=True,
            is_kv_consumer=False,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=8,
            enable_expert_parallel=True,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41")
        ),
        use_v2_model_runner=True,
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setattr(attention, "is_ivcore30", lambda: True)
    monkeypatch.setattr(attention, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(attention, "_INDEXER_KV_DTYPE", "fp8")
    monkeypatch.setattr(attention, "indexer_kv_layout", lambda: "packed")
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_V41_DECODER_REPLAY", "1")
    monkeypatch.setenv("VLLM_ILU_PD_PREFILL_FULL_DEPTH", "1")
    monkeypatch.setenv("DP8_REPLAY_CAND_TOPK", "1")
    monkeypatch.setenv("DP8_REPLAY_COMPACT_MOE", "1")

    def cache(name):
        return attention.IluDeepseekV41IndexerCache(
            128, torch.uint8, name, cfg.cache_config
        )

    assert replay_policy.compact_replay_moe_enabled(cfg)
    target = cache("target")
    assert target.prefill_candidate_topk is try_candidate_topk
    cfg.kv_transfer_config.kv_connector = "IluNixlPushConnector"
    assert not replay_policy.compact_replay_moe_enabled(cfg)
    assert not hasattr(cache("push"), "prefill_candidate_topk")
    cfg.kv_transfer_config.kv_connector = "OffloadingConnector"
    cfg.parallel_config.data_parallel_size = 4
    assert not replay_policy.offload_replay_enabled(cfg)
    cfg.parallel_config.data_parallel_size = 8
    monkeypatch.setenv("VLLM_ILU_PD_PREFILL_FULL_DEPTH", "0")
    assert not replay_policy.offload_replay_enabled(cfg)
    monkeypatch.setenv("VLLM_ILU_PD_PREFILL_FULL_DEPTH", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "0")
    assert not replay_policy.compact_replay_moe_enabled(cfg)
    assert not hasattr(cache("disabled"), "prefill_candidate_topk")
    assert target.prefill_candidate_topk is try_candidate_topk
