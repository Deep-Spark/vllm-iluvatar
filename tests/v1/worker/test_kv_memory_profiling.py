# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for IluWorker hybrid decode EP profiling and accounting."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import vllm.envs as vllm_envs
from vllm.v1.worker.gpu_worker import Worker

from vllm_iluvatar.v1.worker.gpu_worker import IluWorker


def _make_worker(
    runner,
    *,
    use_v2: bool = True,
    enable_ep: bool = True,
    dp_size: int = 16,
    all2all_backend: str = "allgather_reducescatter",
    kv_cache_memory_bytes: int | None = None,
) -> IluWorker:
    worker = IluWorker.__new__(IluWorker)
    worker.use_v2_model_runner = use_v2
    worker.model_runner = runner
    worker.parallel_config = SimpleNamespace(
        enable_expert_parallel=enable_ep,
        data_parallel_size=dp_size,
        all2all_backend=all2all_backend,
        prefill_context_parallel_size=1,
    )
    worker.cache_config = SimpleNamespace(
        kv_cache_memory_bytes=kv_cache_memory_bytes,
    )
    worker.vllm_config = SimpleNamespace(
        use_v2_model_runner=use_v2,
        speculative_config=None,
    )
    return worker


class _StubRunner:
    def __init__(
        self,
        *,
        max_num_tokens: int = 400,
        max_num_reqs: int = 6,
        decode_query_len: int = 4,
        fail_in_profile: bool = False,
    ):
        self.max_num_tokens = max_num_tokens
        self.max_num_reqs = max_num_reqs
        self.decode_query_len = decode_query_len
        self.fail_in_profile = fail_in_profile
        self.calls: list[tuple[str, dict]] = []

    def profile_run(self, randomize_inputs: bool = False):
        self.calls.append(("profile_run", {"randomize_inputs": randomize_inputs}))
        if self.fail_in_profile:
            raise RuntimeError("injected profile_run failure")

    def _dummy_run(self, num_tokens: int, **kwargs):
        self.calls.append(
            (
                "_dummy_run",
                {
                    "num_tokens": num_tokens,
                    "inference_mode": torch.is_inference_mode_enabled(),
                    **kwargs,
                },
            )
        )
        return None, None


def test_decode_ep_memory_profile_runs_uniform_decode_dummy_batch(monkeypatch):
    monkeypatch.setattr(
        vllm_envs, "VLLM_ILU_DECODE_EP_BACKEND", "deepep_low_latency", raising=False
    )
    runner = _StubRunner(max_num_tokens=400, max_num_reqs=6, decode_query_len=4)
    worker = _make_worker(runner)

    assert "profile_run" not in vars(runner)
    with worker._decode_ep_memory_profile():
        runner.profile_run(randomize_inputs=True)
    assert "profile_run" not in vars(runner)

    assert runner.calls == [
        ("profile_run", {"randomize_inputs": True}),
        (
            "_dummy_run",
            {
                "num_tokens": 24,
                "inference_mode": True,
                "uniform_decode": True,
                "skip_attn": True,
                "is_profile": True,
                "randomize_inputs": True,
            },
        ),
    ]


def test_decode_ep_memory_profile_caps_and_aligns_decode_tokens(monkeypatch):
    monkeypatch.setattr(
        vllm_envs, "VLLM_ILU_DECODE_EP_BACKEND", "deepep_low_latency", raising=False
    )
    # max_num_reqs * decode_query_len = 500 > max_num_tokens = 103 -> floor to
    # multiple of decode_query_len = 4 -> 100.
    runner = _StubRunner(max_num_tokens=103, max_num_reqs=125, decode_query_len=4)
    worker = _make_worker(runner)

    with worker._decode_ep_memory_profile():
        runner.profile_run()

    assert runner.calls[1][1]["num_tokens"] == 100


def test_decode_ep_memory_profile_skips_dummy_when_budget_smaller_than_q_len(
    monkeypatch,
):
    monkeypatch.setattr(
        vllm_envs, "VLLM_ILU_DECODE_EP_BACKEND", "deepep_low_latency", raising=False
    )
    runner = _StubRunner(max_num_tokens=2, max_num_reqs=6, decode_query_len=4)
    worker = _make_worker(runner)

    with worker._decode_ep_memory_profile():
        runner.profile_run()

    assert runner.calls == [("profile_run", {"randomize_inputs": False})]


def test_decode_ep_memory_profile_restores_runner_on_exception(monkeypatch):
    monkeypatch.setattr(
        vllm_envs, "VLLM_ILU_DECODE_EP_BACKEND", "deepep_low_latency", raising=False
    )
    runner = _StubRunner(fail_in_profile=True)
    worker = _make_worker(runner)

    with (
        pytest.raises(RuntimeError, match="injected profile_run failure"),
        worker._decode_ep_memory_profile(),
    ):
        runner.profile_run()

    assert "profile_run" not in vars(runner)
    assert len(runner.calls) == 1


@pytest.mark.parametrize(
    ("decode_backend", "kwargs"),
    [
        (None, {}),
        ("naive", {}),
        ("deepep_low_latency", {"all2all_backend": "deepep_low_latency"}),
        ("deepep_low_latency", {"dp_size": 1}),
        ("deepep_low_latency", {"enable_ep": False}),
        ("deepep_low_latency", {"use_v2": False}),
        ("deepep_low_latency", {"kv_cache_memory_bytes": 1 << 30}),
    ],
)
def test_decode_ep_memory_profile_is_noop_when_not_hybrid_ll(
    monkeypatch, decode_backend, kwargs
):
    monkeypatch.setattr(
        vllm_envs, "VLLM_ILU_DECODE_EP_BACKEND", decode_backend, raising=False
    )
    runner = _StubRunner()
    worker = _make_worker(runner, **kwargs)

    with worker._decode_ep_memory_profile():
        assert "profile_run" not in vars(runner)
        runner.profile_run()

    assert runner.calls == [("profile_run", {"randomize_inputs": False})]


@pytest.mark.parametrize(
    ("kv_bytes", "estimate_cg", "cg_est", "initial_peak", "expected_peak"),
    [
        (None, True, 128 << 20, 300 << 20, 172 << 20),
        (None, True, 400 << 20, 300 << 20, 0),
        (None, False, 128 << 20, 300 << 20, 300 << 20),
        (1 << 30, True, 128 << 20, 300 << 20, 300 << 20),
        (None, True, 0, 300 << 20, 300 << 20),
    ],
)
def test_fix_cudagraph_peak_activation_double_count(
    monkeypatch, kv_bytes, estimate_cg, cg_est, initial_peak, expected_peak
):
    monkeypatch.setattr(
        vllm_envs,
        "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS",
        estimate_cg,
        raising=False,
    )
    worker = _make_worker(_StubRunner(), kv_cache_memory_bytes=kv_bytes)
    worker.cudagraph_memory_estimate = cg_est
    worker.peak_activation_memory = initial_peak

    worker._fix_cudagraph_peak_activation_double_count()

    assert worker.peak_activation_memory == expected_peak


def test_determine_available_memory_wires_decode_ep_and_peak_fix(monkeypatch):
    monkeypatch.setattr(
        vllm_envs, "VLLM_ILU_DECODE_EP_BACKEND", "deepep_low_latency", raising=False
    )
    monkeypatch.setattr(
        vllm_envs, "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", True, raising=False
    )
    monkeypatch.setattr(
        "vllm_iluvatar.models.deepseek_v41.compressed_kv.main_kv_format",
        lambda: None,
    )
    monkeypatch.setattr(
        "vllm_iluvatar.models.deepseek_v41.indexer_kv.indexer_kv_layout",
        lambda: "bf16",
    )

    runner = _StubRunner(max_num_tokens=400, max_num_reqs=6, decode_query_len=4)
    worker = _make_worker(runner)
    monkeypatch.setattr(
        worker, "_try_replace_model_runner_class", lambda: runner.__class__
    )

    def fake_super_determine(self):
        self.model_runner.profile_run(randomize_inputs=False)
        self.cudagraph_memory_estimate = 130 << 20
        self.peak_activation_memory = (100 << 20) + self.cudagraph_memory_estimate
        return 1400 << 20

    monkeypatch.setattr(Worker, "determine_available_memory", fake_super_determine)

    available = worker.determine_available_memory()

    assert available == 1400 << 20
    assert worker.peak_activation_memory == 100 << 20
    assert [name for name, _ in runner.calls] == ["profile_run", "_dummy_run"]
    assert runner.calls[1][1]["num_tokens"] == 24
    assert runner.calls[1][1]["uniform_decode"] is True
