# SPDX-License-Identifier: Apache-2.0
"""Unit tests for IluWorker memory accounting and Decode vision CPU offload."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from vllm_iluvatar.distributed.kv_transfer import (
    is_kv_consumer_mm_encoder_on_prefill_only,
)

MIB = 1024 * 1024


def test_is_kv_consumer_mm_encoder_on_prefill_only_variants():
    # Direct consumer opted in
    cfg_yes = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="IluNixlPushConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={"mm_encoder_on_prefill_only": True},
        )
    )
    assert is_kv_consumer_mm_encoder_on_prefill_only(cfg_yes) is True

    # Producer must return False
    cfg_prod = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="IluNixlPushConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"mm_encoder_on_prefill_only": True},
        )
    )
    assert is_kv_consumer_mm_encoder_on_prefill_only(cfg_prod) is False

    # Consumer with flag False must return False
    cfg_no = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="IluNixlPushConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={"mm_encoder_on_prefill_only": False},
        )
    )
    assert is_kv_consumer_mm_encoder_on_prefill_only(cfg_no) is False

    # MultiConnector child consumer opted in
    cfg_multi = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "IluMooncakeStoreConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {},
                    },
                    {
                        "kv_connector": "IluNixlPushConnector",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {
                            "mm_encoder_on_prefill_only": True
                        },
                    },
                ]
            },
        )
    )
    assert is_kv_consumer_mm_encoder_on_prefill_only(cfg_multi) is True

    # No kv_transfer_config
    assert is_kv_consumer_mm_encoder_on_prefill_only(SimpleNamespace()) is False


def test_worker_reconcile_memory_profile_deducts_persistent_and_fixes_double_count(
    monkeypatch,
):
    import vllm.envs as vllm_envs

    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    monkeypatch.setattr(
        vllm_envs, "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", True, raising=False
    )

    worker = IluWorker.__new__(IluWorker)
    worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=None)
    worker.model_runner = SimpleNamespace(_ilu_persistent_cg_init_bytes=154 * MIB)
    worker.total_consumed = 29480 * MIB
    worker.cudagraph_memory_estimate = 194 * MIB
    # Upstream sets peak_activation_memory = transient_peak + cg_applied
    worker.peak_activation_memory = (560 + 194) * MIB
    worker.available_kv_cache_memory_bytes = 1500 * MIB

    avail = worker._reconcile_memory_profile(1500 * MIB)
    assert avail == (1500 - 154) * MIB
    assert worker.available_kv_cache_memory_bytes == (1500 - 154) * MIB
    assert worker.total_consumed == (29480 + 154) * MIB
    # peak_activation_memory is restored to pure transient peak (no CG double-count)
    assert worker.peak_activation_memory == 560 * MIB


def test_worker_reconcile_memory_profile_noop_for_manual_kv_cache_bytes():
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    worker = IluWorker.__new__(IluWorker)
    worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=1320 * MIB)
    worker.model_runner = SimpleNamespace(_ilu_persistent_cg_init_bytes=154 * MIB)
    worker.total_consumed = 29480 * MIB

    avail = worker._reconcile_memory_profile(1320 * MIB)
    assert avail == 1320 * MIB
    assert worker.total_consumed == 29480 * MIB


def test_worker_init_device_deducts_dist_init_overhead(monkeypatch):
    import vllm.v1.worker.gpu_worker as gw
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_iluvatar.ilu_util import malloc_tail_pad
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    monkeypatch.setattr(
        malloc_tail_pad, "report_worker_malloc_tail_pad_status", lambda: None
    )
    # Pre-distributed free memory is 32624 MiB; post-init_snapshot is 32242 MiB.
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _dev=None: (32624 * MIB, 32768 * MIB)
    )
    dist_called = []
    monkeypatch.setattr(
        gw,
        "init_worker_distributed_environment",
        lambda *a, **kw: dist_called.append(True),
    )

    def _fake_super_init(self):
        self.device = torch.device("cuda:2")
        gw.init_worker_distributed_environment()
        self.init_snapshot = SimpleNamespace(
            free_memory=32242 * MIB, total_memory=32768 * MIB
        )
        self.requested_memory = 31130 * MIB

    monkeypatch.setattr(Worker, "init_device", _fake_super_init)

    worker = IluWorker.__new__(IluWorker)
    worker.local_rank = 0
    worker.device_config = SimpleNamespace(device=torch.device("cuda:0"))
    worker.init_device()

    assert dist_called == [True]
    assert worker._ilu_dist_init_memory_bytes == 382 * MIB
    assert worker.requested_memory == (31130 - 382) * MIB


def test_wrap_cpu_offload_module_returns_weights_to_cpu():
    from vllm_iluvatar.models.deepseek_v41.vl_model import _wrap_cpu_offload_module

    layer = nn.Linear(4, 4, bias=False)
    _wrap_cpu_offload_module(layer)

    # CPU input stays on CPU
    x_cpu = torch.randn(2, 4)
    out = layer(x_cpu)
    assert out.device.type == "cpu"
    assert layer.weight.device.type == "cpu"

    if torch.cuda.is_available():
        x_cuda = x_cpu.to("cuda:0")
        out_cuda = layer(x_cuda)
        assert out_cuda.device.type == "cuda"
        # Weight must be returned to CPU after forward
        assert layer.weight.device.type == "cpu"
        torch.testing.assert_close(out_cuda.cpu(), out, atol=1e-5, rtol=1e-5)
