# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for AILFP-76 Prefill Store KV load failure recovery.

The tests drive the real vLLM ``Scheduler``, real ``Request`` objects, the
real ``MultiConnector([IluNixlPushConnector, IluMooncakeStoreConnector])``
scheduler/worker entry points, real ``KVOutputAggregator`` and the real
Mooncake connector scheduler/worker/transfer threads. Only the Mooncake
Store backend is faked (in-memory key/value store returning configured status
codes), and only the NIXL push *worker* is stubbed because the NIXL native
library is unavailable on CPU. No model weights, GPU, RDMA or HTTP server are
used.

Multi-group HMA setup: a 4112-token prompt has 256 full blocks loaded from
the shared Store. Two KV groups make 512 keys per Prefill worker, matching
observed 112/104/121/150/145-of-512 lease-expiry patterns. Persistent -707 /
generic GET failures must not terminate an opt-in recompute Prefill request;
after all ranks finish, the same request recomputes locally without re-reading
the failed external keys.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from datetime import timedelta
from types import ModuleType, SimpleNamespace
from typing import Any, Literal

import pytest
import torch
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorRole,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorMetadata,
    MultiKVConnectorWorkerMetadata,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker import kv_connector_model_runner_mixin as runner_v1
from vllm.v1.worker.gpu import kv_connector as runner_v2

from vllm_iluvatar.distributed.kv_transfer import apply_kv_transfer_registrations
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
    IluMooncakeStoreConnector,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
    worker as mooncake_worker,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
    MooncakeStoreConnectorMetadata,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.protocol import (
    MooncakeLookupResult,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    IluNixlPushConnector,
)
from vllm_iluvatar.ilu_patch.general_patches.kv_transfer import (
    patch_kv_load_failure_recovery,
    patch_multi_connector_kv_events,
)

BLOCK_SIZE = 16
NUM_BLOCKS = 2048
PROMPT_TOKENS = 257 * BLOCK_SIZE  # 4112: lookup clamps the hit to 256 blocks
HIT_TOKENS = 256 * BLOCK_SIZE  # 4096
LOAD_KEYS_PER_RANK = 256 * 2  # 256 blocks x 2 KV groups = 512 keys/worker
MOONCAKE_ERROR_LEASE_EXPIRED = -707

_FIELD_FAIL_COUNTS = (112, 104, 121)
_FIELD_RETRY_SUCCESS_COUNTS = (150, 145)


@pytest.fixture(scope="module", autouse=True)
def _plugin_entry_points() -> None:
    """Apply only the KV-transfer patches and connector registrations needed here."""
    patch_kv_load_failure_recovery.register()
    patch_multi_connector_kv_events.register()
    apply_kv_transfer_registrations()


@pytest.fixture(autouse=True)
def _cpu_runner_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")


# ---------------------------------------------------------------------------
# Fake Mooncake Store backend
# ---------------------------------------------------------------------------


class _FakeReplicateConfig:
    def __init__(self) -> None:
        self.replica_num = 1
        self.nof_replica_num = 0
        self.preferred_segment = ""
        self.prefer_alloc_in_same_node = False
        self.group_ids: list[str] = []


class _FailPlan:
    """Deterministic per-key batch_get status plan.

    ``hash_filter`` restricts failures to keys whose trailing hash belongs to
    the given set, so one request can fail while another request in the same
    worker batch succeeds.
    """

    def __init__(
        self,
        fail_count: int,
        *,
        code: int = MOONCAKE_ERROR_LEASE_EXPIRED,
        persistent: bool = True,
        mixed_code: int | None = None,
        hash_filter: set[str] | None = None,
    ) -> None:
        self.fail_count = fail_count
        self.code = code
        self.persistent = persistent
        self.mixed_code = mixed_code
        self.hash_filter = hash_filter
        self._assigned: dict[str, int] = {}

    def __call__(self, keys: list[str]) -> list[int]:
        out: list[int] = []
        for key in keys:
            if self.hash_filter is not None:
                suffix = key.rsplit("@", 1)[-1]
                if suffix not in self.hash_filter:
                    out.append(0)
                    continue
            if key in self._assigned:
                code = self._assigned[key]
                if not self.persistent and code == self.code:
                    self._assigned[key] = 0
                    out.append(0)
                else:
                    out.append(code)
                continue
            if len(self._assigned) < self.fail_count:
                code = self.code
                if self.mixed_code is not None and len(self._assigned) % 2 == 1:
                    code = self.mixed_code
                self._assigned[key] = code
                out.append(code)
            else:
                out.append(0)
        return out


class _SharedDRAMCluster:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.objects: dict[str, bytes] = {}
        self.setup_calls: list[dict[str, Any]] = []
        self.batch_get_calls: list[list[str]] = []
        self.batch_is_exist_calls: list[list[str]] = []
        self.get_codes_fn: Any = None

    def codes_for(self, keys: list[str]) -> list[int]:
        fn = self.get_codes_fn
        if fn is None:
            return [0] * len(keys)
        return list(fn(keys))


class _FakeMooncakeClient:
    def __init__(self, cluster: _SharedDRAMCluster) -> None:
        self.cluster = cluster
        self.registered: dict[int, int] = {}
        self.closed = False

    def setup(
        self,
        local_hostname: str,
        metadata_server: str,
        global_segment_size: int,
        local_buffer_size: int,
        protocol: str,
        rdma_devices: str,
        master_server_addr: str,
        **kwargs: Any,
    ) -> int:
        with self.cluster.lock:
            self.cluster.setup_calls.append(
                {
                    "local_hostname": local_hostname,
                    "metadata_server": metadata_server,
                    "global_segment_size": global_segment_size,
                    "local_buffer_size": local_buffer_size,
                    "protocol": protocol,
                    "rdma_devices": rdma_devices,
                    "master_server_addr": master_server_addr,
                    **kwargs,
                }
            )
        return 0

    def register_buffer(self, buffer_ptr: int, size: int) -> int:
        self.registered[int(buffer_ptr)] = int(size)
        return 0

    def unregister_buffer(self, buffer_ptr: int) -> int:
        self.registered.pop(int(buffer_ptr), None)
        return 0

    def _is_registered(self, addr: int, size: int) -> bool:
        return any(
            base <= addr and addr + size <= base + r_len
            for base, r_len in self.registered.items()
        )

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        with self.cluster.lock:
            self.cluster.batch_is_exist_calls.append(list(keys))
            return [1 if k in self.cluster.objects else 0 for k in keys]

    def batch_put_from_multi_buffers(
        self,
        keys: list[str],
        all_addrs: list[list[int]],
        all_sizes: list[list[int]],
        config: _FakeReplicateConfig | None = None,
    ) -> list[int]:
        if config is not None and config.group_ids:
            assert len(config.group_ids) == len(keys)
        with self.cluster.lock:
            out: list[int] = []
            for key, addrs, sizes in zip(keys, all_addrs, all_sizes, strict=True):
                buf = bytearray()
                for addr, sz in zip(addrs, sizes, strict=True):
                    if not self._is_registered(addr, sz):
                        out.append(-1)
                        break
                    buf.extend(ctypes.string_at(addr, sz))
                else:
                    self.cluster.objects[key] = bytes(buf)
                    out.append(0)
            return out

    def batch_get_into_multi_buffers(
        self,
        keys: list[str],
        all_addrs: list[list[int]],
        all_sizes: list[list[int]],
        prefer_alloc_in_same_node: bool = False,
    ) -> list[int]:
        del prefer_alloc_in_same_node
        with self.cluster.lock:
            self.cluster.batch_get_calls.append(list(keys))
            codes = self.cluster.codes_for(keys)
            out: list[int] = []
            for key, addrs, sizes, code in zip(
                keys, all_addrs, all_sizes, codes, strict=True
            ):
                if code < 0:
                    out.append(code)
                    continue
                blob = self.cluster.objects.get(key)
                total = sum(sizes)
                if (
                    blob is None
                    or len(blob) != total
                    or not all(
                        self._is_registered(a, s)
                        for a, s in zip(addrs, sizes, strict=True)
                    )
                ):
                    out.append(-704)
                    continue
                cursor = 0
                for addr, sz in zip(addrs, sizes, strict=True):
                    ctypes.memmove(addr, blob[cursor : cursor + sz], sz)
                    cursor += sz
                out.append(total)
            return out

    def remove_all(self, force: bool = False) -> int:
        del force
        with self.cluster.lock:
            n = len(self.cluster.objects)
            self.cluster.objects.clear()
            return n

    def close(self) -> int:
        self.closed = True
        return 0


def _install_fake_mooncake(
    monkeypatch: pytest.MonkeyPatch,
    cluster: _SharedDRAMCluster,
    tmp_path: Any,
) -> list[_FakeMooncakeClient]:
    clients: list[_FakeMooncakeClient] = []

    def _factory() -> _FakeMooncakeClient:
        client = _FakeMooncakeClient(cluster)
        clients.append(client)
        return client

    mc_pkg = ModuleType("mooncake")
    mc_store = ModuleType("mooncake.store")
    mc_store.MooncakeDistributedStore = _factory  # type: ignore[attr-defined]
    mc_store.ReplicateConfig = _FakeReplicateConfig  # type: ignore[attr-defined]
    mc_pkg.store = mc_store  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mooncake", mc_pkg)
    monkeypatch.setitem(sys.modules, "mooncake.store", mc_store)
    monkeypatch.setattr("vllm.envs.VLLM_RPC_BASE_PATH", str(tmp_path), raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return clients


# ---------------------------------------------------------------------------
# Engine / request construction helpers
# ---------------------------------------------------------------------------

_HASH_FN = get_hash_fn_by_name("sha256")
init_none_hash(_HASH_FN)
_BLOCK_HASHER = get_request_block_hasher(BLOCK_SIZE, _HASH_FN)


def _make_kv_cache_config(
    *, multi_group: bool = True, mixed_precision: bool = True
) -> KVCacheConfig:
    spec0 = FullAttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=2, head_size=32, dtype=torch.float16
    )
    groups = [KVCacheGroupSpec(["layer0"], spec0)]
    if multi_group:
        spec1 = FullAttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=2,
            head_size=32,
            dtype=torch.bfloat16 if mixed_precision else torch.float16,
        )
        groups.append(KVCacheGroupSpec(["layer1"], spec1))
    kv_cfg = KVCacheConfig(
        num_blocks=NUM_BLOCKS, kv_cache_tensors=[], kv_cache_groups=groups
    )
    kv_cfg.kv_cache_layout = "LBHNC"
    return kv_cfg


def _make_kv_caches(kv_cfg: KVCacheConfig) -> dict[str, torch.Tensor]:
    caches: dict[str, torch.Tensor] = {}
    for group in kv_cfg.kv_cache_groups:
        spec = group.kv_cache_spec
        for layer_name in group.layer_names:
            caches[layer_name] = torch.zeros(
                NUM_BLOCKS,
                2,
                spec.block_size,
                spec.head_size,
                dtype=torch.float16,
            )
    return caches


def _make_model_stub() -> Any:
    model = SimpleNamespace(
        model="/models/KVRecoveryTestModel",
        use_mla=False,
        max_model_len=8192,
        dtype=torch.float16,
        quantization=None,
        is_encoder_decoder=False,
        is_diffusion=False,
        is_hybrid=False,
        is_moe=False,
        supports_multimodal_inputs=False,
        multimodal_config=None,
        uses_mrope=False,
        skip_tokenizer_init=True,
        enforce_eager=True,
        architecture="KVRecoveryTestModel",
        architectures=[],
        return_sampling_mask=False,
        enable_trace_replay=False,
        is_submodel_config=False,
        runner_type="generate",
        convert_type="none",
        disable_cascade_attn=True,
        tokenizer_mode="auto",
        hf_text_config=SimpleNamespace(
            model_type="kv_recovery_test", num_hidden_layers=2
        ),
        hf_config=SimpleNamespace(model_type="kv_recovery_test", num_hidden_layers=2),
        get_total_num_kv_heads=lambda: 2,
        get_head_size=lambda: 32,
        get_total_num_hidden_layers=lambda: 2,
        is_nvfp4_quantized=lambda: False,
    )
    return model


def _mooncake_extra_config(
    *, load_async: bool = True, max_load_retries: int = 1
) -> dict[str, Any]:
    return {
        "cpu_bytes_to_use": "128MiB",
        "local_hostname": "127.0.0.1",
        "metadata_server": "http://127.0.0.1:18080/metadata",
        "master_server_address": "127.0.0.1:50051",
        "protocol": "tcp",
        "device_name": "",
        "mode": "embedded",
        "load_async": load_async,
        "max_load_retries": max_load_retries,
        # The field reproduction first acquires a lease, then expires it.
        "lookup_probe_without_lease": False,
    }


def _make_vllm_config(
    engine_id: str,
    *,
    rank: int = 0,
    pp_size: int = 2,
    max_num_seqs: int = 8,
    kv_transfer_config: KVTransferConfig,
) -> VllmConfig:
    cfg = VllmConfig(device_config=DeviceConfig("cpu"))
    cfg.model_config = _make_model_stub()
    cache_config = CacheConfig(
        block_size=BLOCK_SIZE,
        enable_prefix_caching=True,
        cache_dtype="auto",
    )
    cache_config.kv_cache_layout = "LBHNC"
    cache_config.num_gpu_blocks = NUM_BLOCKS
    cfg.cache_config = cache_config
    cfg.scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=8192,
        max_model_len=8192,
        enable_chunked_prefill=True,
        disable_hybrid_kv_cache_manager=False,
        watermark=0.0,
        async_scheduling=False,
        long_prefill_token_threshold=0,
        is_encoder_decoder=False,
    )
    cfg.parallel_config = ParallelConfig(
        tensor_parallel_size=1,
        pipeline_parallel_size=pp_size,
        prefill_context_parallel_size=1,
        data_parallel_size=1,
        data_parallel_rank=0,
        rank=rank,
        distributed_executor_backend="uni",
    )
    cfg.kv_transfer_config = kv_transfer_config
    cfg.kv_events_config = None
    cfg.speculative_config = None
    return cfg


def _multi_connector_config(
    engine_id: str,
    *,
    load_async: bool = True,
    max_load_retries: int = 1,
    push_buffer_device: str = "cuda",
    push_lease_duration: int = 30,
    push_registration_timeout: float = 600.0,
    load_failure_policy: Literal["recompute", "fail"] = "recompute",
) -> KVTransferConfig:
    return KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        engine_id=engine_id,
        kv_buffer_device="cuda",
        kv_load_failure_policy=load_failure_policy,
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "IluNixlPushConnector",
                    "kv_role": "kv_producer",
                    "kv_buffer_device": push_buffer_device,
                    "kv_connector_extra_config": {
                        "kv_lease_duration": push_lease_duration,
                        "push_registration_timeout": push_registration_timeout,
                        "push_registration_max_retries": 0,
                    },
                },
                {
                    "kv_connector": "IluMooncakeStoreConnector",
                    "kv_role": "kv_both",
                    "kv_buffer_device": "cuda",
                    "kv_load_failure_policy": load_failure_policy,
                    "kv_connector_extra_config": _mooncake_extra_config(
                        load_async=load_async,
                        max_load_retries=max_load_retries,
                    ),
                },
            ]
        },
    )


def _mooncake_only_config(
    engine_id: str,
    *,
    load_async: bool = True,
    max_load_retries: int = 1,
    load_failure_policy: Literal["recompute", "fail"] = "fail",
) -> KVTransferConfig:
    return KVTransferConfig(
        kv_connector="IluMooncakeStoreConnector",
        kv_role="kv_both",
        engine_id=engine_id,
        kv_buffer_device="cuda",
        kv_load_failure_policy=load_failure_policy,
        kv_connector_extra_config=_mooncake_extra_config(
            load_async=load_async, max_load_retries=max_load_retries
        ),
    )


def _nixl_only_config(engine_id: str, *, role: str) -> KVTransferConfig:
    return KVTransferConfig(
        kv_connector="IluNixlPushConnector",
        kv_role=role,
        engine_id=engine_id,
        kv_buffer_device="cuda",
        kv_load_failure_policy="fail",
        kv_connector_extra_config={
            "kv_lease_duration": 30,
            "push_registration_timeout": 600.0,
            "push_registration_max_retries": 0,
        },
    )


def _make_request(
    req_id: str,
    tokens: list[int],
    *,
    kv_transfer_params: dict[str, Any] | None = None,
    max_tokens: int = 1,
) -> Request:
    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        ignore_eos=True,
        detokenize=False,
    )
    request = Request(
        request_id=req_id,
        prompt_token_ids=list(tokens),
        sampling_params=sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=_BLOCK_HASHER,
    )
    if kv_transfer_params is not None:
        request.kv_transfer_params = dict(kv_transfer_params)
    return request


def _prefill_decode_params(remote_engine_id: str = "decode-0") -> dict[str, Any]:
    return {
        "do_remote_prefill": False,
        "do_remote_decode": True,
        "remote_engine_id": remote_engine_id,
    }


def _decode_prefill_params(remote_engine_id: str = "prefill-peer") -> dict[str, Any]:
    return {
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "remote_engine_id": remote_engine_id,
        "remote_request_id": "remote-decode-req",
        "remote_host": "127.0.0.1",
        "remote_port": 1234,
        "tp_size": 1,
        "pp_size": 1,
        "dcp_size": 1,
        "pp_split": "1,1",
    }


def _make_blocks(blocks_per_group: tuple[list[int], ...]) -> KVCacheBlocks:
    return KVCacheBlocks(
        blocks=tuple(
            [KVCacheBlock(block_id=bid) for bid in group] for group in blocks_per_group
        )
    )


def _sched_output(
    *,
    new_reqs: list[NewRequestData] | None = None,
    num_scheduled_tokens: dict[str, int] | None = None,
    finished_req_ids: set[str] | None = None,
    preempted_req_ids: set[str] | None = None,
) -> SchedulerOutput:
    scheduled = num_scheduled_tokens or {}
    out = SchedulerOutput(
        scheduled_new_reqs=new_reqs or [],
        scheduled_cached_reqs=CachedRequestData(
            req_ids=[],
            resumed_req_ids=set(),
            new_token_ids=[],
            all_token_ids={},
            new_block_ids=[],
            num_computed_tokens=[],
            num_output_tokens=[],
        ),
        num_scheduled_tokens=scheduled,
        total_num_scheduled_tokens=sum(scheduled.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[],
        finished_req_ids=finished_req_ids or set(),
        free_encoder_mm_hashes=[],
    )
    if preempted_req_ids:
        out.preempted_req_ids = preempted_req_ids  # type: ignore[attr-defined]
    return out


def _new_req_data(
    req_id: str,
    tokens: list[int],
    block_ids: tuple[list[int], ...],
    num_computed: int = 0,
) -> NewRequestData:
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=tokens,
        mm_features=[],
        sampling_params=None,
        pooling_params=None,
        block_ids=block_ids,
        num_computed_tokens=num_computed,
        lora_request=None,
    )


def _empty_mr_output() -> ModelRunnerOutput:
    return ModelRunnerOutput(req_ids=[], req_id_to_index={})


def _mr_output_with_kv(
    kv_output: KVConnectorOutput | None,
    *,
    req_ids: list[str] | None = None,
    sampled_token_ids: list[list[int]] | None = None,
) -> ModelRunnerOutput:
    ids = req_ids or []
    return ModelRunnerOutput(
        req_ids=ids,
        req_id_to_index={req_id: idx for idx, req_id in enumerate(ids)},
        sampled_token_ids=sampled_token_ids or [[] for _ in ids],
        kv_connector_output=kv_output,
    )


# ---------------------------------------------------------------------------
# Worker-side stubs / wrappers (real MultiConnector + real Mooncake worker)
# ---------------------------------------------------------------------------


class _StubNixlPushWorker:
    """Only replaces the native-NIXL worker; no Store/scheduler logic here."""

    def __init__(self, failed_requests: set[str] | None = None) -> None:
        self.failed_requests = set(failed_requests or ())
        self.bound_metadata: Any = None

    def register_kv_caches(self, kv_caches: Any, kv_cache_scales: Any = None) -> None:
        del kv_caches, kv_cache_scales

    def bind_connector_metadata(self, metadata: Any) -> None:
        self.bound_metadata = metadata

    def clear_connector_metadata(self) -> None:
        self.bound_metadata = None

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        del forward_context, kwargs

    def handle_preemptions(self, metadata: Any) -> None:
        del metadata

    def finish_forward(self) -> None:
        pass

    def wait_for_save(self) -> None:
        pass

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        del finished_req_ids
        failed = set(self.failed_requests)
        return KVConnectorTransferResults(
            finished_sending=set(),
            finished_recving=set(failed),
            failed_recving=set(failed),
        )

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        del finished_req_ids
        return set(), set()

    def get_block_ids_with_load_errors(self) -> set[int]:
        return set()

    def build_connector_worker_meta(self) -> Any:
        return None

    def get_kv_connector_stats(self) -> Any:
        return None

    def get_kv_connector_kv_cache_events(self) -> Any:
        return None

    def shutdown(self) -> None:
        pass


def _make_worker_multiconnector(
    cfg: VllmConfig,
    kv_cfg: KVCacheConfig,
    *,
    failed_nixl_requests: set[str] | None = None,
) -> tuple[MultiConnector, IluMooncakeStoreConnector, _StubNixlPushWorker]:
    mooncake = IluMooncakeStoreConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    nixl_stub = _StubNixlPushWorker(failed_nixl_requests)
    wrapper = object.__new__(MultiConnector)
    wrapper._connectors = [nixl_stub, mooncake]
    wrapper._extra_async_saves = {}
    wrapper._connector_metadata = None
    wrapper._vllm_config = cfg
    wrapper._kv_transfer_config = cfg.kv_transfer_config
    wrapper._kv_cache_config = kv_cfg
    wrapper._role = KVConnectorRole.WORKER
    return wrapper, mooncake, nixl_stub


def _mooncake_threads_stopped(connector: IluMooncakeStoreConnector) -> bool:
    worker = connector.connector_worker
    if worker is None:
        return True
    threads = list(worker.kv_recv_threads)
    if worker.kv_send_thread is not None:
        threads.append(worker.kv_send_thread)
    return all(not thread.is_alive() for thread in threads)


class _PrefillHarness:
    """Owns one real Scheduler + PP-rank worker wrappers for a Prefill engine."""

    def __init__(
        self,
        *,
        engine_id: str,
        cluster: _SharedDRAMCluster,
        kv_cfg: KVCacheConfig,
        pp_size: int = 2,
        load_async: bool = True,
        max_load_retries: int = 1,
        failed_nixl_requests: set[str] | None = None,
        create_workers: bool = True,
        max_num_seqs: int = 8,
        push_buffer_device: str = "cuda",
        push_lease_duration: int = 30,
        push_registration_timeout: float = 600.0,
        load_failure_policy: Literal["recompute", "fail"] = "recompute",
    ) -> None:
        self.engine_id = engine_id
        self.cluster = cluster
        self.kv_cfg = kv_cfg
        self.pp_size = pp_size
        self.load_async = load_async
        self.max_load_retries = max_load_retries
        self.scheduler_cfg = _make_vllm_config(
            engine_id,
            rank=0,
            pp_size=pp_size,
            max_num_seqs=max_num_seqs,
            kv_transfer_config=_multi_connector_config(
                engine_id,
                load_async=load_async,
                max_load_retries=max_load_retries,
                push_buffer_device=push_buffer_device,
                push_lease_duration=push_lease_duration,
                push_registration_timeout=push_registration_timeout,
                load_failure_policy=load_failure_policy,
            ),
        )
        self.scheduler = Scheduler(
            self.scheduler_cfg,
            kv_cfg,
            structured_output_manager=StructuredOutputManager(self.scheduler_cfg),
            block_size=BLOCK_SIZE,
            hash_block_size=BLOCK_SIZE,
            log_stats=False,
        )
        self.workers: list[MultiConnector] = []
        self.mooncake_workers: list[IluMooncakeStoreConnector] = []
        self.nixl_stubs: list[_StubNixlPushWorker] = []
        # The production worker records raw storage addresses, not tensor refs;
        # keep the test KV caches alive until the worker threads have stopped.
        self._kv_caches: list[dict[str, torch.Tensor]] = []
        if create_workers:
            for rank in range(pp_size):
                worker_cfg = _make_vllm_config(
                    engine_id,
                    rank=rank,
                    pp_size=pp_size,
                    kv_transfer_config=_mooncake_only_config(
                        engine_id,
                        load_async=load_async,
                        max_load_retries=max_load_retries,
                        load_failure_policy=load_failure_policy,
                    ),
                )
                wrapper, mooncake, nixl_stub = _make_worker_multiconnector(
                    worker_cfg,
                    kv_cfg,
                    failed_nixl_requests=failed_nixl_requests,
                )
                caches = _make_kv_caches(kv_cfg)
                wrapper.register_kv_caches(caches)
                self._kv_caches.append(caches)
                self.workers.append(wrapper)
                self.mooncake_workers.append(mooncake)
                self.nixl_stubs.append(nixl_stub)

    @property
    def mooncake_scheduler(self) -> Any:
        connectors = self.scheduler.connector.sub_connectors
        assert isinstance(connectors[1], IluMooncakeStoreConnector)
        return connectors[1].connector_scheduler

    @property
    def nixl_scheduler(self) -> Any:
        connectors = self.scheduler.connector.sub_connectors
        assert isinstance(connectors[0], IluNixlPushConnector)
        return connectors[0].connector_scheduler

    def prepare_rank_load(
        self,
        rank: int,
        metadata: MultiKVConnectorMetadata,
        plan: Any = None,
    ) -> None:
        wrapper = self.workers[rank]
        self.cluster.get_codes_fn = plan
        wrapper.bind_connector_metadata(metadata)
        wrapper.start_load_kv(SimpleNamespace())  # type: ignore[arg-type]
        mooncake = self.mooncake_workers[rank]
        assert mooncake.connector_worker is not None
        mooncake.connector_worker.recv_request_queue.join()
        self.cluster.get_codes_fn = None

    def collect_rank_output(self, rank: int) -> ModelRunnerOutput:
        wrapper = self.workers[rank]
        results = wrapper.get_transfer_results(set())
        invalid = wrapper.get_block_ids_with_load_errors()
        worker_meta = wrapper.build_connector_worker_meta()
        wrapper.clear_connector_metadata()
        kv_out = KVConnectorOutput(
            finished_sending=results.finished_sending or None,
            finished_recving=results.finished_recving or None,
            failed_recving=results.failed_recving,
            invalid_block_ids=invalid,
            kv_connector_worker_meta=worker_meta,
        )
        return _mr_output_with_kv(kv_out)

    def run_rank_save(self, rank: int, metadata: MultiKVConnectorMetadata) -> Any:
        wrapper = self.workers[rank]
        wrapper.bind_connector_metadata(metadata)
        wrapper.wait_for_save()
        mooncake = self.mooncake_workers[rank]
        assert mooncake.connector_worker is not None
        send_thread = mooncake.connector_worker.kv_send_thread
        assert send_thread is not None
        send_thread.request_queue.join()
        worker_meta = wrapper.build_connector_worker_meta()
        wrapper.clear_connector_metadata()
        return worker_meta

    def shutdown(self) -> None:
        self.scheduler.shutdown()
        for wrapper in self.workers:
            wrapper.shutdown()
        # Release KV cache storages only after every worker thread has joined;
        # keep them referenced if a thread failed to stop.
        if all(_mooncake_threads_stopped(c) for c in self.mooncake_workers):
            self._kv_caches.clear()


def _seed_store(
    *,
    engine_id: str,
    cluster: _SharedDRAMCluster,
    kv_cfg: KVCacheConfig,
    prompts: dict[str, list[int]],
    pp_size: int = 2,
) -> None:
    """Populate the shared Store through the real Mooncake save path."""
    n_blocks = len(next(iter(prompts.values()))) // BLOCK_SIZE
    groups = len(kv_cfg.kv_cache_groups)
    seed_sched_cfg = _make_vllm_config(
        engine_id,
        rank=0,
        pp_size=pp_size,
        kv_transfer_config=_mooncake_only_config(engine_id),
    )
    seed_sched_conn = IluMooncakeStoreConnector(
        seed_sched_cfg, KVConnectorRole.SCHEDULER, kv_cfg
    )
    seed_workers: list[IluMooncakeStoreConnector] = []
    # Keep the seed KV cache storages alive until the send threads have joined;
    # the production worker records only raw addresses.
    seed_caches: list[dict[str, torch.Tensor]] = []
    try:
        for rank in range(pp_size):
            worker_cfg = _make_vllm_config(
                engine_id,
                rank=rank,
                pp_size=pp_size,
                kv_transfer_config=_mooncake_only_config(engine_id),
            )
            worker = IluMooncakeStoreConnector(
                worker_cfg, KVConnectorRole.WORKER, kv_cfg
            )
            caches = _make_kv_caches(kv_cfg)
            worker.register_kv_caches(caches)
            seed_caches.append(caches)
            seed_workers.append(worker)

        seed_scheduler = seed_sched_conn.connector_scheduler
        assert seed_scheduler is not None
        for req_id, tokens in prompts.items():
            request = _make_request(req_id, tokens)
            blocks = tuple(
                list(range(g * n_blocks + 1, (g + 1) * n_blocks + 1))
                for g in range(groups)
            )
            seed_scheduler.update_state_after_alloc(request, _make_blocks(blocks), 0)
            meta = seed_scheduler.build_connector_meta(
                _sched_output(
                    new_reqs=[_new_req_data(req_id, tokens, blocks)],
                    num_scheduled_tokens={req_id: len(tokens)},
                )
            )
            assert isinstance(meta, MooncakeStoreConnectorMetadata)
            for worker in seed_workers:
                worker.bind_connector_metadata(meta)
                worker.wait_for_save()
                cw = worker.connector_worker
                assert cw is not None and cw.kv_send_thread is not None
                cw.kv_send_thread.request_queue.join()
                worker.clear_connector_metadata()
    finally:
        seed_sched_conn.shutdown()
        for worker in seed_workers:
            worker.shutdown()
        if all(_mooncake_threads_stopped(w) for w in seed_workers):
            seed_caches.clear()


def _count_lookup_calls(
    harness: _PrefillHarness, monkeypatch: pytest.MonkeyPatch
) -> list[int]:
    calls: list[int] = []
    worker = harness.mooncake_workers[0].connector_worker
    assert worker is not None
    original = worker.lookup

    def _counted_lookup(num_tokens: int, block_hashes: Any) -> Any:
        calls.append(int(num_tokens))
        return original(num_tokens, block_hashes)

    monkeypatch.setattr(worker, "lookup", _counted_lookup)
    return calls


def _batch_get_lengths_since(cluster: _SharedDRAMCluster, start: int) -> list[int]:
    return [len(keys) for keys in cluster.batch_get_calls[start:]]


# ---------------------------------------------------------------------------
# Core field-pattern regression: persistent -707 must recover, not terminate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fail_count", "load_failure_policy"),
    [
        *((count, "recompute") for count in _FIELD_FAIL_COUNTS),
        (_FIELD_FAIL_COUNTS[0], "fail"),
    ],
)
def test_field_persistent_lease_707_recovers_same_request(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    fail_count: int,
    load_failure_policy: Literal["recompute", "fail"],
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=True)
    tokens = list(range(PROMPT_TOKENS))

    _seed_store(
        engine_id="seed-persistent",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-a": tokens},
    )
    batch_get_start = len(cluster.batch_get_calls)

    harness = _PrefillHarness(
        engine_id="p-persistent",
        cluster=cluster,
        kv_cfg=kv_cfg,
        load_failure_policy=load_failure_policy,
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req = _make_request(
            "req-persistent", tokens, kv_transfer_params=_prefill_decode_params()
        )
        harness.scheduler.add_request(req)

        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        assert lookup_calls == [PROMPT_TOKENS]
        meta0 = step0.kv_connector_metadata
        assert isinstance(meta0, MultiKVConnectorMetadata)
        mc_meta0 = meta0.metadata[1]
        assert isinstance(mc_meta0, MooncakeStoreConnectorMetadata)
        load_metas = [m for m in mc_meta0.requests if m.load_spec is not None]
        assert len(load_metas) == 1
        assert load_metas[0].load_spec is not None
        assert load_metas[0].load_spec.can_load is True
        assert load_metas[0].can_save is False
        allocated_before = harness.scheduler.kv_cache_manager.get_block_ids(
            req.request_id
        )
        assert all(allocated_before)

        # Rank 0 reports failure+finished first; rank 1 has not completed yet.
        plan0 = _FailPlan(fail_count, persistent=True)
        plan1 = _FailPlan(fail_count, persistent=True)
        harness.prepare_rank_load(0, meta0, plan0)
        out0 = harness.collect_rank_output(0)
        agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        merged1 = agg.aggregate([out0, _empty_mr_output()])
        assert merged1 is not None
        kv1 = merged1.kv_connector_output
        assert kv1 is not None
        assert not kv1.finished_recving
        assert not kv1.failed_recving
        harness.scheduler.update_from_output(step0, merged1)
        # No release/recompute before every rank has finished its reads.
        assert req.request_id in harness.scheduler.requests
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        assert harness.scheduler.kv_cache_manager.get_block_ids(req.request_id)
        assert (
            harness.scheduler.kv_cache_manager.block_pool.blocks[
                allocated_before[0][0]
            ].ref_cnt
            > 0
        )

        # Rank 1 completes later: the real aggregator now emits the failure.
        harness.prepare_rank_load(1, meta0, plan1)
        out1 = harness.collect_rank_output(1)
        step1 = harness.scheduler.schedule()
        merged2 = agg.aggregate([_empty_mr_output(), out1])
        assert merged2 is not None
        kv2 = merged2.kv_connector_output
        assert kv2 is not None
        assert kv2.finished_recving == {req.request_id}
        assert kv2.failed_recving == {req.request_id}
        assert not kv2.invalid_block_ids
        outputs = harness.scheduler.update_from_output(step1, merged2)

        # Field keyset is retried once (512 -> fail_count) per rank.
        per_rank = _batch_get_lengths_since(cluster, batch_get_start)
        assert per_rank == [
            LOAD_KEYS_PER_RANK,
            fail_count,
            LOAD_KEYS_PER_RANK,
            fail_count,
        ]

        if load_failure_policy == "fail":
            assert req.status == RequestStatus.FINISHED_ERROR
            assert req.request_id not in harness.scheduler.requests
            [error] = outputs[req.client_index].outputs
            assert error.request_id == req.request_id
            assert error.finish_reason == req.get_finished_reason()
            assert error.new_token_ids == []
            assert all(
                block.ref_cnt == 0
                for block in harness.scheduler.kv_cache_manager.block_pool.blocks
            )
            return

        # Candidate behavior: same request survives, rewinds, does not cache
        # the failed external prefix.
        assert req.request_id in harness.scheduler.requests, (
            "persistent -707 Store load failure must not terminate the "
            f"Prefill request (status={req.status})"
        )
        assert req.status != RequestStatus.FINISHED_ERROR
        assert req.num_computed_tokens == 0
        probe = _make_request("probe-local-cache", tokens)
        _, local_hit, _ = harness.scheduler.kv_cache_manager.get_computed_blocks(probe)
        assert local_hit == 0

        # Re-enter the Scheduler: full local recompute, no Store lookup/read.
        lookup_before = len(lookup_calls)
        get_before = len(cluster.batch_get_calls)
        step2 = harness.scheduler.schedule()
        assert step2.num_scheduled_tokens.get(req.request_id) == PROMPT_TOKENS
        assert req.status == RequestStatus.RUNNING
        assert len(lookup_calls) == lookup_before
        assert len(cluster.batch_get_calls) == get_before
        # Recovery markers are cleared when the request is rescheduled.
        assert req.request_id not in harness.scheduler.failed_recving_kv_req_ids
        assert req.request_id not in harness.scheduler.finished_recving_kv_req_ids
        assert req.request_id not in harness.mooncake_scheduler.load_specs

        # Real push scheduler emits a fresh chunk for the same request id with
        # the newly allocated block metadata; no premature abort/ERR state.
        meta2 = step2.kv_connector_metadata
        assert isinstance(meta2, MultiKVConnectorMetadata)
        nixl_meta = meta2.metadata[0]
        mc_meta = meta2.metadata[1]
        assert req.request_id in nixl_meta.reqs_to_send_chunked
        chunk = nixl_meta.reqs_to_send_chunked[req.request_id]
        assert chunk.decode_engine_id == "decode-0"
        assert chunk.prefill_tokens == PROMPT_TOKENS
        assert chunk.is_last_chunk is True
        current_blocks = harness.scheduler.kv_cache_manager.get_block_ids(
            req.request_id
        )
        assert tuple(tuple(group) for group in chunk.local_block_ids) == tuple(
            tuple(group) for group in current_blocks
        )
        assert req.request_id not in nixl_meta.reqs_not_processed
        assert req.request_id not in nixl_meta.reqs_to_send
        assert req.request_id not in getattr(nixl_meta, "aborted_chunk_send_reqs", ())
        save_metas = [
            m for m in mc_meta.requests if m.req_id == req.request_id and m.can_save
        ]
        assert len(save_metas) == 1
        assert save_metas[0].load_spec is None
        assert save_metas[0].token_ids_start == 0
        assert save_metas[0].token_len_chunk == PROMPT_TOKENS

        # Cache-manager lifecycle: recomputed blocks are re-recorded for
        # zeroing on reallocation (mixed-precision KV cache).
        assert harness.scheduler.needs_kv_cache_zeroing is True
        assert step2.new_block_ids_to_zero
        zeroed = set(step2.new_block_ids_to_zero)
        assert all(bid in zeroed for group in current_blocks for bid in group)

        # Complete the recomputed request; the real Mooncake save path
        # finishes its job and chunked push holds blocks until the worker
        # reports finished_sending, then releases everything.
        save_outputs = [
            _mr_output_with_kv(
                KVConnectorOutput(
                    kv_connector_worker_meta=harness.run_rank_save(rank, meta2)
                )
            )
            for rank in range(harness.pp_size)
        ]
        save_agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        save_merged = save_agg.aggregate(save_outputs)
        assert save_merged is not None
        assert save_merged.kv_connector_output is not None
        worker_meta = save_merged.kv_connector_output.kv_connector_worker_meta
        assert worker_meta is not None

        finish_out = _mr_output_with_kv(
            KVConnectorOutput(kv_connector_worker_meta=worker_meta),
            req_ids=[req.request_id],
            sampled_token_ids=[[7]],
        )
        harness.scheduler.update_from_output(step2, finish_out)
        assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED

        step3 = harness.scheduler.schedule()
        assert req.request_id not in step3.num_scheduled_tokens
        nixl_meta3 = step3.kv_connector_metadata.metadata[0]
        assert req.request_id not in nixl_meta3.reqs_to_send_chunked
        harness.scheduler.update_from_output(
            step3,
            _mr_output_with_kv(KVConnectorOutput(finished_sending={req.request_id})),
        )
        assert req.request_id not in harness.scheduler.requests
        assert not harness.scheduler.running
        assert not harness.scheduler.waiting
        assert not harness.scheduler.kv_holding_waiting
        assert not harness.scheduler.finished_recving_kv_req_ids
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler._inflight_prefills
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
    finally:
        harness.shutdown()


# ---------------------------------------------------------------------------
# Generic GET failure / mixed error codes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["generic", "mixed"])
def test_generic_store_get_failure_recovers_without_retry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    case: str,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=True)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id=f"seed-{case}",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={f"seed-{case}": tokens},
    )
    batch_get_start = len(cluster.batch_get_calls)

    harness = _PrefillHarness(
        engine_id=f"p-{case}",
        cluster=cluster,
        kv_cfg=kv_cfg,
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req = _make_request(
            f"req-{case}", tokens, kv_transfer_params=_prefill_decode_params()
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        meta0 = step0.kv_connector_metadata

        if case == "generic":
            plan0 = _FailPlan(64, code=-704, persistent=True)
            plan1 = _FailPlan(64, code=-704, persistent=True)
        else:
            plan0 = _FailPlan(
                64,
                code=MOONCAKE_ERROR_LEASE_EXPIRED,
                persistent=True,
                mixed_code=-704,
            )
            plan1 = _FailPlan(
                64,
                code=MOONCAKE_ERROR_LEASE_EXPIRED,
                persistent=True,
                mixed_code=-704,
            )

        harness.prepare_rank_load(0, meta0, plan0)
        out0 = harness.collect_rank_output(0)
        harness.prepare_rank_load(1, meta0, plan1)
        out1 = harness.collect_rank_output(1)
        agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        merged = agg.aggregate([out0, out1])
        assert merged is not None
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.failed_recving == {req.request_id}
        harness.scheduler.update_from_output(step0, merged)

        # Neither generic errors nor mixed -707/-704 may trigger a second read.
        assert _batch_get_lengths_since(cluster, batch_get_start) == [
            LOAD_KEYS_PER_RANK,
            LOAD_KEYS_PER_RANK,
        ]
        assert req.request_id in harness.scheduler.requests, (
            f"{case} Store GET failure must recover under safe preconditions "
            f"(status={req.status})"
        )
        assert req.status != RequestStatus.FINISHED_ERROR
        assert req.num_computed_tokens == 0

        lookup_before = len(lookup_calls)
        get_before = len(cluster.batch_get_calls)
        step2 = harness.scheduler.schedule()
        assert step2.num_scheduled_tokens.get(req.request_id) == PROMPT_TOKENS
        assert len(lookup_calls) == lookup_before
        assert len(cluster.batch_get_calls) == get_before
    finally:
        harness.shutdown()


# ---------------------------------------------------------------------------
# Adjacent success controls: retry success (150/145) and normal hit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fail_count", "expect_retry"),
    [
        (_FIELD_RETRY_SUCCESS_COUNTS[0], True),
        (_FIELD_RETRY_SUCCESS_COUNTS[1], True),
        (0, False),
    ],
)
def test_adjacent_lease_retry_and_normal_hit_controls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    fail_count: int,
    expect_retry: bool,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=True)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id=f"seed-ctrl-{fail_count}",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={f"seed-ctrl-{fail_count}": tokens},
    )
    batch_get_start = len(cluster.batch_get_calls)

    harness = _PrefillHarness(
        engine_id=f"p-ctrl-{fail_count}",
        cluster=cluster,
        kv_cfg=kv_cfg,
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req = _make_request(
            f"req-ctrl-{fail_count}",
            tokens,
            kv_transfer_params=_prefill_decode_params(),
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        meta0 = step0.kv_connector_metadata

        if fail_count:
            plan0 = _FailPlan(fail_count, persistent=False)
            plan1 = _FailPlan(fail_count, persistent=False)
        else:
            plan0 = plan1 = None
        harness.prepare_rank_load(0, meta0, plan0)
        out0 = harness.collect_rank_output(0)
        harness.prepare_rank_load(1, meta0, plan1)
        out1 = harness.collect_rank_output(1)

        expected_calls = [LOAD_KEYS_PER_RANK] * 2
        if expect_retry:
            expected_calls = [
                LOAD_KEYS_PER_RANK,
                fail_count,
                LOAD_KEYS_PER_RANK,
                fail_count,
            ]
        assert _batch_get_lengths_since(cluster, batch_get_start) == expected_calls

        agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        merged = agg.aggregate([out0, out1])
        assert merged is not None
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.finished_recving == {req.request_id}
        assert not kv_out.failed_recving
        harness.scheduler.update_from_output(step0, merged)
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS

        lookup_before = len(lookup_calls)
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens.get(req.request_id) == (
            PROMPT_TOKENS - HIT_TOKENS
        )
        assert len(lookup_calls) == lookup_before
        assert req.status == RequestStatus.RUNNING

        meta1 = step1.kv_connector_metadata
        assert isinstance(meta1, MultiKVConnectorMetadata)
        mc_meta = meta1.metadata[1]
        save_metas = [
            m for m in mc_meta.requests if m.req_id == req.request_id and m.can_save
        ]
        assert len(save_metas) == 1
        # Loaded prefix must not be re-saved; only the remaining tail is saved.
        assert save_metas[0].token_ids_start == HIT_TOKENS
        assert save_metas[0].token_len_chunk == PROMPT_TOKENS
        assert req.request_id in meta1.metadata[0].reqs_to_send_chunked
    finally:
        harness.shutdown()


# ---------------------------------------------------------------------------
# Mixed provenance + parallel normal request isolation
# ---------------------------------------------------------------------------


def test_mixed_source_and_parallel_normal_request_isolated(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=True)
    tokens_a = list(range(PROMPT_TOKENS))
    tokens_c = [50_000 + i for i in range(PROMPT_TOKENS)]
    tokens_b = [100_000 + i for i in range(PROMPT_TOKENS)]
    _seed_store(
        engine_id="seed-mixed",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-a": tokens_a, "seed-c": tokens_c},
    )
    batch_get_start = len(cluster.batch_get_calls)

    harness = _PrefillHarness(
        engine_id="p-mixed",
        cluster=cluster,
        kv_cfg=kv_cfg,
        failed_nixl_requests={"req-b"},
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_a = _make_request(
            "req-a", tokens_a, kv_transfer_params=_prefill_decode_params()
        )
        req_b = _make_request(
            "req-b",
            tokens_b,
            kv_transfer_params=_decode_prefill_params(),
            max_tokens=16,
        )
        req_c = _make_request(
            "req-c", tokens_c, kv_transfer_params=_prefill_decode_params()
        )
        for request in (req_a, req_b, req_c):
            harness.scheduler.add_request(request)

        step0 = harness.scheduler.schedule()
        assert req_a.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req_b.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req_c.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert len(lookup_calls) == 3  # A hit, B miss (Mooncake probe), C hit
        meta0 = step0.kv_connector_metadata

        # A (Mooncake-selected) fails its own keys only; C still loads.
        a_hashes = {bytes(h).hex() for h in req_a.block_hashes[:256]}
        plan0 = _FailPlan(112, persistent=True, hash_filter=a_hashes)
        plan1 = _FailPlan(112, persistent=True, hash_filter=a_hashes)
        harness.prepare_rank_load(0, meta0, plan0)
        out0 = harness.collect_rank_output(0)
        harness.prepare_rank_load(1, meta0, plan1)
        out1 = harness.collect_rank_output(1)
        assert _batch_get_lengths_since(cluster, batch_get_start) == [
            LOAD_KEYS_PER_RANK,
            112,
            LOAD_KEYS_PER_RANK,
            LOAD_KEYS_PER_RANK,
            112,
            LOAD_KEYS_PER_RANK,
        ]

        agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        merged = agg.aggregate([out0, out1])
        assert merged is not None
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.finished_recving == {"req-a", "req-b", "req-c"}
        assert kv_out.failed_recving == {"req-a", "req-b"}
        harness.scheduler.update_from_output(step0, merged)

        # Mooncake Store failure A recovers; NIXL failure B still fails closed;
        # normal request C is promoted unchanged.
        assert req_a.request_id in harness.scheduler.requests, (
            f"Mooncake-selected P Store failure must recover (status={req_a.status})"
        )
        assert req_a.status != RequestStatus.FINISHED_ERROR
        assert req_a.num_computed_tokens == 0
        assert req_b.status == RequestStatus.FINISHED_ERROR
        assert req_b.request_id not in harness.scheduler.requests
        assert req_c.request_id in harness.scheduler.requests
        assert req_c.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req_c.num_computed_tokens == HIT_TOKENS

        lookup_before = len(lookup_calls)
        get_before = len(cluster.batch_get_calls)
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {
            "req-a": PROMPT_TOKENS,
            "req-c": PROMPT_TOKENS - HIT_TOKENS,
        }
        assert len(lookup_calls) == lookup_before
        assert len(cluster.batch_get_calls) == get_before

        meta1 = step1.kv_connector_metadata
        assert isinstance(meta1, MultiKVConnectorMetadata)
        nixl_meta = meta1.metadata[0]
        mc_meta = meta1.metadata[1]
        assert "req-a" in nixl_meta.reqs_to_send_chunked
        assert "req-c" in nixl_meta.reqs_to_send_chunked
        save_metas = {m.req_id: m for m in mc_meta.requests if m.can_save}
        assert save_metas["req-a"].token_ids_start == 0
        assert save_metas["req-c"].token_ids_start == HIT_TOKENS
        assert all(
            bid in set(step1.new_block_ids_to_zero)
            for bid in harness.scheduler.kv_cache_manager.get_block_ids("req-a")[0]
        )
    finally:
        harness.shutdown()


# ---------------------------------------------------------------------------
# Component: Mooncake scheduler short-circuit + marker lifecycle
# ---------------------------------------------------------------------------


def test_mooncake_scheduler_short_circuits_relookup_after_failed_recving(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    harness = _PrefillHarness(
        engine_id="mc-short-circuit",
        cluster=cluster,
        kv_cfg=kv_cfg,
    )
    try:
        mc_sched = harness.mooncake_scheduler
        lookup_calls: list[str] = []

        def _fake_lookup(
            req_id: str,
            num_tokens: int,
            block_hashes: Any,
            non_block: bool = False,
        ) -> MooncakeLookupResult:
            del num_tokens, block_hashes, non_block
            lookup_calls.append(req_id)
            return MooncakeLookupResult(HIT_TOKENS)

        monkeypatch.setattr(mc_sched.client, "lookup", _fake_lookup)
        tokens = list(range(PROMPT_TOKENS))
        req = _make_request(
            "req-sc", tokens, kv_transfer_params=_prefill_decode_params()
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert lookup_calls == ["req-sc"]
        meta0 = step0.kv_connector_metadata

        harness.prepare_rank_load(0, meta0, _FailPlan(10_000, persistent=True))
        out0 = harness.collect_rank_output(0)
        harness.prepare_rank_load(1, meta0, _FailPlan(10_000, persistent=True))
        out1 = harness.collect_rank_output(1)
        agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        merged = agg.aggregate([out0, out1])
        assert merged is not None
        assert merged.kv_connector_output is not None
        assert merged.kv_connector_output.failed_recving == {req.request_id}
        harness.scheduler.update_from_output(step0, merged)

        matched2, is_async2 = harness.scheduler.connector.get_num_new_matched_tokens(
            req, 0
        )
        assert (matched2, is_async2) == (0, False), (
            "a failed Mooncake Store request must short-circuit to a miss"
        )
        assert lookup_calls == ["req-sc"], (
            "failed request must not re-query Mooncake Store on reschedule"
        )
        assert req.request_id in harness.scheduler.requests, (
            "recoverable Store failure must keep the request alive "
            f"(status={req.status})"
        )

        # Marker is cleared on request finish so a fresh request can lookup.
        harness.scheduler.finish_requests(
            req.request_id, RequestStatus.FINISHED_ABORTED
        )
        harness.scheduler.schedule()
        req2 = _make_request(
            "req-sc", tokens, kv_transfer_params=_prefill_decode_params()
        )
        matched3, is_async3 = harness.scheduler.connector.get_num_new_matched_tokens(
            req2, 0
        )
        assert (matched3, is_async3) == (HIT_TOKENS, True)
        assert lookup_calls == ["req-sc", "req-sc"]
    finally:
        harness.shutdown()


def test_multi_rank_cross_step_provenance_without_last_frame_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Rank 0 fails in step N; rank 1 only completes in step N+1.

    The emitted failed_recving must still be attributed to the Store from the
    earlier step rather than relying on the final frame's metadata.
    """
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    harness = _PrefillHarness(
        engine_id="p-cross-step",
        cluster=cluster,
        kv_cfg=kv_cfg,
    )
    try:
        lookup_calls: list[str] = []
        mc_sched = harness.mooncake_scheduler

        def _fake_lookup(
            req_id: str,
            num_tokens: int,
            block_hashes: Any,
            non_block: bool = False,
        ) -> MooncakeLookupResult:
            del num_tokens, block_hashes, non_block
            lookup_calls.append(req_id)
            return MooncakeLookupResult(HIT_TOKENS)

        monkeypatch.setattr(mc_sched.client, "lookup", _fake_lookup)
        tokens = list(range(PROMPT_TOKENS))
        req = _make_request(
            "req-cross", tokens, kv_transfer_params=_prefill_decode_params()
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        meta0 = step0.kv_connector_metadata

        harness.prepare_rank_load(0, meta0, _FailPlan(10_000, persistent=True))
        out0 = harness.collect_rank_output(0)
        agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        merged1 = agg.aggregate([out0, _empty_mr_output()])
        assert merged1 is not None
        assert merged1.kv_connector_output is not None
        assert not merged1.kv_connector_output.failed_recving
        harness.scheduler.update_from_output(step0, merged1)
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS

        # Rank 1 reports only completion, with no failure metadata.
        step1 = harness.scheduler.schedule()
        rank1_done = _mr_output_with_kv(
            KVConnectorOutput(finished_recving={req.request_id})
        )
        merged2 = agg.aggregate([_empty_mr_output(), rank1_done])
        assert merged2 is not None
        assert merged2.kv_connector_output is not None
        assert merged2.kv_connector_output.failed_recving == {req.request_id}
        harness.scheduler.update_from_output(step1, merged2)

        assert req.request_id in harness.scheduler.requests, (
            "cross-step Store provenance must keep the request recoverable "
            f"(status={req.status})"
        )
        assert req.num_computed_tokens == 0
        step2 = harness.scheduler.schedule()
        assert step2.num_scheduled_tokens.get(req.request_id) == PROMPT_TOKENS
        assert lookup_calls == ["req-cross"]
    finally:
        harness.shutdown()


def test_mooncake_scheduler_overlapping_group_block_ids_failed_reset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """HMA block ids are per-group; failed_recving resets request-level state."""
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    cfg = _make_vllm_config(
        "mc-overlap",
        rank=0,
        pp_size=2,
        kv_transfer_config=_multi_connector_config("mc-overlap"),
    )
    multi = MultiConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    try:
        mooncake = multi.sub_connectors[1]
        assert isinstance(mooncake, IluMooncakeStoreConnector)
        mc_sched = mooncake.connector_scheduler
        assert mc_sched is not None
        monkeypatch.setattr(
            mc_sched.client,
            "lookup",
            lambda *args, **kwargs: MooncakeLookupResult(32),
        )
        req = _make_request(
            "req-overlap",
            list(range(64)),
            kv_transfer_params=_prefill_decode_params(),
        )
        matched, is_async = multi.get_num_new_matched_tokens(req, 0)
        assert (matched, is_async) == (32, True)
        # Same numeric block ids in both groups: only per-request reset is safe.
        blocks = _make_blocks(([1, 2], [1, 2]))
        multi.update_state_after_alloc(req, blocks, 32)
        meta = multi.build_connector_meta(_sched_output())
        assert isinstance(meta, MultiKVConnectorMetadata)
        mc_meta = meta.metadata[1]
        assert isinstance(mc_meta, MooncakeStoreConnectorMetadata)
        assert len(mc_meta.requests) == 1
        assert mc_meta.requests[0].load_spec is not None

        multi.update_connector_output(
            KVConnectorOutput(failed_recving={req.request_id})
        )
        assert req.request_id not in mc_sched.load_specs
        tracker = mc_sched._request_trackers.get(req.request_id)
        assert tracker is None or tracker.token_len == 0
    finally:
        multi.shutdown()


# ---------------------------------------------------------------------------
# Non-target behavior: single group, sync load, ignored/late failures
# ---------------------------------------------------------------------------


def test_single_group_invalid_blocks_still_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=False, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))

    harness = _PrefillHarness(
        engine_id="p-single-group",
        cluster=cluster,
        kv_cfg=kv_cfg,
        load_failure_policy="fail",
    )
    try:
        lookup_calls: list[int] = []
        mc_sched = harness.mooncake_scheduler
        monkeypatch.setattr(
            mc_sched.client,
            "lookup",
            lambda *args, **kwargs: (
                lookup_calls.append(1) or MooncakeLookupResult(HIT_TOKENS)
            ),
        )
        req = _make_request(
            "req-single", tokens, kv_transfer_params=_prefill_decode_params()
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        meta0 = step0.kv_connector_metadata

        plan = _FailPlan(10_000, persistent=True)
        harness.prepare_rank_load(0, meta0, plan)
        out0 = harness.collect_rank_output(0)
        harness.prepare_rank_load(1, meta0, plan)
        out1 = harness.collect_rank_output(1)
        agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        merged = agg.aggregate([out0, out1])
        assert merged is not None
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.invalid_block_ids
        assert not kv_out.failed_recving
        harness.scheduler.update_from_output(step0, merged)

        assert req.status == RequestStatus.FINISHED_ERROR
        assert req.request_id not in harness.scheduler.requests
        assert len(lookup_calls) == 1
    finally:
        harness.shutdown()


@pytest.mark.parametrize("runner", ["v1", "v2"])
@pytest.mark.parametrize("outcome", [8191, 4096, 0, -1102, "exception", "async"])
def test_ordinary_hma_load_runner_and_scheduler(monkeypatch, tmp_path, runner, outcome):
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config()
    for group in kv_cfg.kv_cache_groups:
        group.kv_cache_spec = replace(group.kv_cache_spec, head_size=128)
    load_async = outcome == "async"
    harness = _PrefillHarness(
        engine_id="p-hma-tp2",
        cluster=cluster,
        kv_cfg=kv_cfg,
        load_async=load_async,
        max_load_retries=0,
    )
    dist = torch.distributed
    rank_local = threading.local()
    rendezvous = dist.HashStore()
    drained = [False, False]
    read_ranks = set()
    forwarded = []
    release_reads = threading.Event()

    def make_group(rank):
        return dist.ProcessGroupGloo(rendezvous, rank, 2, timedelta(seconds=10))

    def current_stream():
        rank = rank_local.rank

        def drain():
            drained[rank] = True

        return SimpleNamespace(synchronize=drain)

    def read(rank, keys, addrs, sizes):
        if load_async:
            assert release_reads.wait(timeout=10)
        assert load_async or drained[rank]
        assert all(sum(row) == 8192 for row in sizes)
        read_ranks.add(rank)
        if rank == 1 and not load_async:
            if outcome == "exception":
                raise RuntimeError("injected read exception")
            return [outcome] + [8192] * (len(keys) - 1)
        return [8192] * len(keys)

    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(
        dist,
        "all_reduce",
        lambda tensor, *, op, group: group.allreduce(tensor, op).wait(),
    )
    monkeypatch.setattr(
        runner_v1, "get_kv_transfer_group", lambda: harness.workers[rank_local.rank]
    )
    monkeypatch.setattr(runner_v1, "get_forward_context", SimpleNamespace)
    monkeypatch.setattr(runner_v2, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(runner_v2, "get_forward_context", SimpleNamespace)
    try:
        scheduler = harness.scheduler
        monkeypatch.setattr(
            harness.mooncake_scheduler.client,
            "lookup",
            lambda *args, **kwargs: MooncakeLookupResult(HIT_TOKENS),
        )
        req = _make_request(
            "req-hma-tp2",
            list(range(PROMPT_TOKENS)),
            kv_transfer_params=_prefill_decode_params(),
        )
        scheduler.add_request(req)
        first = scheduler.schedule()
        assert first.has_sync_kv_loads == (not load_async)
        assert req.status == (
            RequestStatus.WAITING_FOR_REMOTE_KVS
            if load_async
            else RequestStatus.RUNNING
        )

        with ThreadPoolExecutor(max_workers=2) as executor:
            for rank, group in enumerate(executor.map(make_group, range(2))):
                worker = harness.mooncake_workers[rank].connector_worker
                worker.tp_size = 2
                worker.tp_rank = rank
                worker._load_tp = SimpleNamespace(cpu_group=group)
                worker._has_device_regions = True
                for receiver in worker.kv_recv_threads:
                    monkeypatch.setattr(
                        receiver,
                        "_batch_get",
                        lambda *args, rank=rank: read(rank, *args),
                    )

            def run_rank(rank, step):
                rank_local.rank = rank
                wrapper = harness.workers[rank]
                connector = object.__new__(runner_v2.ActiveKVConnector)
                connector.kv_connector = wrapper
                connector.vllm_config = harness.scheduler_cfg
                connector._disabled = False
                if load_async:
                    if runner == "v1":
                        return copy(
                            runner_v1.KVConnectorModelRunnerMixin.kv_connector_no_forward(
                                step, harness.scheduler_cfg
                            )
                        )
                    return copy(connector.no_forward(step))
                with pytest.raises(
                    RuntimeError, match="synchronous HMA KV load failed"
                ):
                    if runner == "v1":
                        with runner_v1.KVConnectorModelRunnerMixin._get_kv_connector_output(
                            step
                        ):
                            forwarded.append(rank)
                    else:
                        connector.pre_forward(step)
                        forwarded.append(rank)
                wrapper.bind_connector_metadata(step.kv_connector_metadata)
                return harness.collect_rank_output(rank)

            aggregator = KVOutputAggregator(expected_finished_count=2)
            try:
                rank_outputs = list(executor.map(run_rank, range(2), (first, first)))
            finally:
                release_reads.set()
            merged = aggregator.aggregate(rank_outputs)
            assert not merged.kv_connector_output.finished_recving
            if load_async:
                assert not scheduler.update_from_output(first, merged)
                assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                for mc in harness.mooncake_workers:
                    mc.connector_worker.recv_request_queue.join()
                poll = scheduler.schedule()
                assert poll.total_num_scheduled_tokens == 0
                rank_outputs = list(executor.map(run_rank, range(2), (poll, poll)))
                merged = aggregator.aggregate(rank_outputs)

        assert read_ranks == {0, 1}
        assert not forwarded
        assert not req.output_token_ids
        assert not merged.kv_connector_output.failed_recving
        if load_async:
            assert merged.kv_connector_output.finished_recving == {req.request_id}
            assert not scheduler.update_from_output(poll, merged)
            assert scheduler.schedule().num_scheduled_tokens == {
                req.request_id: PROMPT_TOKENS - HIT_TOKENS
            }
        else:
            assert drained == [True, True]
            assert not merged.kv_connector_output.finished_recving
    finally:
        harness.shutdown()


class _MLALoadPlane:
    """CPU plane that records the operations whose CUDA lifetime is under test."""

    is_cuda = True

    def __init__(self, tensor, plane, trace, failure):
        self.tensor = tensor
        self.shape = tensor.shape
        self.device = tensor.device
        self.plane = plane
        self.trace = trace
        self.failure = failure

    def index_select(self, dim, ids):
        self.trace.append(("pack", self.plane))
        if self.plane == 1 and self.failure == "pack":
            raise torch.OutOfMemoryError("injected second-plane pack OOM")
        return self.tensor.index_select(dim, ids)

    def index_copy_(self, dim, ids, rows):
        self.trace.append(("scatter", self.plane))
        if self.plane == 1 and self.failure == "scatter":
            raise RuntimeError("injected second-plane scatter failure")
        self.tensor.index_copy_(dim, ids, rows)


@pytest.mark.parametrize(
    ("scenario", "runner"),
    [
        ("short", "v1"),
        ("exception", "v2"),
        ("pack", "v1"),
        ("scatter", "v2"),
        ("fence", "v1"),
        ("allgather", "v2"),
        ("first-min", "v1"),
        ("event-create", "v2"),
        ("event-record", "v1"),
        ("event-wait", "v2"),
        ("internal-error", "v1"),
        ("gds-device-sync-fail", "v2"),
        ("gds-transfer-fail", "v2"),
        ("cancel", "v2"),
    ],
)
def test_mla_tp_hma_load_scheduler_lifecycle(monkeypatch, tmp_path, scenario, runner):
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    monkeypatch.setenv("MOONCAKE_GDS_ENABLE", "1")
    monkeypatch.setenv("MOONCAKE_SSD_OFFLOAD_PATH", str(tmp_path))
    kv_cfg = _make_kv_cache_config()
    kv_cfg.kv_cache_groups.extend(
        replace(group, layer_names=[f"extra-{i}"])
        for i, group in enumerate(kv_cfg.kv_cache_groups[:])
    )
    if scenario == "cancel":
        monkeypatch.setattr(
            mooncake_worker.envs, "VLLM_MOONCAKE_LOAD_RECV_THREADS", 2, raising=False
        )
    harness = _PrefillHarness(engine_id="mla-tp-hma", cluster=cluster, kv_cfg=kv_cfg)
    traces = [[], []]
    rank_local = threading.local()
    dist = torch.distributed
    rendezvous = dist.HashStore()
    min_calls = [0, 0]

    def make_group(rank):
        return dist.ProcessGroupGloo(rendezvous, rank, 2, timedelta(seconds=10))

    def current_stream(device):
        rank = rank_local.rank

        def drain():
            traces[rank].append(("sync", None))
            if scenario == "fence" and rank == 1:
                raise RuntimeError("injected CUDA stream sync failure")

        return SimpleNamespace(synchronize=drain)

    def cuda_event():
        rank = rank_local.rank
        if rank == 1 and scenario == "event-create":
            raise RuntimeError("injected CUDA event creation failure")

        def record():
            if rank == 1 and scenario == "event-record":
                raise RuntimeError("injected CUDA event recording failure")

        def synchronize():
            if rank == 1 and scenario == "event-wait":
                raise RuntimeError("injected CUDA event wait failure")

        return SimpleNamespace(record=record, synchronize=synchronize)

    def all_reduce(tensor, *, op, group):
        rank = rank_local.rank
        min_calls[rank] += 1
        if scenario == "first-min":
            raise RuntimeError("injected TP CPU MIN failure")
        group.allreduce(tensor, op).wait()

    def all_gather(out, inp, *, group):
        group._allgather_base(out, inp).wait()
        if rank_local.rank == 1 and scenario == "allgather":
            raise RuntimeError("injected device AllGather failure")

    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(torch.cuda, "Event", cuda_event)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(dist, "all_gather_into_tensor", all_gather)

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            groups = list(executor.map(make_group, range(2)))
            monkeypatch.setattr(
                mooncake_worker,
                "get_tp_group",
                lambda: SimpleNamespace(
                    rank_in_group=rank_local.rank,
                    world_size=2,
                    cpu_group=groups[rank_local.rank],
                    device_group=groups[rank_local.rank],
                ),
            )
            workers = [
                connector.connector_worker for connector in harness.mooncake_workers
            ]
            for rank, worker in enumerate(workers):
                assert worker._gds_enabled
                worker.tp_size = 2
                worker.tp_rank = rank
                worker._mla_group_views = [
                    tuple(
                        _MLALoadPlane(
                            torch.full((NUM_BLOCKS, 4), rank + 1, dtype=torch.uint8),
                            i,
                            traces[rank],
                            scenario if rank == 1 else None,
                        )
                        for i in range(2)
                    )
                    for _ in range(4)
                ]
                for recv in worker.kv_recv_threads:
                    recv.tp_rank = rank
                    recv.max_load_retries = 0

                    def batch_get(keys, addrs, sizes, *, rank=rank):
                        if rank == 1 and scenario == "exception":
                            raise RuntimeError("injected read exception")
                        if rank == 1 and scenario == "internal-error":
                            return [-1] * len(keys)
                        if rank == 1 and scenario == "gds-device-sync-fail":
                            return [-802] * len(keys)
                        if rank == 1 and scenario == "gds-transfer-fail":
                            return [-800] * len(keys)
                        short = int(rank == 1 and scenario == "short")
                        return [sum(row) - short for row in sizes]

                    monkeypatch.setattr(recv, "_batch_get", batch_get)

            hit_tokens = 2 * BLOCK_SIZE
            tokens = list(range(3 * BLOCK_SIZE))
            monkeypatch.setattr(
                harness.mooncake_scheduler.client,
                "lookup",
                lambda *args, **kwargs: MooncakeLookupResult(hit_tokens),
            )
            req = _make_request(
                "mla-load-failure", tokens, kv_transfer_params=_prefill_decode_params()
            )
            scheduler = harness.scheduler
            scheduler.add_request(req)
            if scenario == "cancel":
                later = _make_request(
                    "mla-later",
                    list(range(len(tokens), 2 * len(tokens))),
                    kv_transfer_params=_prefill_decode_params(),
                )
                scheduler.add_request(later)
            first = scheduler.schedule()
            assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            assert first.total_num_scheduled_tokens == 0
            assert not first.has_sync_kv_loads

            # Keep every local read pending during the initial runner call.
            with_read = threading.Event()
            release_first = threading.Event()
            for worker in workers:
                for recv in worker.kv_recv_threads:
                    read = recv._read_mla_tp

                    def delayed_read(load, read=read):
                        assert with_read.wait(timeout=10)
                        if (
                            scenario == "cancel"
                            and load.request.req_id == req.request_id
                        ):
                            assert release_first.wait(timeout=10)
                        read(load)

                    monkeypatch.setattr(recv, "_read_mla_tp", delayed_read)

            monkeypatch.setattr(
                runner_v1,
                "get_kv_transfer_group",
                lambda: harness.workers[rank_local.rank],
            )

            def no_forward(rank, step):
                rank_local.rank = rank
                if runner == "v2":
                    connector = object.__new__(runner_v2.ActiveKVConnector)
                    connector.kv_connector = harness.workers[rank]
                    connector.vllm_config = harness.scheduler_cfg
                    connector._disabled = False
                    return copy(connector.no_forward(step))
                return copy(
                    runner_v1.KVConnectorModelRunnerMixin.kv_connector_no_forward(
                        step, harness.scheduler_cfg
                    )
                )

            def run_step(step):
                return list(executor.map(no_forward, range(2), (step, step)))

            fatal_min_calls = {
                "first-min": 1,
                "event-create": 1,
                "event-record": 1,
                "event-wait": 2,
                "internal-error": 2,
                "gds-device-sync-fail": 2,
                "allgather": 4,
                "fence": 4,
            }

            def assert_fatal(step, match):
                calls = [executor.submit(no_forward, rank, step) for rank in range(2)]
                for call in calls:
                    with pytest.raises(RuntimeError, match=match):
                        call.result(timeout=15)
                assert min_calls == [fatal_min_calls[scenario]] * 2
                for rank, worker in enumerate(workers):
                    assert worker._mla_load_fatal
                    assert len(worker._mla_loads) == 1
                    results = worker.get_transfer_results(
                        set(), MooncakeStoreConnectorMetadata(set(), set())
                    )
                    assert not results.finished_recving and not results.failed_recving
                    assert not worker.kv_recv_threads[0].finished_requests
                    with pytest.raises(RuntimeError, match="unrecoverable GPU work"):
                        worker.start_load_kv(
                            MooncakeStoreConnectorMetadata(set(), set())
                        )
                    # A normal batch may already be queued when the earlier
                    # batch's failure is delivered to the executor.
                    rank_local.rank = rank
                    with pytest.raises(RuntimeError, match="unrecoverable GPU work"):
                        if runner == "v1":
                            with runner_v1.KVConnectorModelRunnerMixin._get_kv_connector_output(
                                step
                            ):
                                pytest.fail("forward after fatal Mooncake load")
                        else:
                            connector = object.__new__(runner_v2.ActiveKVConnector)
                            connector.kv_connector = harness.workers[rank]
                            connector._disabled = False
                            connector.pre_forward(step)
                            pytest.fail("forward after fatal Mooncake load")
                assert not req.output_token_ids

            if fatal_min_calls.get(scenario) == 1:
                try:
                    assert_fatal(first, "CPU MIN failed|could not fence KV page access")
                finally:
                    with_read.set()
                return

            aggregator = KVOutputAggregator(expected_finished_count=2)
            try:
                initial = aggregator.aggregate(run_step(first))
                assert not initial.kv_connector_output.finished_recving
                assert not initial.kv_connector_output.failed_recving
                assert not scheduler.update_from_output(first, initial)
                assert not req.output_token_ids
            finally:
                with_read.set()
            if scenario == "cancel":
                try:
                    for worker in workers:
                        assert worker._mla_loads[1].request.req_id == later.request_id
                        assert worker._mla_loads[1].read.result(timeout=10)
                        assert not worker._mla_loads[0].read.done()
                    block_ids = scheduler.kv_cache_manager.get_block_ids(req.request_id)
                    assert block_ids[0]
                    block = scheduler.kv_cache_manager.block_pool.blocks[
                        block_ids[0][0]
                    ]
                    scheduler.finish_requests(
                        req.request_id, RequestStatus.FINISHED_ABORTED
                    )
                    pending = scheduler.schedule()
                    assert pending.total_num_scheduled_tokens == 0
                    merged = aggregator.aggregate(run_step(pending))
                    assert not merged.kv_connector_output.finished_recving
                    scheduler.update_from_output(pending, merged)
                    assert block.ref_cnt > 0
                    assert not any(traces)
                finally:
                    release_first.set()
            for worker in workers:
                worker._mla_loads[0].read.exception(timeout=10)

            waiting = scheduler.schedule()
            assert waiting.total_num_scheduled_tokens == 0
            if scenario == "cancel":
                merged = aggregator.aggregate(run_step(waiting))
                assert merged.kv_connector_output.finished_recving == {
                    req.request_id,
                    later.request_id,
                }
                assert not merged.kv_connector_output.failed_recving
                assert all(trace[-1] == ("sync", None) for trace in traces)
                scheduler.update_from_output(waiting, merged)
                assert req.request_id not in scheduler.requests
                assert block.ref_cnt == 0
                assert not req.output_token_ids
                assert scheduler.schedule().num_scheduled_tokens == {
                    later.request_id: len(tokens) - hit_tokens
                }
                return
            assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            if scenario in fatal_min_calls:
                block_ids = scheduler.kv_cache_manager.get_block_ids(req.request_id)
                block = scheduler.kv_cache_manager.block_pool.blocks[block_ids[0][0]]
                scheduler.finish_requests(
                    req.request_id, RequestStatus.FINISHED_ABORTED
                )
                waiting = scheduler.schedule()
                assert_fatal(waiting, "could not fence KV page access")
                assert block.ref_cnt > 0
                if scenario in ("allgather", "fence"):
                    assert all(trace[-1] == ("sync", None) for trace in traces)
                return

            rank_outputs = run_step(waiting)
            for trace in traces:
                if scenario in ("pack", "scatter"):
                    assert trace[-1] == ("sync", None)
                    assert ("pack", 0) in trace
                    assert (("scatter", 0) in trace) == (scenario == "scatter")
                else:
                    assert not trace
            merged = aggregator.aggregate(rank_outputs)
            assert merged.kv_connector_output.failed_recving == {req.request_id}
            assert merged.kv_connector_output.finished_recving == {req.request_id}
            assert not merged.kv_connector_output.invalid_block_ids
            assert not scheduler.update_from_output(waiting, merged)
            assert not req.output_token_ids
            assert req.num_computed_tokens == 0
            recompute = scheduler.schedule()
            assert recompute.num_scheduled_tokens == {req.request_id: len(tokens)}
            assert all(
                item.load_spec is None
                for item in recompute.kv_connector_metadata.metadata[1].requests
            )
    finally:
        harness.shutdown()


def test_failed_recving_ignored_for_running_aborted_unknown_requests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    harness = _PrefillHarness(
        engine_id="p-safety",
        cluster=cluster,
        kv_cfg=kv_cfg,
        create_workers=False,
    )
    try:
        mc_sched = harness.mooncake_scheduler
        lookup_hit = {"value": 0}
        monkeypatch.setattr(
            mc_sched.client,
            "lookup",
            lambda *args, **kwargs: MooncakeLookupResult(lookup_hit["value"]),
        )
        # 1) A request already RUNNING is never rewound/recovered.
        running = _make_request("req-running", list(range(64)), max_tokens=16)
        harness.scheduler.add_request(running)
        step_r = harness.scheduler.schedule()
        assert step_r.num_scheduled_tokens.get("req-running") == 64
        assert running.status == RequestStatus.RUNNING
        out_r = _mr_output_with_kv(
            KVConnectorOutput(failed_recving={"req-running"}),
            req_ids=["req-running"],
            sampled_token_ids=[[7]],
        )
        harness.scheduler.update_from_output(step_r, out_r)
        assert running.status == RequestStatus.RUNNING
        assert running.num_computed_tokens == 64
        harness.scheduler.finish_requests("req-running", RequestStatus.FINISHED_ABORTED)
        assert "req-running" not in harness.scheduler.requests

        # 2) A cancelled WAITING_FOR_REMOTE_KVS request is not resurrected.
        tokens = list(range(PROMPT_TOKENS))
        lookup_hit["value"] = HIT_TOKENS
        waiting = _make_request(
            "req-aborted", tokens, kv_transfer_params=_prefill_decode_params()
        )
        harness.scheduler.add_request(waiting)
        step_w = harness.scheduler.schedule()
        assert waiting.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        harness.scheduler.finish_requests("req-aborted", RequestStatus.FINISHED_ABORTED)
        assert waiting.status == RequestStatus.FINISHED_ABORTED
        harness.scheduler.update_from_output(
            step_w,
            _mr_output_with_kv(
                KVConnectorOutput(
                    finished_recving={"req-aborted"},
                    failed_recving={"req-aborted"},
                )
            ),
        )
        assert waiting.status == RequestStatus.FINISHED_ABORTED
        assert "req-aborted" not in harness.scheduler.requests
        next_step = harness.scheduler.schedule()
        assert "req-aborted" not in next_step.num_scheduled_tokens

        # 3) Unknown failed ids are ignored without touching real requests.
        harness.scheduler.update_from_output(
            next_step,
            _mr_output_with_kv(KVConnectorOutput(failed_recving={"ghost-req"})),
        )
        assert "ghost-req" not in harness.scheduler.requests
    finally:
        harness.shutdown()


def test_duplicate_failed_recving_after_success_no_extra_work(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    harness = _PrefillHarness(
        engine_id="p-duplicate",
        cluster=cluster,
        kv_cfg=kv_cfg,
        create_workers=False,
    )
    try:
        lookup_calls: list[int] = []
        mc_sched = harness.mooncake_scheduler
        monkeypatch.setattr(
            mc_sched.client,
            "lookup",
            lambda *args, **kwargs: (
                lookup_calls.append(1) or MooncakeLookupResult(HIT_TOKENS)
            ),
        )
        tokens = list(range(PROMPT_TOKENS))
        req = _make_request(
            "req-dup",
            tokens,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert len(lookup_calls) == 1

        # Successful receive completion promotes the request.
        harness.scheduler.update_from_output(
            step0,
            _mr_output_with_kv(KVConnectorOutput(finished_recving={"req-dup"})),
        )
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens.get("req-dup") == (PROMPT_TOKENS - HIT_TOKENS)
        assert req.status == RequestStatus.RUNNING
        assert req.num_computed_tokens == PROMPT_TOKENS

        # Duplicate/late failed_recving for the RUNNING request is ignored.
        harness.scheduler.update_from_output(
            step1,
            _mr_output_with_kv(
                KVConnectorOutput(failed_recving={"req-dup"}),
                req_ids=["req-dup"],
                sampled_token_ids=[[7]],
            ),
        )
        assert req.status == RequestStatus.RUNNING
        assert req.num_computed_tokens == PROMPT_TOKENS
        assert len(lookup_calls) == 1

        # Finish it and deliver another late failure: no resurrection.
        harness.scheduler.finish_requests("req-dup", RequestStatus.FINISHED_ABORTED)
        assert req.status == RequestStatus.FINISHED_ABORTED
        harness.scheduler.update_from_output(
            step1,
            _mr_output_with_kv(KVConnectorOutput(finished_sending={"req-dup"})),
        )
        assert "req-dup" not in harness.scheduler.requests
        harness.scheduler.update_from_output(
            step1,
            _mr_output_with_kv(KVConnectorOutput(failed_recving={"req-dup"})),
        )
        assert "req-dup" not in harness.scheduler.requests
        assert len(lookup_calls) == 1
    finally:
        harness.shutdown()


def test_recovery_waits_when_scheduler_quota_exhausted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    harness = _PrefillHarness(
        engine_id="p-quota",
        cluster=cluster,
        kv_cfg=kv_cfg,
        max_num_seqs=1,
    )
    try:
        lookup_calls: list[str] = []

        def _lookup(
            req_id: str,
            num_tokens: int,
            block_hashes: Any,
            non_block: bool = False,
        ) -> MooncakeLookupResult:
            del num_tokens, block_hashes, non_block
            lookup_calls.append(req_id)
            return MooncakeLookupResult(HIT_TOKENS if req_id == "req-quota" else 0)

        mc_sched = harness.mooncake_scheduler
        monkeypatch.setattr(mc_sched.client, "lookup", _lookup)
        tokens = list(range(PROMPT_TOKENS))
        req = _make_request(
            "req-quota", tokens, kv_transfer_params=_prefill_decode_params()
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert lookup_calls.count("req-quota") == 1
        meta0 = step0.kv_connector_metadata

        harness.prepare_rank_load(0, meta0, _FailPlan(10_000, persistent=True))
        out0 = harness.collect_rank_output(0)
        harness.prepare_rank_load(1, meta0, _FailPlan(10_000, persistent=True))
        out1 = harness.collect_rank_output(1)
        agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        merged = agg.aggregate([out0, out1])
        assert merged is not None
        assert merged.kv_connector_output is not None
        assert merged.kv_connector_output.failed_recving == {req.request_id}

        # Occupy the only scheduler slot, then deliver the failed completion.
        occupier_tokens = list(range(64))
        occupier = _make_request("occupier", occupier_tokens, max_tokens=16)
        harness.scheduler.add_request(occupier)
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {"occupier": 64}
        harness.scheduler.update_from_output(
            step1,
            _mr_output_with_kv(
                merged.kv_connector_output,
                req_ids=["occupier"],
                sampled_token_ids=[[7]],
            ),
        )
        assert req.request_id in harness.scheduler.requests, (
            "recovery must keep the request alive when quota is exhausted "
            f"(status={req.status})"
        )
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 0

        # No free scheduler slot: the RUNNING occupier still decodes its one
        # token first, then the waiting loop stops at max_num_active_reqs=1.
        # The recovered request waits, without re-lookup or re-scheduling.
        step2 = harness.scheduler.schedule()
        assert step2.num_scheduled_tokens == {"occupier": 1}
        assert req.request_id not in step2.num_scheduled_tokens
        assert req.request_id in harness.scheduler.requests
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 0
        assert lookup_calls.count("req-quota") == 1

        harness.scheduler.finish_requests("occupier", RequestStatus.FINISHED_ABORTED)
        step3 = harness.scheduler.schedule()
        # The aborted occupier's prompt is a cached local prefix of req-quota,
        # so the reschedule adopts it and computes the remainder; the external
        # Store is still not re-queried.
        assert step3.num_scheduled_tokens.get(req.request_id) == (
            PROMPT_TOKENS - len(occupier_tokens)
        )
        assert req.status == RequestStatus.RUNNING
        assert req.num_computed_tokens == PROMPT_TOKENS
        assert lookup_calls.count("req-quota") == 1
    finally:
        harness.shutdown()


def test_failed_recving_not_recovered_when_chunk_already_committed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """A real P->D chunk emitted before preemption blocks Store-load recovery."""
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id="seed-chunk-committed",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-chunk": tokens},
    )
    harness = _PrefillHarness(
        engine_id="p-chunk-committed",
        cluster=cluster,
        kv_cfg=kv_cfg,
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req = _make_request(
            "req-chunk",
            tokens,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        meta0 = step0.kv_connector_metadata

        # The first Store load succeeds and a real chunk is emitted for the
        # request, committing its producer blocks.
        harness.prepare_rank_load(0, meta0, None)
        out0 = harness.collect_rank_output(0)
        harness.prepare_rank_load(1, meta0, None)
        out1 = harness.collect_rank_output(1)
        agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        merged = agg.aggregate([out0, out1])
        assert merged is not None
        assert merged.kv_connector_output is not None
        assert merged.kv_connector_output.finished_recving == {req.request_id}
        assert not merged.kv_connector_output.failed_recving
        harness.scheduler.update_from_output(step0, merged)

        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens.get(req.request_id) == (
            PROMPT_TOKENS - HIT_TOKENS
        )
        meta1 = step1.kv_connector_metadata
        assert isinstance(meta1, MultiKVConnectorMetadata)
        nixl_meta1 = meta1.metadata[0]
        assert req.request_id in nixl_meta1.reqs_to_send_chunked
        assert req.request_id in harness.nixl_scheduler._chunk_committed

        # Workers save the computed blocks, then the step is drained without
        # sampling so the request stays RUNNING.
        save_outputs = [
            _mr_output_with_kv(
                KVConnectorOutput(
                    kv_connector_worker_meta=harness.run_rank_save(rank, meta1)
                )
            )
            for rank in range(harness.pp_size)
        ]
        save_agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        save_merged = save_agg.aggregate(save_outputs)
        assert save_merged is not None
        assert save_merged.kv_connector_output is not None
        save_meta = save_merged.kv_connector_output.kv_connector_worker_meta
        assert save_meta is not None
        harness.scheduler.update_from_output(
            step1,
            _mr_output_with_kv(
                KVConnectorOutput(kv_connector_worker_meta=save_meta),
                req_ids=[req.request_id],
                sampled_token_ids=[[]],
            ),
        )
        assert req.status == RequestStatus.RUNNING

        # Preempt the running request; evict one middle cached block per KV
        # group so the reschedule needs the external Store prefix again.
        allocated = harness.scheduler.kv_cache_manager.get_block_ids(req.request_id)
        assert len(allocated) == 2
        assert len(allocated[0]) == PROMPT_TOKENS // BLOCK_SIZE
        harness.scheduler.running.remove(req)
        harness.scheduler._preempt_request(req, 0.0)
        assert req.status == RequestStatus.PREEMPTED
        assert req.num_computed_tokens == 0
        harness.scheduler.kv_cache_manager.evict_blocks(
            {allocated[0][128], allocated[1][128]}
        )

        # Real preemption inside schedule() skips waiting admission in that
        # same step and emits preempted_req_ids once. Consume that preemption
        # round before re-entry so the new load_spec is not dropped by the
        # preemption cleanup in build_connector_meta.
        harness.scheduler.set_pause_state(PauseState.PAUSED_NEW)
        preempt_step = harness.scheduler.schedule()
        harness.scheduler.set_pause_state(PauseState.UNPAUSED)
        assert preempt_step.num_scheduled_tokens == {}
        assert preempt_step.preempted_req_ids == {req.request_id}
        assert req.status == RequestStatus.PREEMPTED
        assert not harness.scheduler.reset_preempted_req_ids

        lookup_before = len(lookup_calls)
        step2 = harness.scheduler.schedule()
        assert step2.num_scheduled_tokens == {}
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert len(lookup_calls) == lookup_before + 1
        meta2 = step2.kv_connector_metadata
        assert isinstance(meta2, MultiKVConnectorMetadata)
        assert req.request_id not in meta2.metadata[0].reqs_to_send_chunked
        mc_meta2 = meta2.metadata[1]
        assert isinstance(mc_meta2, MooncakeStoreConnectorMetadata)
        assert any(
            m.req_id == req.request_id and m.load_spec is not None
            for m in mc_meta2.requests
        )
        assert req.request_id in harness.nixl_scheduler._chunk_committed

        # The Store load now fails; the committed-chunk guard must fail closed.
        harness.prepare_rank_load(0, meta2, _FailPlan(10_000, persistent=True))
        fail_out0 = harness.collect_rank_output(0)
        harness.prepare_rank_load(1, meta2, _FailPlan(10_000, persistent=True))
        fail_out1 = harness.collect_rank_output(1)
        fail_agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        fail_merged = fail_agg.aggregate([fail_out0, fail_out1])
        assert fail_merged is not None
        assert fail_merged.kv_connector_output is not None
        assert fail_merged.kv_connector_output.failed_recving == {req.request_id}
        held_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req.request_id)
        outputs = harness.scheduler.update_from_output(step2, fail_merged)

        assert req.status == RequestStatus.FINISHED_ERROR
        [error] = outputs[req.client_index].outputs
        assert error.request_id == req.request_id
        assert error.finish_reason == req.get_finished_reason()
        assert req.request_id in harness.scheduler.requests
        assert req.request_id not in harness.nixl_scheduler._chunk_committed
        assert req.request_id not in harness.nixl_scheduler._chunk_candidates
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
        assert (
            harness.scheduler.kv_cache_manager.get_block_ids(req.request_id)
            == held_blocks
        )
        after_error = harness.scheduler.schedule()
        assert after_error.kv_connector_metadata.metadata[
            0
        ].aborted_chunk_send_reqs == (req.request_id,)
        harness.scheduler.update_from_output(
            after_error,
            _mr_output_with_kv(KVConnectorOutput(finished_sending={req.request_id})),
        )
        assert req.request_id not in harness.scheduler.requests
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
    finally:
        harness.shutdown()


# ---------------------------------------------------------------------------
# NIXL push scheduler state boundaries
# ---------------------------------------------------------------------------


def _make_nixl_scheduler(
    engine_id: str, *, role: str, kv_cfg: KVCacheConfig
) -> IluNixlPushConnector:
    cfg = _make_vllm_config(
        engine_id,
        rank=0,
        pp_size=2,
        kv_transfer_config=_nixl_only_config(engine_id, role=role),
    )
    return IluNixlPushConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)


def test_nixl_push_d_pending_registration_preserved_and_nixl_failure_cleaned(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    connector = _make_nixl_scheduler("d-pending", role="kv_consumer", kv_cfg=kv_cfg)
    try:
        sched = connector.connector_scheduler
        assert sched is not None
        req = _make_request(
            "req-d-reg",
            list(range(64)),
            kv_transfer_params=_decode_prefill_params(),
            max_tokens=16,
        )
        connector.on_new_request(req)
        blocks = _make_blocks(([10, 11], [20, 21]))
        connector.update_state_after_alloc(req, blocks, 32)
        assert req.request_id in sched._push_pending_registrations
        assert req.request_id in sched._push_registration_deadlines
        assert req.request_id in sched._reg_allocations

        # A sibling Mooncake/other-request failure must not drop D's pending
        # registration state.
        connector.update_connector_output(
            KVConnectorOutput(failed_recving={"other-p-store-failure"})
        )
        assert req.request_id in sched._push_pending_registrations
        assert req.request_id in sched._push_registration_deadlines
        assert req.request_id in sched._reg_allocations

        # A true NIXL failure for D keeps the existing cleanup semantics.
        connector.update_connector_output(
            KVConnectorOutput(failed_recving={req.request_id})
        )
        assert req.request_id not in sched._push_pending_registrations
        assert req.request_id not in sched._push_registration_deadlines
    finally:
        connector.shutdown()


def test_nixl_push_p_request_finished_error_marks_not_processed(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    connector = _make_nixl_scheduler("p-error", role="kv_producer", kv_cfg=kv_cfg)
    try:
        sched = connector.connector_scheduler
        assert sched is not None
        req = _make_request(
            "req-p-error",
            list(range(64)),
            kv_transfer_params=_prefill_decode_params(),
        )
        connector.on_new_request(req)
        blocks = _make_blocks(([1, 2], [3, 4]))
        connector.update_state_after_alloc(req, blocks, 0)
        req.status = RequestStatus.FINISHED_ERROR
        delay_free, _ = connector.request_finished_all_groups(req, (([1, 2], [3, 4]),))
        assert delay_free is False
        assert req.request_id in sched._reqs_not_processed
        meta = connector.build_connector_meta(_sched_output())
        assert req.request_id in meta.reqs_not_processed
        assert req.request_id not in meta.reqs_to_send_chunked
    finally:
        connector.shutdown()


def test_standalone_async_store_recovers_without_pd_parameters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id="seed-standalone",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-standalone": tokens},
        pp_size=1,
    )
    cfg = _make_vllm_config(
        "standalone",
        pp_size=1,
        kv_transfer_config=_mooncake_only_config(
            "standalone", load_failure_policy="recompute"
        ),
    )
    scheduler = Scheduler(
        cfg,
        kv_cfg,
        StructuredOutputManager(cfg),
        block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        log_stats=False,
    )
    worker = IluMooncakeStoreConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    caches = _make_kv_caches(kv_cfg)
    worker.register_kv_caches(caches)
    try:
        req = _make_request("standalone-no-pd-params", tokens)
        assert req.kv_transfer_params is None
        scheduler.add_request(req)
        first = scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        cluster.get_codes_fn = _FailPlan(112, persistent=True)
        worker.bind_connector_metadata(first.kv_connector_metadata)
        worker.start_load_kv(SimpleNamespace())
        worker.connector_worker.recv_request_queue.join()
        result = worker.get_transfer_results(set())
        assert result.failed_recving == result.finished_recving == {req.request_id}
        worker_meta = worker.build_connector_worker_meta()
        worker.clear_connector_metadata()
        batch_gets = len(cluster.batch_get_calls)
        scheduler.update_from_output(
            first,
            _mr_output_with_kv(
                KVConnectorOutput(
                    finished_recving=result.finished_recving,
                    failed_recving=result.failed_recving,
                    kv_connector_worker_meta=worker_meta,
                ),
            ),
        )
        assert req.num_computed_tokens == 0
        second = scheduler.schedule()
        assert second.num_scheduled_tokens == {req.request_id: PROMPT_TOKENS}
        assert len(cluster.batch_get_calls) == batch_gets
        assert all(
            item.load_spec is None for item in second.kv_connector_metadata.requests
        )
    finally:
        scheduler.shutdown()
        worker.shutdown()


def test_multiconnector_local_request_recovers_without_relookup_livelock(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """A non-PD local request on P MultiConnector must skip failed external KV."""
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id="seed-mc-local",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-mc-local": tokens},
        pp_size=2,
    )
    harness = _PrefillHarness(
        engine_id="p-mc-local",
        cluster=cluster,
        kv_cfg=kv_cfg,
        pp_size=2,
        load_failure_policy="recompute",
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req = _make_request("local-no-pd-params", tokens, kv_transfer_params=None)
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        assert len(lookup_calls) == 1

        agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        outs = []
        for rank in range(harness.pp_size):
            harness.prepare_rank_load(
                rank, step0.kv_connector_metadata, _FailPlan(112, persistent=True)
            )
            outs.append(harness.collect_rank_output(rank))
        merged = agg.aggregate(outs)
        assert merged is not None
        harness.scheduler.update_from_output(step0, merged)
        assert req.request_id in harness.scheduler.requests
        assert req.num_computed_tokens == 0
        assert req.request_id not in getattr(
            harness.nixl_scheduler, "_store_recovered_reqs", set()
        )

        step1 = harness.scheduler.schedule()
        assert len(lookup_calls) == 1
        assert step1.num_scheduled_tokens == {req.request_id: PROMPT_TOKENS}
        mc_meta1 = step1.kv_connector_metadata.metadata[1]
        assert all(item.load_spec is None for item in mc_meta1.requests)
    finally:
        harness.shutdown()


def test_multiconnector_store_first_remote_prefill_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """A remote-prefill request that hits Store first on P must fail closed."""
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id="seed-store-first",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-store-first": tokens},
        pp_size=1,
    )
    kv_transfer_cfg = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        engine_id="p-store-first",
        kv_buffer_device="cuda",
        kv_load_failure_policy="recompute",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "IluMooncakeStoreConnector",
                    "kv_role": "kv_both",
                    "kv_buffer_device": "cuda",
                    "kv_load_failure_policy": "recompute",
                    "kv_connector_extra_config": _mooncake_extra_config(
                        load_async=True,
                        max_load_retries=1,
                    ),
                },
                {
                    "kv_connector": "IluNixlPushConnector",
                    "kv_role": "kv_producer",
                    "kv_buffer_device": "cuda",
                    "kv_connector_extra_config": {
                        "kv_lease_duration": 30,
                        "push_registration_timeout": 600.0,
                        "push_registration_max_retries": 0,
                    },
                },
            ]
        },
    )
    cfg = _make_vllm_config(
        "p-store-first", pp_size=1, kv_transfer_config=kv_transfer_cfg
    )
    scheduler = Scheduler(
        cfg,
        kv_cfg,
        StructuredOutputManager(cfg),
        block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        log_stats=False,
    )
    worker_cfg = _make_vllm_config(
        "p-store-first",
        pp_size=1,
        kv_transfer_config=_mooncake_only_config(
            "p-store-first", load_failure_policy="recompute"
        ),
    )
    worker = IluMooncakeStoreConnector(worker_cfg, KVConnectorRole.WORKER, kv_cfg)
    caches = _make_kv_caches(kv_cfg)
    worker.register_kv_caches(caches)
    try:
        req = _make_request(
            "misrouted-remote-prefill-store-first",
            tokens,
            kv_transfer_params={
                "do_remote_prefill": True,
                "do_remote_decode": False,
                "remote_engine_id": "prefill-0",
                "remote_host": "127.0.0.1",
                "remote_port": 18888,
            },
        )
        scheduler.add_request(req)
        step0 = scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        cluster.get_codes_fn = _FailPlan(112, persistent=True)
        worker.bind_connector_metadata(step0.kv_connector_metadata.metadata[0])
        worker.start_load_kv(SimpleNamespace())
        worker.connector_worker.recv_request_queue.join()
        result = worker.get_transfer_results(set())
        worker_meta = worker.build_connector_worker_meta()
        worker.clear_connector_metadata()

        outputs = scheduler.update_from_output(
            step0,
            _mr_output_with_kv(
                KVConnectorOutput(
                    finished_recving=result.finished_recving,
                    failed_recving=result.failed_recving,
                    kv_connector_worker_meta=MultiKVConnectorWorkerMetadata(
                        metadata=(worker_meta, None)
                    ),
                )
            ),
        )
        assert req.status == RequestStatus.FINISHED_ERROR
        assert req.request_id not in scheduler.requests
        [error] = outputs[req.client_index].outputs
        assert error.request_id == req.request_id
        assert error.finish_reason == req.get_finished_reason()
        assert all(
            block.ref_cnt == 0 for block in scheduler.kv_cache_manager.block_pool.blocks
        )
    finally:
        scheduler.shutdown()
        worker.shutdown()
