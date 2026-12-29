# SPDX-License-Identifier: Apache-2.0
"""Consolidated unit & mocked-store tests for IluMooncakeStoreConnector.

Covers:
  1. Config precedence, env/JSON overrides, and 16 MiB slab allocation.
  2. LookupKey protocol codec & per-engine IPC socket isolation.
  3. Deterministic topology namespace & paired DSv4.1 (`i4g32`/`i8g64`, split INT8
     indexer, SWA exclusion, forwarder skip_layers) + TP-sharded/Mamba layouts.
  4. KVConnectorFactory registration, MultiConnector + IluNixlPushConnector +
     prefix_state compatibility, and PP handshake fanout.
  5. 2P cross-Prefill DRAM offload & bit-exact restore (async & sync load),
     BlockPool pinning, KV events, stats, and reset_cache.
  6. DeepSeek-V4.1-Flash PP=8 non-uniform sharing (SWA-only stage 0 + paired
     i4g32 Ratio-2/Ratio-1 + split INT8 indexer + FP16/FP32 scales + quorum).
  7. `-200` store pressure recovery, preemption handling, and load error tracking.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import sys
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from functools import partial
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorStats,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, _project_kv_cache_groups_to_worker
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

from vllm_iluvatar.distributed.kv_transfer import apply_kv_transfer_registrations
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
    IluMooncakeStoreConnector,
    IluMooncakeStoreKVEvents,
    mla_tp_load,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
    layout as mooncake_layout,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
    worker as mooncake_worker,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.config import (
    GDS_PAGE_SIZE_BYTES,
    MOONCAKE_SLAB_SIZE_BYTES,
    IluMooncakeStoreConfig,
    build_gds_env,
    parse_byte_size,
    resolve_pool_dram_bytes,
    resolve_pool_gds_bytes,
    setup_ilu_mooncake_store,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
    STORE_GROUP_PP_OWNERS_ATTR,
    GroupStoreLayout,
    KeyMetadata,
    LBHNCStoreLayout,
    LBNHCStoreLayout,
    _resolve_dsv41_quant_format,
    compute_store_topology_namespace,
    plan_group_store_regions,
    resolve_group_pp_owners,
    resolve_store_tp_size,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.metrics import (
    MooncakeStoreConnectorStats,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.protocol import (
    MooncakeLookupResult,
    TailKeyBoundary,
    decode_lookup_response,
    encode_lookup_response,
    get_zmq_rpc_path_lookup,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.transfer_threads import (
    KVCacheStoreRecvingThread,
    KVCacheStoreSendingThread,
    _make_mooncake_group_id,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.skip_layers import (
    _SKIP_LAYERS,
    add_skip_layers,
)
from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
    PAYLOAD_PAGE_BYTES,
    CompressedKVState,
    plan_scale_layout,
)
from vllm_iluvatar.models.deepseek_v41.indexer_kv import (
    SPLIT_INDEXER_FORMAT,
    IndexerScaleState,
    plan_indexer_scales,
)
from vllm_iluvatar.v1.core.kv_cache_utils import make_get_kv_cache_configs
from vllm_iluvatar.v1.worker.prefill_state.configuration import prefix_transfer_config
from vllm_iluvatar.v1.worker.prefill_state.runtime import attach_prefix_state

# ---------------------------------------------------------------------------
# Shared Mocks & Factories
# ---------------------------------------------------------------------------


class FakeReplicateConfig:
    def __init__(self) -> None:
        self.replica_num = 1
        self.nof_replica_num = 0
        self.preferred_segment = ""
        self.prefer_alloc_in_same_node = False
        self.group_ids: list[str] = []


class SharedDRAMCluster:
    """Thread-safe in-memory simulation of Mooncake master + DRAM segment pool."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.objects: dict[str, bytes] = {}
        self.setup_calls: list[dict[str, Any]] = []
        self.fail_get_keys: set[str] = set()
        self.fail_put_code: int | None = None


class FakeMooncakeClient:
    def __init__(self, cluster: SharedDRAMCluster) -> None:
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
            return [1 if k in self.cluster.objects else 0 for k in keys]

    def batch_put_from_multi_buffers(
        self,
        keys: list[str],
        all_addrs: list[list[int]],
        all_sizes: list[list[int]],
        config: FakeReplicateConfig | None = None,
    ) -> list[int]:
        if config is not None and config.group_ids:
            assert len(config.group_ids) == len(keys)
        with self.cluster.lock:
            if self.cluster.fail_put_code is not None:
                return [self.cluster.fail_put_code] * len(keys)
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
            out: list[int] = []
            for key, addrs, sizes in zip(keys, all_addrs, all_sizes, strict=True):
                blob = self.cluster.objects.get(key)
                total = sum(sizes)
                if (
                    key in self.cluster.fail_get_keys
                    or blob is None
                    or len(blob) != total
                    or not all(
                        self._is_registered(a, s)
                        for a, s in zip(addrs, sizes, strict=True)
                    )
                ):
                    out.append(-704)  # Mooncake OBJECT_NOT_FOUND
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
    monkeypatch: pytest.MonkeyPatch, cluster: SharedDRAMCluster, tmp_path: Any
) -> list[FakeMooncakeClient]:
    clients: list[FakeMooncakeClient] = []

    def _factory() -> FakeMooncakeClient:
        c = FakeMooncakeClient(cluster)
        clients.append(c)
        return c

    mc_pkg = ModuleType("mooncake")
    mc_store = ModuleType("mooncake.store")
    mc_store.MooncakeDistributedStore = _factory  # type: ignore[attr-defined]
    mc_store.ReplicateConfig = FakeReplicateConfig  # type: ignore[attr-defined]
    mc_pkg.store = mc_store  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mooncake", mc_pkg)
    monkeypatch.setitem(sys.modules, "mooncake.store", mc_store)
    monkeypatch.setattr("vllm.envs.VLLM_RPC_BASE_PATH", str(tmp_path), raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return clients


def _make_hashes(tokens: list[int], hash_block_size: int) -> list[BlockHash]:
    hashes: list[BlockHash] = []
    acc = b""
    for start in range(
        0, len(tokens) // hash_block_size * hash_block_size, hash_block_size
    ):
        acc = hashlib.sha256(
            acc + repr(tokens[start : start + hash_block_size]).encode()
        ).digest()[:16]
        hashes.append(BlockHash(acc))
    return hashes


def _mock_req(req_id: str, tokens: list[int], hashes: list[BlockHash]) -> Any:
    return SimpleNamespace(
        request_id=req_id,
        num_tokens=len(tokens),
        prompt_token_ids=tokens,
        all_token_ids=tokens,
        block_hashes=hashes,
        num_computed_tokens=0,
    )


def _mock_blocks(group_blocks: tuple[list[int], ...]) -> Any:
    return SimpleNamespace(
        get_block_ids=lambda group_ids=None: tuple(
            group_blocks[g] for g in (group_ids or range(len(group_blocks)))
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


def _make_vllm_cfg(
    engine_id: str,
    *,
    model: str = "/models/Qwen3-8B",
    use_mla: bool = False,
    num_kv_heads: int = 2,
    block_size: int = 16,
    prefix_match_unit: int | None = None,
    rank: int = 0,
    pp_size: int = 1,
    pcp_size: int = 1,
    extra_config: dict[str, Any] | None = None,
) -> Any:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=model, use_mla=use_mla, get_total_num_kv_heads=lambda: num_kv_heads
        ),
        parallel_config=SimpleNamespace(
            rank=rank,
            local_rank=rank,
            world_size=pp_size * pcp_size,
            tensor_parallel_size=1,
            pipeline_parallel_size=pp_size,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=1,
            data_parallel_index=0,
        ),
        cache_config=SimpleNamespace(
            block_size=block_size,
            prefix_match_unit=prefix_match_unit,
            cache_dtype="auto",
            prefix_caching_hash_algo="sha256",
            enable_prefix_caching=True,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        compilation_config=SimpleNamespace(static_forward_context={}),
        speculative_config=None,
        attention_config=None,
        kv_events_config=SimpleNamespace(enable_kv_cache_events=True),
        kv_transfer_config=SimpleNamespace(
            kv_connector="IluMooncakeStoreConnector",
            kv_role="kv_both",
            engine_id=engine_id,
            is_kv_producer=True,
            kv_connector_extra_config=extra_config
            or {
                "master_server_address": "127.0.0.1:50051",
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "rdma",
                "device_name": "mlx5_2",
                "cpu_bytes_to_use": "64MiB",
            },
        ),
    )


def _build_standard_setup(
    engine_id: str,
    *,
    num_blocks: int = 16,
    block_size: int = 16,
    load_async: bool = True,
) -> tuple[Any, KVCacheConfig, dict[str, torch.Tensor]]:
    spec = FullAttentionSpec(
        block_size=block_size, num_kv_heads=2, head_size=32, dtype=torch.float16
    )
    layers = ["model.layers.0.attn", "model.layers.1.attn"]
    page = spec.page_size_bytes
    stride = len(layers) * page
    total = num_blocks * stride
    kv_cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=total,
                layers=layers,
                layer_stride=page,
                block_stride=stride,
                offset=0,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(layers, spec)],
    )
    kv_cfg.kv_cache_layout = KVCacheLayout.LBHNC
    vllm_cfg = _make_vllm_cfg(
        engine_id,
        block_size=block_size,
        extra_config={
            "master_server_address": "127.0.0.1:50051",
            "metadata_server": "http://127.0.0.1:18080/metadata",
            "protocol": "rdma",
            "device_name": "mlx5_2",
            "cpu_bytes_to_use": "64MiB",
            "load_async": load_async,
        },
    )
    backing = torch.zeros(total // 2, dtype=torch.float16)
    kv_caches = {
        layer: torch.as_strided(
            backing,
            (num_blocks, 2, block_size, 32),
            (stride // 2, block_size * 32, 32, 1),
            idx * (page // 2),
        )
        for idx, layer in enumerate(layers)
    }
    return vllm_cfg, kv_cfg, kv_caches


def _make_dsv41_specs(
    fmt_name: str = "i4g32", tokens_per_state: int = 2, idx_block_size: int = 1024
):
    fmt = _resolve_dsv41_quant_format(fmt_name)
    rows, payload_b = fmt.rows_per_page(512), fmt.payload_bytes(512)
    swa = SlidingWindowMLASpec(
        bounded_replay=True,
        block_size=64,
        sliding_window=128,
        num_kv_heads=1,
        head_size=512,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    main = MLAAttentionSpec(
        block_size=rows * tokens_per_state,
        tokens_per_state=tokens_per_state,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        state_content_bytes=payload_b,
        cache_dtype_str=fmt_name,
        storage_block_size=rows * tokens_per_state,
    )
    idx = MLAAttentionSpec(
        block_size=idx_block_size,
        tokens_per_state=tokens_per_state,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.uint8,
        state_content_bytes=128,
        cache_dtype_str=SPLIT_INDEXER_FORMAT,
    )
    return fmt, rows, payload_b, swa, main, idx


def _alloc_dsv41_paired_kv(
    kv_cfg: KVCacheConfig,
    fmt: Any,
    rows: int,
    payload_b: int,
    idx_spec: MLAAttentionSpec,
    main_layers: list[str],
    idx_layers: list[str],
    stride: int,
    *,
    seed: int | None = None,
) -> tuple[
    dict[str, torch.Tensor], dict[str, Any], CompressedKVState, IndexerScaleState
]:
    num_blocks = kv_cfg.num_blocks
    idx_page = idx_spec.page_size_bytes
    n_layers = len(main_layers)
    raw = torch.zeros(num_blocks * stride, dtype=torch.uint8)
    if seed is not None:
        raw.random_(0, 255, generator=torch.Generator().manual_seed(seed))
    fwd_ctx: dict[str, Any] = {
        n: SimpleNamespace(compressed_kv_format=fmt, kv_cache_scales=None)
        for n in main_layers
    }
    for n in idx_layers:
        fwd_ctx[n] = SimpleNamespace(kv_cache_scales=None)
    m_state = CompressedKVState(plan_scale_layout(kv_cfg, fmt), fmt, "cpu", fwd_ctx)
    i_state = IndexerScaleState(plan_indexer_scales(kv_cfg), "cpu", fwd_ctx)
    if seed is not None:
        m_state.scale_storage.uniform_(-2.0, 2.0)
        i_state.storage.uniform_(0.1, 5.0)
    kv_caches = {
        n: torch.as_strided(
            raw,
            (num_blocks, rows, payload_b),
            (stride, payload_b, 1),
            pos * PAYLOAD_PAGE_BYTES,
        )
        for pos, n in enumerate(main_layers)
    }
    for pos, n in enumerate(idx_layers):
        kv_caches[n] = torch.as_strided(
            raw,
            (num_blocks, idx_spec.num_states, 128),
            (stride, 128, 1),
            n_layers * PAYLOAD_PAGE_BYTES + pos * idx_page,
        )
    return kv_caches, fwd_ctx, m_state, i_state


# ---------------------------------------------------------------------------
# 1. Config, Protocol, Namespace & Layouts
# ---------------------------------------------------------------------------


def test_config_precedence_and_slab_allocation(tmp_path, monkeypatch) -> None:
    for key in (
        "MOONCAKE_CONFIG_PATH",
        "MOONCAKE_MASTER",
        "MOONCAKE_METADATA_SERVER",
        "MOONCAKE_PROTOCOL",
        "MOONCAKE_DEVICE_NAME",
        "MOONCAKE_GLOBAL_SEGMENT_SIZE",
        "MOONCAKE_LOCAL_BUFFER_SIZE",
        "MOONCAKE_POOL_DRAM_BYTES",
    ):
        monkeypatch.delenv(key, raising=False)

    cfg_file = tmp_path / "mooncake.json"
    cfg_file.write_text(
        json.dumps(
            {
                "metadata_server": "http://10.0.0.1:18080/metadata",
                "master_server_address": "10.0.0.1:50051",
                "protocol": "rdma",
                "device_name": "mlx5_0",
                "global_segment_size": "8GB",
                "local_buffer_size": "0",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MOONCAKE_DEVICE_NAME", "mlx5_2")
    cfg = IluMooncakeStoreConfig.load(
        {
            "config_path": str(cfg_file),
            "mooncake_config": {"global_segment_size": "16GiB"},
            "cpu_bytes_to_use": "112GB",
        }
    )
    assert cfg.master_server_address == "10.0.0.1:50051"
    assert cfg.metadata_server == "http://10.0.0.1:18080/metadata"
    assert cfg.protocol == "rdma"
    assert cfg.device_name == "mlx5_2"
    assert cfg.global_segment_size == 16 * 1024**3
    assert cfg.local_buffer_size == 0

    pool_bytes = resolve_pool_dram_bytes({"cpu_bytes_to_use": "112GB"})
    assert pool_bytes == 112 * 1024**3
    per_rank = cfg.resolve_rank_segment_size(
        participating_ranks=7, contribute_memory=True, pool_dram_bytes=pool_bytes
    )
    assert per_rank == 16 * 1024**3 and per_rank % MOONCAKE_SLAB_SIZE_BYTES == 0
    assert (
        cfg.resolve_rank_segment_size(
            participating_ranks=7, contribute_memory=False, pool_dram_bytes=pool_bytes
        )
        == 0
    )

    recorded: list[tuple[Any, ...]] = []
    setup_ilu_mooncake_store(
        SimpleNamespace(setup=lambda *a, **_k: recorded.append(a) or 0),
        cfg,
        "192.168.1.37",
        global_segment_size=per_rank,
    )
    assert recorded[0] == (
        "192.168.1.37",
        "http://10.0.0.1:18080/metadata",
        16 * 1024**3,
        0,
        "rdma",
        "mlx5_2",
        "10.0.0.1:50051",
    )
    assert parse_byte_size("512MiB") == 512 * 1024**2


def test_protocol_codec_and_ipc_socket_isolation() -> None:
    original = MooncakeLookupResult(
        hit_length=384,
        tail_key_boundaries=(
            TailKeyBoundary(group_id=0, num_tokens=384),
            TailKeyBoundary(group_id=1, num_tokens=400),
        ),
    )
    encoded_legacy = encode_lookup_response(original)
    assert len(encoded_legacy) == 4 + 2 * 8
    assert decode_lookup_response(encoded_legacy) == original

    # Extended format carrying shared_prefix_boundary (> 0) with and without tail keys.
    junction_only = MooncakeLookupResult(hit_length=0, shared_prefix_boundary=49920)
    encoded_junction = encode_lookup_response(junction_only)
    assert len(encoded_junction) == 8
    assert decode_lookup_response(encoded_junction) == junction_only

    junction_with_tails = MooncakeLookupResult(
        hit_length=49152,
        tail_key_boundaries=(TailKeyBoundary(group_id=0, num_tokens=49152),),
        shared_prefix_boundary=49920,
    )
    encoded_both = encode_lookup_response(junction_with_tails)
    assert len(encoded_both) == 16
    assert decode_lookup_response(encoded_both) == junction_with_tails

    for bad_len in (0, 3, 5, 6, 7):
        with pytest.raises(ValueError, match="Invalid Mooncake lookup response length"):
            decode_lookup_response(b"\x00" * bad_len)

    mk = lambda eid: SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_index=0),
        kv_transfer_config=SimpleNamespace(engine_id=eid, kv_connector_extra_config={}),
    )
    p1_sock = get_zmq_rpc_path_lookup(mk("prefill-node-p1"))
    assert p1_sock == get_zmq_rpc_path_lookup(mk("prefill-node-p1"))
    assert p1_sock != get_zmq_rpc_path_lookup(mk("prefill-node-p2"))
    assert len(p1_sock.removeprefix("ipc://")) < 100


def test_deterministic_topology_namespace(monkeypatch) -> None:
    spec = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=512, dtype=torch.uint8
    )
    kv_cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["model.layers.2.attn"], spec)],
    )
    kv_cfg.kv_cache_layout = "LBHNC"
    mk_cfg = lambda pp=8, tp=1: SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "2,3,3,3,3,2,3,21")
    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "i4g32")
    monkeypatch.setenv("VLLM_ILU_DS41_INDEXER_KV_LAYOUT", "split")
    monkeypatch.delenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.setenv("VLLM_ILU_DS4_INDEXER_KV_DTYPE", "int8")

    ns_p1 = compute_store_topology_namespace(mk_cfg(), kv_cfg, hash_block_size=64)
    # Existing non-Uniform objects published by the pre-fix connector.
    assert ns_p1 == "@ilu_mc_v1:d64883d0ea9ad96c"
    assert ns_p1 == compute_store_topology_namespace(
        mk_cfg(), kv_cfg, hash_block_size=64
    )

    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "i8g64")
    assert (
        compute_store_topology_namespace(mk_cfg(), kv_cfg, hash_block_size=64) != ns_p1
    )

    assert (
        resolve_store_tp_size({"enable_store_tp_lcm": True, "prefill_tp_sizes": [2, 4]})
        == 4
    )
    shared_extra = LBHNCStoreLayout.shared_namespace(store_tp_size=4, pp_size=1)
    assert compute_store_topology_namespace(
        mk_cfg(pp=1, tp=2), kv_cfg, hash_block_size=64, extra_namespace=shared_extra
    ) == compute_store_topology_namespace(
        mk_cfg(pp=1, tp=4), kv_cfg, hash_block_size=64, extra_namespace=shared_extra
    )


@pytest.mark.parametrize("fmt_name,groups", [("i4g32", 16), ("i8g64", 8)])
def test_dsv41_paired_layout_and_skip_layers(fmt_name: str, groups: int) -> None:
    fmt, rows, payload_b, swa_spec, main_spec, idx_spec = _make_dsv41_specs(fmt_name)
    assert not swa_spec.prefix_cacheable

    num_blocks = 4
    main_layers = [
        "model.layers.2.attn",
        "model.layers.5.attn",
    ]  # 2=source, 5=PP forwarder
    idx_layers = [
        "model.layers.2.attn.indexer.k_cache",
        "model.layers.5.attn.indexer.k_cache",
    ]
    idx_page = idx_spec.page_size_bytes
    stride = 2 * PAYLOAD_PAGE_BYTES + 2 * idx_page
    kv_cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_blocks * stride,
                layers=main_layers,
                layer_stride=PAYLOAD_PAGE_BYTES,
                block_stride=stride,
                offset=0,
            ),
            KVCacheTensor(
                size=num_blocks * stride,
                layers=idx_layers,
                layer_stride=idx_page,
                block_stride=stride,
                offset=2 * PAYLOAD_PAGE_BYTES,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(["model.layers.0.swa"], swa_spec),
            KVCacheGroupSpec(main_layers, main_spec),
            KVCacheGroupSpec(idx_layers, idx_spec),
        ],
    )
    assert tuple(kv_cfg.prefix_cacheable_group_ids) == (1, 2)
    kv_caches, forward_ctx, main_state, _idx_state = _alloc_dsv41_paired_kv(
        kv_cfg, fmt, rows, payload_b, idx_spec, main_layers, idx_layers, stride
    )

    saved_skip = set(_SKIP_LAYERS)
    try:
        add_skip_layers("model.layers.5.attn", "model.layers.5.attn.indexer.k_cache")
        storages: dict[int, torch.UntypedStorage] = {}
        per_group_regions, registrations = plan_group_store_regions(
            kv_cfg,
            kv_cfg.prefix_cacheable_group_ids,
            kv_caches,
            forward_context=forward_ctx,
            coalesce=True,
            honor_skip_layers=False,
            storage_by_addr=storages,
        )
        assert len(registrations) == 3
        assert set(storages) == {addr for addr, _ in registrations}
        for regions in per_group_regions:
            for region in regions:
                view = mla_tp_load.region_byte_view(
                    region, storages[region.storage_addr], num_blocks
                )
                assert view.shape == (num_blocks, region.page_bytes)
                assert (
                    view[1].data_ptr() == region.base_addr + region.block_stride_bytes
                )
        main_regions, idx_regions = per_group_regions
        assert (
            sum(r.page_bytes for r in main_regions)
            == 2 * PAYLOAD_PAGE_BYTES + 2 * rows * groups * 2
        )
        assert (
            sum(r.page_bytes for r in idx_regions)
            == 2 * idx_page + 2 * idx_spec.num_states * 4
        )

        layout = GroupStoreLayout(
            KeyMetadata("dsv41", 0, 0, 0, 1, group_id=0),
            block_size=main_spec.block_size,
            hash_block_size=64,
        )
        layout.bind_regions(main_regions)
        addrs, sizes, bids = layout.prepare_values(
            [
                (0, main_spec.block_size),
                (main_spec.block_size, 2 * main_spec.block_size),
            ],
            [1, 3],
            [0, 0],
        )
        assert (
            bids == [1, 3]
            and len(addrs) == 2
            and all(sum(s) == layout.bytes_per_block for s in sizes)
        )
    finally:
        _SKIP_LAYERS.clear()
        _SKIP_LAYERS.update(saved_skip)
        main_state.release()
        _idx_state.release()


def _run_with_pp_groups(monkeypatch, pp_size, pcp_size, run):
    """Run one Gloo PP group per PCP coordinate without initializing accelerators."""
    dist = torch.distributed
    stores = [dist.HashStore() for _ in range(pcp_size)]
    local = threading.local()
    monkeypatch.setattr(
        mooncake_layout, "get_pp_group", lambda: local.group, raising=False
    )

    def run_rank(rank):
        pp, pcp = divmod(rank, pcp_size)
        cpu_group = dist.ProcessGroupGloo(
            stores[pcp], pp, pp_size, timedelta(seconds=30)
        )
        local.group = SimpleNamespace(cpu_group=cpu_group)
        return run(rank)

    with ThreadPoolExecutor(max_workers=pp_size * pcp_size) as pool:
        return list(pool.map(run_rank, range(pp_size * pcp_size)))


@pytest.mark.parametrize("pcp_size", [1, 2])
def test_lookup_matches_each_pp_publishers_projected_namespace(
    tmp_path, monkeypatch, pcp_size
):
    _install_fake_mooncake(monkeypatch, SharedDRAMCluster(), tmp_path)
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "1,2")
    mla = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=32, dtype=torch.bfloat16
    )
    indexer = replace(mla, dtype=torch.uint8, head_size=16, tokens_per_state=4)
    stage_layers = (
        ["model.layers.0.attn"],
        ["model.layers.1.attn", "model.layers.2.attn"],
    )
    coordinates = [
        (pp, pcp) for pp in range(len(stage_layers)) for pcp in range(pcp_size)
    ]
    cfg = [
        _make_vllm_cfg(
            "glm-pp", rank=rank, pp_size=len(stage_layers), pcp_size=pcp_size
        )
        for rank in range(len(coordinates))
    ]
    for config in cfg:
        config.kv_transfer_config.kv_connector_extra_config[
            "enable_group_semantics"
        ] = True
    projections = []
    for pp, _ in coordinates:
        entries = [
            entry
            for name in stage_layers[pp]
            for entry in ((name, mla), (name + ".indexer.k_cache", indexer))
        ]
        if pp:
            entries.reverse()
        group = UniformTypeKVCacheSpecs(block_size=16, kv_cache_specs=dict(entries))
        projections.append(
            KVCacheConfig(
                num_blocks=8,
                kv_cache_tensors=[],
                kv_cache_groups=[KVCacheGroupSpec(list(group.kv_cache_specs), group)],
            )
        )
    caches = make_get_kv_cache_configs(lambda *_: projections)(
        cfg[0], [{}] * len(cfg), [1] * len(cfg)
    )
    workers = []
    try:
        workers = _run_with_pp_groups(
            monkeypatch,
            len(stage_layers),
            pcp_size,
            lambda rank: IluMooncakeStoreConnector(
                cfg[rank], KVConnectorRole.WORKER, caches[rank]
            ),
        )
        publishers = [c.connector_worker for c in workers]
        assert [(w.pp_rank, w.pcp_rank) for w in publishers] == coordinates
        chunk_hash = BlockHash(b"example")
        published = [w.token_dbs[0].key_for(chunk_hash) for w in publishers]
        namespaces = [key.split("@tp_rank")[0] for key in published]
        assert len(set(namespaces)) == 1
        assert len(set(published)) == len(coordinates)
        assert (
            len(
                {
                    _make_mooncake_group_id(w.token_dbs[0].metadata, chunk_hash.hex())
                    for w in publishers
                }
            )
            == 1
        )
        looked_up = [
            prefix + "@" + chunk_hash.hex()
            for prefix in publishers[0]._lookup_key_prefixes[0]
        ]
        assert sorted(looked_up) == sorted(published)
    finally:
        for worker in workers:
            worker.shutdown()


def test_uniform_pp_separates_incompatible_layouts(monkeypatch) -> None:
    # Stage 0 owns MLA, stage 1 owns the indexer, and stage 2 is empty
    # until a same-format MTP layer is added. Use the real worker projection.
    mla = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=32, dtype=torch.bfloat16
    )
    indexer = replace(
        mla, head_size=16, tokens_per_state=4, dtype=torch.uint8, page_size_padded=128
    )
    state = MambaSpec(
        block_size=16, shapes=((4, 8),), dtypes=(torch.float32,), page_size_padded=512
    )
    cfg = _make_vllm_cfg("glm", pp_size=3)
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "1,1,1")

    def run(rank):
        def namespace(idx=indexer, kda=state, draft=False, reverse_mapping=False):
            layers = {"mla": mla, "indexer": idx}
            if draft:
                layers["draft.mla"] = mla
            order = list(layers)
            if reverse_mapping:
                layers = dict(reversed(layers.items()))
            groups = [
                KVCacheGroupSpec(
                    order, UniformTypeKVCacheSpecs(block_size=16, kv_cache_specs=layers)
                ),
                KVCacheGroupSpec(["kda"], kda),
            ]
            owned = ({"mla": mla, "kda": kda}, {"indexer": idx}, {"draft.mla": mla})[
                rank
            ]
            projected = _project_kv_cache_groups_to_worker(groups, owned)
            cache = KVCacheConfig(
                num_blocks=8, kv_cache_tensors=[], kv_cache_groups=projected
            )
            return compute_store_topology_namespace(cfg, cache, hash_block_size=16)

        baseline = namespace()
        assert namespace(reverse_mapping=True) == baseline
        return (
            baseline,
            namespace(idx=replace(indexer, dtype=torch.int8)),
            namespace(idx=replace(indexer, tokens_per_state=8)),
            namespace(idx=replace(indexer, page_size_padded=256)),
            namespace(kda=replace(state, shapes=((8, 8),))),
            namespace(draft=True),
        )

    stage_results = _run_with_pp_groups(monkeypatch, 3, 1, run)
    assert stage_results[0] == stage_results[1] == stage_results[2]
    assert len(set(stage_results[0])) == len(stage_results[0])


def test_nonuniform_pp_owners_tp_sharding_and_mamba() -> None:
    swa_spec = SlidingWindowMLASpec(
        bounded_replay=True,
        block_size=64,
        sliding_window=128,
        num_kv_heads=1,
        head_size=512,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    main_spec = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=512, dtype=torch.uint8
    )
    worker_configs = [
        KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(s, swa_spec),
                KVCacheGroupSpec(g1, main_spec),
                KVCacheGroupSpec(g2, main_spec),
            ],
        )
        for s, g1, g2 in [
            (["l0.swa"], [], []),
            (["l2.swa"], ["l2.attn"], []),
            (["l5.swa"], ["l5.attn"], []),
            (["l8.swa"], [], ["l8.attn"]),
        ]
    ]
    vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=4, tensor_parallel_size=1
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector="MultiConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "IluNixlPushConnector", "kv_role": "kv_producer"},
                    {"kv_connector": "IluMooncakeStoreConnector", "kv_role": "kv_both"},
                ]
            },
        ),
    )
    out = make_get_kv_cache_configs(lambda *_a: worker_configs)(
        vllm_cfg, [{}] * 4, [1] * 4
    )
    for cfg in out:
        assert getattr(cfg, STORE_GROUP_PP_OWNERS_ATTR) == ((0, 1, 2, 3), (1, 2), (3,))
    assert resolve_group_pp_owners(
        vllm_cfg, out[0], out[0].prefix_cacheable_group_ids
    ) == ((1, 2), (3,))

    # Replicas within a PP stage must not introduce extra owners.
    plain_pp_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=4,
            prefill_context_parallel_size=2,
            tensor_parallel_size=2,
        ),
        kv_transfer_config=None,
    )
    replicas = [replace(cfg) for cfg in worker_configs for _ in range(2 * 2)]
    plain_out = make_get_kv_cache_configs(lambda *_a: replicas)(
        plain_pp_cfg, [{}] * len(replicas), [1] * len(replicas)
    )
    for cfg in plain_out:
        assert getattr(cfg, STORE_GROUP_PP_OWNERS_ATTR) == ((0, 1, 2, 3), (1, 2), (3,))

    meta = KeyMetadata("dense", tp_rank=1, pcp_rank=0, dcp_rank=0, pp_rank=0)
    lbhnc = LBHNCStoreLayout(
        meta, 16, 16, local_tp_size=2, store_tp_size=4, tp_rank=1, num_kv_heads=8
    )
    lbhnc.register_kv_caches(
        [torch.zeros((4, 4, 16, 64), dtype=torch.float16)], num_blocks=4
    )
    addrs, sizes, _ = lbhnc.prepare_values(
        [(0, 16), (0, 16)], [2], list(lbhnc.local_shard_ids)
    )
    assert len(addrs) == 2 and sizes == [[4096], [4096]]

    lbnhc = LBNHCStoreLayout(
        meta, 4, 4, local_tp_size=2, store_tp_size=4, tp_rank=0, num_kv_heads=8
    )
    lbnhc.register_kv_caches(
        [
            torch.zeros((4, 4, 4, 32), dtype=torch.float16)
            .permute(0, 2, 1, 3)
            .contiguous()
            .permute(0, 2, 1, 3)
        ],
        num_blocks=4,
    )
    addrs_n, sizes_n, _ = lbnhc.prepare_values([(0, 4)], [1], [0])
    assert len(addrs_n[0]) == 4 and sum(sizes_n[0]) == 4 * 2 * 32 * 2

    mamba_spec = UniformTypeKVCacheSpecs(
        block_size=16,
        kv_cache_specs={
            "m0": MambaSpec(
                shapes=((4, 8), (2, 4, 4)),
                dtypes=(torch.float32, torch.float16),
                block_size=16,
                mamba_cache_mode="align",
            )
        },
    )
    m_cfg = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["m0"], mamba_spec)],
    )
    m_regions, m_regs = plan_group_store_regions(
        m_cfg,
        [0],
        {
            "m0": [
                torch.zeros((4, 8, 4), dtype=torch.float32).transpose(1, 2),
                torch.zeros((4, 2, 4, 4), dtype=torch.float16),
            ]
        },
    )
    assert (
        len(m_regs) == 2
        and sum(r.page_bytes for r in m_regions[0]) == 4 * 8 * 4 + 2 * 4 * 4 * 2
    )
    assert BlockHash(b"\xab" * 16).hex() == "ab" * 16


# ---------------------------------------------------------------------------
# 2. Registration, MultiConnector, Prefix-State & End-to-End Connector Lifecycle
# ---------------------------------------------------------------------------


def test_factory_registration_and_multiconnector_compat() -> None:
    apply_kv_transfer_registrations()
    apply_kv_transfer_registrations()  # idempotent
    cls_ilu = KVConnectorFactory.get_connector_class_by_name(
        "IluMooncakeStoreConnector"
    )
    assert cls_ilu is IluMooncakeStoreConnector
    assert cls_ilu.requires_piecewise_for_cudagraph({}) is False
    assert (
        cls_ilu.get_required_kvcache_layout(
            SimpleNamespace(
                attention_config=None, model_config=SimpleNamespace(use_mla=False)
            )
        )
        == "LBHNC"
    )  # type: ignore[arg-type]
    assert (
        cls_ilu.get_required_kvcache_layout(
            SimpleNamespace(
                attention_config=None, model_config=SimpleNamespace(use_mla=True)
            )
        )
        is None
    )  # type: ignore[arg-type]
    assert (
        cls_ilu.get_required_kvcache_layout(
            SimpleNamespace(
                attention_config=SimpleNamespace(hisparse_config=object()),
                model_config=SimpleNamespace(use_mla=True),
            )
        )
        == "BLHNC"
    )  # type: ignore[arg-type]

    conn = object.__new__(IluMooncakeStoreConnector)
    assert conn.requires_kv_delivery is False
    conn.set_xfer_handshake_metadata({0: MagicMock()})
    conn.set_xfer_handshake_metadata_pp_aware(
        {(0, 0): MagicMock(), (7, 0): MagicMock()}
    )

    seen: dict[str, Any] = {}
    fake_nixl = SimpleNamespace(
        set_xfer_handshake_metadata_pp_aware=lambda meta: seen.setdefault("meta", meta),
        attach_prefix_state=lambda st: seen.setdefault("state", st),
    )
    multi = object.__new__(MultiConnector)
    multi._connectors = [fake_nixl, conn]
    payload = {(0, 0): object(), (7, 0): object()}
    multi.set_xfer_handshake_metadata_pp_aware(payload)  # type: ignore[arg-type]
    assert seen["meta"] is payload

    multi_vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="MultiConnector",
            engine_id="prefill-p1",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "IluNixlPushConnector",
                        "kv_role": "kv_producer",
                        "kv_connector_extra_config": {},
                    },
                    {
                        "kv_connector": "IluMooncakeStoreConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {"cpu_bytes_to_use": "64GB"},
                    },
                ]
            },
        )
    )
    resolved = prefix_transfer_config(multi_vllm_cfg)
    assert resolved is not None and resolved.kv_connector == "IluNixlPushConnector"

    sentinel = object()
    attach_prefix_state(SimpleNamespace(sub_connectors=[fake_nixl, conn]), sentinel)
    assert seen["state"] is sentinel

    s1 = MooncakeStoreConnectorStats()
    s1.record_operation("save_put", 0.005, 4, num_bytes=16384)
    multi_stats = MultiConnector.build_kv_connector_stats(
        {"IluMooncakeStoreConnector": s1.data}
    )
    assert isinstance(multi_stats, MultiKVConnectorStats)
    assert (
        multi_stats.reduce()["IluMooncakeStoreConnector"]["save_put_total_bytes"]
        == 16384
    )


@pytest.mark.parametrize("load_async", [True, False])
def test_2p_cross_prefill_dram_offload_and_restore(
    tmp_path, monkeypatch, load_async: bool
) -> None:
    cluster = SharedDRAMCluster()
    clients = _install_fake_mooncake(monkeypatch, cluster, tmp_path)

    cfg_p1, kv_p1_cfg, p1_caches = _build_standard_setup(
        "single-node-p1", load_async=load_async
    )
    cfg_p2, kv_p2_cfg, p2_caches = _build_standard_setup(
        "single-node-p2", load_async=load_async
    )
    p1_worker = IluMooncakeStoreConnector(cfg_p1, KVConnectorRole.WORKER, kv_p1_cfg)
    p1_sched = IluMooncakeStoreConnector(cfg_p1, KVConnectorRole.SCHEDULER, kv_p1_cfg)
    p2_worker = IluMooncakeStoreConnector(cfg_p2, KVConnectorRole.WORKER, kv_p2_cfg)
    p2_sched = IluMooncakeStoreConnector(cfg_p2, KVConnectorRole.SCHEDULER, kv_p2_cfg)

    try:
        pool_p1 = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
        p1_sched.bind_gpu_block_pool(pool_p1)
        p1_worker.register_kv_caches(p1_caches)
        p2_worker.register_kv_caches(p2_caches)

        tokens_p1 = list(range(100, 164))
        hashes_p1 = _make_hashes(tokens_p1, 16)
        req_p1 = _mock_req("req-p1-1", tokens_p1, hashes_p1)
        assert p1_sched.get_num_new_matched_tokens(req_p1, 0) == (0, False)
        p1_sched.update_state_after_alloc(req_p1, _mock_blocks(([1, 2, 3, 4],)), 0)

        for layer_idx, tensor in enumerate(p1_caches.values()):
            for b in (1, 2, 3, 4):
                tensor[b].fill_(float(layer_idx * 100 + b * 7 + 1.5))

        meta_p1 = p1_sched.build_connector_meta(
            _sched_output(
                new_reqs=[_new_req_data("req-p1-1", tokens_p1, ([1, 2, 3, 4],))],
                num_scheduled_tokens={"req-p1-1": 64},
            )
        )
        assert p1_sched.has_pending_push_work() is True
        assert all(pool_p1.blocks[b].ref_cnt == 1 for b in (1, 2, 3, 4))

        p1_worker.bind_connector_metadata(meta_p1)
        p1_worker.wait_for_save()
        assert p1_worker.connector_worker and p1_worker.connector_worker.kv_send_thread
        p1_worker.connector_worker.kv_send_thread.request_queue.join()
        worker_meta = p1_worker.build_connector_worker_meta()
        events = p1_worker.get_kv_connector_kv_cache_events()
        p1_worker.clear_connector_metadata()

        p1_sched.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=worker_meta, kv_cache_events=events
            )
        )
        assert not p1_sched.has_pending_push_work()
        assert all(pool_p1.blocks[b].ref_cnt == 0 for b in (1, 2, 3, 4))
        assert len(list(p1_sched.take_events())) == 4 and len(cluster.objects) == 4

        # Exact 64-token prompt clamped to 48; 80-token prompt hits all 64 prefix tokens
        assert p2_sched.get_num_new_matched_tokens(
            _mock_req("req-p2-exact", tokens_p1, hashes_p1), 0
        ) == (48, load_async)
        tokens_p2 = tokens_p1 + list(range(500, 516))
        req_p2 = _mock_req("req-p2-hit", tokens_p2, _make_hashes(tokens_p2, 16))
        assert p2_sched.get_num_new_matched_tokens(req_p2, 0) == (64, load_async)

        dst_blocks = [9, 7, 11, 5]
        p2_sched.update_state_after_alloc(
            req_p2, _mock_blocks((dst_blocks + [12],)), 64
        )
        meta_p2 = p2_sched.build_connector_meta(
            _sched_output(
                new_reqs=None
                if load_async
                else [_new_req_data("req-p2-hit", tokens_p2, (dst_blocks + [12],), 64)],
                num_scheduled_tokens=None if load_async else {"req-p2-hit": 16},
                finished_req_ids={"req-p2-exact"},
            )
        )
        p2_worker.bind_connector_metadata(meta_p2)
        p2_worker.start_load_kv(SimpleNamespace())  # type: ignore[arg-type]
        assert p2_worker.connector_worker
        p2_worker.connector_worker.recv_request_queue.join()
        xfer = p2_worker.get_transfer_results(set())
        assert (
            (xfer.finished_recving == {"req-p2-hit"})
            if load_async
            else (not xfer.finished_recving)
        )
        assert not xfer.failed_recving
        p2_worker.clear_connector_metadata()

        for lname in p1_caches:
            for src_b, dst_b in zip([1, 2, 3, 4], dst_blocks, strict=True):
                assert torch.equal(p1_caches[lname][src_b], p2_caches[lname][dst_b])

        stats = p1_worker.get_kv_connector_stats()
        assert (
            isinstance(stats, MooncakeStoreConnectorStats)
            and stats.reduce()["save_put_total_keys"] == 4
        )

        assert p1_sched.reset_cache() is True and len(cluster.objects) == 0
        assert p2_sched.get_num_new_matched_tokens(req_p2, 0) == (0, False)
    finally:
        p1_sched.shutdown()
        p2_sched.shutdown()
        p1_worker.shutdown()
        p2_worker.shutdown()
        assert all(c.closed and not c.registered for c in clients)


def test_dsv41_pp8_nonuniform_2p_paired_kv_sharing(tmp_path, monkeypatch) -> None:
    """DeepSeek-V4.1-Flash PP=8 (2,3,3,3,3,2,3,21): Stage 0 is SWA-only (0B DRAM,
    runs LookupKeyServer); Stages 1..4 own Ratio-2, Stages 5..7 own Ratio-1 (padded stride)."""
    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "2,3,3,3,3,2,3,21")
    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "i4g32")
    monkeypatch.setenv("VLLM_ILU_DS41_INDEXER_KV_LAYOUT", "split")
    monkeypatch.setenv("VLLM_ILU_DS4_INDEXER_KV_DTYPE", "int8")

    fmt, rows, payload_b, swa_spec, r2_main, r2_idx = _make_dsv41_specs(
        "i4g32", tokens_per_state=2, idx_block_size=512
    )
    _, _, _, _, r1_main, r1_idx = _make_dsv41_specs(
        "i4g32", tokens_per_state=1, idx_block_size=256
    )
    pp_size, num_blocks = 8, 6
    owners = (tuple(range(pp_size)), (1, 2, 3, 4), (1, 2, 3, 4), (5, 6, 7), (5, 6, 7))
    extra = {
        "master_server_address": "127.0.0.1:50051",
        "protocol": "rdma",
        "device_name": "mlx5_2",
        "cpu_bytes_to_use": str(7 * 16 * 1024**2),
    }

    def _build_engine(engine_id: str, fill_seed: int | None):
        workers, states, stage_data = [], [], []
        mk_cfg = lambda rank: _make_vllm_cfg(
            engine_id,
            model="/models/DeepSeek-V4.1-Flash",
            use_mla=True,
            num_kv_heads=1,
            block_size=64,
            prefix_match_unit=64,
            rank=rank,
            pp_size=pp_size,
            extra_config=extra,
        )
        sched_kv_cfg = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(["l0.swa"], swa_spec),
                KVCacheGroupSpec(["l2.attn"], r2_main),
                KVCacheGroupSpec(["l2.attn.indexer.k_cache"], r2_idx),
                KVCacheGroupSpec(["l10.attn"], r1_main),
                KVCacheGroupSpec(["l10.attn.indexer.k_cache"], r1_idx),
            ],
        )
        setattr(sched_kv_cfg, STORE_GROUP_PP_OWNERS_ATTR, owners)

        for stage in range(pp_size):
            vcfg = mk_cfg(stage)
            if stage == 0:
                w_kv_cfg = KVCacheConfig(
                    num_blocks=num_blocks,
                    kv_cache_tensors=[],
                    kv_cache_groups=[
                        KVCacheGroupSpec(["model.layers.0.swa"], swa_spec),
                        KVCacheGroupSpec([], r2_main),
                        KVCacheGroupSpec([], r2_idx),
                        KVCacheGroupSpec([], r1_main),
                        KVCacheGroupSpec([], r1_idx),
                    ],
                )
                setattr(w_kv_cfg, STORE_GROUP_PP_OWNERS_ATTR, owners)
                w = IluMooncakeStoreConnector(vcfg, KVConnectorRole.WORKER, w_kv_cfg)
                w.register_kv_caches(
                    {
                        "model.layers.0.swa": torch.zeros(
                            (num_blocks, 64, 512), dtype=torch.bfloat16
                        )
                    }
                )
                workers.append(w)
                stage_data.append(None)
                continue

            is_r2 = stage <= 4
            m_spec, i_spec = (r2_main, r2_idx) if is_r2 else (r1_main, r1_idx)
            m_name, i_name = (
                f"model.layers.{stage * 2}.attn",
                f"model.layers.{stage * 2}.attn.indexer.k_cache",
            )
            i_page = i_spec.page_size_bytes
            stride = (
                (PAYLOAD_PAGE_BYTES + i_page + PAYLOAD_PAGE_BYTES - 1)
                // PAYLOAD_PAGE_BYTES
            ) * PAYLOAD_PAGE_BYTES
            groups = [KVCacheGroupSpec([f"model.layers.{stage * 2}.swa"], swa_spec)]
            if is_r2:
                groups.extend(
                    [
                        KVCacheGroupSpec([m_name], m_spec),
                        KVCacheGroupSpec([i_name], i_spec),
                        KVCacheGroupSpec([], r1_main),
                        KVCacheGroupSpec([], r1_idx),
                    ]
                )
            else:
                groups.extend(
                    [
                        KVCacheGroupSpec([], r2_main),
                        KVCacheGroupSpec([], r2_idx),
                        KVCacheGroupSpec([m_name], m_spec),
                        KVCacheGroupSpec([i_name], i_spec),
                    ]
                )

            w_kv_cfg = KVCacheConfig(
                num_blocks=num_blocks,
                kv_cache_tensors=[
                    KVCacheTensor(
                        size=num_blocks * stride,
                        layers=[m_name],
                        layer_stride=PAYLOAD_PAGE_BYTES,
                        block_stride=stride,
                        offset=0,
                    ),
                    KVCacheTensor(
                        size=num_blocks * stride,
                        layers=[i_name],
                        layer_stride=i_page,
                        block_stride=stride,
                        offset=PAYLOAD_PAGE_BYTES,
                    ),
                ],
                kv_cache_groups=groups,
            )
            setattr(w_kv_cfg, STORE_GROUP_PP_OWNERS_ATTR, owners)
            kv_caches, fwd_ctx, m_state, i_state = _alloc_dsv41_paired_kv(
                w_kv_cfg,
                fmt,
                rows,
                payload_b,
                i_spec,
                [m_name],
                [i_name],
                stride,
                seed=(fill_seed + stage) if fill_seed is not None else None,
            )
            vcfg.compilation_config.static_forward_context = fwd_ctx
            states.extend([m_state, i_state])
            w = IluMooncakeStoreConnector(vcfg, KVConnectorRole.WORKER, w_kv_cfg)
            w.register_kv_caches(kv_caches)
            workers.append(w)
            stage_data.append(
                (
                    kv_caches[m_name],
                    kv_caches[i_name],
                    fwd_ctx[m_name].kv_cache_scales,
                    fwd_ctx[i_name].kv_cache_scales,
                )
            )

        return (
            IluMooncakeStoreConnector(
                mk_cfg(0), KVConnectorRole.SCHEDULER, sched_kv_cfg
            ),
            workers,
            stage_data,
            states,
        )

    p1_sched, p1_workers, p1_data, p1_states = _build_engine("dsv41-p1", fill_seed=42)
    p2_sched, p2_workers, p2_data, p2_states = _build_engine("dsv41-p2", fill_seed=None)

    try:
        assert cluster.setup_calls[0]["global_segment_size"] == 0
        assert all(
            c["global_segment_size"] == 16 * 1024**2
            for c in cluster.setup_calls[1:pp_size]
        )

        pool = BlockPool(
            num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=64
        )
        p1_sched.bind_gpu_block_pool(pool)

        tokens_512 = list(range(512))
        req1 = _mock_req("dsv41-req1", tokens_512, _make_hashes(tokens_512, 64))
        assert p1_sched.get_num_new_matched_tokens(req1, 0) == (0, False)
        p1_all_blocks = ([1] * 8, [2], [2], [1, 3], [1, 3])
        p1_sched.update_state_after_alloc(req1, _mock_blocks(p1_all_blocks), 0)

        meta1 = p1_sched.build_connector_meta(
            _sched_output(
                new_reqs=[_new_req_data("dsv41-req1", tokens_512, p1_all_blocks)],
                num_scheduled_tokens={"dsv41-req1": 512},
            )
        )
        agg_wm = None
        agg_ev: IluMooncakeStoreKVEvents | None = None
        for stage, w in enumerate(p1_workers):
            w.bind_connector_metadata(meta1)
            w.wait_for_save()
            assert w.connector_worker and w.connector_worker.kv_send_thread
            w.connector_worker.kv_send_thread.request_queue.join()
            wm = w.build_connector_worker_meta()
            assert wm is not None
            agg_wm = wm if agg_wm is None else agg_wm.aggregate(wm)
            ev = w.get_kv_connector_kv_cache_events()
            if stage == 0:
                assert ev is None
            else:
                assert ev is not None
                if agg_ev is None:
                    agg_ev = ev
                else:
                    agg_ev.add_events(ev.get_all_events())
                    agg_ev.increment_workers(1)
            w.clear_connector_metadata()

        p1_sched.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=agg_wm, kv_cache_events=agg_ev)
        )
        assert not p1_sched.has_pending_push_work()
        assert all(pool.blocks[b].ref_cnt == 0 for b in (1, 2, 3))
        assert (
            len(list(p1_sched.take_events())) == 6
        )  # 1 r2_main + 1 r2_idx + 2 r1_main + 2 r1_idx

        tokens_640 = tokens_512 + list(range(1000, 1128))
        req2 = _mock_req("dsv41-req2", tokens_640, _make_hashes(tokens_640, 64))
        assert p2_sched.get_num_new_matched_tokens(req2, 0) == (512, True)
        p2_sched.update_state_after_alloc(
            req2, _mock_blocks(([1] * 8, [4], [4], [5, 2], [5, 2])), 512
        )
        meta2 = p2_sched.build_connector_meta(_sched_output())

        for w in p2_workers:
            w.bind_connector_metadata(meta2)
            w.start_load_kv(SimpleNamespace())  # type: ignore[arg-type]
            assert w.connector_worker
            w.connector_worker.recv_request_queue.join()
            res = w.get_transfer_results(set())
            assert res.finished_recving == {"dsv41-req2"} and not res.failed_recving
            w.clear_connector_metadata()

        for stage in range(1, pp_size):
            m1, i1, ms1, is1 = p1_data[stage]
            m2, i2, ms2, is2 = p2_data[stage]
            for src_b, dst_b in ((2, 4),) if stage <= 4 else ((1, 5), (3, 2)):
                assert torch.equal(m2[dst_b], m1[src_b]) and torch.equal(
                    ms2[dst_b], ms1[src_b]
                )
                assert torch.equal(i2[dst_b], i1[src_b]) and torch.equal(
                    is2[dst_b], is1[src_b]
                )
    finally:
        p1_sched.shutdown()
        p2_sched.shutdown()
        for w in (*p1_workers, *p2_workers):
            w.shutdown()
        for st in (*p1_states, *p2_states):
            st.release()


@pytest.mark.parametrize(
    ("store_version", "rpc_calls", "pinned_calls", "default_calls", "loopback_calls"),
    [
        pytest.param("no-counters", 3, 5, 7, 11, id="no-counters"),
        pytest.param("rpc-only", 3, 5, 7, 11, id="rpc-getter-only"),
        pytest.param("split", 3, 0, 0, 0, id="pure-rpc"),
        pytest.param("split", 0, 5, 0, 0, id="pure-pinned"),
        pytest.param("split", 0, 0, 7, 0, id="pure-default"),
        pytest.param("split", 0, 0, 0, 11, id="pure-loopback"),
        pytest.param("split", 3, 5, 7, 11, id="mixed-with-loopback"),
        pytest.param("legacy", 3, 5, 7, 11, id="missing-default-getter"),
    ],
)
def test_gds_offload_restore_call_counts(
    tmp_path,
    monkeypatch,
    store_version,
    rpc_calls,
    pinned_calls,
    default_calls,
    loopback_calls,
):
    # The mocked Store setup should not export GDS defaults to later tests.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    _install_fake_mooncake(monkeypatch, SharedDRAMCluster(), tmp_path)
    cfg, kv_cfg, _ = _build_standard_setup("gds-restore-metrics")
    cfg.kv_transfer_config.kv_connector_extra_config.update(
        enable_gds=True, ssd_offload_path=str(tmp_path)
    )
    connector = IluMooncakeStoreConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    try:
        worker = connector.connector_worker
        assert worker is not None and worker._gds_enabled
        counts = {
            "rpc": rpc_calls,
            "pinned": pinned_calls,
            "default": default_calls,
            "loopback": loopback_calls,
        }
        if store_version != "no-counters":
            monkeypatch.setattr(
                worker.store,
                "get_offload_rpc_read_count",
                lambda: counts["rpc"],
                raising=False,
            )
        if store_version in ("legacy", "split"):
            monkeypatch.setattr(
                worker.store,
                "get_offload_local_pinned_read_count",
                lambda: counts["pinned"],
                raising=False,
            )
            monkeypatch.setattr(
                worker.store,
                "get_offload_restore_read_count",
                lambda: sum(counts.values()),
                raising=False,
            )
        if store_version == "split":
            monkeypatch.setattr(
                worker.store,
                "get_offload_local_default_read_count",
                lambda: counts["default"],
                raising=False,
            )

        rpc = "gds_offload_rpc_fallback"
        pinned = "gds_offload_local_pinned_restore"
        default = "gds_offload_local_default_restore"
        expected = {}
        if store_version != "no-counters" and rpc_calls:
            expected[rpc] = rpc_calls
        if store_version in ("legacy", "split") and pinned_calls:
            expected[pinned] = pinned_calls
        if store_version == "split" and default_calls:
            expected[default] = default_calls

        stats = connector.get_kv_connector_stats()
        if not expected:
            assert stats is None
            return

        assert stats is not None
        assert set(stats.data) == set(expected)
        reduced = stats.reduce()
        for operation, calls in expected.items():
            assert reduced[f"{operation}_total_calls"] == calls
        if rpc in expected:
            assert reduced[f"{rpc}_count"] == 1
            assert reduced[f"{rpc}_total_keys"] == rpc_calls
        assert f"{pinned}_total_keys" not in reduced
        assert f"{default}_avg_ms" not in reduced
        assert connector.get_kv_connector_stats() is None

        counts.update(
            rpc=rpc_calls + 1,
            pinned=max(0, pinned_calls - 1),
            default=default_calls + 2,
            loopback=loopback_calls + 1,
        )
        stats = connector.get_kv_connector_stats()
        assert stats is not None
        reduced = stats.reduce()
        assert reduced[f"{rpc}_total_keys"] == 1
        if store_version == "split":
            assert set(stats.data) == {rpc, default}
            assert reduced[f"{default}_total_calls"] == 2
        else:
            assert set(stats.data) == {rpc}
        assert connector.get_kv_connector_stats() is None
    finally:
        connector.shutdown()


def test_lookup_exists_latency_reduces_across_snapshots(tmp_path, monkeypatch):
    _install_fake_mooncake(monkeypatch, SharedDRAMCluster(), tmp_path)
    cfg, kv_cfg, _ = _build_standard_setup("lookup-latency-metrics")
    connector = IluMooncakeStoreConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    try:
        worker = connector.connector_worker
        assert worker is not None
        hashes = _make_hashes(list(range(32)), 16)
        clock = iter(t for ms in range(10, 0, -1) for t in (0.0, ms / 1000))
        samples = MooncakeStoreConnectorStats()
        with monkeypatch.context() as clock_patch:
            clock_patch.setattr(
                mooncake_worker, "time", SimpleNamespace(perf_counter=clock.__next__)
            )
            for i in range(10):
                assert worker.lookup(33, hashes).hit_length == 0
                if i in (3, 9):
                    stats = connector.get_kv_connector_stats()
                    assert stats is not None
                    samples.aggregate(stats)

        assert samples.reduce() == {
            "lookup_exists_count": 10,
            "lookup_exists_avg_ms": 5.5,
            "lookup_exists_p50_ms": 5.0,
            "lookup_exists_p90_ms": 9.0,
            "lookup_exists_total_ms": 55.0,
            "lookup_exists_total_keys": 20,
            "lookup_exists_total_bytes": 0,
            "lookup_exists_failed_keys": 0,
            "lookup_exists_error_count": 0,
        }
    finally:
        connector.shutdown()


@pytest.mark.parametrize("operation", ["lookup_exists", "load_get"])
def test_latency_p50_uses_nearest_rank_for_large_sample(operation):
    stats = MooncakeStoreConnectorStats()
    for duration_seconds in [0.001] * 16_385 + [0.1] * 16_385:
        stats.record_operation(operation, duration_seconds, num_keys=1)

    assert stats.reduce()[f"{operation}_p50_ms"] == 1.0


def test_gds_restore_prometheus_counts_batches_without_latency_or_keys():
    registry = CollectorRegistry()
    metrics = IluMooncakeStoreConnector.build_prom_metrics(
        _make_vllm_cfg("gds-restore-prom"),
        {
            metric: partial(metric, registry=registry)
            for metric in (Counter, Gauge, Histogram)
        },
        [],
        {0: []},
    )
    stats = MooncakeStoreConnectorStats()
    operation = "gds_offload_local_pinned_restore"
    stats.record_call_count(operation, 5)
    stats.record_call_count(operation, 2)
    assert stats.reduce() == {f"{operation}_total_calls": 7}
    metrics.observe(stats.data)

    labels = {"operation": operation, "status": "ok"}
    assert registry.get_sample_value("vllm:mooncake_store_operation_total", labels) == 7
    for metric_name in (
        "vllm:mooncake_store_operation_keys_total",
        "vllm:mooncake_store_operation_time_seconds_count",
    ):
        assert registry.get_sample_value(metric_name, labels) is None


@pytest.mark.parametrize("result", [0, -1503, -802, -1, "event"])
def test_gds_write_through_save_keeps_unsafe_source_pages_pinned(
    tmp_path, monkeypatch, result
):
    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    cfg, kv_cfg, caches = _build_standard_setup("gds-write-through")
    cfg.kv_transfer_config.kv_connector_extra_config.update(
        enable_gds=True,
        gds_write_through=True,
        ssd_offload_path=str(tmp_path),
    )
    connector = IluMooncakeStoreConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    sched = IluMooncakeStoreConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    try:
        sched.bind_gpu_block_pool(pool)
        connector.register_kv_caches(caches)
        worker = connector.connector_worker
        sender = worker.kv_send_thread
        assert worker._gds_enabled and worker.store_config.gds_write_through

        blocks = pool.get_new_blocks(2)
        ids = ([block.block_id for block in blocks],)
        tokens = list(range(32))
        req = _mock_req("aborted-save", tokens, _make_hashes(tokens, 16))
        sched.update_state_after_alloc(req, _mock_blocks(ids), 0)
        meta = sched.build_connector_meta(
            _sched_output(
                new_reqs=[_new_req_data(req.request_id, tokens, ids)],
                num_scheduled_tokens={req.request_id: len(tokens)},
            )
        )
        (save,) = meta.requests
        assert save.can_save and save.store_job_id is not None
        assert all(block.ref_cnt == 2 for block in blocks)
        # Model the upstream cancellation releasing the request's references.
        sched.request_finished_all_groups(req, ids)
        pool.free_blocks(reversed(blocks))
        assert all(block.ref_cnt == 1 for block in blocks)

        def wait_for_event():
            if result == "event":
                raise RuntimeError("injected producer event failure")

        put_calls = []

        def batch_put(keys, *args):
            put_calls.append(keys)
            return [result] * len(keys)

        worker._has_device_regions = True
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(
            torch.cuda,
            "Event",
            lambda *args, **kwargs: SimpleNamespace(
                record=lambda: None, synchronize=wait_for_event
            ),
        )
        monkeypatch.setattr(sender.store, "batch_put_from_multi_buffers", batch_put)
        connector.bind_connector_metadata(meta)
        connector.wait_for_save()
        sender.request_queue.join()
        assert len(put_calls) == (0 if result == "event" else 1)
        assert sender._saved_offset.get(req.request_id) == (
            len(tokens) if result == 0 else None
        )

        if result in (-802, -1, "event"):
            assert sender.is_live_store_job(save)
            assert not sender.take_completed_saves()
            with pytest.raises(RuntimeError, match="Mooncake KV save"):
                connector.get_finished({req.request_id})
            with pytest.raises(RuntimeError, match="Mooncake KV save"):
                connector.wait_for_save()
            with pytest.raises(RuntimeError, match="Mooncake KV save"):
                connector.build_connector_worker_meta()
            assert sched.has_pending_push_work()
            assert all(block.ref_cnt == 1 for block in blocks)
        else:
            worker_meta = connector.build_connector_worker_meta()
            assert worker_meta.completed_saves == {save.store_job_id: 1}
            sched.update_connector_output(
                KVConnectorOutput(kv_connector_worker_meta=worker_meta)
            )
            assert not sched.has_pending_push_work()
            assert all(block.ref_cnt == 0 for block in blocks)
    finally:
        connector.shutdown()
        sched.shutdown()


@pytest.mark.parametrize("result", [0, -1503, -802, -1, "event"])
def test_gds_write_through_direct_shutdown_protects_unsafe_source_pages(
    tmp_path, monkeypatch, result
):
    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    retained: list[Any] = []
    monkeypatch.setattr(mooncake_worker, "_RETAINED_UNSAFE_STORES", retained)
    cfg, kv_cfg, caches = _build_standard_setup("gds-write-through-shutdown")
    cfg.kv_transfer_config.kv_connector_extra_config.update(
        enable_gds=True,
        gds_write_through=True,
        ssd_offload_path=str(tmp_path),
    )
    connector = IluMooncakeStoreConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    sched = IluMooncakeStoreConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    try:
        sched.bind_gpu_block_pool(pool)
        connector.register_kv_caches(caches)
        worker = connector.connector_worker
        sender = worker.kv_send_thread
        store = worker.store
        registered_addrs = list(worker._registered_buffer_addrs)
        assert registered_addrs

        unregistered: list[int] = []
        close_calls = 0
        orig_unregister = store.unregister_buffer
        orig_close = store.close

        def spy_unregister(addr: int) -> int:
            unregistered.append(addr)
            return orig_unregister(addr)

        def spy_close() -> int:
            nonlocal close_calls
            close_calls += 1
            return orig_close()

        monkeypatch.setattr(store, "unregister_buffer", spy_unregister)
        monkeypatch.setattr(store, "close", spy_close)

        blocks = pool.get_new_blocks(2)
        ids = ([block.block_id for block in blocks],)
        tokens = list(range(32))
        req = _mock_req("shutdown-save", tokens, _make_hashes(tokens, 16))
        sched.update_state_after_alloc(req, _mock_blocks(ids), 0)
        meta = sched.build_connector_meta(
            _sched_output(
                new_reqs=[_new_req_data(req.request_id, tokens, ids)],
                num_scheduled_tokens={req.request_id: len(tokens)},
            )
        )

        def wait_for_event():
            if result == "event":
                raise RuntimeError("injected producer event failure")

        worker._has_device_regions = True
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(
            torch.cuda,
            "Event",
            lambda *args, **kwargs: SimpleNamespace(
                record=lambda: None, synchronize=wait_for_event
            ),
        )
        monkeypatch.setattr(
            sender.store,
            "batch_put_from_multi_buffers",
            lambda keys, *args: [result] * len(keys),
        )
        connector.bind_connector_metadata(meta)
        connector.wait_for_save()
        sender.request_queue.join()

        # Shut down directly before any subsequent model step checks save health.
        connector.shutdown()
        if result in (-802, -1, "event"):
            assert unregistered == []
            assert close_calls == 0
            assert worker._registered_buffer_addrs == registered_addrs
            assert worker._retained_unsafe_store is store
            assert retained == [store]
        else:
            assert unregistered == list(reversed(registered_addrs))
            assert close_calls == 1
            assert worker._registered_buffer_addrs == []
            assert retained == []
    finally:
        connector.shutdown()
        sched.shutdown()


@pytest.mark.parametrize(
    ("exact_bytes", "first_rc", "expected_ok", "expected_errors"),
    [
        # Ordinary single-group / MLA-fallback read: positive short or oversize
        # read must fail and report current plus unloaded tail blocks.
        (False, 4, False, [10, 11]),
        (False, 12, False, [10, 11]),
        # Legacy binding compatibility: 0 stays accepted when exact_bytes=False.
        (False, 0, True, []),
        # Strict mode rejects both legacy 0 and positive short reads.
        (True, 0, False, [10, 11]),
        (True, 4, False, [10, 11]),
        # Exact byte count succeeds in both modes.
        (False, 8, True, []),
        (True, 8, True, []),
    ],
)
def test_read_keys_rejects_positive_short_read_and_keeps_legacy_zero_compat(
    exact_bytes: bool,
    first_rc: int,
    expected_ok: bool,
    expected_errors: list[int],
) -> None:
    batch_returns = [[first_rc], [8]]
    seen_keys: list[list[str]] = []

    class _DummyStore:
        def batch_get_into_multi_buffers(
            self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]
        ) -> list[int]:
            seen_keys.append(list(keys))
            return batch_returns[len(seen_keys) - 1]

    recv = object.__new__(mooncake_worker.KVCacheStoreRecvingThread)
    recv.store = _DummyStore()
    recv.tp_rank = 0
    recv.prefer_alloc_in_same_node = False
    recv._accepts_prefer_same_node = False
    recv.disk_offload_buffer_budget_bytes = 0
    recv.usable_disk_offload_buffer_budget_bytes = None
    recv.max_load_batch_keys = 1
    recv.max_load_batch_bytes = 0
    recv.max_load_retries = 0
    recv._record_operation = lambda *args, **kwargs: None

    reported: list[int] = []
    ok = recv._read_keys(
        "req-short-read",
        ["k0", "k1"],
        [[100], [200]],
        [[8], [8]],
        [10, 11],
        reported.extend,
        exact_bytes=exact_bytes,
    )
    assert ok is expected_ok
    assert reported == expected_errors
    assert seen_keys == ([["k0"], ["k1"]] if expected_ok else [["k0"]])


def test_pressure_recovery_preemption_and_load_errors(tmp_path, monkeypatch) -> None:
    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    vllm_cfg, kv_cfg, caches = _build_standard_setup("err-engine")
    worker = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    sched = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)

    try:
        worker.register_kv_caches(caches)
        tokens = list(range(32))
        sched.update_state_after_alloc(
            _mock_req("req-pressure", tokens, _make_hashes(tokens, 16)),
            _mock_blocks(([1, 2],)),
            0,
        )

        cluster.fail_put_code = -200
        meta_save = sched.build_connector_meta(
            _sched_output(
                new_reqs=[_new_req_data("req-pressure", tokens, ([1, 2],))],
                num_scheduled_tokens={"req-pressure": 32},
            )
        )
        worker.bind_connector_metadata(meta_save)
        worker.wait_for_save()
        assert worker.connector_worker and worker.connector_worker.kv_send_thread
        worker.connector_worker.kv_send_thread.request_queue.join()
        assert worker.connector_worker.kv_send_thread._store_pressure_active is True
        worker.clear_connector_metadata()

        cluster.fail_put_code = None
        tokens2 = list(range(48))
        hashes2 = _make_hashes(tokens2, 16)
        sched.update_state_after_alloc(
            _mock_req("req-ok", tokens2, hashes2), _mock_blocks(([3, 4, 5],)), 0
        )
        meta_save2 = sched.build_connector_meta(
            _sched_output(
                new_reqs=[_new_req_data("req-ok", tokens2, ([3, 4, 5],))],
                num_scheduled_tokens={"req-ok": 48},
                preempted_req_ids={"req-pressure"},
            )
        )
        worker.bind_connector_metadata(meta_save2)
        worker.handle_preemptions(meta_save2)
        worker.wait_for_save()
        worker.connector_worker.kv_send_thread.request_queue.join()
        assert worker.connector_worker.kv_send_thread._store_pressure_active is False
        worker.clear_connector_metadata()

        cluster.fail_get_keys.add(next(iter(cluster.objects)))
        req_load = _mock_req("req-load-err", tokens2, hashes2)
        assert sched.get_num_new_matched_tokens(req_load, 0)[0] == 32
        sched.update_state_after_alloc(req_load, _mock_blocks(([6, 7],)), 32)
        worker.bind_connector_metadata(sched.build_connector_meta(_sched_output()))
        worker.start_load_kv(SimpleNamespace())  # type: ignore[arg-type]
        worker.connector_worker.recv_request_queue.join()
        # Drain finished_recving and invalid_block_ids while metadata is still
        # bound (matches worker execute_model / dummy harvest order). After
        # clear_connector_metadata, get_block_ids_with_load_errors holds.
        res = worker.get_transfer_results(set())
        invalid_blocks = worker.get_block_ids_with_load_errors()
        worker.clear_connector_metadata()

        assert res.finished_recving == {"req-load-err"}
        assert invalid_blocks & {6, 7}

        stats = worker.get_kv_connector_stats()
        assert stats is not None and not stats.is_empty()
        reduced = stats.reduce()
        assert (
            reduced["save_put_count"],
            reduced["save_put_failed_keys"],
            reduced["load_get_failed_keys"],
        ) == (2, 2, 1)
    finally:
        sched.shutdown()
        worker.shutdown()


def test_multi_connector_kv_events_zmq_and_pd_discovery(tmp_path, monkeypatch) -> None:
    """Verify MultiConnector + KVOutputAggregator + ZmqEventPublisher (tcp://0.0.0.0:0)
    end-to-end event forwarding, multi-step PP quorum, and PD node_info discovery."""
    import msgspec
    import zmq
    from vllm.config.kv_events import KVEventsConfig
    from vllm.distributed.kv_events import (
        BlockStored,
        EventPublisherFactory,
        KVEventBatch,
    )
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiKVConnectorWorkerMetadata,
    )

    from vllm_iluvatar.distributed.kv_transfer import configure_kv_transfer
    from vllm_iluvatar.distributed.kv_transfer.multi_connector_kv_events import (
        _LAST_BOUND_BY_DP_RANK,
        MultiKVConnectorEvents,
        build_mooncake_node_info,
    )
    from vllm_iluvatar.ilu_patch.general_patches.kv_transfer.patch_multi_connector_kv_events import (
        register as register_multi_kv_events_patch,
    )
    from vllm_iluvatar.models.deepseek_v41 import prefill_supply

    register_multi_kv_events_patch()

    # 1. Auto-enable KVEventsConfig on Prefill MultiConnector producer (not pure consumer)
    prod_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="MultiConnector",
            kv_role="kv_producer",
            is_kv_producer=True,
            is_kv_consumer=False,
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "IluNixlPushConnector",
                        "kv_role": "kv_producer",
                        "kv_connector_extra_config": {},
                    },
                    {
                        "kv_connector": "IluMooncakeStoreConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {
                            "master_server_address": "10.100.0.131:50051",
                            "local_hostname": "10.100.0.131",
                            "prefer_alloc_in_same_node": True,
                            "cpu_bytes_to_use": "64GB",
                        },
                    },
                ]
            },
        ),
        kv_events_config=KVEventsConfig(),
        parallel_config=SimpleNamespace(data_parallel_index=0),
    )
    configure_kv_transfer(prod_cfg)
    assert prod_cfg.kv_events_config.enable_kv_cache_events is True
    assert prod_cfg.kv_events_config.publisher == "zmq"
    assert prod_cfg.kv_events_config.endpoint == "tcp://0.0.0.0:0"

    cons_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            is_kv_producer=False,
            is_kv_consumer=True,
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "IluNixlPushConnector", "kv_role": "kv_consumer"},
                    {
                        "kv_connector": "IluMooncakeStoreConnector",
                        "kv_role": "kv_consumer",
                    },
                ]
            },
        ),
        kv_events_config=KVEventsConfig(),
    )
    configure_kv_transfer(cons_cfg)
    assert cons_cfg.kv_events_config.enable_kv_cache_events is False

    # 2. Ephemeral ZmqEventPublisher (tcp://0.0.0.0:0) + PD node_info resolution
    saved_bound_dp0 = _LAST_BOUND_BY_DP_RANK.get(0)
    pub = EventPublisherFactory.create(prod_cfg.kv_events_config, data_parallel_rank=0)
    sub = zmq.Context.instance().socket(zmq.SUB)
    try:
        node_info = build_mooncake_node_info(prod_cfg, "127.0.0.1:5170")
        assert node_info["kv_offload_shared"] == "cluster"
        assert node_info["shared_kv_pool_host"] == "10.100.0.131"
        assert node_info["shared_kv_pool_prefer_same_node"] is True
        assert (
            node_info["shared_kv_pool_metrics_url"]
            == "http://10.100.0.131:9003/metrics"
        )
        assert node_info["kv_events_endpoint"].startswith("tcp://127.0.0.1:")
        bound_port = int(node_info["kv_events_endpoint"].rsplit(":", 1)[1])
        assert bound_port > 0

        # 2b. Child temp_config produced by MultiConnector._get_connector_classes_and_configs
        # replaces kv_transfer_config with only IluNixlPushConnector; verify sibling Mooncake
        # topology metadata is still preserved for PD proxy registration.
        from vllm.config.kv_transfer import KVTransferConfig

        multi_parent_cfg = SimpleNamespace(
            kv_transfer_config=KVTransferConfig(
                kv_connector="MultiConnector",
                kv_role="kv_producer",
                engine_id="mc-multi-test",
                kv_connector_extra_config=prod_cfg.kv_transfer_config.kv_connector_extra_config,
            ),
            kv_events_config=prod_cfg.kv_events_config,
        )
        child_entries = MultiConnector._get_connector_classes_and_configs(
            multi_parent_cfg
        )
        assert len(child_entries) == 2
        nixl_child_cfg = child_entries[0][1]
        assert nixl_child_cfg.kv_transfer_config.kv_connector == "IluNixlPushConnector"
        child_node_info = build_mooncake_node_info(nixl_child_cfg, "127.0.0.1:5170")
        assert child_node_info["kv_offload_shared"] == "cluster"
        assert child_node_info["shared_kv_pool_host"] == "10.100.0.131"
        assert child_node_info["shared_kv_pool_prefer_same_node"] is True
        assert (
            child_node_info["shared_kv_pool_metrics_url"]
            == "http://10.100.0.131:9003/metrics"
        )
        assert child_node_info["kv_events_endpoint"] == node_info["kv_events_endpoint"]

        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.setsockopt(zmq.RCVTIMEO, 2000)
        sub.connect(node_info["kv_events_endpoint"])
        # Allow ZMQ SUB slow-joiner subscription handshake
        import time

        time.sleep(0.05)

        # 3. MultiConnector worker -> KVOutputAggregator -> MultiConnector scheduler -> ZMQ
        cluster = SharedDRAMCluster()
        _install_fake_mooncake(monkeypatch, cluster, tmp_path)
        vllm_cfg, kv_cfg, caches = _build_standard_setup("multi-ev-p1")
        mc_worker = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
        mc_sched = IluMooncakeStoreConnector(
            vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg
        )
        fake_nixl_worker = SimpleNamespace(
            get_kv_connector_kv_cache_events=lambda: None,
            build_connector_worker_meta=lambda: None,
        )
        fake_nixl_sched = SimpleNamespace(
            update_connector_output=lambda out: None,
            take_events=lambda: (),
        )
        multi_worker = object.__new__(MultiConnector)
        multi_worker._connectors = [fake_nixl_worker, mc_worker]
        multi_sched = object.__new__(MultiConnector)
        multi_sched._connectors = [fake_nixl_sched, mc_sched]

        try:
            mc_worker.register_kv_caches(caches)
            tokens = list(range(32))
            hashes = _make_hashes(tokens, 16)
            mc_sched.update_state_after_alloc(
                _mock_req("req-mc-ev", tokens, hashes), _mock_blocks(([1, 2],)), 0
            )
            meta = mc_sched.build_connector_meta(
                _sched_output(
                    new_reqs=[_new_req_data("req-mc-ev", tokens, ([1, 2],))],
                    num_scheduled_tokens={"req-mc-ev": 32},
                )
            )
            mc_worker.bind_connector_metadata(meta)
            mc_worker.wait_for_save()
            assert (
                mc_worker.connector_worker and mc_worker.connector_worker.kv_send_thread
            )
            mc_worker.connector_worker.kv_send_thread.request_queue.join()

            w_events = multi_worker.get_kv_connector_kv_cache_events()
            assert isinstance(w_events, MultiKVConnectorEvents)
            w_meta = MultiKVConnectorWorkerMetadata(
                metadata=(None, mc_worker.build_connector_worker_meta())
            )
            mc_worker.clear_connector_metadata()

            out0 = SimpleNamespace(
                kv_connector_output=KVConnectorOutput(
                    kv_cache_events=w_events,
                    kv_connector_worker_meta=w_meta,
                )
            )
            agg = KVOutputAggregator(expected_finished_count=1)
            merged = agg.aggregate([out0], output_rank=0)
            multi_sched.update_connector_output(merged.kv_connector_output)
            emitted = list(multi_sched.take_events())
            assert len(emitted) == 2
            assert all(
                isinstance(ev, BlockStored) and ev.medium == "cpu" for ev in emitted
            )

            pub.publish(KVEventBatch(ts=time.time(), events=emitted))
            topic_b, seq_b, payload_b = sub.recv_multipart()
            assert topic_b == b""
            assert int.from_bytes(seq_b, "big") == 0
            decoded = msgspec.msgpack.decode(payload_b)
            assert len(decoded[1]) == 2
            assert decoded[1][0]["type"] == "BlockStored"
            assert decoded[1][0]["medium"] == "cpu"
        finally:
            mc_sched.shutdown()
            mc_worker.shutdown()
    finally:
        sub.close(linger=0)
        pub.shutdown()
        if saved_bound_dp0 is None:
            _LAST_BOUND_BY_DP_RANK.pop(0, None)
        else:
            _LAST_BOUND_BY_DP_RANK[0] = saved_bound_dp0

    # 4. Multi-step PP=4 quorum in IluMooncakeStoreKVEvents (2 stages in step 1 + 2 in step 2)
    sample_ev = BlockStored(
        block_hashes=[b"\x01" * 16],
        parent_block_hash=None,
        token_ids=[1, 2],
        block_size=16,
        lora_id=None,
        medium="cpu",
        lora_name=None,
        group_idx=0,
    )
    step1 = IluMooncakeStoreKVEvents(
        num_workers=4, world_size=4, group_storing_workers=(3,)
    )
    step1.add_events([sample_ev, sample_ev])
    step1 = step1.aggregate()
    assert step1.pop_common_events() == []
    step2 = IluMooncakeStoreKVEvents(
        num_workers=4, world_size=4, group_storing_workers=(3,)
    )
    step2.add_events([sample_ev])
    step2 = step2.aggregate()
    step1.add_events(step2.get_all_events())
    assert step1.pop_common_events() == [sample_ev]

    # 4b. Ephemeral port 0 stays 0 when offset for dp_rank > 0
    from vllm.distributed.kv_events import ZmqEventPublisher

    assert (
        ZmqEventPublisher.offset_endpoint_port("tcp://0.0.0.0:0", 2)
        == "tcp://0.0.0.0:0"
    )

    # 4c. MultiKVConnectorEvents.add_events adopts child_template when target slot is None
    empty_multi = MultiKVConnectorEvents(children=[None, None], num_workers=1)
    src_child = IluMooncakeStoreKVEvents(
        num_workers=1, world_size=1, group_storing_workers=(1,)
    )
    src_child.add_events([sample_ev])
    src_multi = MultiKVConnectorEvents(children=[None, src_child], num_workers=1)
    empty_multi.add_events(src_multi.get_all_events())
    adopted = empty_multi.child_events(1)
    assert isinstance(adopted, IluMooncakeStoreKVEvents)
    assert adopted.pop_common_events() == [sample_ev]

    # 5. prefill_supply read-only probe stays active when enable_kv_cache_events=True
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "2,3,3,3,3,2,3,21")
    emit_calls: list[Any] = []
    long_req = SimpleNamespace(
        request_id="long",
        num_tokens_with_spec=4096,
        num_output_placeholders=0,
        num_computed_tokens=0,
    )
    short_hashes = [b"\xaa" * 16, b"\xbb" * 16]
    short_req = SimpleNamespace(
        request_id="short-cached",
        status=SimpleNamespace(name="WAITING"),
        has_encoder_inputs=False,
        num_computed_tokens=0,
        num_tokens=128,
        num_tokens_with_spec=128,
        num_output_placeholders=0,
        num_prompt_tokens=128,
        block_hashes=short_hashes,
    )

    class _FakeQueue:
        def __init__(self, items):
            self._items = list(items)

        def __iter__(self):
            return iter(self._items)

        def peek_request(self):
            return self._items[0]

        def remove_request(self, r):
            self._items.remove(r)

        def prepend_request(self, r):
            self._items.insert(0, r)

    fake_sched = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="deepseek_v41")
            ),
            kv_transfer_config=SimpleNamespace(
                is_kv_producer=True, is_kv_consumer=False
            ),
        ),
        policy=SimpleNamespace(name="FCFS"),
        _pause_state=SimpleNamespace(name="UNPAUSED"),
        lora_config=None,
        hash_block_size=64,
        prefix_replay_tokens=0,
        running=[long_req],
        waiting=_FakeQueue([short_req]),
        finished_recving_kv_req_ids=set(),
        kv_cache_manager=SimpleNamespace(
            enable_kv_cache_events=True,
            prefix_cache_lookup_enabled=lambda req: True,
            coordinator=SimpleNamespace(
                find_longest_cache_hit=lambda bh, max_len: (([],), 64, 0)
            ),
            get_computed_blocks=lambda req: (emit_calls.append(req) or (([],), 64, 0)),
        ),
    )
    prefill_supply.state(fake_sched).seen[short_hashes[0]] = None
    bplan = prefill_supply.plan(fake_sched, budget=64)
    assert bplan is not None
    assert "short-cached" in bplan.short_ids
    assert emit_calls == []


def test_glm53_flash_kpool_mamba_hybrid_support() -> None:
    """Verify GLM 5.3 Flash (MLA + kpool indexer + KpoolTailSpec + KDA MambaSpec)."""
    from vllm.v1.kv_cache_interface import KpoolTailSpec

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.coordinator import (
        MooncakeStoreCoordinator,
    )

    num_blocks = 4
    mla_spec = MLAAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    kpool_spec_fp8 = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.uint8,
        tokens_per_state=4,
    )
    kpool_spec_bf16 = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    tail_spec = KpoolTailSpec(
        block_size=8,
        num_kv_heads=2,
        head_size=128,
        head_size_v=0,
        dtype=torch.bfloat16,
        sliding_window=8,
    )
    kda_spec = MambaSpec(
        shapes=((8, 3), (8, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=256,
        mamba_cache_mode="align",
    )

    groups_fp8 = [
        KVCacheGroupSpec(["layer.0.attn"], mla_spec),
        KVCacheGroupSpec(["layer.0.indexer"], kpool_spec_fp8),
        KVCacheGroupSpec(["layer.0.tail"], tail_spec),
        KVCacheGroupSpec(["layer.1.kda"], kda_spec),
    ]
    kv_cfg_fp8 = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups_fp8,
    )
    assert kv_cfg_fp8.prefix_cacheable_group_ids == (0, 1, 3)

    # 1. Validation passes with mamba_cache_mode="align" and rejects "none"
    vcfg = _make_vllm_cfg("glm53-test", block_size=256, use_mla=True)
    IluMooncakeStoreConnector._validate_kv_cache_config(vcfg, kv_cfg_fp8)

    bad_kda = MambaSpec(
        shapes=((8, 3), (8, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=256,
        mamba_cache_mode="none",
    )
    bad_cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer.1.kda"], bad_kda)],
    )
    with pytest.raises(ValueError, match="--mamba-cache-mode align"):
        IluMooncakeStoreConnector._validate_kv_cache_config(vcfg, bad_cfg)

    # 2. plan_group_store_regions covers MLA + kpool indexer + both KDA state tensors
    caches = {
        "layer.0.attn": torch.zeros((num_blocks, 256, 576), dtype=torch.bfloat16),
        "layer.0.indexer": torch.zeros((num_blocks, 64, 128), dtype=torch.uint8),
        "layer.0.tail": torch.zeros((1, 8, 2, 128), dtype=torch.bfloat16),
        "layer.1.kda": (
            torch.zeros((num_blocks, 8, 3), dtype=torch.bfloat16),
            torch.zeros((num_blocks, 8, 128, 128), dtype=torch.float32),
        ),
    }
    regions, regs = plan_group_store_regions(
        kv_cfg_fp8, kv_cfg_fp8.prefix_cacheable_group_ids, caches
    )
    assert len(regions) == 3
    assert len(regions[0]) == 1 and regions[0][0].page_bytes == 256 * 576 * 2
    assert len(regions[1]) == 1 and regions[1][0].page_bytes == 64 * 128
    assert len(regions[2]) == 2  # conv + ssm state
    assert len(regs) == 4  # tail buffer excluded

    # 3. Coordinator enforces tokens_per_state alignment even under Mamba partial hits
    coord = MooncakeStoreCoordinator(
        list(kv_cfg_fp8.prefix_cacheable_groups),
        scheduler_block_size=256,
        hash_block_size=2,
    )
    assert coord.enable_partial_hash_hits is True
    assert coord.hit_alignment == 4  # lcm(hash_block_size=2, tokens_per_state=4)
    assert coord.align_lookup_length(10) == 8

    # 4. Topology namespace distinguishes indexer kv dtype (fp8 vs bf16)
    kv_cfg_bf16 = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["layer.0.attn"], mla_spec),
            KVCacheGroupSpec(["layer.0.indexer"], kpool_spec_bf16),
            KVCacheGroupSpec(["layer.0.tail"], tail_spec),
            KVCacheGroupSpec(["layer.1.kda"], kda_spec),
        ],
    )
    ns_fp8 = compute_store_topology_namespace(vcfg, kv_cfg_fp8, hash_block_size=64)
    ns_bf16 = compute_store_topology_namespace(vcfg, kv_cfg_bf16, hash_block_size=64)
    assert ns_fp8 != ns_bf16


def test_mooncake_node_info_offload_shared_and_metrics_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_iluvatar.distributed.kv_transfer.multi_connector_kv_events import (
        _resolve_mooncake_metrics_url,
        build_mooncake_node_info,
    )

    # 1. Wildcard master_addr rewrites to server_host instead of 0.0.0.0.
    assert (
        _resolve_mooncake_metrics_url("0.0.0.0:50051", None, server_host="10.100.0.131")
        == "http://10.100.0.131:9003/metrics"
    )
    assert (
        _resolve_mooncake_metrics_url("0.0.0.0:50051", None, server_host="0.0.0.0")
        is None
    )

    # 2. Non-Mooncake node-shared pool forwards VLLM_ILU_KV_POOL_METRICS_URL.
    monkeypatch.setenv("VLLM_ILU_KV_OFFLOAD_SHARED", "node")
    monkeypatch.setenv(
        "VLLM_ILU_KV_POOL_METRICS_URL", "http://10.100.0.141:9005/metrics"
    )
    non_mc_cfg = SimpleNamespace(kv_transfer_config=None, kv_events_config=None)
    info = build_mooncake_node_info(non_mc_cfg, "10.100.0.141:5170")
    assert info["kv_offload_shared"] == "node"
    assert info["shared_kv_pool_host"] == "10.100.0.141"
    assert info["shared_kv_pool_metrics_url"] == "http://10.100.0.141:9005/metrics"

    # 3. Unrecognized kv_offload_shared falls back safely to default ("worker").
    monkeypatch.setenv("VLLM_ILU_KV_OFFLOAD_SHARED", "invalid_scope")
    info_bad = build_mooncake_node_info(non_mc_cfg, "10.100.0.141:5170")
    assert info_bad["kv_offload_shared"] == "worker"
    assert "shared_kv_pool_host" not in info_bad
    assert "shared_kv_pool_metrics_url" not in info_bad


def test_push_connector_proxy_node_info_includes_mooncake_and_kv_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common import (
        update_kv_offload_node_info,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.proxy_registration import (
        ProxyRegistrationMixin,
    )
    from vllm_iluvatar.distributed.kv_transfer.multi_connector_kv_events import (
        _LAST_BOUND_BY_DP_RANK,
        _PARENT_KV_TRANSFER_CONFIG_ATTR,
    )

    parent_kv_cfg = SimpleNamespace(
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        is_kv_producer=True,
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "IluNixlPushConnector",
                    "kv_role": "kv_producer",
                    "kv_connector_extra_config": {},
                },
                {
                    "kv_connector": "IluMooncakeStoreConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "local_hostname": "172.24.3.8",
                        "master_server_address": "172.24.3.8:50051",
                    },
                },
            ]
        },
    )
    child_kv_cfg = SimpleNamespace(
        kv_connector="IluNixlPushConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={},
    )
    kv_events_cfg = SimpleNamespace(
        enable_kv_cache_events=True,
        publisher="zmq",
        endpoint="tcp://0.0.0.0:0",
        replay_endpoint=None,
        topic="kv-events",
    )
    vllm_cfg = SimpleNamespace(
        kv_transfer_config=child_kv_cfg,
        kv_events_config=kv_events_cfg,
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=8,
            tensor_parallel_size=1,
            data_parallel_index=0,
        ),
        model_config=None,
    )
    setattr(vllm_cfg, _PARENT_KV_TRANSFER_CONFIG_ATTR, parent_kv_cfg)

    monkeypatch.setitem(
        _LAST_BOUND_BY_DP_RANK,
        0,
        ("tcp://0.0.0.0:43210", None, "kv-events"),
    )

    class _DummyPushScheduler(ProxyRegistrationMixin):
        def __init__(self) -> None:
            self.vllm_config = vllm_cfg
            self._proxy_server_addr = "172.24.3.8:5170"
            self.side_channel_host = "172.24.3.8"
            self.side_channel_port = 6600
            self.engine_id = "push-engine-0"
            self.registered_block_size = 64

    info = _DummyPushScheduler()._proxy_node_info()
    assert info["server_addr"] == "172.24.3.8:5170"
    assert info["kv_offload_shared"] == "cluster"
    assert info["shared_kv_pool_host"] == "172.24.3.8"
    assert info["shared_kv_pool_metrics_url"] == "http://172.24.3.8:9003/metrics"
    assert info["kv_events_endpoint"] == "tcp://172.24.3.8:43210"
    assert info["kv_events_topic"] == "kv-events"

    # Direct helper call also updates arbitrary node_info dicts in place.
    raw = {"server_addr": "172.24.3.8:5172"}
    out = update_kv_offload_node_info(raw, vllm_cfg)
    assert out is raw
    assert out["kv_offload_shared"] == "cluster"
    assert out["kv_events_endpoint"] == "tcp://172.24.3.8:43210"

    # Without Mooncake offload (or with server_addr=None), stays on default "worker".
    no_offload_cfg = SimpleNamespace(
        kv_transfer_config=child_kv_cfg,
        kv_events_config=None,
        parallel_config=vllm_cfg.parallel_config,
        model_config=None,
    )
    no_offload_info = update_kv_offload_node_info({"server_addr": None}, no_offload_cfg)
    assert no_offload_info["kv_offload_shared"] == "worker"
    assert "shared_kv_pool_host" not in no_offload_info
    assert "shared_kv_pool_metrics_url" not in no_offload_info
    assert "kv_events_endpoint" not in no_offload_info


# ---------------------------------------------------------------------------
# PR #352 Regression Tests ([B1]-[B8])
# ---------------------------------------------------------------------------


def test_b1_multibatch_load_failure_and_early_collect_exception(
    monkeypatch, tmp_path
) -> None:
    """[B1] Multi-batch disk offload load failure marks remaining unloaded batches
    invalid, and early _collect_load_keys exception falls back to req_meta.block_ids."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
        LoadSpec,
        ReqMeta,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.transfer_threads import (
        _estimate_disk_offload_staging_bytes,
    )

    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    vllm_cfg, kv_cfg, caches = _build_standard_setup("b1-worker")
    worker_conn = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    try:
        worker_conn.register_kv_caches(caches)
        cw = worker_conn.connector_worker
        assert cw is not None and cw.kv_recv_threads
        recv_t = cw.kv_recv_threads[0]
        # Force 1 key per disk-offload batch by setting tight staging budget
        _, one_sizes = cw.token_dbs[0].store_layout.prepare_value_for_block(1)
        one_key_staging = _estimate_disk_offload_staging_bytes(one_sizes)
        recv_t.disk_offload_buffer_budget_bytes = one_key_staging * 2
        recv_t.usable_disk_offload_buffer_budget_bytes = one_key_staging

        tokens = list(range(64))
        hashes = _make_hashes(tokens, 16)
        req_meta = ReqMeta(
            req_id="b1-fail-code",
            token_len_chunk=0,
            block_ids=([1, 2, 3, 4],),
            block_hashes=hashes,
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=64,
                can_load=True,
                token_len=64,
            ),
        )

        # Case 1: first batch returns negative error code -> blocks in batches 2..4 also invalid
        call_count = 0

        def _fail_first_batch(keys, addrs, sizes, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            return [-1102] * len(keys)

        monkeypatch.setattr(recv_t, "_batch_get", _fail_first_batch)
        recv_t._handle_request(req_meta)
        assert call_count == 1
        invalid = recv_t.get_and_clear_block_ids_with_load_errors()
        assert invalid == {1, 2, 3, 4}
        assert "b1-fail-code" in recv_t.get_and_clear_finished_requests()

        # Case 2: _batch_get raises on batch 0 -> all remaining batches marked invalid
        def _raise_batch(keys, addrs, sizes, *args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(recv_t, "_batch_get", _raise_batch)
        req_meta2 = ReqMeta(
            req_id="b1-raise",
            token_len_chunk=0,
            block_ids=([5, 6, 7],),
            block_hashes=hashes[:3],
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=48,
                can_load=True,
                token_len=48,
            ),
        )
        recv_t._handle_request(req_meta2)
        assert recv_t.get_and_clear_block_ids_with_load_errors() == {5, 6, 7}

        # Case 3: _collect_load_keys raises before block_id_list is populated
        def _raise_collect(*args, **kwargs):
            raise RuntimeError("early collect error")

        monkeypatch.setattr(recv_t, "_collect_load_keys", _raise_collect)
        req_meta3 = ReqMeta(
            req_id="b1-early",
            token_len_chunk=0,
            block_ids=([8, 9],),
            block_hashes=hashes[:2],
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=32,
                can_load=True,
                token_len=32,
            ),
        )
        recv_t._handle_request(req_meta3)
        assert recv_t.get_and_clear_block_ids_with_load_errors() == {8, 9}
    finally:
        worker_conn.shutdown()


def test_b2_load_async_no_resave_on_first_prefill(monkeypatch, tmp_path) -> None:
    """[B2] With load_async=True, Section 1 preserves prev_tracker.num_saved_tokens
    after Section 3 popped load_spec, preventing re-saving the loaded prefix."""
    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    vllm_cfg, kv_cfg, _ = _build_standard_setup("b2-sched", load_async=True)
    sched_conn = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    try:
        sched = sched_conn.connector_scheduler
        assert sched is not None
        tokens = list(range(64))
        hashes = _make_hashes(tokens, 16)
        req = _mock_req("req-b2", tokens, hashes)
        monkeypatch.setattr(
            sched.client,
            "lookup",
            lambda *a, **kw: MooncakeLookupResult(32),
        )
        matched, is_async = sched.get_num_new_matched_tokens(req, 0)
        assert matched == 32 and is_async is True
        sched.update_state_after_alloc(req, _mock_blocks(([1, 2, 3, 4],)), 32)
        # Step T: unscheduled async-load (Section 3 pops load_spec)
        meta_load = sched.build_connector_meta(_sched_output())
        assert len(meta_load.requests) == 1
        assert meta_load.requests[0].load_spec is not None
        assert meta_load.requests[0].can_save is False

        # Step T+1: scheduled_new_reqs computes remaining 32 tokens (32..64)
        new_req = _new_req_data("req-b2", tokens, ([1, 2, 3, 4],), num_computed=32)
        meta_prefill = sched.build_connector_meta(
            _sched_output(new_reqs=[new_req], num_scheduled_tokens={"req-b2": 32})
        )
        assert len(meta_prefill.requests) == 1
        req_meta = meta_prefill.requests[0]
        assert req_meta.can_save is True
        assert req_meta.token_ids_start == 32
        assert req_meta.token_len_chunk == 64
    finally:
        sched_conn.shutdown()


def test_b3_can_put_false_resumed_req_ids_dispatches_load(
    monkeypatch, tmp_path
) -> None:
    """[B3] With can_put=False, resumed_req_ids still dispatches load_spec and
    initializes num_saved_tokens from load_spec.kvpool_cached_tokens."""
    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    vllm_cfg, kv_cfg, _ = _build_standard_setup("b3-sched", load_async=False)
    vllm_cfg.kv_transfer_config.kv_connector_extra_config["enable_store"] = False
    sched_conn = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    try:
        sched = sched_conn.connector_scheduler
        assert sched is not None and sched.can_put is False
        tokens = list(range(64))
        hashes = _make_hashes(tokens, 16)
        req = _mock_req("req-b3", tokens, hashes)
        monkeypatch.setattr(
            sched.client,
            "lookup",
            lambda *a, **kw: MooncakeLookupResult(32),
        )
        matched, is_async = sched.get_num_new_matched_tokens(req, 0)
        assert matched == 32 and is_async is False
        sched.update_state_after_alloc(req, _mock_blocks(([1, 2, 3, 4],)), 32)
        out = _sched_output(num_scheduled_tokens={"req-b3": 32})
        out.scheduled_cached_reqs = CachedRequestData(
            req_ids=["req-b3"],
            resumed_req_ids={"req-b3"},
            new_token_ids=[],
            all_token_ids={},
            new_block_ids=[([1, 2, 3, 4],)],
            num_computed_tokens=[32],
            num_output_tokens=[0],
        )
        meta = sched.build_connector_meta(out)
        assert len(meta.requests) == 1
        assert meta.requests[0].load_spec is not None
        assert meta.requests[0].load_spec.kvpool_cached_tokens == 32
        assert sched._request_trackers["req-b3"].num_saved_tokens == 32
        assert "req-b3" not in sched.load_specs
    finally:
        sched_conn.shutdown()


def test_b4_cross_tp_shared_namespace_full_attention_equal() -> None:
    """[B4] TP=2 (num_kv_heads=4) and TP=4 (num_kv_heads=2) FullAttentionSpec
    produce identical topology namespaces when sharing LBHNCStoreLayout."""

    def _mk(tp: int, local_kv_heads: int):
        spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=local_kv_heads,
            head_size=64,
            dtype=torch.bfloat16,
        )
        kv_cfg = KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["model.layers.0.attn"], spec)],
        )
        kv_cfg.kv_cache_layout = "LBHNC"
        vcfg = SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=tp,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            cache_config=SimpleNamespace(cache_dtype="auto"),
            model_config=SimpleNamespace(get_total_num_kv_heads=lambda: 8),
        )
        return vcfg, kv_cfg

    shared_extra = LBHNCStoreLayout.shared_namespace(store_tp_size=4, pp_size=1)
    vcfg_tp2, kv_tp2 = _mk(tp=2, local_kv_heads=4)
    vcfg_tp4, kv_tp4 = _mk(tp=4, local_kv_heads=2)
    ns_tp2 = compute_store_topology_namespace(
        vcfg_tp2, kv_tp2, hash_block_size=16, extra_namespace=shared_extra
    )
    ns_tp4 = compute_store_topology_namespace(
        vcfg_tp4, kv_tp4, hash_block_size=16, extra_namespace=shared_extra
    )
    assert ns_tp2 == ns_tp4


def test_b5_update_state_after_alloc_clears_stale_tail_boundaries(
    monkeypatch, tmp_path
) -> None:
    """[B5] Shrinking kvpool_cached_tokens clears stale tail_key_boundaries."""
    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    vllm_cfg, kv_cfg, _ = _build_standard_setup("b5-sched", load_async=False)
    sched_conn = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    try:
        sched = sched_conn.connector_scheduler
        assert sched is not None
        tokens = list(range(80))
        hashes = _make_hashes(tokens, 16)
        req = _mock_req("req-b5", tokens, hashes)
        monkeypatch.setattr(
            sched.client,
            "lookup",
            lambda *a, **kw: MooncakeLookupResult(
                64, (TailKeyBoundary(group_id=0, num_tokens=64),)
            ),
        )
        matched, _ = sched.get_num_new_matched_tokens(req, 0)
        assert matched == 64
        assert sched.load_specs["req-b5"].tail_key_boundaries == (
            TailKeyBoundary(group_id=0, num_tokens=64),
        )
        # Scheduler allocates only 32 external tokens instead of 64
        sched.update_state_after_alloc(
            req,
            SimpleNamespace(get_block_ids=lambda group_ids=None: ([1, 2],)),
            32,
        )
        spec = sched.load_specs["req-b5"]
        assert spec.kvpool_cached_tokens == 32
        assert spec.tail_key_boundaries == ()
        assert spec.can_load is True
    finally:
        sched_conn.shutdown()


def test_idle_get_finished_holds_recv_until_bind(monkeypatch, tmp_path) -> None:
    """Unbound idle/dummy polls must not drain finished_recving or load errors.

    With async scheduling, a prior no_forward's invalid_block_ids may still sit
    in batch_queue; clearing finished_recving on meta=None can promote a failed
    prefix before those errors apply.
    """
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
        MooncakeStoreConnectorMetadata,
    )

    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    vllm_cfg, kv_cfg, caches = _build_standard_setup("idle-hold", load_async=True)
    worker_conn = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    try:
        worker_conn.register_kv_caches(caches)
        cw = worker_conn.connector_worker
        assert cw is not None and cw.kv_recv_threads
        recv_t = cw.kv_recv_threads[0]
        recv_t.finish_request("req-idle-hold", failed=False)
        recv_t._add_load_error_block_ids([7, 8])

        from vllm_iluvatar.v1.worker.gpu_worker import (
            _poll_kv_connector_output_after_dummy,
        )

        runner = SimpleNamespace(kv_connector=SimpleNamespace(kv_connector=worker_conn))
        idle = _poll_kv_connector_output_after_dummy(runner).kv_connector_output
        # An empty poll produces the upstream empty ModelRunnerOutput.
        assert idle is None

        # Connector path without bind (dummy harvest).
        assert not worker_conn.has_connector_metadata()
        idle_xfer = worker_conn.get_transfer_results(set())
        assert not idle_xfer.finished_recving and not idle_xfer.failed_recving
        assert not worker_conn.get_block_ids_with_load_errors()

        # Worker path with meta=None must also leave state in place.
        idle_worker = cw.get_transfer_results(set(), None)
        assert not idle_worker.finished_recving and not idle_worker.failed_recving
        done_s, done_r = cw.get_finished(set(), None)
        assert not done_s and not done_r

        meta = MooncakeStoreConnectorMetadata(set(), set())
        worker_conn.bind_connector_metadata(meta)
        xfer = worker_conn.get_transfer_results(set())
        assert xfer.finished_recving == {"req-idle-hold"}
        assert not xfer.failed_recving
        assert worker_conn.get_block_ids_with_load_errors() == {7, 8}
        worker_conn.clear_connector_metadata()
    finally:
        worker_conn.shutdown()


def test_b6_hma_atomic_finish_and_fail_draining(monkeypatch, tmp_path) -> None:
    """[B6] HMA mode records finished+failed atomically and drains them together."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
        LoadSpec,
        MooncakeStoreConnectorMetadata,
        ReqMeta,
    )

    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    vllm_cfg, kv_cfg, caches = _build_standard_setup("b6-worker", load_async=True)
    worker_conn = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    try:
        worker_conn.register_kv_caches(caches)
        cw = worker_conn.connector_worker
        assert cw is not None and cw.kv_recv_threads
        recv_t = cw.kv_recv_threads[0]
        recv_t._is_hma_required = True
        monkeypatch.setattr(
            recv_t,
            "_batch_get",
            lambda keys, addrs, sizes, *a, **kw: [-1102] * len(keys),
        )
        tokens = list(range(32))
        hashes = _make_hashes(tokens, 16)
        req_meta = ReqMeta(
            req_id="req-b6-hma",
            token_len_chunk=0,
            block_ids=([1, 2],),
            block_hashes=hashes,
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=32,
                can_load=True,
                token_len=32,
            ),
        )
        recv_t._handle_request(req_meta)
        xfer = cw.get_transfer_results(
            set(), MooncakeStoreConnectorMetadata(set(), set())
        )
        assert "req-b6-hma" in xfer.finished_recving
        assert "req-b6-hma" in xfer.failed_recving
        # Second drain must be empty (no split-lock leftover)
        xfer2 = cw.get_transfer_results(
            set(), MooncakeStoreConnectorMetadata(set(), set())
        )
        assert not xfer2.finished_recving and not xfer2.failed_recving
    finally:
        worker_conn.shutdown()


def test_b7_lookup_client_close_while_blocked_in_recv(monkeypatch, tmp_path) -> None:
    """[B7] LookupKeyClient.close() wakes up cleanly without cross-thread socket close."""
    import time

    import zmq

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.lookup_rpc import (
        LookupKeyClient,
    )

    monkeypatch.setattr("vllm.envs.VLLM_RPC_BASE_PATH", str(tmp_path), raising=False)
    vcfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            engine_id="b7-close-test",
            kv_connector_extra_config={"lookup_timeout_ms": 5000},
        ),
        parallel_config=SimpleNamespace(data_parallel_rank=0),
    )
    sock_path = get_zmq_rpc_path_lookup(vcfg)
    srv_ctx = zmq.Context()
    srv_sock = srv_ctx.socket(zmq.REP)
    srv_sock.bind(sock_path)
    try:
        client = LookupKeyClient(vcfg)
        # Kick off an async lookup that will block waiting for a reply that never arrives
        res = client.lookup("req-b7", 16, [BlockHash(b"\x01" * 16)], non_block=True)
        assert res is None
        time.sleep(0.05)
        t0 = time.monotonic()
        client.close()
        elapsed = time.monotonic() - t0
        # Should exit quickly via 100ms poller loop, well before 5000ms RCVTIMEO
        assert elapsed < 1.5
    finally:
        srv_sock.close(linger=0)
        srv_ctx.term()


def test_b8_misc_bug_fixes(monkeypatch, tmp_path) -> None:
    """[B8] resolve_pool_dram_bytes env fallback, batch_put length mismatch,
    and coordinator empty attention_groups + multi-group Hybrid+EAGLE."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.coordinator import (
        ExternalCachedBlockPool,
        MooncakeStoreCoordinator,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
        ReqMeta,
    )

    # 1. resolve_pool_dram_bytes checks MOONCAKE_POOL_DRAM_BYTES when extra_config is None / {}
    monkeypatch.setenv("MOONCAKE_POOL_DRAM_BYTES", "64MiB")
    assert resolve_pool_dram_bytes(None) == 64 * 1024 * 1024
    assert resolve_pool_dram_bytes({}) == 64 * 1024 * 1024

    # 2. batch_put length mismatch treated as failure (does not advance _saved_offset)
    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    vllm_cfg, kv_cfg, caches = _build_standard_setup("b8-send")
    worker_conn = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    try:
        worker_conn.register_kv_caches(caches)
        cw = worker_conn.connector_worker
        assert cw is not None and cw.kv_send_thread is not None
        send_t = cw.kv_send_thread
        monkeypatch.setattr(
            send_t.store,
            "batch_put_from_multi_buffers",
            lambda keys, addrs, sizes, cfg=None: [],
        )
        tokens = list(range(32))
        hashes = _make_hashes(tokens, 16)
        req_meta = ReqMeta(
            req_id="b8-mismatch",
            token_len_chunk=32,
            block_ids=([1, 2],),
            block_hashes=hashes,
            can_save=True,
            store_job_id=0,
            num_prompt_tokens=32,
        )
        with send_t.done_task_lock:
            send_t.stored_requests["b8-mismatch"] = {0}
        send_t._handle_request(req_meta)
        assert "b8-mismatch" not in send_t._saved_offset
    finally:
        worker_conn.shutdown()

    # 3. Multi-group (>2) Hybrid + EAGLE clears eagle_verified when drop_eagle_block shortens hit
    g0_spec = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    g1_spec = FullAttentionSpec(
        block_size=32, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    g2_spec = FullAttentionSpec(
        block_size=16, num_kv_heads=4, head_size=64, dtype=torch.bfloat16
    )
    coord = MooncakeStoreCoordinator(
        [
            KVCacheGroupSpec(["l0"], g0_spec),
            KVCacheGroupSpec(["l1"], g1_spec),
            KVCacheGroupSpec(["l2"], g2_spec),
        ],
        scheduler_block_size=32,
        hash_block_size=16,
        use_eagle=True,
    )
    assert len(coord.attention_groups) == 3
    hashes = _make_hashes(list(range(128)), 16)
    # g0 has 4 blocks (64 tok), g1 has 2 blocks (64 tok), g2 has only 3 blocks (48 tok)
    # With EAGLE drop: g0 drops 1 block (to 48), g1 drops 1 block (to 32) -> must clear
    # eagle_verified so g0/g2 re-verify at the shorter hit length without skipping EAGLE.
    exists: set[tuple[int, bytes]] = set()
    for i in range(4):
        exists.add((0, bytes(hashes[i])))
    for i in (1, 3):
        exists.add((1, bytes(hashes[i])))
    for i in range(3):
        exists.add((2, bytes(hashes[i])))
    _, hit = coord.find_longest_cache_hit(
        hashes, 64, ExternalCachedBlockPool(16, exists), apply_eagle=True
    )
    assert hit == 32


def test_weighted_pp_segment_allocation() -> None:
    """Layer/byte-weighted PP DRAM allocation gives heavier stages proportional quota."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.config import (
        IluMooncakeStoreConfig,
    )

    cfg = IluMooncakeStoreConfig(mode="embedded")
    pool_16g = 16 * 1024**3
    # DSV4.1-like PP8: PP1..PP6 weight=1 each, PP7 weight=2 (total=8).
    light = cfg.resolve_rank_segment_size(
        participating_ranks=7,
        contribute_memory=True,
        pool_dram_bytes=pool_16g,
        rank_weight=1.0,
        total_weight=8.0,
        min_weight=1.0,
    )
    heavy = cfg.resolve_rank_segment_size(
        participating_ranks=7,
        contribute_memory=True,
        pool_dram_bytes=pool_16g,
        rank_weight=2.0,
        total_weight=8.0,
        min_weight=1.0,
    )
    assert light == 2 * 1024**3
    assert heavy == 4 * 1024**3
    assert 6 * light + heavy == pool_16g

    # When the lightest rank falls below one 16 MiB slab, ALL ranks fall back
    # uniformly so total mounted DRAM never exceeds pool_dram_bytes.
    pool_112m = 112 * 1024**2
    dsv_weights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0]
    dsv_segs = [
        cfg.resolve_rank_segment_size(
            participating_ranks=len(dsv_weights),
            contribute_memory=True,
            pool_dram_bytes=pool_112m,
            rank_weight=w,
            total_weight=sum(dsv_weights),
            min_weight=min(dsv_weights),
        )
        for w in dsv_weights
    ]
    assert dsv_segs == [16 * 1024**2] * 7
    assert sum(dsv_segs) <= pool_112m

    pool_144m = 144 * 1024**2
    skew_weights = [1.0, 1.0, 8.0]
    skew_segs = [
        cfg.resolve_rank_segment_size(
            participating_ranks=len(skew_weights),
            contribute_memory=True,
            pool_dram_bytes=pool_144m,
            rank_weight=w,
            total_weight=sum(skew_weights),
            min_weight=min(skew_weights),
        )
        for w in skew_weights
    ]
    assert skew_segs == [48 * 1024**2] * 3
    assert sum(skew_segs) <= pool_144m


def test_worker_pp_dram_weights_uniform_and_multilayer(monkeypatch, tmp_path) -> None:
    """Worker PP DRAM weighting stays cross-rank consistent under UniformTypeKVCacheSpecs and multi-layer stages."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
        IluMooncakeStoreConnector,
    )
    from vllm_iluvatar.v1.core.kv_cache_utils import make_get_kv_cache_configs

    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)

    # Case 1: UniformTypeKVCacheSpecs + Mamba hybrid across 2 PP stages.
    # Stage 0 owns 1 MLA layer + 1 Mamba layer; Stage 1 owns 5 MLA layers.
    mla = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=32, dtype=torch.bfloat16
    )
    mamba = MambaSpec(
        block_size=16,
        shapes=((4, 8),),
        dtypes=(torch.float32,),
        page_size_padded=256,
        mamba_cache_mode="align",
    )
    assert mla.page_size_bytes == 1024
    assert mamba.page_size_bytes == 256
    # Stage 0: 1024 + 256 = 1280 B/block (80 B/tok); Stage 1: 5 * 1024 = 5120 B/block (320 B/tok).
    global_layers = {f"model.layers.{i}.attn": mla for i in range(6)}
    global_groups = [
        KVCacheGroupSpec(
            list(global_layers),
            UniformTypeKVCacheSpecs(block_size=16, kv_cache_specs=global_layers),
        ),
        KVCacheGroupSpec(["model.layers.0.mamba"], mamba),
    ]
    owned_per_stage = [
        {"model.layers.0.attn": mla, "model.layers.0.mamba": mamba},
        {f"model.layers.{i}.attn": mla for i in range(1, 6)},
    ]
    pool_bytes = 512 * 1024**2
    cfgs = [
        _make_vllm_cfg(
            "pp-uniform-weights",
            use_mla=True,
            rank=pp,
            pp_size=2,
            extra_config={
                "master_server_address": "127.0.0.1:50051",
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "rdma",
                "device_name": "mlx5_2",
                "cpu_bytes_to_use": pool_bytes,
            },
        )
        for pp in range(2)
    ]
    raw_projections = [
        KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=_project_kv_cache_groups_to_worker(
                global_groups, owned_per_stage[pp]
            ),
        )
        for pp in range(2)
    ]
    planned_caches = make_get_kv_cache_configs(lambda *_: raw_projections)(
        cfgs[0], [{}] * 2, [1] * 2
    )
    mounted_segments: dict[int, int] = {}
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
        worker as worker_mod,
    )

    orig_setup = worker_mod.setup_ilu_mooncake_store

    def spy_setup(store, store_cfg, host, *, global_segment_size, **kwargs):
        mounted_segments[id(store)] = global_segment_size
        return orig_setup(
            store,
            store_cfg,
            host,
            global_segment_size=global_segment_size,
            **kwargs,
        )

    monkeypatch.setattr(worker_mod, "setup_ilu_mooncake_store", spy_setup)

    workers = []
    try:
        workers = _run_with_pp_groups(
            monkeypatch,
            2,
            1,
            lambda rank: IluMooncakeStoreConnector(
                cfgs[rank], KVConnectorRole.WORKER, planned_caches[rank]
            ),
        )
        w0 = workers[0].connector_worker
        w1 = workers[1].connector_worker
        assert w0 is not None and w1 is not None
        weights0 = w0._compute_pp_dram_weights(planned_caches[0])
        weights1 = w1._compute_pp_dram_weights(planned_caches[1])
        assert weights0 == weights1 == {0: 80.0, 1: 320.0}
        seg0 = mounted_segments[id(w0.store)]
        seg1 = mounted_segments[id(w1.store)]
        # Heavier stage 1 (320/400 = 80%) gets 4x stage 0 (80/400 = 20%) and never exceeds budget.
        assert seg1 > seg0
        assert seg0 + seg1 <= pool_bytes

        # Without controller-propagated weights, UniformTypeKVCacheSpecs must not compute
        # rank-local inconsistent weights (returns {} -> uniform fallback).
        unplanned_cache0 = KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=_project_kv_cache_groups_to_worker(
                global_groups, owned_per_stage[0]
            ),
        )
        assert w0._compute_pp_dram_weights(unplanned_cache0) == {}
    finally:
        for w in workers:
            w.shutdown()

    # Case 2: Non-uniform multi-layer single-spec group (DSV4.1 PP2/PP4 holding 2 layers of r2).
    r2_spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=32, dtype=torch.bfloat16
    )
    r1_spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    dsv_global_groups = [
        KVCacheGroupSpec(
            [
                "model.layers.2.attn",
                "model.layers.6.attn",
                "model.layers.8.attn",
                "model.layers.19.attn",
            ],
            r2_spec,
        ),
        KVCacheGroupSpec(["model.layers.20.attn"], r1_spec),
    ]
    dsv_owned = [
        {"model.layers.2.attn": r2_spec},  # PP0: 1x r2 (1024 B/block)
        {
            "model.layers.6.attn": r2_spec,
            "model.layers.8.attn": r2_spec,
        },  # PP1: 2x r2 (2048 B/block)
        {
            "model.layers.19.attn": r2_spec,
            "model.layers.20.attn": r1_spec,
        },  # PP2: 1x r2 + 1x r1 (3072 B/block)
    ]
    dsv_cfgs = [
        _make_vllm_cfg(
            "pp-dsv-multilayer",
            use_mla=True,
            rank=pp,
            pp_size=3,
            extra_config={
                "master_server_address": "127.0.0.1:50051",
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "rdma",
                "device_name": "mlx5_2",
                "cpu_bytes_to_use": 384 * 1024**2,
            },
        )
        for pp in range(3)
    ]
    dsv_raw = [
        KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=_project_kv_cache_groups_to_worker(
                dsv_global_groups, dsv_owned[pp]
            ),
        )
        for pp in range(3)
    ]
    dsv_caches = make_get_kv_cache_configs(lambda *_: dsv_raw)(
        dsv_cfgs[0], [{}] * 3, [1] * 3
    )
    mounted_segments.clear()
    dsv_workers = []
    try:
        dsv_workers = _run_with_pp_groups(
            monkeypatch,
            3,
            1,
            lambda rank: IluMooncakeStoreConnector(
                dsv_cfgs[rank], KVConnectorRole.WORKER, dsv_caches[rank]
            ),
        )
        all_w = [
            w.connector_worker._compute_pp_dram_weights(dsv_caches[i])
            for i, w in enumerate(dsv_workers)
            if w.connector_worker is not None
        ]
        assert all_w[0] == all_w[1] == all_w[2]
        assert all_w[0][1] == 2 * all_w[0][0]
        assert all_w[0][2] == 3 * all_w[0][0]
        dsv_segs = [
            mounted_segments[id(w.connector_worker.store)]
            for w in dsv_workers
            if w.connector_worker is not None
        ]
        assert dsv_segs == [64 * 1024**2, 128 * 1024**2, 192 * 1024**2]
        assert sum(dsv_segs) == 384 * 1024**2
    finally:
        for w in dsv_workers:
            w.shutdown()


def test_batch_probe_no_lease_for_lookup_and_save_exists(
    monkeypatch, tmp_path, caplog
) -> None:
    """save_exists always prefers no-lease probe; lookup_exists defaults to no-lease only under recompute."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
        IluMooncakeStoreConnector,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
        ReqMeta,
    )

    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)

    def _run_case(
        engine_id: str,
        *,
        load_failure_policy: str,
        extra_overrides: dict[str, Any] | None = None,
        expose_probe_fn: bool = True,
    ) -> tuple[list[tuple[list[str], str]], list[list[str]]]:
        vllm_cfg, kv_cfg, caches = _build_standard_setup(engine_id)
        vllm_cfg.kv_transfer_config.kv_load_failure_policy = load_failure_policy
        if extra_overrides:
            vllm_cfg.kv_transfer_config.kv_connector_extra_config.update(
                extra_overrides
            )
        worker_conn = IluMooncakeStoreConnector(
            vllm_cfg, KVConnectorRole.WORKER, kv_cfg
        )
        try:
            worker_conn.register_kv_caches(caches)
            cw = worker_conn.connector_worker
            assert cw is not None and cw.kv_send_thread is not None

            probe_calls: list[tuple[list[str], str]] = []
            exist_calls: list[list[str]] = []

            def fake_probe(keys: list[str], policy: str = "none") -> list[int]:
                probe_calls.append((list(keys), policy))
                with cluster.lock:
                    return [1 if k in cluster.objects else 0 for k in keys]

            def fake_exist(keys: list[str]) -> list[int]:
                exist_calls.append(list(keys))
                with cluster.lock:
                    return [1 if k in cluster.objects else 0 for k in keys]

            if expose_probe_fn:
                monkeypatch.setattr(
                    cw.store, "batch_probe_key", fake_probe, raising=False
                )
            elif hasattr(cw.store, "batch_probe_key"):
                monkeypatch.delattr(cw.store, "batch_probe_key")
            monkeypatch.setattr(cw.store, "batch_is_exist", fake_exist)

            tokens = list(range(32))
            hashes = _make_hashes(tokens, 16)
            req_meta = ReqMeta(
                req_id=f"req-{engine_id}",
                token_len_chunk=32,
                block_ids=([1, 2],),
                block_hashes=hashes,
                can_save=True,
                store_job_id=0,
                num_prompt_tokens=32,
            )
            with cw.kv_send_thread.done_task_lock:
                cw.kv_send_thread.stored_requests[req_meta.req_id] = {0}
            cw.kv_send_thread._handle_request(req_meta)
            res = cw.lookup(33, hashes)
            assert res.hit_length == 32
            return probe_calls, exist_calls
        finally:
            worker_conn.shutdown()

    # 1. Default policy="fail": save_exists uses no-lease probe, lookup_exists keeps lease protection.
    probe_fail, exist_fail = _run_case("probe-fail-default", load_failure_policy="fail")
    assert len(probe_fail) == 1 and probe_fail[0][1] == "none"
    assert len(exist_fail) == 1

    # 2. Policy="recompute": both save_exists and lookup_exists use batch_probe_key(..., "none").
    probe_recomp, exist_recomp = _run_case(
        "probe-recompute-default", load_failure_policy="recompute"
    )
    assert len(probe_recomp) >= 2
    assert all(policy == "none" for _, policy in probe_recomp)
    assert exist_recomp == []

    # 3. Policy="fail" + explicit probe_without_lease=True: both use no-lease probe with warning.
    caplog.clear()
    probe_explicit, exist_explicit = _run_case(
        "probe-fail-explicit",
        load_failure_policy="fail",
        extra_overrides={"probe_without_lease": True},
    )
    assert len(probe_explicit) >= 2 and exist_explicit == []
    assert any("OBJECT_NOT_FOUND (-704)" in rec.message for rec in caplog.records)

    # 4. Explicit probe_without_lease=False disables no-lease probe for both paths.
    probe_off, exist_off = _run_case(
        "probe-disabled",
        load_failure_policy="recompute",
        extra_overrides={"probe_without_lease": False},
    )
    assert probe_off == [] and len(exist_off) >= 2

    # 5. Older Mooncake wheel without batch_probe_key falls back seamlessly to batch_is_exist.
    probe_legacy, exist_legacy = _run_case(
        "probe-legacy-store",
        load_failure_policy="recompute",
        expose_probe_fn=False,
    )
    assert probe_legacy == [] and len(exist_legacy) >= 2

    # 6. No warning on enable_lookup=False (capacity-only) or non-rank-0 workers.
    for case_id, rank_id, extra in (
        (
            "probe-warn-no-lookup",
            0,
            {"probe_without_lease": True, "enable_lookup": False},
        ),
        ("probe-warn-rank1", 1, {"probe_without_lease": True}),
    ):
        vllm_cfg, kv_cfg, _ = _build_standard_setup(case_id)
        vllm_cfg.parallel_config.rank = rank_id
        vllm_cfg.kv_transfer_config.kv_load_failure_policy = "fail"
        vllm_cfg.kv_transfer_config.kv_connector_extra_config.update(extra)
        caplog.clear()
        conn = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
        try:
            assert not any(
                "OBJECT_NOT_FOUND (-704)" in rec.message for rec in caplog.records
            )
        finally:
            conn.shutdown()


def test_saved_offset_skips_hit_prefix_rescan(monkeypatch, tmp_path) -> None:
    """Hit prefix skips [0, token_ids_start) rescan, while failed cold chunk (incl. boundary offload) retries from 0."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
        IluMooncakeStoreConnector,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
        ReqMeta,
    )

    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    vllm_cfg, kv_cfg, caches = _build_standard_setup("skip-hit-rescan")
    worker_conn = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    try:
        worker_conn.register_kv_caches(caches)
        cw = worker_conn.connector_worker
        assert cw is not None and cw.kv_send_thread is not None

        checked_counts: list[int] = []

        def spy_exist(keys: list[str]) -> list[int]:
            checked_counts.append(len(keys))
            return [0] * len(keys)

        monkeypatch.setattr(cw.store, "batch_is_exist", spy_exist)
        tokens = list(range(64))
        hashes = _make_hashes(tokens, 16)
        req_meta = ReqMeta(
            req_id="req-hit-save",
            token_len_chunk=64,
            block_ids=([1, 2, 3, 4],),
            block_hashes=hashes,
            can_save=True,
            token_ids_start=32,
            store_job_id=0,
            num_prompt_tokens=64,
        )
        with cw.kv_send_thread.done_task_lock:
            cw.kv_send_thread.stored_requests["req-hit-save"] = {0}
        cw.kv_send_thread._handle_request(req_meta)
        # Only the 2 newly computed blocks [32, 64) should be checked/saved, not all 4 blocks.
        assert checked_counts == [2]

        # Regression: cold chunked-prefill chunk 1 failing in boundary_state_offloads
        # must still mark req_id as attempted so chunk 2 (token_ids_start=32) retries from 0.
        checked_counts.clear()
        seen_saved_offset_in_boundary: list[int] = []

        def fail_boundary_once(meta: ReqMeta) -> bool:
            with cw.kv_send_thread.done_task_lock:
                seen_saved_offset_in_boundary.append(
                    cw.kv_send_thread._saved_offset.get(meta.req_id, -1)
                )
            return False

        monkeypatch.setattr(
            cw.kv_send_thread, "_maybe_offload_boundary_states", fail_boundary_once
        )
        cold_chunk1 = ReqMeta(
            req_id="req-cold-boundary-fail",
            token_len_chunk=32,
            block_ids=([1, 2],),
            block_hashes=hashes[:2],
            can_save=True,
            token_ids_start=0,
            store_job_id=1,
            num_prompt_tokens=64,
            boundary_state_offloads=[(0, 2, 32)],
        )
        cold_chunk2 = ReqMeta(
            req_id="req-cold-boundary-fail",
            token_len_chunk=64,
            block_ids=([1, 2, 3, 4],),
            block_hashes=hashes,
            can_save=True,
            token_ids_start=32,
            store_job_id=2,
            num_prompt_tokens=64,
        )
        with cw.kv_send_thread.done_task_lock:
            cw.kv_send_thread.stored_requests["req-cold-boundary-fail"] = {1, 2}
        cw.kv_send_thread._handle_request(cold_chunk1)
        assert checked_counts == []
        cw.kv_send_thread._handle_request(cold_chunk2)
        # Chunk 2 must scan/save all 4 blocks [0, 64), NOT skip [0, 32).
        assert checked_counts == [4]

        # Warm hit chunk with boundary offload initializes _saved_offset BEFORE
        # _maybe_offload_boundary_states runs (so _sub_block_tail_puts sees 32, not 0).
        seen_saved_offset_in_boundary.clear()
        warm_boundary = ReqMeta(
            req_id="req-warm-boundary",
            token_len_chunk=64,
            block_ids=([1, 2, 3, 4],),
            block_hashes=hashes,
            can_save=True,
            token_ids_start=32,
            store_job_id=3,
            num_prompt_tokens=64,
            boundary_state_offloads=[(0, 4, 64)],
        )
        with cw.kv_send_thread.done_task_lock:
            cw.kv_send_thread.stored_requests["req-warm-boundary"] = {3}
        cw.kv_send_thread._handle_request(warm_boundary)
        assert seen_saved_offset_in_boundary == [32]

        # Preemption race: if delete_finished_stored_request clears the request between
        # is_live_store_job and entering done_task_lock, _handle_request must NOT write
        # stale _saved_offset or leak _attempted_save_reqs.
        orig_should_skip = cw.kv_send_thread._should_skip_request

        def preempt_mid_flight(rid: str) -> bool:
            if rid == "req-preempt-race":
                cw.kv_send_thread.delete_finished_stored_request(rid)
            return orig_should_skip(rid)

        monkeypatch.setattr(
            cw.kv_send_thread, "_should_skip_request", preempt_mid_flight
        )
        preempted_meta = ReqMeta(
            req_id="req-preempt-race",
            token_len_chunk=64,
            block_ids=([1, 2, 3, 4],),
            block_hashes=hashes,
            can_save=True,
            token_ids_start=32,
            store_job_id=4,
            num_prompt_tokens=64,
        )
        with cw.kv_send_thread.done_task_lock:
            cw.kv_send_thread.stored_requests["req-preempt-race"] = {4}
        cw.kv_send_thread._handle_request(preempted_meta)
        with cw.kv_send_thread.done_task_lock:
            assert "req-preempt-race" not in cw.kv_send_thread._saved_offset
            assert "req-preempt-race" not in cw.kv_send_thread._attempted_save_reqs
    finally:
        worker_conn.shutdown()


def test_load_sub_batch_splitting_and_lease_expired_retry(
    monkeypatch, tmp_path
) -> None:
    """RecvingThread splits oversized loads by keys/bytes, retries -707 subsets, and handles mixed/exception failures."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
        IluMooncakeStoreConnector,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
        LoadSpec,
        MooncakeStoreConnectorMetadata,
        ReqMeta,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.transfer_threads import (
        MOONCAKE_ERROR_LEASE_EXPIRED,
    )

    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    vllm_cfg, kv_cfg, caches = _build_standard_setup("subbatch-retry", load_async=True)
    vllm_cfg.kv_transfer_config.kv_connector_extra_config.update(
        {
            "max_load_batch_keys": 2,
            "max_load_batch_bytes": 0,
            "max_load_retries": 1,
        }
    )
    worker_conn = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    try:
        worker_conn.register_kv_caches(caches)
        cw = worker_conn.connector_worker
        assert cw is not None and cw.kv_recv_threads
        recv_t = cw.kv_recv_threads[0]
        recv_t._is_hma_required = True

        calls: list[list[str]] = []

        def flaky_batch_get(keys: list[str], addrs, sizes) -> list[int]:
            calls.append(list(keys))
            written = [sum(row) for row in sizes]
            # Fail second key of the first sub-batch once with LEASE_EXPIRED (-707).
            if len(calls) == 1:
                written[1] = MOONCAKE_ERROR_LEASE_EXPIRED
            return written

        monkeypatch.setattr(recv_t, "_batch_get", flaky_batch_get)
        tokens = list(range(64))
        hashes = _make_hashes(tokens, 16)
        req_meta = ReqMeta(
            req_id="req-retry-ok",
            token_len_chunk=0,
            block_ids=([1, 2, 3, 4],),
            block_hashes=hashes,
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=64,
                can_load=True,
                token_len=64,
            ),
        )
        recv_t._handle_request(req_meta)
        xfer = cw.get_transfer_results(
            set(), MooncakeStoreConnectorMetadata(set(), set())
        )
        assert "req-retry-ok" in xfer.finished_recving
        assert not xfer.failed_recving
        # Sub-batch 1 (2 keys) -> retry only the 1 failed key -> Sub-batch 2 (2 keys)
        assert [len(c) for c in calls] == [2, 1, 2]
        assert calls[1] == [calls[0][1]]

        # Mixed error codes (-707 + -704) must NOT retry and must fail closed immediately.
        calls.clear()

        def mixed_err_batch_get(keys: list[str], addrs, sizes) -> list[int]:
            calls.append(list(keys))
            return [MOONCAKE_ERROR_LEASE_EXPIRED, -704]

        monkeypatch.setattr(recv_t, "_batch_get", mixed_err_batch_get)
        req_mixed = ReqMeta(
            req_id="req-mixed-err",
            token_len_chunk=0,
            block_ids=([1, 2],),
            block_hashes=hashes[:2],
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=32,
                can_load=True,
                token_len=32,
            ),
        )
        recv_t._handle_request(req_mixed)
        xfer_mixed = cw.get_transfer_results(
            set(), MooncakeStoreConnectorMetadata(set(), set())
        )
        assert [len(c) for c in calls] == [2]
        assert "req-mixed-err" in xfer_mixed.failed_recving

        # Persistent -707 beyond max_load_retries must still fail closed via failed_recving.
        calls.clear()
        monkeypatch.setattr(
            recv_t,
            "_batch_get",
            lambda keys, addrs, sizes: [MOONCAKE_ERROR_LEASE_EXPIRED] * len(keys),
        )
        req_meta2 = ReqMeta(
            req_id="req-retry-exhausted",
            token_len_chunk=0,
            block_ids=([1, 2],),
            block_hashes=hashes[:2],
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=32,
                can_load=True,
                token_len=32,
            ),
        )
        recv_t._handle_request(req_meta2)
        xfer2 = cw.get_transfer_results(
            set(), MooncakeStoreConnectorMetadata(set(), set())
        )
        assert "req-retry-exhausted" in xfer2.finished_recving
        assert "req-retry-exhausted" in xfer2.failed_recving

        # Non-HMA retry exception must only invalidate the retried subset + unloaded tail
        # (not already-loaded blocks in the same sub-batch) and report matching key counts.
        recv_t._is_hma_required = False
        recorded_ops: list[tuple[str, int, int, str, int]] = []
        orig_record = recv_t._record_operation

        def spy_record(
            op_name,
            start_ts,
            num_keys,
            *,
            num_bytes=0,
            status="ok",
            num_failed_keys=0,
        ):
            recorded_ops.append((op_name, num_keys, num_bytes, status, num_failed_keys))
            return orig_record(
                op_name,
                start_ts,
                num_keys,
                num_bytes=num_bytes,
                status=status,
                num_failed_keys=num_failed_keys,
            )

        monkeypatch.setattr(recv_t, "_record_operation", spy_record)
        retry_calls = 0

        def fail_on_retry_exc(keys: list[str], addrs, sizes) -> list[int]:
            nonlocal retry_calls
            retry_calls += 1
            if retry_calls == 1:
                return [sum(sizes[0]), MOONCAKE_ERROR_LEASE_EXPIRED]
            raise RuntimeError("transient rpc error on retry")

        monkeypatch.setattr(recv_t, "_batch_get", fail_on_retry_exc)
        req_retry_exc = ReqMeta(
            req_id="req-retry-exc",
            token_len_chunk=0,
            block_ids=([1, 2, 3, 4],),
            block_hashes=hashes,
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=64,
                can_load=True,
                token_len=64,
            ),
        )
        recv_t._handle_request(req_retry_exc)
        cw.get_transfer_results(set(), MooncakeStoreConnectorMetadata(set(), set()))
        # Block 1 succeeded on attempt 0; only block 2 + unloaded tail [3, 4] are invalid.
        assert cw.get_block_ids_with_load_errors() == {2, 3, 4}
        err_ops = [op for op in recorded_ops if op[3] == "error"]
        assert len(err_ops) == 1
        assert err_ops[0][1] == 1  # num_keys == retry subset size (1), not 2
        assert err_ops[0][4] == 1  # num_failed_keys == 1
        single_key_bytes = err_ops[0][2]
        assert single_key_bytes > 0

        # Byte-budget splitting (max_load_batch_bytes > 0, max_load_batch_keys = 0).
        recv_t.max_load_batch_keys = 0
        recv_t.max_load_batch_bytes = single_key_bytes * 2
        calls.clear()

        def ok_batch_get(keys: list[str], addrs, sizes) -> list[int]:
            calls.append(list(keys))
            return [sum(row) for row in sizes]

        monkeypatch.setattr(recv_t, "_batch_get", ok_batch_get)
        req_bytes = ReqMeta(
            req_id="req-byte-split",
            token_len_chunk=0,
            block_ids=([1, 2, 3, 4],),
            block_hashes=hashes,
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=64,
                can_load=True,
                token_len=64,
            ),
        )
        recv_t._handle_request(req_bytes)
        assert [len(c) for c in calls] == [2, 2]
    finally:
        worker_conn.shutdown()


def test_scheduler_resets_tracker_and_binds_gpu_block_pool(
    monkeypatch, tmp_path
) -> None:
    """failed_recving fully resets tracker; invalid_block_ids truncates in place for sync RUNNING recompute."""
    from vllm.v1.outputs import KVConnectorOutput

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
        IluMooncakeStoreConnector,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
        LoadSpec,
        MooncakeStoreConnectorMetadata,
        RequestTracker,
    )

    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    vllm_cfg, kv_cfg, _ = _build_standard_setup("sched-reset", load_async=False)
    sched_conn = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    try:
        sched = sched_conn.connector_scheduler
        assert sched is not None

        class DummyBlockPool:
            def __init__(self) -> None:
                self.blocks = {bid: f"blk-{bid}" for bid in range(64)}
                self.touched: list[list[str]] = []
                self.freed: list[list[str]] = []

            def touch(self, blocks) -> None:
                self.touched.append(list(blocks))

            def free_blocks(self, blocks) -> None:
                self.freed.append(list(blocks))

        class DummyKVCacheManager:
            def __init__(self) -> None:
                self.block_pool = DummyBlockPool()

        mgr = DummyKVCacheManager()
        sched_conn.bind_kv_cache_manager(mgr)  # type: ignore[arg-type]
        assert sched_conn._kv_cache_manager is mgr
        assert sched._gpu_block_pool is mgr.block_pool

        # 1. HMA async load failure via failed_recving -> full tracker reset.
        sched._request_trackers["req-hma-fail"] = RequestTracker(
            req_id="req-hma-fail",
            token_len=64,
            allocated_block_ids=([1, 2, 3, 4],),
            num_saved_tokens=64,
            token_ids=list(range(64)),
            prefill_end_tokens=64,
        )
        sched.load_specs["req-hma-fail"] = LoadSpec(0, 64, True, 64)

        # 2. Non-HMA sync load failure via invalid_block_ids={10} (index 1 of [9, 10]):
        #    request stays RUNNING and re-enters scheduled_cached_reqs (is_resumed=False).
        #    Upstream Scheduler._handle_invalid_blocks updates req.num_computed_tokens=16
        #    before calling update_connector_output.
        tokens = list(range(32))
        hashes = _make_hashes(tokens, 16)
        req_obj = _mock_req("req-inv-blk", tokens, hashes)
        req_obj.num_computed_tokens = 16
        sched._unfinished_requests["req-inv-blk"] = (req_obj, ([9, 10],))
        sched._unfinished_request_ids.add("req-inv-blk")
        sched._request_trackers["req-inv-blk"] = RequestTracker(
            req_id="req-inv-blk",
            token_len=32,
            allocated_block_ids=([9, 10],),
            num_saved_tokens=32,
            token_ids=list(tokens),
            prefill_end_tokens=32,
        )
        sched.load_specs["req-inv-blk"] = LoadSpec(0, 32, True, 32)

        sched.update_connector_output(
            KVConnectorOutput(
                failed_recving={"req-hma-fail"},
                invalid_block_ids={10},
            )
        )
        # failed_recving -> full reset
        hma_tracker = sched._request_trackers["req-hma-fail"]
        assert hma_tracker.num_saved_tokens == 0
        assert hma_tracker.token_len == 0
        assert hma_tracker.allocated_block_ids == ()
        assert hma_tracker.prefill_end_tokens == 0
        assert "req-hma-fail" not in sched.load_specs

        # invalid_block_ids={10} (idx=1, block_size=16) -> truncated to 16 tokens in place,
        # preserving allocated_block_ids and prefill_end_tokens.
        inv_tracker = sched._request_trackers["req-inv-blk"]
        assert "req-inv-blk" not in sched.load_specs
        assert inv_tracker.token_len == 16
        assert inv_tracker.num_saved_tokens == 16
        assert inv_tracker.token_ids == list(range(16))
        assert inv_tracker.allocated_block_ids == ([9, 10],)
        assert inv_tracker.prefill_end_tokens == 32

        # Next scheduler step: sync RUNNING request recomputes tokens [16, 32)
        # under default save_decode_cache=False (offload_prompt_only=True).
        assert sched.save_decode_cache is False
        out = _sched_output(num_scheduled_tokens={"req-inv-blk": 16})
        out.scheduled_cached_reqs = CachedRequestData(
            req_ids=["req-inv-blk"],
            resumed_req_ids=set(),
            new_token_ids=[],
            all_token_ids={},
            new_block_ids=[None],
            num_computed_tokens=[16],
            num_output_tokens=[0],
        )
        meta = sched.build_connector_meta(out)
        assert isinstance(meta, MooncakeStoreConnectorMetadata)
        save_metas = [m for m in meta.requests if m.req_id == "req-inv-blk"]
        assert len(save_metas) == 1
        assert save_metas[0].can_save is True
        assert save_metas[0].token_ids_start == 16
        assert save_metas[0].token_len_chunk == 32
        assert save_metas[0].block_ids == ([9, 10],)
        assert mgr.block_pool.touched[-1] == ["blk-9", "blk-10"]

        # Also verify save_decode_cache=True + new_block_ids does not raise Group count mismatch.
        sched.save_decode_cache = True
        tokens_ext = list(range(48))
        hashes_ext = _make_hashes(tokens_ext, 16)
        req_ext = _mock_req("req-inv-decode", tokens_ext, hashes_ext)
        sched._unfinished_requests["req-inv-decode"] = (req_ext, ([20, 21],))
        sched._unfinished_request_ids.add("req-inv-decode")
        sched._request_trackers["req-inv-decode"] = RequestTracker(
            req_id="req-inv-decode",
            token_len=32,
            allocated_block_ids=([20, 21],),
            num_saved_tokens=32,
            token_ids=list(tokens_ext[:32]),
            prefill_end_tokens=48,
        )
        sched.update_connector_output(KVConnectorOutput(invalid_block_ids={20}))
        dec_tracker = sched._request_trackers["req-inv-decode"]
        assert dec_tracker.token_len == 0
        assert dec_tracker.num_saved_tokens == 0
        assert dec_tracker.allocated_block_ids == ([20, 21],)
        assert dec_tracker.prefill_end_tokens == 48

        out2 = _sched_output(num_scheduled_tokens={"req-inv-decode": 48})
        out2.scheduled_cached_reqs = CachedRequestData(
            req_ids=["req-inv-decode"],
            resumed_req_ids=set(),
            new_token_ids=[],
            all_token_ids={},
            new_block_ids=[([22],)],
            num_computed_tokens=[0],
            num_output_tokens=[0],
        )
        meta2 = sched.build_connector_meta(out2)
        assert isinstance(meta2, MooncakeStoreConnectorMetadata)
        save_metas2 = [m for m in meta2.requests if m.req_id == "req-inv-decode"]
        assert len(save_metas2) == 1
        assert save_metas2[0].can_save is True
        assert save_metas2[0].token_ids_start == 0
        assert save_metas2[0].token_len_chunk == 48
        assert save_metas2[0].block_ids == ([20, 21, 22],)
    finally:
        sched_conn.shutdown()


def test_scheduler_shared_invalid_block_ids_keeps_peer_in_sync(
    monkeypatch, tmp_path
) -> None:
    """When two requests share an invalid block, only vLLM-truncated tokens shrink in RequestTracker."""
    from vllm.v1.outputs import KVConnectorOutput

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
        IluMooncakeStoreConnector,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
        LoadSpec,
        MooncakeStoreConnectorMetadata,
        RequestTracker,
    )

    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    vllm_cfg, kv_cfg, _ = _build_standard_setup("sched-shared-inv", load_async=False)
    sched_conn = IluMooncakeStoreConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    try:
        sched = sched_conn.connector_scheduler
        assert sched is not None

        tokens = list(range(100, 164))
        hashes = _make_hashes(tokens, 16)

        # Two concurrent sync-load requests share prefix blocks [30, 31, 32] (48 cached
        # tokens) and scheduled [48, 64) on blocks 33 / 34. Upstream _handle_invalid_blocks
        # truncates only req-1 to 16 (idx=1 * 16) and reverts req-2 to 48 (waiting on req-1).
        req1 = _mock_req("req-shared-1", tokens, hashes)
        req1.num_computed_tokens = 16
        req2 = _mock_req("req-shared-2", tokens, hashes)
        req2.num_computed_tokens = 48
        # Third shared request with no scheduled tokens (num_computed == tracker.token_len == 48)
        # must keep its tracker and load_spec untouched.
        req3 = _mock_req("req-shared-unchanged", tokens, hashes)
        req3.num_computed_tokens = 48

        sched._unfinished_requests["req-shared-1"] = (req1, ([30, 31, 32, 33],))
        sched._unfinished_requests["req-shared-2"] = (req2, ([30, 31, 32, 34],))
        sched._unfinished_requests["req-shared-unchanged"] = (req3, ([30, 31, 32],))
        sched._unfinished_request_ids.update(
            {"req-shared-1", "req-shared-2", "req-shared-unchanged"}
        )

        sched._request_trackers["req-shared-1"] = RequestTracker(
            req_id="req-shared-1",
            token_len=64,
            allocated_block_ids=([30, 31, 32, 33],),
            num_saved_tokens=48,
            token_ids=list(tokens),
            prefill_end_tokens=64,
        )
        sched._request_trackers["req-shared-2"] = RequestTracker(
            req_id="req-shared-2",
            token_len=64,
            allocated_block_ids=([30, 31, 32, 34],),
            num_saved_tokens=48,
            token_ids=list(tokens),
            prefill_end_tokens=64,
        )
        sched._request_trackers["req-shared-unchanged"] = RequestTracker(
            req_id="req-shared-unchanged",
            token_len=48,
            allocated_block_ids=([30, 31, 32],),
            num_saved_tokens=48,
            token_ids=list(tokens[:48]),
            prefill_end_tokens=64,
        )
        # Fourth tracker missing from _unfinished_requests falls back to first_invalid_idx * block_size.
        sched._request_trackers["req-fallback"] = RequestTracker(
            req_id="req-fallback",
            token_len=48,
            allocated_block_ids=([30, 31, 32],),
            num_saved_tokens=48,
            token_ids=list(tokens[:48]),
            prefill_end_tokens=48,
        )
        for rid in (
            "req-shared-1",
            "req-shared-2",
            "req-shared-unchanged",
            "req-fallback",
        ):
            sched.load_specs[rid] = LoadSpec(0, 48, True, 48)

        sched.update_connector_output(KVConnectorOutput(invalid_block_ids={31, 32}))

        t1 = sched._request_trackers["req-shared-1"]
        assert t1.token_len == 16
        assert t1.num_saved_tokens == 16
        assert t1.token_ids == tokens[:16]
        assert "req-shared-1" not in sched.load_specs

        t2 = sched._request_trackers["req-shared-2"]
        assert t2.token_len == 48
        assert t2.num_saved_tokens == 48
        assert t2.token_ids == tokens[:48]
        assert "req-shared-2" not in sched.load_specs

        t3 = sched._request_trackers["req-shared-unchanged"]
        assert t3.token_len == 48
        assert t3.num_saved_tokens == 48
        assert t3.token_ids == tokens[:48]
        assert "req-shared-unchanged" in sched.load_specs

        tf = sched._request_trackers["req-fallback"]
        assert tf.token_len == 16
        assert tf.num_saved_tokens == 16
        assert tf.token_ids == tokens[:16]
        assert "req-fallback" not in sched.load_specs

        # Next scheduler step: req-shared-1 recomputes [16, 64), req-shared-2 computes [48, 64).
        # Verify saved offsets and KV-event token slices stay aligned with vLLM for both requests.
        out = _sched_output(
            num_scheduled_tokens={"req-shared-1": 48, "req-shared-2": 16}
        )
        out.scheduled_cached_reqs = CachedRequestData(
            req_ids=["req-shared-1", "req-shared-2"],
            resumed_req_ids=set(),
            new_token_ids=[],
            all_token_ids={},
            new_block_ids=[None, None],
            num_computed_tokens=[16, 48],
            num_output_tokens=[0, 0],
        )
        meta = sched.build_connector_meta(out)
        assert isinstance(meta, MooncakeStoreConnectorMetadata)
        metas_by_id = {m.req_id: m for m in meta.requests}
        assert metas_by_id["req-shared-1"].can_save is True
        assert metas_by_id["req-shared-1"].token_ids_start == 16
        assert metas_by_id["req-shared-1"].token_len_chunk == 64
        assert metas_by_id["req-shared-1"].token_ids == tokens[16:64]

        assert metas_by_id["req-shared-2"].can_save is True
        assert metas_by_id["req-shared-2"].token_ids_start == 48
        assert metas_by_id["req-shared-2"].token_len_chunk == 64
        assert metas_by_id["req-shared-2"].token_ids == tokens[48:64]
    finally:
        sched_conn.shutdown()


def test_hybrid_swa_eagle_replay_boundaries_and_shared_prefix_junction() -> None:
    """Hybrid Full(EAGLE) + SWA(non-EAGLE) aligns store boundaries & Marconi junctions."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.coordinator import (
        ExternalCachedBlockPool,
        MooncakeStoreCoordinator,
    )

    mla_spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    swa_spec = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        sliding_window=128,
    )
    groups = [
        KVCacheGroupSpec(["layers.0.attn"], mla_spec, is_eagle_group=True),
        KVCacheGroupSpec(["layers.26.cycle1.attn"], swa_spec, is_eagle_group=False),
    ]

    # 1. Sparse retention_interval=0: replay boundaries must mirror
    # KVCacheCoordinator.get_replay_boundaries (EAGLE shift -1 block).
    coord = MooncakeStoreCoordinator(
        groups,
        scheduler_block_size=64,
        hash_block_size=64,
        use_eagle=True,
        retention_interval=0,
    )
    assert coord.eagle_group_ids == {0}
    assert coord.replay_boundaries(75843) == (75776,)
    assert coord.replay_boundaries(75840) == (75712, 75776)

    def _simulate_store(
        coordinator: MooncakeStoreCoordinator,
        hashes: list[BlockHash],
        prompt_len: int,
        *,
        chunk_tokens: int | None = None,
        shared_prefix_boundary: int = 0,
    ) -> set[tuple[int, bytes]]:
        stored: set[tuple[int, bytes]] = set()
        aligned_end = len(hashes) * 64
        step = chunk_tokens or aligned_end
        start = 0
        while start < aligned_end:
            end = min(aligned_end, start + step)
            masks = coordinator.store_mask(
                end,
                start,
                num_prompt_tokens=prompt_len,
                shared_prefix_boundary=shared_prefix_boundary,
            )
            start_blk = start // 64
            end_blk = end // 64
            for g_idx, mask in enumerate(masks):
                for blk in range(start_blk, end_blk):
                    if mask is None or mask[blk - start_blk]:
                        stored.add((g_idx, bytes(hashes[blk])))
            start = end
        return stored

    # 1a. Non-aligned prompt (643 tokens = 10 full blocks + 3):
    # SWA must save blocks [7, 8] (ending at 576 = 640 - 64), NOT [8, 9].
    toks_a = list(range(643))
    hashes_a = _make_hashes(toks_a, 64)
    masks_a = coord.store_mask(640, 0, num_prompt_tokens=643)
    assert masks_a[0] is None
    assert masks_a[1] == [i in (7, 8) for i in range(10)]

    # Verify both single-shot and chunked prefill (straddling [7, 8] at 512) hit 576.
    for chunk_sz in (None, 256):
        stored = _simulate_store(coord, hashes_a, 643, chunk_tokens=chunk_sz)
        pool = ExternalCachedBlockPool(64, stored)
        # Exact resend (max_length = 640, capped at 643 - 1 aligned = 640):
        _, hit_resend, junc_resend = coord.find_longest_cache_hit_with_junction(
            hashes_a, 640, pool
        )
        assert hit_resend == 576
        assert junc_resend == 0
        # Multi-turn extension (771 tokens sharing first 643):
        ext_hashes = _make_hashes(toks_a + list(range(2000, 2128)), 64)
        _, hit_ext, _ = coord.find_longest_cache_hit_with_junction(
            ext_hashes, 768, pool
        )
        assert hit_ext == 576

    # 1b. Block-aligned prompt (640 tokens = 10 full blocks):
    # SWA must save [6, 7, 8] to cover both exact resend (512) and extension (576).
    toks_aligned = list(range(640))
    hashes_aligned = _make_hashes(toks_aligned, 64)
    masks_aligned = coord.store_mask(640, 0, num_prompt_tokens=640)
    assert masks_aligned[1] == [i in (6, 7, 8) for i in range(10)]
    stored_aligned = _simulate_store(coord, hashes_aligned, 640)
    pool_aligned = ExternalCachedBlockPool(64, stored_aligned)
    # Exact resend: max usable length is align(640 - 1) = 576 -> EAGLE drops to 512.
    _, hit_aligned_resend, _ = coord.find_longest_cache_hit_with_junction(
        hashes_aligned, 576, pool_aligned
    )
    assert hit_aligned_resend == 512
    # Multi-turn extension (704 tokens): Group 0 matches 640 -> EAGLE drops to 576.
    hashes_aligned_ext = _make_hashes(toks_aligned + list(range(3000, 3064)), 64)
    _, hit_aligned_ext, _ = coord.find_longest_cache_hit_with_junction(
        hashes_aligned_ext, 704, pool_aligned
    )
    assert hit_aligned_ext == 576

    # 2. Shared-prefix junction detection (Marconi after GPU eviction):
    # Request B shares first 320 tokens (5 blocks) with Request A, then diverges.
    stored_ab = _simulate_store(coord, hashes_a, 643)
    toks_b = toks_a[:320] + list(range(5000, 5323))
    hashes_b = _make_hashes(toks_b, 64)
    _, hit_b, junc_b = coord.find_longest_cache_hit_with_junction(
        hashes_b, 640, ExternalCachedBlockPool(64, stored_ab)
    )
    assert hit_b == 0
    assert junc_b == 256  # Full hit 320 - 64 (EAGLE drop)

    # Request B stores with shared_prefix_boundary=256 -> pins SWA [2, 3] + tail [7, 8].
    stored_ab |= _simulate_store(
        coord, hashes_b, 643, chunk_tokens=256, shared_prefix_boundary=junc_b
    )
    # Request C sharing the same 320-token prefix hits 256 directly from Mooncake!
    toks_c = toks_a[:320] + list(range(9000, 9323))
    hashes_c = _make_hashes(toks_c, 64)
    _, hit_c, junc_c = coord.find_longest_cache_hit_with_junction(
        hashes_c, 640, ExternalCachedBlockPool(64, stored_ab)
    )
    assert hit_c == 256
    assert junc_c == 0

    # 3. Periodic retention_interval=256: FIRST sibling hits immediately without warmup!
    coord_periodic = MooncakeStoreCoordinator(
        groups,
        scheduler_block_size=64,
        hash_block_size=64,
        use_eagle=True,
        retention_interval=256,
    )
    stored_p = _simulate_store(coord_periodic, hashes_a, 643, chunk_tokens=256)
    # Request B2 shares 384 tokens (6 blocks) -> Full drops to 320, SWA hits period 256!
    toks_b2 = toks_a[:384] + list(range(7000, 7259))
    hashes_b2 = _make_hashes(toks_b2, 64)
    _, hit_b2, junc_b2 = coord_periodic.find_longest_cache_hit_with_junction(
        hashes_b2, 640, ExternalCachedBlockPool(64, stored_p)
    )
    assert hit_b2 == 256
    assert junc_b2 == 320


def test_pp_global_eagle_group_propagation_across_stages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Non-uniform PP propagates global is_eagle_group so rank 0 and owning stages agree."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.coordinator import (
        ExternalCachedBlockPool,
    )
    from vllm_iluvatar.v1.core.kv_cache_utils import KV_CACHE_EAGLE_GROUP_IDS_ATTR

    mla_spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    swa_spec = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        sliding_window=128,
    )
    draft_spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=256, dtype=torch.bfloat16
    )

    # PP0 owns only full layer 0 (not the draft eagle group); PP1 owns full layer 1,
    # SWA loop layer, and draft eagle group 2.
    pp0_cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["model.layers.0.attn"], mla_spec, is_eagle_group=False),
            KVCacheGroupSpec([], swa_spec, is_eagle_group=False),
            KVCacheGroupSpec([], draft_spec, is_eagle_group=False),
        ],
        prefix_cache_retention_interval=0,
    )
    pp1_cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["model.layers.1.attn"], mla_spec, is_eagle_group=False),
            KVCacheGroupSpec(
                ["model.layers.1.cycle1.attn"], swa_spec, is_eagle_group=False
            ),
            KVCacheGroupSpec(["mtp.layers.0.attn"], draft_spec, is_eagle_group=True),
        ],
        prefix_cache_retention_interval=0,
    )
    vllm_cfg_pp0 = _make_vllm_cfg(
        "pp-eagle-prop",
        use_mla=True,
        block_size=64,
        rank=0,
        pp_size=2,
        extra_config={
            "protocol": "tcp",
            "mode": "standalone-store",
            "local_hostname": "127.0.0.1",
            "global_segment_size": 0,
            "local_buffer_size": 0,
        },
    )
    vllm_cfg_pp0.speculative_config = SimpleNamespace(use_eagle_block_drop=lambda: True)
    wrapped = make_get_kv_cache_configs(lambda *_args, **_kw: [pp0_cfg, pp1_cfg])
    configs = wrapped(vllm_cfg_pp0, [{}, {}], [1024, 1024])
    assert getattr(configs[0], KV_CACHE_EAGLE_GROUP_IDS_ATTR) == (2,)
    assert getattr(configs[1], KV_CACHE_EAGLE_GROUP_IDS_ATTR) == (2,)

    cluster = SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    worker_pp0 = IluMooncakeStoreConnector(
        vllm_cfg_pp0, KVConnectorRole.WORKER, configs[0]
    )
    vllm_cfg_pp1 = _make_vllm_cfg(
        "pp-eagle-prop",
        use_mla=True,
        block_size=64,
        rank=1,
        pp_size=2,
        extra_config=vllm_cfg_pp0.kv_transfer_config.kv_connector_extra_config,
    )
    vllm_cfg_pp1.speculative_config = vllm_cfg_pp0.speculative_config
    worker_pp1 = IluMooncakeStoreConnector(
        vllm_cfg_pp1, KVConnectorRole.WORKER, configs[1]
    )
    try:
        assert worker_pp0.connector_worker is not None
        assert worker_pp1.connector_worker is not None
        # Without global propagation, PP0 would see no is_eagle_group and fall back
        # to marking ALL groups {0, 1, 2} as EAGLE!
        assert worker_pp0.connector_worker.coord.eagle_group_ids == {2}
        assert worker_pp1.connector_worker.coord.eagle_group_ids == {2}
        assert worker_pp0.connector_worker.coord.replay_boundaries(643) == (576,)
        assert worker_pp1.connector_worker.coord.replay_boundaries(643) == (576,)

        # 3-group separate-draft hybrid ([Full(non-eagle), SWA(non-eagle), Draft(Full, eagle)]):
        # shared_prefix_boundary must reflect the post-EAGLE-drop Full hit, not pre-drop Group 0.
        coord_3g = worker_pp0.connector_worker.coord
        toks_a = list(range(643))
        hashes_a = _make_hashes(toks_a, 64)
        stored_3g: set[tuple[int, bytes]] = set()
        masks_a = coord_3g.store_mask(640, start_token=0, num_prompt_tokens=643)
        for gid, mask in enumerate(masks_a):
            for idx in range(10):
                if mask is None or mask[idx]:
                    stored_3g.add((gid, bytes(hashes_a[idx])))

        # Exact resend of 643 tokens hits 576 with NO spurious shared_prefix_boundary=640.
        _, hit_resend, junc_resend = coord_3g.find_longest_cache_hit_with_junction(
            hashes_a, 640, ExternalCachedBlockPool(64, stored_3g)
        )
        assert (hit_resend, junc_resend) == (576, 0)

        # Sibling B shares 320 tokens (blocks 0..4): Group 0 hits 320, Draft drops to 256 ->
        # SWA misses (0) and junction must be post-drop 256 (not 320).
        toks_b = toks_a[:320] + list(range(5000, 5323))
        hashes_b = _make_hashes(toks_b, 64)
        _, hit_b, junc_b = coord_3g.find_longest_cache_hit_with_junction(
            hashes_b, 640, ExternalCachedBlockPool(64, stored_3g)
        )
        assert (hit_b, junc_b) == (0, 256)

        # Storing Sibling B with shared_prefix_boundary=256 pins SWA blocks [2, 3],
        # so Sibling C sharing the same 320 tokens hits 256 with junction 0.
        masks_b = coord_3g.store_mask(
            640, start_token=0, num_prompt_tokens=643, shared_prefix_boundary=junc_b
        )
        for gid, mask in enumerate(masks_b):
            for idx in range(10):
                if mask is None or mask[idx]:
                    stored_3g.add((gid, bytes(hashes_b[idx])))
        toks_c = toks_a[:320] + list(range(8000, 8323))
        hashes_c = _make_hashes(toks_c, 64)
        _, hit_c, junc_c = coord_3g.find_longest_cache_hit_with_junction(
            hashes_c, 640, ExternalCachedBlockPool(64, stored_3g)
        )
        assert (hit_c, junc_c) == (256, 0)
    finally:
        worker_pp0.shutdown()
        worker_pp1.shutdown()


# ---------------------------------------------------------------------------
# CoreX GDS (ixfile) Configuration, PP-Weighted Arena, and Env Glue Tests
# ---------------------------------------------------------------------------


def test_gds_config_defaults_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "MOONCAKE_GDS_ENABLE",
        "MOONCAKE_GDS_LIB",
        "MOONCAKE_GDS_ARENA_BYTES",
        "MOONCAKE_GDS_STAGING_BYTES",
        "MOONCAKE_GDS_STRICT_DIRECT",
        "MOONCAKE_GDS_REQUIRE_AVAILABLE",
        "MOONCAKE_GDS_WRITE_THROUGH",
        "MOONCAKE_GDS_READ_WORKERS",
        "MOONCAKE_GDS_WRITE_WORKERS",
        "MOONCAKE_GDS_FSYNC_POLICY",
        "MOONCAKE_GDS_BANDWIDTH_LIMIT_MIBPS",
        "MOONCAKE_GDS_POOL_BYTES",
        "MOONCAKE_ENABLE_OFFLOAD",
        "MOONCAKE_SSD_OFFLOAD_PATH",
    ):
        monkeypatch.delenv(key, raising=False)

    base = IluMooncakeStoreConfig.load({"master_server_address": "127.0.0.1:50051"})
    assert base.enable_gds is False
    assert base.enable_offload is False
    assert build_gds_env(base) == {}

    # enable_gds=True automatically implies enable_offload=True
    cfg = IluMooncakeStoreConfig.load(
        {
            "master_server_address": "127.0.0.1:50051",
            "enable_gds": True,
            "ssd_offload_path": "/data/gds_arena",
            "gds_arena_bytes": "512MiB",
            "gds_staging_bytes": "64MiB",
            "gds_write_through": True,
            "gds_require_available": True,
            "gds_fsync_policy": "periodic",
            "gds_read_workers": 2,
            "gds_write_workers": 1,
        }
    )
    assert cfg.enable_gds is True
    assert cfg.enable_offload is True
    assert cfg.gds_arena_bytes == 512 * 1024 * 1024
    assert cfg.gds_staging_bytes == 64 * 1024 * 1024

    env_map = build_gds_env(cfg)
    assert env_map["MOONCAKE_GDS_ENABLE"] == "1"
    assert (
        env_map["MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR"]
        == "gds_arena_storage_backend"
    )
    assert env_map["MOONCAKE_GDS_STRICT_DIRECT"] == "1"
    assert env_map["MOONCAKE_GDS_REQUIRE_AVAILABLE"] == "1"
    assert env_map["MOONCAKE_GDS_WRITE_THROUGH"] == "1"
    assert env_map["MOONCAKE_GDS_ARENA_BYTES"] == str(512 * 1024 * 1024)
    assert env_map["MOONCAKE_GDS_STAGING_BYTES"] == str(64 * 1024 * 1024)
    assert env_map["MOONCAKE_GDS_FSYNC_POLICY"] == "periodic"

    with pytest.raises(ValueError, match="enable_offload=True"):
        IluMooncakeStoreConfig(enable_gds=True, enable_offload=False)
    with pytest.raises(ValueError, match="gds_fsync_policy"):
        IluMooncakeStoreConfig(
            enable_gds=True, enable_offload=True, gds_fsync_policy="invalid"
        )
    with pytest.raises(ValueError, match="gds_arena_bytes"):
        IluMooncakeStoreConfig(
            enable_gds=True, enable_offload=True, gds_arena_bytes=4097
        )


def test_gds_pp_weighted_arena_sizing_and_setup_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = IluMooncakeStoreConfig.from_dict(
        {
            "master_server_address": "127.0.0.1:50051",
            "enable_gds": True,
            "ssd_offload_path": "/data/gds",
            "gds_write_through": True,
        }
    )
    # DSv4.1 PP8: Stage 1..6 = 210 B/tok, Stage 7 = 630 B/tok (total = 1890 B/tok)
    pool_gds = resolve_pool_gds_bytes({"pool_gds_bytes": "9GiB"})
    assert pool_gds == 9 * 1024**3
    s1 = cfg.resolve_rank_gds_arena_bytes(
        participating_ranks=7,
        contribute_memory=True,
        pool_gds_bytes=pool_gds,
        rank_weight=210.0,
        total_weight=1890.0,
        min_weight=210.0,
    )
    s7 = cfg.resolve_rank_gds_arena_bytes(
        participating_ranks=7,
        contribute_memory=True,
        pool_gds_bytes=pool_gds,
        rank_weight=630.0,
        total_weight=1890.0,
        min_weight=210.0,
    )
    assert s1 % GDS_PAGE_SIZE_BYTES == 0
    assert s7 % GDS_PAGE_SIZE_BYTES == 0
    assert s7 == 3 * s1

    seen_env: dict[str, str | None] = {}

    class _DummyStore:
        def setup(
            self,
            local_hostname: str,
            metadata_server: str,
            global_segment_size: int,
            local_buffer_size: int,
            protocol: str,
            device_name: str,
            master_server_address: str,
            enable_ssd_offload: bool = False,
            ssd_offload_path: str = "",
        ) -> int:
            seen_env["enable"] = os.environ.get("MOONCAKE_GDS_ENABLE")
            seen_env["desc"] = os.environ.get(
                "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR"
            )
            seen_env["arena"] = os.environ.get("MOONCAKE_GDS_ARENA_BYTES")
            seen_env["wt"] = os.environ.get("MOONCAKE_GDS_WRITE_THROUGH")
            assert enable_ssd_offload is True
            assert ssd_offload_path == "/data/gds/rank7"
            return 0

    for k in (
        "MOONCAKE_GDS_ENABLE",
        "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR",
        "MOONCAKE_GDS_ARENA_BYTES",
        "MOONCAKE_GDS_WRITE_THROUGH",
        "MOONCAKE_GDS_STRICT_DIRECT",
        "MOONCAKE_GDS_REQUIRE_AVAILABLE",
    ):
        monkeypatch.delenv(k, raising=False)

    setup_ilu_mooncake_store(
        _DummyStore(),
        cfg,
        "127.0.0.1",
        global_segment_size=64 * 1024 * 1024,
        local_buffer_size=64 * 1024 * 1024,
        rank_ssd_path="/data/gds/rank7",
        rank_gds_arena_bytes=s7,
    )
    assert seen_env == {
        "enable": "1",
        "desc": "gds_arena_storage_backend",
        "arena": str(s7),
        "wt": "1",
    }


# ---------------------------------------------------------------------------
# CoreX GDS / Host-Only Offload Mode Matrix & GDS Config Boundary Tests
# ---------------------------------------------------------------------------

_MOONCAKE_OFFLOAD_ENV_KEYS = (
    "MOONCAKE_CONFIG_PATH",
    "MOONCAKE_MASTER",
    "MOONCAKE_METADATA_SERVER",
    "MOONCAKE_PROTOCOL",
    "MOONCAKE_DEVICE_NAME",
    "MOONCAKE_LOCAL_HOSTNAME",
    "MOONCAKE_REQUESTER_LOCAL_HOSTNAME",
    "MOONCAKE_MODE",
    "MOONCAKE_TENANT_ID",
    "MOONCAKE_GLOBAL_SEGMENT_SIZE",
    "MOONCAKE_LOCAL_BUFFER_SIZE",
    "MOONCAKE_PREFER_ALLOC_IN_SAME_NODE",
    "MOONCAKE_PREFERRED_SEGMENT",
    "MOONCAKE_POOL_DRAM_BYTES",
    "MOONCAKE_POOL_GDS_BYTES",
    "MOONCAKE_ENABLE_OFFLOAD",
    "MOONCAKE_SSD_OFFLOAD_PATH",
    "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR",
    "MOONCAKE_GDS_ENABLE",
    "MOONCAKE_GDS_LIB",
    "MOONCAKE_GDS_ARENA_BYTES",
    "MOONCAKE_GDS_STAGING_BYTES",
    "MOONCAKE_GDS_STRICT_DIRECT",
    "MOONCAKE_GDS_REQUIRE_AVAILABLE",
    "MOONCAKE_GDS_WRITE_THROUGH",
    "MOONCAKE_GDS_READ_WORKERS",
    "MOONCAKE_GDS_WRITE_WORKERS",
    "MOONCAKE_GDS_FSYNC_POLICY",
    "MOONCAKE_GDS_BANDWIDTH_LIMIT_MIBPS",
    "MOONCAKE_GDS_POOL_BYTES",
    "MOONCAKE_GDS_PEER_DIRECT_READ",
)
_OFFLOAD_ENV_SNAPSHOT_KEYS = (
    "MOONCAKE_GDS_ENABLE",
    "MOONCAKE_GDS_WRITE_THROUGH",
    "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR",
    "MOONCAKE_GDS_ARENA_BYTES",
    "MOONCAKE_GDS_STRICT_DIRECT",
    "MOONCAKE_GDS_FSYNC_POLICY",
    "MOONCAKE_GDS_REQUIRE_AVAILABLE",
)


def _clear_offload_env() -> None:
    for key in _MOONCAKE_OFFLOAD_ENV_KEYS:
        os.environ.pop(key, None)


class _EnvSnapshotStore:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def setup(
        self,
        local_hostname: str,
        metadata_server: str,
        global_segment_size: int,
        local_buffer_size: int,
        protocol: str,
        device_name: str,
        master_server_address: str,
        enable_ssd_offload: bool = False,
        ssd_offload_path: str = "",
    ) -> int:
        self.calls.append(
            {
                "local_hostname": local_hostname,
                "global_segment_size": global_segment_size,
                "local_buffer_size": local_buffer_size,
                "enable_ssd_offload": enable_ssd_offload,
                "ssd_offload_path": ssd_offload_path,
                "env": {key: os.environ.get(key) for key in _OFFLOAD_ENV_SNAPSHOT_KEYS},
            }
        )
        return 0


def test_offload_mode_matrix_env_passthrough_and_host_residual_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in _MOONCAKE_OFFLOAD_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    try:
        # M4: no offload -> zero env writes and no offload setup kwargs.
        monkeypatch.setenv("MOONCAKE_GDS_ENABLE", "1")
        monkeypatch.setenv("MOONCAKE_GDS_WRITE_THROUGH", "1")
        monkeypatch.setenv(
            "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR",
            "gds_arena_storage_backend",
        )
        residual = {key: os.environ.get(key) for key in _OFFLOAD_ENV_SNAPSHOT_KEYS}
        m4_store = _EnvSnapshotStore()
        cfg_m4 = IluMooncakeStoreConfig.from_dict(
            {
                "master_server_address": "127.0.0.1:50051",
                "ssd_offload_path": "/data/gds",
            }
        )
        assert cfg_m4.enable_offload is False
        setup_ilu_mooncake_store(m4_store, cfg_m4, "127.0.0.1")
        call = m4_store.calls[-1]
        assert call["enable_ssd_offload"] is False
        assert call["ssd_offload_path"] == ""
        assert call["env"] == residual
        assert (
            IluMooncakeStoreConfig.from_dict(
                {"master_server_address": "127.0.0.1:50051", "protocol": "tcp"}
            ).local_buffer_size
            == 64 * 1024 * 1024
        )
        assert (
            IluMooncakeStoreConfig.from_dict(
                {"master_server_address": "127.0.0.1:50051", "protocol": "rdma"}
            ).local_buffer_size
            == 0
        )
        assert (
            IluMooncakeStoreConfig.from_dict(
                {
                    "master_server_address": "127.0.0.1:50051",
                    "protocol": "tcp",
                    "enable_offload": True,
                }
            ).local_buffer_size
            == 512 * 1024 * 1024
        )

        # M1: write-through GDS overrides a stale disabled host flag.
        _clear_offload_env()
        monkeypatch.setenv("MOONCAKE_GDS_WRITE_THROUGH", "0")
        m1_store = _EnvSnapshotStore()
        cfg_m1 = IluMooncakeStoreConfig.from_dict(
            {
                "master_server_address": "127.0.0.1:50051",
                "enable_gds": True,
                "gds_write_through": True,
                "ssd_offload_path": "/data/gds",
            }
        )
        assert cfg_m1.enable_offload is True
        setup_ilu_mooncake_store(
            m1_store,
            cfg_m1,
            "127.0.0.1",
            global_segment_size=64 * 1024 * 1024,
        )
        call = m1_store.calls[-1]
        assert call["enable_ssd_offload"] is True
        assert call["ssd_offload_path"] == "/data/gds"
        assert call["env"]["MOONCAKE_GDS_ENABLE"] == "1"
        assert call["env"]["MOONCAKE_GDS_WRITE_THROUGH"] == "1"
        assert (
            call["env"]["MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR"]
            == "gds_arena_storage_backend"
        )

        # M2: async offload overrides stale host MOONCAKE_GDS_WRITE_THROUGH=1.
        _clear_offload_env()
        monkeypatch.setenv("MOONCAKE_GDS_WRITE_THROUGH", "1")
        m2_store = _EnvSnapshotStore()
        cfg_m2 = IluMooncakeStoreConfig.from_dict(
            {
                "master_server_address": "127.0.0.1:50051",
                "enable_gds": True,
                "gds_write_through": False,
                "ssd_offload_path": "/data/gds",
            }
        )
        assert cfg_m2.enable_offload is True
        assert cfg_m2.gds_write_through is False
        setup_ilu_mooncake_store(
            m2_store,
            cfg_m2,
            "127.0.0.1",
            global_segment_size=64 * 1024 * 1024,
        )
        call = m2_store.calls[-1]
        assert call["enable_ssd_offload"] is True
        assert call["env"]["MOONCAKE_GDS_ENABLE"] == "1"
        assert call["env"]["MOONCAKE_GDS_WRITE_THROUGH"] == "0"
        assert (
            call["env"]["MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR"]
            == "gds_arena_storage_backend"
        )
        # load() gives host env the highest precedence; setup() must therefore
        # overwrite residual env values explicitly for M2.
        os.environ["MOONCAKE_GDS_WRITE_THROUGH"] = "1"
        loaded = IluMooncakeStoreConfig.load(
            {
                "master_server_address": "127.0.0.1:50051",
                "enable_gds": True,
                "gds_write_through": False,
            }
        )
        assert loaded.gds_write_through is True

        # M3: host-only offload forces GDS off and forwards the arena backend.
        _clear_offload_env()
        monkeypatch.setenv("MOONCAKE_GDS_ENABLE", "1")
        monkeypatch.setenv("MOONCAKE_GDS_WRITE_THROUGH", "1")
        m3_store = _EnvSnapshotStore()
        cfg_m3 = IluMooncakeStoreConfig.from_dict(
            {
                "master_server_address": "127.0.0.1:50051",
                "enable_gds": False,
                "enable_offload": True,
                "ssd_offload_path": "/data/gds",
                "offload_storage_backend_descriptor": "gds_arena_storage_backend",
                "gds_arena_bytes": "512MiB",
                "gds_strict_direct": False,
                "gds_fsync_policy": "periodic",
            }
        )
        assert cfg_m3.enable_gds is False
        assert cfg_m3.enable_offload is True
        assert build_gds_env(cfg_m3) == {}
        setup_ilu_mooncake_store(
            m3_store,
            cfg_m3,
            "127.0.0.1",
            global_segment_size=64 * 1024 * 1024,
        )
        call = m3_store.calls[-1]
        assert call["enable_ssd_offload"] is True
        assert call["ssd_offload_path"] == "/data/gds"
        assert call["env"] == {
            "MOONCAKE_GDS_ENABLE": "0",
            "MOONCAKE_GDS_WRITE_THROUGH": "0",
            "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR": "gds_arena_storage_backend",
            "MOONCAKE_GDS_ARENA_BYTES": str(512 * 1024 * 1024),
            "MOONCAKE_GDS_STRICT_DIRECT": "0",
            "MOONCAKE_GDS_FSYNC_POLICY": "periodic",
            "MOONCAKE_GDS_REQUIRE_AVAILABLE": None,
        }

        # M3 without an explicit descriptor keeps the host descriptor untouched.
        _clear_offload_env()
        monkeypatch.setenv(
            "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR", "custom_backend"
        )
        m3_host_store = _EnvSnapshotStore()
        cfg_m3_host_desc = IluMooncakeStoreConfig.from_dict(
            {
                "master_server_address": "127.0.0.1:50051",
                "enable_gds": False,
                "enable_offload": True,
                "ssd_offload_path": "/data/gds",
                "gds_arena_bytes": "512MiB",
            }
        )
        assert build_gds_env(cfg_m3_host_desc) == {}
        setup_ilu_mooncake_store(
            m3_host_store,
            cfg_m3_host_desc,
            "127.0.0.1",
            global_segment_size=64 * 1024 * 1024,
        )
        call = m3_host_store.calls[-1]
        assert call["env"]["MOONCAKE_GDS_ENABLE"] == "0"
        assert call["env"]["MOONCAKE_GDS_WRITE_THROUGH"] == "0"
        assert (
            call["env"]["MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR"]
            == "custom_backend"
        )
        assert call["env"]["MOONCAKE_GDS_ARENA_BYTES"] is None

        _clear_offload_env()
        monkeypatch.setenv(
            "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR",
            "gds_arena_storage_backend",
        )
        loaded_m3 = IluMooncakeStoreConfig.load(
            {"master_server_address": "127.0.0.1:50051", "enable_offload": True}
        )
        assert (
            loaded_m3.offload_storage_backend_descriptor == "gds_arena_storage_backend"
        )
    finally:
        _clear_offload_env()


class _HostnameStore:
    def __init__(self, hostname: str) -> None:
        self._hostname = hostname
        self.closed = False

    def setup(self, *args: Any, **kwargs: Any) -> int:
        return 0

    def get_hostname(self) -> str:
        return self._hostname

    def close(self) -> int:
        self.closed = True
        return 0


class _NoHostnameStore:
    def setup(self, *args: Any, **kwargs: Any) -> int:
        return 0

    def close(self) -> int:
        return 0


def test_tcp_preferred_segment_auto_pin_and_rdma_same_node(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.worker import (
        IluMooncakeStoreWorker,
    )

    for key in _MOONCAKE_OFFLOAD_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("vllm.envs.VLLM_RPC_BASE_PATH", str(tmp_path), raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    _, kv_cfg, _ = _build_standard_setup("tcp-pin")
    tcp_base = {
        "master_server_address": "127.0.0.1:50051",
        "metadata_server": "P2PHANDSHAKE",
        "protocol": "tcp",
        "local_hostname": "127.0.0.1",
        "cpu_bytes_to_use": "64MiB",
    }
    workers: list[Any] = []
    try:

        def build_worker(extra_config: dict[str, Any], store: Any) -> Any:
            worker = IluMooncakeStoreWorker(
                _make_vllm_cfg("tcp-pin", extra_config=extra_config),
                kv_cfg,
                store_factory=lambda: store,
                replicate_config_factory=FakeReplicateConfig,
            )
            workers.append(worker)
            return worker

        w = build_worker(dict(tcp_base), _HostnameStore("  127.0.0.1:43210  "))
        assert w.preferred_segment == "127.0.0.1:43210"
        assert w.store_replicate_config.preferred_segment == "127.0.0.1:43210"
        assert w.store_replicate_config.prefer_alloc_in_same_node is False

        w = build_worker(
            {**tcp_base, "preferred_segment": "127.0.0.1:9999"},
            _HostnameStore("127.0.0.1:43210"),
        )
        assert w.preferred_segment == "127.0.0.1:9999"
        assert w.store_replicate_config.preferred_segment == "127.0.0.1:9999"

        w = build_worker(dict(tcp_base), _NoHostnameStore())
        assert w.preferred_segment is None
        assert w.store_replicate_config.preferred_segment == ""
        assert w.store_replicate_config.prefer_alloc_in_same_node is False

        w = build_worker(
            {**tcp_base, "mode": "standalone-store", "global_segment_size": 0},
            _HostnameStore("127.0.0.1:43210"),
        )
        assert w.preferred_segment is None
        assert w.store_replicate_config.preferred_segment == ""

        w = build_worker(
            {**tcp_base, "contribute_memory": False},
            _HostnameStore("127.0.0.1:43210"),
        )
        assert w.preferred_segment is None

        w = build_worker(
            {
                "master_server_address": "127.0.0.1:50051",
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "rdma",
                "local_hostname": "198.51.100.10",
                "cpu_bytes_to_use": "64MiB",
                "device_name": "mlx5_2",
            },
            _NoHostnameStore(),
        )
        assert w.preferred_segment is None
        assert w.store_replicate_config.preferred_segment == ""
        assert w.store_replicate_config.prefer_alloc_in_same_node is True
    finally:
        for worker in workers:
            worker.close()


@pytest.mark.parametrize(
    ("field_name", "kwargs"),
    [
        ("gds_read_workers", {"gds_read_workers": 33}),
        ("gds_read_workers", {"gds_read_workers": -1}),
        ("gds_write_workers", {"gds_write_workers": 17}),
        ("gds_write_workers", {"gds_write_workers": -1}),
        ("gds_staging_bytes", {"gds_staging_bytes": 4097}),
        ("gds_staging_bytes", {"gds_staging_bytes": 8192}),
        ("gds_staging_bytes", {"gds_staging_bytes": 1024**3 + 4096}),
        ("gds_arena_bytes", {"gds_arena_bytes": 4 * 1024**2 - 4096}),
        ("gds_arena_bytes", {"gds_arena_bytes": 4 * 1024**2 - 1}),
        (
            "gds_arena_bytes",
            {"gds_arena_bytes": 64 * 1024**2, "gds_staging_bytes": 128 * 1024**2},
        ),
    ],
)
def test_gds_config_boundary_validation_failures(
    field_name: str, kwargs: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match=field_name):
        IluMooncakeStoreConfig(enable_gds=True, enable_offload=True, **kwargs)


def test_gds_config_accepts_boundary_values_and_rejects_small_pool() -> None:
    cfg = IluMooncakeStoreConfig(
        enable_gds=True,
        enable_offload=True,
        gds_read_workers=32,
        gds_write_workers=16,
        gds_staging_bytes=(32 + 16) * GDS_PAGE_SIZE_BYTES,
        gds_arena_bytes=4 * 1024**2,
        gds_fsync_policy="batch",
    )
    assert cfg.gds_staging_bytes == 48 * GDS_PAGE_SIZE_BYTES
    assert (
        IluMooncakeStoreConfig(
            enable_gds=True,
            enable_offload=True,
            gds_arena_bytes=64 * 1024**2,
        ).gds_arena_bytes
        == 64 * 1024**2
    )

    m2 = IluMooncakeStoreConfig.from_dict(
        {
            "master_server_address": "127.0.0.1:50051",
            "enable_gds": True,
            "gds_staging_bytes": "64MiB",
        }
    )
    with pytest.raises(ValueError, match="pool_gds_bytes"):
        m2.resolve_rank_gds_arena_bytes(
            participating_ranks=7,
            contribute_memory=True,
            pool_gds_bytes=16 * 1024**2,
        )
    with pytest.raises(ValueError, match="pool_gds_bytes"):
        m2.resolve_rank_gds_arena_bytes(
            participating_ranks=7,
            contribute_memory=True,
            pool_gds_bytes=8 * 1024**2,
            rank_weight=210.0,
            total_weight=1890.0,
            min_weight=210.0,
        )
    assert (
        m2.resolve_rank_gds_arena_bytes(
            participating_ranks=7,
            contribute_memory=True,
            pool_gds_bytes=28 * 1024**2,
        )
        == 4 * 1024**2
    )

    m3 = IluMooncakeStoreConfig.from_dict(
        {
            "master_server_address": "127.0.0.1:50051",
            "enable_gds": False,
            "enable_offload": True,
            "offload_storage_backend_descriptor": "gds_arena_storage_backend",
            "gds_arena_bytes": "128MiB",
        }
    )
    assert (
        m3.resolve_rank_gds_arena_bytes(participating_ranks=2, contribute_memory=True)
        == 128 * 1024**2
    )
    assert (
        m3.resolve_rank_gds_arena_bytes(
            participating_ranks=2,
            contribute_memory=True,
            pool_gds_bytes=256 * 1024**2,
        )
        == 128 * 1024**2
    )
    assert (
        m3.resolve_rank_gds_arena_bytes(participating_ranks=2, contribute_memory=False)
        == 0
    )

    m4 = IluMooncakeStoreConfig.from_dict(
        {
            "master_server_address": "127.0.0.1:50051",
            "enable_gds": False,
            "enable_offload": False,
            "gds_arena_bytes": "128MiB",
        }
    )
    assert (
        m4.resolve_rank_gds_arena_bytes(participating_ranks=2, contribute_memory=True)
        == 0
    )


def test_gds_pool_staging_validation_and_env_sanitization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.config import (
        build_offload_env,
    )

    # P1-2: pool_gds_bytes >= 64 MiB per rank must also satisfy >= effective staging.
    big_staging = IluMooncakeStoreConfig.from_dict(
        {
            "master_server_address": "127.0.0.1:50051",
            "enable_gds": True,
            "gds_staging_bytes": "256MiB",
        }
    )
    with pytest.raises(ValueError, match="gds_staging_bytes"):
        big_staging.resolve_rank_gds_arena_bytes(
            participating_ranks=2,
            contribute_memory=True,
            pool_gds_bytes=256 * 1024**2,
        )

    # P1-3: stale "0"/empty host env keys are overwritten with valid Mooncake defaults.
    _clear_offload_env()
    try:
        monkeypatch.setenv("MOONCAKE_GDS_READ_WORKERS", "0")
        monkeypatch.setenv("MOONCAKE_GDS_WRITE_WORKERS", "0")
        monkeypatch.setenv("MOONCAKE_GDS_STAGING_BYTES", "0")
        monkeypatch.setenv("MOONCAKE_GDS_FSYNC_POLICY", "")
        env_m2 = build_gds_env(
            IluMooncakeStoreConfig.from_dict(
                {
                    "master_server_address": "127.0.0.1:50051",
                    "enable_gds": True,
                    "gds_write_through": False,
                }
            )
        )
        assert env_m2["MOONCAKE_GDS_READ_WORKERS"] == "2"
        assert env_m2["MOONCAKE_GDS_WRITE_WORKERS"] == "1"
        assert env_m2["MOONCAKE_GDS_STAGING_BYTES"] == str(64 * 1024**2)
        assert env_m2["MOONCAKE_GDS_FSYNC_POLICY"] == "batch"

        env_m3 = build_offload_env(
            IluMooncakeStoreConfig.from_dict(
                {
                    "master_server_address": "127.0.0.1:50051",
                    "enable_gds": False,
                    "enable_offload": True,
                    "offload_storage_backend_descriptor": "gds_arena_storage_backend",
                }
            )
        )
        assert env_m3["MOONCAKE_GDS_READ_WORKERS"] == "2"
        assert env_m3["MOONCAKE_GDS_WRITE_WORKERS"] == "1"
        assert env_m3["MOONCAKE_GDS_STAGING_BYTES"] == str(64 * 1024**2)
        assert env_m3["MOONCAKE_GDS_FSYNC_POLICY"] == "batch"
    finally:
        _clear_offload_env()


def test_mla_tp_load_config(monkeypatch):
    key = "MOONCAKE_MLA_TP_ALLGATHER_LOAD"
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    monkeypatch.delenv(key, raising=False)
    assert not IluMooncakeStoreConfig().mla_tp_allgather_load
    assert not IluMooncakeStoreConfig.load({"protocol": "tcp"}).mla_tp_allgather_load
    assert IluMooncakeStoreConfig.load(
        {"mla_tp_allgather_load": True}
    ).mla_tp_allgather_load
    monkeypatch.setenv(key, "1")
    assert IluMooncakeStoreConfig.load(
        {"mla_tp_allgather_load": False}
    ).mla_tp_allgather_load
    monkeypatch.setenv(key, "0")
    assert not IluMooncakeStoreConfig.load(
        {"mla_tp_allgather_load": True}
    ).mla_tp_allgather_load


def test_gds_read_coalesce_gap_config(monkeypatch, tmp_path):
    gap_key = "MOONCAKE_GDS_READ_COALESCE_GAP_BYTES"
    for key in (
        "MOONCAKE_GDS_ENABLE",
        "MOONCAKE_CONFIG_PATH",
        gap_key,
    ):
        monkeypatch.delenv(key, raising=False)
    config = {"enable_gds": True, "ssd_offload_path": str(tmp_path)}
    defaults = IluMooncakeStoreConfig.load(config)
    assert defaults.gds_read_coalesce_gap_bytes is None
    assert gap_key not in build_gds_env(defaults)

    path = tmp_path / "mooncake.json"
    path.write_text('{"gds_read_coalesce_gap_bytes": 0}', encoding="utf-8")
    config["mooncake_config_path"] = str(path)
    assert build_gds_env(IluMooncakeStoreConfig.load(config))[gap_key] == "0"
    config["mooncake_config"] = {"gds_read_coalesce_gap_bytes": "64KiB"}
    assert build_gds_env(IluMooncakeStoreConfig.load(config))[gap_key] == "65536"
    config["gds_read_coalesce_gap_bytes"] = 0
    assert build_gds_env(IluMooncakeStoreConfig.load(config))[gap_key] == "0"
    monkeypatch.setenv(gap_key, "65536")
    assert build_gds_env(IluMooncakeStoreConfig.load(config))[gap_key] == "65536"
    config["gds_read_coalesce_gap_bytes"] = 65536
    monkeypatch.setenv(gap_key, "0")
    assert build_gds_env(IluMooncakeStoreConfig.load(config))[gap_key] == "0"

    for invalid in ("", " ", "-4096", "4097", "4096.5"):
        monkeypatch.setenv(gap_key, invalid)
        with pytest.raises(ValueError, match="gds_read_coalesce_gap_bytes"):
            IluMooncakeStoreConfig.load(config)


@pytest.mark.parametrize("external", [None, "0", "65536"])
@pytest.mark.parametrize("first_gap", [None, 0, 65536])
def test_gds_read_coalesce_gap_env_at_consecutive_setups(
    monkeypatch, tmp_path, external, first_gap
):
    gap_key = "MOONCAKE_GDS_READ_COALESCE_GAP_BYTES"
    monkeypatch.delenv(gap_key, raising=False)
    if external is not None:
        monkeypatch.setenv(gap_key, external)

    captured = []

    class Store:
        def setup(self, *args, enable_ssd_offload=False, **kwargs):
            assert enable_ssd_offload
            captured.append(os.getenv(gap_key))
            return 0

    # Track setup's other environment variables for fixture cleanup.
    config = IluMooncakeStoreConfig(
        enable_gds=True,
        enable_offload=True,
        ssd_offload_path=str(tmp_path),
        global_segment_size=64 * 1024**2,
        gds_read_coalesce_gap_bytes=first_gap,
    )
    for key in build_gds_env(config).keys() - {gap_key}:
        monkeypatch.setenv(key, "")
    setup_ilu_mooncake_store(Store(), config, "localhost")
    assert os.getenv(gap_key) == external
    second = IluMooncakeStoreConfig.load(
        {
            "enable_offload": True,
            "ssd_offload_path": str(tmp_path),
            "mooncake_config": {"gds_read_coalesce_gap_bytes": None},
        },
        ignore_env_path=True,
    )
    assert second.gds_read_coalesce_gap_bytes == (
        None if external is None else int(external)
    )
    setup_ilu_mooncake_store(Store(), second, "localhost")
    assert captured == [
        external if first_gap is None else str(first_gap),
        external,
    ]
    assert os.getenv(gap_key) == external


@pytest.mark.parametrize(
    ("tp_size", "mla", "gds", "enabled", "replicated", "load_async", "expected"),
    [
        (1, True, True, True, True, True, False),
        (2, False, True, True, True, True, False),
        (4, True, True, False, True, True, False),
        (4, True, False, True, True, True, False),
        (4, True, True, True, False, True, False),
        (2, True, True, True, True, False, False),
        (2, True, True, True, True, True, True),
        (4, True, True, True, True, True, True),
    ],
)
def test_mla_tp_load_fast_path_gate(
    tp_size, mla, gds, enabled, replicated, load_async, expected
):
    worker = object.__new__(mooncake_worker.IluMooncakeStoreWorker)
    worker.tp_size, worker.use_mla, worker._gds_enabled = tp_size, mla, gds
    worker.load_async = load_async
    worker.pcp_size = worker.dcp_size = 1
    worker.store_config = IluMooncakeStoreConfig(mla_tp_allgather_load=enabled)
    worker._kv_cache_groups = [
        SimpleNamespace(
            kv_cache_spec=MLAAttentionSpec(
                block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
            )
        )
    ]
    worker._group_tp_replication_factors = (tp_size if replicated else 1,)
    worker.token_dbs = [
        SimpleNamespace(
            store_layout=GroupStoreLayout(KeyMetadata("mla", 0, 0, 0, 0), 16, 16)
        )
    ]
    assert worker._can_gather_mla_tp_load() == expected


def test_mooncake_get_mem_pool_context(monkeypatch):
    worker = object.__new__(mooncake_worker.IluMooncakeStoreWorker)
    worker._mem_pool = None
    assert worker.get_mem_pool_context() is None
    pool_context = object()
    worker._mem_pool = object()

    def use_mem_pool(pool):
        assert pool is worker._mem_pool
        return pool_context

    monkeypatch.setattr(torch.cuda, "use_mem_pool", use_mem_pool)
    assert worker.get_mem_pool_context() is pool_context


def _register_mla_gloo_worker(
    rank, tp_size, kv_cfg, caches, forward_context=None, case="same"
):
    cfg = _make_vllm_cfg("mla-gloo", use_mla=True, rank=7 * tp_size + rank, pp_size=8)
    cfg.parallel_config.tensor_parallel_size = tp_size
    cfg.parallel_config.world_size = 8 * tp_size
    cfg.compilation_config.static_forward_context = forward_context or {}
    cfg.kv_transfer_config.kv_connector_extra_config["cpu_bytes_to_use"] = "1GiB"
    cfg.kv_transfer_config.kv_connector_extra_config["load_async"] = not (
        rank == 1 and case == "sync"
    )
    cluster = SharedDRAMCluster()
    worker = mooncake_worker.IluMooncakeStoreWorker(
        cfg,
        kv_cfg,
        store_factory=lambda: FakeMooncakeClient(cluster),
        replicate_config_factory=FakeReplicateConfig,
    )
    worker._gds_enabled = True
    # Register real tensor storage and layout. Stand in for CUDA residency so
    # the CPU test can exercise the same gate and byte views.
    plan = mooncake_worker.plan_group_store_regions

    def plan_with_test_storage(*args, storage_by_addr, **kwargs):
        result = plan(*args, **kwargs, storage_by_addr=storage_by_addr)
        if case.startswith("tenant-"):
            # Use the same Store key and object size in every tenant, with
            # different payloads for the two tenant identities.
            block_hash = _make_hashes(list(range(16)), 16)[0]
            db = worker.token_dbs[0]
            key = db.store_layout.key_for(0, block_hash)
            payload = b"A" if worker.store_config.tenant_id == "tenant-a" else b"B"
            cluster.objects[key] = payload * (
                2 * kv_cfg.kv_cache_groups[0].kv_cache_spec.page_size_bytes
            )
        if storage_by_addr and not (rank == 1 and case == "cpu_storage"):
            for address, storage in storage_by_addr.items():
                storage_by_addr[address] = SimpleNamespace(
                    device=SimpleNamespace(type="cuda", index=worker.device_index),
                    backing=storage,
                )
        return result

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mooncake_worker, "plan_group_store_regions", plan_with_test_storage)
        mp.setattr(
            mooncake_worker,
            "region_byte_view",
            lambda region, storage, blocks: mla_tp_load.region_byte_view(
                region, storage.backing, blocks
            ),
        )
        try:
            worker.register_kv_caches(caches)
        except Exception:
            worker.close()
            raise
    assert worker.pp_rank == 7
    return worker


def _check_mla_gloo_dsv41_tail(tp):
    # Two main/indexer pairs with different block geometries on the PP tail.
    blocks = 6
    groups, main_layers, indexer_layers = [], [], []
    for pos, ratio, index_block_size in ((0, 1, 256), (1, 2, 512)):
        fmt, rows, payload_b, _, main, idx = _make_dsv41_specs(
            "i4g32", tokens_per_state=ratio, idx_block_size=index_block_size
        )
        layer = f"model.layers.{36 + pos}.attn"
        indexer = f"{layer}.indexer.k_cache"
        main_layers.append(layer)
        indexer_layers.append(indexer)
        groups.extend(
            (
                KVCacheGroupSpec([layer], main),
                KVCacheGroupSpec([indexer], idx),
            )
        )

    stride = 3 * PAYLOAD_PAGE_BYTES
    assert all(
        g.kv_cache_spec.page_size_bytes == idx.page_size_bytes for g in groups[1::2]
    )
    kv_cfg = KVCacheConfig(
        num_blocks=blocks,
        kv_cache_groups=[KVCacheGroupSpec([], groups[0].kv_cache_spec), *groups],
        kv_cache_tensors=[
            KVCacheTensor(
                size=blocks * stride,
                layers=main_layers,
                layer_stride=PAYLOAD_PAGE_BYTES,
                block_stride=stride,
                offset=0,
            ),
            KVCacheTensor(
                size=blocks * stride,
                layers=indexer_layers,
                layer_stride=idx.page_size_bytes,
                block_stride=stride,
                offset=2 * PAYLOAD_PAGE_BYTES,
            ),
        ],
    )
    setattr(
        kv_cfg, STORE_GROUP_PP_OWNERS_ATTR, ((1, 2), (5, 6, 7), (5, 6, 7), (7,), (7,))
    )
    caches, fwd_context, _main_state, _idx_state = _alloc_dsv41_paired_kv(
        kv_cfg, fmt, rows, payload_b, idx, main_layers, indexer_layers, stride
    )
    bad_context = dict(fwd_context)
    if tp.rank_in_group == 1:
        del bad_context[indexer_layers[-1]]
    with pytest.raises(
        RuntimeError, match=r"registration failed on ranks \[1\]"
    ) as exc:
        _register_mla_gloo_worker(
            tp.rank_in_group, tp.world_size, kv_cfg, caches, bad_context
        )
    if tp.rank_in_group == 1:
        assert "missing paired kv_cache_scales tensor" in str(exc.value.__cause__)
    worker = _register_mla_gloo_worker(
        tp.rank_in_group, tp.world_size, kv_cfg, caches, fwd_context
    )
    try:
        assert len(worker._mla_group_views) == 5
        assert not worker._mla_group_views[0]
        slots = []
        references = []
        for gid, group in enumerate(groups, start=1):
            (layer,) = group.layer_names
            payload = caches[layer]
            scale = fwd_context[layer].kv_cache_scales
            assert scale.dtype == (
                torch.float32 if layer.endswith("k_cache") else torch.float16
            )
            assert [r.plane for r in worker.token_dbs[gid].store_layout.regions] == [
                "payload",
                "index_scale" if scale.dtype == torch.float32 else "main_scale",
            ]
            for plane, tensor in enumerate((payload, scale)):
                expected = (
                    torch.arange(tensor.numel()).reshape(tensor.shape) % 127
                    + gid * 3
                    + plane
                ).to(tensor.dtype)
                references.append((tensor, expected))
                for block in range(blocks):
                    if (block - gid) % tp.world_size == tp.rank_in_group:
                        tensor[block].copy_(expected[block])
            slots.extend(
                (gid, (bid - gid) % tp.world_size, bid) for bid in range(blocks)
            )
        assert mla_tp_load.rebuild_mla_kv(tp, slots, worker._mla_group_views)
        for actual, expected in references:
            assert torch.equal(
                actual.contiguous().view(torch.uint8),
                expected.contiguous().view(torch.uint8),
            )
    finally:
        worker.close()


def _check_mla_gloo_multiple_windows(tp):
    row_bytes = 4 * 1024**2
    blocks = 64 * 1024**2 // row_bytes + 1
    assert blocks * row_bytes > 64 * 1024**2
    view = torch.zeros((blocks, row_bytes), dtype=torch.uint8)
    slots = [(0, bid % tp.world_size, bid) for bid in range(blocks)]
    for _, owner, block in slots:
        if owner == tp.rank_in_group:
            view[block].fill_(block + 1)
    gather = torch.distributed.all_gather_into_tensor
    windows = []

    def timed_gather(out, inp, **kwargs):
        windows.append(out.numel())
        return gather(out, inp, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.distributed, "all_gather_into_tensor", timed_gather)
        assert mla_tp_load.rebuild_mla_kv(tp, slots, [(view,)])
    assert windows == [64 * 1024**2, tp.world_size * row_bytes]
    assert torch.equal(
        view, torch.arange(1, blocks + 1, dtype=torch.uint8)[:, None].expand_as(view)
    )


def _check_mla_gloo_fallback(worker, tp, caches, case):
    req = mooncake_layout.ReqMeta(
        "fallback",
        16,
        ([1], [2]),
        _make_hashes(list(range(16)), 16),
        load_spec=mooncake_layout.LoadSpec(0, 16, True),
    )
    expected = {
        name: (torch.arange(16 * 64 * 2) + 43 * idx).to(torch.uint8)
        for idx, name in enumerate(caches, start=1)
    }
    for group, db in zip(worker._kv_cache_groups, worker.token_dbs, strict=True):
        key = db.store_layout.key_for(0, req.block_hashes[0])
        worker.store.cluster.objects[key] = b"".join(
            bytes(expected[name].tolist()) for name in group.layer_names
        )
    meta = mooncake_layout.MooncakeStoreConnectorMetadata(set(), set())
    meta.add_request(req)
    code = {
        "transfer-fallback": -800,
        "sync-fatal-fallback": -802,
        "internal-fatal-fallback": -1,
    }.get(case)
    fatal = case in ("sync-fatal-fallback", "internal-fatal-fallback")
    failed_read = case == "short-fallback" or code is not None
    release = threading.Event()
    if tp.rank_in_group == 1 and failed_read:

        def bad_read(keys, addrs, sizes):
            assert release.wait(timeout=10)
            if code is not None:
                return [code] * len(keys)
            return [sum(row) - 1 for row in sizes]

        for receiver in worker.kv_recv_threads:
            receiver._batch_get = bad_read
    try:
        worker.start_load_kv(meta)
    finally:
        release.set()
    worker.recv_request_queue.join()
    poll = mooncake_layout.MooncakeStoreConnectorMetadata(set(), set())
    if fatal:
        assert worker._ordinary_load_pending
        with pytest.raises(RuntimeError, match="could not fence KV page access"):
            worker.start_load_kv(poll)
        assert worker._mla_load_fatal
        assert not worker.get_transfer_results(set(), meta).finished_recving
        return
    worker.start_load_kv(poll)
    assert not worker._mla_load_fatal
    done = worker.get_transfer_results(set(), meta)
    assert done.finished_recving == {req.req_id}
    assert done.failed_recving == (
        {req.req_id} if failed_read and tp.rank_in_group == 1 else set()
    )
    assert not worker.get_block_ids_with_load_errors()
    for group, (block,) in zip(worker._kv_cache_groups, req.block_ids, strict=True):
        for name in group.layer_names:
            if not (failed_read and tp.rank_in_group == 1):
                assert torch.equal(
                    caches[name][block].view(torch.uint8).flatten(), expected[name]
                )
            assert not torch.count_nonzero(caches[name][0])

    output = KVConnectorOutput(
        finished_recving=done.finished_recving, failed_recving=done.failed_recving
    )
    outputs = [None] * tp.world_size
    torch.distributed.all_gather_object(outputs, output, group=tp.cpu_group)
    aggregator = KVOutputAggregator(expected_finished_count=tp.world_size)
    for index, result in enumerate(outputs, start=1):
        merged = aggregator.aggregate(
            [
                ModelRunnerOutput(
                    req_ids=[], req_id_to_index={}, kv_connector_output=result
                )
            ]
        )
        assert merged.kv_connector_output.finished_recving == (
            {req.req_id} if index == tp.world_size else None
        )
        assert merged.kv_connector_output.failed_recving == (
            {req.req_id} if failed_read and index == tp.world_size else set()
        )


def _mla_gloo_rank(rank, tp_size, rendezvous):
    dist = torch.distributed
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=tp_size,
        timeout=timedelta(seconds=15),
    )
    tp = SimpleNamespace(
        rank_in_group=rank,
        world_size=tp_size,
        cpu_group=dist.group.WORLD,
        device_group=dist.group.WORLD,
    )
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mooncake_worker, "get_tp_group", lambda: tp)
            for case in (
                "same",
                "env",
                "sync",
                "missing",
                "width",
                "empty",
                "order",
                "mask",
                "normalized-tenant",
                "tenant-fallback",
                "tenant-allgather",
                "cpu_storage",
                "short-fallback",
                "transfer-fallback",
                "sync-fatal-fallback",
                "internal-fatal-fallback",
            ):
                different_tenant = case.startswith("tenant-")
                if case == "normalized-tenant" or different_tenant:
                    mp.setenv(
                        "MOONCAKE_TENANT_ID",
                        " tenant-b "
                        if rank == 1 and different_tenant
                        else " tenant-a "
                        if rank == 1
                        else "tenant-a",
                    )
                else:
                    mp.delenv("MOONCAKE_TENANT_ID", raising=False)
                mp.setenv(
                    "MOONCAKE_MLA_TP_ALLGATHER_LOAD",
                    "0"
                    if case == "tenant-fallback"
                    or rank == 1
                    and (case == "env" or case.endswith("-fallback"))
                    else "1",
                )
                width = 32 if rank == 1 and case == "width" else 64
                spec = MLAAttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=width, dtype=torch.bfloat16
                )
                if case == "mask":
                    spec = SlidingWindowMLASpec(
                        block_size=16,
                        num_kv_heads=1,
                        head_size=width,
                        dtype=torch.bfloat16,
                        sliding_window=32 if rank == 1 else 64,
                    )
                layers = ["a", "b", "c"]
                if rank == 1 and case == "order":
                    layers.reverse()
                kv_cfg = KVCacheConfig(
                    num_blocks=4,
                    kv_cache_tensors=[],
                    kv_cache_groups=[
                        KVCacheGroupSpec(layers[:2], spec),
                        KVCacheGroupSpec(layers[2:], spec),
                    ],
                )
                caches = {
                    name: torch.zeros(4, 16, width, dtype=torch.bfloat16)
                    for name in layers
                }
                if rank == 1 and case in ("missing", "empty"):
                    del caches["a" if case == "missing" else "c"]
                if different_tenant or case in (
                    "sync",
                    "missing",
                    "width",
                    "empty",
                    "order",
                    "mask",
                ):
                    with pytest.raises(RuntimeError, match="TP ranks disagree"):
                        _register_mla_gloo_worker(
                            rank, tp_size, kv_cfg, caches, case=case
                        )
                    continue
                worker = _register_mla_gloo_worker(
                    rank, tp_size, kv_cfg, caches, case=case
                )
                try:
                    assert bool(worker._mla_group_views) == (
                        case in ("same", "normalized-tenant")
                    ), (
                        rank,
                        case,
                    )
                    if not worker._mla_group_views:
                        _check_mla_gloo_fallback(worker, tp, caches, case)
                finally:
                    worker.close()
            if tp_size == 2:
                mp.setenv("MOONCAKE_MLA_TP_ALLGATHER_LOAD", "1")
                _check_mla_gloo_dsv41_tail(tp)
                _check_mla_gloo_multiple_windows(tp)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tp_size", [2, 4])
def test_mla_tp_registration_and_rebuild_with_real_gloo(tp_size, tmp_path):
    assert torch.distributed.is_gloo_available()
    torch.multiprocessing.spawn(
        _mla_gloo_rank,
        args=(tp_size, (tmp_path / "gloo-rendezvous").as_uri()),
        nprocs=tp_size,
        join=True,
    )


def test_logical_store_tp_single_rank_missing_scale_exits_symmetrically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1 import (
        logical_kv_capability as logical_cap,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
        layout as mooncake_layout,
    )

    spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.uint8,
        tokens_per_state=1,
        cache_dtype_str="i4g32",
    )
    kv_cfg = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["model.layers.0.attn"], spec)],
    )
    capability = SimpleNamespace(
        supports_logical_store=True,
        layout=SimpleNamespace(kv_source_layers=(0,)),
    )
    monkeypatch.setattr(
        logical_cap, "resolve_logical_kv_capability", lambda _cfg: capability
    )
    monkeypatch.setattr(mooncake_layout, "get_skip_layers", set)

    barrier = threading.Barrier(2, timeout=5.0)
    exchange_lock = threading.Lock()
    slot_values: list[Any] = [None, None]
    gather_history: list[list[Any]] = []
    rank_local = threading.local()

    def fake_all_gather_object(out_list: list[Any], obj: Any, group: Any = None):
        assert group == "tp-cpu-group"
        rank = rank_local.rank
        slot_values[rank] = obj
        barrier.wait()
        snapshot = list(slot_values)
        out_list[:] = snapshot
        if rank == 0:
            with exchange_lock:
                gather_history.append(snapshot)
        barrier.wait()

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_all_gather_object)
    tp_proxy = lambda: SimpleNamespace(
        rank_in_group=rank_local.rank,
        world_size=2,
        cpu_group="tp-cpu-group",
        device_group="tp-device-group",
    )
    monkeypatch.setattr(mooncake_worker, "get_tp_group", tp_proxy)
    monkeypatch.setattr(mooncake_layout, "get_tp_group", tp_proxy)

    register_calls: list[tuple[int, int, int]] = []

    class _FakeStore:
        def __init__(self, rank: int) -> None:
            self.rank = rank

        def register_buffer(self, addr: int, length: int) -> int:
            register_calls.append((self.rank, addr, length))
            return 0

    def build_worker(rank: int) -> mooncake_worker.IluMooncakeStoreWorker:
        w = object.__new__(mooncake_worker.IluMooncakeStoreWorker)
        w.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
            ),
            cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256"),
            model_config=SimpleNamespace(use_mla=True),
        )
        w._kv_cache_config = kv_cfg
        w._kv_cache_groups = kv_cfg.kv_cache_groups
        w._store_group_ids = [0]
        w._extra_config = {}
        w._logical_store_id = "logical-rev-tp2"
        w._capacity_only = False
        w._decode_writer = False
        w._gds_enabled = False
        w._has_device_regions = False
        w._registered_buffer_addrs = []
        w._recv_load_fatal = threading.Event()
        w._mla_load_fatal = False
        w._mla_group_views = []
        w._mla_loads = deque()
        w._load_tp = None
        w._tp_gds_reads = False
        w._ordinary_load_pending = False
        w.rank = rank
        w.tp_rank = rank
        w.tp_size = 2
        w.pp_rank = 0
        w.pp_size = 1
        w.device_index = 0
        w.load_async = True
        w.store = _FakeStore(rank)
        w.store_config = IluMooncakeStoreConfig(mla_tp_allgather_load=False)
        meta = mooncake_layout.KeyMetadata(
            model_name="deepseek-v4.1-flash",
            tp_rank=rank,
            pcp_rank=0,
            dcp_rank=0,
            pp_rank=0,
            group_id=0,
        )
        w.token_dbs = [
            mooncake_layout.ChunkedTokenDatabase(
                meta,
                block_size=16,
                hash_block_size=16,
                store_layout=mooncake_layout.GroupStoreLayout(meta, 16, 16),
            )
        ]
        return w

    def run_rank(rank: int) -> BaseException:
        rank_local.rank = rank
        worker = build_worker(rank)
        payload = torch.zeros((4, 16, 64), dtype=torch.uint8)
        scale = torch.zeros((4, 16, 4), dtype=torch.uint8)
        caches = {"model.layers.0.attn": payload}
        scales = {"model.layers.0.attn": scale} if rank == 0 else {}
        with pytest.raises(RuntimeError) as exc_info:
            worker.register_kv_caches(caches, kv_cache_scales=scales)
        return exc_info.value

    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(run_rank, 0)
        f1 = pool.submit(run_rank, 1)
        err0 = f0.result(timeout=5.0)
        err1 = f1.result(timeout=5.0)

    assert "Mooncake TP logical Store planning failed on ranks [1]" in str(err0)
    assert "Mooncake TP logical Store planning failed on ranks [1]" in str(err1)
    assert isinstance(err1.__cause__, ValueError)
    assert "missing paired kv_cache_scales tensor" in str(err1.__cause__)
    assert gather_history == [[True, False]]
    assert register_calls == []


def _mla_cpu_min_fault_rank(rank, rendezvous, fail_at, observation):
    from vllm.v1.executor.multiproc_executor import WorkerProc

    from vllm_iluvatar.ilu_patch.general_patches.executor import (
        patch_mooncake_fatal_rpc,
    )

    dist = torch.distributed
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    tp = SimpleNamespace(
        rank_in_group=rank,
        world_size=2,
        cpu_group=dist.group.WORLD,
        device_group=dist.group.WORLD,
    )
    patch_mooncake_fatal_rpc.register()
    all_reduce, all_gather = dist.all_reduce, dist.all_gather_into_tensor
    min_calls = gather_calls = 0

    def reduce_then_fail(*args, **kwargs):
        nonlocal min_calls
        min_calls += 1
        all_reduce(*args, **kwargs)
        if rank == 1 and min_calls == fail_at:
            raise RuntimeError("injected single-rank Gloo MIN failure")

    def gather(*args, **kwargs):
        nonlocal gather_calls
        gather_calls += 1
        return all_gather(*args, **kwargs)

    worker = object.__new__(mooncake_worker.IluMooncakeStoreWorker)
    worker._capacity_only = worker._ordinary_load_pending = worker._mla_load_fatal = (
        False
    )
    worker.kv_send_thread = None
    worker.load_async = True
    worker._recv_load_fatal = threading.Event()
    worker._mla_group_views = [
        (torch.zeros((3, 16), dtype=torch.uint8),) for _ in range(2)
    ]
    load = mla_tp_load.MLATPLoad(
        mooncake_layout.ReqMeta("mla", 0, ([], []), []), 2, None
    )
    load.slots = [(group, owner, owner + 1) for group in range(2) for owner in range(2)]
    load.read.set_result(True)
    worker._mla_loads = deque([load])
    finished = set()
    worker.kv_recv_threads = [
        SimpleNamespace(
            finish_mla_tp_load=lambda load, ok: finished.add(load.request.req_id)
        )
    ]
    meta = mooncake_layout.MooncakeStoreConnectorMetadata(set(), set())

    def execute_model():
        try:
            worker.start_load_kv(meta)
        except RuntimeError as exc:
            if rank == 1:
                assert str(exc) == "Mooncake TP CPU MIN failed"
                assert worker._mla_load_fatal and list(worker._mla_loads) == [load]
                assert not finished
                with pytest.raises(RuntimeError, match="unrecoverable GPU work"):
                    worker.start_load_kv(meta)
                observation.send((min_calls, gather_calls))
            raise

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mooncake_worker, "get_tp_group", lambda: tp)
        mp.setattr(dist, "all_reduce", reduce_then_fail)
        mp.setattr(dist, "all_gather_into_tensor", gather)
        proc = object.__new__(WorkerProc)
        proc.worker = SimpleNamespace(execute_model=execute_model)
        proc.rank = rank
        proc.use_async_scheduling = False
        proc.worker_response_mq = None
        proc._execute_worker_rpc(("execute_model", (), {}, None))
        # Model a peer that remains alive even if the final MIN returned.
        threading.Event().wait()


@pytest.mark.parametrize(("fail_at", "device_gathers"), [(1, 0), (4, 1), (5, 2)])
def test_mla_single_rank_cpu_min_failure_stops_multiproc_workers(
    tmp_path, monkeypatch, fail_at, device_gathers
):
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProcHandle

    ctx = torch.multiprocessing.get_context("spawn")
    observation, child_observation = ctx.Pipe(duplex=False)
    executor = object.__new__(MultiprocExecutor)
    executor.workers = []
    executor.is_failed = False
    executor.rpc_broadcast_mq = None
    engine_notified = threading.Event()
    executor.register_failure_callback(engine_notified.set)
    monkeypatch.setenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "1")
    rendezvous = (tmp_path / "gloo-min-fault").as_uri()
    try:
        for rank in range(2):
            proc = ctx.Process(
                target=_mla_cpu_min_fault_rank,
                args=(rank, rendezvous, fail_at, child_observation),
            )
            proc.start()
            executor.workers.append(WorkerProcHandle(proc, rank, None, []))
        child_observation.close()
        executor.start_worker_monitor()
        assert observation.poll(30), "rank 1 did not report a fatal CPU MIN"
        assert observation.recv() == (fail_at, device_gathers)
        assert engine_notified.wait(10)
        assert executor.is_failed
        assert executor.workers[1].proc.exitcode == 1
        assert not any(worker.proc.is_alive() for worker in executor.workers)
    finally:
        executor.shutdown()
        observation.close()
        child_observation.close()


class _MLATestCollectives:
    """Use bounded barriers so an unmatched collective fails the test."""

    def __init__(self, tp_size):
        self.barrier = threading.Barrier(tp_size, timeout=10)
        self.locals = threading.local()
        self.slots = [None] * tp_size
        self.gathers = [0] * tp_size

    def all_reduce(self, tensor, *, op, group):
        assert op == torch.distributed.ReduceOp.MIN
        self.slots[self.locals.rank] = tensor.item()
        self.barrier.wait()
        tensor.fill_(min(self.slots))
        self.barrier.wait()

    def all_gather_into_tensor(self, output, input_, *, group):
        rank = self.locals.rank
        self.gathers[rank] += 1
        self.slots[rank] = input_
        self.barrier.wait()
        torch.cat(self.slots, out=output)
        self.barrier.wait()


@pytest.mark.parametrize(
    ("tp_size", "hit_blocks", "failure"),
    [
        (2, 0, None),
        (2, 1, None),
        (2, 5, None),
        (4, 2, None),
        (4, 7, None),
        (4, 7, "short"),
        (2, 5, "exception"),
    ],
)
def test_mla_tp_load_owned_keys_and_rebuild(monkeypatch, tp_size, hit_blocks, failure):
    blocks = 12
    block_size = 16
    # Simulate a locally cached prefix and manager slots unrelated to chunk order.
    bids = [4, 9, 1, 10, 3, 11, 2, 8][: hit_blocks + 1]
    req = mooncake_layout.ReqMeta(
        "mla-restore",
        (hit_blocks + 1) * block_size,
        (bids, bids[::-1]),
        _make_hashes(list(range((hit_blocks + 1) * block_size)), block_size),
        load_spec=mooncake_layout.LoadSpec(
            block_size, (hit_blocks + 1) * block_size, True
        ),
    )
    mask = [[True] * len(bids)] * 2
    coord = SimpleNamespace(
        store_mask=lambda *a, **k: mask,
        load_mask=lambda *a, **k: mask,
    )
    collective = _MLATestCollectives(tp_size)
    monkeypatch.setattr(mla_tp_load.dist, "all_reduce", collective.all_reduce)
    monkeypatch.setattr(
        mla_tp_load.dist, "all_gather_into_tensor", collective.all_gather_into_tensor
    )
    monkeypatch.setattr(
        mooncake_worker,
        "get_tp_group",
        lambda: SimpleNamespace(
            rank_in_group=collective.locals.rank,
            world_size=tp_size,
            cpu_group=object(),
            device_group=object(),
        ),
    )
    read_fences = [threading.Event() for _ in range(tp_size)]

    def cuda_event():
        rank = collective.locals.rank
        recorded = threading.Event()

        def synchronize():
            assert recorded.is_set()
            read_fences[rank].set()

        return SimpleNamespace(record=recorded.set, synchronize=synchronize)

    monkeypatch.setattr(torch.cuda, "Event", cuda_event)
    unblock_reads = threading.Event()

    # Use different storage offsets and strides for compressed payloads, FP16
    # main scales, split int8 indexer payloads, and FP32 indexer scales.
    geometry = [
        [(torch.uint8, 13), (torch.float16, 5)],
        [(torch.int8, 9), (torch.float32, 3)],
    ]

    def run_rank(rank):
        cluster = SharedDRAMCluster()
        client = FakeMooncakeClient(cluster)
        dbs, views, expected = [], [], []
        backing_tensors = []
        for gid, planes in enumerate(geometry):
            meta = KeyMetadata("mla", 0, 0, 0, 0, group_id=gid)
            db = mooncake_layout.ChunkedTokenDatabase(meta, block_size)
            group_views, group_expected, regions = [], [], []
            for plane, (dtype, width) in enumerate(planes):
                backing = torch.zeros((blocks, width + 5), dtype=dtype)
                backing_tensors.append(backing)
                source = (
                    torch.arange(blocks * width, dtype=torch.float32)
                    .reshape(blocks, width)
                    .add_(17 + gid * 7 + plane * 11)
                    .to(dtype)
                )
                storage = backing.untyped_storage()
                elem = backing.element_size()
                region = mooncake_layout.StoreRegion(
                    str(plane),
                    str(gid),
                    storage.data_ptr(),
                    storage.nbytes(),
                    storage.data_ptr() + elem,
                    backing.stride(0) * elem,
                    width * elem,
                )
                assert client.register_buffer(storage.data_ptr(), storage.nbytes()) == 0
                regions.append(region)
                group_views.append(
                    mla_tp_load.region_byte_view(region, storage, blocks)
                )
                group_expected.append(source.contiguous().view(torch.uint8))
            db.store_layout.bind_regions(regions)
            dbs.append(db)
            views.append(group_views)
            expected.append(group_expected)

        send = KVCacheStoreSendingThread(
            client,
            coord,
            dbs,
            block_size,
            rank,
            [tp_size] * 2,
            "kv_both",
            threading.Event(),
        )
        write_starts, _, write_keys, groups, _, _ = send._collect_store_keys(
            req, req.token_len_chunk, 0
        )
        expected_reads = set()
        for start, key, gid in zip(write_starts, write_keys, groups, strict=True):
            chunk = start // block_size
            assert rank == (chunk - gid) % tp_size
            block = req.block_ids[gid][chunk]
            cluster.objects[key] = b"".join(
                bytes(plane[block].tolist()) for plane in expected[gid]
            )
            if chunk > 0:
                expected_reads.add(key)

        original_get = client.batch_get_into_multi_buffers
        read_keys = []

        def checked_get(keys, addrs, sizes, prefer_same_node):
            assert unblock_reads.wait(timeout=10)
            assert read_fences[rank].is_set()
            read_keys.extend(keys)
            assert set(keys) <= expected_reads
            if failure and rank == 1:
                if failure == "exception":
                    raise RuntimeError("disk read failed")
                return [sum(row) - 1 for row in sizes]
            return original_get(keys, addrs, sizes, prefer_same_node)

        client.batch_get_into_multi_buffers = checked_get
        ready = threading.Event()
        recv = KVCacheStoreRecvingThread(
            client,
            coord,
            dbs,
            block_size,
            rank,
            ready,
            is_hma_required=failure == "short",
        )
        recv.start()
        assert ready.wait(timeout=10)
        collective.locals.rank = rank
        worker = object.__new__(mooncake_worker.IluMooncakeStoreWorker)
        worker._capacity_only = False
        worker._mla_group_views = views
        worker._mla_loads = deque()
        worker._mla_load_fatal = False
        worker._recv_load_fatal = recv.load_fatal
        worker._ordinary_load_pending = False
        worker._tp_gds_reads = False
        worker.tp_size = tp_size
        worker.load_async = True
        worker.recv_request_queue = recv.request_queue
        worker.kv_recv_threads = [recv]
        worker.kv_send_thread = None
        step = mooncake_layout.MooncakeStoreConnectorMetadata({req.req_id}, set())
        step.add_request(deepcopy(req))
        try:
            worker.start_load_kv(step)
            if not hit_blocks:
                recv.request_queue.join()
            if hit_blocks:
                assert recv.get_and_clear_finished_requests() == set()
                collective.barrier.wait()
                unblock_reads.set()
            if worker._mla_loads:
                worker._mla_loads[0].read.result(timeout=10)
                worker.start_load_kv(
                    mooncake_layout.MooncakeStoreConnectorMetadata({req.req_id}, set())
                )
            finished, failed = recv.get_and_clear_finished_and_failed_requests()
            assert finished == {req.req_id}
            assert failed == ({req.req_id} if failure == "short" else set())
            if failure:
                assert collective.gathers[rank] == 0
                invalid = recv.get_and_clear_block_ids_with_load_errors()
                assert invalid == (
                    {bid for group in req.block_ids for bid in group[1:]}
                    if failure == "exception"
                    else set()
                )
            else:
                assert collective.gathers[rank] == (2 if hit_blocks else 0)
                assert recv.get_and_clear_block_ids_with_load_errors() == set()
                for gid, group_views in enumerate(views):
                    slots = req.block_ids[gid][1:]
                    for actual, source in zip(group_views, expected[gid], strict=True):
                        assert torch.equal(actual[slots], source[slots])
                        assert not torch.count_nonzero(
                            actual[sorted(set(range(blocks)) - set(slots))]
                        )
                for backing in backing_tensors:
                    assert not torch.count_nonzero(backing[:, 0])
                    assert not torch.count_nonzero(backing[:, -4:])
            assert len(read_keys) == len(expected_reads)
            assert set(read_keys) == expected_reads
            return set(read_keys), set(write_keys)
        finally:
            unblock_reads.set()
            recv.enqueue_stop()
            recv.join(timeout=10)
            assert not recv.is_alive()

    with ThreadPoolExecutor(max_workers=tp_size) as executor:
        ranks = list(executor.map(run_rank, range(tp_size)))
    all_reads, all_writes = (set.union(set(), *(r[i] for r in ranks)) for i in (0, 1))
    if not failure:
        assert len(all_reads) == sum(len(reads) for reads, _ in ranks) == 2 * hit_blocks
    assert len(all_writes) == sum(len(writes) for _, writes in ranks) == 2 * len(bids)


# ---------------------------------------------------------------------------
# Stage 2B Peer-RO GDS Direct Read Config, Env Isolation, and Metrics Tests
# ---------------------------------------------------------------------------


def test_gds_peer_direct_read_config_precedence_and_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    peer_key = "MOONCAKE_GDS_PEER_DIRECT_READ"
    for key in ("MOONCAKE_GDS_ENABLE", "MOONCAKE_CONFIG_PATH", peer_key):
        monkeypatch.delenv(key, raising=False)

    base_cfg: dict[str, Any] = {
        "enable_gds": True,
        "ssd_offload_path": str(tmp_path),
    }
    defaults = IluMooncakeStoreConfig.load(base_cfg)
    assert defaults.gds_peer_direct_read is None
    assert peer_key not in build_gds_env(defaults)

    # Layer precedence: JSON file < inline mooncake_config < extra_config < env var
    cfg_file = tmp_path / "mooncake_peer.json"
    cfg_file.write_text('{"gds_peer_direct_read": true}', encoding="utf-8")
    base_cfg["mooncake_config_path"] = str(cfg_file)
    loaded = IluMooncakeStoreConfig.load(base_cfg)
    assert loaded.gds_peer_direct_read is True
    assert build_gds_env(loaded)[peer_key] == "1"

    base_cfg["mooncake_config"] = {"gds_peer_direct_read": False}
    loaded = IluMooncakeStoreConfig.load(base_cfg)
    assert loaded.gds_peer_direct_read is False
    assert build_gds_env(loaded)[peer_key] == "0"

    base_cfg["gds_peer_direct_read"] = True
    loaded = IluMooncakeStoreConfig.load(base_cfg)
    assert loaded.gds_peer_direct_read is True
    assert build_gds_env(loaded)[peer_key] == "1"

    monkeypatch.setenv(peer_key, "0")
    loaded = IluMooncakeStoreConfig.load(base_cfg)
    assert loaded.gds_peer_direct_read is False
    assert build_gds_env(loaded)[peer_key] == "0"

    monkeypatch.setenv(peer_key, "1")
    base_cfg["gds_peer_direct_read"] = False
    loaded = IluMooncakeStoreConfig.load(base_cfg)
    assert loaded.gds_peer_direct_read is True
    assert build_gds_env(loaded)[peer_key] == "1"

    # Whitespace env var is ignored (falls back to extra_config / default)
    monkeypatch.setenv(peer_key, "   ")
    assert IluMooncakeStoreConfig.load(base_cfg).gds_peer_direct_read is False

    # Invalid values are rejected
    monkeypatch.setenv(peer_key, "maybe")
    with pytest.raises(ValueError, match="Invalid boolean value"):
        IluMooncakeStoreConfig.load(base_cfg)

    monkeypatch.delenv(peer_key, raising=False)
    with pytest.raises(ValueError, match="gds_peer_direct_read"):
        IluMooncakeStoreConfig.from_dict(
            {
                "enable_gds": True,
                "ssd_offload_path": str(tmp_path),
                "gds_peer_direct_read": "",
            }
        )
    with pytest.raises(ValueError, match="gds_peer_direct_read"):
        IluMooncakeStoreConfig(
            enable_gds=True,
            enable_offload=True,
            gds_peer_direct_read="yes",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("external", [None, "0", "1"])
@pytest.mark.parametrize("first_peer", [None, False, True])
def test_gds_peer_direct_read_m1_m2_m3_env_isolation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    external: str | None,
    first_peer: bool | None,
) -> None:
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.config import (
        build_offload_env,
    )

    peer_key = "MOONCAKE_GDS_PEER_DIRECT_READ"
    monkeypatch.setattr(os, "environ", os.environ.copy())
    _clear_offload_env()
    if external is not None:
        monkeypatch.setenv(peer_key, external)

    captured: list[tuple[str, str | None]] = []

    class _Store:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        def setup(self, *args: Any, enable_ssd_offload: bool = False, **kwargs: Any):
            captured.append((self.mode, os.getenv(peer_key)))
            return 0

    # M1/M2: explicit override is scoped to setup() and never leaks to later setups.
    cfg_gds = IluMooncakeStoreConfig(
        enable_gds=True,
        enable_offload=True,
        gds_write_through=True,
        ssd_offload_path=str(tmp_path),
        global_segment_size=64 * 1024**2,
        gds_peer_direct_read=first_peer,
    )
    setup_ilu_mooncake_store(_Store("m1"), cfg_gds, "localhost")
    assert os.getenv(peer_key) == external

    # Subsequent M2 with unconfigured gds_peer_direct_read=None preserves default/external.
    cfg_m2_default = IluMooncakeStoreConfig(
        enable_gds=True,
        enable_offload=True,
        gds_write_through=False,
        ssd_offload_path=str(tmp_path),
        global_segment_size=64 * 1024**2,
        gds_peer_direct_read=None,
    )
    setup_ilu_mooncake_store(_Store("m2"), cfg_m2_default, "localhost")
    assert os.getenv(peer_key) == external

    # M3 (host-only offload) forces MOONCAKE_GDS_PEER_DIRECT_READ=0 during setup(),
    # sanitizing stale host env without mutating process env after setup().
    cfg_m3 = IluMooncakeStoreConfig(
        enable_gds=False,
        enable_offload=True,
        offload_storage_backend_descriptor="gds_arena_storage_backend",
        ssd_offload_path=str(tmp_path),
        global_segment_size=64 * 1024**2,
    )
    assert build_offload_env(cfg_m3)[peer_key] == "0"
    setup_ilu_mooncake_store(_Store("m3"), cfg_m3, "localhost")
    assert os.getenv(peer_key) == external

    # M4 (no offload) leaves process env untouched.
    cfg_m4 = IluMooncakeStoreConfig(
        enable_gds=False,
        enable_offload=False,
        global_segment_size=64 * 1024**2,
    )
    setup_ilu_mooncake_store(_Store("m4"), cfg_m4, "localhost")
    assert os.getenv(peer_key) == external

    expected_m1 = external if first_peer is None else ("1" if first_peer else "0")
    assert captured == [
        ("m1", expected_m1),
        ("m2", external),
        ("m3", "0"),
        ("m4", external),
    ]


@pytest.mark.parametrize(
    "store_mode",
    ["legacy-no-getters", "partial-getters", "raising-getter", "full-stage2b"],
)
def test_gds_peer_direct_read_metrics_and_prometheus(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    store_mode: str,
) -> None:
    monkeypatch.setattr(os, "environ", os.environ.copy())
    _install_fake_mooncake(monkeypatch, SharedDRAMCluster(), tmp_path)
    cfg, kv_cfg, _ = _build_standard_setup("gds-peer-metrics")
    cfg.kv_transfer_config.kv_connector_extra_config.update(
        enable_gds=True, ssd_offload_path=str(tmp_path)
    )
    connector = IluMooncakeStoreConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    try:
        worker = connector.connector_worker
        assert worker is not None and worker._gds_enabled
        counters = {
            "batches": 3,
            "keys": 12,
            "bytes": 65536,
            "fallbacks": 2,
        }
        if store_mode == "partial-getters":
            monkeypatch.setattr(
                worker.store,
                "get_peer_gds_direct_read_batches",
                lambda: counters["batches"],
                raising=False,
            )
            monkeypatch.setattr(
                worker.store,
                "get_peer_gds_direct_read_bytes",
                lambda: counters["bytes"],
                raising=False,
            )
        elif store_mode == "raising-getter":
            monkeypatch.setattr(
                worker.store,
                "get_peer_gds_direct_read_batches",
                lambda: (_ for _ in ()).throw(RuntimeError("boom")),
                raising=False,
            )
            monkeypatch.setattr(
                worker.store,
                "get_peer_gds_direct_read_fallbacks",
                lambda: counters["fallbacks"],
                raising=False,
            )
        elif store_mode == "full-stage2b":
            for suffix in ("batches", "keys", "bytes", "fallbacks"):
                monkeypatch.setattr(
                    worker.store,
                    f"get_peer_gds_direct_read_{suffix}",
                    lambda s=suffix: counters[s],
                    raising=False,
                )

        with caplog.at_level(logging.DEBUG):
            stats = connector.get_kv_connector_stats()

        if store_mode == "legacy-no-getters":
            assert stats is None
            return

        assert stats is not None
        reduced = stats.reduce()
        if store_mode == "partial-getters":
            assert reduced == {
                "gds_peer_direct_read_total_calls": 3,
                "gds_peer_direct_read_total_bytes": 65536,
            }
            assert "gds_peer_direct_read_total_keys" not in reduced
            assert "gds_peer_direct_read_avg_ms" not in reduced
        elif store_mode == "raising-getter":
            assert reduced == {"gds_peer_direct_read_fallback_total_calls": 2}
        else:
            assert reduced == {
                "gds_peer_direct_read_total_calls": 3,
                "gds_peer_direct_read_total_keys": 12,
                "gds_peer_direct_read_total_bytes": 65536,
                "gds_peer_direct_read_fallback_total_calls": 2,
            }
            assert "gds_peer_direct_read_avg_ms" not in reduced
            assert any(
                "Mooncake GDS peer direct read delta" in rec.getMessage()
                for rec in caplog.records
            )

            # Prometheus observation increments calls/keys/bytes without latency samples.
            registry = CollectorRegistry()
            prom = IluMooncakeStoreConnector.build_prom_metrics(
                _make_vllm_cfg("gds-peer-prom"),
                {
                    metric: partial(metric, registry=registry)
                    for metric in (Counter, Gauge, Histogram)
                },
                [],
                {0: []},
            )
            prom.observe(stats.data)
            read_labels = {"operation": "gds_peer_direct_read", "status": "ok"}
            fb_labels = {"operation": "gds_peer_direct_read_fallback", "status": "ok"}
            assert (
                registry.get_sample_value(
                    "vllm:mooncake_store_operation_total", read_labels
                )
                == 3
            )
            assert (
                registry.get_sample_value(
                    "vllm:mooncake_store_operation_keys_total", read_labels
                )
                == 12
            )
            assert (
                registry.get_sample_value(
                    "vllm:mooncake_store_operation_bytes_total", read_labels
                )
                == 65536
            )
            assert (
                registry.get_sample_value(
                    "vllm:mooncake_store_operation_time_seconds_count", read_labels
                )
                is None
            )
            assert (
                registry.get_sample_value(
                    "vllm:mooncake_store_operation_total", fb_labels
                )
                == 2
            )

            # No delta -> None; monotonic increment + non-monotonic regression ignored.
            assert connector.get_kv_connector_stats() is None
            counters.update(batches=5, keys=10, bytes=131072, fallbacks=2)
            stats2 = connector.get_kv_connector_stats()
            assert stats2 is not None
            assert stats2.reduce() == {
                "gds_peer_direct_read_total_calls": 2,
                "gds_peer_direct_read_total_bytes": 65536,
            }
            assert connector.get_kv_connector_stats() is None
    finally:
        connector.shutdown()


@pytest.mark.parametrize("setup_outcome", ["ok", "nonzero", "exception"])
def test_setup_ilu_mooncake_store_isolates_all_offload_env_across_sequential_loads(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    setup_outcome: str,
) -> None:
    monkeypatch.setattr(os, "environ", os.environ.copy())
    _clear_offload_env()

    captured: list[dict[str, str | None]] = []

    class _Store:
        def __init__(self, outcome: str) -> None:
            self.outcome = outcome

        def setup(
            self,
            *args: Any,
            enable_ssd_offload: bool = False,
            ssd_offload_path: str = "",
            **kwargs: Any,
        ) -> int:
            assert enable_ssd_offload is True
            assert ssd_offload_path == str(tmp_path)
            captured.append(
                {
                    key: os.getenv(key)
                    for key in (
                        "MOONCAKE_GDS_ENABLE",
                        "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR",
                        "MOONCAKE_GDS_WRITE_THROUGH",
                        "MOONCAKE_GDS_ARENA_BYTES",
                        "MOONCAKE_GDS_FSYNC_POLICY",
                        "MOONCAKE_GDS_STRICT_DIRECT",
                        "MOONCAKE_GDS_REQUIRE_AVAILABLE",
                    )
                }
            )
            if self.outcome == "exception":
                raise RuntimeError("injected setup failure")
            return -1 if self.outcome == "nonzero" else 0

    first_cfg = IluMooncakeStoreConfig.load(
        {
            "master_server_address": "127.0.0.1:50051",
            "enable_gds": True,
            "gds_write_through": True,
            "gds_arena_bytes": "128MiB",
            "gds_fsync_policy": "batch",
            "ssd_offload_path": str(tmp_path),
            "global_segment_size": "64MiB",
        },
        ignore_env_path=True,
    )
    assert first_cfg.enable_gds is True
    assert first_cfg.gds_write_through is True
    assert first_cfg.gds_arena_bytes == 128 * 1024 * 1024
    # Pre-set a conflicting host env var after load() to verify setup() both
    # overrides it for Mooncake and restores the prior value in finally.
    monkeypatch.setenv("MOONCAKE_GDS_FSYNC_POLICY", "periodic")

    if setup_outcome == "ok":
        setup_ilu_mooncake_store(_Store("ok"), first_cfg, "localhost")
    else:
        with pytest.raises(RuntimeError):
            setup_ilu_mooncake_store(_Store(setup_outcome), first_cfg, "localhost")

    assert captured == [
        {
            "MOONCAKE_GDS_ENABLE": "1",
            "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR": "gds_arena_storage_backend",
            "MOONCAKE_GDS_WRITE_THROUGH": "1",
            "MOONCAKE_GDS_ARENA_BYTES": str(128 * 1024 * 1024),
            "MOONCAKE_GDS_FSYNC_POLICY": "batch",
            "MOONCAKE_GDS_STRICT_DIRECT": "1",
            "MOONCAKE_GDS_REQUIRE_AVAILABLE": "0",
        }
    ]
    # Every offload/GDS key written during setup must be restored to prior state.
    for key in build_gds_env(first_cfg):
        expected = "periodic" if key == "MOONCAKE_GDS_FSYNC_POLICY" else None
        assert os.getenv(key) == expected

    # Second load() in the same process with explicit disable must not inherit
    # first_cfg's GDS/write-through/arena settings or fail validation.
    second_cfg = IluMooncakeStoreConfig.load(
        {
            "master_server_address": "127.0.0.1:50051",
            "enable_gds": False,
            "enable_offload": False,
            "global_segment_size": "64MiB",
        },
        ignore_env_path=True,
    )
    assert second_cfg.enable_gds is False
    assert second_cfg.enable_offload is False
    assert second_cfg.gds_write_through is False
    assert second_cfg.gds_arena_bytes == 0

    # Host-only offload load() + setup() must also leave process env clean.
    third_cfg = IluMooncakeStoreConfig.load(
        {
            "master_server_address": "127.0.0.1:50051",
            "enable_gds": False,
            "enable_offload": True,
            "ssd_offload_path": str(tmp_path),
            "global_segment_size": "64MiB",
        },
        ignore_env_path=True,
    )
    assert third_cfg.enable_gds is False
    assert third_cfg.enable_offload is True
    setup_ilu_mooncake_store(_Store("ok"), third_cfg, "localhost")
    for key in build_gds_env(first_cfg):
        expected = "periodic" if key == "MOONCAKE_GDS_FSYNC_POLICY" else None
        assert os.getenv(key) == expected
