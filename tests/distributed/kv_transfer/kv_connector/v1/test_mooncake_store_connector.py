# SPDX-License-Identifier: Apache-2.0
"""Consolidated unit & mocked-store tests for IluMooncakeStoreConnector.

Covers:
  1. Config precedence, env/JSON overrides, and 16 MiB slab allocation.
  2. LookupKey protocol codec & per-engine IPC socket isolation.
  3. Deterministic topology namespace & paired DSv4.1 (`i4g32`/`i8g64`, split INT8
     indexer, SWA exclusion, forwarder skip_layers) + TP-sharded/Mamba layouts.
  4. KVConnectorFactory registration, MultiConnector + OptNixlConnector +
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
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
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
from vllm.v1.outputs import KVConnectorOutput

from vllm_iluvatar.distributed.kv_transfer import apply_kv_transfer_registrations
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
    IluMooncakeStoreConnector,
    IluMooncakeStoreKVEvents,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
    layout as mooncake_layout,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.config import (
    MOONCAKE_SLAB_SIZE_BYTES,
    IluMooncakeStoreConfig,
    parse_byte_size,
    resolve_pool_dram_bytes,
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
                    out.append(-1)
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
    assert decode_lookup_response(encode_lookup_response(original)) == original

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
        per_group_regions, registrations = plan_group_store_regions(
            kv_cfg,
            kv_cfg.prefix_cacheable_group_ids,
            kv_caches,
            forward_context=forward_ctx,
            coalesce=True,
            honor_skip_layers=False,
        )
        assert len(registrations) == 3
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
                    {"kv_connector": "OptNixlConnector", "kv_role": "kv_producer"},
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
                        "kv_connector": "OptNixlConnector",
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
    assert resolved is not None and resolved.kv_connector == "OptNixlConnector"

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
        res = worker.get_transfer_results(set())
        worker.clear_connector_metadata()

        assert res.finished_recving == {"req-load-err"}
        assert worker.get_block_ids_with_load_errors() & {6, 7}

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


def test_multi_connector_kv_events_zmq_and_opt_nixl_discovery(
    tmp_path, monkeypatch
) -> None:
    """Verify MultiConnector + KVOutputAggregator + ZmqEventPublisher (tcp://0.0.0.0:0)
    end-to-end event forwarding, multi-step PP quorum, and OptNixl node_info discovery."""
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
        build_opt_nixl_mooncake_node_info,
    )
    from vllm_iluvatar.ilu_patch.general_patches.patch_multi_connector_kv_events import (
        register as register_multi_kv_events_patch,
    )
    from vllm_iluvatar.v1.core.sched import prefill_supply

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
                        "kv_connector": "OptNixlConnector",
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
                    {"kv_connector": "OptNixlConnector", "kv_role": "kv_consumer"},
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

    # 2. Ephemeral ZmqEventPublisher (tcp://0.0.0.0:0) + OptNixl node_info resolution
    saved_bound_dp0 = _LAST_BOUND_BY_DP_RANK.get(0)
    pub = EventPublisherFactory.create(prod_cfg.kv_events_config, data_parallel_rank=0)
    sub = zmq.Context.instance().socket(zmq.SUB)
    try:
        node_info = build_opt_nixl_mooncake_node_info(prod_cfg, "127.0.0.1:5170")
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
        # replaces kv_transfer_config with only OptNixlConnector; verify sibling Mooncake
        # topology metadata is still preserved for OptNixlScheduler registration.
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
        opt_nixl_child_cfg = child_entries[0][1]
        assert opt_nixl_child_cfg.kv_transfer_config.kv_connector == "OptNixlConnector"
        child_node_info = build_opt_nixl_mooncake_node_info(
            opt_nixl_child_cfg, "127.0.0.1:5170"
        )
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
            kv_transfer_config=SimpleNamespace(
                is_kv_producer=True, is_kv_consumer=False
            )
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


def test_opt_nixl_node_info_offload_shared_and_metrics_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_iluvatar.distributed.kv_transfer.multi_connector_kv_events import (
        _resolve_mooncake_metrics_url,
        build_opt_nixl_mooncake_node_info,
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
    info = build_opt_nixl_mooncake_node_info(non_mc_cfg, "10.100.0.141:5170")
    assert info["kv_offload_shared"] == "node"
    assert info["shared_kv_pool_host"] == "10.100.0.141"
    assert info["shared_kv_pool_metrics_url"] == "http://10.100.0.141:9005/metrics"

    # 3. Unrecognized kv_offload_shared falls back safely to default ("worker").
    monkeypatch.setenv("VLLM_ILU_KV_OFFLOAD_SHARED", "invalid_scope")
    info_bad = build_opt_nixl_mooncake_node_info(non_mc_cfg, "10.100.0.141:5170")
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
            return [-1] * len(keys)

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
            lambda keys, addrs, sizes, *a, **kw: [-1] * len(keys),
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
