# SPDX-License-Identifier: Apache-2.0
"""Unit tests for IluNixlPushConnector GLM-5.3-Flash and DeepSeek-V4.1 support."""

from __future__ import annotations

import contextlib
import queue
import sys
import threading
import time
from collections import defaultdict
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.v1.kv_cache_interface import (
    KpoolTailSpec,
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1 import skip_layers
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.dsv41 import (
    compute_prefix_replay_alignment,
    legal_decode_cut_layers,
    resolve_dsv41_layout,
    resolve_quantized_kv_format,
    validate_decode_pp_split,
    validate_dsv41_peer_handshake,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_scheduler import (
    IluNixlPushBaseConnectorScheduler,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_worker import (
    IluNixlPushWorkerMixin,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.connector import (
    IluNixlPushConnector,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
    ChunkPushReqMeta,
    IluNixlPushAgentMetadata,
    IluNixlPushConnectorMetadata,
    IluNixlPushTransferRegion,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_scheduler import (
    IluNixlPushConnectorScheduler,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
    _CHUNK_PROGRESS_PREFIX,
    IluNixlPushConnectorWorker,
)


def _free_tcp_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_disconnect_queued(
    sched: Any,
    expected_qsize: int,
    timeout: float = 2.0,
) -> None:
    """Wait until the single-threaded listener has processed a disconnect message.

    In ``_nixl_handshake_listener``, ``_disconnected_peer_engines.put(...)`` and
    ``pending_teardowns.setdefault(...)`` run in the same loop iteration before the
    listener returns to ``recv_multipart()``, so waiting for ``qsize`` prevents a
    separate ACK socket from racing ahead of an asynchronously-connected disconnect.
    """
    deadline = time.monotonic() + timeout
    while sched._disconnected_peer_engines.qsize() < expected_qsize:
        assert time.monotonic() < deadline, (
            f"listener did not enqueue disconnect within {timeout}s"
        )
        time.sleep(0.005)


def _region(
    region_id: int,
    block_len: int,
    identities: list[str],
    *,
    num_blocks: int = 8,
    kernel_blocks: int = 1,
    block_tokens: int = 128,
    identity_groups: dict[str, list[int]] | None = None,
) -> IluNixlPushTransferRegion:
    groups: set[int] = set()
    kinds: set[str] = set()
    layers: set[int] = set()
    id_groups: dict[str, list[int]] = defaultdict(list)
    for ident in identities:
        parts = ident.split(":", 2)
        layers.add(int(parts[0]))
        kinds.add(parts[1])
        if len(parts) == 3 and parts[2].startswith("group"):
            gid = int(parts[2].removeprefix("group"))
            groups.add(gid)
            base_ident = f"{parts[0]}:{parts[1]}"
            if gid not in id_groups[base_ident]:
                id_groups[base_ident].append(gid)
    if identity_groups:
        for k, v in identity_groups.items():
            id_groups[k] = list(v)
            groups.update(v)
    return IluNixlPushTransferRegion(
        region_id=region_id,
        block_len=block_len,
        shared_by=[],
        layer_indices=sorted(layers),
        group_ids=sorted(groups),
        cache_kinds=sorted(kinds),
        identities=list(identities),
        block_stride=block_len,
        kernel_blocks=kernel_blocks,
        block_tokens=block_tokens,
        num_blocks=num_blocks,
        identity_groups=dict(id_groups),
    )


def _v41_hf_config():
    return SimpleNamespace(
        model_type="deepseek_v41",
        num_hidden_layers=40,
        kv_source_layer_ids=(2, 8, 14, 20),
        index_source_layer_ids=(2, 8, 14, 20, 24, 28, 32, 36),
        compress_ratios=tuple([0, 0] + [2] * 18 + [1] * 20),
    )


def _v41_vllm_config(
    *,
    role: str = "kv_consumer",
    pp_size: int = 1,
    tp_size: int = 2,
    swa_bounded_replay: bool = True,
    use_v2_model_runner: bool = True,
):
    hf = _v41_hf_config()
    return SimpleNamespace(
        use_v2_model_runner=use_v2_model_runner,
        model_config=SimpleNamespace(
            model="deepseek-v4.1",
            dtype=torch.bfloat16,
            hf_text_config=hf,
            hf_config=hf,
            get_total_num_kv_heads=lambda: 1,
            get_head_size=lambda: 512,
            get_total_num_hidden_layers=lambda: 40,
        ),
        cache_config=SimpleNamespace(
            block_size=128,
            cache_dtype="bfloat16",
            swa_bounded_replay=swa_bounded_replay,
            mamba_cache_mode="none",
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp_size,
            tensor_parallel_size=tp_size,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_index=0,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=SimpleNamespace(
            kv_role=role,
            kv_connector="IluNixlPushConnector",
            engine_id=f"eng-{role}",
            kv_buffer_device="cuda",
            kv_connector_extra_config={},
            get_from_extra_config=lambda _k, default=None: default,
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        speculative_config=None,
    )


# =====================================================================
# GLM-5.3-Flash Push Tests
# =====================================================================


def test_glm5_flash_cache_kind_and_group_free_identity():
    assert (
        IluNixlPushWorkerMixin._cache_kind_from_layer_name(
            "model.layers.3.self_attn.mla_attn"
        )
        == "main_mla"
    )
    assert (
        IluNixlPushWorkerMixin._cache_kind_from_layer_name(
            "model.layers.3.self_attn.indexer.k_cache"
        )
        == "indexer_k_cache"
    )
    assert (
        IluNixlPushWorkerMixin._cache_kind_from_layer_name(
            "model.layers.3.self_attn.indexer.tail_cache"
        )
        == "kpool_tail_cache"
    )
    assert (
        IluNixlPushWorkerMixin._cache_kind_from_layer_name("model.layers.0.self_attn")
        == "mamba_cache"
    )
    assert (
        IluNixlPushWorkerMixin._cache_kind_from_layer_name("model.layers.1.linear_attn")
        == "mamba_cache"
    )
    assert (
        IluNixlPushWorkerMixin._cache_kind_from_layer_name(
            "model.layers.2.attn.kv_cache_scales"
        )
        == "main_mla_scales"
    )
    assert (
        IluNixlPushWorkerMixin._cache_kind_from_layer_name(
            "model.layers.2.attn.indexer.k_cache.kv_cache_scales"
        )
        == "indexer_k_cache_scales"
    )
    assert (
        IluNixlPushWorkerMixin._transfer_identity("model.layers.5.linear_attn", 6)
        == "5:mamba_cache"
    )


def test_glm5_flash_kpool_tail_preserved_under_clip_rules():
    mla_spec = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=512, dtype=torch.bfloat16
    )
    tail_spec = KpoolTailSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=128,
        head_size_v=0,
        dtype=torch.bfloat16,
        sliding_window=16,
    )
    tail_uniform = UniformTypeKVCacheSpecs.from_specs(
        {"model.layers.3.self_attn.indexer.tail_cache": tail_spec}
    )
    assert tail_uniform is not None
    groups = [
        KVCacheGroupSpec(["model.layers.3.self_attn.mla_attn"], mla_spec),
        KVCacheGroupSpec(["model.layers.3.self_attn.indexer.tail_cache"], tail_uniform),
    ]
    kv_cfg = SimpleNamespace(
        kv_cache_groups=groups,
        transfer_groups=tuple(groups),
        transfer_group_ids=(0, 1),
        select_transfer_block_ids=lambda ids: tuple(ids),
    )
    sched = object.__new__(IluNixlPushBaseConnectorScheduler)
    sched.kv_cache_config = kv_cfg
    sched._is_hma_required = True
    sched.blocks_per_sw = [0, 2]
    sched._ssm_spec_blocks = [None, None]
    sched.dsv41_layout = None
    sched._init_ilu_transfer_clip_rules()

    # KpoolTailSpec must NOT be clipped to [] on GLM-5.3-Flash.
    clipped = sched.get_exchange_clipped_blocks(([10, 11], [7]))
    assert clipped == ([10, 11], [7])


# =====================================================================
# DeepSeek-V4.1 Push Tests
# =====================================================================


def test_dsv41_layout_pp_cut_handshake_and_replay_alignment(monkeypatch):
    monkeypatch.delenv("VLLM_ILU_PD_PREFILL_FULL_DEPTH", raising=False)
    monkeypatch.delenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", raising=False)
    monkeypatch.delenv("VLLM_ILU_DS41_INDEXER_KV_LAYOUT", raising=False)
    monkeypatch.delenv("VLLM_ILU_V41_REMOTE_REPLAY_ALIGN2", raising=False)

    p_cfg = _v41_vllm_config(role="kv_producer", swa_bounded_replay=True)
    p_layout = resolve_dsv41_layout(p_cfg)
    assert p_layout is not None
    assert p_layout.kv_layer_end == 21

    d_cfg = _v41_vllm_config(role="kv_consumer", pp_size=8, swa_bounded_replay=True)
    d_layout = resolve_dsv41_layout(d_cfg)
    assert d_layout is not None
    assert d_layout.kv_layer_end is None
    assert legal_decode_cut_layers(d_layout) == (1, 2, 8, 14, 20)

    with pytest.raises(ValueError, match="cannot cut inside a KV-sharing group"):
        validate_decode_pp_split(d_cfg, d_layout, pp_split="5,5,5,5,5,5,5,5")

    with pytest.raises(RuntimeError, match="swa_bounded_replay mismatch"):
        validate_dsv41_peer_handshake(
            d_layout,
            remote_engine_id="p-1",
            remote_swa_bounded_replay=False,
            remote_kv_source_layers=d_layout.kv_source_layers,
            remote_index_source_layers=d_layout.index_source_layers,
            remote_compress_ratios=d_layout.compress_ratios,
        )

    main_cr2 = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        tokens_per_state=2,
        state_content_bytes=584,
        cache_dtype_str="fp8_ds_mla",
        model_version="deepseek_v4",
    )
    swa = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        sliding_window=128,
        bounded_replay=True,
        state_content_bytes=584,
        cache_dtype_str="fp8_ds_mla",
        model_version="deepseek_v4",
    )
    kv_cfg = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroupSpec(["layers.2.attn"], main_cr2),
            KVCacheGroupSpec(["layers.2.attn.swa_cache"], swa),
        ]
    )
    align = compute_prefix_replay_alignment(
        d_cfg, kv_cfg, is_consumer=True, has_mamba=False
    )
    assert align == 2

    conn = object.__new__(IluNixlPushConnector)
    conn.connector_scheduler = SimpleNamespace(prefix_replay_alignment=2)
    assert conn.prefix_replay_alignment == 2


@pytest.fixture
def mock_nixl_bindings(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Inject mock nixl._bindings for unit tests running without NIXL installed."""
    empty = object()
    reg_dlist = MagicMock(return_value=empty)
    bindings_mod = ModuleType("nixl._bindings")
    bindings_mod.nixlRegDList = reg_dlist
    nixl_mod = ModuleType("nixl")
    nixl_mod.__path__ = []
    nixl_mod._bindings = bindings_mod
    monkeypatch.setitem(sys.modules, "nixl", nixl_mod)
    monkeypatch.setitem(sys.modules, "nixl._bindings", bindings_mod)
    return SimpleNamespace(empty=empty, nixlRegDList=reg_dlist)


def _configure_producer_nixl_wrapper(
    wrapper: MagicMock,
    *,
    agent_metadata: bytes,
) -> MagicMock:
    """Configure mock NIXL wrapper for pure kv_producer partial-metadata handshake."""
    wrapper.nixl_mems = {"VRAM": object()}
    wrapper.get_agent_metadata.return_value = agent_metadata
    wrapper.get_partial_agent_metadata.return_value = agent_metadata
    return wrapper


def _assert_producer_connection_metadata(
    worker: IluNixlPushConnectorWorker,
    mock_nixl_bindings: SimpleNamespace,
    expected_metadata: bytes,
) -> IluNixlPushAgentMetadata:
    """Verify pure kv_producer published empty VRAM descriptors with connection info."""
    import msgspec

    mock_nixl_bindings.nixlRegDList.assert_called_once_with(
        worker.nixl_wrapper.nixl_mems["VRAM"], 0
    )
    worker.nixl_wrapper.get_partial_agent_metadata.assert_called_once_with(
        mock_nixl_bindings.empty, inc_conn_info=True
    )
    worker.nixl_wrapper.get_agent_metadata.assert_not_called()
    decoded = msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes,
        type=IluNixlPushAgentMetadata,
    )
    assert decoded.agent_metadata == expected_metadata
    return decoded


def test_dsv41_packed_multi_ratio_registration_and_paired_scales(
    monkeypatch, mock_nixl_bindings
):
    from vllm_iluvatar.models.deepseek_v41 import compressed_kv
    from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
        PAYLOAD_PAGE_BYTES,
        plan_scale_layout,
    )
    from vllm_iluvatar.models.deepseek_v41.indexer_kv import (
        SPLIT_INDEXER_FORMAT,
        plan_indexer_scales,
    )

    I8G64 = resolve_quantized_kv_format("i8g64")
    monkeypatch.setattr(compressed_kv, "main_kv_format", lambda: I8G64)
    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "i8g64")
    monkeypatch.setenv("VLLM_ILU_DS41_INDEXER_KV_LAYOUT", "split")
    monkeypatch.setenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", "int8")

    num_blocks = 3
    main_layer = "model.layers.2.attn"
    idx_layer = "model.layers.2.attn.indexer.k_cache"
    swa_skip = "model.layers.2.attn.swa_cache"
    monkeypatch.setattr(skip_layers, "_SKIP_LAYERS", {swa_skip})

    main_spec = MLAAttentionSpec(
        block_size=I8G64.rows_per_page(512) * 2,
        tokens_per_state=2,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        state_content_bytes=I8G64.payload_bytes(512),
        cache_dtype_str=I8G64.name,
    )
    idx_spec = MLAAttentionSpec(
        block_size=I8G64.rows_per_page(512) * 2,
        tokens_per_state=2,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.uint8,
        state_content_bytes=128,
        cache_dtype_str=SPLIT_INDEXER_FORMAT,
    )
    swa_spec = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        sliding_window=128,
        bounded_replay=True,
        state_content_bytes=584,
        cache_dtype_str="fp8_ds_mla",
        model_version="deepseek_v4",
    )

    page = PAYLOAD_PAGE_BYTES
    layer_list = [main_layer, idx_layer, swa_skip]
    total_size = num_blocks * page * len(layer_list)
    tensors = [
        SimpleNamespace(
            size=total_size,
            layers=[lname],
            offset=i * num_blocks * page,
            layer_stride=num_blocks * page,
            block_stride=page,
        )
        for i, lname in enumerate(layer_list)
    ]
    groups = [
        SimpleNamespace(layer_names=[main_layer], kv_cache_spec=main_spec),
        SimpleNamespace(layer_names=[idx_layer], kv_cache_spec=idx_spec),
        SimpleNamespace(layer_names=[swa_skip], kv_cache_spec=swa_spec),
    ]
    kv_cfg = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=groups,
        transfer_groups=tuple(groups),
        kv_cache_tensors=tensors,
    )

    payload_buf = torch.zeros(total_size, dtype=torch.uint8)
    kv_caches = {
        # r=1 on main MLA
        main_layer: torch.as_strided(
            payload_buf,
            size=(num_blocks, I8G64.rows_per_page(512), I8G64.payload_bytes(512)),
            stride=(page, I8G64.payload_bytes(512), 1),
            storage_offset=0,
        ),
        # r=2 on split indexer
        idx_layer: torch.as_strided(
            payload_buf,
            size=(num_blocks * 2, 256, 128),
            stride=(page // 2, 128, 1),
            storage_offset=num_blocks * page,
        ),
        swa_skip: torch.as_strided(
            payload_buf,
            size=(num_blocks, 64, 584),
            stride=(page, 584, 1),
            storage_offset=2 * num_blocks * page,
        ),
    }

    main_scale_layout = plan_scale_layout(kv_cfg, I8G64)
    main_scale_buf = torch.zeros(
        main_scale_layout.scale_bytes // 2, dtype=torch.float16
    )
    mp = main_scale_layout.placements[main_layer]
    main_scale_view = torch.as_strided(
        main_scale_buf,
        size=(num_blocks, mp.rows, mp.groups),
        stride=(mp.block_stride_elements, mp.groups, 1),
        storage_offset=mp.offset_elements,
    )

    idx_scale_layout = plan_indexer_scales(kv_cfg)
    idx_scale_buf = torch.zeros(idx_scale_layout.nbytes // 4, dtype=torch.float32)
    ip = idx_scale_layout.placements[idx_layer]
    idx_scale_view = idx_scale_buf[
        ip.offset : ip.offset + num_blocks * ip.rows_per_manager_block
    ].view(num_blocks * 2, ip.rows_per_manager_block // 2)

    vllm_cfg = _v41_vllm_config(role="kv_producer")
    vllm_cfg.compilation_config.static_forward_context = {
        main_layer: SimpleNamespace(kv_cache_scales=main_scale_view),
        idx_layer: SimpleNamespace(kv_cache_scales=idx_scale_view),
    }

    w = object.__new__(IluNixlPushConnectorWorker)
    w.vllm_config = vllm_cfg
    w.kv_transfer_config = vllm_cfg.kv_transfer_config
    w.dsv41_layout = resolve_dsv41_layout(vllm_cfg)
    w._host_staging_producer = False
    w._pool = None
    w._wire_plan = None
    w._hetero_cfg = SimpleNamespace(enabled=False)
    w.use_host_buffer = False
    w._logical_num_blocks = num_blocks
    w._scheduler_block_size = 256
    w._physical_blocks_per_logical_kv_block = 2  # verify reset to 1
    w.num_blocks = num_blocks * 2
    w.block_size = 128
    w.kv_cache_config = kv_cfg
    w.engine_id = "producer"
    w.tp_rank = 0
    w.world_size = 1
    w.pp_rank = 0
    w.pp_world_size = 1
    w.pp_split = "40"
    w.use_mla = True
    w._has_mamba = False
    w.model_config = vllm_cfg.model_config
    w.attn_backends = []
    w.backend_name = "FLASHMLA_SPARSE"
    w.kv_cache_layout = "LBNHC"
    w._mamba_ssm_size = (0, 0)
    w._group_spec_types = (MLAAttentionSpec, MLAAttentionSpec, SlidingWindowMLASpec)
    w.nixl_memory_type = "DRAM"
    w.nixl_backends = ["UCX"]
    w._registered_descs = []
    w.region_mem_types = []
    w.dst_region_mem_types = {}
    w.dst_region_num_blocks = {}
    w.dst_region_group_ids = {}
    w.dst_uses_region_group_mapping = {}
    w.kv_caches_base_addr = {"producer": {}}
    w.dst_num_blocks = {}
    w.src_xfer_handles_by_block_size = {}
    w._push_writer_thread = MagicMock()  # suppress daemon thread spawn in unit test
    w._stack_descs = lambda addrs, length, dev: np.column_stack(
        [addrs, np.full(len(addrs), length), np.full(len(addrs), dev)]
    )
    w.nixl_wrapper = _configure_producer_nixl_wrapper(
        MagicMock(), agent_metadata=b"agent"
    )
    w.nixl_wrapper.prep_xfer_dlist.return_value = 77

    w.register_kv_caches(kv_caches)

    _assert_producer_connection_metadata(w, mock_nixl_bindings, b"agent")

    assert w.num_blocks == num_blocks
    assert w._physical_blocks_per_logical_kv_block == 1
    assert swa_skip not in w.layer_region_ids
    assert w._skipped_layers == [swa_skip]
    assert len(w.kv_caches_base_addr["producer"][0]) == 3
    assert w.num_regions == 4
    by_kind = {r.cache_kinds[0]: r for r in w.transfer_regions}
    assert set(by_kind) == {
        "main_mla",
        "indexer_k_cache",
        "main_mla_scales",
        "indexer_k_cache_scales",
    }
    assert by_kind["main_mla"].kernel_blocks == 1
    assert by_kind["indexer_k_cache"].kernel_blocks == 2
    assert by_kind["main_mla_scales"].kernel_blocks == 1
    assert by_kind["indexer_k_cache_scales"].kernel_blocks == 2
    assert w._local_desc_cumsum.tolist() == [0, 3, 6, 9]
    assert w.xfer_handshake_metadata.main_kv_format == "i8g64"
    assert w.xfer_handshake_metadata.indexer_kv_layout == "split"


@pytest.fixture
def empty_push_producer(monkeypatch, mock_nixl_bindings):
    """V4.1 PP stage with all local layers skipped."""
    swa_only = "model.layers.3.attn.swa_cache"
    monkeypatch.setattr(skip_layers, "_SKIP_LAYERS", {swa_only})
    monkeypatch.delenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", raising=False)
    monkeypatch.delenv("VLLM_ILU_DS41_INDEXER_KV_LAYOUT", raising=False)

    vllm_cfg = _v41_vllm_config(role="kv_producer", pp_size=8, tp_size=1)
    kv_cfg = SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=[swa_only],
                kv_cache_spec=SlidingWindowMLASpec(
                    block_size=64,
                    num_kv_heads=1,
                    head_size=512,
                    dtype=torch.uint8,
                    sliding_window=128,
                    bounded_replay=True,
                ),
            )
        ],
        transfer_groups=(),
        kv_cache_tensors=[],
    )

    p_worker = object.__new__(IluNixlPushConnectorWorker)
    p_worker.vllm_config = vllm_cfg
    p_worker.kv_transfer_config = vllm_cfg.kv_transfer_config
    p_worker.dsv41_layout = resolve_dsv41_layout(vllm_cfg)
    p_worker._host_staging_producer = False
    p_worker._pool = None
    p_worker._wire_plan = None
    p_worker._hetero_cfg = SimpleNamespace(enabled=False)
    p_worker.use_host_buffer = False
    p_worker._logical_num_blocks = 8
    p_worker._scheduler_block_size = 128
    p_worker._physical_blocks_per_logical_kv_block = 1
    p_worker.num_blocks = 8
    p_worker.block_size = 128
    p_worker.kv_cache_config = kv_cfg
    p_worker.engine_id = "producer-pp8"
    p_worker.tp_rank = 0
    p_worker.world_size = 1
    p_worker.pp_rank = 1
    p_worker.pp_world_size = 8
    p_worker.pp_split = "3,3,3,3,2,2,2,22"
    p_worker.use_mla = True
    p_worker._has_mamba = False
    p_worker._is_hma_required = True
    p_worker._engine_ttl = 0.0
    p_worker._handshake_lock = threading.RLock()
    p_worker.model_config = vllm_cfg.model_config
    p_worker.attn_backends = []
    p_worker.backend_name = "FLASHMLA_SPARSE"
    p_worker.kv_cache_layout = "LBNHC"
    p_worker._mamba_ssm_size = (0, 0)
    p_worker._group_spec_types = ()
    p_worker.nixl_memory_type = "DRAM"
    p_worker.kv_caches_base_addr = {"producer-pp8": {}}
    p_worker.dst_num_blocks = {}
    p_worker.dst_region_mem_types = {}
    p_worker._remote_agents = defaultdict(dict)
    p_worker._remote_pp_size_by_engine = {}
    p_worker._remote_pp_split_by_engine = {}
    p_worker.local_region_ids_by_group = {}
    p_worker.remote_region_ids_by_group = {}
    p_worker.tp_mappings = {}
    p_worker._engine_last_active = {}
    p_worker._writer_done_sending = queue.Queue()
    p_worker._push_writer_thread = MagicMock()
    notifs = []
    p_worker.nixl_wrapper = _configure_producer_nixl_wrapper(
        MagicMock(), agent_metadata=b"empty-agent"
    )
    p_worker.nixl_wrapper.add_remote_agent.return_value = "d_agent_0"
    p_worker.nixl_wrapper.send_notif.side_effect = (
        lambda agent, notif_msg=None: notifs.append((agent, notif_msg))
    )

    p_worker.register_kv_caches({swa_only: torch.zeros((8, 64, 16), dtype=torch.uint8)})
    return p_worker, notifs


def test_dsv41_empty_producer_rank_handshakes_and_completes_notif_only(
    empty_push_producer, mock_nixl_bindings
):
    p_worker, notifs = empty_push_producer
    assert p_worker._empty_producer_rank is True
    assert p_worker.num_regions == 0
    assert p_worker.block_len_per_layer == []

    # D-side _add_notif_only_remote_agent must accept empty block_lens without IndexError!
    empty_meta = _assert_producer_connection_metadata(
        p_worker, mock_nixl_bindings, b"empty-agent"
    )
    d_worker = object.__new__(IluNixlPushConnectorWorker)
    d_worker.block_len_per_layer = [65536]
    d_worker.transfer_topo = MagicMock()
    d_worker.nixl_wrapper = MagicMock()
    d_worker.nixl_wrapper.add_remote_agent.return_value = "p_stage1"
    assert d_worker._add_notif_only_remote_agent(empty_meta, 1) == "p_stage1"

    # P stage 1 handshakes with D and sends notify-only on final chunk, releasing send lease!
    d_agent_meta = IluNixlPushAgentMetadata(
        engine_id="decode",
        agent_metadata=b"d",
        kv_caches_base_addr=[1000],
        device_id=0,
        num_blocks=8,
        block_lens=[65536],
        block_strides=[65536],
        kv_cache_layout="LBNHC",
        block_size=128,
        ssm_sizes=(0, 0),
        attn_backend_name="FLASHMLA_SPARSE",
        physical_blocks_per_logical_kv_block=1,
        pp_split="40",
        pp_rank=0,
        tp_rank=0,
        layer_region_ids={"model.layers.2.attn": [0]},
        region_ids_by_group=[[0]],
        transfer_regions=[_region(0, 65536, ["2:main_mla"])],
        virtual_packed=True,
        swa_bounded_replay=True,
        kv_source_layers=list(p_worker.dsv41_layout.kv_source_layers),
        index_source_layers=list(p_worker.dsv41_layout.index_source_layers),
        compress_ratios=list(p_worker.dsv41_layout.compress_ratios),
    )
    p_worker.add_remote_agent(d_agent_meta, 0, 1, 0, 1)
    p_worker._remote_agents["decode"][0] = "d_agent_0"

    reg_progress = {
        "request_id": f"{_CHUNK_PROGRESS_PREFIX}0:req-1",
        "decode_engine_id": "decode",
        "decode_host": "127.0.0.1",
        "decode_port": 5601,
        "decode_tp_size": 1,
        "decode_pp_size": 1,
        "decode_pp_split": "40",
        "local_block_ids": ([4, 5],),
    }
    p_worker._do_start_push_kv("req-1", (), reg_progress)
    assert notifs == []
    assert p_worker._writer_done_sending.empty()

    reg_final = dict(reg_progress, request_id="req-1")
    p_worker._do_start_push_kv("req-1", (), reg_final)
    # P0-4: predictable empty V4.1 stage (no kv_source in [3,6) of 3,3,3,3,2,2,2,22)
    # is excluded from D's effective_pp_producers (4 instead of 8), so it finishes
    # locally with zero dummy NIXL notifications!
    assert notifs == []
    assert p_worker._writer_done_sending.get_nowait() == ("req-1", False)
    assert p_worker._effective_pp_producers_for_remote("decode", 0) == 4


def test_push_non_mtp_speculation_has_zero_mtp_depth(empty_push_producer):
    worker, _ = empty_push_producer
    worker.vllm_config.speculative_config = SimpleNamespace(
        method="ngram", num_speculative_tokens=5
    )
    worker._set_push_handshake_metadata()
    assert worker.xfer_handshake_metadata.mtp_depth == 0


@pytest.mark.parametrize("enforce_hash", [True, False])
@pytest.mark.parametrize(
    "local,remote", [(0, 0), (5, 5), (0, 5), (5, 0), (3, 5), (0, None)]
)
def test_push_mtp_depth_before_peer_install(
    empty_push_producer, monkeypatch, local, remote, enforce_hash
):
    import msgspec

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        handshake,
    )

    worker, _ = empty_push_producer
    if local:
        worker.vllm_config.speculative_config = SimpleNamespace(
            method="mtp", num_speculative_tokens=local
        )
        worker._set_push_handshake_metadata()

    # The first TP rank matches. A failure on the second must reject both,
    # even when heterogeneous PP allows the compatibility hash to differ.
    wire = msgspec.msgpack.decode(
        msgspec.msgpack.encode(worker.xfer_handshake_metadata)
    )
    agent = msgspec.msgpack.decode(wire["agent_metadata_bytes"])
    agent.update(engine_id="decode", pp_split="40", pp_rank=0)
    wire["compatibility_hash"] = "different"

    def reply(rank, depth):
        payload = dict(wire)
        payload["agent_metadata_bytes"] = msgspec.msgpack.encode(
            dict(agent, tp_rank=rank)
        )
        if depth is None:
            payload.pop("mtp_depth", None)
        else:
            payload["mtp_depth"] = depth
        return msgspec.msgpack.encode(payload)

    sock = MagicMock()
    sock.recv.side_effect = [reply(0, local), reply(1, remote)]
    monkeypatch.setattr(handshake, "zmq_ctx", lambda *_: contextlib.nullcontext(sock))
    worker.use_host_buffer = True
    worker.pcp_size = worker.dcp_size = 1
    worker._handshake_uses_pp_tuple_protocol = False
    worker.enforce_compat_hash = enforce_hash
    worker.transfer_topo = MagicMock()
    worker.transfer_topo.handshake_target_ranks.return_value = [0, 1]
    worker._install_fetched_handshake = MagicMock()
    if local == remote:
        worker._nixl_handshake("localhost", 1234, 2, "decode", remote_pp_split="40")
        worker._install_fetched_handshake.assert_called_once()
        assert wire["mtp_depth"] == local
    else:
        error = (
            "mtp_depth"
            if remote is None
            else (f"MTP depth mismatch: local={local}, remote={remote}")
        )
        with pytest.raises(RuntimeError, match=error):
            worker._nixl_handshake("localhost", 1234, 2, "decode", remote_pp_split="40")
        worker._install_fetched_handshake.assert_not_called()
    assert sock.recv.call_count == 2


def test_native_nixl_vram_v41_push_write_end_to_end(monkeypatch):
    """End-to-end VRAM NIXL WRITE test for V4.1 multi-ratio + paired scales + middle block slice."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/Iluvatar GPU required for native NIXL VRAM smoke test")
    nixl_api = pytest.importorskip("nixl._api")
    import time
    import uuid

    import msgspec
    from vllm.distributed.nixl_utils import NixlWrapper

    from vllm_iluvatar.models.deepseek_v41 import compressed_kv
    from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
        PAYLOAD_PAGE_BYTES,
        plan_scale_layout,
    )
    from vllm_iluvatar.models.deepseek_v41.indexer_kv import (
        SPLIT_INDEXER_FORMAT,
        plan_indexer_scales,
    )

    I8G64 = resolve_quantized_kv_format("i8g64")
    monkeypatch.setattr(compressed_kv, "main_kv_format", lambda: I8G64)
    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "i8g64")
    monkeypatch.setenv("VLLM_ILU_DS41_INDEXER_KV_LAYOUT", "split")
    monkeypatch.setenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", "int8")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    main_layer = "model.layers.2.attn"
    idx_layer = "model.layers.2.attn.indexer.k_cache"
    fwd_layer = "model.layers.10.attn"
    swa_layer = "model.layers.2.attn.swa_cache"
    monkeypatch.setattr(skip_layers, "_SKIP_LAYERS", {fwd_layer, swa_layer})

    main_spec = MLAAttentionSpec(
        block_size=I8G64.rows_per_page(512) * 2,
        tokens_per_state=2,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        state_content_bytes=I8G64.payload_bytes(512),
        cache_dtype_str=I8G64.name,
    )
    idx_spec = MLAAttentionSpec(
        block_size=I8G64.rows_per_page(512) * 2,
        tokens_per_state=2,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.uint8,
        state_content_bytes=128,
        cache_dtype_str=SPLIT_INDEXER_FORMAT,
    )
    swa_spec = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        sliding_window=128,
        bounded_replay=True,
        state_content_bytes=584,
        cache_dtype_str="fp8_ds_mla",
        model_version="deepseek_v4",
    )
    page = PAYLOAD_PAGE_BYTES

    def _build_side(role: str, num_blocks: int, include_forwarder: bool, seed: int):
        layer_list = [main_layer, idx_layer, swa_layer]
        if include_forwarder:
            layer_list.insert(0, fwd_layer)
        total_bytes = num_blocks * page * len(layer_list)
        tensors = [
            SimpleNamespace(
                size=total_bytes,
                layers=[lname],
                offset=slot_idx * num_blocks * page,
                layer_stride=num_blocks * page,
                block_stride=page,
            )
            for slot_idx, lname in enumerate(layer_list)
        ]
        groups = []
        if include_forwarder:
            groups.append(
                SimpleNamespace(
                    layer_names=[fwd_layer],
                    kv_cache_spec=main_spec,
                    is_eagle_group=False,
                )
            )
        groups.extend(
            [
                SimpleNamespace(
                    layer_names=[main_layer],
                    kv_cache_spec=main_spec,
                    is_eagle_group=False,
                ),
                SimpleNamespace(
                    layer_names=[idx_layer],
                    kv_cache_spec=idx_spec,
                    is_eagle_group=False,
                ),
                SimpleNamespace(
                    layer_names=[swa_layer],
                    kv_cache_spec=swa_spec,
                    is_eagle_group=False,
                ),
            ]
        )
        kv_cfg = SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=groups,
            transfer_groups=tuple(groups),
            kv_cache_tensors=tensors,
        )

        if role == "kv_producer":
            idx_t = torch.arange(total_bytes, dtype=torch.int64, device=device)
            payload_buf = ((idx_t + (idx_t // page) * 31 + seed) % 251).to(torch.uint8)
        else:
            payload_buf = torch.full(
                (total_bytes,), 0xEE, dtype=torch.uint8, device=device
            )

        slot_of = {lname: i for i, lname in enumerate(layer_list)}
        kv_caches = {}
        if include_forwarder:
            kv_caches[fwd_layer] = torch.as_strided(
                payload_buf,
                size=(
                    num_blocks,
                    I8G64.rows_per_page(512),
                    I8G64.payload_bytes(512),
                ),
                stride=(page, I8G64.payload_bytes(512), 1),
                storage_offset=slot_of[fwd_layer] * num_blocks * page,
            )
        kv_caches[main_layer] = torch.as_strided(
            payload_buf,
            size=(
                num_blocks,
                I8G64.rows_per_page(512),
                I8G64.payload_bytes(512),
            ),
            stride=(page, I8G64.payload_bytes(512), 1),
            storage_offset=slot_of[main_layer] * num_blocks * page,
        )
        kv_caches[idx_layer] = torch.as_strided(
            payload_buf,
            size=(num_blocks * 2, 256, 128),
            stride=(page // 2, 128, 1),
            storage_offset=slot_of[idx_layer] * num_blocks * page,
        )
        kv_caches[swa_layer] = torch.as_strided(
            payload_buf,
            size=(num_blocks, 64, 584),
            stride=(page, 584, 1),
            storage_offset=slot_of[swa_layer] * num_blocks * page,
        )

        main_scale_layout = plan_scale_layout(kv_cfg, I8G64)
        main_scale_elems = main_scale_layout.scale_bytes // 2
        if role == "kv_producer":
            s_idx = torch.arange(
                main_scale_layout.scale_bytes, dtype=torch.int64, device=device
            )
            main_scale_buf = ((s_idx + 53) % 251).to(torch.uint8).view(torch.float16)
        else:
            main_scale_buf = torch.empty(
                main_scale_elems, dtype=torch.float16, device=device
            )
            main_scale_buf.view(torch.uint8).fill_(0xEE)

        scale_views = {}
        for lname in [fwd_layer, main_layer] if include_forwarder else [main_layer]:
            mp = main_scale_layout.placements[lname]
            scale_views[lname] = torch.as_strided(
                main_scale_buf,
                size=(num_blocks, mp.rows, mp.groups),
                stride=(mp.block_stride_elements, mp.groups, 1),
                storage_offset=mp.offset_elements,
            )

        idx_scale_layout = plan_indexer_scales(kv_cfg)
        idx_scale_elems = idx_scale_layout.nbytes // 4
        if role == "kv_producer":
            is_idx = torch.arange(
                idx_scale_layout.nbytes, dtype=torch.int64, device=device
            )
            idx_scale_buf = ((is_idx + 97) % 251).to(torch.uint8).view(torch.float32)
        else:
            idx_scale_buf = torch.empty(
                idx_scale_elems, dtype=torch.float32, device=device
            )
            idx_scale_buf.view(torch.uint8).fill_(0xEE)
        ip = idx_scale_layout.placements[idx_layer]
        scale_views[idx_layer] = idx_scale_buf[
            ip.offset : ip.offset + num_blocks * ip.rows_per_manager_block
        ].view(num_blocks * 2, ip.rows_per_manager_block // 2)

        vllm_cfg = _v41_vllm_config(
            role=role, pp_size=2 if include_forwarder else 1, tp_size=1
        )
        vllm_cfg.compilation_config.static_forward_context = {
            k: SimpleNamespace(kv_cache_scales=v) for k, v in scale_views.items()
        }

        token = uuid.uuid4().hex[:8]
        engine_id = f"{role}-{token}"
        agent_cfg = nixl_api.nixl_agent_config(backends=["UCX"], num_threads=1)
        w = object.__new__(IluNixlPushConnectorWorker)
        w.vllm_config = vllm_cfg
        w.kv_transfer_config = vllm_cfg.kv_transfer_config
        w.dsv41_layout = resolve_dsv41_layout(vllm_cfg)
        w._host_staging_producer = False
        w._pool = None
        w._wire_plan = None
        w._hetero_cfg = SimpleNamespace(enabled=False)
        w.use_host_buffer = False
        w._mixed_mem_types = False
        w._empty_producer_rank = False
        w._logical_num_blocks = num_blocks
        w._scheduler_block_size = 256
        w._physical_blocks_per_logical_kv_block = 1
        w.num_blocks = num_blocks
        w.block_size = 256
        w.kv_cache_config = kv_cfg
        w.engine_id = engine_id
        w.tp_rank = 0
        w.world_size = 1
        w.transfer_tp_rank = 0
        w.transfer_tp_size = 1
        w.dcp_size = 1
        w.pcp_size = 1
        w.pp_rank = 0
        w.pp_world_size = 2 if include_forwarder else 1
        w.pp_split = "20,20" if include_forwarder else "40"
        w.use_mla = True
        w._has_mamba = False
        w._is_hma_required = True
        w.model_config = vllm_cfg.model_config
        w.attn_backends = []
        w.backend_name = "FLASHMLA_SPARSE"
        w.kv_cache_layout = "LBNHC"
        w._mamba_ssm_size = (0, 0)
        w._group_spec_types = tuple(type(g.kv_cache_spec) for g in groups)
        w.nixl_memory_type = "VRAM"
        w.nixl_backends = ["UCX"]
        w.nixl_wrapper = NixlWrapper(engine_id, agent_cfg)
        w._registered_descs = []
        w.region_mem_types = []
        w.dst_region_mem_types = {}
        w.dst_region_num_blocks = {}
        w.dst_region_group_ids = {}
        w.dst_uses_region_group_mapping = {}
        w.kv_caches_base_addr = {engine_id: {}}
        w.dst_num_blocks = {}
        w.src_xfer_handles_by_block_size = {}
        w.src_xfer_handles_by_tp_ratio = {}
        w.dst_xfer_side_handles = defaultdict(dict)
        w.tp_mappings = {}
        w._remote_agents = defaultdict(dict)
        w._remote_pp_size_by_engine = {}
        w._remote_pp_split_by_engine = {}
        w.local_region_ids_by_group = {}
        w.remote_region_ids_by_group = {}
        w.region_pairings = {}
        w._remote_desc_cumsum = {}
        w._inactive_remote_keys = {}
        w._engine_last_active = {}
        w._engine_ttl = 0.0
        w._handshake_lock = threading.RLock()
        w._sending_transfers = defaultdict(list)
        w._send_failures = set()
        w._sending_transfers_lock = threading.Lock()
        w._writer_done_sending = queue.Queue()
        w._push_writer_thread = MagicMock()
        torch.cuda.synchronize()
        w.register_kv_caches(kv_caches)
        return w, kv_caches, scale_views

    p_worker, p_kv, p_scales = _build_side("kv_producer", 6, True, 17)
    d_worker, d_kv, d_scales = _build_side("kv_consumer", 5, False, 0)
    try:
        p_meta = msgspec.msgpack.decode(
            p_worker.xfer_handshake_metadata.agent_metadata_bytes,
            type=IluNixlPushAgentMetadata,
        )
        d_worker.nixl_wrapper.add_remote_agent(p_meta.agent_metadata)
        d_meta = msgspec.msgpack.decode(
            d_worker.xfer_handshake_metadata.agent_metadata_bytes,
            type=IluNixlPushAgentMetadata,
        )
        d_agent = p_worker.add_remote_agent(
            d_meta,
            remote_tp_rank=0,
            remote_tp_size=1,
            remote_pp_rank=0,
            remote_pp_size=1,
        )
        p_worker._remote_agents[d_worker.engine_id][0] = d_agent

        # P prompt blocks: main=[1,2,3,4,5], idx=[5,4,3,2,1]; D prefix hit=1, replay=2
        # -> D asks for 2 middle blocks starting at index 1 into D blocks [3,1] & [0,4].
        reg_data = {
            "request_id": "d-e2e-1",
            "producer_request_id": "p-e2e-1",
            "decode_engine_id": d_worker.engine_id,
            "decode_host": "127.0.0.1",
            "decode_port": 0,
            "decode_tp_size": 1,
            "decode_pp_size": 1,
            "decode_pp_split": "40",
            "local_block_ids": ([3, 1], [0, 4], []),
            "remote_block_starts": [1, 1, -1],
        }
        p_worker._do_start_push_kv(
            "p-e2e-1",
            ([0], [1, 2, 3, 4, 5], [5, 4, 3, 2, 1], []),
            reg_data,
        )

        handles = p_worker._sending_transfers["p-e2e-1"]
        assert len(handles) == 1
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            state = p_worker.nixl_wrapper.check_xfer_state(handles[0])
            if state == "DONE":
                break
            assert state == "PROC", f"unexpected NIXL state: {state}"
            time.sleep(0.005)
        else:
            pytest.fail("NIXL WRITE transfer timed out")
        torch.cuda.synchronize()

        # Verify main payload + FP16 scales: P [2, 3] -> D [3, 1]
        assert torch.equal(d_kv[main_layer][3], p_kv[main_layer][2])
        assert torch.equal(d_kv[main_layer][1], p_kv[main_layer][3])
        assert torch.equal(
            d_scales[main_layer][3].view(torch.uint8),
            p_scales[main_layer][2].view(torch.uint8),
        )
        assert torch.equal(
            d_scales[main_layer][1].view(torch.uint8),
            p_scales[main_layer][3].view(torch.uint8),
        )

        # Verify r=2 split indexer payload + FP32 scales: P sched [4, 3] -> D sched [0, 4]
        assert torch.equal(d_kv[idx_layer][0:2], p_kv[idx_layer][8:10])
        assert torch.equal(d_kv[idx_layer][8:10], p_kv[idx_layer][6:8])
        assert torch.equal(
            d_scales[idx_layer][0:2].view(torch.uint8),
            p_scales[idx_layer][8:10].view(torch.uint8),
        )
        assert torch.equal(
            d_scales[idx_layer][8:10].view(torch.uint8),
            p_scales[idx_layer][6:8].view(torch.uint8),
        )

        # Untouched D blocks and skipped SWA stay sentinel 0xEE!
        assert torch.all(d_kv[main_layer][0] == 0xEE)
        assert torch.all(d_kv[swa_layer] == 0xEE)
    finally:
        for worker in (p_worker, d_worker):
            for handles in worker._sending_transfers.values():
                for h in handles:
                    worker.nixl_wrapper.release_xfer_handle(h)
            for engine_handles in worker.dst_xfer_side_handles.values():
                for h in engine_handles.values():
                    worker.nixl_wrapper.release_dlist_handle(h)
            for h in worker.src_xfer_handles_by_block_size.values():
                worker.nixl_wrapper.release_dlist_handle(h)
            for desc in worker._registered_descs:
                worker.nixl_wrapper.deregister_memory(desc, backends=["UCX"])


def test_native_nixl_vram_glm5_flash_push_write_end_to_end(monkeypatch):
    """End-to-end VRAM NIXL WRITE test for GLM-5.3-Flash P(TP=1,7g) -> D(TP=2,6g) hetero PP+TP!"""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/Iluvatar GPU required for native NIXL VRAM smoke test")
    nixl_api = pytest.importorskip("nixl._api")
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
    import vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils as ssm_conv_mod

    monkeypatch.setattr(ssm_conv_mod, "is_conv_state_dim_first", lambda: True)
    import time
    import uuid

    import msgspec
    from vllm.distributed.nixl_utils import NixlWrapper
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import KVCacheLayout

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    mla_page = 4096
    idx_page = 1024
    num_blocks = 4

    def _mamba_spec_for_tp(tp: int) -> MambaSpec:
        return MambaSpec(
            shapes=((16 // tp, 4), (4 // tp, 2, 16)),
            dtypes=(torch.float16, torch.float32),
            block_size=128,
            page_size_padded=mla_page,
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        )

    mla_spec = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=32, dtype=torch.uint8
    )
    idx_spec = MLAAttentionSpec(
        block_size=128,
        tokens_per_state=4,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.uint8,
    )
    tail_spec = KpoolTailSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=32,
        head_size_v=0,
        dtype=torch.uint8,
        sliding_window=16,
        page_size_padded=idx_page,
    )

    p_total = num_blocks * (mla_page + idx_page)
    p_buf = torch.arange(p_total, dtype=torch.int64, device=device)
    p_buf = ((p_buf * 7 + 13) % 251).to(torch.uint8)
    p_mla_name = "model.layers.3.self_attn.mla_attn"
    p_idx_name = "model.layers.3.self_attn.indexer.k_cache"
    p_tail_name = "model.layers.3.self_attn.indexer.tail_cache"
    p_mambas = [f"model.layers.{i}.linear_attn" for i in (0, 1, 2, 4, 5)]

    p_kv = {
        p_mla_name: torch.as_strided(
            p_buf,
            size=(num_blocks, 1, 128, 32),
            stride=(mla_page, mla_page, 32, 1),
            storage_offset=0,
        ),
        p_idx_name: torch.as_strided(
            p_buf,
            size=(num_blocks, 1, 32, 32),
            stride=(idx_page, idx_page, 32, 1),
            storage_offset=num_blocks * mla_page,
        ),
        p_tail_name: torch.as_strided(
            p_buf,
            size=(num_blocks, 1, 32, 32),
            stride=(idx_page, idx_page, 32, 1),
            storage_offset=num_blocks * mla_page,
        ),
    }
    for m_name in p_mambas:
        p_kv[m_name] = torch.as_strided(
            p_buf, size=(num_blocks, mla_page), stride=(mla_page, 1), storage_offset=0
        )

    p_mamba_spec = _mamba_spec_for_tp(1)
    p_attn_uniform = UniformTypeKVCacheSpecs.from_specs(
        {p_mla_name: mla_spec, p_idx_name: idx_spec}
    )
    p_tail_uniform = UniformTypeKVCacheSpecs.from_specs({p_tail_name: tail_spec})
    assert p_attn_uniform is not None and p_tail_uniform is not None
    p_groups = [
        KVCacheGroupSpec([p_mla_name, p_idx_name], p_attn_uniform),
        KVCacheGroupSpec([p_tail_name], p_tail_uniform),
        *[KVCacheGroupSpec([m_name], p_mamba_spec) for m_name in p_mambas],
    ]
    p_cfg = SimpleNamespace(
        use_v2_model_runner=True,
        model_config=SimpleNamespace(
            model="glm5-flash",
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(
                model_type="glm5_next", num_hidden_layers=45
            ),
            hf_config=SimpleNamespace(model_type="glm5_next", num_hidden_layers=45),
            use_mla=True,
            get_total_num_kv_heads=lambda: 1,
            get_head_size=lambda: 32,
            get_total_num_hidden_layers=lambda: 45,
        ),
        cache_config=SimpleNamespace(
            block_size=128,
            cache_dtype="bfloat16",
            mamba_cache_mode="align",
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=8,
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_index=0,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_producer",
            kv_connector="IluNixlPushConnector",
            engine_id="glm-p",
            kv_buffer_device="cuda",
            get_from_extra_config=lambda _k, default=None: default,
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        speculative_config=None,
    )
    p_kv_cfg = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=p_groups,
        transfer_groups=tuple(p_groups),
        transfer_group_index_by_layer={
            lname: gidx
            for gidx, grp in enumerate(p_groups)
            for lname in grp.layer_names
        },
        kv_cache_tensors=[],
    )

    def _make_glm_worker(
        vllm_cfg,
        kv_cfg,
        tp_rank: int,
        tp_size: int,
        pp_rank: int,
        pp_size: int,
        pp_split: str,
    ):
        from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import (
            derive_mamba_conv_split,
        )

        token = uuid.uuid4().hex[:8]
        eid = f"{vllm_cfg.kv_transfer_config.engine_id}-{token}"
        agent_cfg = nixl_api.nixl_agent_config(backends=["UCX"], num_threads=1)
        w = object.__new__(IluNixlPushConnectorWorker)
        w.vllm_config = vllm_cfg
        w.kv_transfer_config = vllm_cfg.kv_transfer_config
        w.kv_buffer_device = "cuda"
        w.dsv41_layout = None
        w._host_staging_producer = False
        w._pool = None
        w._wire_plan = None
        w._hetero_cfg = SimpleNamespace(enabled=False)
        w.use_host_buffer = False
        w.host_xfer_buffers = {}
        w._mixed_mem_types = False
        w._empty_producer_rank = False
        w._virtual_packed_regions = False
        w.packed_block_stride = 0
        w._bypass_upstream_pp_hma_guard = pp_size > 1
        w._supports_pp_hma = False
        w._is_csa_linear = False
        w._ple_group_index = None
        w._ple_region_index = None
        w._has_packed_cache = False
        w._logical_num_blocks = num_blocks
        w._scheduler_block_size = 128
        w._physical_blocks_per_logical_kv_block = 1
        w.num_blocks = num_blocks
        w.block_size = 128
        w.kv_cache_config = kv_cfg
        w.engine_id = eid
        w.tp_rank = tp_rank
        w.world_size = tp_size
        w.transfer_tp_rank = tp_rank
        w.transfer_tp_size = tp_size
        w.dcp_size = 1
        w.pcp_size = 1
        w.pp_rank = pp_rank
        w.pp_size = pp_size
        w.pp_world_size = pp_size
        w.pp_split = pp_split
        w.use_mla = True
        w._has_mamba = True
        w._is_hma_required = True
        w.model_config = vllm_cfg.model_config
        w.attn_backends = []
        w.backend_name = "FLASHMLA_SPARSE"
        w.kv_cache_layout = "LBNHC"
        w.host_buffer_kv_cache_layout = "LBNHC"
        w._layer_specs = IluNixlPushWorkerMixin._layer_specs_for_config(kv_cfg)
        m_spec = next(s for s in w._layer_specs.values() if isinstance(s, MambaSpec))
        w._conv_decomp = derive_mamba_conv_split(m_spec, tp_size)
        w._mamba_ssm_size = w._conv_decomp.ssm_sizes
        w._group_spec_types = tuple(
            MLAAttentionSpec
            if isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs)
            and any(
                isinstance(s, MLAAttentionSpec)
                for s in g.kv_cache_spec.kv_cache_specs.values()
            )
            else (
                KpoolTailSpec
                if isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs)
                else type(g.kv_cache_spec)
            )
            for g in kv_cfg.transfer_groups
        )
        w.nixl_memory_type = "VRAM"
        w.nixl_backends = ["UCX"]
        w.nixl_wrapper = NixlWrapper(eid, agent_cfg)
        w._registered_descs = []
        w.block_len_per_layer = []
        w.block_stride_per_layer = []
        w.region_group_ids = []
        w.region_names = []
        w.region_num_blocks = []
        w.region_mem_types = []
        w._region_is_mla = []
        w._ssm_region_indices = []
        w._scratch_region_indices = []
        w.region_members = []
        w._transfer_layer_names = ()
        w._transfer_layer_region_indices = ()
        w._transfer_layer_group_ids = ()
        w.dst_region_mem_types = {}
        w.dst_region_num_blocks = {}
        w.dst_region_group_ids = {}
        w.dst_uses_region_group_mapping = {}
        w.kv_caches_base_addr = defaultdict(dict)
        w.dst_num_blocks = {}
        w.src_xfer_handles_by_block_size = {}
        w.src_blocks_data_by_block_size = {}
        w.src_xfer_handles_by_tp_ratio = {}
        w.dst_xfer_side_handles = defaultdict(dict)
        w.tp_mappings = {}
        w._remote_agents = defaultdict(dict)
        w._remote_pp_size_by_engine = {}
        w._remote_pp_split_by_engine = {}
        w.local_region_ids_by_group = {}
        w.remote_region_ids_by_group = {}
        w.region_pairings = {}
        w._mamba_hma_routes = {}
        w._remote_fa_num_regions = {}
        w._selected_ssm_remote_region_ids = {}
        w._remote_desc_cumsum = {}
        w._inactive_remote_keys = {}
        w._engine_last_active = {}
        w._engine_ttl = 0.0
        w._handshake_lock = threading.RLock()
        w._handshake_futures = {}
        w._sending_transfers = defaultdict(list)
        w._send_failures = set()
        w._sending_transfers_lock = threading.Lock()
        w._writer_done_sending = queue.Queue()
        w._push_writer_thread = MagicMock()
        return w

    d_mla_names = [
        "model.layers.3.self_attn.mla_attn",
        "model.layers.7.self_attn.mla_attn",
    ]
    d_idx_names = [
        "model.layers.3.self_attn.indexer.k_cache",
        "model.layers.7.self_attn.indexer.k_cache",
    ]
    d_tail_names = [
        "model.layers.3.self_attn.indexer.tail_cache",
        "model.layers.7.self_attn.indexer.tail_cache",
    ]
    d_mamba_groups_names = [
        ["model.layers.0.linear_attn", "model.layers.5.linear_attn"],
        ["model.layers.1.linear_attn", "model.layers.6.linear_attn"],
        ["model.layers.2.linear_attn", "model.layers.8.linear_attn"],
        ["model.layers.4.linear_attn", "model.layers.9.linear_attn"],
    ]
    d_mamba_spec = _mamba_spec_for_tp(2)
    d_attn_uniform = UniformTypeKVCacheSpecs.from_specs(
        {
            d_mla_names[0]: mla_spec,
            d_idx_names[0]: idx_spec,
            d_mla_names[1]: mla_spec,
            d_idx_names[1]: idx_spec,
        }
    )
    d_tail_uniform = UniformTypeKVCacheSpecs.from_specs(
        {d_tail_names[0]: tail_spec, d_tail_names[1]: tail_spec}
    )
    assert d_attn_uniform is not None and d_tail_uniform is not None
    d_groups = [
        KVCacheGroupSpec([*d_mla_names, *d_idx_names], d_attn_uniform),
        KVCacheGroupSpec(d_tail_names, d_tail_uniform),
        *[KVCacheGroupSpec(names, d_mamba_spec) for names in d_mamba_groups_names],
    ]
    d_kv_cfg = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=d_groups,
        transfer_groups=tuple(d_groups),
        transfer_group_index_by_layer={
            lname: gidx
            for gidx, grp in enumerate(d_groups)
            for lname in grp.layer_names
        },
        kv_cache_tensors=[],
    )

    d_total = num_blocks * (2 * mla_page + 2 * idx_page)
    d_workers = []
    d_kvs = []

    p_worker = _make_glm_worker(p_cfg, p_kv_cfg, 0, 1, 0, 8, "6,6,6,6,6,6,5,4")
    torch.cuda.synchronize()
    p_worker.register_kv_caches(p_kv)

    d_engine_id = f"glm-d-{uuid.uuid4().hex[:8]}"
    for d_tp_rank in range(2):
        d_cfg = SimpleNamespace(
            use_v2_model_runner=True,
            model_config=p_cfg.model_config,
            cache_config=p_cfg.cache_config,
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=2,
                tensor_parallel_size=2,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                data_parallel_index=0,
            ),
            scheduler_config=p_cfg.scheduler_config,
            kv_transfer_config=SimpleNamespace(
                kv_role="kv_consumer",
                kv_connector="IluNixlPushConnector",
                engine_id=d_engine_id,
                kv_buffer_device="cuda",
                get_from_extra_config=lambda _k, default=None: default,
            ),
            compilation_config=p_cfg.compilation_config,
            speculative_config=None,
        )
        d_buf = torch.full((d_total,), 0xDD, dtype=torch.uint8, device=device)
        d_kv = {}
        for i, mla_n in enumerate(d_mla_names):
            off = i * num_blocks * mla_page
            d_kv[mla_n] = torch.as_strided(
                d_buf,
                size=(num_blocks, 1, 128, 32),
                stride=(mla_page, mla_page, 32, 1),
                storage_offset=off,
            )
            for grp_names in d_mamba_groups_names:
                d_kv[grp_names[i]] = torch.as_strided(
                    d_buf,
                    size=(num_blocks, mla_page),
                    stride=(mla_page, 1),
                    storage_offset=off,
                )
        idx_base = 2 * num_blocks * mla_page
        for i, idx_n in enumerate(d_idx_names):
            off = idx_base + i * num_blocks * idx_page
            d_kv[idx_n] = torch.as_strided(
                d_buf,
                size=(num_blocks, 1, 32, 32),
                stride=(idx_page, idx_page, 32, 1),
                storage_offset=off,
            )
            d_kv[d_tail_names[i]] = torch.as_strided(
                d_buf,
                size=(num_blocks, 1, 32, 32),
                stride=(idx_page, idx_page, 32, 1),
                storage_offset=off,
            )
        dw = _make_glm_worker(d_cfg, d_kv_cfg, d_tp_rank, 2, 0, 2, "23,22")
        dw.nixl_wrapper = NixlWrapper(
            f"{d_engine_id}-r{d_tp_rank}",
            nixl_api.nixl_agent_config(backends=["UCX"], num_threads=1),
        )
        dw.engine_id = d_engine_id
        torch.cuda.synchronize()
        dw.register_kv_caches(d_kv)
        d_workers.append(dw)
        d_kvs.append(d_kv)

    try:
        for d_tp_rank, dw in enumerate(d_workers):
            d_meta = msgspec.msgpack.decode(
                dw.xfer_handshake_metadata.agent_metadata_bytes,
                type=IluNixlPushAgentMetadata,
            )
            agent = p_worker.add_remote_agent(
                d_meta,
                remote_tp_rank=d_tp_rank,
                remote_tp_size=2,
                remote_pp_rank=0,
                remote_pp_size=2,
            )
            p_worker._remote_agents[d_engine_id][d_tp_rank] = agent

        reg_data = {
            "request_id": "glm-d-req-1",
            "producer_request_id": "glm-p-req-1",
            "decode_engine_id": d_engine_id,
            "decode_host": "127.0.0.1",
            "decode_port": 0,
            "decode_tp_size": 2,
            "decode_pp_size": 2,
            "decode_pp_split": "23,22",
            "local_block_ids": ([2], [], [1], [], [], []),
        }
        p_worker._do_start_push_kv(
            "glm-p-req-1",
            ([1], [], [], [], [], [], [3]),
            reg_data,
        )

        handles = p_worker._sending_transfers["glm-p-req-1"]
        assert len(handles) == 2
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            states = [p_worker.nixl_wrapper.check_xfer_state(h) for h in handles]
            if all(s == "DONE" for s in states):
                break
            time.sleep(0.005)
        else:
            pytest.fail("GLM-5.3-Flash NIXL WRITE transfer timed out")
        torch.cuda.synchronize()

        for d_tp_rank in range(2):
            assert torch.equal(
                d_kvs[d_tp_rank][d_mla_names[0]][2],
                p_kv[p_mla_name][1],
            )
            assert torch.equal(
                d_kvs[d_tp_rank][d_idx_names[0]][2],
                p_kv[p_idx_name][1],
            )
            p_m5_blk3 = p_kv["model.layers.5.linear_attn"][3]
            d_m5_blk1 = d_kvs[d_tp_rank]["model.layers.5.linear_attn"][1]
            assert torch.equal(
                d_m5_blk1[0:16],
                p_m5_blk3[d_tp_rank * 16 : (d_tp_rank + 1) * 16],
            )
            assert torch.equal(
                d_m5_blk1[16:32],
                p_m5_blk3[32 + d_tp_rank * 16 : 32 + (d_tp_rank + 1) * 16],
            )
            assert torch.equal(
                d_m5_blk1[32:64],
                p_m5_blk3[64 + d_tp_rank * 32 : 64 + (d_tp_rank + 1) * 32],
            )
            assert torch.equal(
                d_m5_blk1[64:320],
                p_m5_blk3[128 + d_tp_rank * 256 : 128 + (d_tp_rank + 1) * 256],
            )
            assert torch.all(d_m5_blk1[320:] == 0xDD)
    finally:
        for worker in [p_worker, *d_workers]:
            for handles in worker._sending_transfers.values():
                for h in handles:
                    worker.nixl_wrapper.release_xfer_handle(h)
            for engine_handles in worker.dst_xfer_side_handles.values():
                for h in engine_handles.values():
                    worker.nixl_wrapper.release_dlist_handle(h)
            for split_handles in worker.src_xfer_handles_by_tp_ratio.values():
                for h in split_handles:
                    worker.nixl_wrapper.release_dlist_handle(h)
            for h in worker.src_xfer_handles_by_block_size.values():
                worker.nixl_wrapper.release_dlist_handle(h)
            for desc in worker._registered_descs:
                worker.nixl_wrapper.deregister_memory(desc, backends=["UCX"])


# =====================================================================
# PR #180 & PR #263 Regression Tests for IluNixlPushConnector
# =====================================================================


def test_pr180_remote_engine_replacement_tracks_and_cleans_up_after_drain():
    """Ensure restarted remote engines at the same (host, port) are tracked and cleaned up in push mode."""
    w = object.__new__(IluNixlPushConnectorWorker)
    w._handshake_lock = threading.RLock()
    w._handshake_futures = {}
    w._push_engine_by_address = {}
    w._engine_by_address = {}
    w._remote_agents = {
        "d-old": {0: "agent-d-old-0"},
        "d-new": {0: "agent-d-new-0"},
    }
    w._engine_last_active = {"d-old": 1.0, "d-new": 2.0}
    w._engine_clock_offset = {"d-old": 0.0, "d-new": 0.0}
    w.dst_xfer_side_handles = {"d-old": {0: 701}, "d-new": {0: 702}}
    w.kv_caches_base_addr = {"d-old": {0: [100]}, "d-new": {0: [200]}}
    w.dst_num_blocks = {"d-old": 8, "d-new": 8}
    w.dst_region_num_blocks = {"d-old": [8], "d-new": [8]}
    w.dst_region_group_ids = {"d-old": [0], "d-new": [0]}
    w.dst_uses_region_group_mapping = {"d-old": False, "d-new": False}
    w.dst_region_mem_types = {"d-old": ["VRAM"], "d-new": ["VRAM"]}
    w.tp_mappings = {"d-old": MagicMock(), "d-new": MagicMock()}
    w.region_pairings = {"d-old": {0: []}, "d-new": {0: []}}
    w._mamba_hma_routes = {"d-old": {0: []}, "d-new": {0: []}}
    w._remote_desc_cumsum = {"d-old": {0: np.zeros(1)}, "d-new": {0: np.zeros(1)}}
    w.local_region_ids_by_group = {"d-old": {}, "d-new": {}}
    w.remote_region_ids_by_group = {"d-old": {}, "d-new": {}}
    w._remote_pp_size_by_engine = {"d-old": 1, "d-new": 1}
    w._remote_pp_split_by_engine = {"d-old": "40", "d-new": "40"}
    w.transfer_topo = MagicMock()
    w._recving_metadata = {}
    w._reg_send_inbox = queue.Queue()
    w._deferred_push_inbox = queue.Queue()
    w._sending_transfers_lock = threading.Lock()
    w._inflight_send_engines = {"req-inflight": "d-old"}
    w._pending_d_registrations = {}
    w._chunk_lock = threading.Lock()
    w._chunk_pending = {}
    w._chunk_plans = {}
    w._chunk_registrations = {}
    w._push_writer_thread = None
    w.nixl_wrapper = MagicMock()

    # Simulate handshake with d-old followed by restart at same [redacted:private-ip]:5601 -> d-new
    w._track_remote_engine_replacement("d-old", "10.0.0.2", 5601)
    w._track_remote_engine_replacement("d-new", "10.0.0.2", 5601)
    assert w._push_engine_by_address[("10.0.0.2", 5601, False)] == "d-new"

    # While d-old still has an in-flight WRITE, cleanup must hold back!
    w._cleanup_replaced_remote_engines()
    assert "d-old" in w._remote_agents
    w.nixl_wrapper.release_dlist_handle.assert_not_called()

    # Once in-flight WRITE finishes, d-old is torn down while d-new stays intact!
    w._inflight_send_engines.clear()
    w._cleanup_replaced_remote_engines()

    assert "d-old" not in w._remote_agents
    assert "d-old" not in w.region_pairings
    assert "d-old" not in w._mamba_hma_routes
    assert "d-old" not in w._remote_desc_cumsum
    assert "d-new" in w._remote_agents
    w.nixl_wrapper.release_dlist_handle.assert_called_once_with(701)
    w.nixl_wrapper.remove_remote_agent.assert_called_once_with("agent-d-old-0")


def test_pr263_pp_last_stage_layer_range_extends_for_extra_mtp_layers():
    """Verify _pp_layer_range, _ordered_local_layers, and _target_pp_ranks extend last PP rank using layer_region_ids."""
    layer_regs = {
        "model.layers.40.linear_attn": [0],
        "model.layers.43.self_attn.mla_attn": [0],
        # GLM-5.3-Flash MTP layer at index 45 (>= sum(pp_split) == 45, no 'mtp' in name!)
        "model.layers.45.self_attn.mla_attn": [2],
        "model.layers.45.self_attn.indexer.k_cache": [3],
    }
    pp_split = "5,6,5,7,5,7,5,5"  # sum = 45

    assert IluNixlPushWorkerMixin._pp_layer_range(pp_split, 7, layer_regs) == (
        40,
        46,
    )
    # Non-final stages must NOT extend beyond their partition slice.
    assert IluNixlPushWorkerMixin._pp_layer_range(pp_split, 0, layer_regs) == (
        0,
        5,
    )

    w = object.__new__(IluNixlPushConnectorWorker)
    w.pp_split = pp_split
    w.pp_rank = 7
    w.layer_region_ids = layer_regs
    w.kv_cache_config = SimpleNamespace(kv_cache_groups=())
    w.vllm_config = SimpleNamespace(speculative_config=None)

    assert w._pp_local_layer_range() == (40, 46)
    ordered = w._ordered_local_layers()
    assert "model.layers.45.self_attn.mla_attn" in ordered
    assert "model.layers.45.self_attn.indexer.k_cache" in ordered

    # Handshake target PP ranks when D is PP=2 ("23,22" -> sum=45) also includes D stage 1.
    assert w._target_pp_ranks(pp_split, 7, "23,22", layer_regs) == [1]


# =====================================================================
# P0 / P1 / P2 Architectural Optimization Tests
# =====================================================================


def test_p0_async_chunk_handshake_never_blocks_writer():
    """P0-1: _activate_pending_chunks must attach a non-blocking callback instead of fut.result()."""
    from concurrent.futures import Future

    w = object.__new__(IluNixlPushConnectorWorker)
    w._chunk_lock = threading.Lock()
    w._sending_transfers_lock = threading.Lock()
    w._chunk_pending = {
        ("req-async", 0): ChunkPushReqMeta(
            local_block_ids=([1, 2],),
            decode_engine_id="d-slow",
            prefill_tokens=256,
            block_offsets=(0,),
            chunk_index=0,
            is_last_chunk=True,
        )
    }
    w._chunk_plans = {}
    w._chunk_expected_layers = {("req-async", 0): ("model.layers.0.attn",)}
    w._chunk_open = {"req-async"}
    w._chunk_registrations = {}
    w._pending_d_registrations = {
        "req-async": {
            "request_id": "req-async",
            "decode_engine_id": "d-slow",
            "decode_host": "10.0.0.9",
            "decode_port": 5601,
            "decode_tp_size": 2,
            "decode_pp_size": 1,
            "decode_pp_split": "40",
            "local_block_ids": ([10, 11],),
        }
    }
    w._remote_agents = {}
    w.pp_split = "40"
    w.pp_rank = 0
    w.layer_region_ids = {"model.layers.0.attn": [0]}
    w._push_writer_wake = threading.Event()
    w._ensure_req_indices()
    w._pending_reg_index.add("req-async")
    w._chunk_inc_pending_locked("req-async")

    slow_fut: Future = Future()
    # Trap fut.result(): if _activate_pending_chunks tried to block on it, raise AssertionError!
    orig_result = slow_fut.result
    slow_fut.result = lambda *a, **kw: (_ for _ in ()).throw(
        AssertionError("fut.result() must never be called on writer thread!")
    )
    w._ensure_handshake = lambda *a, **kw: slow_fut

    # First pass returns immediately without blocking while handshake is still in-flight!
    w._activate_pending_chunks()
    assert ("req-async", 0) in w._chunk_pending
    assert ("req-async", 0) not in w._chunk_plans
    assert not w._push_writer_wake.is_set()

    # Completing handshake triggers wake callback and next pass commits plan!
    slow_fut.result = orig_result
    w._remote_agents["d-slow"] = {0: "agent-0"}
    slow_fut.set_result({0: "agent-0"})
    assert w._push_writer_wake.is_set()

    w._activate_pending_chunks()
    assert ("req-async", 0) not in w._chunk_pending
    assert ("req-async", 0) in w._chunk_plans


def test_p0_leader_push_reg_and_rle_wire_compression():
    """P0-2: Only D TP leader sends PUSH_REG, and block IDs use compact RLE on the wire."""
    import msgspec
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        PUSH_REG_NOTIF_PREFIX,
    )

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
        decode_push_reg_wire,
        encode_push_reg_wire,
    )

    contiguous_blocks = (list(range(100, 612)), [900, 901, 905])
    reg_payload = {
        "request_id": "req-rle",
        "decode_engine_id": "d-eng",
        "decode_host": "10.0.0.2",
        "decode_port": 5601,
        "decode_tp_size": 8,
        "local_block_ids": contiguous_blocks,
        "remote_engine_id": "p-eng",
        "remote_host": "10.0.0.1",
        "remote_port": 5600,
        "remote_tp_size": 1,
        "remote_pp_size": 8,
        "remote_pp_split": "5,6,5,7,5,7,5,5",
    }
    raw_bytes = msgspec.msgpack.encode(reg_payload)
    rle_bytes = encode_push_reg_wire(reg_payload)
    assert len(rle_bytes) < len(raw_bytes) // 4
    decoded = decode_push_reg_wire(rle_bytes)
    assert decoded["local_block_ids"] == contiguous_blocks

    # Verify D=TP8 -> P=TP1: only tp_rank==0 sends PUSH_REG; tp_rank 1..7 skip!
    sent_by_rank = {}
    for d_tp_rank in range(8):
        dw = object.__new__(IluNixlPushConnectorWorker)
        dw.world_size = 8
        dw.tp_rank = d_tp_rank
        dw.pp_world_size = 1
        dw.pp_rank = 0
        dw.pp_split = "45"
        dw._handshake_lock = threading.RLock()
        dw._remote_agents = {"p-eng": {p: f"p_agent_{p}" for p in range(8)}}
        dw.nixl_wrapper = SimpleNamespace(
            send_notif=lambda agent,
            notif_msg=None,
            r=d_tp_rank: sent_by_rank.setdefault(r, []).append((agent, notif_msg))
        )
        dw._ensure_handshake = lambda *a, **kw: None
        dw._send_registration_to_p("req-rle", reg_payload)

    assert list(sent_by_rank.keys()) == [0]
    assert len(sent_by_rank[0]) == 8
    assert sent_by_rank[0][0][1].startswith(PUSH_REG_NOTIF_PREFIX)


def test_p0_write_once_sealed_chunks_and_p1_hybrid_mamba_split_cadence():
    """P0-3 & P1-1: Intermediate chunks only emit sealed whole blocks, and GLM-5.3-Flash streams MLA per chunk while piggybacking Mamba+Tail on the last chunk."""
    mla_spec = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=512, dtype=torch.bfloat16
    )
    tail_spec = KpoolTailSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=128,
        head_size_v=0,
        dtype=torch.bfloat16,
        sliding_window=16,
    )
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

    mamba_spec = MambaSpec(
        shapes=((16, 4), (4, 2, 16)),
        dtypes=(torch.float16, torch.float32),
        block_size=128,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    groups = [
        KVCacheGroupSpec(["model.layers.3.self_attn.mla_attn"], mla_spec),
        KVCacheGroupSpec(["model.layers.3.self_attn.indexer.tail_cache"], tail_spec),
        KVCacheGroupSpec(["model.layers.0.linear_attn"], mamba_spec),
    ]
    vllm_cfg = _v41_vllm_config(role="kv_producer")
    vllm_cfg.model_config.hf_text_config.model_type = "glm5_next"
    vllm_cfg.num_prefill_lookahead_tokens = 0
    kv_cfg = SimpleNamespace(
        num_blocks=32,
        kv_cache_groups=groups,
        transfer_groups=tuple(groups),
        transfer_group_ids=(0, 1, 2),
        select_transfer_block_ids=lambda ids: tuple(ids),
        has_mamba_layers=True,
    )

    sched = IluNixlPushConnectorScheduler(vllm_cfg, "glm-p", kv_cfg)
    req = SimpleNamespace(
        request_id="req-glm-stream",
        prompt_token_ids=list(
            range(321)
        ),  # backoff 1 -> prefill_tokens = 320 (2.5 blocks of 128!)
        num_prompt_tokens=321,
        _all_token_ids=list(range(321)),
        max_tokens=16,
        kv_transfer_params={
            "do_remote_decode": True,
            "remote_engine_id": "glm-d",
        },
    )
    sched.on_new_request(req)
    assert req.num_prompt_tokens == 320
    sched._maybe_note_chunk_candidate(req)
    assert "req-glm-stream" in sched._chunk_candidates

    # Chunk 0: 192 tokens scheduled -> seals block 0 ([0..128)), leaves block 1 ([128..192)) unsealed!
    meta0 = IluNixlPushConnectorMetadata()
    sched._maybe_emit_chunk(
        meta0,
        "req-glm-stream",
        num_scheduled_tokens=192,
        num_computed_tokens=0,
        new_block_ids=([10, 11], [7], [30, 31]),
    )
    c0 = meta0.reqs_to_send_chunked["req-glm-stream"]
    assert c0.is_last_chunk is False
    # Write-Once: ONLY sealed block [10] emitted for MLA; Tail & Mamba are [] with offset -1!
    assert c0.local_block_ids == ([10], [], [])
    assert c0.block_offsets == (0, -1, -1)

    # Chunk 1 (final): remaining 128 tokens (total 320 -> 3 MLA blocks [10, 11, 12])!
    meta1 = IluNixlPushConnectorMetadata()
    sched._maybe_emit_chunk(
        meta1,
        "req-glm-stream",
        num_scheduled_tokens=128,
        num_computed_tokens=192,
        new_block_ids=([12], [], [32]),
    )
    c1 = meta1.reqs_to_send_chunked["req-glm-stream"]
    assert c1.is_last_chunk is True
    # Block [10] is NEVER re-written! Chunk 1 writes [11, 12] at offset 1, plus Tail [7] and final Mamba slot [32]!
    assert c1.local_block_ids == ([11, 12], [7], [32])
    assert c1.block_offsets == (1, -1, -1)


def test_p0_v2_bitset_dedup_and_fast_err_circuit_breaker():
    """P0-4: Duplicate V2 notifications from the same (src_pp, src_tp) are ignored, and :ERR fails D immediately without waiting 480s."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
        format_push_notif,
    )

    dw = object.__new__(IluNixlPushConnectorWorker)
    dw.engine_id = "decode"
    dw.world_size = 1
    dw.tp_rank = 0
    dw.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
    dw.transfer_topo = SimpleNamespace(tp_ratio=lambda _: 1)
    dw._pending_completion_notifs = queue.Queue()
    dw.consumer_notification_counts_by_req = defaultdict(int)
    dw._recv_notif_bitsets = defaultdict(set)
    dw._recving_metadata = {
        "req-dup": SimpleNamespace(local_block_ids=([1],), remote=None),
        "req-err": SimpleNamespace(local_block_ids=([2],), remote=None),
    }
    dw._recving_transfers = {}
    dw._failed_recv_reqs = queue.Queue()
    dw.pre_recvs = set()
    dw._failed_pre_recvs = set()
    dw._ensure_req_indices()
    dw._recv_meta_index.add("req-dup")
    dw._recv_meta_index.add("req-err")

    # 1. Duplicate V2 notif from (pp=0, tp=0) when expecting 2 stages must NOT prematurely complete!
    n_stage0 = format_push_notif("req-dup", 1, 2, src_pp=0, src_tp=0, status="OK")
    n_stage1 = format_push_notif("req-dup", 1, 2, src_pp=1, src_tp=0, status="OK")
    dw._pending_completion_notifs.put(n_stage0)
    dw._pending_completion_notifs.put(n_stage0)  # duplicate!
    dw._get_new_notifs()
    assert "req-dup" not in dw._recving_transfers
    assert dw.get_push_observability_stats()["duplicate_notifs_ignored"] == 1

    dw._pending_completion_notifs.put(n_stage1)
    dw._get_new_notifs()
    assert "req-dup" in dw._recving_transfers

    # 2. Fast :ERR from stage 0 immediately enqueues req-err into _failed_recv_reqs!
    n_err = format_push_notif("req-err", 1, 4, src_pp=0, src_tp=0, status="ERR")
    dw._pending_completion_notifs.put(n_err)
    dw._get_new_notifs()
    assert dw._failed_recv_reqs.get_nowait() == "req-err"


@pytest.fixture
def writer_device_bindings(monkeypatch):
    """Run control-only tests on the real writer thread without GPU memory."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        push_worker,
    )

    bindings = []

    def bind_device(device):
        bindings.append((threading.current_thread().name, device))

    monkeypatch.setattr(
        push_worker, "current_platform", SimpleNamespace(set_device=bind_device)
    )
    return bindings


def test_p1_single_owner_handshake_executes_nixl_ops_on_writer_thread(
    writer_device_bindings,
):
    """P1-2: Initiator thread runs ZMQ only, while add_remote_agent & prep_xfer_dlist execute on nixl-push-writer."""
    w = object.__new__(IluNixlPushConnectorWorker)
    w.engine_id = "prefill"
    w.tp_rank = 0
    w.world_size = 1
    w.pp_rank = 0
    w.pp_world_size = 1
    w.pp_split = "40"
    w.use_host_buffer = True
    w._cuda_device_id = 0
    w.device_id = 0
    w._push_writer_stop = threading.Event()
    w._push_writer_wake = threading.Event()
    w._handshake_lock = threading.RLock()
    w._handshake_futures = {}
    w._remote_agents = {}
    w._engine_last_active = {}
    w._push_engine_by_address = {}
    w._handshake_install_inbox = queue.Queue()
    w._hb_send_inbox = queue.Queue()
    w._raw_notif_send_inbox = queue.Queue()
    w._reg_send_inbox = queue.Queue()
    w._deferred_push_inbox = queue.Queue()
    w._finished_blocks_inbox = queue.Queue()
    w._evict_finished_inbox = queue.Queue()
    w._evict_engine_inbox = queue.Queue()
    w._pending_completion_notifs = queue.Queue()
    w._chunk_inbox = queue.Queue()
    w._chunk_deferred = []
    w._chunk_pending = {}
    w._chunk_plans = {}
    w._chunk_lock = threading.Lock()
    w._push_finished_blocks = {}
    w._pending_d_registrations = {}
    w._sending_transfers = defaultdict(list)
    w._sending_transfers_lock = threading.Lock()
    w.block_len_per_layer = [4096]
    w.transfer_topo = MagicMock()
    w._ensure_req_indices()

    caller_threads: list[str] = []

    def _fake_add_remote_agent(agent_bytes):
        caller_threads.append(threading.current_thread().name)
        return "installed-on-writer"

    w.nixl_wrapper = SimpleNamespace(
        add_remote_agent=_fake_add_remote_agent,
        get_new_notifs=lambda: {},
    )
    fake_meta = IluNixlPushAgentMetadata(
        engine_id="d-peer",
        agent_metadata=b"meta",
        kv_caches_base_addr=[1000],
        device_id=0,
        num_blocks=4,
        block_lens=[4096],
        block_strides=[4096],
        kv_cache_layout="LBNHC",
        block_size=128,
        ssm_sizes=(0, 0),
        attn_backend_name="FLASHMLA_SPARSE",
        physical_blocks_per_logical_kv_block=1,
    )
    w._fetch_and_validate_handshake = lambda *a, **kw: [(0, 0, 0, fake_meta)]

    w._push_writer_thread = None
    w._start_push_writer()
    try:
        res: dict = {}

        def _initiator_job():
            res["agents"] = w._nixl_handshake(
                "127.0.0.1", 5601, 1, "d-peer", notif_agents_only=True
            )

        initiator = threading.Thread(
            target=_initiator_job, name="vllm-nixl-handshake-initiator-0"
        )
        initiator.start()
        initiator.join(timeout=3.0)
        assert not initiator.is_alive()
        assert res["agents"] == {0: "installed-on-writer"}
        assert writer_device_bindings == [("nixl-push-writer", 0)]
        assert caller_threads == ["nixl-push-writer"]
    finally:
        w._push_writer_stop.set()
        w._push_writer_wake.set()
        w._push_writer_thread.join(timeout=2.0)


def _lease_report_worker():
    """Minimal P-side worker state for the send-completion/lease tests."""
    w = object.__new__(IluNixlPushConnectorWorker)
    w._sending_transfers = defaultdict(list)
    w._send_failures = set()
    w._sending_transfers_lock = threading.Lock()
    w._writer_done_sending = queue.Queue()
    w._send_done_pending = {}
    w._send_done_pending_lock = threading.Lock()
    w._kv_lease_duration_cfg = 30
    w._push_registration_timeout = 480.0
    w._max_lease_duration = 510.0
    w._lease_hard_deadlines = {}
    w._lease_capped_reqs = set()
    w._lease_err_notified_reqs = set()
    w._source_retire_inbox = queue.Queue()
    w._req_peer_targets = {}
    w._lease_extension = 20
    w._obs_stats = None
    w._chunk_lock = threading.Lock()
    w._chunk_plans = {}
    w._chunk_pending = {}
    w._chunk_expected_layers = {}
    w._chunk_current = set()
    w._chunk_meta = {}
    w._chunk_open = set()
    w._chunk_registrations = {}
    w._chunk_deferred = []
    w._chunk_inbox = queue.Queue()
    w._pending_d_registrations = {}
    w._push_finished_blocks = {}
    w._reqs_to_send = {}
    w._reqs_to_process = set()
    w._recving_transfers = {}
    w._recving_metadata = {}
    w._recv_failures = set()
    w._failed_recv_reqs = queue.Queue()
    w._recv_meta_index = None
    w._evict_finished_inbox = queue.Queue()
    w._push_writer_wake = threading.Event()
    w._pending_completion_notifs = queue.Queue()
    w.pre_recvs = set()
    w.transfer_topo = SimpleNamespace()
    w.kv_transfer_config = SimpleNamespace(kv_role="kv_producer")
    w.consumer_notification_counts_by_req = defaultdict(int)
    w._reqs_to_process = set()
    w._ensure_req_indices()

    def _no_new_notifs() -> set[str]:
        return set()

    w._get_new_notifs = _no_new_notifs
    w._cleanup_replaced_remote_engines = lambda: None
    w._sync_device_after_direct_recv = lambda recving: None
    w.expected_consumer_notifications_by_req = {}
    w.xfer_stats = SimpleNamespace(
        record_kv_expired_req=lambda: None,
        record_transfer=lambda res: None,
    )
    w._link_pre_recvs = lambda: None
    return w


def test_send_completion_that_overtakes_lease_is_buffered_not_dropped():
    """A WRITE that finishes before ``request_finished`` must still be reported.

    Even when ``req_id`` is already in ``_reqs_to_process`` (populated on
    prefill step 0 while the request is still ``RUNNING``), it must NOT be
    reported until ``_reqs_to_send`` is registered, otherwise
    ``Scheduler._free_blocks`` trips ``assert request.is_finished()``.
    """
    w = _lease_report_worker()
    w._reqs_to_process.add("req-early")
    w._writer_done_sending.put(("req-early", False))

    first = w.get_transfer_results()
    assert "req-early" not in first.finished_sending
    assert "req-early" in w._reqs_to_process
    assert "req-early" in w._send_done_pending
    assert w.get_push_observability_stats()["completed_early_buffered"] == 1

    # The scheduler finalizes the request and registers the lease on the next step.
    w._reqs_to_send["req-early"] = time.perf_counter() + 30.0
    second = w.get_transfer_results()
    assert second.finished_sending == {"req-early"}
    assert w._send_done_pending == {}
    assert "req-early" not in w._reqs_to_send
    assert "req-early" not in w._reqs_to_process


def test_intermediate_chunk_completion_does_not_buffer_premature_request_done():
    """Chunk 0 finishing while ``_chunk_open`` holds must not fake final done."""
    w = _lease_report_worker()
    w._stock_pop_done_transfers_supports_kind = False
    w.nixl_wrapper = SimpleNamespace(
        check_xfer_state=lambda h: "DONE",
        get_xfer_telemetry=lambda h: None,
        release_xfer_handle=lambda h: None,
    )
    w._sending_transfers["req-multi"] = [101]
    w._mark_chunk_open_locked("req-multi")

    done_ids, failed_ids = w._pop_done_transfers(w._sending_transfers)
    assert done_ids == set()
    assert failed_ids == set()
    assert "req-multi" not in w._sending_transfers
    assert w._send_done_pending == {}


def test_expired_lease_is_never_retained_and_evicts_stuck_chunks():
    """Expired leases must always emit ``finished_sending`` and clean chunk state."""
    w = _lease_report_worker()
    w._reqs_to_process.add("req-stuck")
    w._reqs_to_send["req-stuck"] = time.perf_counter() - 1.0
    w._mark_chunk_open_locked("req-stuck")
    w._chunk_pending[("req-stuck", 0)] = ChunkPushReqMeta(
        local_block_ids=([1, 2],),
        decode_engine_id="decode",
        prefill_tokens=128,
        block_offsets=(0,),
        chunk_index=0,
        is_last_chunk=True,
    )
    w._chunk_inc_pending_locked("req-stuck")

    res = w.get_transfer_results()
    assert res.finished_sending == {"req-stuck"}
    assert "req-stuck" not in w._reqs_to_send
    evicted_id = w._evict_finished_inbox.get_nowait()
    assert evicted_id == "req-stuck"

    w._evict_finished_request(evicted_id)
    assert "req-stuck" not in w._chunk_open
    assert ("req-stuck", 0) not in w._chunk_pending
    assert not w._chunk_should_retain("req-stuck")


def test_opt_nixl_proxy_protocol_alignment(monkeypatch):
    """Verify node_info teardown version, string port coercion, and disconnect ACK."""
    import msgspec
    import zmq
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        HeartbeatInfo as StockHeartbeatInfo,
    )
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    sched = object.__new__(IluNixlPushConnectorScheduler)
    sched.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=8,
            tensor_parallel_size=1,
            data_parallel_rank=3,
        ),
        kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"),
    )
    sched.engine_id = "eng-d3"
    sched.side_channel_host = "10.112.2.52"
    sched.side_channel_port = 8043
    sched.block_size = 64
    sched._pp_split = ""
    sched._init_proxy_registration()
    sched._reqs_need_recv = {}
    sched._remote_block_starts = {}
    sched._reqs_need_send = {}
    sched._reqs_in_batch = set()
    sched._reqs_not_processed = set()
    sched._heartbeat_by_engine = {}
    sched._heartbeat_req_engine = {}
    sched._last_heartbeat_time = 0.0
    sched._heartbeat_interval = 5
    sched.use_host_buffer = False
    sched._push_registration_deadlines = {}
    sched._push_pending_registrations = {}
    sched._newly_finished_push_blocks = {}
    sched._chunk_candidates = {}

    monkeypatch.setenv("VLLM_ILU_NIXL_SERVER_ADDR", "10.112.2.52:8001")
    monkeypatch.delenv("VLLM_ILU_NIXL_PROXY_ADDR", raising=False)
    node_info = sched._proxy_node_info()
    assert node_info["teardown_protocol_version"] == 1
    assert node_info["dp_rank"] == 3

    # Pre-seed proxy cache so lookup succeeds without network, while Router
    # passes ``remote_port`` as a string on the request.
    sched._proxy_meta_cache["eng-p1"] = {
        "tp_size": 1,
        "pp_size": 8,
        "pp_split": "3,3,3,3,2,3,2,21",
        "side_channel_addr": "10.112.2.51:8020",
    }
    req = SimpleNamespace(
        request_id="chatcmpl-test-1",
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_engine_id": "eng-p1",
            "remote_host": "10.112.2.51",
            "remote_port": "8020",
            "transfer_id": "chatcmpl-test-1",
        },
    )
    sched.on_new_request(req)
    assert req.kv_transfer_params["remote_port"] == 8020
    assert isinstance(req.kv_transfer_params["remote_port"], int)
    hb = sched._heartbeat_by_engine["eng-p1"]
    raw_hb = MsgpackEncoder().encode(hb)
    decoded_hb = MsgpackDecoder(StockHeartbeatInfo).decode(raw_hb)
    assert decoded_hb.port == 8020

    # Verify side-channel listener waits for all worker ACKs before replying to
    # Router's 2-tuple disconnect message.
    sched._teardown_timeout = 5.0
    sched.vllm_config.parallel_config.pipeline_parallel_size = 2
    sched.vllm_config.parallel_config.tensor_parallel_size = 1
    ready = threading.Event()
    stop = threading.Event()
    port = _free_tcp_port()
    t = threading.Thread(
        target=sched._nixl_handshake_listener,
        args=({}, ready, stop, "127.0.0.1", port),
        daemon=True,
    )
    t.start()
    assert ready.wait(timeout=2.0)
    ctx = zmq.Context()
    router_sock = None
    try:
        router_sock = ctx.socket(zmq.REQ)
        router_sock.setsockopt(zmq.LINGER, 0)
        router_sock.setsockopt(zmq.RCVTIMEO, 2000)
        router_sock.connect(f"tcp://127.0.0.1:{port}")
        before_qsize = sched._disconnected_peer_engines.qsize()
        router_sock.send(msgspec.msgpack.encode(("disconnect", ["eng-p1", 99])))
        _wait_for_disconnect_queued(sched, before_qsize + 1)

        # Send ACKs for all expected_workers (2) via side-channel socket.
        for rank in range(2):
            ack_sock = ctx.socket(zmq.REQ)
            try:
                ack_sock.setsockopt(zmq.LINGER, 0)
                ack_sock.setsockopt(zmq.RCVTIMEO, 2000)
                ack_sock.connect(f"tcp://127.0.0.1:{port}")
                ack_sock.send(
                    msgspec.msgpack.encode(
                        ("teardown_complete", ("eng-p1", 1, 99, rank, "closed"))
                    )
                )
                assert ack_sock.recv() == b""
            finally:
                ack_sock.close(linger=0)

        reply = router_sock.recv()
        assert reply == b"teardown_complete"
    finally:
        try:
            if router_sock is not None:
                router_sock.close(linger=0)
            ctx.destroy(linger=0)
        finally:
            stop.set()
            t.join(timeout=2.0)

    meta = sched.build_connector_meta(SimpleNamespace())
    # Teardown already completed, so do not replay into worker metadata.
    assert meta.disconnected_engines == ()
    assert "eng-p1" not in sched._proxy_meta_cache
    assert "eng-p1" not in sched._heartbeat_by_engine
    assert "chatcmpl-test-1" not in sched._heartbeat_req_engine


def test_send_completion_waits_for_last_chunk_before_reporting():
    """Blocks stay pinned while chunks remain, but the completion survives."""
    w = _lease_report_worker()
    w._reqs_to_send["req-chunk"] = time.perf_counter() + 30.0
    w._chunk_open.add("req-chunk")
    w._writer_done_sending.put(("req-chunk", False))

    assert "req-chunk" not in w.get_transfer_results().finished_sending
    assert "req-chunk" in w._send_done_pending

    # Last chunk submitted and completed -> the buffered completion fires.
    w._chunk_open.discard("req-chunk")
    assert w.get_transfer_results().finished_sending == {"req-chunk"}
    assert w._send_done_pending == {}


def test_send_completion_waits_for_inflight_write_after_last_chunk():
    """``_chunk_open`` clears on submit, so an in-flight WRITE still gates it."""
    w = _lease_report_worker()
    w._reqs_to_send["req-inflight"] = time.perf_counter() + 30.0
    w._sending_transfers["req-inflight"] = [42]
    w._writer_done_sending.put(("req-inflight", False))

    assert "req-inflight" not in w.get_transfer_results().finished_sending
    assert "req-inflight" in w._send_done_pending

    w._sending_transfers.pop("req-inflight")
    assert w.get_transfer_results().finished_sending == {"req-inflight"}


def test_heartbeat_absolute_lease_duration_cap_clamps_and_notifies_err(monkeypatch):
    """P-side KV lease is capped by absolute duration, clamps renewals, and emits :ERR."""
    w = _lease_report_worker()
    w._max_lease_duration = 510.0
    w._lease_extension = 20
    w._remote_agents = {"D-1": {0: "agent-d0"}}
    w._req_peer_targets["req-pin"] = ("D-1", "req-pin")
    sent_err_notifs: list[tuple[str, str, int]] = []
    w._emit_fast_err_notif = lambda rem_req_id, dst_eid, rkey: sent_err_notifs.append(
        (rem_req_id, dst_eid, rkey)
    )

    clock = [100.0]
    monkeypatch.setattr(
        "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker.time.perf_counter",
        lambda: clock[0],
    )

    w._reqs_to_process.add("req-pin")
    w._reqs_to_send["req-pin"] = clock[0] + 30.0
    w._lease_hard_deadlines["req-pin"] = clock[0] + w._max_lease_duration  # 610.0

    # Near the ceiling (t=605): extension (605+20=625) must be clamped to hard_deadline (610).
    clock[0] = 605.0
    w._handle_heartbeat("req-pin")
    assert w._reqs_to_send["req-pin"] == 610.0

    # At/past hard deadline (t=610): forces immediate expiry and triggers :ERR on writer.
    clock[0] = 610.0
    w._handle_heartbeat("req-pin")
    assert w._reqs_to_send["req-pin"] <= 610.0
    assert w.get_push_observability_stats()["lease_renewal_capped"] == 1

    res = w.get_transfer_results()
    assert res.finished_sending == {"req-pin"}
    assert "req-pin" not in w._reqs_to_send
    assert "req-pin" not in w._lease_hard_deadlines

    # With no background writer the synchronous owner finishes the lease.
    assert sent_err_notifs == [("req-pin", "D-1", 0)]


def test_lease_expiry_defers_block_reclaim_while_proc_write_inflight(monkeypatch):
    """P must not free KV blocks while an RDMA WRITE handle is still in PROC."""
    w = _lease_report_worker()
    w._max_lease_duration = 60.0
    clock = [100.0]
    monkeypatch.setattr(
        "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker.time.perf_counter",
        lambda: clock[0],
    )
    w._reqs_to_process.add("req-proc")
    w._reqs_to_send["req-proc"] = 130.0
    w._lease_hard_deadlines["req-proc"] = 160.0
    w._sending_transfers["req-proc"] = [777]

    # Hard deadline reached while WRITE is still in PROC: keeps blocks pinned.
    clock[0] = 165.0
    res1 = w.get_transfer_results()
    assert "req-proc" not in res1.finished_sending
    assert "req-proc" in w._reqs_to_send
    assert w._source_draining == {"req-proc": True}

    # A second poll while still PROC keeps the original drain.
    res2 = w.get_transfer_results()
    assert "req-proc" not in res2.finished_sending
    assert w._source_draining == {"req-proc": True}

    # Once PROC handle exits, lease reclamation frees blocks immediately.
    w._sending_transfers.pop("req-proc")
    res3 = w.get_transfer_results()
    assert res3.finished_sending == {"req-proc"}
    assert "req-proc" not in w._reqs_to_send


# ========================================================================= #
# DeepSeek-V4.1 E25 (attach_prefix_state) Tests for IluNixlPushConnector
# ========================================================================= #


def _e25_vllm_config(tmp_path, role: str = "kv_consumer", tp: int = 2, pp: int = 1):
    hf = SimpleNamespace(
        model_type="deepseek_v41_text",
        num_hidden_layers=40,
        sliding_window=128,
        head_dim=512,
        hidden_size=5120,
        hc_mult=4,
        index_topk=512,
        candidate_topk_blocks=2048,
        index_head_dim=128,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
    )
    extra: dict[str, Any] = {"prefix_state_root": str(tmp_path)}
    transfer = SimpleNamespace(
        kv_role=role,
        kv_connector="IluNixlPushConnector",
        engine_id="P" if role == "kv_producer" else "D",
        kv_buffer_device="cuda",
        kv_connector_extra_config=extra,
        get_from_extra_config=lambda key, default=None: extra.get(key, default),
    )
    return SimpleNamespace(
        kv_transfer_config=transfer,
        use_v2_model_runner=True,
        num_prefill_lookahead_tokens=0,
        model_config=SimpleNamespace(
            hf_text_config=hf,
            hf_config=SimpleNamespace(text_config=hf),
            use_mla=True,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            data_parallel_size=1,
            data_parallel_index=0,
            data_parallel_rank=0,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        cache_config=SimpleNamespace(
            block_size=64,
            cache_dtype="bfloat16",
            mamba_cache_mode="none",
            swa_bounded_replay=True,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
    )


def _e25_kv_cache_config():
    layer_names = [
        "model.layers.2.attn",
        "model.layers.2.attn.indexer.k_cache",
        "model.layers.8.attn",
        "model.layers.8.attn.indexer.k_cache",
        "model.layers.14.attn",
        "model.layers.14.attn.indexer.k_cache",
        "model.layers.20.attn",
        "model.layers.20.attn.indexer.k_cache",
        "model.layers.0.attn.swa_cache",
    ]
    groups = []
    for name in layer_names:
        if name.endswith(".swa_cache"):
            spec = SlidingWindowMLASpec(
                block_size=64,
                num_kv_heads=1,
                head_size=512,
                dtype=torch.bfloat16,
                sliding_window=128,
                bounded_replay=True,
            )
        else:
            spec = MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=128 if "indexer" in name else 512,
                dtype=torch.bfloat16,
            )
        groups.append(KVCacheGroupSpec([name], spec))
    return SimpleNamespace(
        kv_cache_groups=groups,
        transfer_groups=tuple(groups),
        transfer_group_ids=tuple(range(len(groups))),
        has_mamba_layers=False,
        select_transfer_block_ids=lambda ids: tuple(ids),
    )


def test_push_connector_attach_prefix_state_and_worker_hooks(monkeypatch, tmp_path):
    """Worker facade attaches E25 state (standalone & MultiConnector) and forwards metadata/results."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorTransferResults,
    )
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    from vllm_iluvatar.v1.worker.prefill_state.consumer import (
        ConsumerPrefixState,
    )
    from vllm_iluvatar.v1.worker.prefill_state.runtime import (
        attach_prefix_state,
    )

    conn = object.__new__(IluNixlPushConnector)
    worker_bound: list[Any] = []
    state_bound: list[Any] = []
    state_results: list[Any] = []
    xfer_res = KVConnectorTransferResults(
        finished_sending={"s1"},
        finished_recving={"r1"},
        failed_recving={"r2"},
    )
    conn.connector_worker = SimpleNamespace(
        bind_connector_metadata=worker_bound.append,
        get_transfer_results=lambda: xfer_res,
        pcp_rank=0,
        pcp_dcp_sharded=False,
    )
    conn.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")

    fake_state = SimpleNamespace(
        bind_metadata=state_bound.append,
        receive_results=state_results.append,
    )

    # Standalone & MultiConnector discovery via runtime.attach_prefix_state
    attach_prefix_state(conn, fake_state)
    assert conn.prefix_state is fake_state
    conn.prefix_state = None
    attach_prefix_state(
        SimpleNamespace(sub_connectors=[SimpleNamespace(), conn]),
        fake_state,
    )
    assert conn.prefix_state is fake_state

    meta = IluNixlPushConnectorMetadata()
    meta.add_new_req_to_recv(
        request_id="r1",
        local_block_ids=([11, 12],),
        kv_transfer_params={
            "remote_block_ids": (),
            "remote_engine_id": "P",
            "remote_request_id": "r1",
            "remote_host": "10.0.0.1",
            "remote_port": 5600,
            "tp_size": 2,
            "pp_size": 4,
            "pp_split": "5,5,5,25",
        },
        awaiting_kvs=True,
        prompt_token_len=257,
    )
    meta.source_state_endpoints["r1"] = {
        "engine_id": "P",
        "addr": "10.0.0.1:5600",
        "N": 257,
        "token_sha256": "a" * 64,
    }
    meta.source_full_ready_receipts["r1"] = {"request_id": "r1", "N": 257}

    # Verify IPC MsgpackEncoder/MsgpackDecoder round-trip (as used on SchedulerOutput).
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    wire_bytes = MsgpackEncoder().encode(meta)
    decoded_meta = MsgpackDecoder().decode(wire_bytes)
    assert decoded_meta.reqs_to_recv["r1"].prompt_token_len == 257
    assert decoded_meta.reqs_to_recv["r1"].engine_id == "P"
    assert decoded_meta.source_state_endpoints["r1"]["addr"] == "10.0.0.1:5600"
    assert decoded_meta.source_full_ready_receipts["r1"]["N"] == 257

    # Verify real ConsumerPrefixState.bind_metadata consumes decoded push metadata cleanly.
    consumer = object.__new__(ConsumerPrefixState)
    consumer._p21_ready = True
    consumer._p21_full_ready = {}
    consumer._p21_recv_metadata = {}
    consumer._p21_wake = threading.Event()
    consumer._p21_rank = 0
    consumer._p21_result = tmp_path
    consumer.bind_metadata(decoded_meta)
    assert (tmp_path / "full_ready_0.json").exists()
    assert consumer._p21_recv_metadata["r1"] == {
        "prompt_token_len": 257,
        "local_block_ids": ([11, 12],),
        "engine_id": "P",
        "source_endpoint": decoded_meta.source_state_endpoints["r1"],
    }
    assert consumer._p21_full_ready["r1"] == {"request_id": "r1", "N": 257}

    conn.bind_connector_metadata(decoded_meta)
    assert worker_bound == [decoded_meta]
    assert state_bound == [decoded_meta]

    got = conn.get_transfer_results(set())
    assert got is xfer_res
    assert state_results == [xfer_res]


def test_push_scheduler_e25_lifecycle_receipts_and_proxy_peer_fallback(
    tmp_path, monkeypatch
):
    """Push scheduler wires E25 create/allocated/completed/add_metadata/shutdown."""
    from vllm_iluvatar.v1.worker.prefill_state.configuration import (
        initialize_config,
    )

    monkeypatch.delenv("VLLM_ILU_NIXL_PROXY_ADDR", raising=False)
    monkeypatch.delenv("IXLLM_ADDR_PD", raising=False)
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)

    # Without initialize_config (no SESSION_KEY), scheduler skips E25 cleanly.
    uninit_cfg = _e25_vllm_config(tmp_path, role="kv_consumer")
    kv_cfg = _e25_kv_cache_config()
    plain_sched = IluNixlPushConnectorScheduler(uninit_cfg, "D", kv_cfg)
    assert plain_sched.prefix_state is None
    plain_sched.shutdown()

    # With initialize_config, E25 PrefixSchedulerState attaches automatically.
    d_cfg = _e25_vllm_config(tmp_path, role="kv_consumer")
    initialize_config(d_cfg)
    sched = IluNixlPushConnectorScheduler(d_cfg, "D", kv_cfg)
    assert sched.prefix_state is not None
    assert sched.prefix_state.consumer is True

    n = 257
    req = SimpleNamespace(
        request_id="req-e25-1",
        num_prompt_tokens=n,
        prompt_token_ids=list(range(n)),
        num_computed_tokens=0,
        replay_start=0,
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_engine_id": "P",
            "remote_host": "10.112.2.51",
            "remote_port": "8020",
            "tp_size": 2,
            "pp_size": 4,
            "pp_split": "5,5,5,25",
        },
    )
    sched.on_new_request(req)

    raw_blocks = [
        [
            SimpleNamespace(
                block_id=g * 10 + j + 1,
                block_hash="cached" if j == 0 else None,
                is_null=False,
            )
            for j in range(5)
        ]
        for g in range(len(kv_cfg.kv_cache_groups))
    ]
    full_ids = tuple([b.block_id for b in grp] for grp in raw_blocks)
    unhashed_ids = tuple(
        [b.block_id for b in grp if b.block_hash is None] for grp in raw_blocks
    )
    blocks = SimpleNamespace(
        blocks=raw_blocks,
        get_block_ids=lambda: full_ids,
        get_unhashed_block_ids_all_groups=lambda: unhashed_ids,
    )

    sched.update_state_after_alloc(req, blocks, num_external_tokens=193)
    # allocated() ran BEFORE super() flipped do_remote_prefill to False.
    assert not req.kv_transfer_params["do_remote_prefill"]
    assert sched.prefix_state.requests["req-e25-1"]["external"] == 193

    sched_out = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        num_scheduled_tokens={"req-e25-1": 129},
        kv_connector_block_state=SimpleNamespace(get_block_ids=lambda rid: full_ids),
    )
    meta1 = sched.build_connector_meta(sched_out)
    assert meta1.reqs_to_recv["req-e25-1"].prompt_token_len == n
    assert meta1.reqs_to_recv["req-e25-1"].engine_id == "P"
    assert meta1.source_state_endpoints["req-e25-1"]["addr"] == "10.112.2.51:8020"
    assert not meta1.source_full_ready_receipts

    # Complete KV receive via MRO (NixlPushConnectorScheduler -> Base -> PrefixSchedulerState).
    sched.update_connector_output(
        SimpleNamespace(
            finished_sending=set(),
            finished_recving={"req-e25-1"},
            failed_recving=set(),
            invalid_block_ids=set(),
        )
    )
    assert "req-e25-1" not in sched._push_registration_deadlines
    req.num_computed_tokens = req.replay_start = 128

    meta2 = sched.build_connector_meta(sched_out)
    receipt = meta2.source_full_ready_receipts["req-e25-1"]
    assert receipt["H"] == 256
    assert receipt["S"] == 128
    assert receipt["query_rows"] == 129
    assert receipt["remote_engine_id"] == "P"
    assert receipt["groups"][0] == list(full_ids[0])
    assert receipt["received_positions"][0][0] == {"logical": 1, "block_id": 2}

    # Verify fail-closed on receive failure.
    sched.update_connector_output(
        SimpleNamespace(
            finished_sending=set(),
            finished_recving=set(),
            failed_recving={"req-e25-1"},
            invalid_block_ids=set(),
        )
    )
    meta3 = sched.build_connector_meta(sched_out)
    assert not meta3.source_full_ready_receipts

    # Verify proxy cache side_channel_addr fallback when remote_host/port omitted on record.
    sched._proxy_meta_cache["P-proxy"] = {"side_channel_addr": "10.20.30.40:9100"}
    sched.prefix_state.requests["req-proxy"] = {
        "request": SimpleNamespace(
            num_prompt_tokens=256,
            prompt_token_ids=list(range(256)),
            num_computed_tokens=0,
            replay_start=0,
            kv_transfer_params={"remote_engine_id": "P-proxy"},
        ),
        "serial": 2,
        "external": 256,
        "local": 0,
        "remote_engine_id": "P-proxy",
        "received": False,
        "failed": False,
        "received_positions": {},
    }
    peers = sched._resolve_prefix_state_peers(
        SimpleNamespace(reqs_to_recv={"req-proxy": object()})
    )
    assert peers["P-proxy"].addr == "10.20.30.40:9100"

    sched.shutdown()
    assert sched.prefix_state is None


def test_push_handshake_listener_serves_e25_get_state_over_zmq(tmp_path, monkeypatch):
    """Push side-channel listener serves GET_STATE packets and UNSUPPORTED replies."""
    import hashlib
    import socket

    import msgspec
    import zmq

    from tests.v1.worker.prefill_state.test_source_state import PacketTest
    from vllm_iluvatar.v1.worker.prefill_state import source_state as pub
    from vllm_iluvatar.v1.worker.prefill_state.configuration import (
        PrefixGeometry,
        initialize_config,
    )

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "5,5,5,25")
    monkeypatch.delenv("VLLM_ILU_PD_PREFILL_FULL_DEPTH", raising=False)
    monkeypatch.delenv("VLLM_ILU_NIXL_PROXY_ADDR", raising=False)
    monkeypatch.delenv("IXLLM_ADDR_PD", raising=False)

    p_cfg = _e25_vllm_config(tmp_path, role="kv_producer", tp=2, pp=4)
    initialize_config(p_cfg)
    kv_cfg = _e25_kv_cache_config()
    sched = IluNixlPushConnectorScheduler(p_cfg, "P", kv_cfg)
    assert sched.prefix_state is not None
    assert sched.prefix_state.consumer is False

    # Stop background poll so we control publication deterministically in test.
    sched.prefix_state.stop.set()
    if sched.prefix_state.thread is not None:
        sched.prefix_state.thread.join(timeout=2.0)
        sched.prefix_state.thread = None

    helper = PacketTest()
    helper.wire = sched.prefix_state.wire
    helper.source = sched.prefix_state.wire / "source"
    helper.engine = "P"
    helper.nonce = sched.prefix_state.nonce
    n = 257
    digest = hashlib.sha256(b"push-e25-prompt").hexdigest()
    helper.digest = digest
    helper.shards(rid="req-zmq", n=n, indexer_bytes=132)
    sched.prefix_state.publisher.poll(10)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    ready = threading.Event()
    stop = threading.Event()
    listener = threading.Thread(
        target=sched._nixl_handshake_listener,
        args=({}, ready, stop, "127.0.0.1", port),
        daemon=True,
    )
    listener.start()
    assert ready.wait(timeout=2.0)

    ctx = zmq.Context()
    try:
        sock = ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 2000)
        sock.connect(f"tcp://127.0.0.1:{port}")

        # 1. Valid published packet -> READY + verified payload via fetch_state.
        reply, raw = pub.fetch_state(
            sock,
            "P",
            "req-zmq",
            tp=1,
            n=n,
            digest=digest,
            geometry=PrefixGeometry(indexer_width=132),
            ring_rows={2: 16, 8: 16, 14: 16},
        )
        assert reply["status"] == "READY"
        assert len(raw) == reply["metadata"]["byte_count"] > 0

        # 2. Consumer / disabled prefix_state -> immediate UNSUPPORTED (no timeout).
        saved_state = sched.prefix_state
        sched.prefix_state = None
        unsupported_reply, unsupported_raw = pub.fetch_state(
            sock, "P", "req-zmq", tp=0, n=n, digest=digest
        )
        assert unsupported_reply["status"] == "UNSUPPORTED"
        assert unsupported_raw == b""
        sched.prefix_state = saved_state

        # 3. Disconnect message still works alongside GET_STATE on the same socket
        #    and waits for all expected worker ACKs (tp=2 * pp=4 = 8) before replying.
        before_qsize = sched._disconnected_peer_engines.qsize()
        sock.send(msgspec.msgpack.encode(("disconnect", ["eng-dead", 7])))
        _wait_for_disconnect_queued(sched, before_qsize + 1)
        ack_sock = ctx.socket(zmq.REQ)
        try:
            ack_sock.setsockopt(zmq.LINGER, 0)
            ack_sock.setsockopt(zmq.RCVTIMEO, 2000)
            ack_sock.connect(f"tcp://127.0.0.1:{port}")
            for rank in range(8):
                ack_sock.send(
                    msgspec.msgpack.encode(
                        ("teardown_complete", ("eng-dead", 1, 7, rank, "closed"))
                    )
                )
                assert ack_sock.recv() == b""
        finally:
            ack_sock.close(linger=0)
        assert sock.recv() == b"teardown_complete"
        sock.close(linger=0)
    finally:
        try:
            ctx.destroy(linger=0)
        finally:
            stop.set()
            listener.join(timeout=2.0)
            sched.shutdown()


def test_push_connector_pcp_finished_count_and_real_aggregator(tmp_path, monkeypatch):
    """Replicated-PCP producer reports TP*PP completions and finishes in KVOutputAggregator."""
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorRole,
        KVConnectorTransferResults,
    )
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

    monkeypatch.delenv("VLLM_ILU_NIXL_PROXY_ADDR", raising=False)
    monkeypatch.delenv("IXLLM_ADDR_PD", raising=False)

    def _pcp_cfg(*, role: str, tp: int, pp: int, pcp: int):
        cfg = _e25_vllm_config(tmp_path, role=role, tp=tp, pp=pp)
        cfg.parallel_config.prefill_context_parallel_size = pcp
        cfg.parallel_config.decode_context_parallel_size = 1
        cfg.parallel_config.world_size = tp * pp * pcp
        return cfg

    p_cfg = _pcp_cfg(role="kv_producer", tp=1, pp=1, pcp=2)
    kv_cfg = _e25_kv_cache_config()
    sched_conn = IluNixlPushConnector(p_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    try:
        assert sched_conn.get_finished_count() == 1
        aggregator = KVOutputAggregator.from_connector(
            sched_conn, world_size=p_cfg.parallel_config.world_size
        )
    finally:
        sched_conn.shutdown()

    def _make_worker_conn(pcp_rank: int) -> IluNixlPushConnector:
        conn = object.__new__(IluNixlPushConnector)
        conn.prefix_state = None
        conn.kv_transfer_config = p_cfg.kv_transfer_config
        conn._vllm_config = p_cfg
        conn.connector_scheduler = None
        conn.connector_worker = SimpleNamespace(
            pcp_rank=pcp_rank,
            pcp_dcp_sharded=False,
            get_transfer_results=lambda: KVConnectorTransferResults(
                finished_sending={"req-pcp-1"}
            ),
        )
        return conn

    res_rank0 = _make_worker_conn(0).get_transfer_results(set())
    res_rank1 = _make_worker_conn(1).get_transfer_results(set())
    assert res_rank0.finished_sending == {"req-pcp-1"}
    assert res_rank1.finished_sending == set()

    out0 = ModelRunnerOutput(
        req_ids=[],
        req_id_to_index={},
        kv_connector_output=KVConnectorOutput(
            finished_sending=res_rank0.finished_sending or None
        ),
    )
    out1 = ModelRunnerOutput(
        req_ids=[],
        req_id_to_index={},
        kv_connector_output=KVConnectorOutput(
            finished_sending=res_rank1.finished_sending or None
        ),
    )
    aggregated = aggregator.aggregate([out0, out1])
    assert aggregated is not None
    assert aggregated.kv_connector_output is not None
    assert aggregated.kv_connector_output.finished_sending == {"req-pcp-1"}
    assert "req-pcp-1" not in aggregator._send_remaining_count

    # TP * PP > 1 with PCP > 1 expects TP * PP finished_sending reports.
    tp2_pp2_conn = object.__new__(IluNixlPushConnector)
    tp2_pp2_conn.kv_transfer_config = SimpleNamespace(kv_role="kv_producer")
    tp2_pp2_conn._vllm_config = _pcp_cfg(role="kv_producer", tp=2, pp=2, pcp=2)
    assert tp2_pp2_conn.get_finished_count() == 4

    # PCP=1 and kv_consumer keep the default world_size aggregation.
    pcp1_conn = object.__new__(IluNixlPushConnector)
    pcp1_conn.kv_transfer_config = SimpleNamespace(kv_role="kv_producer")
    pcp1_conn._vllm_config = _pcp_cfg(role="kv_producer", tp=2, pp=1, pcp=1)
    assert pcp1_conn.get_finished_count() is None

    cons_conn = object.__new__(IluNixlPushConnector)
    cons_conn.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
    cons_conn._vllm_config = _pcp_cfg(role="kv_consumer", tp=2, pp=1, pcp=1)
    assert cons_conn.get_finished_count() is None


def test_push_worker_skips_nonzero_replicated_pcp_start_load_kv():
    """Non-zero replicated PCP producer ranks ignore start_load_kv chunk arming."""
    w = object.__new__(IluNixlPushConnectorWorker)
    w.pcp_rank = 1
    w.pcp_dcp_sharded = False
    w._chunk_current = set()
    w._chunk_pending = {}

    meta = IluNixlPushConnectorMetadata()
    meta.reqs_to_send_chunked["req-pcp-skip"] = ChunkPushReqMeta(
        local_block_ids=([1, 2],),
        decode_engine_id="D",
        prefill_tokens=16,
        chunk_index=0,
        is_last_chunk=True,
    )
    w.start_load_kv(meta)
    assert w._chunk_current == set()
    assert w._chunk_pending == {}


def test_push_scheduler_and_worker_timeout_puts_req_into_failed_recving(monkeypatch):
    """D-side push registration expiration reaches Worker and emits failed_recving."""
    import queue
    from types import SimpleNamespace

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import RemoteMeta

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        ReqMeta,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_scheduler import (
        IluNixlPushConnectorScheduler,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        IluNixlPushConnectorWorker,
    )

    # --- Scheduler side: expired _push_registration_deadlines populates meta.expired_recv_reqs ---
    sched = object.__new__(IluNixlPushConnectorScheduler)
    sched._push_registration_deadlines = {"req-sched-exp": 5.0, "req-live": 100.0}
    sched._push_pending_registrations = {
        "req-sched-exp": {"dummy": 1},
        "req-live": {"dummy": 2},
    }
    sched._reqs_need_recv = {}
    sched._reqs_need_save = {}
    sched._reqs_need_send = {}
    sched._reqs_in_batch = set()
    sched._reqs_not_processed = set()
    sched._heartbeat_by_engine = {}
    sched._heartbeat_req_engine = {}
    sched._last_heartbeat_time = 0.0
    sched.use_host_buffer = False
    sched.fp8_wire_staging_enabled = False
    sched._remote_block_starts = {}
    sched._newly_finished_push_blocks = {}
    sched._finished_request_blocks = {}
    sched._push_registration_timeout = 10.0
    sched._chunk_candidates = {}
    sched.prefix_state = None

    clock = [10.0]
    monkeypatch.setattr(
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_scheduler.time.perf_counter",
        lambda: clock[0],
    )
    monkeypatch.setattr(
        "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_scheduler.time.perf_counter",
        lambda: clock[0],
    )

    sched_out = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], resumed_req_ids=set()),
        num_scheduled_tokens={},
    )
    meta = sched.build_connector_meta(sched_out)
    assert meta.expired_recv_reqs == ("req-sched-exp",)
    assert "req-sched-exp" not in sched._push_registration_deadlines
    assert "req-sched-exp" not in sched._push_pending_registrations
    assert "req-live" in sched._push_registration_deadlines

    # update_connector_output also clears failed_recving from deadlines/pending.
    sched.update_connector_output(
        SimpleNamespace(
            finished_sending=set(),
            finished_recving=set(),
            failed_recving={"req-live"},
            invalid_block_ids=set(),
        )
    )
    assert "req-live" not in sched._push_registration_deadlines

    # --- Worker side: both scheduler-expired and worker-deadline-expired emit failed_recving ---
    expired_recorded = []
    w = object.__new__(IluNixlPushConnectorWorker)
    w.transfer_topo = object()
    w.kv_transfer_config = SimpleNamespace(
        get_from_extra_config=lambda k, d=None: 5.0
        if k == "push_registration_timeout"
        else d
    )
    w._push_registration_timeout = 5.0
    w._recv_deadlines = {}
    w._scheduler_expired_recv_reqs = set()
    w._recving_metadata = {
        "req-sched-exp": ReqMeta(
            local_block_ids=([1, 2], [3]),
            local_physical_block_ids=([1, 2], [3]),
            tp_size=1,
            remote=RemoteMeta(
                block_ids=(), engine_id="P", request_id="p-sched-exp", host="h", port=1
            ),
            awaiting_kvs=True,
        ),
        "req-worker-exp": ReqMeta(
            local_block_ids=([4, 5], [6]),
            local_physical_block_ids=([4, 5], [6]),
            tp_size=1,
            remote=RemoteMeta(
                block_ids=(), engine_id="P", request_id="p-worker-exp", host="h", port=1
            ),
            awaiting_kvs=True,
        ),
        "req-done-race": ReqMeta(
            local_block_ids=([7], [8]),
            local_physical_block_ids=([7], [8]),
            tp_size=1,
            remote=RemoteMeta(
                block_ids=(), engine_id="P", request_id="p-done-race", host="h", port=1
            ),
            awaiting_kvs=True,
        ),
    }
    w._recving_transfers = {"req-done-race": []}
    w._recv_failures = set()
    w._failed_recv_reqs = queue.Queue()
    w._pending_recv_notifs = {}
    w._recv_notif_bitsets = {
        "recv:req-sched-exp": {(0, 0)},
        "recv:p-worker-exp": {(0, 0)},
    }
    w.consumer_notification_counts_by_req = {"recv:req-sched-exp": 1}
    w.pre_recvs = {"p-worker-exp"}
    w._invalid_block_ids = queue.Queue()
    w._is_hma_required = True
    w.kv_cache_config = SimpleNamespace(kv_cache_groups=[object(), object()])
    w.use_host_buffer = False
    w.xfer_stats = SimpleNamespace(
        record_kv_expired_req=lambda: expired_recorded.append(1)
    )
    w._get_new_notifs = lambda: set()
    w._pop_done_transfers = lambda transfers: ({"req-done-race"}, set())
    w._send_pending_recv_notifs = lambda req_id: None
    w._sync_device_after_direct_recv = lambda reqs: None
    w._reap_expired_send_leases = lambda done_sending: None
    w._cleanup_replaced_remote_engines = lambda: None

    w._scheduler_expired_recv_reqs.update({"req-sched-exp", "req-done-race"})
    w._recv_deadlines["req-worker-exp"] = 8.0
    w._recv_deadlines["req-done-race"] = 8.0

    monkeypatch.setattr(
        "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_worker.time.perf_counter",
        lambda: clock[0],
    )
    res = w._base_push_transfer_results()
    assert res.finished_recving == {"req-sched-exp", "req-worker-exp", "req-done-race"}
    assert res.failed_recving == {"req-sched-exp", "req-worker-exp"}
    assert expired_recorded == [1, 1]
    assert not w._recving_metadata
    assert not w._recv_deadlines
    assert "recv:req-sched-exp" not in w._recv_notif_bitsets
    assert "recv:p-worker-exp" not in w._recv_notif_bitsets
    assert "p-worker-exp" not in w.pre_recvs
    assert w._invalid_block_ids.empty()


def test_push_registration_timeout_single_config_key_ignores_legacy_aliases(
    tmp_path, monkeypatch
):
    """Only ``push_registration_timeout`` is honoured (default 480s); legacy aliases are ignored."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        DEFAULT_PUSH_REGISTRATION_TIMEOUT_S,
        resolve_push_registration_timeout,
    )

    monkeypatch.delenv("VLLM_ILU_NIXL_PROXY_ADDR", raising=False)
    monkeypatch.delenv("IXLLM_ADDR_PD", raising=False)

    def _make_cfg(extra: dict):
        cfg = _e25_vllm_config(tmp_path, role="kv_consumer", tp=1, pp=1)
        cfg.kv_transfer_config.kv_connector_extra_config = dict(extra)
        cfg.kv_transfer_config.get_from_extra_config = (
            lambda k,
            d=None,
            _e=cfg.kv_transfer_config.kv_connector_extra_config: _e.get(k, d)
        )
        return cfg

    kv_cfg = _e25_kv_cache_config()

    # 1. Default when unset -> 480.0
    cfg_default = _make_cfg({})
    conn_default = IluNixlPushConnector(cfg_default, KVConnectorRole.SCHEDULER, kv_cfg)
    try:
        assert conn_default.connector_scheduler._push_registration_timeout == 480.0
    finally:
        conn_default.shutdown()
    assert resolve_push_registration_timeout(cfg_default.kv_transfer_config) == 480.0

    # 2. Legacy aliases (recv_timeout, decoder_kv_blocks_ttl) must be completely ignored!
    cfg_legacy = _make_cfg({"recv_timeout": 15, "decoder_kv_blocks_ttl": 25})
    conn_legacy = IluNixlPushConnector(cfg_legacy, KVConnectorRole.SCHEDULER, kv_cfg)
    try:
        assert (
            conn_legacy.connector_scheduler._push_registration_timeout
            == DEFAULT_PUSH_REGISTRATION_TIMEOUT_S
        )
    finally:
        conn_legacy.shutdown()

    w_legacy = object.__new__(IluNixlPushConnectorWorker)
    w_legacy.kv_transfer_config = cfg_legacy.kv_transfer_config
    assert w_legacy._get_push_recv_timeout() == 480.0

    # 3. Explicit push_registration_timeout takes effect on both Scheduler and Worker.
    cfg_explicit = _make_cfg(
        {
            "push_registration_timeout": 120,
            "recv_timeout": 15,
            "decoder_kv_blocks_ttl": 25,
        }
    )
    conn_explicit = IluNixlPushConnector(
        cfg_explicit, KVConnectorRole.SCHEDULER, kv_cfg
    )
    try:
        assert conn_explicit.connector_scheduler._push_registration_timeout == 120.0
    finally:
        conn_explicit.shutdown()

    w_explicit = object.__new__(IluNixlPushConnectorWorker)
    w_explicit.kv_transfer_config = cfg_explicit.kv_transfer_config
    assert w_explicit._get_push_recv_timeout() == 120.0

    # 4. Non-positive values are rejected.
    cfg_bad = _make_cfg({"push_registration_timeout": 0})
    with pytest.raises(ValueError, match="push_registration_timeout"):
        resolve_push_registration_timeout(cfg_bad.kv_transfer_config)


@pytest.mark.usefixtures("writer_device_bindings")
def test_push_disconnect_idle_workers_end_to_end_teardown_ack():
    """Idle workers receive disconnect over ROUTER<->DEALER and ACK without engine steps."""
    import socket

    import msgspec
    import zmq

    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    port = _free_port()
    sched = object.__new__(IluNixlPushConnectorScheduler)
    sched.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, tensor_parallel_size=2
        )
    )
    sched._init_proxy_registration()
    sched._teardown_timeout = 5.0
    sched._proxy_meta_cache["eng-dead"] = {"tp_size": 1}

    ready = threading.Event()
    stop = threading.Event()
    encoded_data = {(0, 0): b"m0", (0, 1): b"m1"}
    listener = threading.Thread(
        target=sched._nixl_handshake_listener,
        args=(encoded_data, ready, stop, "127.0.0.1", port),
        daemon=True,
    )
    listener.start()
    assert ready.wait(timeout=2.0)

    workers: list[IluNixlPushConnectorWorker] = []
    cleaned: list[tuple[int, str]] = []
    try:
        for rank in range(2):
            w = _lease_report_worker()
            w.tp_rank = rank
            w._worker_global_rank = rank
            w.device_id = 0
            w._cuda_device_id = 0
            w._is_consumer_role = True
            w._session_role = "consumer"
            w._consumer_disconnect_grace = 0.0
            w._producer_disconnect_drain_timeout = 5.0
            w._scheduler_side_channel_addr = f"tcp://127.0.0.1:{port}"
            w._session_lock = threading.Lock()
            w._remote_sessions = {}
            w._engine_generations = {}
            w._disconnect_inbox = queue.Queue()
            w._teardown_report_outbox = queue.Queue()
            w._ctrl_listener_stop = threading.Event()
            w._ctrl_listener_thread = None
            w._push_writer_stop = threading.Event()
            w._push_writer_thread = None
            w._recv_state_lock = threading.Lock()
            w._recving_engine_by_req = {}
            w._disconnect_failed_recv_reqs = set()
            w._reg_send_inbox = queue.Queue()
            w._deferred_push_inbox = queue.Queue()
            w._finished_blocks_inbox = queue.Queue()
            w._handshake_install_inbox = queue.Queue()
            w._hb_send_inbox = queue.Queue()
            w._raw_notif_send_inbox = queue.Queue()
            w._evict_engine_inbox = queue.Queue()
            w._pending_engine_evictions = set()
            w._handshake_lock = threading.Lock()
            w._remote_agents = {"eng-dead": {0: f"agent-{rank}"}}
            w.nixl_wrapper = SimpleNamespace(get_new_notifs=lambda: {})
            w._cleanup_remote_engine = lambda eid, log_eviction=False, _r=rank, _w=w: (
                _w._remote_agents.pop(eid, None),
                cleaned.append((_r, eid)),
            )
            w._start_push_writer()
            workers.append(w)

        # Wait briefly so both DEALER control sockets finish registration.
        time.sleep(0.35)

        ctx = zmq.Context()
        router_sock = ctx.socket(zmq.REQ)
        router_sock.setsockopt(zmq.LINGER, 0)
        router_sock.setsockopt(zmq.RCVTIMEO, 3000)
        router_sock.connect(f"tcp://127.0.0.1:{port}")
        try:
            router_sock.send(msgspec.msgpack.encode(("disconnect", ["eng-dead", 101])))
            assert router_sock.recv() == b"teardown_complete"
            # Idempotent replay of completed teardown_id returns cached result immediately.
            router_sock.send(msgspec.msgpack.encode(("disconnect", ["eng-dead", 101])))
            assert router_sock.recv() == b"teardown_complete"
        finally:
            router_sock.close(linger=0)
            ctx.destroy(linger=0)

        assert sorted(cleaned) == [(0, "eng-dead"), (1, "eng-dead")]
        assert "eng-dead" not in sched._proxy_meta_cache
    finally:
        for w in workers:
            w._ctrl_listener_stop.set()
            w._push_writer_stop.set()
            w._push_writer_wake.set()
        for w in workers:
            if w._ctrl_listener_thread is not None:
                w._ctrl_listener_thread.join(timeout=2.0)
            if w._push_writer_thread is not None:
                w._push_writer_thread.join(timeout=2.0)
        stop.set()
        listener.join(timeout=2.0)


class _ResettableTcpProxy:
    """Minimal loopback TCP proxy that can hard-RST active sockets on demand."""

    def __init__(self, target_port: int) -> None:
        import socket

        self._target_port = target_port
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._paused = False
        self._pairs: list[tuple[socket.socket, socket.socket]] = []
        self.accept_count = 0

        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(16)
        self._srv.settimeout(0.1)
        self.port = int(self._srv.getsockname()[1])
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _rst_close(sock) -> None:
        import socket
        import struct

        linger_rst = struct.pack("ii", 1, 0)
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger_rst)
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            sock.close()

    @staticmethod
    def _pipe(src, dst) -> None:
        try:
            while True:
                data = src.recv(65536)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass
        finally:
            with contextlib.suppress(OSError):
                dst.shutdown(1)

    def _accept_loop(self) -> None:
        import socket

        while not self._stop.is_set():
            with self._cond:
                while self._paused and not self._stop.is_set():
                    self._cond.wait()
                if self._stop.is_set():
                    break
            try:
                client, _ = self._srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with self._cond:
                if self._stop.is_set() or self._paused:
                    self._rst_close(client)
                    continue
            try:
                upstream = socket.create_connection(
                    ("127.0.0.1", self._target_port), timeout=2.0
                )
            except OSError:
                client.close()
                continue
            client.settimeout(None)
            upstream.settimeout(None)
            with self._cond:
                if self._stop.is_set() or self._paused:
                    self._rst_close(client)
                    self._rst_close(upstream)
                    continue
                self._pairs.append((client, upstream))
                self.accept_count += 1
            threading.Thread(
                target=self._pipe, args=(client, upstream), daemon=True
            ).start()
            threading.Thread(
                target=self._pipe, args=(upstream, client), daemon=True
            ).start()

    def reset_active(self, *, pause_reconnect: bool = False) -> None:
        with self._cond:
            if pause_reconnect:
                self._paused = True
            pairs = list(self._pairs)
            self._pairs.clear()
        for c, u in pairs:
            self._rst_close(c)
            self._rst_close(u)

    def resume_accept(self) -> None:
        with self._cond:
            self._paused = False
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._stop.set()
            self._paused = False
            self._cond.notify_all()
        self.reset_active()
        with contextlib.suppress(OSError):
            self._srv.close()
        self._thread.join(timeout=2.0)


def _make_idle_ctrl_worker(
    rank: int, addr: str, dead_eid: str, cleaned: list[tuple[int, str]]
) -> IluNixlPushConnectorWorker:
    w = _lease_report_worker()
    w.engine_id = "eng-p2-ctrl-test"
    w.tp_rank = rank
    w._worker_global_rank = rank
    w.device_id = 0
    w._cuda_device_id = 0
    w._is_consumer_role = False
    w._session_role = "producer"
    w._consumer_disconnect_grace = 0.0
    w._producer_disconnect_drain_timeout = 5.0
    w._scheduler_side_channel_addr = addr
    w._session_lock = threading.Lock()
    w._remote_sessions = {}
    w._engine_generations = {}
    w._disconnect_inbox = queue.Queue()
    w._teardown_report_outbox = queue.Queue()
    w._ctrl_listener_stop = threading.Event()
    w._ctrl_listener_thread = None
    w._push_writer_stop = threading.Event()
    w._push_writer_thread = None
    w._recv_state_lock = threading.Lock()
    w._recving_engine_by_req = {}
    w._disconnect_failed_recv_reqs = set()
    w._reg_send_inbox = queue.Queue()
    w._deferred_push_inbox = queue.Queue()
    w._finished_blocks_inbox = queue.Queue()
    w._handshake_install_inbox = queue.Queue()
    w._hb_send_inbox = queue.Queue()
    w._raw_notif_send_inbox = queue.Queue()
    w._evict_engine_inbox = queue.Queue()
    w._pending_engine_evictions = set()
    w._handshake_lock = threading.Lock()
    w._remote_agents = {dead_eid: {0: f"agent-{rank}"}}
    w.nixl_wrapper = SimpleNamespace(get_new_notifs=lambda: {})
    w._cleanup_remote_engine = lambda eid, log_eviction=False, _r=rank, _w=w: (
        _w._remote_agents.pop(eid, None),
        cleaned.append((_r, eid)),
    )
    w._start_push_writer()
    return w


@pytest.mark.usefixtures("writer_device_bindings")
@pytest.mark.parametrize("disconnect_during_outage", [False, True])
def test_worker_ctrl_channel_recovers_after_tcp_reset_and_completes_teardown(
    disconnect_during_outage: bool,
):
    """Worker ctrl DEALER->ROUTER recovers after TCP RST and completes teardown.

    Covers both:
    - RST followed by reconnect, then peer disconnect while workers are idle;
    - Peer disconnect arriving during the brief outage before reconnect completes.
    """
    import socket

    import msgspec
    import zmq

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        sched_port = int(s.getsockname()[1])

    dead_eid = "eng-dead-window" if disconnect_during_outage else "eng-dead-after-rst"
    teardown_id = 203 if disconnect_during_outage else 202

    sched = object.__new__(IluNixlPushConnectorScheduler)
    sched.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, tensor_parallel_size=2
        )
    )
    sched._init_proxy_registration()
    sched._teardown_timeout = 5.0
    sched._teardown_retry_interval_s = 0.25
    sched._proxy_meta_cache[dead_eid] = {"tp_size": 1}

    ready = threading.Event()
    stop = threading.Event()
    encoded_data = {(0, 0): b"m0", (0, 1): b"m1"}
    listener = threading.Thread(
        target=sched._nixl_handshake_listener,
        args=(encoded_data, ready, stop, "127.0.0.1", sched_port),
        daemon=True,
    )
    listener.start()
    assert ready.wait(timeout=2.0)

    proxy = _ResettableTcpProxy(sched_port)
    workers: list[IluNixlPushConnectorWorker] = []
    cleaned: list[tuple[int, str]] = []
    try:
        workers.append(
            _make_idle_ctrl_worker(
                0, f"tcp://127.0.0.1:{sched_port}", dead_eid, cleaned
            )
        )
        # Rank 1 connects via the resettable TCP proxy to simulate SOCK_DESTROY / RST.
        workers.append(
            _make_idle_ctrl_worker(
                1, f"tcp://127.0.0.1:{proxy.port}", dead_eid, cleaned
            )
        )

        # Wait until rank 1 has connected and completed initial registration.
        deadline = time.monotonic() + 2.0
        while proxy.accept_count < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert proxy.accept_count >= 1
        time.sleep(0.35)

        before_accepts = proxy.accept_count
        if disconnect_during_outage:
            # Drop rank 1's TCP link and hold it down while disconnect is issued.
            proxy.reset_active(pause_reconnect=True)
            time.sleep(0.2)

        ctx = zmq.Context()
        router_sock = ctx.socket(zmq.REQ)
        router_sock.setsockopt(zmq.LINGER, 0)
        router_sock.setsockopt(zmq.RCVTIMEO, 5000)
        router_sock.connect(f"tcp://127.0.0.1:{sched_port}")
        try:
            if not disconnect_during_outage:
                # Hard-RST rank 1's control TCP link and allow libzmq to reconnect.
                proxy.reset_active(pause_reconnect=False)
                deadline = time.monotonic() + 3.0
                while (
                    proxy.accept_count <= before_accepts and time.monotonic() < deadline
                ):
                    time.sleep(0.05)
                assert proxy.accept_count > before_accepts
                time.sleep(0.35)
                router_sock.send(
                    msgspec.msgpack.encode(("disconnect", [dead_eid, teardown_id]))
                )
            else:
                router_sock.send(
                    msgspec.msgpack.encode(("disconnect", [dead_eid, teardown_id]))
                )
                # Let rank 0 ACK while rank 1 is disconnected, then heal rank 1.
                time.sleep(0.4)
                assert (0, dead_eid) in cleaned
                assert (1, dead_eid) not in cleaned
                proxy.resume_accept()

            assert router_sock.recv() == b"teardown_complete"
        finally:
            router_sock.close(linger=0)
            ctx.destroy(linger=0)

        assert sorted(cleaned) == [(0, dead_eid), (1, dead_eid)]
    finally:
        proxy.close()
        for w in workers:
            w._ctrl_listener_stop.set()
            w._push_writer_stop.set()
            w._push_writer_wake.set()
        for w in workers:
            if w._ctrl_listener_thread is not None:
                w._ctrl_listener_thread.join(timeout=2.0)
            if w._push_writer_thread is not None:
                w._push_writer_thread.join(timeout=2.0)
        stop.set()
        listener.join(timeout=2.0)


@pytest.mark.usefixtures("writer_device_bindings")
def test_worker_ctrl_replays_cached_teardown_ack_after_report_drop():
    """Cached teardown ACK is replayed on disconnect retry if initial REQ report drops."""
    import socket

    import msgspec
    import zmq

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        sched_port = int(s.getsockname()[1])

    dead_eid = "eng-dead-ack-drop"
    teardown_id = 204

    sched = object.__new__(IluNixlPushConnectorScheduler)
    sched.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, tensor_parallel_size=2
        )
    )
    sched._init_proxy_registration()
    sched._teardown_timeout = 5.0
    sched._teardown_retry_interval_s = 0.25
    sched._proxy_meta_cache[dead_eid] = {"tp_size": 1}

    ready = threading.Event()
    stop = threading.Event()
    encoded_data = {(0, 0): b"m0", (0, 1): b"m1"}
    listener = threading.Thread(
        target=sched._nixl_handshake_listener,
        args=(encoded_data, ready, stop, "127.0.0.1", sched_port),
        daemon=True,
    )
    listener.start()
    assert ready.wait(timeout=2.0)

    proxy = _ResettableTcpProxy(sched_port)
    workers: list[IluNixlPushConnectorWorker] = []
    cleaned: list[tuple[int, str]] = []
    reports: queue.Queue[tuple[str, int, int, int, str]] = queue.Queue()
    try:
        workers.append(
            _make_idle_ctrl_worker(
                0, f"tcp://127.0.0.1:{sched_port}", dead_eid, cleaned
            )
        )
        w1 = _make_idle_ctrl_worker(
            1, f"tcp://127.0.0.1:{proxy.port}", dead_eid, cleaned
        )
        w1._teardown_report_max_attempts = 2
        w1._teardown_report_timeout_ms = 120
        w1._teardown_report_retry_delay_s = 0.02

        orig_cleanup = w1._cleanup_remote_engine

        def _cleanup_then_drop_link(eid, log_eviction=False):
            orig_cleanup(eid, log_eviction=log_eviction)
            # Sever the link right after cleanup finishes so the first ACK fails.
            proxy.reset_active(pause_reconnect=True)

        w1._cleanup_remote_engine = _cleanup_then_drop_link

        orig_send_report = w1._send_teardown_report_req

        def _spy_send_report(ctx, report):
            orig_send_report(ctx, report)
            reports.put(report)

        w1._send_teardown_report_req = _spy_send_report
        workers.append(w1)

        deadline = time.monotonic() + 2.0
        while proxy.accept_count < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert proxy.accept_count >= 1
        time.sleep(0.35)

        ctx = zmq.Context()
        router_sock = ctx.socket(zmq.REQ)
        router_sock.setsockopt(zmq.LINGER, 0)
        router_sock.setsockopt(zmq.RCVTIMEO, 5000)
        router_sock.connect(f"tcp://127.0.0.1:{sched_port}")
        try:
            router_sock.send(
                msgspec.msgpack.encode(("disconnect", [dead_eid, teardown_id]))
            )
            first_report = reports.get(timeout=3.0)
            assert (0, dead_eid) in cleaned
            assert (1, dead_eid) in cleaned
            assert w1._acked_teardown_ids.get(teardown_id) == dead_eid
            # Initial ACK was dropped while link was paused, so teardown is still pending.
            with pytest.raises(zmq.Again):
                router_sock.recv(zmq.NOBLOCK)

            proxy.resume_accept()
            assert router_sock.recv() == b"teardown_complete"
        finally:
            router_sock.close(linger=0)
            ctx.destroy(linger=0)

        assert sorted(cleaned) == [(0, dead_eid), (1, dead_eid)]
        # The router can receive completion before the worker's send returns.
        assert reports.get(timeout=3.0) == first_report
    finally:
        proxy.close()
        for w in workers:
            w._ctrl_listener_stop.set()
            w._push_writer_stop.set()
            w._push_writer_wake.set()
        for w in workers:
            if w._ctrl_listener_thread is not None:
                w._ctrl_listener_thread.join(timeout=2.0)
            if w._push_writer_thread is not None:
                w._push_writer_thread.join(timeout=2.0)
        stop.set()
        listener.join(timeout=2.0)


def test_push_consumer_disconnect_fast_fails_pending_recvs_immediately():
    """D-side worker with grace=0 fails pending recvs for dead P immediately without waiting 480s."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import RemoteMeta

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.lifecycle import (
        RemoteSessionState,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        ReqMeta,
    )

    w = _lease_report_worker()
    w._is_consumer_role = True
    w._session_role = "consumer"
    w._consumer_disconnect_grace = 0.0
    w._worker_global_rank = 0
    w._session_lock = threading.Lock()
    w._remote_sessions = {}
    w._engine_generations = {}
    w._teardown_report_outbox = queue.Queue()
    w._recv_state_lock = threading.Lock()
    w._recving_engine_by_req = {"req-dead-1": "P-dead", "req-alive-1": "P-alive"}
    w._disconnect_failed_recv_reqs = set()
    w._recv_deadlines = {
        "req-dead-1": time.perf_counter() + 480.0,
        "req-alive-1": time.perf_counter() + 480.0,
    }
    w._scheduler_expired_recv_reqs = set()
    w._recving_metadata = {
        "req-dead-1": ReqMeta(
            local_block_ids=([1, 2],),
            local_physical_block_ids=([1, 2],),
            tp_size=1,
            remote=RemoteMeta(
                block_ids=(), engine_id="P-dead", request_id="p-req-1", host="h", port=1
            ),
            awaiting_kvs=True,
        ),
        "req-alive-1": ReqMeta(
            local_block_ids=([3, 4],),
            local_physical_block_ids=([3, 4],),
            tp_size=1,
            remote=RemoteMeta(
                block_ids=(),
                engine_id="P-alive",
                request_id="p-req-2",
                host="h",
                port=2,
            ),
            awaiting_kvs=True,
        ),
    }
    w._pending_recv_notifs = {}
    w._recv_notif_bitsets = {"recv:req-dead-1": {(0, 0)}, "recv:req-alive-1": {(0, 0)}}
    w.pre_recvs = {"p-req-1"}
    w._failed_pre_recvs = set()
    w._invalid_block_ids = queue.Queue()
    w._is_hma_required = True
    w.kv_cache_config = SimpleNamespace(kv_cache_groups=[object(), object()])
    w.use_host_buffer = False
    w._pop_done_transfers = lambda transfers: (set(), set())
    w._send_pending_recv_notifs = lambda req_id: None
    w._handshake_lock = threading.Lock()
    w._remote_agents = {"P-dead": {0: "agent-p-dead"}, "P-alive": {0: "agent-p-alive"}}
    removed_agents: list[str] = []
    w._cleanup_remote_engine = lambda eid, log_eviction=False: (
        w._remote_agents.pop(eid, None),
        removed_agents.append(eid),
    )

    w._mark_engine_disconnected("P-dead", teardown_id=202)
    assert removed_agents == ["P-dead"]
    assert w._remote_sessions["P-dead"].state == RemoteSessionState.CLOSED
    report = w._teardown_report_outbox.get_nowait()
    assert report == ("P-dead", 1, 202, 0, "closed")

    res = w._base_push_transfer_results()
    assert res.failed_recving == {"req-dead-1"}
    assert res.finished_recving == {"req-dead-1"}
    assert "req-dead-1" not in w._recving_metadata
    assert "req-dead-1" not in w._recving_engine_by_req
    assert "recv:req-dead-1" not in w._recv_notif_bitsets
    assert "p-req-1" not in w.pre_recvs
    # Healthy peer remains completely unaffected.
    assert "req-alive-1" in w._recving_metadata
    assert "P-alive" in w._remote_agents


def test_push_producer_disconnect_aborts_pending_drains_proc_and_handles_stuck():
    """P-side aborts non-PROC sends, drains PROC handles, enters STUCK on timeout, and blocks stale reconnects."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.lifecycle import (
        RemoteSessionState,
    )

    w = _lease_report_worker()
    w._is_consumer_role = False
    w._session_role = "producer"
    w._producer_disconnect_drain_timeout = 0.05
    w._worker_global_rank = 0
    w._session_lock = threading.Lock()
    w._remote_sessions = {}
    w._engine_generations = {}
    w._handshake_lock = threading.Lock()
    w._handshake_futures = {}
    w._handshake_future_gens = {}
    w._teardown_report_outbox = queue.Queue()
    w._inflight_send_engines = {"req-proc": "D-dead"}
    w._inflight_send_targets = {"req-proc": ("D-dead", "req-proc", [0])}
    w._sending_transfers["req-proc"] = [9001]
    w._remote_agents = {"D-dead": {0: "agent-d-dead"}}
    w._evict_stale_engines = lambda: None

    # Pending non-PROC chunk request targeting D-dead
    w._chunk_pending[("req-pending", 0)] = ChunkPushReqMeta(
        local_block_ids=([1, 2],),
        decode_engine_id="D-dead",
        prefill_tokens=128,
        block_offsets=(0,),
        chunk_index=0,
        is_last_chunk=True,
    )
    w._chunk_inc_pending_locked("req-pending")
    w._mark_chunk_open_locked("req-pending")

    cleaned: list[str] = []
    w._cleanup_remote_engine = lambda eid, log_eviction=False: (
        w._remote_agents.pop(eid, None),
        cleaned.append(eid),
    )

    # Disconnect D-dead: pending chunk is aborted & released immediately; PROC keeps session DRAINING.
    w._mark_engine_disconnected("D-dead", teardown_id=301)
    assert ("req-pending", 0) not in w._chunk_pending
    assert "req-pending" not in w._chunk_open
    assert w._writer_done_sending.get_nowait() == ("req-pending", False)
    assert w._remote_sessions["D-dead"].state == RemoteSessionState.DRAINING
    assert cleaned == []
    assert w._teardown_report_outbox.empty()

    # While DRAINING, new handshake for D-dead is rejected!
    rej_fut = w._ensure_handshake("D-dead", "127.0.0.1", 9999, 1)
    assert rej_fut is not None
    with pytest.raises(RuntimeError, match="DRAINING"):
        rej_fut.result()

    # Advance past producer_disconnect_drain_timeout with PROC still active -> STUCK.
    future_now = time.perf_counter() + 1.0
    w._progress_remote_sessions(future_now)
    assert w._remote_sessions["D-dead"].state == RemoteSessionState.STUCK
    assert cleaned == []  # dlist & remote agent retained to prevent DMA segfault!
    assert w._teardown_report_outbox.get_nowait() == ("D-dead", 1, 301, 0, "stuck")

    # While STUCK, stale Phase-2 handshake install with generation=1 must be rejected.
    with pytest.raises(RuntimeError, match="Aborted stale handshake install"):
        w._install_fetched_handshake(
            engine_id="D-dead",
            host="127.0.0.1",
            port=9999,
            remote_tp_size=1,
            remote_pp_size=1,
            notif_agents_only=False,
            fetched_ranks=[],
            generation=1,
        )

    # Late recovery: once PROC handle finally finishes, STUCK transitions to CLOSED & cleans up.
    w._sending_transfers.pop("req-proc")
    w._inflight_send_engines.pop("req-proc")
    w._progress_remote_sessions(future_now + 0.1)
    assert w._remote_sessions["D-dead"].state == RemoteSessionState.CLOSED
    assert cleaned == ["D-dead"]

    # After CLOSED, reconnect creates a fresh generation (2).
    submitted: list[int] = []
    w._handshake_initiation_executor = SimpleNamespace(
        submit=lambda fn, *a, **kw: (
            submitted.append(a[-1]),
            SimpleNamespace(add_done_callback=lambda cb: None),
        )[1]
    )
    w._ensure_handshake("D-dead", "127.0.0.1", 9999, 1)
    assert w._remote_sessions["D-dead"].generation == 2
    assert submitted == [2]


def test_push_scheduler_teardown_timeout_and_stuck_ack_return_failed():
    """Scheduler replies teardown_failed on missing worker ACK timeout or any stuck worker."""
    import socket

    import msgspec
    import zmq

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    sched = object.__new__(IluNixlPushConnectorScheduler)
    sched.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, tensor_parallel_size=2
        )
    )
    sched._init_proxy_registration()
    sched._teardown_timeout = 0.25

    ready = threading.Event()
    stop = threading.Event()
    listener = threading.Thread(
        target=sched._nixl_handshake_listener,
        args=({(0, 0): b"m0", (0, 1): b"m1"}, ready, stop, "127.0.0.1", port),
        daemon=True,
    )
    listener.start()
    assert ready.wait(timeout=2.0)

    ctx = zmq.Context()
    try:
        # Case 1: Only 1 of 2 workers ACKs -> expires -> teardown_failed.
        r1 = ctx.socket(zmq.REQ)
        r1.setsockopt(zmq.LINGER, 0)
        r1.setsockopt(zmq.RCVTIMEO, 2000)
        r1.connect(f"tcp://127.0.0.1:{port}")
        before_qsize = sched._disconnected_peer_engines.qsize()
        r1.send(msgspec.msgpack.encode(("disconnect", ["eng-timeout", 401])))
        _wait_for_disconnect_queued(sched, before_qsize + 1)

        a1 = ctx.socket(zmq.REQ)
        a1.setsockopt(zmq.LINGER, 0)
        a1.setsockopt(zmq.RCVTIMEO, 2000)
        a1.connect(f"tcp://127.0.0.1:{port}")
        a1.send(
            msgspec.msgpack.encode(
                ("teardown_complete", ("eng-timeout", 1, 401, 0, "closed"))
            )
        )
        assert a1.recv() == b""
        assert r1.recv() == b"teardown_failed"
        r1.close(linger=0)

        # Case 2: Both workers ACK, one reports "stuck" -> teardown_failed.
        r2 = ctx.socket(zmq.REQ)
        r2.setsockopt(zmq.LINGER, 0)
        r2.setsockopt(zmq.RCVTIMEO, 2000)
        r2.connect(f"tcp://127.0.0.1:{port}")
        before_qsize = sched._disconnected_peer_engines.qsize()
        r2.send(msgspec.msgpack.encode(("disconnect", ["eng-stuck", 402])))
        _wait_for_disconnect_queued(sched, before_qsize + 1)

        for rank, status in ((0, "closed"), (1, "stuck")):
            a1.send(
                msgspec.msgpack.encode(
                    ("teardown_complete", ("eng-stuck", 1, 402, rank, status))
                )
            )
            assert a1.recv() == b""
        assert r2.recv() == b"teardown_failed"
        r2.close(linger=0)
        a1.close(linger=0)
    finally:
        try:
            ctx.destroy(linger=0)
        finally:
            stop.set()
            listener.join(timeout=2.0)


def test_disconnect_completed_teardown_replay_skips_side_effects():
    """Proxy retry of completed (E, T) must not re-queue disconnect side effects."""
    import msgspec
    import zmq

    sched = object.__new__(IluNixlPushConnectorScheduler)
    sched.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
            data_parallel_rank=0,
        ),
        kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"),
    )
    sched.engine_id = "eng-d0"
    sched._teardown_timeout = 5.0
    sched._proxy_meta_cache = {"eng-p": {"tp_size": 1}}
    sched._disconnected_peer_engines = queue.Queue()
    sched._completed_teardown_ids = {}
    sched._completed_teardown_lock = threading.Lock()

    ready = threading.Event()
    stop = threading.Event()
    port = _free_tcp_port()
    t = threading.Thread(
        target=sched._nixl_handshake_listener,
        args=({}, ready, stop, "127.0.0.1", port),
        daemon=True,
    )
    t.start()
    assert ready.wait(timeout=2.0)
    ctx = zmq.Context()
    r = None
    a = None
    try:
        # First disconnect + ACK completes teardown 77.
        r = ctx.socket(zmq.REQ)
        r.setsockopt(zmq.LINGER, 0)
        r.setsockopt(zmq.RCVTIMEO, 2000)
        r.connect(f"tcp://127.0.0.1:{port}")
        r.send(msgspec.msgpack.encode(("disconnect", ["eng-p", 77])))
        _wait_for_disconnect_queued(sched, 1)
        a = ctx.socket(zmq.REQ)
        a.setsockopt(zmq.LINGER, 0)
        a.setsockopt(zmq.RCVTIMEO, 2000)
        a.connect(f"tcp://127.0.0.1:{port}")
        a.send(
            msgspec.msgpack.encode(("teardown_complete", ("eng-p", 1, 77, 0, "closed")))
        )
        assert a.recv() == b""
        assert r.recv() == b"teardown_complete"
        # Drain the first disconnect side-effect.
        assert sched._disconnected_peer_engines.get(timeout=1.0)[0] == "eng-p"
        sched._proxy_meta_cache["eng-p"] = {"tp_size": 1}

        # Replay completed teardown: must ACK history without new side effects.
        r.send(msgspec.msgpack.encode(("disconnect", ["eng-p", 77])))
        assert r.recv() == b"teardown_complete"
        with pytest.raises(queue.Empty):
            sched._disconnected_peer_engines.get_nowait()
        assert "eng-p" in sched._proxy_meta_cache
    finally:
        try:
            if r is not None:
                r.close(linger=0)
            if a is not None:
                a.close(linger=0)
            ctx.destroy(linger=0)
        finally:
            stop.set()
            t.join(timeout=2.0)


def test_disconnected_engines_metadata_keeps_teardown_id_and_worker_dedupes():
    """Metadata carries teardown_id; worker ignores stale T after reconnect."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.lifecycle import (
        RemoteEngineSession,
        RemoteSessionState,
    )

    sched = object.__new__(IluNixlPushConnectorScheduler)
    sched._disconnected_peer_engines = queue.Queue()
    sched._proxy_meta_cache = {}
    sched._proxy_meta_cache_lock = threading.Lock()
    sched._push_pending_registrations = {}
    sched._pending_reg_staged_at = {}
    sched._completed_teardown_ids = {}
    sched._completed_teardown_lock = threading.Lock()
    sched._heartbeat_by_engine = {}
    sched._heartbeat_req_engine = {}
    sched._reqs_need_recv = {}
    sched._reqs_need_send = {}
    sched._reqs_in_batch = set()
    sched._reqs_not_processed = set()
    sched._remote_block_starts = {}
    sched._last_heartbeat_time = 0.0
    sched._heartbeat_interval = 5
    sched.use_host_buffer = False
    sched._push_registration_deadlines = {}
    sched._newly_finished_push_blocks = {}
    sched._chunk_candidates = {}

    sched._disconnected_peer_engines.put(("eng-p1", 88, time.monotonic()))
    meta = sched.build_connector_meta(SimpleNamespace())
    assert meta.disconnected_engines == (("eng-p1", 88),)

    w = _lease_report_worker()
    w._is_consumer_role = True
    w._session_role = "consumer"
    w._consumer_disconnect_grace = 0.01
    w._worker_global_rank = 0
    w._session_lock = threading.Lock()
    w._remote_sessions = {}
    w._engine_generations = {}
    w._acked_teardown_ids = {}
    w._teardown_report_outbox = queue.Queue()
    w._handshake_lock = threading.Lock()
    w._remote_agents = {"eng-p1": {0: "agent"}}
    w._recving_engine_by_req = {}
    w._recv_state_lock = threading.Lock()
    w._writer_is_live = lambda: False
    cleaned: list[str] = []
    w._cleanup_remote_engine = lambda eid, log_eviction=False: (
        w._remote_agents.pop(eid, None),
        cleaned.append(eid),
    )
    w._cleanup_remote_engine_aux_state = lambda eid: None
    w._has_pending_recvs_for_engine = lambda eid: False

    # First metadata disconnect closes generation 1 for teardown 88.
    for item in meta.disconnected_engines:
        w._enqueue_disconnect(item[0], item[1])
    assert w._remote_sessions["eng-p1"].state == RemoteSessionState.CLOSED
    assert w._acked_teardown_ids[88] == "eng-p1"
    assert cleaned == ["eng-p1"]

    # Simulate reconnect: new ACTIVE generation, then stale metadata replay.
    w._engine_generations["eng-p1"] = 2
    w._remote_sessions["eng-p1"] = RemoteEngineSession(
        engine_id="eng-p1", generation=2, role="consumer"
    )
    w._remote_sessions["eng-p1"].activate()
    w._remote_agents["eng-p1"] = {0: "agent"}
    cleaned.clear()

    w._enqueue_disconnect("eng-p1", 88)
    assert w._remote_sessions["eng-p1"].state == RemoteSessionState.ACTIVE
    assert cleaned == []


def _make_minimal_push_scheduler():
    sched = object.__new__(IluNixlPushConnectorScheduler)
    sched.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_rank=9,
        ),
        kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"),
    )
    sched.engine_id = "eng-d9"
    sched.side_channel_host = "172.18.31.6"
    sched.side_channel_port = 6619
    sched.block_size = 64
    sched._pp_split = ""
    sched._ilu_group_clips = ()
    sched._has_mamba = False
    sched._host_staging_producer = False
    sched._pool_dir = None
    sched.use_host_buffer = False
    sched._init_proxy_registration()
    sched._reqs_need_recv = {}
    sched._remote_block_starts = {}
    sched._reqs_need_send = {}
    sched._reqs_in_batch = set()
    sched._reqs_not_processed = set()
    sched._heartbeat_by_engine = {}
    sched._heartbeat_req_engine = {}
    sched._last_heartbeat_time = 0.0
    sched._heartbeat_interval = 5
    sched._push_registration_deadlines = {}
    sched._push_pending_registrations = {}
    sched._newly_finished_push_blocks = {}
    sched._chunk_candidates = {}
    sched._immediate_failed_recv_reqs = set()
    sched.get_exchange_clipped_blocks = lambda block_ids, clip_ssm=True: block_ids
    return sched


def _make_minimal_d_worker():
    w = _lease_report_worker()
    w.pcp_rank = 0
    w.pcp_dcp_sharded = False
    w.use_host_buffer = False
    w._is_hma_required = True
    w._physical_blocks_per_logical_kv_block = 1
    w._logical_to_kernel_block_ids = lambda block_ids, ratio: block_ids
    w.kv_cache_config = SimpleNamespace(kv_cache_groups=(object(), object()))
    w._remote_agents = {}
    w._engine_last_active = {}
    w._recving_metadata = {}
    w._recving_transfers = {}
    w._recv_failures = set()
    w._failed_recv_reqs = queue.Queue()
    w._pending_recv_notifs = {}
    w._recv_deadlines = {}
    w._scheduler_expired_recv_reqs = set()
    w._recving_engine_by_req = {}
    w._disconnect_failed_recv_reqs = set()
    w._recv_state_lock = threading.Lock()
    w._recv_meta_index = set()
    w._is_consumer_role = True
    w._session_lock = threading.Lock()
    w._remote_sessions = {}
    w._failed_pre_recvs = set()
    w.pre_recvs = set()
    w._arm_chunk_requests = lambda metadata: None
    w._sync_device_after_direct_recv = lambda reqs: None
    w._cleanup_replaced_remote_engines = lambda: None
    w._get_new_notifs = lambda: set()
    w._pop_done_transfers = lambda transfers: (set(), set())
    w._handle_failed_transfer = (
        lambda req_id, handle, failures, record_failed_transfer=True: failures.add(
            req_id
        )
    )
    w.transfer_topo = SimpleNamespace()
    w.xfer_stats = SimpleNamespace(
        expired_count=0,
        record_kv_expired_req=lambda: setattr(
            w.xfer_stats, "expired_count", w.xfer_stats.expired_count + 1
        ),
    )
    return w


def test_missing_remote_topology_fails_decode_recv_without_keyerror():
    """In-flight decode request racing with P disconnect must fail cleanly, not KeyError."""
    sched = _make_minimal_push_scheduler()
    # Simulate P1 already evicted from _proxy_meta_cache and gone from PD proxy.
    sched._query_proxy_node_meta = lambda engine_id: None

    prefix_state = SimpleNamespace(
        requests={},
        allocated=lambda req, blocks, ext: prefix_state.requests.__setitem__(
            req.request_id, {"remote_engine_id": "eng-p1", "request": req}
        ),
        add_metadata=lambda meta, sched_out, peers: None,
    )
    sched.prefix_state = prefix_state

    req = SimpleNamespace(
        request_id="req-missing-tp",
        num_prompt_tokens=128,
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_engine_id": "eng-p1",
            "remote_host": "172.18.31.5",
            "remote_port": "6600",
        },
    )
    blocks = SimpleNamespace(get_unhashed_block_ids_all_groups=lambda: ((1, 2), (3,)))

    sched.on_new_request(req)
    assert "tp_size" not in req.kv_transfer_params

    # Must not raise KeyError: 'tp_size'.
    sched.update_state_after_alloc(req, blocks, num_external_tokens=10)
    assert req.kv_transfer_params["do_remote_prefill"] is False
    assert "req-missing-tp" not in sched._push_pending_registrations
    assert "req-missing-tp" not in sched._push_registration_deadlines
    assert "req-missing-tp" not in prefix_state.requests

    meta = sched.build_connector_meta(SimpleNamespace())
    assert "req-missing-tp" in meta.reqs_to_recv
    assert not meta.push_registrations
    assert meta.failed_recv_reqs == ("req-missing-tp",)
    assert meta.expired_recv_reqs == ()

    # Cold worker (never connected to eng-p1) must still fail the request on the next step.
    w = _make_minimal_d_worker()
    w.start_load_kv(meta)
    res = w.get_transfer_results()
    assert res.failed_recving == {"req-missing-tp"}
    assert res.finished_recving == {"req-missing-tp"}
    assert "req-missing-tp" not in w._recving_metadata
    assert w.xfer_stats.expired_count == 0


def test_missing_remote_host_port_and_full_hit_fallback():
    """Missing host/port/None tp_size fails safely; full D hit (ext=0) still succeeds."""
    sched = _make_minimal_push_scheduler()
    sched._query_proxy_node_meta = lambda engine_id: None

    # Case 1: remote_host/remote_port/remote_engine_id missing and tp_size=None.
    req_bad = SimpleNamespace(
        request_id="req-missing-all",
        num_prompt_tokens=64,
        kv_transfer_params={
            "do_remote_prefill": True,
            "tp_size": None,
        },
    )
    blocks = SimpleNamespace(get_unhashed_block_ids_all_groups=lambda: ((4,),))
    sched.on_new_request(req_bad)
    sched.update_state_after_alloc(req_bad, blocks, num_external_tokens=16)

    meta = sched.build_connector_meta(SimpleNamespace())
    assert meta.failed_recv_reqs == ("req-missing-all",)
    recv_meta = meta.reqs_to_recv["req-missing-all"]
    assert recv_meta.tp_size == 1
    assert recv_meta.remote.host == ""
    assert recv_meta.remote.port == 0

    w = _make_minimal_d_worker()
    w.start_load_kv(meta)
    res = w.get_transfer_results()
    assert res.failed_recving == {"req-missing-all"}
    assert res.finished_recving == {"req-missing-all"}

    # Case 2: full prefix-cache hit on D (num_external_tokens == 0) with missing tp_size
    # does not need remote KV and must not be marked failed.
    req_hit = SimpleNamespace(
        request_id="req-full-hit",
        num_prompt_tokens=64,
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_engine_id": "eng-p1",
            "remote_host": "172.18.31.5",
            "remote_port": 6600,
        },
    )
    sched.on_new_request(req_hit)
    sched.update_state_after_alloc(req_hit, blocks, num_external_tokens=0)
    meta_hit = sched.build_connector_meta(SimpleNamespace())
    assert req_hit.kv_transfer_params["do_remote_prefill"] is False
    assert meta_hit.failed_recv_reqs == ()
    assert "req-full-hit" not in meta_hit.reqs_to_recv

    # Case 3: clipped/empty local_block_ids with missing topology still reports
    # failed_recving instead of being dropped as a release-only recv.
    req_empty_blks = SimpleNamespace(
        request_id="req-empty-blks",
        num_prompt_tokens=64,
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_engine_id": "eng-p1",
            "remote_host": "172.18.31.5",
            "remote_port": 6600,
        },
    )
    empty_blocks = SimpleNamespace(get_unhashed_block_ids_all_groups=lambda: ((),))
    sched.on_new_request(req_empty_blks)
    sched.update_state_after_alloc(req_empty_blks, empty_blocks, num_external_tokens=8)
    meta_empty = sched.build_connector_meta(SimpleNamespace())
    assert meta_empty.failed_recv_reqs == ("req-empty-blks",)
    w2 = _make_minimal_d_worker()
    w2.start_load_kv(meta_empty)
    res_empty = w2.get_transfer_results()
    assert res_empty.failed_recving == {"req-empty-blks"}
    assert res_empty.finished_recving == {"req-empty-blks"}


def _make_push_compat_cfg(
    *,
    model: str = "MiniMax-M3.1-Flash",
    dtype: Any = torch.bfloat16,
    cache_dtype: str = "bfloat16",
    disable_hma: bool = True,
    spec: Any = None,
) -> SimpleNamespace:
    model_cfg = SimpleNamespace(
        model=model,
        dtype=dtype,
        get_total_num_kv_heads=lambda: 4,
        get_head_size=lambda: 128,
        get_total_num_hidden_layers=lambda: 60,
    )
    return SimpleNamespace(
        model_config=model_cfg,
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=disable_hma),
        speculative_config=spec,
    )


def _make_spec_cfg(
    *,
    method: str,
    draft_model: str = "draft-v1",
    revision: str | None = "rev1",
    code_revision: str | None = None,
    parallel_drafting: bool = False,
    kv_cache_dtype: str | None = None,
    aux_layers: list[int] | None = None,
    num_speculative_tokens: int = 5,
) -> SimpleNamespace:
    hf_cfg = SimpleNamespace()
    if aux_layers is not None:
        hf_cfg.eagle_aux_hidden_state_layer_ids = aux_layers
    return SimpleNamespace(
        method=method,
        num_speculative_tokens=num_speculative_tokens,
        use_eagle=lambda: method in ("eagle", "eagle3", "mtp", "dflash", "dspark"),
        parallel_drafting=parallel_drafting,
        kv_cache_dtype=kv_cache_dtype,
        draft_model_config=SimpleNamespace(
            model=draft_model,
            revision=revision,
            code_revision=code_revision,
            hf_config=hf_cfg,
        ),
    )


def _make_push_reg_worker(
    cfg: SimpleNamespace,
    backend_name: str = "FLASH_ATTN",
    *,
    has_mamba: bool = False,
):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration import (
        RegistrationMixin,
    )

    w = object.__new__(RegistrationMixin)
    w.vllm_config = cfg
    w.backend_name = backend_name
    w.dsv41_layout = None
    w._has_mamba = has_mamba
    w._TRANSFER_MODE = "push"
    return w


def test_push_compat_hash_preserves_rolling_upgrade_and_dspark_interop():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        compute_nixl_compatibility_hash,
    )

    base_cfg = _make_push_compat_cfg(spec=None)
    legacy_main_hash = compute_nixl_compatibility_hash(
        base_cfg,
        "FLASH_ATTN",
        transfer_mode="push",
    )
    prefill_w = _make_push_reg_worker(base_cfg, "FLASH_ATTN")
    decode_dspark_w = _make_push_reg_worker(
        _make_push_compat_cfg(
            spec=_make_spec_cfg(method="dspark", aux_layers=[2, 30, 58])
        ),
        "FLASH_ATTN",
    )
    # Non-speculative hash matches main's upstream NIXL push hash bit-for-bit,
    # and decode-only DSpark matches both new and pre-upgrade non-spec peers.
    assert prefill_w._compute_push_compat_hash() == legacy_main_hash
    assert decode_dspark_w._compute_push_compat_hash() == legacy_main_hash

    assert (
        prefill_w._compute_push_compat_hash()
        != _make_push_reg_worker(base_cfg, "TRITON_ATTN")._compute_push_compat_hash()
    )
    assert (
        prefill_w._compute_push_compat_hash()
        != _make_push_reg_worker(
            _make_push_compat_cfg(cache_dtype="fp8"), "FLASH_ATTN"
        )._compute_push_compat_hash()
    )


@pytest.mark.parametrize("has_mamba", [False, True])
def test_push_compat_hash_rejects_incompatible_eagle_with_identical_shapes(
    has_mamba: bool,
):
    base_eagle = _make_push_reg_worker(
        _make_push_compat_cfg(
            disable_hma=not has_mamba,
            spec=_make_spec_cfg(
                method="eagle3",
                draft_model="eagle-v1",
                revision="r1",
                aux_layers=[2, 16, 30],
                kv_cache_dtype=None,
            ),
        ),
        has_mamba=has_mamba,
    )
    base_hash = base_eagle._compute_push_compat_hash()

    # Explicit draft kv_cache_dtype matching target cache_dtype stays compatible.
    same_eff_dtype = _make_push_reg_worker(
        _make_push_compat_cfg(
            disable_hma=not has_mamba,
            spec=_make_spec_cfg(
                method="eagle3",
                draft_model="eagle-v1",
                revision="r1",
                aux_layers=[2, 16, 30],
                kv_cache_dtype="bfloat16",
            ),
        ),
        has_mamba=has_mamba,
    )
    assert same_eff_dtype._compute_push_compat_hash() == base_hash

    incompatible_specs = [
        None,
        _make_spec_cfg(
            method="eagle3",
            draft_model="eagle-v2",
            revision="r1",
            aux_layers=[2, 16, 30],
        ),
        _make_spec_cfg(
            method="eagle3",
            draft_model="eagle-v1",
            revision="r2",
            aux_layers=[2, 16, 30],
        ),
        _make_spec_cfg(
            method="eagle3",
            draft_model="eagle-v1",
            revision="r1",
            aux_layers=[4, 20, 40],
        ),
        _make_spec_cfg(
            method="eagle3",
            draft_model="eagle-v1",
            revision="r1",
            aux_layers=[2, 16, 30],
            parallel_drafting=True,
        ),
        _make_spec_cfg(
            method="eagle3",
            draft_model="eagle-v1",
            revision="r1",
            aux_layers=[2, 16, 30],
            kv_cache_dtype="fp8",
        ),
    ]
    for bad_spec in incompatible_specs:
        peer = _make_push_reg_worker(
            _make_push_compat_cfg(disable_hma=not has_mamba, spec=bad_spec),
            has_mamba=has_mamba,
        )
        assert peer._compute_push_compat_hash() != base_hash


def test_dspark_draft_layers_excluded_from_push_pairing_unlike_eagle():
    import numpy as np

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.semantic_pairing import (
        select_pp_regions_and_pairings,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_worker import (
        IluNixlPushWorkerMixin,
    )

    layer_region_ids = {
        "model.layers.0.self_attn.attn": [0],
        "model.layers.1.self_attn.attn": [1],
        "draft_model.model.layers.0.self_attn.attn": [2],
        "draft_model.model.layers.2.self_attn.attn": [3],
    }
    group_region_ids = [
        np.array([0, 1], dtype=np.int64),
        np.array([2, 3], dtype=np.int64),
    ]
    kv_groups = [
        SimpleNamespace(
            is_eagle_group=False,
            layer_names=[
                "model.layers.0.self_attn.attn",
                "model.layers.1.self_attn.attn",
            ],
        ),
        SimpleNamespace(
            is_eagle_group=True,
            layer_names=[
                "draft_model.model.layers.0.self_attn.attn",
                "draft_model.model.layers.2.self_attn.attn",
            ],
        ),
    ]

    def _worker_with_method(method: str):
        w = object.__new__(IluNixlPushWorkerMixin)
        w.vllm_config = SimpleNamespace(
            speculative_config=_make_spec_cfg(method=method)
        )
        w.kv_cache_config = SimpleNamespace(kv_cache_groups=kv_groups)
        return w

    dspark_w = _worker_with_method("dspark")
    eagle_w = _worker_with_method("eagle3")
    assert dspark_w._mtp_enabled() is False
    assert eagle_w._mtp_enabled() is True

    _, _, dspark_local, dspark_remote, _, _ = select_pp_regions_and_pairings(
        local_pp_split="2",
        local_pp_rank=0,
        local_layer_region_ids=layer_region_ids,
        local_region_ids_by_group=group_region_ids,
        local_transfer_regions=None,
        remote_pp_split="2",
        remote_pp_rank=0,
        remote_layer_region_ids=layer_region_ids,
        remote_region_ids_by_group=group_region_ids,
        remote_transfer_regions=None,
        is_hma_required=False,
        include_final_stage_extra_layers=dspark_w._mtp_enabled(),
    )
    assert dspark_local == [0, 1]
    assert dspark_remote == [0, 1]

    _, _, eagle_local, eagle_remote, _, _ = select_pp_regions_and_pairings(
        local_pp_split="2",
        local_pp_rank=0,
        local_layer_region_ids=layer_region_ids,
        local_region_ids_by_group=group_region_ids,
        local_transfer_regions=None,
        remote_pp_split="2",
        remote_pp_rank=0,
        remote_layer_region_ids=layer_region_ids,
        remote_region_ids_by_group=group_region_ids,
        remote_transfer_regions=None,
        is_hma_required=False,
        include_final_stage_extra_layers=eagle_w._mtp_enabled(),
    )
    assert eagle_local == [0, 1, 2, 3]
    assert eagle_remote == [0, 1, 2, 3]
