# SPDX-License-Identifier: Apache-2.0
"""GLM wire geometry with CPU tensors and the production route planners."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import msgspec
import pytest
import torch
from vllm.v1.kv_cache_interface import KpoolTailSpec, MambaSpec

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.semantic_pairing import (
    build_mamba_hma_transfer_routes,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
    SemanticTransferRegion,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
    IluNixlPushAgentMetadata,
    IluNixlPushHandshakePayload,
)
from vllm_iluvatar.models.glm5next.state_layout import (
    GLM5NEXT_ARCHS,
    PUSH_STATE_WIRE_VERSION,
    decode_state_metadata,
    encode_state_metadata,
    registered_layout,
    spec_layout,
    validate_state_pair,
)

PAGE = 4718592
NAME = "layers.3.self_attn"


def config(module=None):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=GLM5NEXT_ARCHS[:1],
            hf_text_config=SimpleNamespace(index_kpool=4),
        ),
        compilation_config=SimpleNamespace(static_forward_context={NAME: module}),
    )


def kda(pitch, tp=1):
    return MambaSpec(
        block_size=2304,
        page_size_padded=PAGE,
        shapes=((24576 // tp, pitch), (64 // tp, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
    )


def tail(ring):
    return KpoolTailSpec(
        block_size=ring,
        sliding_window=ring,
        num_kv_heads=2,
        head_size=128,
        head_size_v=0,
        dtype=torch.bfloat16,
        page_size_padded=152064,
    )


def kda_region(pitch, tp):
    spec = kda(pitch, tp)
    key = "3:mamba_cache"
    return SemanticTransferRegion(
        region_id=0,
        block_len=PAGE,
        block_stride=PAGE,
        shared_by=[NAME],
        identities=[key],
        identity_groups={key: [0]},
        layer_indices=[3],
        group_ids=[0],
        cache_kinds=["mamba_cache"],
        block_tokens=spec.block_size,
        state_layouts={key: spec_layout(spec, tp, 4)},
    )


def region(ring):
    layout = spec_layout(tail(ring), 1, 4)
    groups = {"3:indexer_k_cache": [0], "3:kpool_tail_cache": [1]}
    return SemanticTransferRegion(
        region_id=0,
        block_len=2112,
        block_stride=2112,
        shared_by=["layers.3.indexer.k_cache", "layers.3.indexer.tail_cache"],
        identities=list(groups),
        identity_groups=groups,
        layer_indices=[3],
        group_ids=[0, 1],
        cache_kinds=["indexer_k_cache", "kpool_tail_cache"],
        block_tokens=4608,
        state_layouts={"3:kpool_tail_cache": layout},
    )


def routes(local, remote):
    is_mamba = any(ident.endswith(":mamba_cache") for ident in local.identities)
    return build_mamba_hma_transfer_routes(
        [0],
        [0],
        [local],
        [remote],
        overlap_start=2,
        overlap_end=4,
        num_local_groups=2,
        require_glm_state=True,
        ssm_region_indices=[local.region_id] if is_mamba else [],
    )[0]


def test_shared_owner_ring_and_pp_overlap():
    p = region(4)
    with pytest.raises(ValueError, match="3:kpool_tail_cache"):
        routes(p, region(16))
    with pytest.raises(ValueError, match="GLM state layout"):
        routes(p, replace(p, state_layouts=None))
    with pytest.raises(ValueError, match="GLM state identity"):
        routes(p, replace(p, identities=["3:indexer_k_cache"]))
    d = region(4)
    d.identities.append("45:kpool_tail_cache")
    both = routes(p, d)
    assert [(r.local_group_idx, r.remote_group_idx) for r in both] == [(0, 0), (1, 1)]


def test_registration_uses_bound_kda_views_and_offsets():
    spec = kda(3)
    raw = torch.empty((2, PAGE), dtype=torch.uint8)
    conv_bytes = 24576 * 3 * 2
    conv = raw[:, :conv_bytes].view(torch.bfloat16).reshape(2, 24576, 3)
    ssm = (
        raw[:, conv_bytes : conv_bytes + 4194304]
        .view(torch.float32)
        .reshape(2, 64, 128, 128)
    )
    cfg = config(SimpleNamespace(kv_cache=(conv, ssm)))
    decomp = SimpleNamespace(
        ssm_sizes=(conv_bytes, 4194304),
        local_conv_offsets=[(i * conv_bytes // 3, conv_bytes // 3) for i in range(3)],
    )
    assert registered_layout(cfg, NAME, spec, raw, 1, decomp) == spec_layout(spec, 1, 4)
    cfg.compilation_config.static_forward_context[NAME].kv_cache = (
        conv,
        ssm.transpose(2, 3),
    )
    with pytest.raises(ValueError, match="bound view"):
        registered_layout(cfg, NAME, spec, raw, 1, decomp)


def test_registration_uses_ring_row_order():
    spec = tail(4)
    view = torch.empty_strided(
        (2, 2, 4, 128), (76032, 512, 128, 1), dtype=torch.bfloat16
    )
    cfg = config(SimpleNamespace(_index_kpool=4))
    assert registered_layout(cfg, NAME, spec, view, 1, None) == spec_layout(spec, 1, 4)
    bad = view.as_strided(view.shape, (76032, 128, 256, 1))
    with pytest.raises(ValueError, match="bound view"):
        registered_layout(cfg, NAME, spec, bad, 1, None)


@dataclass
class LegacyEnvelope:
    agent_metadata_bytes: bytes


@dataclass
class VersionedEnvelope:
    agent_metadata_bytes: bytes | tuple[int, bytes]


def test_legacy_in_both_directions():
    cfg = config()
    payload = encode_state_metadata(cfg, b"rank")
    assert payload == (2, b"rank")
    wire = msgspec.msgpack.encode(VersionedEnvelope(payload))
    with pytest.raises(msgspec.ValidationError):
        msgspec.msgpack.decode(wire, type=LegacyEnvelope)
    peer = msgspec.msgpack.decode(wire, type=VersionedEnvelope)
    assert decode_state_metadata(cfg, peer.agent_metadata_bytes) == b"rank"
    for old in (b"rank", (1, b"rank"), (999, b"rank")):
        with pytest.raises(ValueError, match="layout version"):
            decode_state_metadata(cfg, old)
    assert encode_state_metadata(None, b"rank") == decode_state_metadata(None, b"rank")


@pytest.mark.parametrize(
    "payload",
    [
        (),
        (PUSH_STATE_WIRE_VERSION,),
        (PUSH_STATE_WIRE_VERSION, b"rank", 0),
        (PUSH_STATE_WIRE_VERSION, "rank"),
        (True, b"rank"),
        (float(PUSH_STATE_WIRE_VERSION), b"rank"),
    ],
)
def test_malformed_glm_envelope(payload):
    with pytest.raises(ValueError, match="layout version"):
        decode_state_metadata(config(), payload)


def round_trip_push_region(owner, ssm_sizes=(0, 0), *, mtp_depth=0):
    agent = IluNixlPushAgentMetadata(
        engine_id="D",
        agent_metadata=b"rank0",
        kv_caches_base_addr=[4096],
        device_id=0,
        num_blocks=2,
        block_lens=[owner.block_len],
        block_strides=[owner.block_stride],
        kv_cache_layout="LBNHC",
        block_size=owner.block_tokens,
        ssm_sizes=ssm_sizes,
        attn_backend_name="FLASHMLA_SPARSE",
        physical_blocks_per_logical_kv_block=1,
        transfer_regions=[owner],
    )
    cfg = config()
    envelope = IluNixlPushHandshakePayload(
        compatibility_hash="glm",
        mtp_depth=mtp_depth,
        agent_metadata_bytes=encode_state_metadata(cfg, msgspec.msgpack.encode(agent)),
    )
    wire = msgspec.msgpack.encode(envelope)
    peer = msgspec.msgpack.decode(wire, type=IluNixlPushHandshakePayload)
    assert peer.mtp_depth == mtp_depth
    payload = decode_state_metadata(cfg, peer.agent_metadata_bytes)
    decoded = msgspec.msgpack.decode(payload, type=IluNixlPushAgentMetadata)
    assert decoded == agent
    return decoded.transfer_regions[0]


@pytest.mark.parametrize("remote_tp", [1, 2])
def test_push_kda_metadata_round_trip(remote_tp):
    local = kda_region(8, tp=1)
    remote = kda_region(8, tp=remote_tp)
    key = "3:mamba_cache"
    segments = remote.state_layouts[key].kda_segments(remote_tp)
    peer = round_trip_push_region(remote, ssm_sizes=segments[-1], mtp_depth=5)
    assert routes(local, peer)[0].is_ssm
    # Equal padded page sizes must not hide missing state or a different pitch.
    with pytest.raises(ValueError, match=key):
        routes(kda_region(3, tp=1), peer)
    with pytest.raises(ValueError, match=key):
        routes(local, replace(peer, state_layouts=None))


def test_push_kpool_metadata_round_trip():
    peer = round_trip_push_region(region(4))
    key = "3:kpool_tail_cache"
    layout = peer.state_layouts[key]
    validate_state_pair(key, spec_layout(tail(4), 1, 4), layout)
    with pytest.raises(ValueError, match="GLM state layout"):
        validate_state_pair(key, spec_layout(tail(16), 1, 4), layout)


def test_push_registers_both_names_of_index_owner():
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_worker import (
        IluNixlPushWorkerMixin,
    )

    index_name = NAME + ".indexer.k_cache"
    tail_name = NAME + ".indexer.tail_cache"
    owner = torch.empty((144, 16, 132), dtype=torch.uint8)
    tail_view = owner.view(torch.bfloat16).as_strided(
        (2, 2, 4, 128), (76032, 512, 128, 1)
    )
    cfg = config()
    cfg.compilation_config.static_forward_context[tail_name] = SimpleNamespace(
        _index_kpool=4
    )
    specs = {
        index_name: MLAAttentionSpec(
            block_size=4608, num_kv_heads=1, head_size=132, dtype=torch.uint8
        ),
        tail_name: tail(4),
    }
    groups = [
        SimpleNamespace(kv_cache_spec=spec, layer_names=[name])
        for name, spec in specs.items()
    ]
    worker = SimpleNamespace(
        vllm_config=cfg,
        world_size=1,
        _conv_decomp=None,
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        device_kv_caches={index_name: owner, tail_name: tail_view},
        num_blocks=144,
        _logical_num_blocks=2,
        _physical_blocks_per_logical_kv_block=72,
        block_len_per_layer=[2112],
        block_stride_per_layer=[2112],
        transfer_topo=None,
    )
    (r,) = IluNixlPushWorkerMixin._build_hma_transfer_regions(
        worker,
        {index_name: [0], tail_name: [0]},
        [[0], [0]],
    )
    assert (r.block_tokens, r.block_len, r.kernel_blocks) == (4608, 2112, 72)
    assert r.identity_groups == {"3:indexer_k_cache": [0], "3:kpool_tail_cache": [1]}
    assert r.state_layouts == {"3:kpool_tail_cache": spec_layout(tail(4), 1, 4)}


@pytest.mark.parametrize(
    ("local_tp", "remote_tp", "local_rank"), [(1, 2, 0), (2, 1, 1), (1, 1, 0)]
)
def test_push_requires_same_conv_pitch_across_tp(local_tp, remote_tp, local_rank):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import (
        MambaConvSplitInfo,
    )

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_worker import (
        IluNixlPushWorkerMixin,
    )

    width = 8
    local_proj = 8192 // local_tp
    remote_proj = 8192 // remote_tp
    local_conv_bytes = 3 * local_proj * width * 2
    remote_conv_bytes = 3 * remote_proj * width * 2
    ratio = local_tp // remote_tp if local_tp >= remote_tp else -(remote_tp // local_tp)
    worker = SimpleNamespace(
        world_size=local_tp,
        tp_rank=local_rank,
        transfer_topo=SimpleNamespace(tp_ratio=lambda size: ratio),
        _mamba_ssm_size=(local_conv_bytes, 4194304 // local_tp),
        _conv_decomp=MambaConvSplitInfo(
            width, (local_proj,) * 3, 2, (local_conv_bytes, 4194304 // local_tp)
        ),
        _stack_descs=NixlBaseConnectorWorker._stack_descs,
    )
    peer = SimpleNamespace(
        ssm_sizes=(remote_conv_bytes, 4194304 // remote_tp),
        physical_blocks_per_logical_kv_block=1,
        num_blocks=1,
        block_strides=[4718592],
        transfer_regions=[],
        kv_caches_base_addr=[0],
        device_id=0,
    )
    build = IluNixlPushWorkerMixin._build_pp_mamba_remote
    addresses = build(worker, peer, [0], remote_tp)[:, 0].tolist()
    shard = local_rank * local_proj * width * 2 if local_tp > remote_tp else 0
    assert addresses[:3] == [i * remote_proj * width * 2 + shard for i in range(3)]
    assert addresses[3] == remote_conv_bytes + local_rank * (4194304 // local_tp)

    peer.ssm_sizes = (3 * remote_proj * 3 * 2, peer.ssm_sizes[1])
    with pytest.raises(ValueError, match="Incompatible Push conv state"):
        build(worker, peer, [0], remote_tp)
    assert build(worker, peer, [], remote_tp).shape == (0, 3)


def test_store_separates_equal_padded_pages_with_different_conv_pitch():
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
        compute_store_topology_namespace,
    )

    cfg = config()
    cfg.parallel_config = SimpleNamespace(
        tensor_parallel_size=1, pipeline_parallel_size=1
    )

    def store_namespace(pitch):
        cache = KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec([NAME], kda(pitch))],
        )
        return compute_store_topology_namespace(cfg, cache, hash_block_size=2304)

    assert store_namespace(3) != store_namespace(8)
    assert store_namespace(8) == store_namespace(8)


def test_store_state_identity_tracks_layout_with_equal_padding():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
        _json_digest,
        _single_spec_sig,
    )

    def signature(spec, cfg):
        return _single_spec_sig(spec, cfg, 1, "", include_state_shapes=False)

    p = signature(kda(3), config())
    d = signature(kda(8), config())
    assert p["ps"] == d["ps"] == PAGE
    assert p["glm_state_layout"] != d["glm_state_layout"]
    assert _json_digest(p) != _json_digest(d)
    assert "glm_state_layout" not in signature(kda(3), None)


def test_store_sd_and_ds_are_distinct_without_weakening_transport(monkeypatch):
    from vllm.model_executor.layers.mamba import mamba_utils

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
        _json_digest,
        _single_spec_sig,
    )

    def signature(spec, axes):
        monkeypatch.setattr(mamba_utils, "get_conv_state_layout", lambda: axes)
        return _single_spec_sig(spec, config(), 1, "", include_state_shapes=False)

    ds = kda(3)
    sd = MambaSpec(
        block_size=ds.block_size,
        page_size_padded=PAGE,
        dtypes=ds.dtypes,
        shapes=((3, 24576), ds.shapes[1]),
    )
    stored = signature(sd, "SD")
    assert stored["glm_state_layout"]["shapes"] == sd.shapes
    assert stored["glm_state_layout"]["dtypes"] == ["torch.bfloat16", "torch.float32"]
    assert stored["glm_state_layout"]["conv_axes"] == "SD"
    assert _json_digest(stored) == _json_digest(signature(sd, "SD"))
    assert _json_digest(stored) != _json_digest(signature(ds, "DS"))
    # Even identical axis lengths do not give the two slot orders the same meaning.
    square = MambaSpec(
        block_size=2304,
        page_size_padded=PAGE,
        shapes=((3, 3), (1, 1, 1)),
        dtypes=ds.dtypes,
    )
    assert _json_digest(signature(square, "SD")) != _json_digest(
        signature(square, "DS")
    )
    with pytest.raises(ValueError, match="Unsupported GLM KDA Q/K/V partition"):
        registered_layout(config(), NAME, sd, None, 1, None)


@pytest.fixture
def push_batch(monkeypatch):
    from collections import defaultdict
    from threading import Lock
    from unittest.mock import Mock

    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        base_worker,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.handshake import (
        HandshakeMixin,
    )

    class Worker(HandshakeMixin, base_worker.IluNixlPushWorkerMixin):
        pass

    worker = Worker()
    worker.engine_id = "P"
    worker.vllm_config = config()
    worker.pp_rank = 0
    worker.pp_split = "4"
    worker._is_hma_required = worker._has_mamba = worker.use_mla = True
    worker._group_spec_types = (MLAAttentionSpec, MLAAttentionSpec)
    worker.block_len_per_layer = [2112]
    worker._is_region_replicated = lambda rid: True
    local = region(4)
    worker.layer_region_ids = {name: [0] for name in local.shared_by}
    worker.region_ids_by_group = [[0], [0]]
    worker.transfer_regions = [local]
    worker._remote_agents = {"existing": {0: "old"}}
    worker._engine_last_active = {}
    worker._handshake_lock = Lock()
    worker._track_remote_engine_replacement = Mock()
    engines = {"existing": object()}
    worker.transfer_topo = SimpleNamespace(
        register_remote_engine=engines.setdefault,
        get_engine_info=engines.__getitem__,
        unregister_remote_engine=lambda key: engines.pop(key, None),
        tp_ratio=lambda tp: -2,
        block_size_ratio=lambda block: 1,
        block_size=64,
    )
    worker.tp_mappings = {}
    monkeypatch.setattr(
        base_worker,
        "compute_tp_mapping",
        lambda **kwargs: SimpleNamespace(all_source_ranks=[0, 1]),
    )
    worker._remote_pp_size_by_engine = {}
    worker._remote_pp_split_by_engine = {}
    worker.dst_num_blocks = {}
    worker.dst_region_num_blocks = {}
    worker.dst_region_group_ids = {}
    worker.dst_uses_region_group_mapping = {}
    worker.dst_region_mem_types = {}
    worker.kv_caches_base_addr = {}
    worker.local_region_ids_by_group = {}
    worker.remote_region_ids_by_group = {}
    worker.dst_xfer_side_handles = defaultdict(dict, {"existing": {0: "old-dst"}})
    worker.src_xfer_handles_by_tp_ratio = {(1, 64): ["old-src"]}
    worker.src_xfer_handles_by_block_size = {64: "initial"}
    worker.src_blocks_data = []
    worker.num_descs = 1
    worker.nixl_memory_type = "VRAM"
    worker._remote_transfer_regions = lambda *args: [(0, 2112, 0)]
    worker._build_local_splits_from_plan = lambda *args: [[], []]
    native = worker.nixl_wrapper = Mock()
    native.add_remote_agent.side_effect = lambda blob: blob.decode()
    native.prep_xfer_dlist.side_effect = lambda peer, descs: (
        native.prep_xfer_dlist.call_count
    )

    def meta(rank):
        return SimpleNamespace(
            engine_id="D",
            agent_metadata=f"rank{rank}".encode(),
            num_blocks=4,
            block_lens=[2112],
            block_size=64,
            pp_split="4",
            layer_region_ids=worker.layer_region_ids,
            transfer_regions=[region(4)],
            region_ids_by_group=[[0], [0]],
            physical_blocks_per_logical_kv_block=1,
            kv_caches_base_addr=[1000],
            device_id=0,
        )

    rows = [(i, 0, i, meta(i)) for i in range(2)]

    def install():
        return worker._install_fetched_handshake(
            engine_id="D",
            host="localhost",
            port=1,
            remote_tp_size=2,
            remote_pp_size=1,
            notif_agents_only=False,
            fetched_ranks=rows,
        )

    return worker, rows, install, engines


@pytest.mark.parametrize("fault", [None, "depth", "version", "ring"])
def test_glm_push_handshake_precedes_native_install(push_batch, monkeypatch, fault):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        handshake,
    )

    worker, rows, _, _ = push_batch
    worker.use_host_buffer = True
    worker._hetero_cfg = SimpleNamespace(enabled=False)
    worker._handshake_uses_pp_tuple_protocol = True
    worker.enforce_compat_hash = False
    worker.compat_hash = "glm"
    worker.xfer_handshake_metadata = IluNixlPushHandshakePayload(
        compatibility_hash="glm", mtp_depth=0, agent_metadata_bytes=b""
    )
    worker.transfer_topo.handshake_target_ranks = lambda _: [0, 1]
    sock = Mock()
    monkeypatch.setattr(handshake, "zmq_ctx", lambda *_: nullcontext(sock))

    def reply(rank, meta):
        if rank == 1 and fault == "ring":
            meta.transfer_regions = [region(16)]
        agent = IluNixlPushAgentMetadata(
            **vars(meta),
            tp_rank=rank,
            block_strides=meta.block_lens,
            kv_cache_layout="LBNHC",
            ssm_sizes=(0, 0),
            attn_backend_name="FLASHMLA_SPARSE",
        )
        payload = encode_state_metadata(
            worker.vllm_config, msgspec.msgpack.encode(agent)
        )
        if rank == 1 and fault in ("version", "depth"):
            # A depth mismatch must win even if the inner version is also wrong.
            payload = (1, payload[1])
        wire = replace(
            worker.xfer_handshake_metadata,
            mtp_depth=5 if rank == 1 and fault == "depth" else 0,
            agent_metadata_bytes=payload,
        )
        return [msgspec.msgpack.encode(wire), msgspec.msgpack.encode(0.0)]

    sock.recv_multipart.side_effect = [reply(i, meta) for i, _, _, meta in rows]
    if fault is None:
        assert worker._nixl_handshake("localhost", 1, 2, "D") == {
            0: "rank0",
            1: "rank1",
        }
        return
    errors = {
        "depth": (RuntimeError, "MTP depth mismatch"),
        "version": (ValueError, "layout version"),
        "ring": (ValueError, "3:kpool_tail_cache"),
    }
    error, message = errors[fault]
    with pytest.raises(error, match=message):
        worker._nixl_handshake("localhost", 1, 2, "D")
    worker.nixl_wrapper.add_remote_agent.assert_not_called()
    worker.nixl_wrapper.prep_xfer_dlist.assert_not_called()


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("transfer_regions", [region(16)], "3:kpool_tail_cache"),
        ("block_lens", [2113], "selected region size"),
        ("num_blocks", 5, "num_blocks"),
    ],
)
def test_push_validates_all_ranks_before_install_and_can_retry(
    push_batch, field, value, error
):
    w, rows, install, engines = push_batch
    second = rows[1][3]
    original = getattr(second, field)
    setattr(second, field, value)
    with pytest.raises((ValueError, AssertionError), match=error):
        install()
    w.nixl_wrapper.add_remote_agent.assert_not_called()
    w.nixl_wrapper.prep_xfer_dlist.assert_not_called()
    assert set(engines) == {"existing"}
    assert w._remote_agents == {"existing": {0: "old"}}
    assert w._engine_last_active == {}
    w._track_remote_engine_replacement.assert_not_called()
    setattr(second, field, original)
    assert install() == {0: "rank0", 1: "rank1"}


@pytest.mark.parametrize("failure", ["later_add", "later_dlist", "partial_split"])
def test_push_rolls_back_native_batch_and_retries(push_batch, failure):
    w, _, install, engines = push_batch
    native = w.nixl_wrapper
    acquired = []
    acquired_peers = []

    def add(blob):
        peer = blob.decode()
        if failure == "later_add" and peer == "rank1":
            raise RuntimeError("injected add failure")
        acquired_peers.append(peer)
        return peer

    def prep(peer, descs):
        if (failure == "later_dlist" and peer == "rank1") or (
            failure == "partial_split"
            and peer == "NIXL_INIT_AGENT"
            and len(acquired) == 2
        ):
            raise RuntimeError("injected prep failure")
        handle = len(acquired) + 1
        acquired.append(handle)
        return handle

    native.add_remote_agent.side_effect = add
    native.prep_xfer_dlist.side_effect = prep
    with pytest.raises(RuntimeError, match="injected"):
        install()
    assert (
        sorted(c.args[0] for c in native.release_dlist_handle.call_args_list)
        == acquired
    )
    assert (
        sorted(c.args[0] for c in native.remove_remote_agent.call_args_list)
        == acquired_peers
    )
    assert w._remote_agents == {"existing": {0: "old"}}
    assert w.dst_xfer_side_handles == {"existing": {0: "old-dst"}}
    assert w.src_xfer_handles_by_tp_ratio == {(1, 64): ["old-src"]}
    assert w.src_xfer_handles_by_block_size == {64: "initial"}
    assert w.dst_num_blocks == w.tp_mappings == w.kv_caches_base_addr == {}
    assert w.local_region_ids_by_group == w.remote_region_ids_by_group == {}
    assert set(engines) == {"existing"}
    failure = None
    assert install() == {0: "rank0", 1: "rank1"}
    assert set(w.dst_xfer_side_handles["D"]) == {0, 1}
    assert len(w.src_xfer_handles_by_tp_ratio[(-2, 64)]) == 2


def test_push_extension_preserves_published_rank_and_shared_split(push_batch):
    w, rows, install, engines = push_batch
    # A one-rank connection already owns the native peer and destination list.
    second = rows.pop()
    assert install() == {0: "rank0"}
    retained_peer = w._remote_agents["D"][0]
    retained_dst = w.dst_xfer_side_handles["D"][0]
    retained_src = list(w.src_xfer_handles_by_tp_ratio[(-2, 64)])
    retained_topology = engines["D"]
    rows.append(second)
    w.nixl_wrapper.prep_xfer_dlist.side_effect = RuntimeError("new dlist failed")
    with pytest.raises(RuntimeError, match="new dlist failed"):
        install()
    assert w._remote_agents["D"] == {0: retained_peer}
    assert w.dst_xfer_side_handles["D"] == {0: retained_dst}
    assert w.src_xfer_handles_by_tp_ratio[(-2, 64)] == retained_src
    assert engines["D"] is retained_topology
    w.nixl_wrapper.remove_remote_agent.assert_called_once_with("rank1")
    w.nixl_wrapper.release_dlist_handle.assert_not_called()
    w.nixl_wrapper.prep_xfer_dlist.side_effect = lambda *args: "new-dst"
    assert install() == {0: "rank0", 1: "rank1"}

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
    )

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        IluNixlPushConnectorWorkerMixin,
    )

    w._engine_by_address = {}
    w._engine_clock_offset = {}
    IluNixlPushConnectorWorkerMixin._cleanup_remote_engine_aux_state(w, "D")
    NixlBaseConnectorWorker._cleanup_remote_engine(w, "D", log_eviction=False)
    assert set(engines) == {"existing"}
    assert w._remote_agents == {"existing": {0: "old"}}
    assert w.src_xfer_handles_by_tp_ratio[(-2, 64)] == retained_src
    assert {c.args[0] for c in w.nixl_wrapper.release_dlist_handle.call_args_list} == {
        retained_dst,
        "new-dst",
    }


def test_failed_install_releases_new_source_block_size(push_batch):
    w, rows, install, _ = push_batch
    for _, _, _, meta in rows:
        meta.block_size = 32
    w.transfer_topo.block_size_ratio = lambda size: 64 // size
    w.src_blocks_data_by_block_size = {64: ["initial-data"]}
    w.register_local_xfer_handler = lambda size: ("new-block-handle", ["data"])

    def prepare(peer, descs):
        if peer == "rank1":
            raise RuntimeError("second rank failed")
        return w.nixl_wrapper.prep_xfer_dlist.call_count

    w.nixl_wrapper.prep_xfer_dlist.side_effect = prepare
    with pytest.raises(RuntimeError, match="second rank"):
        install()
    released = [c.args[0] for c in w.nixl_wrapper.release_dlist_handle.call_args_list]
    assert sorted(h for h in released if isinstance(h, int)) == [1, 2, 3]
    assert [h for h in released if isinstance(h, str)] == ["new-block-handle"]
    assert w.src_xfer_handles_by_block_size == {64: "initial"}
    assert w.src_blocks_data_by_block_size == {64: ["initial-data"]}
