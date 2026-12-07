"""Exercise the actual wire decoder without NIXL agents, sockets, or GPUs."""

from dataclasses import asdict
from types import SimpleNamespace

import msgspec
import pytest
import torch

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl import metadata
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.metadata import (
    NixlAgentMetadata,
    NixlHandshakePayload,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.worker import (
    NixlConnectorWorker,
)


def agent(format_name):
    # Empty registrations occur on PP ranks too. Format identity cannot depend
    # on a scale pointer happening to be present in this rank's geometry.
    return NixlAgentMetadata(
        engine_id="peer",
        agent_metadata=b"native-agent",
        kv_caches_base_addr=[],
        device_id=0,
        num_blocks=3,
        kv_cache_layout="NIXL",
        block_size=64,
        ssm_sizes=(0, 0),
        attn_backend_name="ILU_FLASHMLA_SPARSE_DSV41",
        physical_blocks_per_logical_kv_block=1,
        physical_block_size=64,
        logical_num_blocks=3,
        layer_ptr_mapping={},
        layer_block_len_mapping={},
        layer_desc_mapping={},
        layer_num_blocks_mapping={},
        layer_group_mapping={},
        layer_kernel_blocks_mapping={},
        layer_block_tokens_mapping={},
        layer_backend_mapping={},
        global_rank=0,
        pp_rank=0,
        tp_rank=0,
        main_kv_format=format_name,
    )


def payload(format_name, *, inner_format=None, remote_hash="compatible"):
    return NixlHandshakePayload(
        compatibility_hash=remote_hash,
        agent_metadata_bytes=msgspec.msgpack.encode(
            agent(format_name if inner_format is None else inner_format)
        ),
        main_kv_format=format_name,
    )


def test_mamba_state_policy_roundtrips_and_old_messages_default_to_unknown():
    metadata = agent("none")
    metadata.layer_mamba_cache_modes = {"state": "align"}
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(metadata), type=NixlAgentMetadata
    )
    assert decoded.layer_mamba_cache_modes == {"state": "align"}

    old_message = asdict(metadata)
    old_message.pop("layer_mamba_cache_modes")
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(old_message), type=NixlAgentMetadata
    )
    assert decoded.layer_mamba_cache_modes == {}


def test_attention_subblock_capability_roundtrips_and_defaults_off_for_old_peers():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.layer_mapping import (
        RegistrationView,
    )

    value = agent("none")
    value.supports_attention_subblocks = True
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(value), type=NixlAgentMetadata
    )
    assert RegistrationView.from_agent_metadata(decoded).supports_attention_subblocks

    old_message = asdict(value)
    old_message.pop("supports_attention_subblocks")
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(old_message), type=NixlAgentMetadata
    )
    assert not RegistrationView.from_agent_metadata(
        decoded
    ).supports_attention_subblocks


@pytest.mark.parametrize("hybrid", [False, True])
def test_scheduler_global_prefix_width_is_not_a_hybrid_group_width(hybrid):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.scheduler import (
        NixlConnectorScheduler,
    )

    # EngineCore updates its prefix-cache width after spawning workers. The
    # hybrid connector transfers scheduler blocks using per-layer descriptors.
    scheduler = SimpleNamespace(
        block_size=128,
        _has_multi_size=hybrid,
        group_block_sizes=[64, 128, 256],
        node_info={},
        _scheduler_loop_t=object(),
    )
    if hybrid:
        NixlConnectorScheduler.set_xfer_handshake_metadata(
            scheduler, {0: payload("i8g64")}
        )
        assert scheduler.node_info["physical_block_size"] == 128
    else:
        with pytest.raises(ValueError, match="all ranks of an engine must agree"):
            NixlConnectorScheduler.set_xfer_handshake_metadata(
                scheduler, {0: payload("i8g64")}
            )


def fetch(
    local_format, encoded, monkeypatch, *, enforce=False, local_hash="compatible"
):
    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", local_format)
    worker = NixlConnectorWorker.__new__(NixlConnectorWorker)
    worker.compat_hash = local_hash
    worker.enforce_handshake_compat = enforce
    module = __import__(NixlConnectorWorker.__module__, fromlist=["zmq_comm2proxy"])
    monkeypatch.setattr(module, "zmq_comm2proxy", lambda *args, **kwargs: encoded)
    return worker._fetch_remote_agent_metadata(
        None,
        engine_id="peer",
        global_remote_rank=0,
        handshake_decoder=msgspec.msgpack.Decoder(NixlHandshakePayload),
        decoder=msgspec.msgpack.Decoder(NixlAgentMetadata),
    )


@pytest.mark.parametrize(
    "local_format,remote_format",
    [
        ("none", "i8g64"),
        ("none", "i4g32"),
        ("i8g64", "none"),
        ("i4g32", "none"),
        ("i8g64", "i4g32"),
        ("i4g32", "i8g64"),
    ],
)
@pytest.mark.parametrize("remote_hash", ["compatible", "wrong"])
def test_either_quantized_peer_requires_explicit_format_match(
    local_format, remote_format, remote_hash, monkeypatch
):
    encoded = msgspec.msgpack.encode(payload(remote_format, remote_hash=remote_hash))
    with pytest.raises(RuntimeError, match="main KV format mismatch"):
        fetch(local_format, encoded, monkeypatch)


@pytest.mark.parametrize("format_name", ["i8g64", "i4g32"])
def test_quantized_hash_check_precedes_agent_decoder_with_legacy_toggle_off(
    format_name, monkeypatch
):
    remote = NixlHandshakePayload(
        compatibility_hash="wrong",
        agent_metadata_bytes=b"not-msgpack",
        main_kv_format=format_name,
    )
    with pytest.raises(RuntimeError, match="compatibility hash mismatch"):
        fetch(format_name, msgspec.msgpack.encode(remote), monkeypatch)


@pytest.mark.parametrize("format_name", ["none", "i8g64", "i4g32"])
def test_matching_format_and_hash_decode_the_explicit_agent_tag(
    format_name, monkeypatch
):
    metadata = fetch(
        format_name, msgspec.msgpack.encode(payload(format_name)), monkeypatch
    )
    assert metadata.main_kv_format == format_name


@pytest.mark.parametrize(
    "local_format,inner_format",
    [("none", "i8g64"), ("i8g64", "none"), ("i4g32", "i8g64")],
)
def test_envelope_and_agent_tags_must_agree(local_format, inner_format, monkeypatch):
    encoded = msgspec.msgpack.encode(payload(local_format, inner_format=inner_format))
    with pytest.raises(RuntimeError, match="format tag disagrees with agent metadata"):
        fetch(local_format, encoded, monkeypatch)


def test_unknown_remote_format_is_rejected_with_legacy_toggle_off(monkeypatch):
    with pytest.raises(RuntimeError, match="Unsupported remote NIXL main KV format"):
        fetch("none", msgspec.msgpack.encode(payload("new-format")), monkeypatch)


@pytest.mark.parametrize(
    "local_layout,remote_layout", [("legacy", "split"), ("split", "legacy")]
)
@pytest.mark.parametrize("enforce", [False, True])
def test_split_vs_legacy_indexer_is_rejected_when_main_kv_is_none(
    local_layout, remote_layout, enforce, monkeypatch
):
    monkeypatch.setenv("VLLM_ILU_DS41_INDEXER_KV_LAYOUT", local_layout)
    wire = payload("none")
    wire.indexer_kv_layout = remote_layout
    with pytest.raises(RuntimeError, match="indexer KV layout mismatch"):
        fetch(
            "none",
            msgspec.msgpack.encode(wire),
            monkeypatch,
            enforce=enforce,
        )


@pytest.mark.parametrize("enforce", [False, True])
@pytest.mark.parametrize("remote_hash", ["compatible", "wrong"])
def test_legacy_none_to_none_preserves_hash_toggle(enforce, remote_hash, monkeypatch):
    legacy_agent = asdict(agent("none"))
    legacy_agent.pop("main_kv_format")
    legacy_payload = {
        "compatibility_hash": remote_hash,
        "agent_metadata_bytes": msgspec.msgpack.encode(legacy_agent),
    }
    encoded = msgspec.msgpack.encode(legacy_payload)
    if enforce and remote_hash != "compatible":
        with pytest.raises(RuntimeError, match="compatibility hash mismatch"):
            fetch("none", encoded, monkeypatch, enforce=enforce)
    else:
        assert (
            fetch("none", encoded, monkeypatch, enforce=enforce).main_kv_format
            == "none"
        )


@pytest.mark.parametrize("older_version", [17, 18])
def test_receive_drain_handshake_rejects_older_peers_in_both_directions(
    monkeypatch, older_version
):
    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "none")
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            model="test",
            dtype=torch.bfloat16,
            get_total_num_kv_heads=lambda: 1,
            get_head_size=lambda: 8,
            get_total_num_hidden_layers=lambda: 2,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
    )
    current_hash = metadata.compute_nixl_compatibility_hash(config)
    monkeypatch.setattr(metadata, "NIXL_CONNECTOR_VERSION", older_version)
    old_hash = metadata.compute_nixl_compatibility_hash(config)

    current = msgspec.msgpack.encode(payload("none", remote_hash=current_hash))
    assert (
        fetch(
            "none", current, monkeypatch, enforce=True, local_hash=current_hash
        ).main_kv_format
        == "none"
    )
    old = msgspec.msgpack.encode(payload("none", remote_hash=old_hash))
    with pytest.raises(RuntimeError, match="compatibility hash mismatch"):
        fetch("none", old, monkeypatch, enforce=True, local_hash=current_hash)
    with pytest.raises(RuntimeError, match="compatibility hash mismatch"):
        fetch("none", current, monkeypatch, enforce=True, local_hash=old_hash)


@pytest.mark.parametrize("format_name", ["none", "i8g64", "i4g32"])
def test_public_registration_publishes_both_tags_on_empty_pp_rank(
    format_name, monkeypatch
):
    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", format_name)
    worker = NixlConnectorWorker.__new__(NixlConnectorWorker)
    module = __import__(NixlConnectorWorker.__module__, fromlist=["NixlTpKVTopology"])
    monkeypatch.setattr(module, "host_kv_enabled", lambda: False)
    monkeypatch.setattr(module, "may_override_kv_cache", lambda caches: caches)
    monkeypatch.setattr(module, "NixlTpKVTopology", lambda **kwargs: None)
    monkeypatch.setattr(
        module, "compute_nixl_compatibility_hash", lambda config: "compatible"
    )
    metadata = agent(format_name)
    for name, value in asdict(metadata).items():
        setattr(worker, name, value)
    worker._has_mamba = False
    worker._layer_specs = {}
    worker.use_mla = True
    worker.tp_world_size = 1
    worker.model_config = SimpleNamespace(get_total_num_kv_heads=lambda: 1)
    worker.vllm_config = SimpleNamespace()
    worker.attn_backend = None
    worker.backend_name = metadata.attn_backend_name
    worker._mamba_ssm_size = (0, 0)
    worker._logical_num_blocks = 3
    worker._skipped_layers = set()
    worker.nixl_wrapper = SimpleNamespace(get_agent_metadata=lambda: b"native-agent")
    received = []

    def register(caches, scales):
        received.append((caches, scales))
        return [], []

    worker._register_kv_views = register
    caches = {"swa": torch.empty(0, dtype=torch.bfloat16)}
    scale_views = {"main": torch.empty(0, dtype=torch.float16)}
    worker.register_kv_caches(caches, scale_views)
    assert received == [(caches, scale_views)]
    wire = worker.xfer_handshake_metadata
    inner = msgspec.msgpack.decode(wire.agent_metadata_bytes, type=NixlAgentMetadata)
    assert wire.main_kv_format == inner.main_kv_format == format_name
    assert inner.layer_mamba_cache_modes == {}
