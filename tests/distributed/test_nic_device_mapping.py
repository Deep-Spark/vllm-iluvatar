# SPDX-License-Identifier: Apache-2.0
"""Unit tests for per-GPU RDMA NIC device mapping in NIXL push and Mooncake."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
    worker as mc_worker_mod,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.config import (
    IluMooncakeStoreConfig,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.device_mapping import (
    parse_device_mapping,
    resolve_rank_mooncake_devices,
    resolve_rank_nixl_devices,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    progress,
)

NIXL_ENV = "VLLM_ILU_NIXL_DEVICE_MAPPING"
MOONCAKE_ENV = "VLLM_ILU_MOONCAKE_DEVICE_MAPPING"


@dataclass
class _FakeAgentConfig:
    backends: list[str] = field(default_factory=lambda: ["UCX"])
    num_threads: int = 4
    enable_listen: bool = False
    enable_pthread: bool = True


class _FakeAgent:
    def __init__(
        self,
        agent_name: str,
        config: _FakeAgentConfig,
        *,
        plugins: list[str] | None = None,
        plugin_params: dict[str, str] | None = None,
        fail_on_create: bool = False,
    ):
        self.agent_name = agent_name
        self.config = config
        self._plugins = ["UCX", "POSIX"] if plugins is None else plugins
        self._plugin_params = (
            {"notification_event_fd": "-1"} if plugin_params is None else plugin_params
        )
        self._fail_on_create = fail_on_create
        self.created_backends: list[tuple[str, dict[str, str]]] = []

    def get_plugin_list(self) -> list[str]:
        return list(self._plugins)

    def get_plugin_params(self, name: str) -> dict[str, str]:
        return self._plugin_params if name == "UCX" else {}

    def create_backend(self, name: str, options: dict[str, str]) -> None:
        if self._fail_on_create:
            raise RuntimeError("boom")
        self.created_backends.append((name, dict(options)))


class _FakeWake:
    def __init__(self) -> None:
        self.opened = False
        self.closed = False

    def open(self) -> dict[str, str]:
        self.opened = True
        return {"notification_event_fd": "11", "notification_epoll_fd": "12"}

    def close(self) -> None:
        self.closed = True


def test_parse_device_mapping_single_multi_and_port_stripping():
    parsed = parse_device_mapping(
        "0:bnxt_1; 1:bnxt_1:1 ; 4:bnxt_2, bnxt_3:1;",
        env_name=NIXL_ENV,
    )
    assert parsed == {
        0: ["bnxt_1"],
        1: ["bnxt_1"],
        4: ["bnxt_2", "bnxt_3"],
    }


@pytest.mark.parametrize(
    "bad_value",
    [
        "0",
        "abc:bnxt_1",
        "-1:bnxt_1",
        "0:",
        "0:bnxt_1:",
        "0:bnxt_1:2",
        "0::1",
        "0:bnxt_1 :1",
        "0:bnxt_1: 1",
        "0:bnxt 1",
        "0:bnxt_1;0:bnxt_2",
        "0:bnxt_1;0:bnxt_1",
        ";",
        ";;;",
        " ; ; ",
    ],
)
def test_parse_device_mapping_rejects_malformed_and_duplicate_entries(bad_value: str):
    with pytest.raises(ValueError):
        parse_device_mapping(bad_value, env_name=NIXL_ENV)


def test_resolve_rank_nixl_devices_unset_returns_none(monkeypatch):
    monkeypatch.delenv(NIXL_ENV, raising=False)
    assert resolve_rank_nixl_devices(device_index=0) is None

    monkeypatch.setenv(NIXL_ENV, "   ")
    assert resolve_rank_nixl_devices(device_index=0) is None


def test_resolve_rank_nixl_devices_maps_current_gpu_and_fails_on_missing(monkeypatch):
    monkeypatch.setenv(NIXL_ENV, "0:bnxt_1;1:bnxt_1;4:bnxt_2, bnxt_3:1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 4)
    # NIXL's UCX plugin splits device_list with absl::StrSplit(..., ", ")
    assert resolve_rank_nixl_devices() == "bnxt_2, bnxt_3"

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 7)
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        resolve_rank_nixl_devices()


def test_device_mapping_envs_registered_and_pass_validate_environ(monkeypatch):
    import vllm.envs as community_envs
    from vllm.platforms.interface import Platform

    import vllm_iluvatar.envs as ilu_envs

    monkeypatch.setattr(
        community_envs,
        "environment_variables",
        dict(community_envs.environment_variables),
    )
    community_envs.disable_envs_cache()
    monkeypatch.setattr(ilu_envs, "_applied", False)
    ilu_envs.apply()

    for name in (NIXL_ENV, MOONCAKE_ENV):
        assert name in community_envs.environment_variables
        monkeypatch.setenv(name, "0:bnxt_1")

    assert "VLLM_NIXL_DEVICE_MAPPING" not in community_envs.environment_variables
    assert "VLLM_MOONCAKE_DEVICE_MAPPING" not in community_envs.environment_variables

    Platform.validate_environ(hard_fail=True)
    assert getattr(community_envs, NIXL_ENV) == "0:bnxt_1"
    assert getattr(community_envs, MOONCAKE_ENV) == "0:bnxt_1"


def test_resolve_rank_helpers_consistent_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # Valid syntax in non-CUDA process -> both gracefully return None
    monkeypatch.setenv(NIXL_ENV, "0:bnxt_1")
    monkeypatch.setenv(MOONCAKE_ENV, "0:bnxt_2")
    assert resolve_rank_nixl_devices() is None
    assert resolve_rank_mooncake_devices() is None

    # Malformed syntax in non-CUDA process -> both fail-fast with ValueError
    monkeypatch.setenv(NIXL_ENV, "0:bnxt_1:2")
    monkeypatch.setenv(MOONCAKE_ENV, "0:bnxt_2 :1")
    with pytest.raises(ValueError):
        resolve_rank_nixl_devices()
    with pytest.raises(ValueError):
        resolve_rank_mooncake_devices()


def test_resolve_rank_mooncake_devices_explicit_only_no_nixl_fallback(monkeypatch):
    monkeypatch.delenv(NIXL_ENV, raising=False)
    monkeypatch.delenv(MOONCAKE_ENV, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)

    # Unset -> compatible None
    assert resolve_rank_mooncake_devices() is None

    # Setting VLLM_ILU_NIXL_DEVICE_MAPPING alone must NOT affect Mooncake
    monkeypatch.setenv(NIXL_ENV, "2:bnxt_1")
    assert resolve_rank_mooncake_devices() is None

    # Explicit VLLM_ILU_MOONCAKE_DEVICE_MAPPING applies independently
    monkeypatch.setenv(MOONCAKE_ENV, "2:bnxt_2,bnxt_3")
    assert resolve_rank_mooncake_devices() == "bnxt_2,bnxt_3"

    # Empty VLLM_ILU_MOONCAKE_DEVICE_MAPPING disables binding
    monkeypatch.setenv(MOONCAKE_ENV, "")
    assert resolve_rank_mooncake_devices() is None


def test_scoped_agent_compat_when_mapping_unset(monkeypatch):
    monkeypatch.delenv(NIXL_ENV, raising=False)

    def fake_factory(agent_name, config):
        return _FakeAgent(agent_name, config)

    wrapped = progress._scoped_agent(fake_factory)

    token = progress._background_progress.set(True)
    wake_token = progress._writer_wake.set(None)
    try:
        cfg = _FakeAgentConfig(backends=["UCX"], num_threads=4)
        agent = wrapped("agent-compat", cfg)
    finally:
        progress._writer_wake.reset(wake_token)
        progress._background_progress.reset(token)

    assert agent.config.backends == ["UCX"]
    assert agent.created_backends == []


def test_scoped_agent_injects_device_list_with_and_without_wake(monkeypatch):
    monkeypatch.setenv(NIXL_ENV, "0:bnxt_1;4:bnxt_2,bnxt_3:1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 4)

    def fake_factory(agent_name, config):
        return _FakeAgent(agent_name, config)

    wrapped = progress._scoped_agent(fake_factory)

    # Case 1: With wake (standard IluNixlPushConnector path) + multi-NIC ", " separator
    wake = _FakeWake()
    token = progress._background_progress.set(True)
    wake_token = progress._writer_wake.set(wake)
    try:
        cfg = _FakeAgentConfig(backends=["UCX"], num_threads=4)
        agent = wrapped("agent-wake", cfg)
    finally:
        progress._writer_wake.reset(wake_token)
        progress._background_progress.reset(token)

    assert agent.config.backends == []
    assert wake.opened and not wake.closed
    assert agent.created_backends == [
        (
            "UCX",
            {
                "num_threads": "4",
                "device_list": "bnxt_2, bnxt_3",
                "notification_event_fd": "11",
                "notification_epoll_fd": "12",
            },
        )
    ]

    # Case 2: Multi-backend -> non-UCX backend stays in deferred_config.backends
    token = progress._background_progress.set(True)
    wake_token = progress._writer_wake.set(None)
    try:
        cfg = _FakeAgentConfig(backends=["UCX", "POSIX"], num_threads=2)
        agent2 = wrapped("agent-multi", cfg)
    finally:
        progress._writer_wake.reset(wake_token)
        progress._background_progress.reset(token)

    assert agent2.config.backends == ["POSIX"]
    assert agent2.created_backends == [
        ("UCX", {"num_threads": "2", "device_list": "bnxt_2, bnxt_3"}),
    ]

    # Case 3: Outside ucx_progress scope -> passthrough untouched
    cfg3 = _FakeAgentConfig(backends=["UCX"], num_threads=4)
    agent3 = wrapped("agent-outside", cfg3)
    assert agent3.config.backends == ["UCX"]
    assert agent3.created_backends == []


def test_scoped_agent_preserves_non_ucx_backends_when_ucx_unavailable(monkeypatch):
    monkeypatch.setenv(NIXL_ENV, "0:bnxt_1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def no_ucx_factory(agent_name, config):
        return _FakeAgent(agent_name, config, plugins=["POSIX"])

    wrapped = progress._scoped_agent(no_ucx_factory)
    token = progress._background_progress.set(True)
    wake_token = progress._writer_wake.set(None)
    try:
        agent = wrapped(
            "agent-no-ucx", _FakeAgentConfig(backends=["UCX", "POSIX"], num_threads=2)
        )
    finally:
        progress._writer_wake.reset(wake_token)
        progress._background_progress.reset(token)

    assert agent.config.backends == ["POSIX"]
    assert agent.created_backends == []


def test_scoped_agent_enable_listen_keeps_device_list_without_wake(monkeypatch):
    monkeypatch.setenv(NIXL_ENV, "0:bnxt_1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    wrapped = progress._scoped_agent(lambda name, cfg: _FakeAgent(name, cfg))
    wake = _FakeWake()
    token = progress._background_progress.set(True)
    wake_token = progress._writer_wake.set(wake)
    try:
        agent = wrapped(
            "agent-listen",
            _FakeAgentConfig(backends=["UCX"], num_threads=2, enable_listen=True),
        )
    finally:
        progress._writer_wake.reset(wake_token)
        progress._background_progress.reset(token)

    assert not wake.opened
    assert agent.config.backends == []
    assert agent.config.enable_listen is True
    assert agent.created_backends == [
        ("UCX", {"num_threads": "2", "device_list": "bnxt_1"})
    ]


def test_scoped_agent_non_ucx_only_passthrough_without_parsing(monkeypatch):
    # Even malformed VLLM_NIXL_DEVICE_MAPPING must not be parsed when UCX is absent
    monkeypatch.setenv(NIXL_ENV, "malformed_entry")
    wrapped = progress._scoped_agent(lambda name, cfg: _FakeAgent(name, cfg))
    token = progress._background_progress.set(True)
    wake_token = progress._writer_wake.set(None)
    try:
        agent = wrapped(
            "agent-posix-only", _FakeAgentConfig(backends=["POSIX"], num_threads=2)
        )
    finally:
        progress._writer_wake.reset(wake_token)
        progress._background_progress.reset(token)

    assert agent.config.backends == ["POSIX"]
    assert agent.created_backends == []


def test_ucx_progress_explicit_mode_num_threads_zero_injects_device_list(monkeypatch):
    monkeypatch.setenv(NIXL_ENV, "0:bnxt_1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def fake_agent_config(
        *,
        backends=None,
        num_threads=4,
        enable_prog_thread=True,
        enable_listen=False,
        capture_telemetry=False,
    ):
        return _FakeAgentConfig(
            backends=["UCX"] if backends is None else list(backends),
            num_threads=num_threads,
            enable_listen=enable_listen,
            enable_pthread=enable_prog_thread,
        )

    monkeypatch.setattr(progress, "_installed", False)
    monkeypatch.setattr(progress.base_worker, "nixl_agent_config", fake_agent_config)
    monkeypatch.setattr(
        progress.base_worker,
        "NixlWrapper",
        lambda name, cfg: _FakeAgent(name, cfg),
    )

    kv_cfg = SimpleNamespace(
        get_from_extra_config=lambda k, d=None: {
            "enable_prog_thread": False,
            "num_threads": 0,
            "backends": ["UCX"],
        }.get(k, d)
    )
    wake = _FakeWake()
    with progress.ucx_progress(kv_cfg, wake) as explicit:
        assert explicit is True
        cfg = progress.base_worker.nixl_agent_config(
            num_threads=4, capture_telemetry=True
        )
        agent = progress.base_worker.NixlWrapper("agent-explicit", cfg)

    assert wake.opened and not wake.closed
    assert agent.config.backends == []
    assert agent.created_backends == [
        (
            "UCX",
            {
                "device_list": "bnxt_1",
                "notification_event_fd": "11",
                "notification_epoll_fd": "12",
            },
        )
    ]
    assert "num_threads" not in agent.created_backends[0][1]


def test_scoped_agent_closes_wake_on_backend_error(monkeypatch):
    monkeypatch.setenv(NIXL_ENV, "0:bnxt_1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def failing_factory(agent_name, config):
        return _FakeAgent(agent_name, config, fail_on_create=True)

    wrapped = progress._scoped_agent(failing_factory)
    wake = _FakeWake()
    token = progress._background_progress.set(True)
    wake_token = progress._writer_wake.set(wake)
    try:
        with pytest.raises(RuntimeError, match="boom"):
            wrapped("agent-err", _FakeAgentConfig(backends=["UCX"], num_threads=1))
    finally:
        progress._writer_wake.reset(wake_token)
        progress._background_progress.reset(token)

    assert wake.opened and wake.closed


def test_mooncake_worker_init_overrides_rdma_device_name(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    captured: list[str] = []

    def fake_setup(store, cfg, local_hostname, **kwargs):
        captured.append(cfg.device_name)

    monkeypatch.setattr(mc_worker_mod, "setup_ilu_mooncake_store", fake_setup)
    monkeypatch.setattr(mc_worker_mod, "get_ip", lambda: "127.0.0.1")

    def make_worker(device_index: int | None = 5):
        w = object.__new__(mc_worker_mod.IluMooncakeStoreWorker)
        w._capacity_only = False
        w._logical_store_id = None
        w._decode_writer = False
        w.rank = 5
        w.world_size = 8
        w.pp_rank = 5
        w.pp_size = 8
        w.tp_rank = 0
        w.tp_size = 1
        w.pcp_size = 1
        w.dp_rank = 0
        w.device_index = device_index
        return w

    vllm_cfg = SimpleNamespace(kv_transfer_config=SimpleNamespace(engine_id="eng-test"))

    def run_init(worker, cfg):
        worker.store_config = cfg
        worker._init_mooncake_store(
            vllm_config=vllm_cfg,
            extra_config={},
            store_config=cfg,
            active_pp_ranks={5},
            pp_dram_weights={},
            store_factory=lambda: object(),
            replicate_config_factory=lambda: SimpleNamespace(
                replica_num=1, nof_replica_num=0
            ),
        )

    # 1) Setting VLLM_ILU_NIXL_DEVICE_MAPPING alone must NOT override Mooncake
    monkeypatch.delenv(MOONCAKE_ENV, raising=False)
    monkeypatch.delenv("MC_MS_AUTO_DISC", raising=False)
    monkeypatch.setenv(NIXL_ENV, "0:bnxt_1;5:bnxt_2")
    w0 = make_worker(device_index=5)
    run_init(w0, IluMooncakeStoreConfig(protocol="rdma", device_name="bnxt_1,bnxt_2"))
    assert captured[-1] == "bnxt_1,bnxt_2"
    assert w0.store_config.device_name == "bnxt_1,bnxt_2"

    # 2) Explicit VLLM_ILU_MOONCAKE_DEVICE_MAPPING uses worker.device_index and logs override
    monkeypatch.setenv(MOONCAKE_ENV, "0:bnxt_1;5:bnxt_2")
    w1 = make_worker(device_index=5)
    with caplog.at_level(logging.INFO, logger=mc_worker_mod.__name__):
        run_init(
            w1, IluMooncakeStoreConfig(protocol="rdma", device_name="bnxt_1,bnxt_2")
        )
    assert captured[-1] == "bnxt_2"
    assert w1.store_config.device_name == "bnxt_2"
    assert any(
        "Overriding Mooncake RDMA device_name 'bnxt_1,bnxt_2' -> 'bnxt_2'"
        in rec.message
        for rec in caplog.records
    )

    # 3) MC_MS_AUTO_DISC=1 warns that auto-discovery will ignore manual device_name
    caplog.clear()
    monkeypatch.setenv("MC_MS_AUTO_DISC", "1")
    w_auto = make_worker(device_index=5)
    with caplog.at_level(logging.WARNING, logger=mc_worker_mod.__name__):
        run_init(w_auto, IluMooncakeStoreConfig(protocol="rdma", device_name=""))
    assert captured[-1] == "bnxt_2"
    assert any(
        "MC_MS_AUTO_DISC=1" in rec.message and "ignore" in rec.message
        for rec in caplog.records
    )
    monkeypatch.delenv("MC_MS_AUTO_DISC", raising=False)

    # 4) Explicit empty VLLM_ILU_MOONCAKE_DEVICE_MAPPING disables override
    monkeypatch.setenv(MOONCAKE_ENV, "")
    w2 = make_worker(device_index=5)
    run_init(w2, IluMooncakeStoreConfig(protocol="rdma", device_name="bnxt_1,bnxt_2"))
    assert captured[-1] == "bnxt_1,bnxt_2"

    # 5) TCP protocol is never overridden even when VLLM_ILU_MOONCAKE_DEVICE_MAPPING is set
    monkeypatch.setenv(MOONCAKE_ENV, "0:bnxt_1;5:bnxt_2")
    w3 = make_worker(device_index=5)
    run_init(w3, IluMooncakeStoreConfig(protocol="tcp", device_name="eth0"))
    assert captured[-1] == "eth0"
