# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the unified V2 ``PPHandler`` patch and token P2P helper."""

from __future__ import annotations

import contextlib
import inspect
import os
import sys
from collections import deque
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from vllm_iluvatar.ilu_patch import general_patch as p
from vllm_iluvatar.ilu_patch.general_patches.distributed import (
    patch_pp_utils as wiring,
)
from vllm_iluvatar.v1.worker.gpu import pp_utils as pp_impl

_RECEIVE_BASELINE_SHA = (
    "e96d78229c4ca0e9bebd74b73570286702c66bef55432a94cec538406a40ed6a"
)
_BROADCAST_BASELINE_SHA = (
    "d8d5e43cd6d22eea6a629537e0780d22af537b6caadecb8cb85ce404e27448cd"
)
_BROADCAST_DRAFTS_BASELINE_SHA = (
    "e2cb75dabc5f87212ab1147549c8906e510354804245538dc0152ea45f93cda1"
)
_CE_P2P_ENV_KEYS = ("IXCCL_PRIM_P2P_LEVEL", "NCCL_PRIM_P2P_LEVEL")


@pytest.fixture(autouse=True)
def _restore_ce_p2p_env():
    """Save and restore PRIM_P2P_LEVEL env vars even when initially unset."""
    saved = {key: os.environ.get(key) for key in _CE_P2P_ENV_KEYS}
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextlib.contextmanager
def _patched(target: object, **attrs: Any):
    """Swap attributes on ``target`` for the duration of the block."""
    missing = object()
    saved = {name: getattr(target, name, missing) for name in attrs}
    for name, value in attrs.items():
        setattr(target, name, value)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is missing:
                delattr(target, name)
            else:
                setattr(target, name, value)


@contextlib.contextmanager
def _fake_ixfd():
    """Install a stub ixformer.distributed that records send/recv calls."""
    calls: list[tuple[str, object, int, object]] = []
    mod = ModuleType("ixformer.distributed")
    mod.send = lambda t, dst, group: calls.append(("send", t, dst, group))
    mod.recv = lambda t, src, group: calls.append(("recv", t, src, group))
    # ``import ixformer.distributed as ixfd`` resolves through the package
    # attribute first, so the package has to be stubbed too when the real
    # ixformer is installed.
    pkg = ModuleType("ixformer")
    pkg.distributed = mod
    saved = {k: sys.modules.get(k) for k in ("ixformer", "ixformer.distributed")}
    sys.modules["ixformer"] = pkg
    sys.modules["ixformer.distributed"] = mod
    try:
        yield calls
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_baselines_match_declared_community_source():
    assert p.source_sha(wiring.RECEIVE_BASELINE) == _RECEIVE_BASELINE_SHA
    assert p.source_sha(wiring.BROADCAST_BASELINE) == _BROADCAST_BASELINE_SHA
    assert (
        p.source_sha(wiring.BROADCAST_DRAFTS_BASELINE) == _BROADCAST_DRAFTS_BASELINE_SHA
    )
    assert p.source_sha(wiring.BROADCAST_BASELINE) == wiring.PPHANDLER_BROADCAST_SHA
    assert (
        p.source_sha(wiring.BROADCAST_DRAFTS_BASELINE)
        == wiring.PPHANDLER_BROADCAST_DRAFTS_SHA
    )


def test_last_rank_sends_to_every_other_pp_rank():
    handler = SimpleNamespace(
        _ilu_token_p2p=("group", [3, 7, 11, 15]), is_last_rank=True, last_rank=15
    )
    tensor = object()
    with _fake_ixfd() as calls:
        pp_impl.ilu_token_broadcast(handler, tensor)
    assert calls == [
        ("send", tensor, 3, "group"),
        ("send", tensor, 7, "group"),
        ("send", tensor, 11, "group"),
    ]


def test_non_last_rank_receives_from_the_last_rank():
    handler = SimpleNamespace(
        _ilu_token_p2p=("group", [3, 7, 11, 15]), is_last_rank=False, last_rank=15
    )
    tensor = object()
    with _fake_ixfd() as calls:
        pp_impl.ilu_token_broadcast(handler, tensor)
    assert calls == [("recv", tensor, 15, "group")]


def test_falls_back_to_the_community_collective_without_an_ixfd_group():
    handler = SimpleNamespace(
        _ilu_token_p2p=None,
        is_last_rank=False,
        last_rank=15,
        broadcast_group="pp_broadcast",
    )
    seen: list[tuple[object, int, str]] = []
    dist = SimpleNamespace(broadcast=lambda t, src, group: seen.append((t, src, group)))
    tensor = object()
    with _patched(pp_impl.torch, distributed=dist):
        pp_impl.ilu_token_broadcast(handler, tensor)
    assert seen == [(tensor, 15, "pp_broadcast")]


def test_init_disables_transport_without_mutating_ce_p2p_env(monkeypatch):
    monkeypatch.delenv("IXCCL_PRIM_P2P_LEVEL", raising=False)
    monkeypatch.delenv("NCCL_PRIM_P2P_LEVEL", raising=False)
    handler = SimpleNamespace()
    communicator = SimpleNamespace(ixfd_group=None, ranks=[0, 1])
    with _patched(
        pp_impl, get_pp_group=lambda: SimpleNamespace(device_communicator=communicator)
    ):
        pp_impl._init_token_p2p(handler)
    assert handler._ilu_token_p2p is None
    assert "IXCCL_PRIM_P2P_LEVEL" not in os.environ


def test_init_records_ixfd_group_and_scopes_ce_p2p_env_to_ivcore11(monkeypatch):
    from vllm_iluvatar.ilu_util import arch

    communicator = SimpleNamespace(ixfd_group="g", ranks=[0, 4, 8, 12])

    # On ivcore30 explicit opt-in, _init_token_p2p binds the ixfd comm without
    # mutating IXCCL_PRIM_P2P_LEVEL (R3/R8 isolation).
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore30")
    monkeypatch.delenv("IXCCL_PRIM_P2P_LEVEL", raising=False)
    monkeypatch.delenv("NCCL_PRIM_P2P_LEVEL", raising=False)
    handler_cq = SimpleNamespace()
    with _patched(
        pp_impl, get_pp_group=lambda: SimpleNamespace(device_communicator=communicator)
    ):
        pp_impl._init_token_p2p(handler_cq)
    assert handler_cq._ilu_token_p2p == ("g", [0, 4, 8, 12])
    assert "IXCCL_PRIM_P2P_LEVEL" not in os.environ

    # On ivcore11, _init_token_p2p enables CE-P2P unless explicitly overridden.
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    handler_mr = SimpleNamespace()
    with _patched(
        pp_impl, get_pp_group=lambda: SimpleNamespace(device_communicator=communicator)
    ):
        pp_impl._init_token_p2p(handler_mr)
    assert handler_mr._ilu_token_p2p == ("g", [0, 4, 8, 12])
    assert os.environ.get("IXCCL_PRIM_P2P_LEVEL") == "1"


def test_ensure_ce_p2p_env_defaults_and_honors_explicit_overrides(monkeypatch):
    monkeypatch.delenv("IXCCL_PRIM_P2P_LEVEL", raising=False)
    monkeypatch.delenv("NCCL_PRIM_P2P_LEVEL", raising=False)
    pp_impl.ensure_ce_p2p_env()
    assert os.environ.get("IXCCL_PRIM_P2P_LEVEL") == "1"

    monkeypatch.setenv("IXCCL_PRIM_P2P_LEVEL", "0")
    pp_impl.ensure_ce_p2p_env()
    assert os.environ.get("IXCCL_PRIM_P2P_LEVEL") == "0"

    monkeypatch.setenv("IXCCL_PRIM_P2P_LEVEL", "   ")
    monkeypatch.delenv("NCCL_PRIM_P2P_LEVEL", raising=False)
    pp_impl.ensure_ce_p2p_env()
    assert os.environ.get("IXCCL_PRIM_P2P_LEVEL") == "1"

    monkeypatch.delenv("IXCCL_PRIM_P2P_LEVEL", raising=False)
    monkeypatch.setenv("NCCL_PRIM_P2P_LEVEL", "0")
    pp_impl.ensure_ce_p2p_env()
    assert "IXCCL_PRIM_P2P_LEVEL" not in os.environ
    assert os.environ.get("NCCL_PRIM_P2P_LEVEL") == "0"


def test_apply_noop_when_both_policies_disabled(monkeypatch):
    from vllm.v1.worker.gpu.pp_utils import PPHandler

    methods = (
        "__init__",
        "receive",
        "get_prev_sampled_outputs",
        "broadcast",
        "broadcast_drafts",
    )
    saved = {name: getattr(PPHandler, name) for name in methods}
    orig = {name: inspect.unwrap(fn) for name, fn in saved.items()}
    try:
        for name, fn in orig.items():
            setattr(PPHandler, name, fn)
        monkeypatch.setenv("VLLM_ILU_ENABLE_V2_PP_TOKEN_P2P", "0")
        monkeypatch.setenv("VLLM_ILU_PP_DECODE_MICROBATCH", "1")
        monkeypatch.delenv("IXCCL_PRIM_P2P_LEVEL", raising=False)
        monkeypatch.delenv("NCCL_PRIM_P2P_LEVEL", raising=False)
        wiring._apply()
        for name in methods:
            assert getattr(PPHandler, name) is orig[name]
        assert "IXCCL_PRIM_P2P_LEVEL" not in os.environ
    finally:
        for name, fn in saved.items():
            setattr(PPHandler, name, fn)


def test_apply_does_not_mutate_ce_p2p_env_until_pphandler_init(monkeypatch):
    """Non-PP (PP=1) and V1-runner processes never instantiate PPHandler."""
    from vllm.v1.worker.gpu.pp_utils import PPHandler

    methods = (
        "__init__",
        "receive",
        "get_prev_sampled_outputs",
        "broadcast",
        "broadcast_drafts",
    )
    saved = {name: getattr(PPHandler, name) for name in methods}
    orig = {name: inspect.unwrap(fn) for name, fn in saved.items()}
    try:
        for name, fn in orig.items():
            setattr(PPHandler, name, fn)
        monkeypatch.setenv("VLLM_ILU_ENABLE_V2_PP_TOKEN_P2P", "1")
        monkeypatch.setenv("VLLM_ILU_PP_DECODE_MICROBATCH", "1")
        monkeypatch.delenv("IXCCL_PRIM_P2P_LEVEL", raising=False)
        monkeypatch.delenv("NCCL_PRIM_P2P_LEVEL", raising=False)

        wiring._apply()

        assert "IXCCL_PRIM_P2P_LEVEL" not in os.environ
        assert PPHandler.receive is not orig["receive"]
        assert PPHandler.get_prev_sampled_outputs is orig["get_prev_sampled_outputs"]

        # Re-applying must be a strict no-op (object identity preserved).
        before_reapply = {name: getattr(PPHandler, name) for name in methods}
        wiring._apply()
        for name in methods:
            assert getattr(PPHandler, name) is before_reapply[name]
    finally:
        for name, fn in saved.items():
            setattr(PPHandler, name, fn)


def test_unified_pphandler_composes_token_p2p_and_single_microbatch(monkeypatch):
    import numpy as np
    from vllm.v1.worker.gpu import pp_utils as community_pp_utils
    from vllm.v1.worker.gpu.pp_utils import PPHandler

    method_names = (
        "__init__",
        "receive",
        "get_prev_sampled_outputs",
        "broadcast",
        "broadcast_drafts",
    )
    saved = {name: getattr(PPHandler, name) for name in method_names}
    orig = {name: inspect.unwrap(fn) for name, fn in saved.items()}

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name
            self.waited_streams: list[str] = []

        def wait_stream(self, other: _FakeStream) -> None:
            self.waited_streams.append(other.name)

        def record_event(self) -> str:
            return f"ev:{self.name}"

    class _FakeTensor:
        def __init__(self, label: str):
            self.label = label
            self.dtype = pp_impl.torch.int64
            self.shape = (1, 1)

        def contiguous(self) -> _FakeTensor:
            return self

        def record_stream(self, _stream: object) -> None:
            pass

        def unbind(self, dim: int = 0) -> tuple[_FakeTensor, _FakeTensor]:
            return _FakeTensor("num_s"), _FakeTensor("num_r")

        def __getitem__(self, _idx: object) -> _FakeTensor:
            return self

    class _FakeMask:
        def all(self) -> bool:
            return True

    fake_pp = SimpleNamespace(
        world_size=8,
        is_last_rank=False,
        last_rank=15,
        ranks=[1, 3, 5, 7, 9, 11, 13, 15],
        make_sibling_device_group=lambda **_kw: "bg",
        device_communicator=SimpleNamespace(
            ixfd_group="pp_ixfd", ranks=[1, 3, 5, 7, 9, 11, 13, 15]
        ),
    )

    try:
        for name, fn in orig.items():
            setattr(PPHandler, name, fn)

        monkeypatch.setenv("VLLM_ILU_ENABLE_V2_PP_TOKEN_P2P", "1")
        monkeypatch.setenv("VLLM_ILU_PP_DECODE_MICROBATCH", "0")
        monkeypatch.delenv("IXCCL_PRIM_P2P_LEVEL", raising=False)
        monkeypatch.delenv("NCCL_PRIM_P2P_LEVEL", raising=False)

        wiring._apply()

        # Env is still untouched before PPHandler.__init__ runs.
        assert "IXCCL_PRIM_P2P_LEVEL" not in os.environ

        # Idempotent re-apply.
        before_reapply = {name: getattr(PPHandler, name) for name in method_names}
        wiring._apply()
        for name in method_names:
            assert getattr(PPHandler, name) is before_reapply[name]
            assert inspect.unwrap(getattr(PPHandler, name)) is orig[name]
        assert (
            PPHandler.get_prev_sampled_outputs is not orig["get_prev_sampled_outputs"]
        )

        # __init__ initializes both _ilu_token_p2p (with CE-P2P env on ivcore11)
        # and ring_depth=1.
        from vllm_iluvatar.ilu_util import arch

        monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
        with (
            _patched(community_pp_utils, get_pp_group=lambda: fake_pp),
            _patched(pp_impl, get_pp_group=lambda: fake_pp),
            _patched(
                community_pp_utils.torch.cuda,
                current_stream=lambda _d=None: _FakeStream("main"),
            ),
            _patched(
                community_pp_utils.torch.cuda,
                Stream=lambda _d=None: _FakeStream("bcast"),
            ),
        ):
            inst = PPHandler(max_num_reqs=8, num_speculative_steps=0, device="cpu")
            assert inst._ilu_token_p2p == ("pp_ixfd", [1, 3, 5, 7, 9, 11, 13, 15])
            assert inst.queue == deque([None])
            assert os.environ.get("IXCCL_PRIM_P2P_LEVEL") == "1"

        main_s = _FakeStream("main")
        bcast_s = _FakeStream("bcast")
        handler = SimpleNamespace(
            is_last_rank=True,
            last_rank=15,
            max_sample_len=1,
            num_speculative_steps=0,
            main_stream=main_s,
            broadcast_stream=bcast_s,
            _ilu_token_p2p=("pp_ixfd", [1, 3, 15]),
        )
        batch = SimpleNamespace(
            idx_mapping=_FakeTensor("idx"),
            idx_mapping_np=np.array([0], dtype=np.int32),
            num_reqs=1,
        )
        tok = _FakeTensor("tok")
        num_s = _FakeTensor("num_s")
        num_r = _FakeTensor("num_r")
        draft = _FakeTensor("draft")

        with (
            _fake_ixfd() as calls,
            _patched(
                community_pp_utils,
                compute_need_sampled_mask=lambda _b: _FakeMask(),
            ),
            _patched(
                pp_impl.torch.cuda,
                stream=lambda _s: contextlib.nullcontext(),
            ),
            _patched(
                pp_impl.torch.nn.functional,
                pad=lambda t, _pad: t,
            ),
            _patched(
                pp_impl.torch,
                stack=lambda tensors, dim=0: _FakeTensor("combined"),
                empty=lambda *shape, **_kw: _FakeTensor(f"empty{shape}"),
            ),
        ):
            # Non-spec broadcast uses ixfd send and waits immediately on main_stream.
            PPHandler.broadcast(handler, tok, num_s, num_r, batch)
            assert [c[0] for c in calls] == ["send", "send", "send", "send"]
            assert main_s.waited_streams == ["bcast"]

            # Spec decode: broadcast defers wait_stream to broadcast_drafts.
            calls.clear()
            main_s.waited_streams.clear()
            handler.num_speculative_steps = 3
            PPHandler.broadcast(handler, tok, num_s, num_r, batch)
            assert [c[0] for c in calls] == ["send", "send", "send", "send"]
            assert main_s.waited_streams == []

            calls.clear()
            PPHandler.broadcast_drafts(handler, draft, batch)
            assert [c[0] for c in calls] == ["send", "send"]
            assert main_s.waited_streams == ["bcast"]

            # Receive path (with speculative draft tokens).
            calls.clear()
            recv_h = SimpleNamespace(
                is_last_rank=False,
                last_rank=15,
                max_sample_len=1,
                num_speculative_steps=3,
                device="cpu",
                req_idx_gen_np=np.zeros(4, dtype=np.int32),
                main_stream=_FakeStream("main"),
                broadcast_stream=_FakeStream("bcast"),
                queue=deque([None]),
                _ilu_token_p2p=("pp_ixfd", [1, 3, 15]),
            )
            assert PPHandler.receive(recv_h, batch) is True
            assert [c[0] for c in calls] == ["recv", "recv", "recv"]
            assert recv_h.queue[-1] is not None
    finally:
        for name, fn in saved.items():
            setattr(PPHandler, name, fn)
