# SPDX-License-Identifier: Apache-2.0
"""Multi-process Gloo and unit tests for Qwen4Exp TP determinism consensus."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from contextlib import nullcontext, suppress
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch.distributed as dist

from vllm_iluvatar.models.qwen4_exp import model as qwen4_model


def _run_worker_main(payload: dict[str, object]) -> None:
    rank = int(payload["rank"])  # type: ignore[arg-type]
    world_size = int(payload["world_size"])  # type: ignore[arg-type]
    rendezvous_file = str(payload["rendezvous_file"])
    det_ar = bool(payload["det_ar"])
    fp32_gate = bool(payload["fp32_gate"])
    has_det_ar = bool(payload["has_det_ar"])
    result_file = Path(str(payload["result_file"]))

    try:
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{rendezvous_file}",
            rank=rank,
            world_size=world_size,
        )
        comm = (
            SimpleNamespace(deterministic_all_reduce=(lambda _en: nullcontext()))
            if has_det_ar
            else SimpleNamespace()
        )
        tp_group = SimpleNamespace(
            world_size=world_size,
            rank_in_group=rank,
            cpu_group=dist.group.WORLD,
            device_communicator=comm,
        )
        orig_get_tp_group = qwen4_model.get_tp_group
        qwen4_model.get_tp_group = lambda: tp_group
        try:
            qwen4_model._verify_tp_determinism_consensus(
                det_ar=det_ar, fp32_gate=fp32_gate
            )
            with qwen4_model._deterministic_ar_ctx(det_ar):
                pass
            result_file.write_text(json.dumps({"status": "ok", "payload": None}))
        finally:
            qwen4_model.get_tp_group = orig_get_tp_group
    except Exception as exc:
        result_file.write_text(
            json.dumps({"status": "err", "payload": f"{type(exc).__name__}: {exc}"})
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _terminate_and_wait_procs(
    procs: list[tuple[int, subprocess.Popen[str], Path]],
    *,
    terminate_timeout_s: float = 2.0,
) -> None:
    live = [proc for _, proc, _ in procs if proc.poll() is None]
    for proc in live:
        with suppress(ProcessLookupError):
            proc.terminate()
    deadline = time.monotonic() + terminate_timeout_s
    for proc in live:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                proc.kill()
            proc.wait()
    for _, proc, _ in procs:
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()


def _run_two_rank_gloo(
    tmp_path: Path,
    *,
    rank_configs: tuple[tuple[bool, bool, bool], tuple[bool, bool, bool]],
    timeout_s: float = 45.0,
) -> dict[int, tuple[str, object]]:
    rendezvous = str(tmp_path / "gloo_rendezvous")
    env = os.environ.copy()
    # Ensure subprocesses resolve the exact same vllm_iluvatar package as this process.
    import vllm_iluvatar

    pkg_parent = str(Path(vllm_iluvatar.__file__).resolve().parent.parent)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkg_parent}:{existing_pp}" if existing_pp else pkg_parent

    procs: list[tuple[int, subprocess.Popen[str], Path]] = []
    try:
        for rank, (det_ar, fp32_gate, has_det_ar) in enumerate(rank_configs):
            result_file = tmp_path / f"rank_{rank}.json"
            payload = {
                "rank": rank,
                "world_size": 2,
                "rendezvous_file": rendezvous,
                "det_ar": det_ar,
                "fp32_gate": fp32_gate,
                "has_det_ar": has_det_ar,
                "result_file": str(result_file),
            }
            proc = subprocess.Popen(
                [sys.executable, __file__, "--worker", json.dumps(payload)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            procs.append((rank, proc, result_file))

        results: dict[int, tuple[str, object]] = {}
        for rank, proc, result_file in procs:
            try:
                stdout, stderr = proc.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, stderr = proc.communicate()
                pytest.fail(
                    f"Gloo worker rank {rank} hung past {timeout_s}s\n"
                    f"stdout={stdout}\nstderr={stderr}"
                )
            assert proc.returncode == 0, (
                f"Gloo worker rank {rank} exited with {proc.returncode}\n"
                f"stdout={stdout}\nstderr={stderr}"
            )
            data = json.loads(result_file.read_text())
            results[rank] = (str(data["status"]), data["payload"])
        return results
    finally:
        _terminate_and_wait_procs(procs)


class _FakeWorkerProc:
    def __init__(
        self,
        *,
        returncode: int | None = None,
        timeout_on_communicate: bool = False,
        survive_terminate: bool = False,
    ) -> None:
        self.returncode = returncode
        self.timeout_on_communicate = timeout_on_communicate
        self.survive_terminate = survive_terminate
        self.stdout = None
        self.stderr = None
        self.events: list[str] = []

    def poll(self) -> int | None:
        return self.returncode

    def communicate(self, timeout: float | None = None) -> tuple[str, str]:
        self.events.append("communicate")
        if self.timeout_on_communicate and timeout is not None:
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)
        return ("", "")

    def terminate(self) -> None:
        self.events.append("terminate")
        if not self.survive_terminate:
            self.returncode = -15

    def kill(self) -> None:
        self.events.append("kill")
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        self.events.append("wait")
        if self.returncode is None:
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 0.0)
        return self.returncode


def test_run_two_rank_gloo_cleans_all_ranks_on_timeout(tmp_path, monkeypatch) -> None:
    procs = [
        _FakeWorkerProc(timeout_on_communicate=True),
        _FakeWorkerProc(timeout_on_communicate=True, survive_terminate=True),
    ]
    spawned = iter(procs)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: next(spawned))

    with pytest.raises(pytest.fail.Exception, match="rank 0 hung"):
        _run_two_rank_gloo(
            tmp_path,
            rank_configs=((False, False, True), (False, False, True)),
            timeout_s=0.1,
        )

    assert procs[0].returncode == -9
    assert "kill" in procs[0].events
    assert procs[1].events == ["terminate", "wait", "kill", "wait"]
    assert procs[1].returncode == -9


def test_run_two_rank_gloo_cleans_remaining_rank_on_nonzero_exit(
    tmp_path, monkeypatch
) -> None:
    procs = [
        _FakeWorkerProc(returncode=1),
        _FakeWorkerProc(returncode=None),
    ]
    spawned = iter(procs)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: next(spawned))

    with pytest.raises(AssertionError, match="exited with 1"):
        _run_two_rank_gloo(
            tmp_path,
            rank_configs=((False, False, True), (False, False, True)),
        )

    assert procs[1].events == ["terminate", "wait"]
    assert procs[1].returncode == -15


def test_run_two_rank_gloo_cleans_started_rank_on_spawn_failure(
    tmp_path, monkeypatch
) -> None:
    proc0 = _FakeWorkerProc(returncode=None)
    calls = 0

    def _fake_popen(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return proc0
        raise OSError("spawn failed")

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)

    with pytest.raises(OSError, match="spawn failed"):
        _run_two_rank_gloo(
            tmp_path,
            rank_configs=((False, False, True), (False, False, True)),
        )

    assert proc0.events == ["terminate", "wait"]
    assert proc0.returncode == -15


def test_tp1_skips_consensus_collective(monkeypatch) -> None:
    monkeypatch.setattr(
        qwen4_model,
        "get_tp_group",
        lambda: SimpleNamespace(
            world_size=1, rank_in_group=0, cpu_group=None, device_communicator=None
        ),
    )
    qwen4_model._verify_tp_determinism_consensus(det_ar=True, fp32_gate=True)


def test_tp2_missing_cpu_group_fails_fast_without_skip(monkeypatch) -> None:
    monkeypatch.setattr(
        qwen4_model,
        "get_tp_group",
        lambda: SimpleNamespace(
            world_size=2, rank_in_group=0, cpu_group=None, device_communicator=None
        ),
    )
    with pytest.raises(RuntimeError, match="cpu_group"):
        qwen4_model._verify_tp_determinism_consensus(det_ar=False, fp32_gate=False)


def test_gloo_tp2_all_disabled_succeeds_even_without_interface(tmp_path) -> None:
    results = _run_two_rank_gloo(
        tmp_path,
        rank_configs=((False, False, False), (False, False, False)),
    )
    assert results == {0: ("ok", None), 1: ("ok", None)}


def test_gloo_tp2_all_enabled_and_supported_succeeds(tmp_path) -> None:
    results = _run_two_rank_gloo(
        tmp_path,
        rank_configs=((True, True, True), (True, True, True)),
    )
    assert results == {0: ("ok", None), 1: ("ok", None)}, results


def test_gloo_tp2_det_ar_mismatch_fails_both_ranks(tmp_path) -> None:
    results = _run_two_rank_gloo(
        tmp_path,
        rank_configs=((True, False, True), (False, False, True)),
    )
    for rank in (0, 1):
        status, msg = results[rank]
        assert status == "err"
        assert "RuntimeError" in str(msg)
        assert "VLLM_ILU_DETERMINISTIC_AR" in str(msg)


def test_gloo_tp2_fp32_gate_mismatch_fails_both_ranks(tmp_path) -> None:
    results = _run_two_rank_gloo(
        tmp_path,
        rank_configs=((False, True, True), (False, False, True)),
    )
    for rank in (0, 1):
        status, msg = results[rank]
        assert status == "err"
        assert "RuntimeError" in str(msg)
        assert "VLLM_ILU_FP32_ROUTER_GATE" in str(msg)


def test_gloo_tp2_partial_missing_interface_fails_both_ranks(tmp_path) -> None:
    results = _run_two_rank_gloo(
        tmp_path,
        rank_configs=((True, False, True), (True, False, False)),
    )
    for rank in (0, 1):
        status, msg = results[rank]
        assert status == "err"
        assert "RuntimeError" in str(msg)
        assert "deterministic_all_reduce" in str(msg)


def test_gloo_tp2_all_missing_interface_fails_both_ranks(tmp_path) -> None:
    results = _run_two_rank_gloo(
        tmp_path,
        rank_configs=((True, False, False), (True, False, False)),
    )
    for rank in (0, 1):
        status, msg = results[rank]
        assert status == "err"
        assert "RuntimeError" in str(msg)
        assert "deterministic_all_reduce" in str(msg)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _run_worker_main(json.loads(sys.argv[2]))
