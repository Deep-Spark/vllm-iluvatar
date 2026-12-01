# SPDX-License-Identifier: Apache-2.0
"""Hourly GEMM integrity checks when a serving instance's GPUs are idle."""

from __future__ import annotations

import csv
import datetime as dt
import fcntl
import importlib.util
import json
import logging
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import deque
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, NamedTuple
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    from torch import device as TorchDevice

logger = logging.getLogger(__name__)

_STATE_DIR = "ILUVATAR_SDC_STATE_DIR"
_DEVICE_ENV = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")
_ZONE = ZoneInfo("Asia/Shanghai")
_SOURCES = 10
_CHECK_TIMEOUT_S = 240
_IDLE_SECONDS = 30
_SAMPLE_SECONDS = 1
_MAX_SAMPLE_GAP_S = 2.5
_POWER_HIGH_SAMPLES = 3
_POWER_MARGIN_W = 10


class _GpuReading(NamedTuple):
    pci: str
    sn: str | None
    utilization: float | None
    sm_mhz: float | None
    board_watts: float | None


class SdcDetectedError(RuntimeError):
    """The native checker confirmed a mismatch on a serving GPU."""


@contextmanager
def serve_context() -> Iterator[None]:
    """Own the checker and surface a confirmed fault in the serving process."""
    previous = os.environ.get(_STATE_DIR)
    if previous is not None and Path(previous).is_dir():
        # Nested launchers share the registry owned by their serving parent.
        yield
        return

    from vllm import envs

    spec = importlib.util.find_spec("vllm_iluvatar._sdc_check")
    if spec is None or spec.origin is None:
        raise RuntimeError("The Iluvatar plugin must be built with _sdc_check")

    fault_log = Path(envs.VLLM_CACHE_ROOT) / "sdc" / "faulty_gpu_sns.txt"
    with tempfile.TemporaryDirectory(prefix="vllm-sdc-") as directory:
        state = Path(directory)
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd) as fault_pipe:
            try:
                helper = _spawn(
                    spec.origin,
                    "watch",
                    str(state),
                    str(os.getpid()),
                    str(fault_log),
                    str(write_fd),
                    pass_fds=(write_fd,),
                    start_new_session=True,
                )
            finally:
                os.close(write_fd)
            os.environ[_STATE_DIR] = directory
            try:
                yield
            finally:
                if previous is None:
                    os.environ.pop(_STATE_DIR, None)
                else:
                    os.environ[_STATE_DIR] = previous
                _stop_helper(helper)
                report = fault_pipe.readline()
                if report:
                    raise SdcDetectedError(_fault_message(json.loads(report)))


def _spawn(extension: str, mode: str, *args: str, **kwargs) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-S", __file__, extension, mode, *args], **kwargs
    )


def _stop_helper(helper: subprocess.Popen) -> None:
    try:
        os.killpg(helper.pid, signal.SIGTERM)
        helper.wait(timeout=5)
    except ProcessLookupError:
        helper.wait()
    except subprocess.TimeoutExpired:
        try:
            os.killpg(helper.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        helper.wait()


def _pci_key(value: str) -> str:
    domain, bus, slot = value.strip().lower().split(":")
    return f"{int(domain, 16):04x}:{bus}:{slot}"


def _process_start(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(") ")[2].split()
    except FileNotFoundError:
        return None
    return fields[19] if fields[0] not in ("Z", "X") else None


def register_worker_device(device: TorchDevice, physical_gpu: int) -> Path | None:
    """Publish the actual CUDA device after a serving worker completes warmup."""
    directory = os.environ.get(_STATE_DIR)
    if directory is None:
        return None
    state = Path(directory)
    if not state.is_dir():
        logger.warning("The local SDC worker registry is unavailable at %s", state)
        return None
    pid = os.getpid()
    path = state / f"worker-{pid}-{device.index}.json"
    registration = {
        "pid": pid,
        "start": _process_start(pid),
        "physical_gpu": physical_gpu,
        "device": device.index,
        "env": {key: os.environ[key] for key in _DEVICE_ENV if key in os.environ},
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(registration))
    tmp.replace(path)
    return path


def _used_gpus(state: Path) -> dict[int, tuple[int, dict[str, str]]]:
    used = {}
    for path in state.glob("worker-*.json"):
        try:
            worker = json.loads(path.read_text())
        except FileNotFoundError:
            continue
        start = _process_start(worker["pid"])
        if start is not None and worker["start"] == start:
            used[worker["physical_gpu"]] = (worker["device"], worker["env"])
    return used


def _load_native(path: str):
    spec = importlib.util.spec_from_file_location("_sdc_check", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load the SDC checker from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reading_number(value: str) -> float | None:
    try:
        reading = float(value)
    except ValueError:
        return None
    return reading if math.isfinite(reading) and reading >= 0 else None


def _gpu_inventory(devices: Collection[int]) -> dict[int, _GpuReading]:
    command = [
        "ixsmi",
        "--id",
        ",".join(map(str, sorted(devices))),
        "--query-gpu=index,pci.bus_id,serial,utilization.gpu,clocks.current.sm,board.power.draw",
        "--format=csv,noheader,nounits",
    ]
    output = subprocess.check_output(command, text=True, timeout=10)
    readings = {}
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        index, pci, serial, utilization, sm_mhz, watts = row
        sn = serial.strip()
        readings[int(index)] = _GpuReading(
            _pci_key(pci),
            None if sn in ("", "N/A", "[N/A]") else sn,
            _reading_number(utilization),
            _reading_number(sm_mhz),
            _reading_number(watts),
        )
    return readings


_PowerBaselines = dict[tuple[str, float | None], float]


def _idle_power(
    samples: Sequence[dict[int, _GpuReading]], baselines: _PowerBaselines
) -> bool:
    # Learn a baseline from earlier zero-utilization samples in this window
    # and keep the reference isolated by PCI address and SM frequency.
    history: dict[tuple[str, float | None], list[float]] = {}
    for readings in samples[:-_POWER_HIGH_SAMPLES]:
        for reading in readings.values():
            if reading.sm_mhz is not None and reading.board_watts is not None:
                key = (reading.pci, reading.sm_mhz)
                if key not in baselines:
                    history.setdefault(key, []).append(reading.board_watts)
    new_baselines = {
        key: median(watts)
        for key, watts in history.items()
        if len(watts) >= _POWER_HIGH_SAMPLES
    }
    baselines.update(new_baselines)

    def above_idle(reading: _GpuReading) -> bool:
        baseline = baselines.get((reading.pci, reading.sm_mhz))
        return (
            baseline is not None
            and reading.board_watts is not None
            and reading.board_watts > baseline + _POWER_MARGIN_W
        )

    recent = samples[-_POWER_HIGH_SAMPLES:]
    return not any(
        all(above_idle(sample[device]) for sample in recent)
        for device in samples[-1]
    )


def _wait_for_idle(
    state: Path, parent: int, deadline: float, baselines: _PowerBaselines
) -> tuple[dict[int, tuple[int, dict[str, str]]], dict[int, _GpuReading]] | None:
    window: deque[dict[int, _GpuReading]] = deque(maxlen=_IDLE_SECONDS + 1)
    candidate = None
    idle_since = last_sample = 0.0
    reported_error = False
    while os.getppid() == parent and time.time() < deadline:
        began = time.monotonic()
        used = _used_gpus(state)
        readings: dict[int, _GpuReading] = {}
        if used:
            try:
                readings = _gpu_inventory(used)
            except (OSError, ValueError, subprocess.SubprocessError):
                if not reported_error:
                    logger.exception("Could not sample GPUs for the SDC idle window")
                    reported_error = True

        now = time.monotonic()
        if used and readings.keys() == used.keys() and all(
            reading.utilization == 0 for reading in readings.values()
        ):
            group = (used, {device: reading.pci for device, reading in readings.items()})
            if group != candidate or now - last_sample > _MAX_SAMPLE_GAP_S:
                window.clear()
            candidate = group
            if not window:
                idle_since = now
            window.append(readings)
            last_sample = now
            if now - idle_since >= _IDLE_SECONDS:
                if (
                    _idle_power(list(window), baselines)
                    and time.time() < deadline
                    and _used_gpus(state) == used
                ):
                    return used, readings
                window.clear()
        else:
            window.clear()

        remaining = min(
            deadline - time.time(), _SAMPLE_SECONDS - (time.monotonic() - began)
        )
        if remaining > 0:
            time.sleep(remaining)
    return None


def _fault_message(fault: dict) -> str:
    return f"GPU SDC detected SN={fault['sn']} PCI={fault['pci']} {fault['detail']}"


def _publish_fault(
    fault_log: Path,
    notify_fd: int,
    parent: int,
    physical_gpu: int,
    pci: str,
    sn: str | None,
    detail: str,
) -> None:
    if sn is None:
        try:
            identity = _gpu_inventory((physical_gpu,)).get(physical_gpu)
            if identity is not None and identity.pci == pci:
                sn = identity.sn
        except (OSError, ValueError, subprocess.SubprocessError):
            logger.exception("Could not query the serial number for PCI=%s", pci)
    if sn is None:
        logger.error("No serial number available for the SDC fault on PCI=%s", pci)
    else:
        try:
            fault_log.parent.mkdir(parents=True, exist_ok=True)
            with fault_log.open("a", encoding="utf-8") as out:
                fcntl.flock(out, fcntl.LOCK_EX)
                out.write(sn + "\n")
                out.flush()
                os.fsync(out.fileno())
        except OSError:
            logger.exception("Could not append the faulty GPU serial to %s", fault_log)

    if os.getppid() == parent:
        # Serving entrypoints already handle SIGTERM and clean up their engines.
        # The context raises the original fault after that cleanup.
        fault = {"pci": pci, "sn": sn, "detail": detail}
        os.write(notify_fd, (json.dumps(fault) + "\n").encode())
        os.kill(parent, signal.SIGTERM)


def _scan_devices(
    extension: str,
    used: dict[int, tuple[int, dict[str, str]]],
    inventory: dict[int, _GpuReading],
    fault_log: Path,
    notify_fd: int,
    parent: int,
) -> bool:
    if os.getppid() != parent:
        return False

    pending = {}
    all_children = []
    try:
        scheduler_env = {
            key: val for key, val in os.environ.items() if key not in _DEVICE_ENV
        }
        for physical_gpu, (device, device_env) in used.items():
            identity = inventory[physical_gpu]
            pci, sn = identity.pci, identity.sn
            try:
                child = _spawn(
                    extension, "scan", str(device), pci, stdout=subprocess.PIPE,
                    env=scheduler_env | device_env,
                )
                pending[child] = (physical_gpu, pci, sn)
                all_children.append(child)
            except OSError:
                logger.exception("Could not launch SDC check for PCI=%s", pci)

        deadline = time.monotonic() + _CHECK_TIMEOUT_S
        while pending and os.getppid() == parent and time.monotonic() < deadline:
            for child, (physical_gpu, pci, sn) in list(pending.items()):
                status = child.poll()
                if status is None:
                    continue
                del pending[child]
                if status:
                    logger.error("SDC check failed for PCI=%s, exit=%s", pci, status)
                    continue
                try:
                    output, _ = child.communicate()
                    fault = json.loads(output)
                except (OSError, ValueError):
                    logger.exception("Could not read SDC result for PCI=%s", pci)
                    continue
                if isinstance(fault, str) and fault:
                    _publish_fault(
                        fault_log, notify_fd, parent, physical_gpu, pci, sn, fault
                    )
                    return True
                if fault is not None:
                    logger.error("Invalid SDC result for PCI=%s", pci)
            if pending:
                time.sleep(0.1)

        for _, pci, _ in pending.values():
            logger.error("SDC check did not complete on PCI=%s", pci)
        return False
    finally:
        for child in all_children:
            if child.poll() is None:
                child.kill()
        cleanup_deadline = time.monotonic() + 2
        for child in all_children:
            try:
                child.wait(timeout=max(0, cleanup_deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                logger.error("SDC subprocess %d is still waiting on the GPU", child.pid)
            finally:
                if child.stdout is not None:
                    child.stdout.close()


def _next_check(now: dt.datetime) -> dt.datetime:
    return now.replace(minute=0, second=0, microsecond=0) + dt.timedelta(hours=1)


def _shutdown(_signum, _frame) -> None:
    raise SystemExit(0)


def _watch(extension: str, state: Path, parent: int, faults: Path, notify_fd: int) -> None:
    signal.signal(signal.SIGTERM, _shutdown)
    due = _next_check(dt.datetime.now(_ZONE))
    baselines: _PowerBaselines = {}
    while os.getppid() == parent:
        now = dt.datetime.now(_ZONE)
        remaining = (due - now).total_seconds()
        if remaining > 0:
            time.sleep(min(remaining, 2))
            continue
        due = _next_check(now)
        try:
            idle = _wait_for_idle(state, parent, due.timestamp(), baselines)
            if idle is not None and _scan_devices(extension, *idle, faults, notify_fd, parent):
                return
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            logger.exception("The scheduled SDC check did not complete")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    extension, mode, *args = sys.argv[1:]
    if mode == "watch":
        _watch(extension, Path(args[0]), int(args[1]), Path(args[2]), int(args[3]))
    elif mode == "scan":
        native = _load_native(extension)
        print(json.dumps(native.scan(int(args[0]), _SOURCES, args[1])), flush=True)
