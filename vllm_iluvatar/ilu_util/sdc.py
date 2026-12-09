# SPDX-License-Identifier: Apache-2.0
"""Run GEMM integrity checks every four hours when serving GPUs are idle."""

from __future__ import annotations

import csv
import datetime as dt
import fcntl
import importlib.util
import json
import logging
import math
import os
import selectors
import signal
import socket
import struct
import subprocess
import sys
import time
from collections.abc import Collection, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    from torch import device as TorchDevice

logger = logging.getLogger(__name__)

_REGISTRY_SOCKET = "ILUVATAR_SDC_REGISTRY_SOCKET"
_REGISTRATION_TIMEOUT_S = 15
_MAX_REGISTRATION_BYTES = 16 * 1024
_PEER_CREDENTIALS = struct.Struct("iII")
_DEVICE_ENV = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")
_ZONE = ZoneInfo("Asia/Shanghai")
_CHECK_INTERVAL_HOURS = 4
_SOURCES = 10
_CHECK_TIMEOUT_S = 240
_SAMPLE_SECONDS = 1
_MIN_FREE_MEMORY_MIB = 500
_IDLE_SM_CLOCK_MHZ = 500


class _RegisteredWorker(NamedTuple):
    pid: int
    start: str
    physical_gpu: int
    device: int
    env: dict[str, str]
    registration_id: str


class _WorkerRegistration(NamedTuple):
    endpoint: str
    worker: _RegisteredWorker

    def unregister(self) -> None:
        _send_registration(self.endpoint, "unregister", self.worker)


class _GpuReading(NamedTuple):
    pci: str
    sn: str | None
    utilization: float | None
    sm_mhz: float | None
    free_memory_mib: float | None


class SdcDetectedError(RuntimeError):
    """The native checker confirmed a mismatch on a serving GPU."""


@contextmanager
def serve_context() -> Iterator[None]:
    """Own the checker and surface a confirmed fault in the serving process."""
    owner = os.getpid()
    owner_prefix = f"vllm-sdc-{owner}-{_process_start(owner)}-"
    previous = os.environ.get(_REGISTRY_SOCKET)
    if previous is not None and previous.startswith(owner_prefix):
        try:
            with _connect_registry(previous):
                pass
        except OSError:
            pass
        else:
            # Nested launchers share a live registry owned by their serving parent.
            yield
            return

    from vllm import envs

    spec = importlib.util.find_spec("vllm_iluvatar._sdc_check")
    if spec is None or spec.origin is None:
        raise RuntimeError("The Iluvatar plugin must be built with _sdc_check")

    fault_log = Path(envs.VLLM_CACHE_ROOT) / "sdc" / "faulty_gpu_sns.txt"
    endpoint = owner_prefix + uuid4().hex
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd) as fault_pipe:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver:
                # Linux abstract addresses have no filesystem entry.
                receiver.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
                receiver.bind("\0" + endpoint)
                helper = _spawn(
                    spec.origin,
                    "watch",
                    str(receiver.fileno()),
                    str(owner),
                    str(fault_log),
                    str(write_fd),
                    pass_fds=(write_fd, receiver.fileno()),
                    start_new_session=True,
                )
        finally:
            os.close(write_fd)

        os.environ[_REGISTRY_SOCKET] = endpoint
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop(_REGISTRY_SOCKET, None)
            else:
                os.environ[_REGISTRY_SOCKET] = previous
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
    except (FileNotFoundError, ProcessLookupError):
        return None
    return fields[19] if fields[0] not in ("Z", "X") else None


def _connect_registry(endpoint: str) -> socket.socket:
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        connection.settimeout(_REGISTRATION_TIMEOUT_S)
        connection.connect("\0" + endpoint)
    except BaseException:
        connection.close()
        raise
    return connection


def _send_registration(endpoint: str, operation: str, worker: _RegisteredWorker) -> bool:
    payload = json.dumps({"operation": operation, "worker": worker._asdict()}).encode()
    try:
        # Local datagrams are delivered in order to the same receiver.
        with _connect_registry(endpoint) as connection:
            connection.send(payload)
    except OSError as exc:
        # A stopped watcher has already discarded all registrations.
        if operation != "unregister" or not isinstance(exc, ConnectionRefusedError):
            logger.exception("Could not %s GPU %s with ixSDC", operation, worker.physical_gpu)
        return False
    return True


def register_worker_device(
    device: TorchDevice, physical_gpu: int
) -> _WorkerRegistration | None:
    """Register the worker once after warmup, then release its socket."""
    endpoint = os.environ.get(_REGISTRY_SOCKET)
    if endpoint is None:
        return None

    pid = os.getpid()
    start = _process_start(pid)
    if start is None:
        logger.error("Could not read ixSDC worker start time for PID=%s", pid)
        return None
    worker = _RegisteredWorker(
        pid, start, physical_gpu, device.index,
        {key: os.environ[key] for key in _DEVICE_ENV if key in os.environ},
        uuid4().hex,
    )
    if _send_registration(endpoint, "register", worker):
        return _WorkerRegistration(endpoint, worker)
    return None


class _GpuRegistry:
    """Keep device registrations in memory after the sending socket closes."""

    def __init__(self, receiver: socket.socket) -> None:
        self._receiver = receiver
        receiver.setblocking(False)
        self._selector = selectors.DefaultSelector()
        self._selector.register(receiver, selectors.EVENT_READ)
        self._workers: dict[tuple[int, int], _RegisteredWorker] = {}

    def close(self) -> None:
        self._selector.close()

    def _receive(self) -> None:
        try:
            payload, ancillary, flags, _ = self._receiver.recvmsg(
                _MAX_REGISTRATION_BYTES, socket.CMSG_SPACE(_PEER_CREDENTIALS.size)
            )
            if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                raise ValueError("Truncated ixSDC registration")
            credentials = next(
                (data for level, kind, data in ancillary
                 if level == socket.SOL_SOCKET and kind == socket.SCM_CREDENTIALS),
                None,
            )
            if credentials is None:
                raise ValueError("Missing ixSDC worker credentials")
            peer_pid, peer_uid, _ = _PEER_CREDENTIALS.unpack(credentials)
            message = json.loads(payload)
            worker = _RegisteredWorker(**message["worker"])
            if worker.pid != peer_pid or peer_uid != os.getuid():
                raise ValueError("SDC worker does not match socket peer credentials")
            if (
                not isinstance(worker.start, str)
                or not isinstance(worker.physical_gpu, int)
                or not isinstance(worker.device, int)
                or not isinstance(worker.env, dict)
                or any(not isinstance(value, str) for value in worker.env.values())
                or not isinstance(worker.registration_id, str)
            ):
                raise ValueError("Invalid ixSDC worker device registration")
            key = (worker.pid, worker.device)
            operation = message["operation"]
            if operation == "register":
                self._workers[key] = worker
            elif operation == "unregister":
                if self._workers.get(key) == worker:
                    del self._workers[key]
            else:
                raise ValueError("Invalid ixSDC registry operation")
        except BlockingIOError:
            return
        except (KeyError, OSError, TypeError, ValueError, struct.error):
            logger.exception("Could not read ixSDC worker registration")

    def wait(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while self._selector.select(max(0.0, deadline - time.monotonic())):
            self._receive()

    def used_gpus(self) -> dict[int, _RegisteredWorker]:
        self.wait(0)
        used = {}
        for key, worker in list(self._workers.items()):
            if worker.start != _process_start(worker.pid):
                del self._workers[key]
            else:
                used[worker.physical_gpu] = worker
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
        "--query-gpu=index,pci.bus_id,serial,utilization.gpu,"
        "clocks.current.sm,memory.free",
        "--format=csv,noheader,nounits",
    ]
    output = subprocess.check_output(command, text=True, timeout=10)
    readings = {}
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        index, pci, serial, utilization, sm_mhz, free_memory_mib = row
        sn = serial.strip()
        readings[int(index)] = _GpuReading(
            _pci_key(pci),
            None if sn in ("", "N/A", "[N/A]") else sn,
            _reading_number(utilization),
            _reading_number(sm_mhz),
            _reading_number(free_memory_mib),
        )
    return readings


def _has_idle_resources(reading: _GpuReading) -> bool:
    return (
        reading.utilization == 0
        and reading.free_memory_mib is not None
        and reading.free_memory_mib > _MIN_FREE_MEMORY_MIB
        and reading.sm_mhz == _IDLE_SM_CLOCK_MHZ
    )


def _wait_for_idle(
    registry: _GpuRegistry, parent: int, deadline: float
) -> tuple[dict[int, _RegisteredWorker], dict[int, _GpuReading]] | None:
    reported_error = False
    while os.getppid() == parent and time.time() < deadline:
        began = time.monotonic()
        used = registry.used_gpus()
        readings: dict[int, _GpuReading] = {}
        if used:
            try:
                readings = _gpu_inventory(used)
            except (OSError, ValueError, subprocess.SubprocessError):
                if not reported_error:
                    logger.exception("Could not sample GPUs for the SDC idle window")
                    reported_error = True

        if (
            used
            and readings.keys() == used.keys()
            and all(_has_idle_resources(reading) for reading in readings.values())
            and time.time() < deadline
            and registry.used_gpus() == used
        ):
            return used, readings

        remaining = min(
            deadline - time.time(), _SAMPLE_SECONDS - (time.monotonic() - began)
        )
        if remaining > 0:
            registry.wait(remaining)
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
    registry: _GpuRegistry,
    used: dict[int, _RegisteredWorker],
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
        for physical_gpu, worker in used.items():
            identity = inventory[physical_gpu]
            pci, sn = identity.pci, identity.sn
            try:
                child = _spawn(
                    extension, "scan", str(worker.device), pci, stdout=subprocess.PIPE,
                    env=scheduler_env | worker.env,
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
                registry.wait(0.1)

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
    window_hour = now.hour - now.hour % _CHECK_INTERVAL_HOURS
    window_start = now.replace(hour=window_hour, minute=0, second=0, microsecond=0)
    return window_start + dt.timedelta(hours=_CHECK_INTERVAL_HOURS)


def _shutdown(_signum, _frame) -> None:
    raise SystemExit(0)


def _watch(
    extension: str, registry: _GpuRegistry, parent: int, faults: Path, notify_fd: int
) -> None:
    signal.signal(signal.SIGTERM, _shutdown)
    due = _next_check(dt.datetime.now(_ZONE))
    while os.getppid() == parent:
        now = dt.datetime.now(_ZONE)
        remaining = (due - now).total_seconds()
        if remaining > 0:
            registry.wait(min(remaining, 2))
            continue
        due = _next_check(now)
        try:
            idle = _wait_for_idle(registry, parent, due.timestamp())
            if idle is not None and _scan_devices(
                extension, registry, *idle, faults, notify_fd, parent
            ):
                return
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            logger.exception("The scheduled SDC check did not complete")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    extension, mode, *args = sys.argv[1:]
    if mode == "watch":
        with socket.socket(fileno=int(args[0])) as receiver:
            with closing(_GpuRegistry(receiver)) as registry:
                _watch(extension, registry, int(args[1]), Path(args[2]), int(args[3]))
    elif mode == "scan":
        native = _load_native(extension)
        print(json.dumps(native.scan(int(args[0]), _SOURCES, args[1])), flush=True)
