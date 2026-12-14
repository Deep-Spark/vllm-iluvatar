# SPDX-License-Identifier: Apache-2.0
"""Per-GPU RDMA NIC mapping helpers for NIXL and Mooncake connectors."""

from __future__ import annotations

import torch
from vllm.logger import init_logger

from vllm_iluvatar import envs as ilu_envs

logger = init_logger(__name__)


def parse_device_mapping(
    mapping: str,
    *,
    env_name: str,
) -> dict[int, list[str]]:
    """Parse ``gpu:dev[,dev]*;...`` into a mapping of logical GPU index to bare NICs.

    Keys are 0-based process-local logical CUDA device indices (i.e. indices
    after ``CUDA_VISIBLE_DEVICES`` remapping, matching ``torch.cuda.current_device()``).
    Bare HCA names (without ``:1``) are returned because NIXL's UCX backend
    appends port 1 itself and Mooncake Transfer Engine expects bare HCA names.
    """
    text = mapping.strip()
    if not text:
        return {}

    by_gpu: dict[int, list[str]] = {}
    for entry in text.split(";"):
        if not entry.strip():
            continue
        gpu_text, sep, names_text = entry.partition(":")
        if not sep:
            raise ValueError(f"Malformed {env_name} entry: {entry!r}")
        gpu_text = gpu_text.strip()
        try:
            gpu_idx = int(gpu_text)
        except ValueError as exc:
            raise ValueError(
                f"Invalid GPU index {gpu_text!r} in {env_name} entry: {entry!r}"
            ) from exc
        if gpu_idx < 0:
            raise ValueError(
                f"Negative GPU index {gpu_idx} in {env_name} entry: {entry!r}"
            )
        if gpu_idx in by_gpu:
            raise ValueError(
                f"Duplicate GPU index {gpu_idx} in {env_name}: {mapping!r}"
            )

        names = [name.strip() for name in names_text.split(",") if name.strip()]
        if not names:
            raise ValueError(f"No RDMA device in {env_name} entry: {entry!r}")

        devices: list[str] = []
        for name in names:
            device, dev_sep, port = name.partition(":")
            if (
                not device
                or any(ch.isspace() for ch in device)
                or (dev_sep and port != "1")
            ):
                raise ValueError(
                    f"Invalid RDMA device {name!r} in {env_name}. "
                    "Only bare HCA names without whitespace or port 1 (:1) are supported."
                )
            devices.append(device)
        by_gpu[gpu_idx] = devices
    if not by_gpu:
        raise ValueError(f"No valid entries in {env_name}: {mapping!r}")
    return by_gpu


def _resolve_rank_devices(
    env_name: str,
    mapping: str | None,
    *,
    role: str,
    separator: str,
    device_index: int | None = None,
) -> str | None:
    """Resolve the RDMA device list for this rank from ``mapping``.

    Always validates the mapping syntax whenever ``mapping`` is non-empty.
    When ``device_index`` is omitted in a non-CUDA process, returns ``None``
    after syntax validation.
    """
    text = (mapping or "").strip()
    if not text:
        return None

    by_gpu = parse_device_mapping(text, env_name=env_name)

    if device_index is None:
        if not torch.cuda.is_available():
            return None
        index = torch.cuda.current_device()
    else:
        index = device_index

    if index not in by_gpu:
        raise RuntimeError(
            f"{env_name} covers logical CUDA device indices {sorted(by_gpu)}, "
            f"but this rank runs on process-local logical GPU {index} "
            f"(0-based index after CUDA_VISIBLE_DEVICES remapping): {text!r}"
        )

    devices = separator.join(by_gpu[index])
    logger.info(
        "%s on process-local logical GPU %d uses RDMA device(s) %s (from %s)",
        role,
        index,
        devices,
        env_name,
    )
    return devices


def resolve_rank_nixl_devices(*, device_index: int | None = None) -> str | None:
    """Return the RDMA device list scoped to this worker's logical GPU for NIXL.

    Reads ``VLLM_ILU_NIXL_DEVICE_MAPPING``, keyed by process-local logical CUDA
    device index (0-based index after ``CUDA_VISIBLE_DEVICES`` remapping).
    Multi-NIC entries are joined with ``", "`` because NIXL's UCX plugin splits
    ``device_list`` using ``absl::StrSplit(..., ", ")`` before appending ``:1``
    to each HCA name. Returns ``None`` when unset or empty so callers keep the
    original process-wide ``UCX_NET_DEVICES`` behavior.
    """
    return _resolve_rank_devices(
        "VLLM_ILU_NIXL_DEVICE_MAPPING",
        ilu_envs.VLLM_ILU_NIXL_DEVICE_MAPPING,
        role="NIXL",
        separator=", ",
        device_index=device_index,
    )


def resolve_rank_mooncake_devices(*, device_index: int | None = None) -> str | None:
    """Return the RDMA device list scoped to this worker's logical GPU for Mooncake.

    Reads ``VLLM_ILU_MOONCAKE_DEVICE_MAPPING`` only — does not fall back to
    ``VLLM_ILU_NIXL_DEVICE_MAPPING`` so Mooncake and NIXL topologies stay
    explicitly decoupled. Keys are process-local logical CUDA device indices
    (0-based index after ``CUDA_VISIBLE_DEVICES`` remapping). Multi-NIC entries
    are joined with ``","`` as expected by Mooncake's ``ParseDeviceNames``.
    Returns ``None`` when unset or empty.
    """
    return _resolve_rank_devices(
        "VLLM_ILU_MOONCAKE_DEVICE_MAPPING",
        ilu_envs.VLLM_ILU_MOONCAKE_DEVICE_MAPPING,
        role="Mooncake",
        separator=",",
        device_index=device_index,
    )
