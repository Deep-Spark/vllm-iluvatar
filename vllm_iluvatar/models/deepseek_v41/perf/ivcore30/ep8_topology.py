# SPDX-License-Identifier: Apache-2.0
"""Identify the two supported CQ relay layouts in DP rank order."""

from collections import Counter

import torch
import torch.distributed as dist
from vllm.logger import init_logger

logger = init_logger(__name__)


def relay_profile(links):
    """Each rank has two dual links inside its quad and one cross-quad link."""
    for cross, profile in ((4, "vote6"), (6, "vote6-front")):
        if len(links) == 8 and all(
            Counter(peers) == Counter({rank ^ 1: 2, rank ^ 2: 2, rank ^ cross: 1})
            for rank, peers in enumerate(links)
        ):
            return profile
    return ""


def _local_links():
    # vLLM's bundled NVML wrapper is redirected to ixML on Iluvatar.
    from vllm.third_party import pynvml as nv

    uuid = torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
    nv.nvmlInit()
    try:
        gpu = nv.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")
        peers = [
            nv.nvmlDeviceGetNvLinkRemotePciInfo(gpu, port).busId
            for port in range(6)
            if nv.nvmlDeviceGetNvLinkState(gpu, port)
        ]
        return nv.nvmlDeviceGetPciInfo(gpu).busId, peers
    finally:
        nv.nvmlShutdown()


def detect_relay(pg):
    # A failed probe must not leave the other ranks in the collective.
    try:
        local = _local_links()
    except Exception as exc:
        logger.warning("Cannot read CQ IXLink topology: %s", exc)
        local = None
    devices = [None] * 8
    dist.all_gather_object(devices, local, group=pg)
    if None in devices:
        return ""
    ranks = {bus: rank for rank, (bus, _) in enumerate(devices)}
    if len(ranks) != 8:
        return ""
    return relay_profile(
        [[ranks[p] for p in peers if p in ranks] for _, peers in devices]
    )
