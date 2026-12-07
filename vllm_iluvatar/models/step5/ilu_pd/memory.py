# SPDX-License-Identifier: Apache-2.0
"""Leave driver-managed ixmm scratch available during long producer prefills."""

import torch
from vllm.logger import init_logger

_MAX_INACTIVE_BYTES = 1 << 30
logger = init_logger(__name__)


def release_inactive_producer_cache() -> bool:
    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    if reserved - allocated <= _MAX_INACTIVE_BYTES:
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    torch.cuda.empty_cache()
    logger.debug(
        "Step5 producer released inactive allocator segments: allocated=%d, "
        "reserved_before=%d, reserved_after=%d",
        allocated,
        reserved,
        torch.cuda.memory_reserved(),
    )
    return True
