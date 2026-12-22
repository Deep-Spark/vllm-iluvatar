# SPDX-License-Identifier: Apache-2.0
"""Whether NIXL can collapse hybrid manager blocks onto one kernel page."""

from __future__ import annotations

from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    get_representative_spec_type,
)
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KpoolTailSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)

from .virtual_packed_reg import transfer_groups_of

# Scratch / state groups keep their own manager span. Counting them would mark
# GLM (attention 2304 + KpoolTail 8 + Mamba 16384) as mixed and skip the
# 2304 -> 64 kernel-page path that hetero PD currently uses.
_NON_ATTENTION_TRANSFER_SPECS = (MambaSpec, CircularBufferSpec, KpoolTailSpec)


def _manager_block_size(spec: Any) -> int:
    if isinstance(spec, UniformTypeKVCacheSpecs):
        spec = spec.first_spec
    return int(spec.block_size)


def transfer_attention_manager_block_sizes(kv_cache_config: Any) -> frozenset[int]:
    """Manager ``block_size`` (tokens) of transferable attention groups.

    Page bytes are the wrong key: ``unify_kv_cache_spec_page_size`` already
    pads every Step-5 group to 24576 B, while SWA / sparse / CSA stay on
    32 / 16 / 768 tokens.
    """
    sizes: set[int] = set()
    for group in transfer_groups_of(kv_cache_config) or ():
        spec = group.kv_cache_spec
        if get_representative_spec_type(spec) in _NON_ATTENTION_TRANSFER_SPECS:
            continue
        sizes.add(_manager_block_size(spec))
    return frozenset(sizes)


def has_mixed_transfer_attention_manager_blocks(kv_cache_config: Any) -> bool:
    """True when attention groups keep more than one manager block size."""
    return len(transfer_attention_manager_block_sizes(kv_cache_config)) > 1
