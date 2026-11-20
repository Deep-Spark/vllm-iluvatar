# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared geometry, semantic pairing, protocol codecs, and FP8 staging primitives."""

from vllm_iluvatar.distributed.kv_transfer.multi_connector_kv_events import (
    update_kv_offload_node_info,
)

from .memory_registration import (
    _U32_MAX,
    _U64_MAX,
    MemoryRegistrationPlanner,
    PackedLayerInfo,
    TensorRegistration,
    validate_64bit_span,
    validate_registered_allocation_alias,
)
from .pool_directory import PoolDirectory
from .types import (
    HmaTransferRoute,
    PushNotifParsed,
    RegionPairing,
    SemanticTransferRegion,
    decode_block_ids_rle,
    decode_push_reg_wire,
    encode_block_ids_rle,
    encode_push_reg_wire,
    format_push_notif,
    parse_push_notif,
    resolve_remote_block_ids,
)

__all__ = [
    "_U32_MAX",
    "_U64_MAX",
    "HmaTransferRoute",
    "MemoryRegistrationPlanner",
    "PackedLayerInfo",
    "PoolDirectory",
    "PushNotifParsed",
    "RegionPairing",
    "SemanticTransferRegion",
    "TensorRegistration",
    "decode_block_ids_rle",
    "decode_push_reg_wire",
    "encode_block_ids_rle",
    "encode_push_reg_wire",
    "format_push_notif",
    "parse_push_notif",
    "resolve_remote_block_ids",
    "update_kv_offload_node_info",
    "validate_64bit_span",
    "validate_registered_allocation_alias",
]
