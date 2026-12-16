# SPDX-License-Identifier: Apache-2.0
"""Prefix cache identity for the one-token-shifted GLM MTP KV rows."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import msgspec
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    generate_block_hash_extra_keys,
    hash_block_tokens,
    to_event_extra_keys,
)

if TYPE_CHECKING:
    from vllm.v1.request import Request


def uses_glm_mtp(config) -> bool:
    spec = getattr(config, "speculative_config", None)
    return (
        spec is not None
        and spec.method == "mtp"
        and config.model_config.hf_text_config.model_type
        in ("glm_moe_dsa", "glm_loop", "glm_loop_text")
    )


def _successor_key(request: Request, start: int, end: int, next_mm_idx: int, keys):
    # An integer on text-only requests survives a MessagePack round trip.
    # Tagged auxiliary inputs remain unambiguous even when legacy event fields
    # expose a LoRA name and a cache salt as the same untagged string.
    right = request.all_token_ids[end]
    if (
        not keys
        and not request.mm_features
        and request.prompt_embeds is None
        and request.prompt_is_token_ids is None
    ):
        return right
    next_keys = None
    if request.mm_features or request.prompt_embeds is not None:
        # Peek without consuming the multimodal cursor for the next block.
        next_keys, _ = generate_block_hash_extra_keys(
            request, end, end + 1, next_mm_idx
        )
    mask = (
        None
        if request.prompt_is_token_ids is None
        else bytes(request.prompt_is_token_ids[start : end + 1])
    )
    if not keys and not next_keys and mask is None:
        return right
    return msgspec.msgpack.encode((keys, right, next_keys, mask))


def make_event_extra_keys(original):
    """Supply the successor to the block pool's stored and reused KV events."""

    def event_keys(request, start_token_idx, end_token_idx, start_mm_idx):
        keys, mm_idx = original(request, start_token_idx, end_token_idx, start_mm_idx)
        if getattr(request, "_ilu_mtp_event_keys", False):
            signature = _successor_key(
                request, start_token_idx, end_token_idx, mm_idx, keys
            )
            keys = (*(keys or ()), ("mtp_successor", signature))
        return keys, mm_idx

    return event_keys


def hash_glm_mtp_blocks(
    request: Request, *, block_size: int, hash_fn: Callable[[Any], bytes]
) -> list[BlockHash]:
    """Append a block identity only once its right neighbour is known."""
    start = len(request.block_hashes) * block_size
    if start + block_size >= request.num_tokens:
        return []

    mm_idx = 0
    if start and request.mm_features:
        mm_idx, _ = get_mm_features_in_window(
            request.mm_features, start, start + block_size
        )
    parent = request.block_hashes[-1] if request.block_hashes else None
    hashes = []
    for end in range(start + block_size, request.num_tokens, block_size):
        keys, mm_idx = generate_block_hash_extra_keys(request, start, end, mm_idx)
        signature = _successor_key(request, start, end, mm_idx, keys)
        extra_keys = (signature,)
        if keys:
            # Match the native event schema after wire decoding. Nested MM
            # (identifier, offset) pairs arrive as arrays, while the tagged
            # identities used for isolation are preserved in the signature.
            legacy = to_event_extra_keys([keys])[0]
            extra_keys = (
                *(list(k) if isinstance(k, tuple) else k for k in legacy),
                signature,
            )
        parent = hash_block_tokens(
            hash_fn, parent, request.all_token_ids[start:end], extra_keys
        )
        hashes.append(parent)
        start = end
    return hashes


def same_stream_successor(request: Request, update, frontier: int) -> bool:
    """Check the right input used by the last materialized draft row."""
    # The model also consumes multimodal / embedding identity at the boundary.
    # StreamingUpdate carries no mixed-embedding mask, so replay that page.
    return bool(
        0 < frontier < request.num_tokens
        and update.prompt_token_ids
        and request.all_token_ids[frontier] == update.prompt_token_ids[0]
        and not (request.mm_features or update.mm_features)
        and request.prompt_embeds is None
        and request.prompt_is_token_ids is None
    )
