# SPDX-License-Identifier: Apache-2.0
"""Shared synthetic block hashes for Mooncake requests."""

import hashlib

from vllm.v1.core.kv_cache_utils import BlockHash


def make_hashes(tokens: list[int], hash_block_size: int) -> list[BlockHash]:
    hashes: list[BlockHash] = []
    acc = b""
    for start in range(
        0, len(tokens) // hash_block_size * hash_block_size, hash_block_size
    ):
        acc = hashlib.sha256(
            acc + repr(tokens[start : start + hash_block_size]).encode()
        ).digest()[:16]
        hashes.append(BlockHash(acc))
    return hashes
