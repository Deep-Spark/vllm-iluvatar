# SPDX-License-Identifier: Apache-2.0
"""Both local prefetch and distributed lookup reach this embedding instance."""


def bind_lookup(embedding, ops):
    original = embedding._lookup

    def lookup(hashes, rows):
        if not ops.maybe_prefill_engram_lookup(
            hashes,
            embedding._dev_weight,
            embedding._dev_scale,
            rows,
            embedding.start_idx,
            embedding.end_idx,
            embedding.head_start,
            embedding.local_cols,
        ):
            original(hashes, rows)

    embedding._lookup = lookup
