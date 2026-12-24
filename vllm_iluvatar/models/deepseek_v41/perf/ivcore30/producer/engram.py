# SPDX-License-Identifier: Apache-2.0
"""Both local prefetch and distributed lookup reach this embedding instance."""


def bind_lookup(embedding, ops):
    original = embedding._lookup

    def lookup(hashes, rows, *, uva_prefetch=False):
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
            original(hashes, rows, uva_prefetch=uva_prefetch)

    embedding._lookup = lookup


def maybe_bind_offload_lookup(embedding, config):
    """Use the lookup provider on the single-connector DP8/EP8 prefill profile."""
    from ..policy import is_tg300_dp8_offload_producer
    from ..prefill import load_kernels

    if not is_tg300_dp8_offload_producer(config):
        return
    ops = load_kernels(None, engram_only=True)
    if ops is not None and ops.engram_active():
        bind_lookup(embedding, ops)
