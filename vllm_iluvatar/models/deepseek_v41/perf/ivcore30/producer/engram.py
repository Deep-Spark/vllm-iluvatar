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


def maybe_bind_offload_lookup(embedding, config):
    """Use the lookup provider on the single-connector DP8/EP8 prefill profile."""
    from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_config
    from vllm_iluvatar.ilu_util.arch import is_ivcore30

    from ..prefill import load_kernels

    kv = config.kv_transfer_config
    parallel = config.parallel_config
    if (
        kv is None
        or kv.kv_connector != "OffloadingConnector"
        or not kv.is_kv_producer
        or kv.is_kv_consumer
        or not is_ivcore30()
        or not is_ilu_dsv41_config(config)
        or not parallel.enable_expert_parallel
        or (
            parallel.data_parallel_size,
            parallel.tensor_parallel_size,
            parallel.pipeline_parallel_size,
        )
        != (8, 1, 1)
    ):
        return
    ops = load_kernels(None, engram_only=True)
    if ops is not None and ops.engram_active():
        bind_lookup(embedding, ops)
