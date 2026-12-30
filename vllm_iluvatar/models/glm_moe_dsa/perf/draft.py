# SPDX-License-Identifier: Apache-2.0
"""GLM MTP layer selection and index reuse for subsequent draft steps."""


def include_draft() -> bool:
    from vllm_iluvatar import envs

    return envs.VLLM_ILU_GLM_IXMM_LL_DECODE


def can_reuse_metadata(predictor) -> bool:
    # Step zero rebuilds the index. Check the actual layer state on each
    # subsequent step because a rejection resets skip_topk.
    layers = getattr(predictor, "layers", None)
    if not layers:
        return False
    for layer in layers.values():
        attention = getattr(getattr(layer, "mtp_block", None), "self_attn", None)
        if getattr(attention, "skip_topk", False) is not True:
            return False
    return True


def draft_capacities(vllm_config, target_caps: tuple[int, ...]) -> tuple[int, ...]:
    """Return MTP draft decode token capacities eligible for IXMM LL decode."""
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if spec_cfg is None or getattr(spec_cfg, "enforce_eager", False):
        return ()
    caps = set(target_caps)
    if not caps:
        return ()
    max_seqs = int(vllm_config.scheduler_config.max_num_seqs)
    draft_sizes = {
        int(n)
        for n in (vllm_config.compilation_config.cudagraph_capture_sizes or ())
        if 0 < int(n) <= max_seqs
    }
    draft_sizes.add(max_seqs)
    draft_sizes.add(1)
    caps.update(draft_sizes)
    return tuple(sorted(caps))
