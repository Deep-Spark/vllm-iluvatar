# SPDX-License-Identifier: Apache-2.0
"""Instance-level Push-PD routing, shared by model, worker and config."""

from __future__ import annotations

from typing import Any, Literal

from . import settings


def is_tg300_push_pd_role(
    vllm_config: Any | None,
    *,
    role: Literal["producer", "consumer"],
) -> bool:
    """Return True iff ``vllm_config`` is a TG300 DeepSeek-V4.1 Push-PD worker.

    Uses :func:`iter_configured_kv_connectors` to inspect nested
    ``MultiConnector`` trees so unrelated connectors (for example pure
    ``IluMooncakeStoreConnector`` or ``IluNixlPullConnector``) are rejected.
    """
    if vllm_config is None or role not in ("producer", "consumer"):
        return False
    from vllm_iluvatar.distributed.kv_transfer import iter_configured_kv_connectors
    from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_model_config
    from vllm_iluvatar.ilu_util.arch import is_ivcore30

    if not is_ivcore30():
        return False
    if not is_ilu_dsv41_model_config(getattr(vllm_config, "model_config", None)):
        return False
    kv = getattr(vllm_config, "kv_transfer_config", None)
    if kv is None:
        return False
    is_prod = bool(getattr(kv, "is_kv_producer", False))
    is_cons = bool(getattr(kv, "is_kv_consumer", False))
    if role == "producer":
        if not (is_prod and not is_cons):
            return False
        expected_role = "kv_producer"
    else:
        if not (is_cons and not is_prod):
            return False
        expected_role = "kv_consumer"
    roles = [
        eff_role
        for name, _, eff_role in iter_configured_kv_connectors(kv)
        if name == "IluNixlPushConnector"
    ]
    return bool(roles) and all(r in (None, expected_role) for r in roles)


def cq_pd_consumer_dspark_flex_k_eligible(vllm_config: Any | None) -> bool:
    """Allow DSpark k in (1, 2, 3, 4, 5) on TG300 Push-PD ``kv_consumer`` unless opted out."""
    if vllm_config is None or not bool(settings.VLLM_ILU_DSV41_PD_DSPARK_FLEX_K):
        return False
    return is_tg300_push_pd_role(vllm_config, role="consumer")


def dspark_steps(config):
    parallel = getattr(config, "parallel_config", None)
    if (
        bool(settings.VLLM_ILU_DSV41_ALLOW_MTP3)
        and getattr(config, "kv_transfer_config", None) is None
        and getattr(parallel, "tensor_parallel_size", None) == 1
        and getattr(parallel, "pipeline_parallel_size", None) == 1
        and getattr(parallel, "data_parallel_size", None) == 8
        and getattr(parallel, "enable_expert_parallel", False)
    ):
        return (3, 5)
    return (1, 2, 3, 4, 5) if cq_pd_consumer_dspark_flex_k_eligible(config) else (5,)


def is_tg300_dp8_offload_producer(config: Any) -> bool:
    """Direct DP8/EP8 Offload prefill, with TP1 and PP1."""
    from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_config
    from vllm_iluvatar.ilu_util.arch import is_ivcore30

    if config is None:
        return False
    kv = getattr(config, "kv_transfer_config", None)
    parallel = getattr(config, "parallel_config", None)
    if kv is None or parallel is None:
        return False
    return (
        getattr(kv, "kv_connector", None) == "OffloadingConnector"
        and bool(getattr(kv, "is_kv_producer", False))
        and not bool(getattr(kv, "is_kv_consumer", False))
        and is_ivcore30()
        and is_ilu_dsv41_config(config)
        and bool(getattr(parallel, "enable_expert_parallel", False))
        and (
            getattr(parallel, "data_parallel_size", None),
            getattr(parallel, "tensor_parallel_size", None),
            getattr(parallel, "pipeline_parallel_size", None),
        )
        == (8, 1, 1)
    )


def cq_ep8_p2p_auto_eligible(vllm_config: Any | None) -> bool:
    """Default EP8 P2P/relay scope: TP1/PP1/EP8, V2, FULL_DECODE_ONLY,
    no ubatching/elastic-EP/EPLB, and five-token DSpark."""
    if vllm_config is None:
        return False
    from vllm.config.compilation import CUDAGraphMode

    parallel = getattr(vllm_config, "parallel_config", None)
    comp = getattr(vllm_config, "compilation_config", None)
    spec = getattr(vllm_config, "speculative_config", None)
    if parallel is None or comp is None or spec is None:
        return False
    return (
        bool(getattr(vllm_config, "use_v2_model_runner", False))
        and getattr(parallel, "data_parallel_size", None) == 8
        and getattr(parallel, "tensor_parallel_size", None) == 1
        and getattr(parallel, "pipeline_parallel_size", None) == 1
        and bool(getattr(parallel, "enable_expert_parallel", False))
        and not getattr(parallel, "use_ubatching", False)
        and not getattr(parallel, "enable_elastic_ep", False)
        and not getattr(parallel, "enable_eplb", False)
        and getattr(comp, "cudagraph_mode", None) == CUDAGraphMode.FULL_DECODE_ONLY
        and getattr(spec, "method", None) == "dspark"
        and getattr(spec, "num_speculative_tokens", None) == 5
    )
