# SPDX-License-Identifier: Apache-2.0
"""Unified role, hardware, topology, and operator-contract selection for ivcore11 DeepSeek V4.1."""

from __future__ import annotations

import json
import os
from pathlib import Path

from vllm.logger import init_logger

from vllm_iluvatar.envs import _ILU_CANONICAL_ONLY_ENV_VARS, _bool_reader

from .bs2 import (
    BS2_DIRECT_WOB_POST_ENV as BS2_DIRECT_WOB_POST_ENV,
)
from .bs2 import (
    BS2_DSPARK_IXMM_LL_DECODE_ENV,
    BS2_SCOPED_ENV_VARS,
    bs2_dspark_ixmm_ll_decode_enabled,
    bs2_enabled,
    register_bs2_compile_factors,
    validate_bs2_config,
)
from .bs2 import (
    BS2_ENABLED_ENV as BS2_ENABLED_ENV,
)
from .bs2 import (
    BS2_REPLICA_PLAN_ENV as BS2_REPLICA_PLAN_ENV,
)
from .bs2 import (
    BS2_ROUTER_CORE_HI_ENV as BS2_ROUTER_CORE_HI_ENV,
)
from .bs2 import (
    BS2_ROUTER_CORE_LO_ENV as BS2_ROUTER_CORE_LO_ENV,
)
from .bs2 import (
    BS2_ROUTER_CORE_MIN_K_ENV as BS2_ROUTER_CORE_MIN_K_ENV,
)
from .bs2 import (
    BS2_ROUTER_CORE_THRESH_ENV as BS2_ROUTER_CORE_THRESH_ENV,
)
from .bs2 import (
    BS2_ROUTER_DEEP_HI_ENV as BS2_ROUTER_DEEP_HI_ENV,
)
from .bs2 import (
    BS2_ROUTER_DEEP_LO_ENV as BS2_ROUTER_DEEP_LO_ENV,
)
from .bs2 import (
    BS2_ROUTER_DEEP_MIN_K_ENV as BS2_ROUTER_DEEP_MIN_K_ENV,
)
from .bs2 import (
    BS2_ROUTER_DEEP_THRESH_ENV as BS2_ROUTER_DEEP_THRESH_ENV,
)
from .bs2 import (
    BS2_ROUTER_MID_HI_ENV as BS2_ROUTER_MID_HI_ENV,
)
from .bs2 import (
    BS2_ROUTER_MID_LO_ENV as BS2_ROUTER_MID_LO_ENV,
)
from .bs2 import (
    BS2_ROUTER_MID_MIN_K_ENV as BS2_ROUTER_MID_MIN_K_ENV,
)
from .bs2 import (
    BS2_ROUTER_MID_THRESH_ENV as BS2_ROUTER_MID_THRESH_ENV,
)
from .bs2 import (
    BS2_SMEM_TOPP_ENV as BS2_SMEM_TOPP_ENV,
)

logger = init_logger(__name__)

# Feature sub-switches stay scoped to this module so vllm_iluvatar/envs.py
# exposes only the unified VLLM_ILU_DSV41_PERF gate and keeps default
# compile_factors() identical to origin/main when perf mode is disabled.
DSV41_DECODE_INDEXER_OPT_ENV = "VLLM_ILU_DSV41_DECODE_INDEXER_OPT"
dsv41_decode_indexer_opt_enabled = _bool_reader(DSV41_DECODE_INDEXER_OPT_ENV, "1")

DSV41_DECODE_ATTN_OPT_ENV = "VLLM_ILU_DSV41_DECODE_ATTN_OPT"
dsv41_decode_attn_opt_enabled = _bool_reader(DSV41_DECODE_ATTN_OPT_ENV, "1")

DSV41_DECODE_MHC_OPT_ENV = "VLLM_ILU_DSV41_DECODE_MHC_OPT"
dsv41_decode_mhc_opt_enabled = _bool_reader(DSV41_DECODE_MHC_OPT_ENV, "1")

DSV41_PREFILL_MOE_OPT_ENV = "VLLM_ILU_DSV41_PREFILL_MOE_OPT"
dsv41_prefill_moe_opt_enabled = _bool_reader(DSV41_PREFILL_MOE_OPT_ENV, "1")

DSV41_PREFILL_ATTN_OPT_ENV = "VLLM_ILU_DSV41_PREFILL_ATTN_OPT"
dsv41_prefill_attn_opt_enabled = _bool_reader(DSV41_PREFILL_ATTN_OPT_ENV, "1")

DSV41_PREFILL_INDEXER_OPT_ENV = "VLLM_ILU_DSV41_PREFILL_INDEXER_OPT"
dsv41_prefill_indexer_opt_enabled = _bool_reader(DSV41_PREFILL_INDEXER_OPT_ENV, "1")

DSV41_W8A8_GEMM_FORMAT_ENV = "VLLM_ILU_DSV41_W8A8_GEMM_FORMAT"

DSV41_ENGRAM_WKV_INT8_ENV = "VLLM_ILU_DSV41_ENGRAM_WKV_INT8"
dsv41_engram_wkv_int8_enabled = _bool_reader(DSV41_ENGRAM_WKV_INT8_ENV, "1")

# Switches declared by this perf module and registered dynamically during
# plugin model registration (before ``IluPlatform.validate_environ`` runs).
_DYNAMIC_SCOPED_ENV_VARS: tuple[str, ...] = (
    DSV41_W8A8_GEMM_FORMAT_ENV,
    DSV41_ENGRAM_WKV_INT8_ENV,
    *BS2_SCOPED_ENV_VARS,
)


def register_scoped_envs() -> None:
    """Register ivcore11 DeepSeek V4.1 scoped env vars before validate_environ."""
    from vllm_iluvatar import envs as ilu_envs

    ilu_envs.register_scoped_envs(_DYNAMIC_SCOPED_ENV_VARS)


DSV41_DECODE_KVMEM_CAL_ENV = "VLLM_ILU_DSV41_DECODE_KVMEM_CAL"
dsv41_decode_kvmem_cal_enabled = _bool_reader(DSV41_DECODE_KVMEM_CAL_ENV, "1")

DSV41_DECODE_STUB_VISION_ENV = "VLLM_ILU_DSV41_DECODE_STUB_VISION"
dsv41_decode_stub_vision_enabled = _bool_reader(DSV41_DECODE_STUB_VISION_ENV, "1")

DSV41_P21_HEADROOM_MIB_ENV = "VLLM_ILU_DSV41_P21_HEADROOM_MIB"
DSV41_P21_MIN_KV_MIB_ENV = "VLLM_ILU_DSV41_P21_MIN_KV_MIB"
DSV41_P21_FIRST_FREE_MIB_ENV = "VLLM_ILU_DSV41_P21_FIRST_FREE_MIB"
DSV41_P21_WARMED_FREE_MIB_ENV = "VLLM_ILU_DSV41_P21_WARMED_FREE_MIB"
DSV41_P21_WAIT_MS_ENV = "VLLM_ILU_DSV41_P21_WAIT_MS"
DSV41_P21_EARLY_VETO_ENV = "VLLM_ILU_DSV41_P21_EARLY_VETO"
DSV41_P21_CACHE_RECLAIM_ENV = "VLLM_ILU_DSV41_P21_CACHE_RECLAIM"
DSV41_P21_RECLAIM_COOLDOWN_ENV = "VLLM_ILU_DSV41_P21_RECLAIM_COOLDOWN"
DSV41_P21_PRODUCER_FULL_L20_ENV = "VLLM_ILU_DSV41_P21_PRODUCER_FULL_L20"
DSV41_P21_STEP_KV_ONLY_ENV = "VLLM_ILU_DSV41_P21_STEP_KV_ONLY"
DSV41_P21_DEBUG_GO_JSON_ENV = "VLLM_ILU_DSV41_P21_DEBUG_GO_JSON"
DSV41_P21_SHARED_DEADLINE_ENV = "VLLM_ILU_DSV41_P21_SHARED_DEADLINE"
DSV41_P21_PER_ENDPOINT_RECEIVER_ENV = "VLLM_ILU_DSV41_P21_PER_ENDPOINT_RECEIVER"
DSV41_P21_ENDPOINT_COOLDOWN_MS_ENV = "VLLM_ILU_DSV41_P21_ENDPOINT_COOLDOWN_MS"
DSV41_P21_WAIT_WINDOW_SIZE_ENV = "VLLM_ILU_DSV41_P21_WAIT_WINDOW_SIZE"
DSV41_P21_ALLOW_RUN_UUID_ROTATION_ENV = "VLLM_ILU_DSV41_P21_ALLOW_RUN_UUID_ROTATION"
DSV41_P21_PREFETCH_POLL_MS_ENV = "VLLM_ILU_DSV41_P21_PREFETCH_POLL_MS"
DSV41_P21_ENDPOINT_IDLE_SEC_ENV = "VLLM_ILU_DSV41_P21_ENDPOINT_IDLE_SEC"
DSV41_P21_UNAVAILABLE_MAX_ENV = "VLLM_ILU_DSV41_P21_UNAVAILABLE_MAX"

dsv41_p21_early_veto_enabled = _bool_reader(DSV41_P21_EARLY_VETO_ENV, "1")
dsv41_p21_cache_reclaim_enabled = _bool_reader(DSV41_P21_CACHE_RECLAIM_ENV, "1")
dsv41_p21_producer_full_l20_enabled = _bool_reader(DSV41_P21_PRODUCER_FULL_L20_ENV, "1")
dsv41_p21_step_kv_only_enabled = _bool_reader(DSV41_P21_STEP_KV_ONLY_ENV, "1")
dsv41_p21_debug_go_json_enabled = _bool_reader(DSV41_P21_DEBUG_GO_JSON_ENV, "0")
dsv41_p21_shared_deadline_enabled = _bool_reader(DSV41_P21_SHARED_DEADLINE_ENV, "1")
dsv41_p21_per_endpoint_receiver_enabled = _bool_reader(
    DSV41_P21_PER_ENDPOINT_RECEIVER_ENV, "1"
)
dsv41_p21_allow_run_uuid_rotation_enabled = _bool_reader(
    DSV41_P21_ALLOW_RUN_UUID_ROTATION_ENV, "1"
)


def _int_env(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning(
            "Invalid integer for %s=%r; using default %d", name, raw, default
        )
        return default
    return max(minimum, value)


def dsv41_p21_headroom_mib(tp_size: int = 1) -> int:
    """Return P21 HBM headroom reservation (MiB) for kv_consumer calibration.

    TP1 defaults to 896 MiB (gives >=1.47M min KV tokens > baseline 1.40M with
    zero preemptions while holding ~1.84 GiB post-ready / ~1.47 GiB inflight
    free HBM for >95% P21 GO). TP>=2 defaults to 1024 MiB (abundant KV capacity
    >=6.3M tokens while tripling post-ready free HBM to eliminate XID 47).
    Explicit ``VLLM_ILU_DSV41_P21_HEADROOM_MIB`` (including ``0`` for rollback)
    overrides both defaults.
    """
    default = 896 if int(tp_size) <= 1 else 1024
    return _int_env(DSV41_P21_HEADROOM_MIB_ENV, default, minimum=0)


def dsv41_p21_min_kv_mib() -> int:
    return _int_env(DSV41_P21_MIN_KV_MIB_ENV, 1640, minimum=0)


def dsv41_p21_first_free_mib() -> int:
    return _int_env(DSV41_P21_FIRST_FREE_MIB_ENV, 1536, minimum=0)


def dsv41_p21_warmed_free_mib() -> int:
    return _int_env(DSV41_P21_WARMED_FREE_MIB_ENV, 1024, minimum=0)


def dsv41_p21_wait_ms() -> int:
    return _int_env(DSV41_P21_WAIT_MS_ENV, 120, minimum=0)


def dsv41_p21_reclaim_cooldown() -> int:
    return _int_env(DSV41_P21_RECLAIM_COOLDOWN_ENV, 64, minimum=1)


def dsv41_p21_endpoint_cooldown_ms() -> int:
    return _int_env(DSV41_P21_ENDPOINT_COOLDOWN_MS_ENV, 500, minimum=0)


def dsv41_p21_wait_window_size() -> int:
    return _int_env(DSV41_P21_WAIT_WINDOW_SIZE_ENV, 4096, minimum=64)


def dsv41_p21_prefetch_poll_ms() -> int:
    return _int_env(DSV41_P21_PREFETCH_POLL_MS_ENV, 20, minimum=0)


def dsv41_p21_endpoint_idle_sec() -> int:
    return _int_env(DSV41_P21_ENDPOINT_IDLE_SEC_ENV, 300, minimum=0)


def dsv41_p21_unavailable_max() -> int:
    return _int_env(DSV41_P21_UNAVAILABLE_MAX_ENV, 4096, minimum=64)


def _kv_extra_flag_is_true(
    extra: object, key: str, *, connector_name: str | None = None
) -> bool:
    """Return True if ``key`` is explicitly True on top-level or a MultiConnector child."""
    if not isinstance(extra, dict):
        return False
    if key in extra:
        return extra[key] is True
    if connector_name != "MultiConnector":
        return False
    connectors = extra.get("connectors")
    if isinstance(connectors, (list, tuple)):
        for sub in connectors:
            if not isinstance(sub, dict):
                continue
            sub_extra = sub.get("kv_connector_extra_config")
            sub_name = sub.get("kv_connector")
            if _kv_extra_flag_is_true(sub_extra, key, connector_name=sub_name):
                return True
    return False


def should_offload_decode_vision(vllm_config) -> bool:
    """Return True iff kv_consumer should offload the vision tower to CPU RAM.

    Keeps full multimodal support (including SWA bounded replay of images like
    hato.jpg and startup encoder profiling) while freeing ~974.5 MiB/card of
    idle GPU HBM on TP1 (~487 MiB/card on TP2) when
    ``mm_encoder_on_prefill_only=true`` and ``VLLM_ILU_DSV41_DECODE_STUB_VISION=1``.
    """
    if not dsv41_decode_stub_vision_enabled():
        return False
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if transfer is None or getattr(transfer, "kv_role", None) != "kv_consumer":
        return False
    extra = getattr(transfer, "kv_connector_extra_config", None) or {}
    connector_name = getattr(transfer, "kv_connector", None)
    if not _kv_extra_flag_is_true(
        extra, "mm_encoder_on_prefill_only", connector_name=connector_name
    ):
        return False
    model_cfg = getattr(vllm_config, "model_config", None)
    mm_cfg = getattr(model_cfg, "multimodal_config", None)
    return not (mm_cfg is not None and mm_cfg.get_limit_per_prompt("image") == 0)


_IGNORED_MHC_SCOPES: list[dict] = []

PREFILL_TARGET_TOPOLOGIES_501: tuple[tuple[int, int, int], ...] = ((1, 8, 1),)
DECODE_TARGET_TOPOLOGIES_501: tuple[tuple[int, int, int], ...] = (
    (1, 1, 16),
    (2, 1, 8),
)


def _topology_tuple(config) -> tuple[int, int, int] | None:
    parallel = getattr(config, "parallel_config", None)
    if parallel is None:
        return None
    return (
        parallel.tensor_parallel_size,
        parallel.pipeline_parallel_size,
        parallel.data_parallel_size,
    )


def _is_v41_backbone_hf_config(hf_cfg) -> bool:
    if hf_cfg is None:
        return False
    return bool(
        getattr(hf_cfg, "n_routed_experts", None) == 384
        and getattr(hf_cfg, "num_experts_per_tok", None) == 6
        and getattr(hf_cfg, "hidden_size", None) == 5120
        and getattr(hf_cfg, "moe_intermediate_size", None) == 2304
        and getattr(hf_cfg, "n_shared_experts", None) == 1
        and getattr(hf_cfg, "swiglu_limit", None) == 10
    )


def _record_ignored_mhc_scope(
    *,
    prefix: str,
    role: str | None,
    topo: tuple[int, int, int] | None,
    n_routed_experts: int | None,
    hc_mult: int | None,
    layer_idx: int | None,
) -> None:
    if not os.environ.get("VLLM_ILU_DSV41_DECODE_MHC_ATTEST_DIR", "").strip():
        return
    if len(_IGNORED_MHC_SCOPES) < 64:
        _IGNORED_MHC_SCOPES.append(
            {
                "prefix": prefix,
                "role": role,
                "topology": list(topo) if topo is not None else None,
                "n_routed_experts": n_routed_experts,
                "hc_mult": hc_mult,
                "layer_idx": layer_idx,
            }
        )


def is_producer(config) -> bool:
    transfer = getattr(config, "kv_transfer_config", None)
    return transfer is not None and transfer.kv_role == "kv_producer"


def is_prefill_target_501_config(
    config,
    *,
    topologies: tuple[tuple[int, int, int], ...] = PREFILL_TARGET_TOPOLOGIES_501,
) -> bool:
    """Return True iff ``config`` is an ivcore11 V4.1 target kv_producer on TP1xPP8."""
    from vllm_iluvatar.ilu_util.arch import is_ivcore11

    transfer = getattr(config, "kv_transfer_config", None)
    parallel = getattr(config, "parallel_config", None)
    if (
        transfer is None
        or parallel is None
        or transfer.kv_role != "kv_producer"
        or not getattr(parallel, "enable_expert_parallel", False)
        or getattr(parallel, "use_ubatching", False)
        or getattr(parallel, "enable_eplb", False)
    ):
        return False
    topo = _topology_tuple(config)
    if topo not in topologies or not is_ivcore11():
        return False
    model_cfg = getattr(config, "model_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None)
    return _is_v41_backbone_hf_config(hf_cfg)


def is_decode_target_501_config(
    config,
    *,
    topologies: tuple[tuple[int, int, int], ...] = DECODE_TARGET_TOPOLOGIES_501,
) -> bool:
    """Return True iff ``config`` is an ivcore11 V4.1 target kv_consumer on an enabled EP16 topology."""
    from vllm_iluvatar.ilu_util.arch import is_ivcore11

    transfer = getattr(config, "kv_transfer_config", None)
    parallel = getattr(config, "parallel_config", None)
    if (
        transfer is None
        or parallel is None
        or transfer.kv_role != "kv_consumer"
        or not getattr(parallel, "enable_expert_parallel", False)
        or getattr(parallel, "use_ubatching", False)
        or getattr(parallel, "enable_eplb", False)
    ):
        return False
    topo = _topology_tuple(config)
    if topo not in topologies or not is_ivcore11():
        return False
    model_cfg = getattr(config, "model_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None)
    return _is_v41_backbone_hf_config(hf_cfg)


def decode_ll_requested(all2all_backend) -> bool:
    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
        _DECODE_EP_BACKEND,
    )

    return (_DECODE_EP_BACKEND or all2all_backend) == "deepep_low_latency"


def decode_ll_uses_nvsm() -> bool:
    from vllm_iluvatar.distributed.device_communicators.all2all import DISABLE_DEEPEP

    return DISABLE_DEEPEP


def should_use_decode_ixmm_ll(config, prefix: str, hf_config) -> bool:
    """Return True iff target Decode backbone routes through IXMM LL decode."""
    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
        is_target_backbone_moe_layer,
    )

    if (
        not is_decode_target_501_config(config)
        or getattr(hf_config, "n_routed_experts", None) != 384
        or not is_target_backbone_moe_layer(prefix, hf_config)
    ):
        return False
    backend = getattr(config.parallel_config, "all2all_backend", None)
    return bool(
        decode_ll_requested(backend)
        and decode_ll_uses_nvsm()
        and ilu_envs.VLLM_ILU_V41_IXMM_LL_DECODE
    )


def should_bind_decode_indexer_501(config, prefix: str, hf_config) -> bool:
    """Gate VLLM_ILU_DSV41_DECODE_INDEXER_OPT strictly to target Decode backbone."""
    from vllm.model_executor.models.utils import extract_layer_index

    if bs2_enabled() or not dsv41_decode_indexer_opt_enabled():
        return False

    try:
        layer_idx = extract_layer_index(prefix)
    except Exception:
        layer_idx = -1
    num_layers = int(getattr(hf_config, "num_hidden_layers", 0) or 0)

    if (
        not is_decode_target_501_config(config)
        or getattr(hf_config, "n_routed_experts", None) != 384
        or not (0 <= layer_idx < num_layers)
    ):
        role = getattr(getattr(config, "kv_transfer_config", None), "kv_role", None)
        topo = _topology_tuple(config)
        logger.info_once(
            "Ignoring %s on non-target Indexer scope (role=%s, topology=%s, "
            "n_routed_experts=%s, prefix=%s); keeping existing Indexer path.",
            DSV41_DECODE_INDEXER_OPT_ENV,
            role,
            topo,
            getattr(hf_config, "n_routed_experts", None),
            prefix,
        )
        return False
    return True


def is_decode_consumer_501_config(
    config,
    *,
    topologies: tuple[tuple[int, int, int], ...] = DECODE_TARGET_TOPOLOGIES_501,
) -> bool:
    """Return True iff ``config`` is an ivcore11 EP16 V4.1 kv_consumer (target or DSpark draft)."""
    from vllm_iluvatar.ilu_util.arch import is_ivcore11

    transfer = getattr(config, "kv_transfer_config", None)
    parallel = getattr(config, "parallel_config", None)
    if (
        transfer is None
        or parallel is None
        or transfer.kv_role != "kv_consumer"
        or not getattr(parallel, "enable_expert_parallel", False)
        or getattr(parallel, "use_ubatching", False)
        or getattr(parallel, "enable_eplb", False)
    ):
        return False
    topo = _topology_tuple(config)
    if topo not in topologies or not is_ivcore11():
        return False
    model_cfg = getattr(config, "model_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None)
    if hf_cfg is None:
        return False
    allowed_experts = {384}
    draft_experts = getattr(hf_cfg, "dspark_n_routed_experts", None)
    if draft_experts is not None:
        allowed_experts.add(int(draft_experts))
    return bool(
        getattr(hf_cfg, "n_routed_experts", None) in allowed_experts
        and getattr(hf_cfg, "hidden_size", None) == 5120
        and getattr(hf_cfg, "moe_intermediate_size", None) == 2304
        and getattr(hf_cfg, "n_shared_experts", None) == 1
        and getattr(hf_cfg, "swiglu_limit", None) == 10
    )


def should_bind_decode_attn_501(config, prefix: str, hf_config) -> bool:
    """Gate VLLM_ILU_DSV41_DECODE_ATTN_OPT strictly to target Decode backbone."""
    from vllm.model_executor.models.utils import extract_layer_index

    if bs2_enabled() or not dsv41_decode_attn_opt_enabled():
        return False

    try:
        layer_idx = extract_layer_index(prefix)
    except Exception:
        layer_idx = -1
    num_layers = int(getattr(hf_config, "num_hidden_layers", 0) or 0)

    num_dspark = int(getattr(hf_config, "num_nextn_predict_layers", 0) or 0)
    if (
        not is_decode_target_501_config(config)
        or getattr(hf_config, "n_routed_experts", None) != 384
        or not (0 <= layer_idx < num_layers)
    ):
        if is_decode_consumer_501_config(config) and (
            num_layers <= layer_idx < num_layers + num_dspark
        ):
            logger.info_once(
                "Enabled CoreX 5.0.1 DSpark draft small-M wq_b optimization (keeping 5.0.1 pure-SWA window reader)."
            )
            return False
        role = getattr(getattr(config, "kv_transfer_config", None), "kv_role", None)
        topo = _topology_tuple(config)
        logger.info_once(
            "Ignoring %s on non-target Attention scope (role=%s, topology=%s, "
            "n_routed_experts=%s, prefix=%s); keeping existing Attention path.",
            DSV41_DECODE_ATTN_OPT_ENV,
            role,
            topo,
            getattr(hf_config, "n_routed_experts", None),
            prefix,
        )
        return False
    logger.info_once(
        "Enabled CoreX 5.0.1 target Decode Attention optimization (dsv41_ops Reader + Restore + small-M wq_b)."
    )
    return True


def should_bind_decode_wqb_501(config, prefix: str, hf_config) -> bool:
    """Gate dsv41_ops small-M wq_b projection to kv_consumer (target + DSpark draft)."""
    from vllm.model_executor.models.utils import extract_layer_index

    if bs2_enabled() or not dsv41_decode_attn_opt_enabled():
        return False

    try:
        layer_idx = extract_layer_index(prefix)
    except Exception:
        layer_idx = -1
    num_layers = int(getattr(hf_config, "num_hidden_layers", 0) or 0)
    num_dspark = int(getattr(hf_config, "num_nextn_predict_layers", 0) or 0)
    return bool(
        is_decode_consumer_501_config(config)
        and (0 <= layer_idx < num_layers + num_dspark)
    )


def should_bind_decode_mhc_501(config, prefix: str, hf_config) -> bool:
    """Gate VLLM_ILU_DSV41_DECODE_MHC_OPT strictly to target Decode backbone layers."""
    from vllm.model_executor.models.utils import extract_layer_index

    if bs2_enabled() or not dsv41_decode_mhc_opt_enabled():
        return False

    try:
        layer_idx = extract_layer_index(prefix)
    except Exception:
        layer_idx = -1
    num_layers = int(getattr(hf_config, "num_hidden_layers", 0) or 0)
    n_routed = getattr(hf_config, "n_routed_experts", None)
    hc_mult = getattr(hf_config, "hc_mult", None)

    if (
        not is_decode_target_501_config(config)
        or n_routed != 384
        or hc_mult != 4
        or not (0 <= layer_idx < num_layers)
    ):
        role = getattr(getattr(config, "kv_transfer_config", None), "kv_role", None)
        topo = _topology_tuple(config)
        _record_ignored_mhc_scope(
            prefix=prefix,
            role=role,
            topo=topo,
            n_routed_experts=n_routed,
            hc_mult=hc_mult,
            layer_idx=layer_idx,
        )
        logger.info_once(
            "Ignoring %s on non-target mHC scope (role=%s, topology=%s, "
            "n_routed_experts=%s, hc_mult=%s, prefix=%s); keeping IxFormer mHC path.",
            DSV41_DECODE_MHC_OPT_ENV,
            role,
            topo,
            n_routed,
            hc_mult,
            prefix,
        )
        return False
    logger.info_once(
        "Enabled CoreX 5.0.1 target Decode mHC optimization (dsv41_kernels.ivcore11.mhc)."
    )
    return True


def should_bind_decode_mhc_501_model(config, hf_config, prefix: str = "") -> bool:
    """Gate model-level hc_post/hc_pre strictly to target Decode backbone."""

    if bs2_enabled() or not dsv41_decode_mhc_opt_enabled():
        return False

    n_routed = getattr(hf_config, "n_routed_experts", None)
    hc_mult = getattr(hf_config, "hc_mult", None)
    if not is_decode_target_501_config(config) or n_routed != 384 or hc_mult != 4:
        role = getattr(getattr(config, "kv_transfer_config", None), "kv_role", None)
        topo = _topology_tuple(config)
        _record_ignored_mhc_scope(
            prefix=prefix or "model",
            role=role,
            topo=topo,
            n_routed_experts=n_routed,
            hc_mult=hc_mult,
            layer_idx=None,
        )
        logger.info_once(
            "Ignoring %s on non-target model mHC scope (role=%s, topology=%s, "
            "n_routed_experts=%s, hc_mult=%s, prefix=%s); keeping IxFormer mHC path.",
            DSV41_DECODE_MHC_OPT_ENV,
            role,
            topo,
            n_routed,
            hc_mult,
            prefix or "model",
        )
        return False
    return True


def should_bind_prefill_moe_501(config, prefix: str, hf_config) -> bool:
    """Gate VLLM_ILU_DSV41_PREFILL_MOE_OPT strictly to target Prefill backbone."""

    if not dsv41_prefill_moe_opt_enabled():
        return False

    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
        is_target_backbone_moe_layer,
    )

    if (
        not is_prefill_target_501_config(config)
        or getattr(hf_config, "n_routed_experts", None) != 384
        or not is_target_backbone_moe_layer(prefix, hf_config)
    ):
        if os.environ.get(DSV41_PREFILL_MOE_OPT_ENV) is not None:
            role = getattr(getattr(config, "kv_transfer_config", None), "kv_role", None)
            topo = _topology_tuple(config)
            logger.info_once(
                "Ignoring %s=1 on non-target Prefill MoE scope (role=%s, topology=%s, "
                "n_routed_experts=%s, prefix=%s); keeping existing MoE path.",
                DSV41_PREFILL_MOE_OPT_ENV,
                role,
                topo,
                getattr(hf_config, "n_routed_experts", None),
                prefix,
            )
        return False
    return True


def resolve_moe_role_backend(config, prefix: str, hf_config) -> str:
    """Unified MoE backend dispatcher across kv_producer and kv_consumer.

    Target kv_producer TP1xPP8 uses ``prefill_moe_501`` by default (falling back
    to ``ixinfer_w4a8_tn_v2`` when ``VLLM_ILU_DSV41_PREFILL_MOE_OPT=0``), while
    target kv_consumer uses ``ixmm_ll_decode``.
    """
    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
        is_target_backbone_moe_layer,
    )

    if should_use_decode_ixmm_ll(config, prefix, hf_config):
        return "ixmm_ll_decode"
    if should_bind_prefill_moe_501(config, prefix, hf_config):
        return "prefill_moe_501"
    if (
        is_prefill_target_501_config(config)
        and getattr(hf_config, "n_routed_experts", None) == 384
        and is_target_backbone_moe_layer(prefix, hf_config)
    ):
        return "ixinfer_w4a8_tn_v2"
    return "default_moe"


def should_bind_prefill_indexer_501(config, prefix: str, hf_config) -> bool:
    """Gate VLLM_ILU_DSV41_PREFILL_INDEXER_OPT strictly to target Prefill backbone."""
    from vllm.model_executor.models.utils import extract_layer_index

    if not dsv41_prefill_indexer_opt_enabled():
        return False

    try:
        layer_idx = extract_layer_index(prefix)
    except Exception:
        layer_idx = -1
    num_layers = int(getattr(hf_config, "num_hidden_layers", 0) or 0)

    if (
        not is_prefill_target_501_config(config)
        or getattr(hf_config, "n_routed_experts", None) != 384
        or not (0 <= layer_idx < num_layers)
    ):
        if os.environ.get(DSV41_PREFILL_INDEXER_OPT_ENV) is not None:
            role = getattr(getattr(config, "kv_transfer_config", None), "kv_role", None)
            topo = _topology_tuple(config)
            logger.info_once(
                "Ignoring %s=1 on non-target Prefill Indexer scope (role=%s, "
                "topology=%s, n_routed_experts=%s, prefix=%s); keeping existing "
                "Indexer path.",
                DSV41_PREFILL_INDEXER_OPT_ENV,
                role,
                topo,
                getattr(hf_config, "n_routed_experts", None),
                prefix,
            )
        return False
    logger.info_once(
        "Enabled CoreX 5.0.1 target Prefill Indexer optimization "
        "(shape-dispatched dsv41_kernels.ivcore11.sparse_indexer)."
    )
    return True


def resolve_indexer_role_backend(config, prefix: str, hf_config) -> str:
    """Unified Sparse Indexer backend dispatcher across kv_producer and kv_consumer."""
    from vllm.model_executor.models.utils import extract_layer_index

    if should_bind_decode_indexer_501(config, prefix, hf_config):
        return "decode_indexer_501"
    if should_bind_prefill_indexer_501(config, prefix, hf_config):
        return "prefill_indexer_501"
    try:
        layer_idx = extract_layer_index(prefix)
    except Exception:
        layer_idx = -1
    num_layers = int(getattr(hf_config, "num_hidden_layers", 0) or 0)
    if is_prefill_target_501_config(config) and (0 <= layer_idx < num_layers):
        return "ixformer_split_int8"
    return "ixformer_split_int8"


def should_bind_prefill_attn_501(config, prefix: str, hf_config) -> bool:
    """Gate VLLM_ILU_DSV41_PREFILL_ATTN_OPT strictly to target Prefill backbone."""
    from vllm.model_executor.models.utils import extract_layer_index

    if not dsv41_prefill_attn_opt_enabled():
        return False

    try:
        layer_idx = extract_layer_index(prefix)
    except Exception:
        layer_idx = -1
    num_layers = int(getattr(hf_config, "num_hidden_layers", 0) or 0)

    if (
        not is_prefill_target_501_config(config)
        or getattr(hf_config, "n_routed_experts", None) != 384
        or not (0 <= layer_idx < num_layers)
    ):
        if os.environ.get(DSV41_PREFILL_ATTN_OPT_ENV) is not None:
            role = getattr(getattr(config, "kv_transfer_config", None), "kv_role", None)
            topo = _topology_tuple(config)
            logger.info_once(
                "Ignoring %s=1 on non-target Prefill Attention scope (role=%s, "
                "topology=%s, n_routed_experts=%s, prefix=%s); keeping existing "
                "Attention path.",
                DSV41_PREFILL_ATTN_OPT_ENV,
                role,
                topo,
                getattr(hf_config, "n_routed_experts", None),
                prefix,
            )
        return False
    logger.info_once(
        "Enabled CoreX 5.0.1 target Prefill Attention optimization "
        "(dsv41_ops Compact/Restore + 32-bit shared-word MLA Prefill Reader)."
    )
    return True


def resolve_attn_role_backend(config, prefix: str, hf_config) -> tuple[str, bool]:
    """Unified Attention backend dispatcher returning ``(reader_mode, use_dsv_wqb)``."""
    from vllm.model_executor.models.utils import extract_layer_index

    use_decode_attn = should_bind_decode_attn_501(config, prefix, hf_config)
    use_wqb = should_bind_decode_wqb_501(config, prefix, hf_config)
    if use_decode_attn:
        return "decode_attn_501", use_wqb
    if should_bind_prefill_attn_501(config, prefix, hf_config):
        return "prefill_attn_501", False
    try:
        layer_idx = extract_layer_index(prefix)
    except Exception:
        layer_idx = -1
    num_layers = int(getattr(hf_config, "num_hidden_layers", 0) or 0)
    if is_prefill_target_501_config(config) and (0 <= layer_idx < num_layers):
        return "ixformer_compact_mla", False
    return "ixformer_mla", use_wqb


def dsv41_w8a8_gemm_format() -> str | None:
    """Return explicit W8A8 weight layout ('NN' or 'TN') for DeepSeek V4.1 ivcore11, or None ('auto')."""
    raw = (os.environ.get(DSV41_W8A8_GEMM_FORMAT_ENV) or "").strip().upper()
    if not raw or raw == "AUTO":
        return None
    if raw in ("NN", "TN"):
        return raw
    raise ValueError(
        f"Invalid {DSV41_W8A8_GEMM_FORMAT_ENV}={raw!r}; expected 'auto', 'NN', or 'TN'"
    )


def apply_w8a8_gemm_format(module) -> int:
    """Apply explicit W8A8 layout override to all INT8 linear/grouped-BMM submodules."""
    fmt = dsv41_w8a8_gemm_format()
    if fmt is None:
        return 0
    from vllm_iluvatar.model_executor.layers.quantization.backends.grouped_bmm.deepseek_v4_wo_a import (
        IluV4W8A8BMMLinearMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.w8a8.linear import (
        is_ilu_w8a8_int8_scheme,
    )

    updated = 0
    for sub in module.modules():
        scheme = getattr(sub, "scheme", None)
        if is_ilu_w8a8_int8_scheme(scheme):
            scheme.format_override = fmt
            updated += 1
        qmethod = getattr(sub, "quant_method", None)
        if isinstance(qmethod, IluV4W8A8BMMLinearMethod):
            qmethod.gemm_format = fmt
            updated += 1
    return updated


def resolve_mhc_role_backend(
    config,
    prefix: str,
    hf_config,
    *,
    model_level: bool = False,
) -> str:
    """Unified mHC backend dispatcher across kv_producer and kv_consumer."""
    if model_level:
        if should_bind_decode_mhc_501_model(config, hf_config, prefix=prefix):
            return "decode_mhc_501"
    elif should_bind_decode_mhc_501(config, prefix, hf_config):
        return "decode_mhc_501"
    return "ixformer_mhc"


def log_role_backend_summary(config, hf_config, prefix: str = "language_model") -> dict:
    """Log unified role/topology/backend resolution once per worker at model init."""
    role = getattr(getattr(config, "kv_transfer_config", None), "kv_role", None)
    topo = _topology_tuple(config)
    sample_moe_prefix = f"{prefix}.model.layers.1.ffn"
    sample_attn_prefix = f"{prefix}.model.layers.1.attn"
    sample_layer_prefix = f"{prefix}.model.layers.1"
    moe_mode = resolve_moe_role_backend(config, sample_moe_prefix, hf_config)
    attn_mode, wqb_opt = resolve_attn_role_backend(
        config, sample_attn_prefix, hf_config
    )
    idx_mode = resolve_indexer_role_backend(config, sample_attn_prefix, hf_config)
    mhc_mode = resolve_mhc_role_backend(config, sample_layer_prefix, hf_config)
    w8a8_fmt = dsv41_w8a8_gemm_format() or "auto"
    engram_wkv_int8 = dsv41_engram_wkv_int8_enabled()
    summary = {
        "pid": os.getpid(),
        "role": role,
        "topology": list(topo) if topo is not None else None,
        "moe_backend": moe_mode,
        "attn_backend": attn_mode,
        "wqb_small_m_opt": wqb_opt,
        "indexer_backend": idx_mode,
        "mhc_backend": mhc_mode,
        "w8a8_gemm_format": w8a8_fmt,
        "engram_wkv_int8": engram_wkv_int8,
    }
    logger.info_once(
        "DeepSeek V4.1 ivcore11 dispatch: role=%s, topology=%s, "
        "moe=%s, attn=%s (wqb_opt=%s), indexer=%s, mhc=%s, "
        "w8a8_gemm_format=%s, engram_wkv_int8=%s",
        role,
        topo,
        moe_mode,
        attn_mode,
        wqb_opt,
        idx_mode,
        mhc_mode,
        w8a8_fmt,
        engram_wkv_int8,
    )
    attest_dir = os.environ.get("VLLM_ILU_DSV41_PREFILL_ATTEST_DIR", "").strip()
    if attest_dir:
        out_dir = Path(attest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"role-dispatch-pid{os.getpid()}.json"
        out_file.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def register_compile_factor(config=None) -> None:
    # The registry is process-wide. Add the cache factor only in workers that
    # construct this target or draft, before either model compiles its graphs.
    # Register all target Decode sub-switch readers (whether True or False) so
    # unset == "=1" shares the exact same cache key while any "=0" override
    # produces a distinct compile-cache hash across all 16 switch combinations.
    from vllm import envs

    envs.environment_variables.setdefault(
        "VLLM_ILU_DSV41_PERF",
        _ILU_CANONICAL_ONLY_ENV_VARS["VLLM_ILU_DSV41_PERF"],
    )
    if os.environ.get(DSV41_PREFILL_MOE_OPT_ENV) is not None and (
        config is None or is_prefill_target_501_config(config)
    ):
        envs.environment_variables[DSV41_PREFILL_MOE_OPT_ENV] = (
            dsv41_prefill_moe_opt_enabled
        )
    if os.environ.get(DSV41_PREFILL_ATTN_OPT_ENV) is not None and (
        config is None or is_prefill_target_501_config(config)
    ):
        envs.environment_variables[DSV41_PREFILL_ATTN_OPT_ENV] = (
            dsv41_prefill_attn_opt_enabled
        )
    if os.environ.get(DSV41_PREFILL_INDEXER_OPT_ENV) is not None and (
        config is None or is_prefill_target_501_config(config)
    ):
        envs.environment_variables[DSV41_PREFILL_INDEXER_OPT_ENV] = (
            dsv41_prefill_indexer_opt_enabled
        )
    if os.environ.get(DSV41_W8A8_GEMM_FORMAT_ENV) is not None:
        envs.environment_variables[DSV41_W8A8_GEMM_FORMAT_ENV] = dsv41_w8a8_gemm_format
    if os.environ.get(DSV41_ENGRAM_WKV_INT8_ENV) is not None:
        envs.environment_variables[DSV41_ENGRAM_WKV_INT8_ENV] = (
            dsv41_engram_wkv_int8_enabled
        )
    if config is None or is_decode_target_501_config(config):
        envs.environment_variables[DSV41_DECODE_INDEXER_OPT_ENV] = (
            dsv41_decode_indexer_opt_enabled
        )
        if config is None or (
            getattr(config.model_config.hf_config, "hc_mult", None) == 4
        ):
            envs.environment_variables[DSV41_DECODE_MHC_OPT_ENV] = (
                dsv41_decode_mhc_opt_enabled
            )
    if config is None or is_decode_consumer_501_config(config):
        envs.environment_variables[DSV41_DECODE_ATTN_OPT_ENV] = (
            dsv41_decode_attn_opt_enabled
        )
    if os.environ.get(BS2_DSPARK_IXMM_LL_DECODE_ENV) is not None:
        envs.environment_variables[BS2_DSPARK_IXMM_LL_DECODE_ENV] = (
            bs2_dspark_ixmm_ll_decode_enabled
        )
    if bs2_enabled():
        register_bs2_compile_factors()


def validate_target(config) -> None:
    transfer = config.kv_transfer_config
    parallel = config.parallel_config
    topology = (
        parallel.tensor_parallel_size,
        parallel.pipeline_parallel_size,
        parallel.data_parallel_size,
    )
    expected = ((1, 8, 1),) if is_producer(config) else ((1, 1, 16), (2, 1, 8))
    if (
        transfer is None
        or transfer.kv_role not in ("kv_producer", "kv_consumer")
        or topology not in expected
        or not parallel.enable_expert_parallel
    ):
        raise ValueError(
            f"DeepSeek V4.1 ivcore11 performance mode requires PP8 prefill or EP16 decode, got {topology}"
        )
    from vllm_iluvatar.models.deepseek_v41.compressed_kv import main_kv_format
    from vllm_iluvatar.models.deepseek_v41.indexer_kv import indexer_kv_layout
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import indexer_kv_dtype

    worker_format = main_kv_format()
    if (
        worker_format is None
        or worker_format.name != compressed_format().name
        or indexer_kv_layout() != "split"
        or indexer_kv_dtype() != "int8"
    ):
        raise ValueError(
            "DeepSeek V4.1 ivcore11 performance mode requires I4G32 main KV and split INT8 indexer KV"
        )
    if config.cache_config.cache_dtype != "bfloat16":
        raise ValueError(
            "DeepSeek V4.1 ivcore11 performance mode requires BF16 KV cache"
        )
    if bs2_enabled():
        validate_bs2_config(config, is_draft=False)


def compressed_format():
    from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_format import (
        resolve_quant_format,
    )

    return resolve_quant_format("i4g32")
