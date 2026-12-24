# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) BS2 decode fast-path package scoped under ``perf.ivcore11``.

Activated strictly when ``VLLM_ILU_DSV41_PERF=1`` AND
``VLLM_ILU_DSV41_IVCORE11_BS2=1`` on ``ivcore11`` (TP=2, PP=1, DP=8, EP=16).
"""

from __future__ import annotations

from typing import Any

from vllm.logger import init_logger

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.envs import _bool_reader, _float_reader, _int_reader, _str_reader
from vllm_iluvatar.ilu_util.arch import is_ivcore11

logger = init_logger(__name__)

# All BS2 sub-switches are registered dynamically via perf/ivcore11/config.py
# (before IluPlatform.validate_environ runs) so vllm_iluvatar/envs.py stays
# untouched and default compile_factors() is unchanged when PERF=0.
BS2_ENABLED_ENV = "VLLM_ILU_DSV41_IVCORE11_BS2"
BS2_DSPARK_IXMM_LL_DECODE_ENV = "VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK"
BS2_DIRECT_WOB_POST_ENV = "VLLM_ILU_DSV41_IVCORE11_DIRECT_WOB_POST"
BS2_SMEM_TOPP_ENV = "VLLM_ILU_DSV41_IVCORE11_SMEM_TOPP"
BS2_REPLICA_PLAN_ENV = "VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN"

BS2_ROUTER_CORE_MIN_K_ENV = "VLLM_ILU_DSV41_ROUTER_CORE_MIN_K"
BS2_ROUTER_CORE_THRESH_ENV = "VLLM_ILU_DSV41_ROUTER_CORE_THRESH"
BS2_ROUTER_CORE_LO_ENV = "VLLM_ILU_DSV41_ROUTER_CORE_LO"
BS2_ROUTER_CORE_HI_ENV = "VLLM_ILU_DSV41_ROUTER_CORE_HI"

BS2_ROUTER_DEEP_MIN_K_ENV = "VLLM_ILU_DSV41_ROUTER_DEEP_MIN_K"
BS2_ROUTER_DEEP_THRESH_ENV = "VLLM_ILU_DSV41_ROUTER_DEEP_THRESH"
BS2_ROUTER_DEEP_LO_ENV = "VLLM_ILU_DSV41_ROUTER_DEEP_LO"
BS2_ROUTER_DEEP_HI_ENV = "VLLM_ILU_DSV41_ROUTER_DEEP_HI"

BS2_ROUTER_MID_MIN_K_ENV = "VLLM_ILU_DSV41_ROUTER_MID_MIN_K"
BS2_ROUTER_MID_THRESH_ENV = "VLLM_ILU_DSV41_ROUTER_MID_THRESH"
BS2_ROUTER_MID_LO_ENV = "VLLM_ILU_DSV41_ROUTER_MID_LO"
BS2_ROUTER_MID_HI_ENV = "VLLM_ILU_DSV41_ROUTER_MID_HI"

BS2_SCOPED_ENV_VARS: tuple[str, ...] = (
    BS2_DSPARK_IXMM_LL_DECODE_ENV,
    BS2_ENABLED_ENV,
    BS2_DIRECT_WOB_POST_ENV,
    BS2_SMEM_TOPP_ENV,
    BS2_REPLICA_PLAN_ENV,
    BS2_ROUTER_CORE_MIN_K_ENV,
    BS2_ROUTER_CORE_THRESH_ENV,
    BS2_ROUTER_CORE_LO_ENV,
    BS2_ROUTER_CORE_HI_ENV,
    BS2_ROUTER_DEEP_MIN_K_ENV,
    BS2_ROUTER_DEEP_THRESH_ENV,
    BS2_ROUTER_DEEP_LO_ENV,
    BS2_ROUTER_DEEP_HI_ENV,
    BS2_ROUTER_MID_MIN_K_ENV,
    BS2_ROUTER_MID_THRESH_ENV,
    BS2_ROUTER_MID_LO_ENV,
    BS2_ROUTER_MID_HI_ENV,
)

_bs2_requested = _bool_reader(BS2_ENABLED_ENV, "0")
bs2_dspark_ixmm_ll_decode_enabled = _bool_reader(BS2_DSPARK_IXMM_LL_DECODE_ENV, "0")
bs2_direct_wob_post_enabled = _bool_reader(BS2_DIRECT_WOB_POST_ENV, "1")
bs2_smem_topp_enabled = _bool_reader(BS2_SMEM_TOPP_ENV, "1")
bs2_replica_plan_path = _str_reader(BS2_REPLICA_PLAN_ENV, "")

# Lossless defaults (min_k=6, thresh=0.0 -> zero pruning unless opted in).
bs2_router_core_min_k = _int_reader(BS2_ROUTER_CORE_MIN_K_ENV, 6, minimum=1)
bs2_router_core_thresh = _float_reader(BS2_ROUTER_CORE_THRESH_ENV, 0.0, minimum=0.0)
bs2_router_core_lo = _int_reader(BS2_ROUTER_CORE_LO_ENV, 8, minimum=0)
bs2_router_core_hi = _int_reader(BS2_ROUTER_CORE_HI_ENV, 32, minimum=0)

bs2_router_deep_min_k = _int_reader(BS2_ROUTER_DEEP_MIN_K_ENV, 6, minimum=1)
bs2_router_deep_thresh = _float_reader(BS2_ROUTER_DEEP_THRESH_ENV, 0.0, minimum=0.0)
bs2_router_deep_lo = _int_reader(BS2_ROUTER_DEEP_LO_ENV, 5, minimum=0)
bs2_router_deep_hi = _int_reader(BS2_ROUTER_DEEP_HI_ENV, 35, minimum=0)

bs2_router_mid_min_k = _int_reader(BS2_ROUTER_MID_MIN_K_ENV, 6, minimum=1)
bs2_router_mid_thresh = _float_reader(BS2_ROUTER_MID_THRESH_ENV, 0.0, minimum=0.0)
bs2_router_mid_lo = _int_reader(BS2_ROUTER_MID_LO_ENV, 2, minimum=0)
bs2_router_mid_hi = _int_reader(BS2_ROUTER_MID_HI_ENV, 37, minimum=0)

# Full symbol contract verified fail-fast on BS2 initialization.
_REQUIRED_IV11_SYMBOLS: dict[str, tuple[str, ...]] = {
    "attention_writer": (
        "query_project_norm",
        "wqb_insert_bf16",
        "context_kv_bf16",
        "swa_page_spans_",
    ),
    "attention_reader": ("wo_a_wide",),
    "sparse_indexer": ("candidate_mqa_split_topk_out",),
    "mhc": ("mhc_collapse_bf16", "hc_post_mean", "mhc_final_collapse_norm"),
    "shared_expert": ("pack_shared_panel", "shared_gate_fold", "shared_down_panel"),
    "router": (
        "make_router_partials",
        "router_gate_project_bs2",
        "router_select_bs2",
        "router_select_pruned_bs2",
    ),
    "dspark": (
        "compressor_slot_map",
        "make_bf16_smem_top_p_workspaces",
        "bf16_smem_top_p",
        "dspark_tp2_local_gumbel_step",
        "dspark_tp2_pick_winner",
        "dspark_tp2_scatter_cache",
        "dspark_socket8_pack_meta_1buf",
        "dspark_socket8_unpack_meta_1buf",
        "dspark_socket8_local_gumbel_step",
        "dspark_socket8_pick_winner",
        "dspark_socket8_pack_req_ids",
        "dspark_socket8_prep_send_s8",
        "dspark_socket8_scatter_owner_cache_parity",
    ),
    "ep_comm": (
        "direct_wob_alloc",
        "direct_wob_open_peer",
        "direct_wob_reset",
        "direct_wob_post",
        "direct_wob_free",
        "direct_wob_close_peer",
        "replica_choose",
    ),
}

_IV11_KERNELS: Any = None


def bs2_enabled() -> bool:
    """Return True iff unified ivcore11 perf + BS2 mode is enabled on ivcore11."""
    return bool(ilu_envs.VLLM_ILU_DSV41_PERF and _bs2_requested() and is_ivcore11())


_COREX5_SIDE_STREAM_BUG: bool | None = None


def _is_corex5_runtime() -> bool:
    """Detect CoreX 5.0+ where CUDA Graph cross-stream fork/join has O(N^2) cost."""
    global _COREX5_SIDE_STREAM_BUG
    if _COREX5_SIDE_STREAM_BUG is not None:
        return _COREX5_SIDE_STREAM_BUG
    is_c5 = False
    try:
        import ixformer

        ver = str(getattr(ixformer, "__version__", "") or "")
        if "corex.5." in ver:
            is_c5 = True
    except Exception:
        is_c5 = False
    _COREX5_SIDE_STREAM_BUG = is_c5
    return is_c5


def bs2_side_streams_enabled() -> bool:
    """Enable captured side-stream overlap on CoreX 4.x; single-stream on CoreX 5.0+.

    CoreX 5.0.1 ``cudaGraphLaunch`` exhibits O(N^2) launch overhead on captured
    cross-stream fork/join events (~15-20 ms/step across 120 events), whereas
    CoreX 4.x benefits from side-stream mHC and shared-expert overlap.
    """
    return not _is_corex5_runtime()


def load_ivcore11_kernels(*, strict: bool = False) -> Any:
    """Load and validate ``dsv41_kernels.ivcore11``.

    When ``strict=True`` (used during BS2 fail-fast initialization), raises
    ``RuntimeError`` if the package or any required BS2 symbol is missing.
    """
    global _IV11_KERNELS
    if _IV11_KERNELS is not None:
        return _IV11_KERNELS
    try:
        import dsv41_kernels.ivcore11 as iv11
    except Exception as exc:
        if strict:
            raise RuntimeError(
                "VLLM_ILU_DSV41_IVCORE11_BS2=1 requires dsv41_kernels.ivcore11 "
                f"(ds4.1f-iluvatar >= 479a2ad): {exc}"
            ) from exc
        logger.debug("dsv41_kernels.ivcore11 unavailable: %s", exc)
        return None

    missing: list[str] = []
    for submod_name, symbols in _REQUIRED_IV11_SYMBOLS.items():
        submod = getattr(iv11, submod_name, None)
        if submod is None:
            missing.append(submod_name)
            continue
        for sym in symbols:
            if not hasattr(submod, sym):
                missing.append(f"{submod_name}.{sym}")
    if missing:
        msg = (
            "Installed dsv41_kernels.ivcore11 is missing required BS2 symbols "
            f"(upgrade ds4.1f-iluvatar to >= 479a2ad): {', '.join(missing[:8])}"
        )
        if strict:
            raise RuntimeError(msg)
        logger.debug("%s", msg)
        return None

    _IV11_KERNELS = iv11
    return iv11


def reset_cached_kernels() -> None:
    """Test helper to clear the cached kernels module handle."""
    global _IV11_KERNELS
    _IV11_KERNELS = None


def validate_bs2_config(vllm_config: Any, *, is_draft: bool = False) -> None:
    """Fail-fast contract validation for BI-V150S BS2 decode mode."""
    if not is_ivcore11():
        raise RuntimeError("VLLM_ILU_DSV41_IVCORE11_BS2=1 requires ivcore11")
    if getattr(vllm_config, "use_v2_model_runner", True) is False:
        raise ValueError(
            "VLLM_ILU_DSV41_IVCORE11_BS2=1 requires ModelRunner V2 "
            "(use_v2_model_runner=True)"
        )
    kv_transfer = getattr(vllm_config, "kv_transfer_config", None)
    if (
        kv_transfer is not None
        and getattr(kv_transfer, "kv_role", None) == "kv_producer"
    ):
        raise ValueError(
            "VLLM_ILU_DSV41_IVCORE11_BS2=1 is only supported on decode nodes "
            "(kv_role != 'kv_producer')"
        )

    parallel = getattr(vllm_config, "parallel_config", None)
    if parallel is None:
        raise ValueError("BS2 mode requires parallel_config")
    tp = int(getattr(parallel, "tensor_parallel_size", 0))
    pp = int(getattr(parallel, "pipeline_parallel_size", 0))
    dp = int(getattr(parallel, "data_parallel_size", 0))
    dcp = int(getattr(parallel, "decode_context_parallel_size", 1) or 1)
    pcp = int(getattr(parallel, "prefill_context_parallel_size", 1) or 1)
    if (tp, pp, dp) != (2, 1, 8) or not getattr(
        parallel, "enable_expert_parallel", False
    ):
        raise ValueError(
            "VLLM_ILU_DSV41_IVCORE11_BS2=1 requires TP=2, PP=1, DP=8, EP=16; "
            f"got TP={tp}, PP={pp}, DP={dp}, EP={getattr(parallel, 'enable_expert_parallel', False)}"
        )
    if dcp != 1 or pcp != 1:
        raise ValueError(
            f"VLLM_ILU_DSV41_IVCORE11_BS2=1 requires DCP=1 and PCP=1; got DCP={dcp}, PCP={pcp}"
        )

    model_cfg = getattr(vllm_config, "model_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None)
    if hf_cfg is not None and (
        getattr(hf_cfg, "hidden_size", None) != 5120
        or getattr(hf_cfg, "hc_mult", None) != 4
    ):
        raise ValueError(
            "VLLM_ILU_DSV41_IVCORE11_BS2=1 requires hidden_size=5120 and hc_mult=4"
        )
    if not is_draft:
        cache_cfg = getattr(vllm_config, "cache_config", None)
        if (
            cache_cfg is not None
            and getattr(cache_cfg, "cache_dtype", None) != "bfloat16"
        ):
            raise ValueError("VLLM_ILU_DSV41_IVCORE11_BS2=1 requires bfloat16 KV cache")
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        if spec_cfg is None:
            logger.info(
                "VLLM_ILU_DSV41_IVCORE11_BS2=1 without speculative_config: "
                "Target G=4 LM head and Socket-8 Markov fastpaths target "
                "num_speculative_tokens=5 (captured token buckets 6/12/18/24)."
            )
        else:
            n_spec = int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0)
            if n_spec <= 0 or n_spec > 5:
                raise ValueError(
                    f"VLLM_ILU_DSV41_IVCORE11_BS2=1 requires 1 <= num_speculative_tokens <= 5, got {n_spec}"
                )
            if n_spec != 5:
                logger.info(
                    "VLLM_ILU_DSV41_IVCORE11_BS2=1 with num_speculative_tokens=%d: "
                    "Target G=4 LM head fastpath only captures token buckets (6, 12, 18, 24).",
                    n_spec,
                )

    load_ivcore11_kernels(strict=True)


def register_bs2_compile_factors() -> None:
    """Register BS2 compile-affecting env readers with vLLM's compile_factors.

    Under FULL CUDA Graph capture (``CompilationMode.NONE``), graphs are
    re-captured on every startup. Under ``torch.compile`` (``VLLM_COMPILE``)
    with a persistent compile cache, ``router._resolve_prune_params()`` reads
    the 12 router pruning knobs during tracing and chooses between the lossless
    and pruned custom ops with constant parameters. Registering all BS2
    sub-switches and all 12 router pruning readers here (only when BS2 is
    enabled) ensures default ``BS2=0`` ``compile_factors()`` stay untouched
    while switching any pruning knob produces a distinct compile-cache key.
    """
    from vllm import envs as community_envs

    community_envs.environment_variables[BS2_ENABLED_ENV] = bs2_enabled
    for env_name, reader in (
        (BS2_DSPARK_IXMM_LL_DECODE_ENV, bs2_dspark_ixmm_ll_decode_enabled),
        (BS2_DIRECT_WOB_POST_ENV, bs2_direct_wob_post_enabled),
        (BS2_SMEM_TOPP_ENV, bs2_smem_topp_enabled),
        (BS2_REPLICA_PLAN_ENV, bs2_replica_plan_path),
        (BS2_ROUTER_CORE_MIN_K_ENV, bs2_router_core_min_k),
        (BS2_ROUTER_CORE_THRESH_ENV, bs2_router_core_thresh),
        (BS2_ROUTER_CORE_LO_ENV, bs2_router_core_lo),
        (BS2_ROUTER_CORE_HI_ENV, bs2_router_core_hi),
        (BS2_ROUTER_DEEP_MIN_K_ENV, bs2_router_deep_min_k),
        (BS2_ROUTER_DEEP_THRESH_ENV, bs2_router_deep_thresh),
        (BS2_ROUTER_DEEP_LO_ENV, bs2_router_deep_lo),
        (BS2_ROUTER_DEEP_HI_ENV, bs2_router_deep_hi),
        (BS2_ROUTER_MID_MIN_K_ENV, bs2_router_mid_min_k),
        (BS2_ROUTER_MID_THRESH_ENV, bs2_router_mid_thresh),
        (BS2_ROUTER_MID_LO_ENV, bs2_router_mid_lo),
        (BS2_ROUTER_MID_HI_ENV, bs2_router_mid_hi),
    ):
        community_envs.environment_variables[env_name] = reader
