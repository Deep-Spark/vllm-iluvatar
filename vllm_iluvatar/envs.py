# SPDX-License-Identifier: Apache-2.0
"""
Iluvatar-specific environment variable definitions and community-default
overrides.  Implementation layer — no side effects on import.

Corresponds to: vllm/envs.py
Applied by:      vllm_iluvatar.register_platform()

Naming policy:
  - Canonical name: VLLM_ILU_<suffix> (Iluvatar namespace, kept apart from
    real community vars).
  - Legacy alias:   VLLM_<suffix> (the original, non-standard fork name).
  - Both `envs.VLLM_ILU_X` and `envs.VLLM_X` resolve to the same value, and
    both OS env keys are honoured (VLLM_ILU_X preferred, then VLLM_X, then
    default).  Existing call sites (envs.VLLM_X) and launch scripts keep
    working unchanged; new code should migrate to VLLM_ILU_X.
  - NIXL community vars are used directly with their community names.
  - Iluvatar-only NIXL vars use VLLM_ILU_NIXL_* only and do not register
    legacy aliases.

Contents:
  1. _ILU_DEFAULTS    — community vars whose default differs for Iluvatar
                        (NOT renamed; they are real community vars).
  2. _ILU_ENV_VARS    — new Iluvatar env vars with legacy aliases.
  3. _ILU_CANONICAL_ONLY_ENV_VARS — Iluvatar-only vars without aliases.
  4. _ILU_ENV_ALIASES — legacy VLLM_* names mapped to aliased readers.
  5. apply()          — inject defaults + register env readers.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

_TRUE_VALS = ("1", "true", "yes", "on")


def _bool_reader(name: str, default: str) -> Callable[[], bool]:
    return lambda: os.environ.get(name, default).strip().lower() in _TRUE_VALS


@cache
def moe_decode_impl() -> str:
    """Select the decode implementation once, before communicators and graphs are built."""
    mode = os.environ.get("VLLM_ILU_MOE_DECODE_IMPL", "legacy").strip().lower()
    if mode not in ("legacy", "routed"):
        raise ValueError(f"Unsupported VLLM_ILU_MOE_DECODE_IMPL={mode!r}")
    if os.environ.get("VLLM_ILU_MOE_IXMM_FUSION", "0").strip().lower() not in _TRUE_VALS:
        return "legacy"
    return mode


def moe_decode_routed_enabled() -> bool:
    return moe_decode_impl() != "legacy"


def _int_reader(
    name: str,
    default: int,
    *,
    minimum: int | None = None,
) -> Callable[[], int]:
    def read() -> int:
        raw = os.environ.get(name)
        if raw is None:
            return default
        try:
            value = int(raw)
        except ValueError:
            logger.warning("Invalid %s=%r; using %d", name, raw, default)
            return default
        if minimum is not None:
            return max(minimum, value)
        return value

    return read


# Community default -> Iluvatar default. These are real community vars, so they
# are NOT renamed; we only change their default via os.environ.setdefault.
#   VLLM_USE_FLASHINFER_SAMPLER       : "1"   -> "0"
#   VLLM_DISABLE_SHARED_EXPERTS_STREAM: "0"   -> "1"
#   VLLM_MOE_SKIP_PADDING             : "1"   -> "0"
_ILU_DEFAULTS: dict[str, str] = {
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
    "VLLM_DISABLE_SHARED_EXPERTS_STREAM": "1",
    "VLLM_MOE_SKIP_PADDING": "0",
}


def _get(new: str, old: str, default: str) -> str:
    """Read OS env, preferring the canonical VLLM_ILU_* name, then the legacy
    VLLM_* name, then the default."""
    val = os.environ.get(new)
    if val is not None:
        return val
    return os.environ.get(old, default)


def _maybe_stripped(value: str) -> str | None:
    value = value.strip()
    return value or None


def _hybrid_dp_sync_prefills_default() -> bool:
    return (
        os.environ.get("VLLM_ILU_DECODE_EP_BACKEND", "").strip() == "deepep_low_latency"
        and os.environ.get("VLLM_ILU_DP_ROUND_ROBIN_LB", "0").strip().lower()
        in _TRUE_VALS
    )


if TYPE_CHECKING:
    # Canonical names (new code should use these).
    VLLM_ILU_MLA_CUSTOMIZE: bool = True
    VLLM_ILU_MIX_QUANTIZATION_TYPE: str = ""
    VLLM_ILU_FLASH_ATTN_QUANT_TYPE: str = ""
    VLLM_ILU_FLASH_ATTN_V_SCALE_PATH: str = ""
    VLLM_ILU_FLASH_ATTN_FP8_SCALE_PATH: str = ""
    VLLM_ILU_MLA_ATTN_QUANT_TYPE: str = ""
    VLLM_ILU_MLA_CHUNKED_PREFILL_MAX_WS_SIZE: int = 0
    VLLM_ILU_USE_LORA_FUSION: bool = False
    VLLM_ILU_VIT_ATTN_OPT_LEVEL: int = 0
    VLLM_ILU_VIT_ATTN_LAYER: str = ""
    VLLM_ILU_GDN_ATTN_BACKEND: bool = False
    VLLM_ILU_CUDAGRAPH_ASYNC_REPLAY: bool = False
    VLLM_ILU_COMPACT_RAGGED_GATHER: bool = False
    VLLM_ILU_DP_VOCAB_GROUP_SIZE: int = 0
    VLLM_ILU_DSPARK_BACKBONE_GRAPH: bool = False
    VLLM_ILU_E25_COMPACT_ENGRAM: bool = False
    VLLM_ILU_DS41_DECODE_KV_RESTORE: bool = False
    VLLM_ILU_DS41_GROUPED_INT8_O_PROJ: bool = False
    VLLM_ILU_DS41_WOA_INPUT_MODE: str = "legacy"
    VLLM_ILU_DS41_PRODUCER_TAIL_FFN: bool = False
    VLLM_ILU_DS4_PREFILL_OPT: bool = False
    VLLM_ILU_DS4_PREFILL_AS_DECODE: bool = True
    VLLM_ILU_DS4_C4A_FUSED_INDEXCOMPRESS: bool = False
    VLLM_ILU_DS4_CANDIDATE_FILTER: bool = True
    VLLM_ILU_DS4_MQA_QUANT_TYPE: str = ""
    VLLM_ILU_DS4_INDEXER_KV_DTYPE: str = "bf16"
    VLLM_ILU_DS41_INDEXER_KV_LAYOUT: str = "legacy"
    VLLM_ILU_DS41_COMPRESSED_KV_FORMAT: str = "none"
    VLLM_ILU_FUSE_NORM_QUANT: bool = True
    VLLM_ILU_FUSE_MOE_W13: bool = True
    VLLM_ILU_GLM_DSA_RMS_ROPE_FP8_KV: bool = True
    VLLM_ILU_NIXL_WRITE_USE_HOST_BUFFER: bool = False
    VLLM_ILU_NIXL_HOST_DTYPE: str = "auto"
    VLLM_ILU_NIXL_PROXY_ADDR: str = ""
    VLLM_ILU_NIXL_SCHEDULER_ADDR: str = ""
    VLLM_ILU_NIXL_FORCE_PER_RANK_SEND: bool = False
    VLLM_ILU_NIXL_SERVER_ADDR: str = ""
    VLLM_ILU_NIXL_DS32_QUANT_AFTER_TRANSFER: bool = False
    VLLM_ILU_PP_SKIP_FINISHING_RELAY: bool = True
    VLLM_ILU_LINEAR_BACKEND: str = ""
    VLLM_ILU_DP_LB_EXACT_INFLIGHT: bool = False
    VLLM_ILU_DEEPEP_USE_INT8: int = 0
    VLLM_ILU_DISABLE_DEEPEP: bool = False
    VLLM_ILU_DEEPEP_USE_SCATTER: bool = True
    VLLM_ILU_LL_FUSED_AG_AR: bool = True
    VLLM_ILU_DECODE_EP_BACKEND: str | None = None
    VLLM_ILU_DP_ROUND_ROBIN_LB: bool = False
    VLLM_ILU_DP_ROUND_ROBIN_LB_FILE: str = ""
    VLLM_ILU_DP_ENABLE_SYNC_PREFILLS: bool = False
    VLLM_ILU_DP_SYNC_READY_REPLAY: bool = False
    VLLM_ILU_MOE_DECODE_IMPL: str = "legacy"
    VLLM_ILU_MOE_IXMM_FUSION: bool = False
    VLLM_ILU_MOE_COMPACT_MAPPED_REDUCE: bool = True
    VLLM_ILU_DP_PREFILL_REARM: bool = False
    VLLM_ILU_DP_PREFILL_MAX_DEFER_STEPS: int = 8
    VLLM_ILU_DP_MAX_REPLACEMENT_WAIT_MS: float = 0.0
    VLLM_ILU_MOE_EP_LL_MOE_ALGO: str = "GEMV"
    VLLM_ILU_FUSE_EP_COMBINE: bool = True
    VLLM_ILU_ENABLE_PP_MTP: bool = False
    VLLM_ILU_ENABLE_V2_PP_MTP: bool = False
    VLLM_ILU_MXFP4_MOE_BACKEND: str = "ixmm"
    VLLM_ILU_REJECTION_SAMPLER_MAX_CHUNK_BYTES: int = 128 * 1024 * 1024
    # GLM DSA fp8 KV: single float shared by ALL layers. Prefer PATH for
    # per-layer tables; empty -> online amax/448 on first eager insert.
    VLLM_ILU_GLM_DSA_FP8_KV_SCALE: str = ""
    VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH: str = ""
    VLLM_ILU_ONCHIP_CHECK: bool = False
    VLLM_ILU_ONCHIP_CHECK_LEVEL_MASK: int = 0
    VLLM_ILU_ONCHIP_CHECK_KMSG: bool = False
    VLLM_ILU_ONCHIP_CHECK_STARTUP_RETRIES: int = 2
    VLLM_ILU_ONCHIP_CHECK_RETRY_DELAY_MS: float = 100.0
    VLLM_ILU_ONCHIP_CHECK_INCOMPLETE_LOG_INTERVAL: int = 100
    VLLM_ILU_HBM_ECC_CHECK: bool = False
    VLLM_ILU_HBM_ECC_POLL_INTERVAL_MS: float = 1000.0
    VLLM_ILU_HBM_ECC_HEARTBEAT_TIMEOUT_MS: float = 5000.0
    VLLM_ILU_HBM_ECC_MAX_QUERY_FAILURES: int = 3
    VLLM_ILU_HBM_ECC_KMSG: bool = False
    VLLM_ILU_HBM_ECC_KILL_PROCESS_GROUP: bool = False

# Canonical (VLLM_ILU_*) readers. Each lambda preserves the exact parsing the
# fork used in vllm/envs.py, and reads VLLM_ILU_* first then the legacy VLLM_*.
_ILU_ENV_VARS: dict[str, Callable[[], Any]] = {
    "VLLM_ILU_MLA_CUSTOMIZE": lambda: (
        _get("VLLM_ILU_MLA_CUSTOMIZE", "VLLM_MLA_CUSTOMIZE", "1").lower()
        in ("1", "true", "yes")
    ),
    "VLLM_ILU_MIX_QUANTIZATION_TYPE": lambda: _get(
        "VLLM_ILU_MIX_QUANTIZATION_TYPE", "VLLM_MIX_QUANTIZATION_TYPE", ""
    ).upper(),
    "VLLM_ILU_USE_LORA_FUSION": lambda: (
        _get("VLLM_ILU_USE_LORA_FUSION", "VLLM_USE_LORA_FUSION", "0").lower()
        in ("1", "true")
    ),
    # ViT attention quantization level
    "VLLM_ILU_VIT_ATTN_OPT_LEVEL": lambda: int(
        _get("VLLM_ILU_VIT_ATTN_OPT_LEVEL", "VLLM_VIT_ATTN_OPT_LEVEL", "0")
    ),
    # Comma-separated ViT block indices on which VLLM_VIT_ATTN_OPT_LEVEL
    # takes effect (e.g. "0,1,2,5,10").
    "VLLM_ILU_VIT_ATTN_LAYER": lambda: _get(
        "VLLM_ILU_VIT_ATTN_LAYER", "VLLM_VIT_ATTN_LAYER", ""
    ).upper(),
    # Gate the Iluvatar GDN attention backend. Community GDN remains the default
    # unless the deployment explicitly opts into the plugin metadata/kernel path.
    "VLLM_ILU_GDN_ATTN_BACKEND": lambda: (
        _get("VLLM_ILU_GDN_ATTN_BACKEND", "VLLM_GDN_ATTN_BACKEND", "0").lower()
        in _TRUE_VALS
    ),
    "VLLM_ILU_DS4_PREFILL_OPT": lambda: (
        _get("VLLM_ILU_DS4_PREFILL_OPT", "VLLM_DS4_PREFILL_OPT", "0").lower()
        in ("1", "true")
    ),
    # Route DeepSeek-V4 prefill through the per-token *decode* sparse MLA
    # kernel (ds4_flash_mla_with_kvcache) instead of the workspace-gather
    # prefill kernel. bf16 KV cache only. Default on: it is the path the other
    # two are checked against. See
    # IluDeepseekV4MLAAttention._forward_prefill_as_decode.
    "VLLM_ILU_DS4_PREFILL_AS_DECODE": lambda: (
        _get(
            "VLLM_ILU_DS4_PREFILL_AS_DECODE", "VLLM_DS4_PREFILL_AS_DECODE", "1"
        ).lower()
        in ("1", "true")
    ),
    # DeepSeek-V4.1 two-level indexing: the layer at
    # ``candidate_source_layer_id`` publishes a block shortlist and the index
    # sources above it mask their logits to it before taking their top-k. On by
    # default because it is what the model was trained to do; set to 0 to score
    # the whole context instead, which is the only way to A/B the filter.
    "VLLM_ILU_DS4_CANDIDATE_FILTER": lambda: (
        _get("VLLM_ILU_DS4_CANDIDATE_FILTER", "VLLM_DS4_CANDIDATE_FILTER", "1").lower()
        in ("1", "true")
    ),
    # Collapse a C4A layer's indexer compressor + weights_proj + main
    # compressor into the single ``ds4_c4a_indexcompress`` op (one concatenated
    # GEMM plus one task-split paged post). Only eligible on decode batches
    # (plain or MTP verify) with a bf16 main KV cache; see
    # IluDeepseekV4MultiHeadLatentAttentionWrapper._use_c4a_fused.
    "VLLM_ILU_DS4_C4A_FUSED_INDEXCOMPRESS": lambda: (
        _get(
            "VLLM_ILU_DS4_C4A_FUSED_INDEXCOMPRESS",
            "VLLM_DS4_C4A_FUSED_INDEXCOMPRESS",
            "0",
        ).lower()
        in ("1", "true")
    ),
}


_ILU_CANONICAL_ONLY_ENV_VARS: dict[str, Callable[[], Any]] = {
    "VLLM_ILU_DSPARK_BACKBONE_GRAPH": _bool_reader(
        "VLLM_ILU_DSPARK_BACKBONE_GRAPH", "0"
    ),
    "VLLM_ILU_DP_VOCAB_GROUP_SIZE": _int_reader(
        "VLLM_ILU_DP_VOCAB_GROUP_SIZE", 0, minimum=0
    ),
    "VLLM_ILU_DS41_DECODE_KV_RESTORE": _bool_reader(
        "VLLM_ILU_DS41_DECODE_KV_RESTORE", "0"
    ),
    "VLLM_ILU_DS41_GROUPED_INT8_O_PROJ": _bool_reader(
        "VLLM_ILU_DS41_GROUPED_INT8_O_PROJ", "0"
    ),
    "VLLM_ILU_DS41_WOA_INPUT_MODE": lambda: os.environ.get(
        "VLLM_ILU_DS41_WOA_INPUT_MODE", "legacy"
    ),
    "VLLM_ILU_DS41_PRODUCER_TAIL_FFN": _bool_reader(
        "VLLM_ILU_DS41_PRODUCER_TAIL_FFN", "0"
    ),
    "VLLM_ILU_E25_COMPACT_ENGRAM": _bool_reader(
        "VLLM_ILU_E25_COMPACT_ENGRAM", "0"
    ),
    "VLLM_ILU_CUDAGRAPH_ASYNC_REPLAY": _bool_reader(
        "VLLM_ILU_CUDAGRAPH_ASYNC_REPLAY", "0"
    ),
    "VLLM_ILU_COMPACT_RAGGED_GATHER": _bool_reader(
        "VLLM_ILU_COMPACT_RAGGED_GATHER", "0"
    ),
    "VLLM_ILU_DS41_COMPRESSED_KV_FORMAT": lambda: os.environ.get(
        "VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "none"
    ),
    "VLLM_ILU_DS41_INDEXER_KV_LAYOUT": lambda: os.environ.get(
        "VLLM_ILU_DS41_INDEXER_KV_LAYOUT", "legacy"
    ),
    "VLLM_ILU_FLASH_ATTN_QUANT_TYPE": lambda: os.environ.get(
        "VLLM_ILU_FLASH_ATTN_QUANT_TYPE", ""
    ).upper(),
    "VLLM_ILU_FLASH_ATTN_TOTAL_KV_HEADS": lambda: int(
        os.environ.get("VLLM_ILU_FLASH_ATTN_TOTAL_KV_HEADS", "-1")
    ),
    "VLLM_ILU_MLA_ATTN_QUANT_TYPE": lambda: os.environ.get(
        "VLLM_ILU_MLA_ATTN_QUANT_TYPE", ""
    ).upper(),
    # Cap for MLA chunked-prefill workspace rows. 0 = keep community size.
    "VLLM_ILU_MLA_CHUNKED_PREFILL_MAX_WS_SIZE": lambda: int(
        os.environ.get("VLLM_ILU_MLA_CHUNKED_PREFILL_MAX_WS_SIZE", "0")
    ),
    "VLLM_ILU_FLASH_ATTN_V_SCALE_PATH": lambda: os.environ.get(
        "VLLM_ILU_FLASH_ATTN_V_SCALE_PATH", ""
    ),
    "VLLM_ILU_FLASH_ATTN_FP8_SCALE_PATH": lambda: os.environ.get(
        "VLLM_ILU_FLASH_ATTN_FP8_SCALE_PATH", ""
    ),
    "VLLM_ILU_NIXL_WRITE_USE_HOST_BUFFER": _bool_reader(
        "VLLM_ILU_NIXL_WRITE_USE_HOST_BUFFER", "0"
    ),
    "VLLM_ILU_NIXL_HOST_DTYPE": lambda: os.environ.get(
        "VLLM_ILU_NIXL_HOST_DTYPE", "auto"
    ).lower(),
    "VLLM_ILU_NIXL_PROXY_ADDR": lambda: os.environ.get("VLLM_ILU_NIXL_PROXY_ADDR", ""),
    "VLLM_ILU_NIXL_SCHEDULER_ADDR": lambda: os.environ.get(
        "VLLM_ILU_NIXL_SCHEDULER_ADDR", ""
    ),
    "VLLM_ILU_NIXL_FORCE_PER_RANK_SEND": _bool_reader(
        "VLLM_ILU_NIXL_FORCE_PER_RANK_SEND", "0"
    ),
    "VLLM_ILU_NIXL_SERVER_ADDR": lambda: os.environ.get(
        "VLLM_ILU_NIXL_SERVER_ADDR", ""
    ),
    "VLLM_ILU_NIXL_DS32_QUANT_AFTER_TRANSFER": _bool_reader(
        "VLLM_ILU_NIXL_DS32_QUANT_AFTER_TRANSFER", "0"
    ),
    # PP>1: do not relay the sampled token of a request that finishes with it
    # (max_tokens reached, e.g. every PD prefill) to the earlier stages.
    "VLLM_ILU_PP_SKIP_FINISHING_RELAY": _bool_reader(
        "VLLM_ILU_PP_SKIP_FINISHING_RELAY", "1"
    ),
    "VLLM_ILU_LINEAR_BACKEND": lambda: (
        os.environ.get("VLLM_ILU_LINEAR_BACKEND", "").strip().lower().replace("-", "_")
    ),
    "VLLM_ILU_DP_LB_EXACT_INFLIGHT": _bool_reader("VLLM_ILU_DP_LB_EXACT_INFLIGHT", "0"),
    "VLLM_ILU_DEEPEP_USE_INT8": lambda: int(
        os.environ.get("VLLM_ILU_DEEPEP_USE_INT8", "0")
    ),
    "VLLM_ILU_DISABLE_DEEPEP": _bool_reader("VLLM_ILU_DISABLE_DEEPEP", "0"),
    "VLLM_ILU_DEEPEP_USE_SCATTER": _bool_reader("VLLM_ILU_DEEPEP_USE_SCATTER", "1"),
    "VLLM_ILU_LL_FUSED_AG_AR": _bool_reader("VLLM_ILU_LL_FUSED_AG_AR", "1"),
    "VLLM_ILU_DECODE_EP_BACKEND": lambda: _maybe_stripped(
        os.environ.get("VLLM_ILU_DECODE_EP_BACKEND", "")
    ),
    "VLLM_ILU_DP_ROUND_ROBIN_LB": _bool_reader("VLLM_ILU_DP_ROUND_ROBIN_LB", "0"),
    "VLLM_ILU_DP_ROUND_ROBIN_LB_FILE": lambda: os.environ.get(
        "VLLM_ILU_DP_ROUND_ROBIN_LB_FILE", ""
    ),
    "VLLM_ILU_DP_ENABLE_SYNC_PREFILLS": _bool_reader(
        "VLLM_ILU_DP_ENABLE_SYNC_PREFILLS",
        "1" if _hybrid_dp_sync_prefills_default() else "0",
    ),
    "VLLM_ILU_DP_SYNC_READY_REPLAY": _bool_reader(
        "VLLM_ILU_DP_SYNC_READY_REPLAY",
        "0",
    ),
    "VLLM_ILU_MOE_DECODE_IMPL": moe_decode_impl,
    "VLLM_ILU_MOE_IXMM_FUSION": _bool_reader("VLLM_ILU_MOE_IXMM_FUSION", "0"),
    "VLLM_ILU_MOE_COMPACT_MAPPED_REDUCE": _bool_reader(
        "VLLM_ILU_MOE_COMPACT_MAPPED_REDUCE", "1"
    ),
    "VLLM_ILU_DP_PREFILL_REARM": _bool_reader("VLLM_ILU_DP_PREFILL_REARM", "0"),
    "VLLM_ILU_DP_PREFILL_MAX_DEFER_STEPS": lambda: max(
        0,
        int(
            os.environ.get(
                "VLLM_ILU_DP_PREFILL_MAX_DEFER_STEPS",
                "8",
            )
        ),
    ),
    "VLLM_ILU_DP_MAX_REPLACEMENT_WAIT_MS": lambda: max(
        0.0,
        float(
            os.environ.get(
                "VLLM_ILU_DP_MAX_REPLACEMENT_WAIT_MS",
                "5" if _hybrid_dp_sync_prefills_default() else "0",
            )
        ),
    ),
    "VLLM_ILU_MOE_EP_LL_MOE_ALGO": lambda: os.environ.get(
        "VLLM_ILU_MOE_EP_LL_MOE_ALGO", "GEMV"
    ).upper(),
    # AG/RS DP+EP only. Collapses the MoE runner's five collectives per layer
    # (3x dispatch all-gather + DP reduce-scatter + TP all-reduce) into two:
    # one all-gather of hidden_states, and one EP all-reduce that subsumes the
    # reduce-scatter, the TP reduction, and the shared-expert add. Set to 0 to
    # go back to the community schedule. See IluMoERunner._ilu_fused_ep_combine.
    "VLLM_ILU_FUSE_EP_COMBINE": _bool_reader("VLLM_ILU_FUSE_EP_COMBINE", "1"),
    # Opt-in gate for the PP + MTP / speculative-decode compatibility
    # patch (ilu_patch/general_patches/patch_pp_mtp.py). Default off so the
    # plugin leaves community vLLM untouched unless explicitly enabled.
    "VLLM_ILU_ENABLE_PP_MTP": _bool_reader("VLLM_ILU_ENABLE_PP_MTP", "0"),
    # Opt-in gate for V2 ModelRunner PP + MTP compatibility
    # (ilu_patch/general_patches/patch_v2_pp_mtp.py). Kept separate from the
    # legacy V1 PP+MTP patch because the patched code paths are different.
    "VLLM_ILU_ENABLE_V2_PP_MTP": _bool_reader("VLLM_ILU_ENABLE_V2_PP_MTP", "0"),
    # Selects the ilu_mxfp4_fused_experts compute backend. Defaults to "ixmm";
    # "auto" -> ixmm when available else torch; "torch" forces the pure-torch
    # fallback; "ixformer_native" is the correctness-only native kernel.
    "VLLM_ILU_MXFP4_MOE_BACKEND": lambda: os.environ.get(
        "VLLM_ILU_MXFP4_MOE_BACKEND", "ixmm"
    )
    .strip()
    .lower(),
    "VLLM_ILU_REJECTION_SAMPLER_MAX_CHUNK_BYTES": _int_reader(
        "VLLM_ILU_REJECTION_SAMPLER_MAX_CHUNK_BYTES",
        128 * 1024 * 1024,
        minimum=1,
    ),
    # DeepSeek-V4 fp8 MQA Q quant mode. Empty = bf16 Q (default).
    # "Q_NOPE_FP8" = dynamically quantize Q NoPE [0:448] to fp8 then dequant
    # before ds4_flash_mla_with_fp8_kvcache.
    "VLLM_ILU_DS4_MQA_QUANT_TYPE": lambda: os.environ.get(
        "VLLM_ILU_DS4_MQA_QUANT_TYPE", ""
    ).upper(),
    # Record the DeepSeek-V4.1 lightning indexer keeps its index keys in, which
    # also decides the query's record and the scoring kernel that reads the
    # pair. "bf16" (default) is plain 128-wide BF16 rows scored by the span
    # kernel; "int8" is ixformer's scheme-A record -- 128 INT8 bytes plus one
    # FP32 scale per row -- scored by the ixinfer INT8 paged mqa-logits kernel,
    # which masks from ``valid_lens`` rather than a ``[ks, ke)`` pair. Read
    # once per process: every layer of a rank must agree, and a rank whose
    # indexer layout differed from its pipeline peers used to fail on a dtype
    # mismatch mid-forward.
    "VLLM_ILU_DS4_INDEXER_KV_DTYPE": lambda: (
        os.environ.get("VLLM_ILU_DS4_INDEXER_KV_DTYPE", "bf16").strip().lower()
    ),
    # IluGlm residual/RMSNorm+INT8 fusion. Default on (TP8 Graph ITL benefit);
    # set 0 to force the split RMSNorm path. Fail-closed at the call site.
    "VLLM_ILU_FUSE_NORM_QUANT": _bool_reader("VLLM_ILU_FUSE_NORM_QUANT", "1"),
    # Compact-row W13+SwiGLU+INT8 fusion (native ixformer). Default on after
    # TP8 Graph ITL A/B showed benefit; set 0 for the split GEMV path.
    # Fail-closed for unsupported shapes / runtime errors.
    "VLLM_ILU_FUSE_MOE_W13": _bool_reader("VLLM_ILU_FUSE_MOE_W13", "1"),
    # Fuse kv_a RMSNorm + Q/K RoPE + FP8 KV pack/insert for GLM DSA.
    # Default on; requires FP8 KV + frozen scale + ixformer op. Set 0 to disable.
    "VLLM_ILU_GLM_DSA_RMS_ROPE_FP8_KV": _bool_reader(
        "VLLM_ILU_GLM_DSA_RMS_ROPE_FP8_KV", "1"
    ),
    # GLM DSA 640B fp8 packed KV scale. A non-empty float applies the SAME
    # scale to every layer (not per-layer). Prefer PATH for per-layer JSON
    # ``{prefix: {"kv": float}}``. Empty + empty PATH -> online amax/448.
    "VLLM_ILU_GLM_DSA_FP8_KV_SCALE": lambda: os.environ.get(
        "VLLM_ILU_GLM_DSA_FP8_KV_SCALE", ""
    ),
    "VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH": lambda: os.environ.get(
        "VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH", ""
    ),
    # Optional override for MessageQueue max_chunks (see patch_message_queue).
    # Empty / unset → auto: broadcast max(10, 2*n_reader+8), response max 48.
    "VLLM_ILU_MQ_MAX_CHUNKS": lambda: os.environ.get("VLLM_ILU_MQ_MAX_CHUNKS", ""),
    "VLLM_ILU_ONCHIP_CHECK": _bool_reader("VLLM_ILU_ONCHIP_CHECK", "0"),
    "VLLM_ILU_ONCHIP_CHECK_LEVEL_MASK": lambda: int(
        os.environ.get("VLLM_ILU_ONCHIP_CHECK_LEVEL_MASK", "0"), 0
    ),
    "VLLM_ILU_ONCHIP_CHECK_KMSG": _bool_reader("VLLM_ILU_ONCHIP_CHECK_KMSG", "0"),
    "VLLM_ILU_ONCHIP_CHECK_STARTUP_RETRIES": lambda: max(
        0, int(os.environ.get("VLLM_ILU_ONCHIP_CHECK_STARTUP_RETRIES", "2"))
    ),
    "VLLM_ILU_ONCHIP_CHECK_RETRY_DELAY_MS": lambda: max(
        0.0,
        float(os.environ.get("VLLM_ILU_ONCHIP_CHECK_RETRY_DELAY_MS", "100")),
    ),
    "VLLM_ILU_ONCHIP_CHECK_INCOMPLETE_LOG_INTERVAL": lambda: max(
        1,
        int(os.environ.get("VLLM_ILU_ONCHIP_CHECK_INCOMPLETE_LOG_INTERVAL", "100")),
    ),
    "VLLM_ILU_HBM_ECC_CHECK": _bool_reader("VLLM_ILU_HBM_ECC_CHECK", "0"),
    "VLLM_ILU_HBM_ECC_POLL_INTERVAL_MS": lambda: max(
        1.0,
        float(os.environ.get("VLLM_ILU_HBM_ECC_POLL_INTERVAL_MS", "1000")),
    ),
    "VLLM_ILU_HBM_ECC_HEARTBEAT_TIMEOUT_MS": lambda: max(
        1.0,
        float(os.environ.get("VLLM_ILU_HBM_ECC_HEARTBEAT_TIMEOUT_MS", "5000")),
    ),
    "VLLM_ILU_HBM_ECC_MAX_QUERY_FAILURES": lambda: max(
        1,
        int(os.environ.get("VLLM_ILU_HBM_ECC_MAX_QUERY_FAILURES", "3")),
    ),
    "VLLM_ILU_HBM_ECC_KMSG": _bool_reader("VLLM_ILU_HBM_ECC_KMSG", "0"),
    "VLLM_ILU_HBM_ECC_KILL_PROCESS_GROUP": _bool_reader(
        "VLLM_ILU_HBM_ECC_KILL_PROCESS_GROUP", "0"
    ),
}


def _canonical_to_legacy(name: str) -> str:
    """VLLM_ILU_FOO -> VLLM_FOO."""
    return "VLLM_" + name[len("VLLM_ILU_") :]


# Legacy VLLM_* aliases -> same reader as the canonical name. Keeps existing
# `envs.VLLM_X` call sites working.
_ILU_ENV_ALIASES: dict[str, Callable[[], Any]] = {
    _canonical_to_legacy(canonical): reader
    for canonical, reader in _ILU_ENV_VARS.items()
}


# Iluvatar plugin control vars that are read directly via os.environ where they
# are used (NOT through this module) — registered here only so that
# vllm.envs.validate_environ() recognises them and does not warn (or, with
# fail_on_environ_validation, hard-fail) about "Unknown vLLM environment
# variable". Sources:
#   VLLM_ILU_PATCH_CHECK_SIGNATURE / _CHECK_FINGERPRINT / _VERBOSE
#       -> vllm_iluvatar/ilu_patch/general_patch.py
#   VLLM_ILUVATAR_ENABLE_STARTUP_PATCH
#       -> vllm_iluvatar/__init__.py (STARTUP_PATCH_ENV)
_ILU_GUARD_ENV_VARS: dict[str, Callable[[], Any]] = {
    "VLLM_ILU_PATCH_CHECK_SIGNATURE": _bool_reader(
        "VLLM_ILU_PATCH_CHECK_SIGNATURE", "1"
    ),
    "VLLM_ILU_PATCH_CHECK_FINGERPRINT": _bool_reader(
        "VLLM_ILU_PATCH_CHECK_FINGERPRINT", "1"
    ),
    "VLLM_ILU_PATCH_VERBOSE": _bool_reader("VLLM_ILU_PATCH_VERBOSE", "0"),
    "VLLM_ILUVATAR_ENABLE_STARTUP_PATCH": _bool_reader(
        "VLLM_ILUVATAR_ENABLE_STARTUP_PATCH", "0"
    ),
    "VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED": _bool_reader(
        "VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", "0"
    ),
}


def apply() -> None:
    """Inject Iluvatar env defaults and register env readers."""
    for key, value in _ILU_DEFAULTS.items():
        os.environ.setdefault(key, value)
        logger.debug("ILU envs: setdefault %s=%s", key, value)

    import vllm.envs as envs

    envs.environment_variables.update(_ILU_ENV_VARS)
    envs.environment_variables.update(_ILU_ENV_ALIASES)
    envs.environment_variables.update(_ILU_CANONICAL_ONLY_ENV_VARS)
    envs.environment_variables.update(_ILU_GUARD_ENV_VARS)
    logger.debug(
        "ILU envs: registered %d canonical + %d legacy-alias + "
        "%d canonical-only + %d guard env vars",
        len(_ILU_ENV_VARS),
        len(_ILU_ENV_ALIASES),
        len(_ILU_CANONICAL_ONLY_ENV_VARS),
        len(_ILU_GUARD_ENV_VARS),
    )
