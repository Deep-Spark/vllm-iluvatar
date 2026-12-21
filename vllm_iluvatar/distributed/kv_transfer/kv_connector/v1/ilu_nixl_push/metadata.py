# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Iluvatar extensions for the official NIXL push connector metadata."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorWorkerMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NIXL_CONNECTOR_VERSION,
    NixlAgentMetadata,
    NixlConnectorMetadata,
    NixlHandshakePayload,
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    HeartbeatInfo as NixlHeartbeatInfo,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    ReqMeta as NixlReqMeta,
)

from ..ilu_nixl_common.types import (
    HmaTransferRoute as HmaTransferRoute,
)
from ..ilu_nixl_common.types import (
    RegionPairing as RegionPairing,
)
from ..ilu_nixl_common.types import (
    SemanticTransferRegion,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Preserve exact public type identity for msgspec serialization & external callers.
IluNixlPushTransferRegion = SemanticTransferRegion

# Single authoritative D-side registration / receive timeout configuration.
DEFAULT_PUSH_REGISTRATION_TIMEOUT_S = 480.0
PUSH_REGISTRATION_TIMEOUT_KEY = "push_registration_timeout"

# Router / Worker teardown control-plane protocol constants (vllm-router v1).
WORKER_CTRL_REGISTER_MSG = "worker_ctrl_register"
WORKER_CTRL_REGISTERED_REPLY = b"worker_registered"
TEARDOWN_COMPLETE_MSG = "teardown_complete"
TEARDOWN_RESULT_OK = b"teardown_complete"
TEARDOWN_RESULT_FAILED = b"teardown_failed"
# Wildcard sentinel used by ProxyRegistrationMixin on keepalive drop to
# symmetrically tear down all cached remote peer connections on local workers
# before re-registering with vllm-router.
DISCONNECT_ALL_ENGINE_ID = "*"


def resolve_push_registration_timeout(kv_transfer_config: Any) -> float:
    """Resolve ``push_registration_timeout`` without legacy alias fallbacks.

    Only ``push_registration_timeout`` is honoured; legacy ``recv_timeout`` and
    ``decoder_kv_blocks_ttl`` are intentionally ignored so deployment scripts
    have a single unambiguous knob (default: ``480.0`` seconds).
    """
    raw = None
    get_extra = getattr(kv_transfer_config, "get_from_extra_config", None)
    if callable(get_extra):
        raw = get_extra(PUSH_REGISTRATION_TIMEOUT_KEY, None)
    else:
        extra_cfg = getattr(kv_transfer_config, "kv_connector_extra_config", None)
        if isinstance(extra_cfg, dict):
            raw = extra_cfg.get(PUSH_REGISTRATION_TIMEOUT_KEY)
    if raw is not None:
        timeout = float(raw)
        if timeout <= 0:
            raise ValueError(
                f"{PUSH_REGISTRATION_TIMEOUT_KEY} must be > 0, got {timeout}"
            )
        return timeout
    return DEFAULT_PUSH_REGISTRATION_TIMEOUT_S


@dataclass
class PushObservabilityStats:
    """Lightweight observability counters for push overlap and control plane."""

    wait_push_reg_count: int = 0
    wait_push_reg_total_ms: float = 0.0
    wait_push_reg_max_ms: float = 0.0
    tail_chunk_exposed_count: int = 0
    tail_chunk_exposed_total_ms: float = 0.0
    tail_chunk_exposed_max_ms: float = 0.0
    compiled_xfer_submissions: int = 0
    fast_err_notifs_sent: int = 0
    duplicate_notifs_ignored: int = 0
    skipped_redundant_push_regs: int = 0
    completed_early_buffered: int = 0
    lease_renewal_capped: int = 0
    registration_acks: int = 0
    registration_retries: int = 0
    registration_relays: int = 0
    registration_cancels: int = 0

    def record_wait_push_reg(self, wait_ms: float) -> None:
        if wait_ms < 0.0:
            wait_ms = 0.0
        self.wait_push_reg_count += 1
        self.wait_push_reg_total_ms += wait_ms
        if wait_ms > self.wait_push_reg_max_ms:
            self.wait_push_reg_max_ms = wait_ms

    def record_tail_chunk_exposed(self, exposed_ms: float) -> None:
        if exposed_ms < 0.0:
            exposed_ms = 0.0
        self.tail_chunk_exposed_count += 1
        self.tail_chunk_exposed_total_ms += exposed_ms
        if exposed_ms > self.tail_chunk_exposed_max_ms:
            self.tail_chunk_exposed_max_ms = exposed_ms

    def snapshot(self) -> dict[str, int | float]:
        return {
            "registration_acks": self.registration_acks,
            "registration_retries": self.registration_retries,
            "registration_relays": self.registration_relays,
            "registration_cancels": self.registration_cancels,
            "wait_push_reg_count": self.wait_push_reg_count,
            "wait_push_reg_avg_ms": (
                self.wait_push_reg_total_ms / self.wait_push_reg_count
                if self.wait_push_reg_count
                else 0.0
            ),
            "wait_push_reg_max_ms": self.wait_push_reg_max_ms,
            "tail_chunk_exposed_count": self.tail_chunk_exposed_count,
            "tail_chunk_exposed_avg_ms": (
                self.tail_chunk_exposed_total_ms / self.tail_chunk_exposed_count
                if self.tail_chunk_exposed_count
                else 0.0
            ),
            "tail_chunk_exposed_max_ms": self.tail_chunk_exposed_max_ms,
            "compiled_xfer_submissions": self.compiled_xfer_submissions,
            "fast_err_notifs_sent": self.fast_err_notifs_sent,
            "duplicate_notifs_ignored": self.duplicate_notifs_ignored,
            "skipped_redundant_push_regs": self.skipped_redundant_push_regs,
            "completed_early_buffered": self.completed_early_buffered,
            "lease_renewal_capped": self.lease_renewal_capped,
        }


@dataclass
class RegistrationSafety(KVConnectorWorkerMetadata):
    # request, allocation epoch, decoder worker, confirmed drained
    events: set[tuple[str, str, int, bool]] = field(default_factory=set)

    def aggregate(self, other):
        assert isinstance(other, RegistrationSafety)
        return RegistrationSafety(self.events | other.events)


@dataclass
class HeartbeatInfo(NixlHeartbeatInfo):
    # Remote P PP topology (from kv_transfer_params on decode requests).
    pp_size: int = 1
    pp_split: str = ""


@dataclass
class ReqMeta(NixlReqMeta):
    # Remote P PP topology (from kv_transfer_params pp_size / pp_split).
    remote_pp_size: int = 1
    remote_pp_split: str = ""
    # Per D-side transfer-group start offset in P's full prompt block list
    # (-1 for clipped groups such as SWA, CircularBuffer, or Mamba).
    remote_block_starts: list[int] | None = None
    # Per P-side transfer-group chunk offset (-1 for tail-only state/ring groups).
    chunk_block_offsets: list[int] | None = None
    # Prompt length used by E25 ConsumerPrefixState validation (-1 = unspecified).
    prompt_token_len: int = -1

    @property
    def engine_id(self) -> str | None:
        """Expose remote producer engine_id for E25 ConsumerPrefixState."""
        remote = getattr(self, "remote", None)
        return getattr(remote, "engine_id", None) if remote is not None else None


@dataclass
class IluNixlPushHandshakePayload(NixlHandshakePayload):
    agent_metadata_bytes: bytes | tuple[int, bytes]
    # Required on every PP rank, even when no local layer owns MTP state.
    mtp_depth: int
    main_kv_format: str = "none"
    indexer_kv_layout: str = "legacy"


@dataclass
class IluNixlPushAgentMetadata(NixlAgentMetadata):
    pp_split: str = ""
    pp_rank: int = 0
    tp_rank: int = 0
    layer_region_ids: dict[str, list[int]] | None = None
    region_ids_by_group: list[list[int]] | None = None
    transfer_regions: list[IluNixlPushTransferRegion] | None = None
    # Distance between consecutive blocks in one packed slab; 0 if unpacked.
    packed_block_stride: int = 0
    wire_cache_dtype: str = ""
    kv_buffer_memory_type: str = "VRAM"
    virtual_packed: bool = False
    kv_layer_end: int | None = None
    swa_bounded_replay: bool | None = None
    skip_layers: list[str] | None = None
    kv_source_layers: list[int] | None = None
    index_source_layers: list[int] | None = None
    compress_ratios: list[int] | None = None
    main_kv_format: str = "none"
    indexer_kv_layout: str = "legacy"
    supports_sequenced_registration_ack: bool = False
    registration_writer: bool = True
    supports_remote_block_starts: bool = True
    group_is_ssm: list[bool] | None = None


_GLM_FP8_KV_MODEL_TYPES = ("glm_loop", "glm_loop_text", "glm_moe_dsa")


def _extract_model_type(vllm_config: Any) -> str:
    model_cfg = getattr(vllm_config, "model_config", None)
    hf_text = getattr(model_cfg, "hf_text_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None)
    return str(
        getattr(hf_text, "model_type", None) or getattr(hf_cfg, "model_type", "") or ""
    )


def requires_glm_or_pp_topology_compat_hash(vllm_config: Any) -> bool:
    """Return True when PP/speculator-agnostic compat_hash must be computed and enforced."""
    if vllm_config is None:
        return False
    from ..ilu_nixl_common.pp_topology import resolve_pp_topology

    if resolve_pp_topology(vllm_config) is not None:
        return True
    cache_cfg = getattr(vllm_config, "cache_config", None)
    cache_dtype = str(getattr(cache_cfg, "cache_dtype", "") or "").lower()
    return (
        cache_dtype.startswith("fp8")
        and _extract_model_type(vllm_config) in _GLM_FP8_KV_MODEL_TYPES
    )


def expected_glm_fp8_kv_scale_layers(vllm_config: Any) -> tuple[str, ...]:
    """Return canonical FP8 KV attention layer keys required by the full model.

    PP-agnostic: every PP stage computes the same complete layer set so both P
    and D validate full-table coverage and derive identical compatibility hashes.
    """
    model_type = _extract_model_type(vllm_config)
    if model_type not in _GLM_FP8_KV_MODEL_TYPES:
        return ()

    model_cfg = getattr(vllm_config, "model_config", None)
    hf_text = getattr(model_cfg, "hf_text_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None)
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    has_mtp = (
        spec_cfg is not None
        and getattr(spec_cfg, "method", None) == "mtp"
        and int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0) > 0
    )

    def _resolve_num_mtp_layers() -> int:
        draft_cfg = getattr(spec_cfg, "draft_model_config", None)
        for cfg in (
            getattr(draft_cfg, "hf_text_config", None),
            getattr(draft_cfg, "hf_config", None),
            hf_text,
            hf_cfg,
        ):
            val = getattr(cfg, "num_nextn_predict_layers", None)
            if val is not None and int(val) > 0:
                return int(val)
        return 1

    layers: list[str] = []
    if model_type in ("glm_loop", "glm_loop_text"):
        from ..ilu_nixl_common.pp_topology import resolve_pp_topology

        topo = resolve_pp_topology(vllm_config)
        if topo is not None:
            effective_layers = int(topo.effective_num_layers)
            physical_layers = int(topo.physical_num_layers)
        else:
            text_cfg = hf_text if hf_text is not None else hf_cfg
            if text_cfg is not None and all(
                hasattr(text_cfg, attr)
                for attr in (
                    "loop_prelude_layers",
                    "loop_layers",
                    "loop_cycles",
                    "loop_coda_layers",
                )
            ):
                from vllm_iluvatar.models.glm_loop.layout import GlmLoopLayout

                layout = GlmLoopLayout.from_config(text_cfg)
                effective_layers = int(layout.effective_layers)
                physical_layers = int(layout.physical_layers)
            else:
                effective_layers = int(model_cfg.get_total_num_hidden_layers())
                physical_layers = int(
                    getattr(text_cfg, "_glm_loop_physical_num_hidden_layers", None)
                    or getattr(text_cfg, "num_hidden_layers", effective_layers)
                )

        layers.extend(f"layers.{idx}.self_attn.attn" for idx in range(effective_layers))
        if has_mtp:
            num_mtp = _resolve_num_mtp_layers()
            layers.extend(
                f"layers.{physical_layers + m}.mtp_block.self_attn.attn"
                for m in range(num_mtp)
            )
        return tuple(layers)

    # glm_moe_dsa: non-looped layers; MTP layers register under
    # layers.{num_hidden_layers + m}.self_attn.attn (no .mtp_block. marker).
    num_layers_raw = (
        getattr(hf_text, "num_hidden_layers", None)
        or getattr(hf_cfg, "num_hidden_layers", None)
        or model_cfg.get_total_num_hidden_layers()
    )
    num_layers = int(num_layers_raw)
    layers.extend(f"layers.{idx}.self_attn.attn" for idx in range(num_layers))
    if has_mtp:
        num_mtp = _resolve_num_mtp_layers()
        layers.extend(f"layers.{num_layers + m}.self_attn.attn" for m in range(num_mtp))
    return tuple(layers)


def _validate_local_glm_fp8_kv_scales(
    vllm_config: Any,
    expected: float | dict[str, float],
    source_desc: str,
) -> None:
    """Verify locally instantiated GLM FP8 KV layers are frozen to ``expected``."""
    import math

    from vllm_iluvatar.models.glm_moe_dsa.attention import (
        canonicalize_glm_dsa_fp8_kv_scale_key,
    )

    compilation_cfg = getattr(vllm_config, "compilation_config", None)
    forward_ctx = getattr(compilation_cfg, "static_forward_context", None)
    if not isinstance(forward_ctx, dict) or not forward_ctx:
        return

    for layer_name, layer in forward_ctx.items():
        if not (
            getattr(layer, "use_fp8_kv", False) or getattr(layer, "use_fp8_attn", False)
        ):
            continue
        k_scale = getattr(layer, "_k_scale", None)
        if k_scale is None:
            continue
        if not bool(getattr(layer, "_fp8_kv_scale_frozen", False)):
            raise ValueError(
                f"GLM FP8 KV layer {layer_name!r} is not frozen before PD KV "
                f"transfer (source={getattr(layer, '_fp8_kv_scale_source', 'unknown')!r}, "
                f"expected from {source_desc}). Set the FP8 KV scale env var before "
                "model initialization."
            )
        actual = float(k_scale.detach().reshape(-1)[0].item())
        if not math.isfinite(actual) or actual <= 0.0:
            raise ValueError(
                f"GLM FP8 KV layer {layer_name!r} has invalid _k_scale={actual!r}."
            )
        if isinstance(expected, dict):
            canon = canonicalize_glm_dsa_fp8_kv_scale_key(layer_name)
            if canon not in expected:
                raise ValueError(
                    f"Locally instantiated GLM FP8 KV layer {layer_name!r} "
                    f"(canonical={canon!r}) is missing from calibrated scale table "
                    f"{source_desc}."
                )
            target = expected[canon]
        else:
            target = expected
        if not math.isclose(actual, target, rel_tol=1e-6, abs_tol=1e-12):
            raise ValueError(
                f"GLM FP8 KV layer {layer_name!r} runtime _k_scale={actual:.12g} "
                f"diverges from {source_desc} scale {target:.12g}. Ensure P and D "
                "load the same calibration table before model initialization."
            )


def _glm_fp8_kv_scale_digest(vllm_config: Any) -> str | None:
    """Validate and return a canonical digest of GLM DSA/Loop FP8 KV scales.

    GLM DSA / GLM-Loop packed 640-byte FP8 KV rows carry no per-token scale;
    both Prefill and Decode must use identical per-layer ``_k_scale`` values
    before KV transfer. Uncalibrated ``online_amax`` or incomplete scale tables
    are rejected fail-closed so mismatched P/D scales can never pass handshake.
    """
    cache_cfg = getattr(vllm_config, "cache_config", None)
    cache_dtype = str(getattr(cache_cfg, "cache_dtype", "") or "").lower()
    if not cache_dtype.startswith("fp8"):
        return None
    model_type = _extract_model_type(vllm_config)
    if model_type not in _GLM_FP8_KV_MODEL_TYPES:
        return None

    import hashlib
    import json
    from pathlib import Path

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.models.glm_moe_dsa.attention import (
        _load_glm_dsa_fp8_kv_scale_table,
        _validate_glm_dsa_fp8_kv_scale_value,
        canonicalize_glm_dsa_fp8_kv_scale_key,
    )

    scale_env = ilu_envs.VLLM_ILU_GLM_DSA_FP8_KV_SCALE
    if scale_env:
        scale_val = _validate_glm_dsa_fp8_kv_scale_value(
            scale_env, "VLLM_ILU_GLM_DSA_FP8_KV_SCALE"
        )
        _validate_local_glm_fp8_kv_scales(
            vllm_config, scale_val, "VLLM_ILU_GLM_DSA_FP8_KV_SCALE"
        )
        return f"const:{scale_val:.12g}"

    scale_path = ilu_envs.VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH
    if scale_path:
        path = Path(scale_path)
        if not path.is_file():
            raise ValueError(
                f"VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH={scale_path!r} does not exist "
                f"or is not a file; PD FP8 KV transfer for {model_type!r} requires "
                "a readable, complete calibration table on both P and D."
            )
        table = _load_glm_dsa_fp8_kv_scale_table(str(path))
        # Preserve '.mtp_block.' distinctions so looped virtual layer indices
        # (e.g. layer 78) can never collide with MTP physical layer indices;
        # normalize only optional leading 'language_model.' / 'model.' prefixes.
        canonical_table: dict[str, float] = {
            canonicalize_glm_dsa_fp8_kv_scale_key(k): float(v) for k, v in table.items()
        }
        required_layers = expected_glm_fp8_kv_scale_layers(vllm_config)
        missing = [layer for layer in required_layers if layer not in canonical_table]
        if missing:
            preview = ", ".join(missing[:5])
            suffix = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            raise ValueError(
                f"VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH={scale_path!r} is incomplete "
                f"for {model_type!r}: missing {len(missing)}/{len(required_layers)} "
                f"required FP8 KV scale entries ({preview}{suffix}). Every virtual "
                "layer and explicit '.mtp_block.' MTP layer must be calibrated so "
                "no layer falls back to online amax in PD mode."
            )
        _validate_local_glm_fp8_kv_scales(
            vllm_config,
            canonical_table,
            f"VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH={scale_path!r}",
        )
        normalized = [
            (layer, round(canonical_table[layer], 12))
            for layer in sorted(required_layers)
        ]
        blob = json.dumps(normalized, separators=(",", ":")).encode("utf-8")
        return "table:" + hashlib.sha256(blob).hexdigest()[:16]

    raise ValueError(
        f"PD KV transfer with FP8 KV cache for {model_type!r} cannot use "
        "uncalibrated online amax scaling because Prefill (e.g. eager first "
        "batch) and Decode (e.g. V2 warmup / CUDA-graph decode) freeze different "
        "per-layer scales. Provide the same complete per-layer calibration table "
        "via VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH or an explicit shared float via "
        "VLLM_ILU_GLM_DSA_FP8_KV_SCALE on both P and D, or use "
        "--kv-cache-dtype bfloat16."
    )


def compute_ilu_push_compatibility_hash(
    vllm_config: "VllmConfig",
    transfer_mode: str = "push",
) -> str:
    """Compute PP/speculator/backend-agnostic compatibility hash for PD handshake."""
    from vllm import __version__ as vllm_version
    from vllm.config.utils import hash_factors

    from vllm_iluvatar.models.deepseek_v41.compressed_kv import format_factors

    from ..ilu_nixl_common.pp_topology import resolve_pp_topology

    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    hf_text = getattr(model_config, "hf_text_config", None)
    model_type = _extract_model_type(vllm_config)
    is_hma_enabled = not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager

    factors: dict[str, Any] = {
        "vllm_version": vllm_version,
        "nixl_connector_version": NIXL_CONNECTOR_VERSION,
        "model": model_config.model,
        "model_type": model_type,
        "dtype": str(model_config.dtype),
        "num_kv_heads": model_config.get_total_num_kv_heads(),
        "head_size": model_config.get_head_size(),
        "num_hidden_layers": model_config.get_total_num_hidden_layers(),
        "cache_dtype": str(cache_config.cache_dtype),
        "is_hma_enabled": is_hma_enabled,
        "transfer_mode": transfer_mode,
    }
    topo = resolve_pp_topology(vllm_config)
    if topo is not None:
        factors["pp_effective_layers"] = topo.effective_num_layers
        factors["pp_physical_layers"] = topo.physical_num_layers
        factors["loop_kv_cache_swa"] = bool(
            getattr(hf_text, "loop_kv_cache_swa", False)
        )
    fp8_scale_digest = _glm_fp8_kv_scale_digest(vllm_config)
    if fp8_scale_digest is not None:
        factors["glm_fp8_kv_scale"] = fp8_scale_digest
    factors.update(format_factors())
    return hash_factors(factors)


@dataclass
class ChunkPushPlan:
    """Immutable, per-request chunked-bulk WRITE plan captured at arm time."""

    request_id: str
    # P local logical block ids, one list per transferable KV group.
    local_block_ids: list[list[int]]
    decode_engine_id: str
    remote_request_id: str
    prefill_tokens: int
    layer_start: int
    layer_end: int
    prefill_chunk_index: int = 0
    is_last_chunk: bool = True
    block_offsets: tuple[int, ...] = ()
    registration: dict[str, Any] = field(default_factory=dict)
    ordered_layers: list[str] = field(default_factory=list)
    armed_at: float = 0.0

    def key(self) -> tuple[str, int]:
        return self.request_id, self.prefill_chunk_index


@dataclass
class ChunkPushReqMeta:
    """P-side metadata for one prefill chunk of a non-layerwise push request."""

    local_block_ids: BlockIds
    decode_engine_id: str | None
    prefill_tokens: int
    block_offsets: tuple[int, ...] = ()
    chunk_index: int = 0
    is_last_chunk: bool = True
    protocol_version: int = 1
    # --- heterogeneous dtype (P BF16 -> D FP8) only --------------------- #
    quant_block_ids: BlockIds = ()
    quant_first_pages: tuple[int, ...] = ()
    num_valid_tokens: int = 0
    requantize_block_ids: BlockIds = ()


class IluNixlPushConnectorMetadata(NixlConnectorMetadata):
    """NIXL metadata carrying remote PP topology, chunked-bulk sends, and E25 receipts."""

    def __init__(self) -> None:
        super().__init__()
        self.reqs_to_send_chunked: dict[ReqId, ChunkPushReqMeta] = {}
        self.producer_peers: dict[ReqId, str] = {}
        # ``(engine_id, teardown_id)`` pairs so workers can ignore stale
        # disconnect metadata after a peer has already torn down / reconnected.
        self.disconnected_engines: tuple[tuple[str, int], ...] = ()
        self.expired_recv_reqs: tuple[str, ...] = ()
        self.failed_recv_reqs: tuple[str, ...] = ()
        self.aborted_recv_reqs: tuple[str, ...] = ()
        self.aborted_chunk_send_reqs: tuple[str, ...] = ()
        self.source_full_ready_receipts: dict[str, Any] = {}
        self.source_state_endpoints: dict[str, Any] = {}

    def _add_new_req(
        self,
        local_block_ids,
        kv_transfer_params,
        local_num_computed_blocks: tuple[int, ...] = (),
        awaiting_kvs: bool = False,
        remote_block_starts: list[int] | None = None,
        prompt_token_len: int = -1,
    ) -> ReqMeta:
        return ReqMeta(
            local_block_ids=local_block_ids,
            local_physical_block_ids=local_block_ids,
            tp_size=kv_transfer_params.get("tp_size") or 1,
            dcp_size=kv_transfer_params.get("dcp_size") or 1,
            remote_block_size=kv_transfer_params.get("remote_block_size"),
            pp_size=kv_transfer_params.get("pp_size") or 1,
            local_num_computed_blocks=local_num_computed_blocks,
            awaiting_kvs=awaiting_kvs,
            remote_pp_size=kv_transfer_params.get("pp_size") or 1,
            remote_pp_split=kv_transfer_params.get("pp_split") or "",
            remote_block_starts=remote_block_starts,
            prompt_token_len=prompt_token_len,
        )

    def add_new_req_to_recv(
        self,
        request_id: ReqId,
        local_block_ids: BlockIds,
        kv_transfer_params: dict[str, Any],
        local_num_computed_blocks: tuple[int, ...] = (),
        awaiting_kvs: bool = False,
        remote_block_starts: list[int] | None = None,
        prompt_token_len: int = -1,
    ):
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
            RemoteMeta,
        )

        req = self._add_new_req(
            local_block_ids,
            kv_transfer_params,
            local_num_computed_blocks,
            awaiting_kvs,
            remote_block_starts=remote_block_starts,
            prompt_token_len=prompt_token_len,
        )
        req.remote = RemoteMeta(
            block_ids=kv_transfer_params["remote_block_ids"],
            engine_id=kv_transfer_params["remote_engine_id"],
            request_id=kv_transfer_params["remote_request_id"],
            host=kv_transfer_params["remote_host"],
            port=kv_transfer_params["remote_port"],
            blocks_expiry_time=kv_transfer_params.get("remote_blocks_expiry_time"),
            num_tokens=kv_transfer_params.get("remote_num_tokens"),
        )
        self.reqs_to_recv[request_id] = req

    def add_chunk_req(
        self,
        request_id: ReqId,
        chunk_meta: ChunkPushReqMeta,
    ) -> None:
        self.reqs_to_send_chunked[request_id] = chunk_meta
