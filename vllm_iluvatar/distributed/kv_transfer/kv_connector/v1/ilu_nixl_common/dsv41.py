# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 topology facts and validation helpers shared across Ilu NIXL connectors."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from vllm.distributed.utils import get_pp_indices
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)

from vllm_iluvatar import envs as ilu_envs

from ..skip_layers import producer_last_layer
from .handshake_validation import (
    validate_indexer_kv_layout,
    validate_main_kv_format,
)
from .pp_topology import parse_pp_stage_layer_sets, pp_stage_layer_set

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

_DSV41_MODEL_TYPES = ("deepseek_v41", "deepseek_v41_text")


def _hf_text_config(vllm_config: Any) -> Any:
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return None
    hf = getattr(model_config, "hf_text_config", None)
    if hf is None:
        hf = getattr(model_config, "hf_config", None)
    return getattr(hf, "text_config", hf)


def is_dsv41_config(vllm_config: Any) -> bool:
    hf = _hf_text_config(vllm_config)
    model_type = getattr(hf, "model_type", None)
    # Reject MagicMock / non-string sentinels from unit-test doubles.
    return isinstance(model_type, str) and model_type in _DSV41_MODEL_TYPES


def resolve_swa_bounded_replay(vllm_config: Any) -> bool:
    """Mirror ``deepseek_v41.attention._resolve_swa_bounded_replay`` purely."""
    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is None or not getattr(cache_config, "swa_bounded_replay", True):
        return False
    if not getattr(vllm_config, "use_v2_model_runner", False):
        return False
    parallel_config = getattr(vllm_config, "parallel_config", None)
    return not (
        parallel_config is not None
        and getattr(parallel_config, "prefill_context_parallel_size", 1) > 1
    )


def resolve_quantized_kv_format(name: str):
    """Resolve ``i8g64`` / ``i4g32`` codec across pre/post-merge IxFormer paths."""
    try:
        from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_format import (
            resolve_quant_format,
        )
    except ModuleNotFoundError:
        from ixformer.inference.functions.models.deepseek_v41.kv.float.quantized_kv_format import (
            resolve_quant_format,
        )
    return resolve_quant_format(name)


def resolve_main_kv_format_name(vllm_config: Any = None) -> str:
    from vllm_iluvatar.models.deepseek_v41.compressed_kv import raw_main_kv_format_name

    value = raw_main_kv_format_name(vllm_config)
    if value == "none":
        return "none"
    return resolve_quantized_kv_format(value).name


def resolve_indexer_kv_layout_name() -> str:
    from vllm_iluvatar.models.deepseek_v41.indexer_kv import indexer_kv_layout

    layout = indexer_kv_layout()
    if (
        layout == "legacy"
        and ilu_envs.is_set("VLLM_ILU_INDEXER_KV_DTYPE")
        and ilu_envs.VLLM_ILU_INDEXER_KV_DTYPE == "int8"
    ):
        return "legacy_int8"
    return layout


@dataclass(frozen=True)
class Dsv41Layout:
    num_hidden_layers: int
    kv_source_layers: tuple[int, ...]
    index_source_layers: tuple[int, ...]
    compress_ratios: tuple[int, ...]
    swa_bounded_replay: bool
    producer_layer_end: int | None
    main_kv_format: str = "none"
    indexer_kv_layout: str = "legacy"

    @property
    def kv_layer_end(self) -> int | None:
        """Half-open upper bound ``producer_layer_end + 1`` when truncated."""
        if self.producer_layer_end is None:
            return None
        return min(self.num_hidden_layers, self.producer_layer_end + 1)


def wire_dsv41_layout(
    layout: Dsv41Layout | None,
    *,
    host_staging_producer: bool = False,
    hetero_enabled: bool = False,
) -> Dsv41Layout | None:
    """Return the wire-visible DSv4.1 layout for handshake & format checks."""
    if layout is not None and host_staging_producer and hetero_enabled:
        return replace(
            layout,
            main_kv_format="none",
            indexer_kv_layout="legacy",
        )
    return layout


def resolve_wire_format_tags(
    layout: Dsv41Layout | None,
    *,
    host_staging_producer: bool = False,
    hetero_enabled: bool = False,
    vllm_config: Any = None,
) -> tuple[str, str]:
    """Return ``(main_kv_format, indexer_kv_layout)`` visible on the wire.

    Under ``hetero_kv_dtype`` / FP8 wire staging, both producer and consumer
    speak ``("none", "legacy")``. For homogeneous non-DSV4.1 models
    (``layout is None``), main KV format is resolved exclusively through the
    registered ``CompressedKVPolicy`` (if any), so models without a compressed
    KV policy ignore stale ``VLLM_ILU_DS41_*`` env vars and never import
    ``ixformer`` on NVIDIA decode nodes.
    """
    if hetero_enabled:
        return "none", "legacy"
    wire = wire_dsv41_layout(
        layout,
        host_staging_producer=host_staging_producer,
        hetero_enabled=hetero_enabled,
    )
    if wire is not None:
        return wire.main_kv_format, wire.indexer_kv_layout
    idx_layout = (
        "legacy_int8"
        if ilu_envs.is_set("VLLM_ILU_INDEXER_KV_DTYPE")
        and ilu_envs.VLLM_ILU_INDEXER_KV_DTYPE == "int8"
        else "legacy"
    )
    if vllm_config is not None:
        from vllm_iluvatar.v1.worker.gpu.compressed_kv_policy import (
            resolve_compressed_kv_policy,
        )

        policy = resolve_compressed_kv_policy(vllm_config)
        if policy is not None:
            raw_fmt = policy.raw_format_name(vllm_config)
            if raw_fmt != "none":
                return resolve_quantized_kv_format(raw_fmt).name, idx_layout
    return "none", idx_layout


def resolve_compat_format_factors(
    vllm_config: Any,
    *,
    hetero_enabled: bool = False,
) -> dict[str, Any]:
    """Return KV codec compatibility-hash factors for ``vllm_config``.

    Hetero wire endpoints omit compute-side codecs; homogeneous models
    registered in ``compressed_kv_policy`` (e.g. DeepSeek-V4.1, GLM-5.3-Flash)
    delegate to their policy-scoped ``format_factors``; all other models only
    include non-DSV4.1 indexer / GLM-DSA factors without importing ``ixformer``
    or reading stale ``VLLM_ILU_DS41_*`` environment variables.
    """
    if hetero_enabled:
        return {}
    if is_dsv41_config(vllm_config):
        from vllm_iluvatar.models.deepseek_v41.compressed_kv import format_factors

        return format_factors(vllm_config)
    from vllm_iluvatar.models.glm_moe_dsa.kv_compatibility import (
        glm_dsa_int8_compat_factors,
    )

    factors: dict[str, Any] = glm_dsa_int8_compat_factors()
    if vllm_config is not None:
        from vllm_iluvatar.v1.worker.gpu.compressed_kv_policy import (
            resolve_compressed_kv_policy,
        )

        policy = resolve_compressed_kv_policy(vllm_config)
        if policy is not None and policy.raw_format_name(vllm_config) != "none":
            from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
                main_kv_format_factors,
                main_kv_format_for_config,
            )

            factors.update(
                main_kv_format_factors(main_kv_format_for_config(vllm_config))
            )
    return factors


def valid_dsv41_compression_shape(vllm_config: Any, layout: Dsv41Layout) -> bool:
    """1017 may include one zero ratio for each auxiliary MTP layer."""
    depth = layout.num_hidden_layers
    if depth <= 0 or len(layout.compress_ratios) < depth:
        return False
    tail = layout.compress_ratios[depth:]
    n_mtp = getattr(_hf_text_config(vllm_config), "num_nextn_predict_layers", 0)
    return not tail or (len(tail) == n_mtp and not any(tail))


def resolve_dsv41_geometry(vllm_config: VllmConfig | Any) -> Dsv41Layout | None:
    """Resolve layer ownership without importing device-specific KV codecs."""
    if not is_dsv41_config(vllm_config):
        return None
    hf = _hf_text_config(vllm_config)
    kv_sources = tuple(int(x) for x in (getattr(hf, "kv_source_layer_ids", None) or ()))
    index_sources = tuple(
        int(x) for x in (getattr(hf, "index_source_layer_ids", None) or ())
    )
    compress_ratios = tuple(
        int(x) for x in (getattr(hf, "compress_ratios", None) or ())
    )
    num_layers = int(getattr(hf, "num_hidden_layers", len(compress_ratios)))
    swa_replay = resolve_swa_bounded_replay(vllm_config)
    last_layer = producer_last_layer(vllm_config) if swa_replay else None
    return Dsv41Layout(
        num_hidden_layers=num_layers,
        kv_source_layers=kv_sources,
        index_source_layers=index_sources,
        compress_ratios=compress_ratios,
        swa_bounded_replay=swa_replay,
        producer_layer_end=last_layer,
    )


def resolve_dsv41_layout(vllm_config: VllmConfig | Any) -> Dsv41Layout | None:
    """Resolve the geometry and the on-wire format of a V4.1 model."""
    geometry = resolve_dsv41_geometry(vllm_config)
    if geometry is None:
        return None
    return replace(
        geometry,
        main_kv_format=resolve_main_kv_format_name(vllm_config),
        indexer_kv_layout=resolve_indexer_kv_layout_name(),
    )


def effective_pp_producer_stages(
    consumer_pp_rank: int,
    consumer_pp_split: str,
    producer_pp_split: str,
    *,
    dsv41_layout: Dsv41Layout | None = None,
    kv_layer_end: int | None = None,
) -> tuple[int, ...]:
    """Return producer PP stages owning transferable layers for one consumer stage.

    Under DeepSeek-V4.1 ``swa_bounded_replay``, every SWA, compressor ring, and
    PP forwarder replica is in ``skip_layers``, so ONLY ``kv_source_layers``
    own transferable KV regions. Source-free producer stages are omitted so
    they skip dummy notifications and D's expected set matches the real edges.
    """
    d_layers = pp_stage_layer_set(consumer_pp_split, consumer_pp_rank)
    eff_layer_end = kv_layer_end
    if eff_layer_end is None and dsv41_layout is not None:
        eff_layer_end = dsv41_layout.kv_layer_end
    if eff_layer_end is not None:
        d_layers = frozenset(idx for idx in d_layers if idx < eff_layer_end)
    if (
        dsv41_layout is not None
        and dsv41_layout.swa_bounded_replay
        and dsv41_layout.kv_source_layers
    ):
        d_layers = d_layers.intersection(dsv41_layout.kv_source_layers)
    if not d_layers:
        return ()
    return tuple(
        rank
        for rank, layers in enumerate(parse_pp_stage_layer_sets(producer_pp_split))
        if not layers.isdisjoint(d_layers)
    )


def effective_pp_producers(
    consumer_pp_rank: int,
    consumer_pp_split: str,
    producer_pp_split: str,
    *,
    dsv41_layout: Dsv41Layout | None = None,
    kv_layer_end: int | None = None,
) -> int:
    """Count producer PP stages that own transferable layers for one consumer stage."""
    return len(
        effective_pp_producer_stages(
            consumer_pp_rank,
            consumer_pp_split,
            producer_pp_split,
            dsv41_layout=dsv41_layout,
            kv_layer_end=kv_layer_end,
        )
    )


def source_layer_pp_targets(
    local_start: int,
    local_end: int,
    remote_pp_split: str,
    *,
    dsv41_layout: Dsv41Layout | None = None,
    kv_layer_end: int | None = None,
) -> tuple[int, ...] | None:
    """Return remote PP stages sharing a real transferable source layer.

    ``None`` means this layout has no source-layer model (legacy path keeps
    raw PP-range overlap). An empty tuple means the local stage owns no
    transferable source layer and therefore needs no remote handshake edge.
    """
    if (
        dsv41_layout is None
        or not dsv41_layout.swa_bounded_replay
        or not dsv41_layout.kv_source_layers
    ):
        return None
    eff_layer_end = (
        kv_layer_end if kv_layer_end is not None else dsv41_layout.kv_layer_end
    )
    eff_local_end = (
        min(local_end, eff_layer_end) if eff_layer_end is not None else local_end
    )
    if local_start >= eff_local_end:
        return ()
    sources = frozenset(
        s for s in dsv41_layout.kv_source_layers if local_start <= s < eff_local_end
    )
    if not sources:
        return ()
    return tuple(
        rank
        for rank, layers in enumerate(parse_pp_stage_layer_sets(remote_pp_split))
        if not layers.isdisjoint(sources)
    )


def tp_sizes_compatible(tp_size: int, remote_tp_size: int) -> bool:
    """Whether two TP sizes divide one another (required for hetero handshakes)."""
    if tp_size <= 0 or remote_tp_size <= 0:
        return False
    larger, smaller = max(tp_size, remote_tp_size), min(tp_size, remote_tp_size)
    return larger % smaller == 0


def reconcile_seen_producer_coords(seen, expected):
    """Intersect pre-metadata ACK coordinates with the exact expected set."""
    expected_set = frozenset(expected)
    seen_set = frozenset(seen)
    return seen_set & expected_set, expected_set - seen_set


def evaluate_pre_quorum(seen, anonymous_count, expected):
    """Decide pre-metadata quorum: coordinate-exact set or legacy count.

    Returns ``(matched, valid_seen, missing, dropped)`` so callers can prune
    stale/wrong coordinates while preserving partial evidence for later ACKs.
    """
    expected_set = frozenset(expected)
    if not expected_set:
        return True, frozenset(), frozenset(), 0
    seen_set = frozenset(seen)
    if seen_set:
        valid = seen_set & expected_set
        missing = expected_set - valid
        return not missing, valid, missing, len(seen_set) - len(valid)
    matched = int(anonymous_count) >= len(expected_set)
    missing = frozenset() if matched else expected_set
    return matched, frozenset(), missing, 0


def pp_leader_for_remote_stage(
    local_pp_split: str,
    local_pp_rank: int,
    remote_pp_split: str,
    remote_pp_rank: int,
    *,
    dsv41_layout: Dsv41Layout | None = None,
) -> bool:
    """Whether this local stage is the first sender for a remote PP stage."""
    # The same exact layer sets drive leader selection and the ACK quorum.
    # Swapping the roles gives the local ranks that can register this peer.
    stages = effective_pp_producer_stages(
        remote_pp_rank, remote_pp_split, local_pp_split, dsv41_layout=dsv41_layout
    )
    return not stages or local_pp_rank == stages[0]


def tp_leader_for_remote(
    tp_rank: int,
    tp_size: int,
    remote_tp_size: int,
    remote_dcp_size: int = 1,
) -> bool:
    """Whether this local TP rank is the unique control sender for its slice."""
    if remote_dcp_size > 1:
        return True
    if not tp_sizes_compatible(tp_size, remote_tp_size):
        raise ValueError(
            "Heterogeneous push requires local/remote TP sizes to divide "
            f"one another: local={tp_size}, remote={remote_tp_size}"
        )
    if tp_size <= remote_tp_size:
        return True
    tp_ratio = tp_size // remote_tp_size
    return (tp_rank % tp_ratio) == 0


def producer_tp_ranks_for_consumer(
    consumer_tp_rank: int,
    consumer_tp_size: int,
    producer_tp_size: int,
) -> tuple[int, ...]:
    """Return producer TP ranks that must acknowledge one consumer TP slice.

    Mirrors ``TransferTopology.handshake_target_ranks`` and explicitly rejects
    non-integral TP ratios instead of silently electing wrong leaders/counts.
    """
    if (
        consumer_tp_size <= 0
        or producer_tp_size <= 0
        or consumer_tp_rank < 0
        or consumer_tp_rank >= consumer_tp_size
    ):
        raise ValueError(
            "Invalid tensor parallel slice: "
            f"consumer_tp_rank={consumer_tp_rank}, "
            f"consumer_tp_size={consumer_tp_size}, "
            f"producer_tp_size={producer_tp_size}"
        )
    if producer_tp_size >= consumer_tp_size:
        if producer_tp_size % consumer_tp_size:
            raise ValueError(
                "Heterogeneous push requires producer/consumer TP sizes to "
                f"divide one another: producer_tp_size={producer_tp_size}, "
                f"consumer_tp_size={consumer_tp_size}"
            )
        ratio = producer_tp_size // consumer_tp_size
        start = consumer_tp_rank * ratio
        return tuple(range(start, start + ratio))
    if consumer_tp_size % producer_tp_size:
        raise ValueError(
            "Heterogeneous push requires producer/consumer TP sizes to "
            f"divide one another: producer_tp_size={producer_tp_size}, "
            f"consumer_tp_size={consumer_tp_size}"
        )
    ratio = consumer_tp_size // producer_tp_size
    return (consumer_tp_rank // ratio,)


def validate_producer_kv_bound(
    layout: Dsv41Layout | None, kv_layer_end: int | None
) -> None:
    """Never treat a missing KV source as an intentionally empty PP slice."""
    if (
        layout is not None
        and layout.swa_bounded_replay
        and layout.kv_source_layers
        and kv_layer_end is not None
        and (
            type(kv_layer_end) is not int
            or kv_layer_end <= max(layout.kv_source_layers)
        )
    ):
        raise ValueError(
            f"DeepSeek-V4.1 kv_layer_end={kv_layer_end!r} does not cover "
            f"all KV sources {layout.kv_source_layers}"
        )


def expected_producer_coordinates(
    consumer_pp_rank: int,
    consumer_pp_split: str,
    producer_pp_split: str,
    *,
    consumer_tp_rank: int = 0,
    consumer_tp_size: int = 1,
    producer_tp_size: int = 1,
    dsv41_layout: Dsv41Layout | None = None,
    kv_layer_end: int | None = None,
) -> tuple[tuple[int, int], ...]:
    """Enumerate exact ``(producer_pp, producer_tp)`` ACK coordinates for a D slice."""
    validate_producer_kv_bound(dsv41_layout, kv_layer_end)
    tp_ranks = producer_tp_ranks_for_consumer(
        consumer_tp_rank, consumer_tp_size, producer_tp_size
    )
    stages = effective_pp_producer_stages(
        consumer_pp_rank,
        consumer_pp_split,
        producer_pp_split,
        dsv41_layout=dsv41_layout,
        kv_layer_end=kv_layer_end,
    )
    return tuple((pp_rank, tp_rank) for pp_rank in stages for tp_rank in tp_ranks)


def is_predictably_skipped_dsv41_stage(
    dsv41_layout: Dsv41Layout | None,
) -> bool:
    """Whether empty/inactive stages are excluded from ``effective_pp_producers``."""
    return bool(
        dsv41_layout is not None
        and dsv41_layout.swa_bounded_replay
        and dsv41_layout.kv_source_layers
    )


def legal_decode_cut_layers(layout: Dsv41Layout) -> tuple[int, ...]:
    """Valid stage start layers (rank >= 1) on a V4.1 consumer without forwarders."""
    valid: list[int] = []
    for start in range(1, layout.num_hidden_layers):
        first_compressed = next(
            (
                layer_id
                for layer_id in range(start, layout.num_hidden_layers)
                if layer_id < len(layout.compress_ratios)
                and layout.compress_ratios[layer_id] > 0
            ),
            None,
        )
        if first_compressed is None:
            valid.append(start)
            continue
        eligible = [s for s in layout.kv_source_layers if s <= first_compressed]
        kv_source = max(eligible) if eligible else None
        if kv_source is None or kv_source >= start:
            valid.append(start)
    return tuple(valid)


def _parse_pp_bounds(
    num_layers: int, pp_size: int, pp_split: str | None
) -> list[tuple[int, int]]:
    if pp_split:
        counts = [int(part.strip()) for part in pp_split.split(",") if part.strip()]
        if (
            len(counts) != pp_size
            or any(c <= 0 for c in counts)
            or sum(counts) != num_layers
        ):
            raise ValueError(
                f"Invalid PP partition {pp_split!r} for pp_size={pp_size}, "
                f"num_hidden_layers={num_layers}"
            )
        bounds: list[tuple[int, int]] = []
        cursor = 0
        for count in counts:
            bounds.append((cursor, cursor + count))
            cursor += count
        return bounds
    return [get_pp_indices(num_layers, rank, pp_size) for rank in range(pp_size)]


def validate_decode_pp_split(
    vllm_config: Any,
    layout: Dsv41Layout | None,
    pp_split: str | None = None,
) -> None:
    """Fail fast on D-side PP cuts that break a V4.1 KV-sharing group."""
    if layout is None or not layout.kv_source_layers:
        return
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if transfer is None or getattr(transfer, "kv_role", None) != "kv_consumer":
        return
    parallel_config = getattr(vllm_config, "parallel_config", None)
    pp_size = int(getattr(parallel_config, "pipeline_parallel_size", 1))
    if pp_size <= 1:
        return

    from vllm_iluvatar.models.deepseek_v41.pp_plan import _rank_needs

    effective_split = (
        pp_split if pp_split is not None else os.getenv("VLLM_PP_LAYER_PARTITION")
    )
    bounds = _parse_pp_bounds(layout.num_hidden_layers, pp_size, effective_split)
    bad_ranks: list[tuple[int, int, int, int, int]] = []
    for rank in range(1, pp_size):
        start, end = bounds[rank]
        forwarder, kv_source, _ = _rank_needs(
            start,
            end,
            layout.kv_source_layers,
            layout.index_source_layers,
            layout.compress_ratios,
        )
        if forwarder is not None and kv_source is not None:
            bad_ranks.append((rank, start, end, forwarder, kv_source))

    if bad_ranks:
        legal_cuts = legal_decode_cut_layers(layout)
        detail = ", ".join(
            f"rank {r} [{s}, {e}) strands layer {fwd} from kv_source {src}"
            for r, s, e, fwd, src in bad_ranks
        )
        raise ValueError(
            f"DeepSeek-V4.1 PD decode (pp_size={pp_size}) cannot cut inside a "
            f"KV-sharing group ({detail}). Valid non-zero stage start layers "
            f"for this model are {list(legal_cuts)}; set VLLM_PP_LAYER_PARTITION "
            "so every rank boundary lands on one of those layers."
        )


def validate_wire_format_tags(
    local_layout: Dsv41Layout | None,
    *,
    remote_engine_id: str,
    remote_main_kv_format: str = "none",
    remote_indexer_kv_layout: str = "legacy",
    local_main_kv_format: str | None = None,
    local_indexer_kv_layout: str | None = None,
    vllm_config: Any = None,
) -> bool:
    """Validate main KV codec and indexer layout tags; return True if quantized.

    Callers that publish FP8 wire staging should pass the advertised wire tags
    (``none`` / ``legacy``) via the local_* overrides so P's compute codecs
    are not compared against D's native FP8 pages.
    """
    if local_main_kv_format is None or local_indexer_kv_layout is None:
        default_main_fmt, default_idx_layout = resolve_wire_format_tags(
            local_layout, vllm_config=vllm_config
        )
        local_main_fmt = (
            local_main_kv_format
            if local_main_kv_format is not None
            else default_main_fmt
        )
        local_idx_layout = (
            local_indexer_kv_layout
            if local_indexer_kv_layout is not None
            else default_idx_layout
        )
    else:
        local_main_fmt = local_main_kv_format
        local_idx_layout = local_indexer_kv_layout
    requires_compat = validate_main_kv_format(
        local_main_fmt,
        remote_main_kv_format,
        remote_engine_id=remote_engine_id,
    )
    validate_indexer_kv_layout(
        local_idx_layout,
        remote_indexer_kv_layout,
        remote_engine_id=remote_engine_id,
    )
    return requires_compat


def validate_dsv41_peer_handshake(
    local_layout: Dsv41Layout | None,
    *,
    remote_engine_id: str,
    remote_swa_bounded_replay: bool | None,
    remote_kv_source_layers: tuple[int, ...] | list[int] | None,
    remote_index_source_layers: tuple[int, ...] | list[int] | None,
    remote_compress_ratios: tuple[int, ...] | list[int] | None,
    remote_main_kv_format: str = "none",
    remote_indexer_kv_layout: str = "legacy",
    local_main_kv_format: str | None = None,
    local_indexer_kv_layout: str | None = None,
    vllm_config: Any = None,
) -> bool:
    """Validate V4.1 P/D configuration symmetry."""
    requires_compat = validate_wire_format_tags(
        local_layout,
        remote_engine_id=remote_engine_id,
        remote_main_kv_format=remote_main_kv_format,
        remote_indexer_kv_layout=remote_indexer_kv_layout,
        local_main_kv_format=local_main_kv_format,
        local_indexer_kv_layout=local_indexer_kv_layout,
        vllm_config=vllm_config,
    )

    if local_layout is None:
        if remote_kv_source_layers is not None:
            raise RuntimeError(
                f"Remote engine {remote_engine_id} advertises DeepSeek-V4.1 "
                "metadata, but local model is not DeepSeek-V4.1."
            )
        return requires_compat

    if remote_swa_bounded_replay is None:
        raise RuntimeError(
            f"Remote engine {remote_engine_id} did not advertise "
            "swa_bounded_replay in handshake metadata; upgrade peer IluNixl."
        )
    if bool(remote_swa_bounded_replay) != local_layout.swa_bounded_replay:
        raise RuntimeError(
            f"DeepSeek-V4.1 swa_bounded_replay mismatch with remote engine "
            f"{remote_engine_id}: local={local_layout.swa_bounded_replay}, "
            f"remote={bool(remote_swa_bounded_replay)}"
        )

    if remote_kv_source_layers is not None and (
        tuple(remote_kv_source_layers) != local_layout.kv_source_layers
    ):
        raise RuntimeError(
            f"DeepSeek-V4.1 kv_source_layer_ids mismatch with remote engine "
            f"{remote_engine_id}: local={local_layout.kv_source_layers}, "
            f"remote={tuple(remote_kv_source_layers)}"
        )
    if remote_index_source_layers is not None and (
        tuple(remote_index_source_layers) != local_layout.index_source_layers
    ):
        raise RuntimeError(
            f"DeepSeek-V4.1 index_source_layer_ids mismatch with remote engine "
            f"{remote_engine_id}: local={local_layout.index_source_layers}, "
            f"remote={tuple(remote_index_source_layers)}"
        )
    if remote_compress_ratios is not None and (
        tuple(remote_compress_ratios) != local_layout.compress_ratios
    ):
        raise RuntimeError(
            f"DeepSeek-V4.1 compress_ratios mismatch with remote engine "
            f"{remote_engine_id}: local={local_layout.compress_ratios}, "
            f"remote={tuple(remote_compress_ratios)}"
        )
    return requires_compat


def prefix_replay_alignment_for_specs(
    all_specs: set[KVCacheSpec],
    *,
    is_consumer: bool,
    has_mamba: bool,
    is_dsv41: bool,
) -> int | None:
    """Shared ALIGN2 gate for push / pull.

    ``VLLM_ILU_V41_REMOTE_REPLAY_ALIGN2`` defaults ON; explicit ``0`` disables
    even when prefill_state reuse is enabled.
    """
    if not is_consumer or has_mamba or not is_dsv41:
        return None
    if not ilu_envs.VLLM_ILU_V41_REMOTE_REPLAY_ALIGN2:
        return None
    replay_specs = [s for s in all_specs if getattr(s, "prefix_replay_tokens", 0)]
    if not replay_specs:
        return None
    if all(
        isinstance(s, SlidingWindowMLASpec)
        and s.prefix_replay_tokens == 128
        and s.block_size == 64
        for s in replay_specs
    ) and all(
        isinstance(
            s,
            (SlidingWindowMLASpec, MLAAttentionSpec, CircularBufferSpec),
        )
        and getattr(s, "tokens_per_state", 1) in (1, 2)
        for s in all_specs
    ):
        return 2
    return None


def compute_prefix_replay_alignment(
    vllm_config: Any,
    kv_cache_config: KVCacheConfig,
    *,
    is_consumer: bool,
    has_mamba: bool,
) -> int | None:
    """Return block-multiple alignment (2) for V4.1 D-side CR2 bounded replay."""
    all_specs: set[KVCacheSpec] = set()
    for group in getattr(kv_cache_config, "kv_cache_groups", ()):
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            all_specs.update(spec.kv_cache_specs.values())
        else:
            all_specs.add(spec)
    return prefix_replay_alignment_for_specs(
        all_specs,
        is_consumer=is_consumer,
        has_mamba=has_mamba,
        is_dsv41=is_dsv41_config(vllm_config),
    )
