# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Common Qwen4Exp PLE helpers."""

import inspect
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

import torch
from vllm.config import VllmConfig

from vllm_iluvatar.ilu_util import is_pd_endpoint
from vllm_iluvatar.model_executor.layers.quantization.conversions.native_to_int8 import (
    quantize_native_to_w8a8_int8,
)


def resolve_num_speculative_tokens(vllm_config: VllmConfig) -> int:
    """Return the active speculative token count (0 when disabled)."""

    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if spec_cfg is not None:
        spec_val = getattr(spec_cfg, "num_speculative_tokens", None)
        if spec_val is not None:
            return max(int(spec_val), 0)
    return max(int(getattr(vllm_config, "num_speculative_tokens", 0) or 0), 0)


def ple_conv_window_state_shape(
    vllm_config: VllmConfig,
) -> tuple[int, int] | None:
    """Return the KV-backed PLE conv window shape, or ``None`` when disabled.

    The PLE convolution is TP-replicated, so its channel count is deliberately
    not divided by the tensor-parallel world size.
    """

    text_config = vllm_config.model_config.hf_text_config
    if not list(getattr(text_config, "ple_layer_ids", []) or []):
        return None
    channels = int(text_config.hidden_size) * int(text_config.hc_count)
    state_len = (int(text_config.ple_conv_kernel_size) - 1) * int(
        text_config.ngram_size
    )
    return channels, state_len + resolve_num_speculative_tokens(vllm_config)


_QSA_CARRY_PD_CONNECTORS = frozenset(
    {"IluNixlPushConnector", "IluMooncakeStoreConnector"}
)


def uses_qsa_carry_pd_connector(vllm_config: VllmConfig) -> bool:
    """True when KV transfer uses Push/Mooncake aux-state handoff (not Pull)."""

    if not is_pd_endpoint(vllm_config):
        return False
    kv_cfg = vllm_config.kv_transfer_config
    connector = getattr(kv_cfg, "kv_connector", None)
    if not connector:
        return False
    if str(connector) == "MultiConnector":
        extra = getattr(kv_cfg, "kv_connector_extra_config", None) or {}
        sub_names = [
            str(entry["kv_connector"])
            for entry in (extra.get("connectors") or ())
            if isinstance(entry, dict) and entry.get("kv_connector")
        ]
        return bool(sub_names) and all(
            name in _QSA_CARRY_PD_CONNECTORS for name in sub_names
        )
    return str(connector) in _QSA_CARRY_PD_CONNECTORS


def qsa_carry_window_state_shape(
    vllm_config: VllmConfig,
) -> tuple[int, int] | None:
    """Return the GDN-page-backed QSA tail-carry shape for Push/Mooncake PD."""

    if not uses_qsa_carry_pd_connector(vllm_config):
        return None
    text_config = vllm_config.model_config.hf_text_config
    if getattr(text_config, "indexer_n_heads", None) is None:
        return None
    compress_ratio = int(getattr(text_config, "indexer_compress_ratio", 0) or 0)
    head_dim = int(getattr(text_config, "indexer_head_dim", 0) or 0)
    if compress_ratio <= 1 or head_dim <= 0:
        return None
    num_spec = resolve_num_speculative_tokens(vllm_config)
    rows = 2 + (compress_ratio + num_spec if num_spec > 0 else 0)
    return rows, head_dim


def assign_gdn_host_layer_ids(
    consumer_layer_ids: Iterable[int],
    gdn_layer_ids: Iterable[int],
    *,
    prefer_same: bool = False,
) -> dict[int, int]:
    """Deterministically map state consumers onto distinct global GDN host layers.

    Because the assignment depends strictly on global layer indices, every PP
    stage and both sides of a heterogeneous-PP PD pair agree on the exact GDN
    layer carrying each PLE window or QSA tail-carry state:
    - When ``prefer_same`` is True (PLE), bind ``idx -> idx`` if available.
    - Otherwise pick the nearest preceding unused GDN layer (``g < idx``),
      falling back to the nearest following unused GDN layer only when none
      precedes ``idx``.
    """
    available = sorted(int(g) for g in gdn_layer_ids)
    consumers = sorted(int(c) for c in consumer_layer_ids)
    if len(consumers) > len(available):
        raise ValueError(
            f"Cannot host {len(consumers)} state consumer(s) on "
            f"{len(available)} GDN layer(s)"
        )
    mapping: dict[int, int] = {}
    for cid in consumers:
        if prefer_same and cid in available:
            chosen = cid
        else:
            preceding = [g for g in available if g < cid]
            chosen = preceding[-1] if preceding else available[0]
        available.remove(chosen)
        mapping[cid] = chosen
    return mapping


def is_kv_producer_only(vllm_config: VllmConfig) -> bool:
    """Return True only for ``kv_role='kv_producer'`` (excludes ``'kv_both'``)."""
    if not is_pd_endpoint(vllm_config):
        return False
    return str(vllm_config.kv_transfer_config.kv_role) == "kv_producer"


@lru_cache(maxsize=1)
def ixformer_supports_req_indexed_block_table() -> bool:
    """Return True when installed ixformer supports req-indexed mamba_align."""
    from ixformer.inference.functions.models.qwen3_next import (
        build_mamba_align_layout,
    )

    return (
        "req_indexed_block_table"
        in inspect.signature(build_mamba_align_layout).parameters
    )


@dataclass(frozen=True)
class PLEShardOverlap:
    """Source and destination slices for one checkpoint embedding shard."""

    source_start: int
    destination_start: int
    row_count: int


def compute_ple_shard_overlap(
    *,
    checkpoint_start: int,
    checkpoint_rows: int,
    tp_start: int,
    tp_end: int,
) -> PLEShardOverlap | None:
    """Compute the overlap of a checkpoint shard and one TP vocabulary range."""

    if checkpoint_start < 0 or checkpoint_rows < 0:
        raise ValueError("checkpoint shard bounds must be non-negative")
    if tp_start < 0 or tp_end < tp_start:
        raise ValueError("invalid TP vocabulary range")
    checkpoint_end = checkpoint_start + checkpoint_rows
    overlap_start = max(checkpoint_start, tp_start)
    overlap_end = min(checkpoint_end, tp_end)
    if overlap_start >= overlap_end:
        return None
    return PLEShardOverlap(
        source_start=overlap_start - checkpoint_start,
        destination_start=overlap_start - tp_start,
        row_count=overlap_end - overlap_start,
    )


def copy_ple_embedding_shard_(
    destination: torch.Tensor,
    loaded_weight: torch.Tensor,
    *,
    checkpoint_start: int,
    tp_start: int,
    tp_end: int,
    destination_scale: torch.Tensor | None = None,
) -> int:
    """Copy overlapping TP rows, deriving per-row scales for native input."""

    destination = getattr(destination, "_ple_host_data", destination)
    destination_scale = getattr(destination_scale, "_ple_host_data", destination_scale)
    if destination.ndim == 0 or loaded_weight.ndim != destination.ndim:
        raise ValueError("destination and loaded weight must have matching ranks")
    if destination.shape[1:] != loaded_weight.shape[1:]:
        raise ValueError(
            "embedding shard dimensions do not match: "
            f"{tuple(destination.shape[1:])} != {tuple(loaded_weight.shape[1:])}"
        )
    if destination.shape[0] < tp_end - tp_start:
        raise ValueError("destination does not cover the requested TP range")
    overlap = compute_ple_shard_overlap(
        checkpoint_start=checkpoint_start,
        checkpoint_rows=loaded_weight.shape[0],
        tp_start=tp_start,
        tp_end=tp_end,
    )
    if overlap is None:
        return 0
    source = loaded_weight.narrow(0, overlap.source_start, overlap.row_count)
    target = destination.narrow(0, overlap.destination_start, overlap.row_count)
    with torch.no_grad():
        if destination_scale is None:
            target.copy_(source.to(device=target.device, dtype=target.dtype))
        else:
            scales = destination_scale.narrow(
                0, overlap.destination_start, overlap.row_count
            )
            # Quantize bounded CPU chunks and upload only quantized weights and
            # scales. Never stage a full native checkpoint shard on the GPU.
            chunk_rows = 32768
            for start in range(0, overlap.row_count, chunk_rows):
                count = min(chunk_rows, overlap.row_count - start)
                packed, scale = quantize_native_to_w8a8_int8(
                    source.narrow(0, start, count).cpu()
                )
                target.narrow(0, start, count).copy_(packed)
                scales.narrow(0, start, count).copy_(scale)
    return overlap.row_count
