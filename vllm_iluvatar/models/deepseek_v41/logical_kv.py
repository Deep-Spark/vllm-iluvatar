# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 model-side logical KV capability provider."""

from __future__ import annotations

from typing import Any

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.dsv41 import (
    resolve_dsv41_geometry,
    valid_dsv41_compression_shape,
    validate_decode_pp_split,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.logical_kv_capability import (
    LogicalKvCapability,
    register_logical_kv_capability_provider,
)


def resolve_dsv41_logical_kv_capability(
    vllm_config: Any,
) -> LogicalKvCapability | None:
    """Return DeepSeek-V4.1 logical KV layout, compression, and PP split rules."""
    layout = resolve_dsv41_geometry(vllm_config)
    if layout is None:
        return None
    compression_ok = bool(layout.kv_source_layers) and valid_dsv41_compression_shape(
        vllm_config, layout
    )

    def _validate_pp_split(cfg: Any, pp_split: str | None) -> None:
        validate_decode_pp_split(cfg, layout, pp_split=pp_split)

    return LogicalKvCapability(
        model_family="deepseek_v41",
        layout=layout,
        supports_logical_store=True,
        has_valid_compression_shape=compression_ok,
        validate_decode_pp_split_fn=_validate_pp_split,
    )


def register_logical_kv_capability() -> None:
    register_logical_kv_capability_provider(
        "deepseek_v41", resolve_dsv41_logical_kv_capability
    )
