# SPDX-License-Identifier: Apache-2.0
"""Iluvatar DeepSeek-V4 model package (raw block-FP8 checkpoint)."""

from __future__ import annotations

from typing import Any

_DSV4_MODEL_TYPES = frozenset({"deepseek_v4", "deepseek_v4_text"})


def _matches_dsv4_wire_dialect(vllm_config: Any) -> bool:
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.wire_dialect_policy import (
        extract_wire_model_type,
    )

    raw_model_type = extract_wire_model_type(vllm_config)
    return raw_model_type is not None and raw_model_type.lower() in _DSV4_MODEL_TYPES


def _register_dsv4_wire_dialect_policy() -> None:
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.wire_dialect_policy import (
        WIRE_DIALECT_DSV4_584,
        FP8WireDialectPolicy,
        register_fp8_wire_dialect_policy,
    )

    register_fp8_wire_dialect_policy(
        FP8WireDialectPolicy(
            name="deepseek_v4",
            matches=_matches_dsv4_wire_dialect,
            dialect=WIRE_DIALECT_DSV4_584,
        )
    )


_register_dsv4_wire_dialect_policy()
