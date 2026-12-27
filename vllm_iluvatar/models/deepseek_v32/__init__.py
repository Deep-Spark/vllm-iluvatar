# SPDX-License-Identifier: Apache-2.0
"""Iluvatar DeepSeek V3.2 model package."""

from __future__ import annotations

from typing import Any

_DS_MLA_MODEL_TYPES = frozenset(
    {"deepseek_v32", "deepseek_v32_text", "deepseek_v3", "deepseek_v2"}
)


def _matches_ds_mla_wire_dialect(vllm_config: Any) -> bool:
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.wire_dialect_policy import (
        extract_wire_model_type,
    )

    raw_model_type = extract_wire_model_type(vllm_config)
    return raw_model_type is not None and raw_model_type.lower() in _DS_MLA_MODEL_TYPES


def _register_ds_mla_wire_dialect_policy() -> None:
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.wire_dialect_policy import (
        WIRE_DIALECT_DS_MLA_656,
        FP8WireDialectPolicy,
        register_fp8_wire_dialect_policy,
    )

    register_fp8_wire_dialect_policy(
        FP8WireDialectPolicy(
            name="deepseek_mla",
            matches=_matches_ds_mla_wire_dialect,
            dialect=WIRE_DIALECT_DS_MLA_656,
        )
    )


_register_ds_mla_wire_dialect_policy()
