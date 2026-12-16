# SPDX-License-Identifier: Apache-2.0
"""Publish Dynamo NIXL HMA schema rows from EngineCore.get_kv_cache_group_metadata.

Corresponds to: vllm/v1/engine/core.py at 341bf7d4.
The connector owns model eligibility and schema construction. Retire this
wrapper when upstream reports the same identity, layout and schema hash.
"""

from types import SimpleNamespace

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(__name__, _apply, detail="EngineCore HMA KV-group metadata")


def _apply() -> None:
    from vllm.v1.engine.core import EngineCore

    metadata = _make_get_kv_cache_group_metadata(EngineCore.get_kv_cache_group_metadata)
    p.check_signatures(
        EngineCore,
        SimpleNamespace(get_kv_cache_group_metadata=metadata),
        ["get_kv_cache_group_metadata"],
    )
    EngineCore.get_kv_cache_group_metadata = metadata  # type: ignore[method-assign]


def _make_get_kv_cache_group_metadata(orig):
    # [ILU override] Wrapper, not a full-method copy. Delta: HMA models publish
    # the dynamo_nixl schema rows; every other model keeps community metadata.
    def get_kv_cache_group_metadata(self) -> list[dict]:
        from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.dynamo_nixl.schema import (
            build_engine_group_metadata,
            is_hma_model_config,
        )

        if not is_hma_model_config(self.vllm_config):
            return orig(self)
        kv_cache_config = getattr(self.scheduler, "kv_cache_config", None)
        if kv_cache_config is None:
            return []
        return build_engine_group_metadata(self.vllm_config, kv_cache_config)

    return get_kv_cache_group_metadata
