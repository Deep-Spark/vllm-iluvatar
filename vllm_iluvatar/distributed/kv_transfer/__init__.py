# SPDX-License-Identifier: Apache-2.0
"""Iluvatar KV-transfer connector registration and config hooks."""

from __future__ import annotations

import importlib
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_ILU_KV_CONNECTORS = (
    (
        "IluNixlConnector",
        "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl",
        "IluNixlConnector",
    ),
    (
        "IluNixlPullConnector",
        "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl",
        "IluNixlPullConnector",
    ),
    (
        "IluNixlPushConnector",
        "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push",
        "IluNixlPushConnector",
    ),
    (
        "OptNixlConnector",
        "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl",
        "OptNixlConnector",
    ),
    (
        "IluMooncakeStoreConnector",
        "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake",
        "IluMooncakeStoreConnector",
    ),
)

_ILU_KV_CONNECTOR_MAP: dict[str, tuple[str, str]] = {
    name: (module_path, class_name)
    for name, module_path, class_name in _ILU_KV_CONNECTORS
}

__all__ = [
    "apply_kv_transfer_registrations",
    "configure_kv_transfer",
    "is_kv_consumer_mm_encoder_on_prefill_only",
    "iter_configured_kv_connectors",
]


def iter_configured_kv_connectors(
    kv_transfer_config: Any,
    *,
    inherited_role: str | None = None,
) -> Iterator[tuple[str, dict[str, Any], str | None]]:
    """Recursively yield ``(connector_name, extra_config, effective_kv_role)``.

    Expands ``MultiConnector`` trees (including nested ``MultiConnector``
    entries) from either a ``KVTransferConfig`` object or a child config dict.
    """
    if kv_transfer_config is None:
        return

    if isinstance(kv_transfer_config, Mapping):
        connector_name = kv_transfer_config.get("kv_connector")
        raw_role = kv_transfer_config.get("kv_role") or inherited_role
        extra = kv_transfer_config.get("kv_connector_extra_config") or {}
    else:
        connector_name = getattr(kv_transfer_config, "kv_connector", None)
        raw_role = getattr(kv_transfer_config, "kv_role", None) or inherited_role
        extra = getattr(kv_transfer_config, "kv_connector_extra_config", None) or {}

    effective_role = str(raw_role) if raw_role is not None else None
    if not isinstance(connector_name, str) or not connector_name:
        return

    if connector_name == "MultiConnector":
        if isinstance(extra, Mapping):
            sub_list = extra.get("connectors")
            if isinstance(sub_list, Sequence) and not isinstance(
                sub_list, (str, bytes)
            ):
                for sub in sub_list:
                    yield from iter_configured_kv_connectors(
                        sub, inherited_role=effective_role
                    )
        return

    yield (
        connector_name,
        dict(extra) if isinstance(extra, Mapping) else {},
        effective_role,
    )


def is_kv_consumer_mm_encoder_on_prefill_only(vllm_config: Any) -> bool:
    """Return True when a KV consumer opts into prefill-only MM encoding."""
    kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
    if kv_cfg is None:
        return False
    seen = False
    for _, extra_cfg, kv_role in iter_configured_kv_connectors(kv_cfg):
        seen = True
        if (
            kv_role == "kv_consumer"
            and extra_cfg.get("mm_encoder_on_prefill_only") is True
        ):
            return True
    if not seen:
        role = (
            kv_cfg.get("kv_role")
            if isinstance(kv_cfg, Mapping)
            else getattr(kv_cfg, "kv_role", None)
        )
        extra = (
            kv_cfg.get("kv_connector_extra_config")
            if isinstance(kv_cfg, Mapping)
            else getattr(kv_cfg, "kv_connector_extra_config", None)
        )
        return (
            role == "kv_consumer"
            and isinstance(extra, Mapping)
            and extra.get("mm_encoder_on_prefill_only") is True
        )
    return False


def _resolve_connector_class(connector_name: str) -> type[Any] | None:
    target = _ILU_KV_CONNECTOR_MAP.get(connector_name)
    try:
        if target is not None:
            module_path, class_name = target
            return getattr(importlib.import_module(module_path), class_name, None)
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )

        loader = KVConnectorFactory._registry.get(connector_name)
        return loader() if loader is not None else None
    except ImportError:
        logger.debug("Skipping config hook for %s (import failed)", connector_name)
        return None


def configure_kv_transfer(vllm_config: Any) -> None:
    """Dispatch optional ``update_vllm_config`` hooks for configured KV connectors."""
    kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
    if kv_cfg is None:
        return
    for connector_name, extra_cfg, kv_role in iter_configured_kv_connectors(kv_cfg):
        connector_cls = _resolve_connector_class(connector_name)
        if connector_cls is None:
            continue
        hook = getattr(connector_cls, "update_vllm_config", None)
        if callable(hook):
            hook(vllm_config, extra_config=extra_cfg, kv_role=kv_role)


def _registered_to_iluvatar(loader: object) -> bool:
    closure = getattr(loader, "__closure__", None)
    if closure:
        for cell in closure:
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if isinstance(val, str) and val.startswith("vllm_iluvatar."):
                return True
        return False
    try:
        current_cls = loader()  # type: ignore[operator]
        return current_cls.__module__.startswith("vllm_iluvatar.")
    except Exception:
        return False


def apply_kv_transfer_registrations() -> None:
    """Register Iluvatar KV connectors with the vLLM connector factory."""
    from vllm.distributed.kv_transfer.kv_connector.factory import (
        KVConnectorFactory,
    )

    for name, module_path, class_name in _ILU_KV_CONNECTORS:
        registered = KVConnectorFactory._registry
        if name in registered:
            if _registered_to_iluvatar(registered[name]):
                logger.debug("ILU KV connector already registered: %s", name)
                continue
            logger.info(
                "ILU KV connector overriding existing registration: %s -> %s:%s",
                name,
                module_path,
                class_name,
            )
            del registered[name]
        KVConnectorFactory.register_connector(name, module_path, class_name)
        logger.debug(
            "ILU KV connector registered: %s -> %s:%s",
            name,
            module_path,
            class_name,
        )
