# SPDX-License-Identifier: Apache-2.0
"""Expose the Iluvatar paged INT8 cache dtype in vLLM's config and CLI.

Corresponds to: vllm/config/cache.py

Target   : vllm.config.cache.CacheDType, vllm.config.cache.CacheConfig
Baseline : v0.31.0 (341bf7d4d1)
Why      : Upstream vLLM 0.31.0 CacheDType Literal omits 'int8', blocking
           --kv-cache-dtype int8 CLI and Pydantic validation for Iluvatar
           BI150/ivcore11 paged INT8 KV models.
How      : Post-import hook validates upstream CacheConfig field schema,
           appends 'int8' to CacheDType, rebuilds the Pydantic dataclass with
           full rollback on error, and delegates all model/capability checks
           to vllm_iluvatar.config.ilu_kv.
Scope    : Thin CLI/Pydantic literal extension only; zero model selection or
           runtime behavior changes unless --kv-cache-dtype int8 is requested.
Remove   : When upstream vLLM accepts 'int8' in CacheDType natively.
"""

from __future__ import annotations

from functools import wraps
from typing import Literal, get_args

from vllm_iluvatar.ilu_patch.import_hook import register


def _validate_cache_module_schema(cache_module: object) -> tuple[tuple[str, ...], type]:
    """Verify upstream ``vllm.config.cache`` structure before mutating it."""
    if not hasattr(cache_module, "CacheDType"):
        raise RuntimeError("vllm.config.cache is missing CacheDType")
    dtype_choices = get_args(cache_module.CacheDType)
    if not dtype_choices or not all(
        isinstance(choice, str) for choice in dtype_choices
    ):
        raise RuntimeError(
            f"vllm.config.cache.CacheDType has unexpected args: {dtype_choices!r}"
        )

    config = getattr(cache_module, "CacheConfig", None)
    if config is None or not isinstance(config, type):
        raise RuntimeError("vllm.config.cache is missing CacheConfig class")

    annotations = getattr(config, "__annotations__", None)
    dc_fields = getattr(config, "__dataclass_fields__", None)
    pydantic_fields = getattr(config, "__pydantic_fields__", None)
    if not isinstance(annotations, dict) or "cache_dtype" not in annotations:
        raise RuntimeError("CacheConfig.__annotations__ is missing 'cache_dtype'")
    if not isinstance(dc_fields, dict) or "cache_dtype" not in dc_fields:
        raise RuntimeError("CacheConfig.__dataclass_fields__ is missing 'cache_dtype'")
    if not isinstance(pydantic_fields, dict) or "cache_dtype" not in pydantic_fields:
        raise RuntimeError("CacheConfig.__pydantic_fields__ is missing 'cache_dtype'")

    return dtype_choices, config


def _add_paged_int8_cache_dtype(cache_module: object, *, rebuild_fn=None) -> bool:
    """Extend ``CacheDType`` / ``CacheConfig`` with ``'int8'`` with full rollback.

    Returns ``True`` if ``'int8'`` was added, ``False`` if it was already
    present. Raises ``RuntimeError`` after restoring all original fields if the
    upstream schema does not match expectations or dataclass rebuild fails.
    """
    dtype_choices, config = _validate_cache_module_schema(cache_module)
    if "int8" in dtype_choices:
        return False

    if rebuild_fn is None:
        from pydantic.dataclasses import rebuild_dataclass

        rebuild_fn = rebuild_dataclass
    if not callable(rebuild_fn):
        raise RuntimeError("pydantic.dataclasses.rebuild_dataclass is not callable")

    orig_cache_dtype = cache_module.CacheDType
    orig_annotation = config.__annotations__["cache_dtype"]
    dc_field = config.__dataclass_fields__["cache_dtype"]
    pydantic_field = config.__pydantic_fields__["cache_dtype"]
    orig_dc_type = dc_field.type
    orig_pydantic_annotation = pydantic_field.annotation

    new_dtype = Literal[(*dtype_choices, "int8")]
    try:
        config.__annotations__["cache_dtype"] = new_dtype
        dc_field.type = new_dtype
        pydantic_field.annotation = new_dtype
        if rebuild_fn(config, force=True) is False:
            raise RuntimeError("Pydantic declined to rebuild CacheConfig")
        cache_module.CacheDType = new_dtype
    except Exception as exc:
        # Roll back every partial mutation so CacheConfig remains intact.
        config.__annotations__["cache_dtype"] = orig_annotation
        dc_field.type = orig_dc_type
        pydantic_field.annotation = orig_pydantic_annotation
        cache_module.CacheDType = orig_cache_dtype
        try:
            if rebuild_fn(config, force=True) is False:
                raise RuntimeError(
                    "Pydantic declined to rebuild the original CacheConfig"
                )
        except Exception as rollback_exc:
            raise RuntimeError(
                "ILU: failed to register 'int8' in vllm.config.cache.CacheConfig. "
                f"Rollback rebuild also failed: {rollback_exc!r}. "
                f"Registration error: {exc!r}"
            ) from exc
        raise RuntimeError(
            "ILU: failed to register 'int8' in vllm.config.cache.CacheConfig. "
            f"Original schema restored. Underlying error: {exc!r}"
        ) from exc
    return True


def _guard_config_replace(utils_module: object) -> None:
    """Keep inherited target INT8 options and private fields out of drafts."""
    upstream_replace = utils_module.replace
    if getattr(upstream_replace, "_ilu_filters_private_fields", False):
        return
    is_init_field = utils_module.is_init_field

    @wraps(upstream_replace)
    def replace_without_ilu_fields(config, /, **kwargs):
        fields = config.__dict__
        # Import lazily after the config package has completed initialization.
        if "cache_config" in kwargs and "additional_config" not in kwargs:
            from vllm.config import VllmConfig

            if (
                isinstance(config, VllmConfig)
                and config.cache_config.cache_dtype == "int8"
                and getattr(kwargs["cache_config"], "cache_dtype", None)
                not in (None, "int8")
                and isinstance(config.additional_config, dict)
                and "ilu_kv" in config.additional_config
            ):
                inherited = config.additional_config.copy()
                del inherited["ilu_kv"]
                kwargs["additional_config"] = inherited

        if not any(name.startswith("_ilu_") for name in fields):
            return upstream_replace(config, **kwargs)
        cls = type(config)
        data = {
            name: value
            for name, value in fields.items()
            if not name.startswith("_ilu_") and is_init_field(cls, name)
        }
        data.update(kwargs)
        return cls(**data)

    replace_without_ilu_fields._ilu_filters_private_fields = True
    utils_module.replace = replace_without_ilu_fields


def install_hook() -> None:
    """Register config hooks before vLLM imports cache and draft loaders."""
    register("vllm.config.utils", _guard_config_replace)
    register("vllm.config.cache", _add_paged_int8_cache_dtype)


install_hook()
