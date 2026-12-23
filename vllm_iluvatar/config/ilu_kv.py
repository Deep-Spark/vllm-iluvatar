# SPDX-License-Identifier: Apache-2.0
"""Pure-Python INT8 KV capability descriptors, schema validation, and plans.

This module intentionally imports ONLY the Python standard library at module
scope so ``IluPlatform.check_and_update_config()`` and API-process startup
never import ``torch``, ``ixformer``, ``vllm.model_executor.*``, or heavy
model implementations.

Lifecycle:
  1. Model packages register lightweight ``Int8KvDescriptor`` instances paired
     with model registration (zero heavy imports).
  2. ``resolve_int8_kv_plan(vllm_config)`` validates ``--kv-cache-dtype int8``,
     rejects conflicts with legacy ``VLLM_ILU_*_QUANT_TYPE`` env vars, parses
     ``additional_config["ilu_kv"]``, and produces an immutable, serializable,
     instance-level ``KvPlan`` stored in a process-local side table.
  3. On worker startup the plan is restored before model loading. Before KV budgeting,
     ``verify_int8_kv_plan_on_worker(vllm_config)`` verifies the plan
     fingerprint, local CoreX architecture, and lightweight L2
     ``ixformer.inference.ixattn_backend`` semantic capabilities.
  4. Draft models resolve their cache config via the pure function
     ``resolve_draft_cache_config(target, draft, role)`` before loading draft
     attention layers or building ``KVCacheSpec``.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import os
import pathlib
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from threading import Lock, RLock
from types import SimpleNamespace
from typing import Any


class _ConfigSideTable:
    """Associate metadata by identity, including unhashable dataclasses."""

    def __init__(self) -> None:
        self._entries: dict[int, tuple[Callable[[], Any], Any]] = {}
        self._lock = RLock()

    def get(self, config: Any) -> Any:
        with self._lock:
            entry = self._entries.get(id(config))
            return entry[1] if entry is not None and entry[0]() is config else None

    def set(self, config: Any, value: Any) -> None:
        key = id(config)

        def discard(ref: weakref.ReferenceType) -> None:
            with self._lock:
                entry = self._entries.get(key)
                if entry is not None and entry[0] is ref:
                    del self._entries[key]

        with self._lock:
            if value is None:
                self._entries.pop(key, None)
                return
            if isinstance(config, SimpleNamespace):
                # Bare test doubles cannot be weakly referenced. Retain the
                # stub by identity without adding attributes or risking id reuse.
                def retain_stub():
                    return config

                ref = retain_stub
            else:
                ref = weakref.ref(config, discard)
            self._entries[key] = (ref, value)


_CACHE_PLANS = _ConfigSideTable()
_TARGET_CONTEXTS = _ConfigSideTable()

ILU_KV_SCHEMA_VERSION = 1

_ALLOWED_TOP_LEVEL_KEYS = frozenset(
    {"schema_version", "scale_mode", "scale_path", "pool4", "observe", "compute_mode"}
)
_ALLOWED_SCALE_MODES = frozenset({"dynamic", "static", "first"})
_ALLOWED_COMPUTE_MODES = frozenset({"auto", "mode_a", "s8_mma"})

_LEGACY_QUANT_ENV_KEYS = (
    "VLLM_ILU_FLASH_ATTN_QUANT_TYPE",
    "VLLM_FLASH_ATTN_QUANT_TYPE",
    "VLLM_ILU_MLA_ATTN_QUANT_TYPE",
    "VLLM_MLA_ATTN_QUANT_TYPE",
)

# Pure-Python descriptor modules are auto-discovered from
# ``vllm_iluvatar/models/*/kv_descriptor.py`` on first registry lookup so
# isolated config checks and spawned worker processes stay zero-heavy-import
# AND future models register with zero edits to shared files.
_MODELS_PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1] / "models"

_DESCRIPTORS_BY_ARCH: dict[str, Int8KvDescriptor] = {}
_BUILTINS_LOADED = False
_BUILTIN_DISCOVERY_LOCK = Lock()

# Map torch dtype string names to byte sizes without importing torch.
DTYPE_ELEMENT_BYTES: dict[str, int] = {
    "int8": 1,
    "uint8": 1,
    "float8_e4m3fn": 1,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "float32": 4,
    "int32": 4,
}


@dataclass(frozen=True)
class CompanionPlaneSpec:
    """Serializable description of one contiguous ``[num_blocks, ...]`` plane."""

    name: str
    dtype_name: str
    shape_per_block: tuple[int, ...]
    element_bytes: int | None = None

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("CompanionPlaneSpec.name must be a non-empty string")
        if self.dtype_name not in DTYPE_ELEMENT_BYTES:
            raise ValueError(
                f"Unsupported CompanionPlaneSpec dtype_name={self.dtype_name!r}"
            )
        if not self.shape_per_block or any(
            type(dim) is not int or dim <= 0 for dim in self.shape_per_block
        ):
            raise ValueError(
                f"Invalid CompanionPlaneSpec shape_per_block={self.shape_per_block!r}"
            )
        expected_bytes = DTYPE_ELEMENT_BYTES[self.dtype_name]
        if self.element_bytes is None:
            object.__setattr__(self, "element_bytes", expected_bytes)
        elif self.element_bytes != expected_bytes:
            raise ValueError(
                f"CompanionPlaneSpec element_bytes={self.element_bytes} disagrees "
                f"with dtype_name={self.dtype_name!r} ({expected_bytes})"
            )

    @property
    def bytes_per_block(self) -> int:
        assert self.element_bytes is not None
        return math.prod(self.shape_per_block) * self.element_bytes


@dataclass(frozen=True)
class KvPlan:
    """Instance-level, serializable INT8 KV plan frozen during config check."""

    model_id: str
    architecture: str
    layout_kind: str
    cache_dtype_tag: str
    supported_archs: tuple[str, ...]
    required_l2_capabilities: tuple[str, ...]
    schema_version: int = ILU_KV_SCHEMA_VERSION
    kv_layout: str | None = None
    block_size: int | None = None
    page_alignment: int = 64
    state_content_bytes: int | None = None
    uses_companion_planes: bool = False
    companion_planes_kind: str | None = None
    pp_circular_split_enabled: bool = False
    circular_split_role: str | None = None
    allow_kv_transfer: bool = False
    scale_mode: str = "dynamic"
    scale_path: str | None = None
    pool4: bool = False
    observe: bool = False
    options: tuple[tuple[str, Any], ...] = ()
    fingerprint: str = ""

    def __post_init__(self) -> None:
        expected = self.compute_fingerprint()
        if not self.fingerprint:
            object.__setattr__(self, "fingerprint", expected)
        elif self.fingerprint != expected:
            raise ValueError(
                f"KvPlan fingerprint mismatch for {self.model_id}: "
                f"stored={self.fingerprint!r} != computed={expected!r}"
            )

    def compute_fingerprint(self) -> str:
        payload = {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "architecture": self.architecture,
            "layout_kind": self.layout_kind,
            "cache_dtype_tag": self.cache_dtype_tag,
            "supported_archs": list(self.supported_archs),
            "required_l2_capabilities": list(self.required_l2_capabilities),
            "kv_layout": self.kv_layout,
            "block_size": self.block_size,
            "page_alignment": self.page_alignment,
            "state_content_bytes": self.state_content_bytes,
            "uses_companion_planes": self.uses_companion_planes,
            "companion_planes_kind": self.companion_planes_kind,
            "pp_circular_split_enabled": self.pp_circular_split_enabled,
            "circular_split_role": self.circular_split_role,
            "allow_kv_transfer": self.allow_kv_transfer,
            "scale_mode": self.scale_mode,
            "scale_path": self.scale_path,
            "pool4": self.pool4,
            "observe": self.observe,
            "options": list(self.options),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    def option(self, key: str, default: Any = None) -> Any:
        for k, v in self.options:
            if k == key:
                return v
        return default


@dataclass(frozen=True)
class Int8KvDescriptor:
    """Pure-Python declaration of a model's INT8 KV capability."""

    model_id: str
    architectures: tuple[str, ...]
    layout_kind: str
    supported_archs: tuple[str, ...] = ("ivcore11",)
    required_l2_capabilities: tuple[str, ...] = ()
    allowed_options: frozenset[str] = frozenset()
    allow_kv_transfer: bool = False
    allow_pcp: bool = False
    allow_dcp: bool = False
    supports_pp_circular_split: bool = False
    circular_split_role: str | None = None
    supports_shared_mtp_cache: bool = True
    shared_mtp_architectures: tuple[str, ...] = ()
    resolver: Callable[[Any, dict[str, Any], str], KvPlan] | None = None
    hybrid_aligner: Callable[[Any, KvPlan, int | None], None] | None = None


def ensure_builtin_int8_kv_descriptors() -> None:
    """Auto-discover and load pure-Python ``models/*/kv_descriptor.py`` once."""
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    with _BUILTIN_DISCOVERY_LOCK:
        if _BUILTINS_LOADED:
            return
        for desc_path in sorted(_MODELS_PACKAGE_ROOT.glob("*/kv_descriptor.py")):
            model_pkg = desc_path.parent.name
            mod_name = f"vllm_iluvatar.models.{model_pkg}.kv_descriptor"
            mod = importlib.import_module(mod_name)
            register_fn = getattr(mod, "register_int8_kv_descriptor_builtin", None)
            if callable(register_fn):
                register_fn()
        _BUILTINS_LOADED = True


def register_int8_kv_descriptor(descriptor: Int8KvDescriptor) -> None:
    """Register a pure-Python ``Int8KvDescriptor`` for its architectures."""
    if not descriptor.architectures:
        raise ValueError(
            f"Int8KvDescriptor {descriptor.model_id!r} must declare architectures"
        )
    for arch in descriptor.architectures:
        existing = _DESCRIPTORS_BY_ARCH.get(arch)
        if (
            existing is not None
            and existing != descriptor
            and existing.model_id != descriptor.model_id
        ):
            raise RuntimeError(
                f"Conflicting Int8KvDescriptor for architecture {arch!r}: "
                f"{existing.model_id!r} vs {descriptor.model_id!r}"
            )
        _DESCRIPTORS_BY_ARCH[arch] = descriptor


def get_int8_kv_descriptor(
    architecture: str | None,
) -> Int8KvDescriptor | None:
    """Authoritative registry lookup for the single selected model architecture."""
    ensure_builtin_int8_kv_descriptors()
    if not isinstance(architecture, str) or not architecture:
        return None
    return _DESCRIPTORS_BY_ARCH.get(architecture)


def registered_int8_kv_descriptors() -> dict[str, Int8KvDescriptor]:
    """Return a shallow copy of the architecture -> descriptor map."""
    ensure_builtin_int8_kv_descriptors()
    return dict(_DESCRIPTORS_BY_ARCH)


def _legacy_quant_env_active() -> dict[str, str]:
    """Return any active legacy env-gated KV quantization variables."""
    active: dict[str, str] = {}
    for key in _LEGACY_QUANT_ENV_KEYS:
        val = (os.environ.get(key) or "").strip()
        if val:
            active[key] = val
    return active


def parse_ilu_kv_options(vllm_config: Any) -> dict[str, Any]:
    """Validate and normalize ``additional_config['ilu_kv']`` (schema v1)."""
    additional = getattr(vllm_config, "additional_config", None)
    if additional is None:
        return {}
    if not isinstance(additional, Mapping):
        raise ValueError("additional_config must be a mapping")
    raw = additional.get("ilu_kv")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("additional_config.ilu_kv must be a JSON object")

    unknown = set(raw) - _ALLOWED_TOP_LEVEL_KEYS
    if unknown:
        raise ValueError(
            f"Unknown additional_config.ilu_kv fields: {sorted(unknown)}; "
            f"allowed: {sorted(_ALLOWED_TOP_LEVEL_KEYS)}"
        )

    schema_version = raw.get("schema_version", ILU_KV_SCHEMA_VERSION)
    if type(schema_version) is not int or schema_version != ILU_KV_SCHEMA_VERSION:
        raise ValueError(
            f"additional_config.ilu_kv.schema_version must be {ILU_KV_SCHEMA_VERSION}, "
            f"got {schema_version!r}"
        )

    normalized: dict[str, Any] = {}
    if "scale_mode" in raw:
        mode = raw["scale_mode"]
        if not isinstance(mode, str) or mode not in _ALLOWED_SCALE_MODES:
            raise ValueError(
                f"additional_config.ilu_kv.scale_mode must be one of "
                f"{sorted(_ALLOWED_SCALE_MODES)}, got {mode!r}"
            )
        normalized["scale_mode"] = mode

    if "scale_path" in raw:
        scale_path = raw["scale_path"]
        if not isinstance(scale_path, str) or not scale_path.strip():
            raise ValueError(
                "additional_config.ilu_kv.scale_path must be a non-empty string"
            )
        normalized["scale_path"] = scale_path.strip()

    if "pool4" in raw:
        pool4 = raw["pool4"]
        if type(pool4) is not bool:
            raise ValueError(
                f"additional_config.ilu_kv.pool4 must be a bool, got {pool4!r}"
            )
        normalized["pool4"] = pool4

    if "observe" in raw:
        observe = raw["observe"]
        if type(observe) is not bool:
            raise ValueError(
                f"additional_config.ilu_kv.observe must be a bool, got {observe!r}"
            )
        normalized["observe"] = observe

    if "compute_mode" in raw:
        compute_mode = raw["compute_mode"]
        if (
            not isinstance(compute_mode, str)
            or compute_mode not in _ALLOWED_COMPUTE_MODES
        ):
            raise ValueError(
                f"additional_config.ilu_kv.compute_mode must be one of "
                f"{sorted(_ALLOWED_COMPUTE_MODES)}, got {compute_mode!r}"
            )
        normalized["compute_mode"] = compute_mode

    return normalized


def _model_architecture(model_config: Any) -> str | None:
    """Return the single authoritative selected model architecture string.

    Prefers ``model_config.architecture`` (the resolved architecture name).
    Falls back to ``model_config.architectures`` / ``hf_config.architectures``
    ONLY when ``architecture`` is unset and the candidate list is unambiguous
    (length 1); never guesses across multiple candidate architectures.
    """
    if model_config is None:
        return None
    arch = getattr(model_config, "architecture", None)
    if isinstance(arch, str) and arch:
        return arch
    archs = getattr(model_config, "architectures", None)
    if not archs:
        hf_config = getattr(model_config, "hf_config", None)
        archs = getattr(hf_config, "architectures", None)
    if not archs:
        return None
    unique = tuple(dict.fromkeys(str(a) for a in archs if a))
    if len(unique) == 1:
        return unique[0]
    if len(unique) > 1:
        raise ValueError(
            "Ambiguous model architectures "
            f"{list(unique)!r} without a selected model_config.architecture"
        )
    return None


def _shared_mtp_target_model(vllm_config: Any) -> Any:
    """Recognize a draft ModelConfig that uses its target descriptor."""
    spec = getattr(vllm_config, "speculative_config", None)
    model = getattr(vllm_config, "model_config", None)
    if (
        model is None
        or getattr(spec, "method", None) != "mtp"
        or model is not getattr(spec, "draft_model_config", None)
    ):
        return None
    target = getattr(spec, "target_model_config", None)
    descriptor = get_int8_kv_descriptor(_model_architecture(target))
    if (
        descriptor is not None
        and descriptor.supports_shared_mtp_cache
        and _model_architecture(model) in descriptor.shared_mtp_architectures
    ):
        return target
    return None


def _selected_architecture(vllm_config: Any) -> str | None:
    target = _shared_mtp_target_model(vllm_config)
    if target is not None:
        return _model_architecture(target)
    return _model_architecture(getattr(vllm_config, "model_config", None))


def get_int8_kv_plan(config: Any) -> KvPlan | None:
    """Return the instance-level ``KvPlan`` for a VllmConfig or CacheConfig."""
    if config is None:
        return None
    cache_cfg = getattr(config, "cache_config", config)
    if getattr(cache_cfg, "cache_dtype", None) != "int8":
        return None
    plan = _CACHE_PLANS.get(cache_cfg)
    return plan if isinstance(plan, KvPlan) else None


def copy_cache_config_with_int8_plan(cache_config: Any) -> Any:
    """Copy a target or shared-cache layer config, retaining its selected plan."""
    copied = copy.copy(cache_config)
    plan = get_int8_kv_plan(cache_config)
    if plan is not None:
        _CACHE_PLANS.set(copied, plan)
    return copied


def resolve_int8_kv_plan(vllm_config: Any) -> KvPlan | None:
    """Validate INT8 KV config and produce an instance-level ``KvPlan``.

    Pure Python: never imports ``torch``, ``ixformer``, or model modules.
    """
    cache_config = getattr(vllm_config, "cache_config", None)
    options = parse_ilu_kv_options(vllm_config)
    cache_dtype = getattr(cache_config, "cache_dtype", None)

    if cache_dtype != "int8":
        if options:
            raise ValueError(
                "additional_config.ilu_kv requires --kv-cache-dtype int8; "
                f"got cache_dtype={cache_dtype!r}"
            )
        if cache_config is not None:
            _CACHE_PLANS.set(cache_config, None)
        return None

    legacy_active = _legacy_quant_env_active()
    if legacy_active:
        keys = ", ".join(f"{k}={v!r}" for k, v in sorted(legacy_active.items()))
        raise ValueError(
            "Cannot combine --kv-cache-dtype int8 with legacy environment-gated "
            f"KV quantization ({keys}); unset the legacy env vars or omit "
            "--kv-cache-dtype int8."
        )

    arch = _selected_architecture(vllm_config)
    descriptor = get_int8_kv_descriptor(arch)
    if descriptor is None or arch is None:
        registered = sorted(_DESCRIPTORS_BY_ARCH)
        raise ValueError(
            f"--kv-cache-dtype int8 is not supported for architecture "
            f"{arch!r}. Registered INT8 KV architectures: {registered}"
        )

    disallowed = set(options) - set(descriptor.allowed_options)
    if disallowed:
        raise ValueError(
            f"Model {descriptor.model_id!r} ({arch}) does not support "
            f"additional_config.ilu_kv fields {sorted(disallowed)}; "
            f"allowed: {sorted(descriptor.allowed_options)}"
        )

    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    if kv_transfer_config is not None and not descriptor.allow_kv_transfer:
        raise ValueError(
            f"INT8 KV for {descriptor.model_id!r} does not support unverified "
            "kv_transfer_config / KV connectors"
        )

    parallel = getattr(vllm_config, "parallel_config", None)
    if parallel is not None:
        if (
            not descriptor.allow_pcp
            and int(getattr(parallel, "prefill_context_parallel_size", 1) or 1) != 1
        ):
            raise ValueError(
                f"INT8 KV for {descriptor.model_id!r} requires "
                "prefill_context_parallel_size == 1"
            )
        if (
            not descriptor.allow_dcp
            and int(getattr(parallel, "decode_context_parallel_size", 1) or 1) != 1
        ):
            raise ValueError(
                f"INT8 KV for {descriptor.model_id!r} requires "
                "decode_context_parallel_size == 1"
            )

    if descriptor.resolver is not None:
        plan = descriptor.resolver(vllm_config, options, arch)
    else:
        plan = KvPlan(
            model_id=descriptor.model_id,
            architecture=arch,
            layout_kind=descriptor.layout_kind,
            cache_dtype_tag=f"mr_int8_{descriptor.model_id}",
            supported_archs=descriptor.supported_archs,
            required_l2_capabilities=descriptor.required_l2_capabilities,
            pp_circular_split_enabled=descriptor.supports_pp_circular_split,
            circular_split_role=descriptor.circular_split_role,
            allow_kv_transfer=descriptor.allow_kv_transfer,
            scale_mode=options.get("scale_mode", "dynamic"),
            scale_path=options.get("scale_path"),
            pool4=bool(options.get("pool4", False)),
            observe=bool(options.get("observe", False)),
            options=tuple(sorted(options.items())),
        )

    if plan.uses_companion_planes:
        sched_cfg = getattr(vllm_config, "scheduler_config", None)
        if getattr(sched_cfg, "disable_hybrid_kv_cache_manager", False):
            raise ValueError(
                f"INT8 KV for {plan.model_id!r} uses contiguous companion planes "
                "and does not support --disable-hybrid-kv-cache-manager "
                "(unifying heterogeneous specs strips companion-plane metadata)"
            )

    if cache_config is not None:
        _CACHE_PLANS.set(cache_config, plan)
    return plan


def verify_int8_kv_plan_on_worker(
    vllm_config: Any,
    *,
    arch_getter: Callable[[], str] | None = None,
    capability_checker: Callable[[str], bool] | None = None,
) -> KvPlan | None:
    """Verify an instance-level ``KvPlan`` on a GPU worker before budgeting.

    Checks:
      1. Fingerprint integrity (guards against accidental in-place drift).
      2. Unverified KV connector rejection.
      3. Local CoreX GPU architecture membership in ``plan.supported_archs``.
      4. Lightweight L2 ``ixformer.inference.ixattn_backend`` capability probe.
    """
    plan = restore_int8_kv_plan_on_worker(vllm_config)
    if plan is None:
        return None

    if plan.fingerprint != plan.compute_fingerprint():
        raise RuntimeError(
            f"INT8 KV plan fingerprint mismatch for {plan.model_id!r}; "
            "plan metadata drifted between engine and worker"
        )

    if (
        getattr(vllm_config, "kv_transfer_config", None) is not None
        and not plan.allow_kv_transfer
    ):
        raise ValueError(
            f"INT8 KV for {plan.model_id!r} does not support unverified "
            "kv_transfer_config / KV connectors"
        )

    if arch_getter is None:
        from vllm_iluvatar.ilu_util.arch import cuda_arch

        arch_getter = cuda_arch
    local_arch = arch_getter()
    if local_arch not in plan.supported_archs:
        raise ValueError(
            f"INT8 KV for {plan.model_id!r} requires architecture in "
            f"{plan.supported_archs!r}, got {local_arch!r}"
        )

    if plan.required_l2_capabilities:
        if capability_checker is None:
            from vllm_iluvatar.v1.attention.paged_int8 import has_ixattn_capability

            capability_checker = has_ixattn_capability
        missing = [
            cap for cap in plan.required_l2_capabilities if not capability_checker(cap)
        ]
        if missing:
            raise RuntimeError(
                f"INT8 KV for {plan.model_id!r} requires missing IxFormer/ixattn "
                f"capabilities: {missing}"
            )
    return plan


@dataclass(frozen=True)
class TargetKvCacheContext:
    """Immutable snapshot of the target model's KV cache contract for draft checks.

    Associated with the speculative config by ``apply_draft_kv_cache_policy``
    so draft/MTP loaders can verify real
    target-vs-draft compatibility even after vLLM's ``apply_draft_overrides``
    constructs a fresh draft ``CacheConfig`` via ``dataclasses.replace``.
    """

    cache_dtype: str | None
    block_size: int | None
    kv_plan: KvPlan | None = None
    explicit_draft_kv_cache_dtype: str | None = None


def get_target_kv_cache_context(vllm_config: Any) -> TargetKvCacheContext:
    """Return the real target KV cache context for draft/MTP validation."""
    spec = getattr(vllm_config, "speculative_config", None)
    stamped = _TARGET_CONTEXTS.get(spec)
    if isinstance(stamped, TargetKvCacheContext):
        return stamped
    cache_cfg = getattr(vllm_config, "cache_config", None)
    return TargetKvCacheContext(
        cache_dtype=getattr(cache_cfg, "cache_dtype", None),
        block_size=getattr(cache_cfg, "block_size", None),
        kv_plan=get_int8_kv_plan(vllm_config),
        explicit_draft_kv_cache_dtype=getattr(spec, "kv_cache_dtype", None),
    )


def refresh_target_kv_cache_context(vllm_config: Any) -> None:
    """Publish actual target geometry after platform block-size alignment."""
    spec = getattr(vllm_config, "speculative_config", None)
    stamped = _TARGET_CONTEXTS.get(spec)
    plan = get_int8_kv_plan(vllm_config)
    if (
        spec is None
        or plan is None
        or _selected_architecture(vllm_config) != plan.architecture
    ):
        return
    if stamped is None:
        apply_draft_kv_cache_policy(vllm_config, plan)
        return
    cache = vllm_config.cache_config
    _TARGET_CONTEXTS.set(
        spec,
        replace(
            stamped,
            cache_dtype=cache.cache_dtype,
            block_size=cache.block_size,
            kv_plan=plan,
        ),
    )


def restore_int8_kv_plan_on_worker(vllm_config: Any) -> KvPlan | None:
    """Rebuild process-local INT8 metadata after deserializing the worker config."""
    plan = get_int8_kv_plan(vllm_config)
    cache = getattr(vllm_config, "cache_config", None)
    if plan is None and getattr(cache, "cache_dtype", None) == "int8":
        plan = resolve_int8_kv_plan(vllm_config)
        refresh_target_kv_cache_context(vllm_config)
    return plan


def _extract_target_cache_fields(
    target_vllm_config: Any,
) -> tuple[Any, str | None, int | None, KvPlan | None, str | None]:
    """Extract (target_cache_obj, dtype, block_size, plan, spec_draft_dtype)."""
    if isinstance(target_vllm_config, TargetKvCacheContext):
        return (
            None,
            target_vllm_config.cache_dtype,
            target_vllm_config.block_size,
            target_vllm_config.kv_plan,
            target_vllm_config.explicit_draft_kv_cache_dtype,
        )
    target_cache_config = getattr(target_vllm_config, "cache_config", None)
    spec = getattr(target_vllm_config, "speculative_config", None)
    stamped = _TARGET_CONTEXTS.get(spec)
    if isinstance(stamped, TargetKvCacheContext) and target_cache_config is None:
        return (
            None,
            stamped.cache_dtype,
            stamped.block_size,
            stamped.kv_plan,
            stamped.explicit_draft_kv_cache_dtype,
        )
    target_plan = get_int8_kv_plan(target_vllm_config)
    return (
        target_cache_config,
        getattr(target_cache_config, "cache_dtype", None),
        getattr(target_cache_config, "block_size", None),
        target_plan,
        getattr(spec, "kv_cache_dtype", None),
    )


def _validate_shared_mtp_hf_geometry(target_vllm_config: Any, spec: Any) -> None:
    """Reject obvious KV geometry mismatches between target and shared MTP draft."""
    target_mc = _shared_mtp_target_model(target_vllm_config)
    if target_mc is None:
        target_mc = getattr(target_vllm_config, "model_config", None)
    draft_mc = getattr(spec, "draft_model_config", None)
    if target_mc is None or draft_mc is None:
        return
    t_hf = getattr(target_mc, "hf_text_config", None) or getattr(
        target_mc, "hf_config", None
    )
    d_hf = getattr(draft_mc, "hf_text_config", None) or getattr(
        draft_mc, "hf_config", None
    )
    if t_hf is None or d_hf is None:
        return
    for attr in ("kv_lora_rank", "qk_rope_head_dim", "head_dim"):
        t_val = getattr(t_hf, attr, None)
        d_val = getattr(d_hf, attr, None)
        if t_val is not None and d_val is not None and t_val != d_val:
            raise ValueError(
                f"Shared-cache MTP KV geometry mismatch on {attr}: "
                f"target={t_val!r} != draft={d_val!r}"
            )


def resolve_draft_cache_config(
    target_vllm_config: Any,
    draft_cache_config: Any,
    role: str,
    *,
    draft_architectures: Sequence[str] | None = None,
    shared_spec_check: Callable[[KvPlan | None, Any], None] | None = None,
    explicit_draft_dtype: str | None = None,
) -> Any:
    """Pure policy resolving a speculative draft model's ``CacheConfig``.

    Must be called BEFORE draft model layers are constructed or
    ``get_kv_cache_spec()`` is invoked, without mutating ``target_vllm_config``.

    Args:
        target_vllm_config: Target model's ``VllmConfig`` or
            ``TargetKvCacheContext`` snapshot.
        draft_cache_config: Candidate ``CacheConfig`` for the draft model.
        role: ``"independent"`` (draft owns its own unquantized/separate cache,
            e.g. DSpark / EAGLE / DFlash — defaults to ``"auto"`` and rejects
            explicit ``"int8"``) or ``"shared_cache"`` (draft mirrors target's
            physical INT8 layout, e.g. same-family MTP layers — requires exact
            dtype/block_size/plan compatibility).
        draft_architectures: Optional draft architectures for validation.
        shared_spec_check: Optional callback validating layout/scale/block-table
            compatibility for ``role="shared_cache"``.
        explicit_draft_dtype: Optional explicit ``speculative_config.kv_cache_dtype``
            override for policy validation.
    """
    if role not in ("independent", "shared_cache"):
        raise ValueError(
            f"resolve_draft_cache_config role must be 'independent' or "
            f"'shared_cache', got {role!r}"
        )

    if draft_cache_config is None:
        return None

    (
        target_cache_config,
        target_dtype,
        target_bs,
        target_plan,
        spec_draft_dtype,
    ) = _extract_target_cache_fields(target_vllm_config)
    requested_draft_dtype = (
        explicit_draft_dtype if explicit_draft_dtype is not None else spec_draft_dtype
    )

    if role == "independent":
        draft_dtype = getattr(draft_cache_config, "cache_dtype", None)
        draft_plan = get_int8_kv_plan(draft_cache_config)
        # Reject explicit 'int8' on independent drafts consistently with
        # apply_draft_kv_cache_policy(). Inheriting the target CacheConfig
        # object when no explicit draft dtype was requested defaults to 'auto'.
        is_explicit_int8 = requested_draft_dtype == "int8" or (
            draft_dtype == "int8"
            and draft_cache_config is not target_cache_config
            and (
                draft_plan is None
                or target_plan is None
                or draft_plan.fingerprint != target_plan.fingerprint
            )
        )
        if is_explicit_int8:
            raise ValueError(
                "Independent draft does not support explicit "
                "kv_cache_dtype='int8'; omit it to default to 'auto' or set an "
                "unquantized dtype such as 'auto' / 'bfloat16'."
            )
        if draft_dtype in (None, "int8") or draft_plan is not None:
            resolved = copy.copy(draft_cache_config)
            if draft_dtype in (None, "int8"):
                resolved.cache_dtype = "auto"
            return resolved
        return draft_cache_config

    # role == "shared_cache": verify exact physical, scale, and block-table
    # compatibility between the REAL target config and draft before building layers.
    draft_dtype = getattr(draft_cache_config, "cache_dtype", None)
    int8_involved = (
        target_plan is not None
        or target_dtype == "int8"
        or draft_dtype == "int8"
        or requested_draft_dtype == "int8"
    )
    if not int8_involved:
        if shared_spec_check is not None:
            shared_spec_check(None, draft_cache_config)
        return draft_cache_config

    if target_dtype is not None and draft_dtype != target_dtype:
        raise ValueError(
            f"Shared-cache draft dtype mismatch: target={target_dtype!r}, "
            f"draft={draft_dtype!r}"
        )
    if (
        requested_draft_dtype is not None
        and target_dtype is not None
        and requested_draft_dtype != target_dtype
    ):
        raise ValueError(
            f"Shared-cache draft speculative_config.kv_cache_dtype="
            f"{requested_draft_dtype!r} disagrees with target "
            f"cache_dtype={target_dtype!r}"
        )

    draft_bs = getattr(draft_cache_config, "block_size", None)
    if target_bs is not None and draft_bs is not None and draft_bs != target_bs:
        raise ValueError(
            f"Shared-cache draft block_size mismatch: target={target_bs}, "
            f"draft={draft_bs}"
        )

    if target_plan is not None:
        if (
            target_plan.block_size is not None
            and draft_bs is not None
            and draft_bs != target_plan.block_size
        ):
            raise ValueError(
                f"Shared-cache draft block_size={draft_bs} disagrees with "
                f"target KvPlan block_size={target_plan.block_size}"
            )
        draft_plan = get_int8_kv_plan(draft_cache_config)
        if draft_plan is not None and draft_plan.fingerprint != target_plan.fingerprint:
            raise ValueError(
                f"Shared-cache draft KvPlan mismatch: "
                f"target={target_plan.cache_dtype_tag}({target_plan.fingerprint}), "
                f"draft={draft_plan.cache_dtype_tag}({draft_plan.fingerprint})"
            )
        if draft_architectures is not None and not draft_architectures:
            raise ValueError("Shared-cache draft architectures must be non-empty")

    if shared_spec_check is not None:
        shared_spec_check(target_plan, draft_cache_config)

    if target_plan is not None and get_int8_kv_plan(draft_cache_config) is None:
        resolved = copy.copy(draft_cache_config)
        _CACHE_PLANS.set(resolved, target_plan)
        return resolved
    return draft_cache_config


def apply_draft_kv_cache_policy(
    vllm_config: Any,
    target_plan: KvPlan | None,
) -> str | None:
    """Apply the unified draft KV cache policy via vLLM's native
    ``speculative_config.kv_cache_dtype`` before any draft model is loaded.

    Upstream vLLM 0.31.0 natively propagates ``speculative_config.kv_cache_dtype``
    before ``get_model()`` across EAGLE/MTP, DSpark, DFlash, and V1 proposers:

    * Independent drafts (``dspark``, ``dflash``, ``eagle``, ``eagle3``,
      ``draft_model``, or MTP on models without shared MTP cache) default to
      ``"auto"`` when unset and unconditionally REJECT explicit ``"int8"``.
    * Same-family shared-cache MTP drafts (``method == "mtp"`` on descriptors
      with ``supports_shared_mtp_cache=True``) default to ``"int8"`` (matching
      the target) and REJECT explicit mismatched dtypes.
    * Stamps an immutable ``TargetKvCacheContext`` on ``speculative_config`` so
      downstream draft/MTP loaders always compare against the REAL target config.
    """
    spec = getattr(vllm_config, "speculative_config", None)
    if target_plan is None or spec is None:
        return None

    cache_cfg = getattr(vllm_config, "cache_config", None)
    target_dtype = getattr(cache_cfg, "cache_dtype", "int8")
    target_bs = getattr(cache_cfg, "block_size", None) or target_plan.block_size

    method = str(getattr(spec, "method", "") or "").lower()
    draft_model_cfg = getattr(spec, "draft_model_config", None)
    draft_archs = tuple(getattr(draft_model_cfg, "architectures", None) or ())
    descriptor = get_int8_kv_descriptor(target_plan.architecture)
    supports_shared_mtp = (
        descriptor.supports_shared_mtp_cache if descriptor is not None else False
    )
    is_shared_mtp = method == "mtp" and supports_shared_mtp

    explicit_dtype = getattr(spec, "kv_cache_dtype", None)
    if is_shared_mtp:
        if explicit_dtype is None:
            spec.kv_cache_dtype = "int8"
            resolved_dtype = "int8"
        elif explicit_dtype != "int8":
            raise ValueError(
                f"Shared-cache MTP draft for {target_plan.model_id!r} requires "
                "speculative_config.kv_cache_dtype='int8' (matching target INT8 "
                f"KV cache), got {explicit_dtype!r}"
            )
        else:
            resolved_dtype = "int8"
        _validate_shared_mtp_hf_geometry(vllm_config, spec)
    else:
        # Independent draft role: default to 'auto' and reject explicit 'int8'.
        if explicit_dtype is None:
            spec.kv_cache_dtype = "auto"
            resolved_dtype = "auto"
        elif explicit_dtype == "int8":
            raise ValueError(
                f"Independent draft (method={method!r}, architectures={list(draft_archs)!r}) "
                "does not support speculative_config.kv_cache_dtype='int8'; omit it "
                "to default to 'auto' or set an unquantized dtype such as 'auto' / 'bfloat16'."
            )
        else:
            resolved_dtype = explicit_dtype

    # A draft clone shares SpeculativeConfig with its target. Leave the
    # already published target geometry authoritative for that clone.
    if (
        _shared_mtp_target_model(vllm_config) is not None
        and _TARGET_CONTEXTS.get(spec) is not None
    ):
        return resolved_dtype

    _TARGET_CONTEXTS.set(
        spec,
        TargetKvCacheContext(
            cache_dtype=target_dtype,
            block_size=target_bs,
            kv_plan=target_plan,
            explicit_draft_kv_cache_dtype=resolved_dtype,
        ),
    )
    return resolved_dtype
