# SPDX-License-Identifier: Apache-2.0
"""Iluvatar patch layer.

Two kinds of patches live here:

  1. Early import-compat shims + import-hook registration
     (``patch_import_compat.py`` / ``patch_custom_ops.py``).  These are applied
     at startup via ``vllm_iluvatar._load_import_compat_patch()`` (main process
     + spawned workers), BEFORE deep ``import vllm`` — they are NOT imported by
     this package ``__init__`` to keep startup cheap.  Required for community
     symbols called at *import time* (e.g. ``vllm._custom_ops``).

  2. Late-phase (general_plugins) patches that only need an initialised vLLM
     (module/class objects present).  Wiring modules live in
     ``ilu_patch.general_patches`` and expose ``register()``; override
     implementations stay in upstream-mirrored packages such as
     ``vllm_iluvatar.distributed``. They are auto-discovered + applied by
     ``apply_general_patches()`` from ``register_general`` (the
     ``vllm.general_plugins`` entry point).

To add a late-phase patch: put the override implementation in the
upstream-mirrored module, then add one small wiring module under
``ilu_patch.general_patches`` exposing ``def register() -> None``. The wiring
module should perform lazy imports, guards, and rebinding only.
For Scheduler.schedule, export SCHEDULE_TRANSFORM instead. Discovery passes
these rules to the single register_schedule installer after scanning all roots.
"""

from __future__ import annotations

import importlib
import pkgutil

from vllm.logger import init_logger

logger = init_logger(__name__)

# Root packages scanned recursively for ``register()`` callables.
# Centralising wiring here keeps upstream-mirrored implementation directories
# from accumulating ``*_patch.py`` files as the plugin grows.
_PATCH_PACKAGES = [
    "vllm_iluvatar.ilu_patch.general_patches",
]

_applied = False


def _raise_import_error(name: str) -> None:
    # walk_packages otherwise silently skips subpackages raising ImportError.
    raise ImportError(f"Failed to discover ILU patches under {name}")


def apply_general_patches() -> None:
    """Discover patches and compose scheduler changes after all roots are scanned.

    Recursively scans each root in ``_PATCH_PACKAGES`` and calls
    ``register()`` on every non-package module that defines it.
    """
    global _applied
    if _applied:
        return
    _applied = True

    try:
        _discover_and_apply()
    except Exception:
        _applied = False
        raise


def _iter_patch_modules():
    """Yield leaf modules without running their registration hooks."""
    for pkg_name in _PATCH_PACKAGES:
        try:
            pkg = importlib.import_module(pkg_name)
        except Exception:
            logger.exception("ILU: failed to import patch package %s", pkg_name)
            continue
        for info in pkgutil.walk_packages(
            pkg.__path__, pkg.__name__ + ".", onerror=_raise_import_error
        ):
            if info.ispkg:
                continue
            # One patch must not take down the rest of the chain. A failed
            # import leaves later modules applying as usual.
            try:
                module = importlib.import_module(info.name)
            except Exception:
                logger.exception("ILU: failed to import patch %s", info.name)
                continue
            yield info.name, module


def _discover_patches(*, register_patches: bool):
    """Collect the same ordered rules for runtime installation and read-only tests."""
    transforms = {}
    install_schedule = None
    for name, module in _iter_patch_modules():
        transform = getattr(module, "SCHEDULE_TRANSFORM", None)
        if transform is not None:
            transforms[name] = transform
        install = getattr(module, "register_schedule", None)
        if callable(install):
            if install_schedule is not None and install_schedule is not install:
                raise RuntimeError("Multiple Scheduler.schedule installers")
            install_schedule = install
        if register_patches:
            register = getattr(module, "register", None)
            if callable(register):
                try:
                    register()
                except Exception:
                    logger.exception("ILU: failed to apply patch %s", name)

    if transforms and install_schedule is None:
        raise RuntimeError("Scheduler.schedule transforms found without an installer")
    return install_schedule, tuple(transforms[name] for name in sorted(transforms))


def _discover_and_apply() -> None:
    install, rules = _discover_patches(register_patches=True)
    if install is not None:
        install(rules)
