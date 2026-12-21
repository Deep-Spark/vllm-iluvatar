# SPDX-License-Identifier: Apache-2.0
"""Process-wide load mode: real checkpoint vs ``--load-format dummy``.

Bound at ``BaseModelLoader.__init__`` (see
``ilu_patch/general_patches/patch_load_mode.py``). When bound, the loader
instance is the fact. When unbound, fall back to ``load_config.load_format``
so a missed bind patch does not ``RuntimeError`` a real load.

Dummy bringup is one-shot: contract tensors and ``_ilu_dummy_contract`` stay
on the module. A later real reload needs a fresh load, not a mode flip.
``require_reloadable`` turns that into a runtime check on ``reload_weights``
/ ``update_weights``.
"""

from __future__ import annotations

from vllm.logger import init_logger

logger = init_logger(__name__)

_MODE: bool | None = None  # True=dummy, False=real, None=unbound


def bind_load_mode(loader) -> None:
    """Record whether ``loader`` is a ``DummyModelLoader``."""
    global _MODE
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

    dummy = isinstance(loader, DummyModelLoader)
    if _MODE is not None and dummy != _MODE:
        raise RuntimeError(
            "load mode already bound as "
            f"{'dummy' if _MODE else 'real'}; refusing to rebind as "
            f"{'dummy' if dummy else 'real'}. A process keeps one load mode; "
            "restart to switch dummy/real. reset_load_mode() is test-only."
        )
    _MODE = dummy


def reset_load_mode() -> None:
    """Clear the bind (unit tests)."""
    global _MODE
    _MODE = None


def _fallback_is_dummy() -> bool | None:
    """``load_config.load_format == dummy``, or ``None`` if no config is bound."""
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    if cfg is None:
        return None
    raw = cfg.load_config.load_format
    fmt = str(getattr(raw, "value", raw)).lower()
    return fmt == "dummy"


def is_dummy() -> bool:
    """True under dummy bringup.

    Bound mode wins. Unbound falls back to ``load_config`` after
    ``warning_once``. Unbound and no config → ``RuntimeError``.
    """
    if _MODE is not None:
        return _MODE
    fallback = _fallback_is_dummy()
    if fallback is None:
        raise RuntimeError(
            "load mode not bound: construct a BaseModelLoader "
            "(or call bind_load_mode()) before querying is_dummy()"
        )
    logger.warning_once("load mode not bound; falling back to load_config.load_format")
    return fallback


def require_reloadable(*, where: str) -> None:
    """Reject in-place weight updates after dummy bringup.

    Dummy ``create_weights`` installs contract tensors; Methods that took
    the dummy branch also set ``_already_called_process_weights_after_loading``.
    A later ``model.load_weights`` would copy trainer bytes into those
    buffers and skip real conversion. Restart with a real checkpoint.
    """
    dummy = _MODE is True
    if not dummy and _MODE is None:
        dummy = is_dummy()
    if dummy:
        raise RuntimeError(
            f"{where}: --load-format dummy is one-shot; "
            "reload_weights / update_weights cannot replace dummy contract "
            "tensors. Restart with a real checkpoint."
        )
