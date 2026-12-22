# SPDX-License-Identifier: Apache-2.0
"""Bind dummy/real load mode when a loader is constructed.

Corresponds to: vllm/model_executor/model_loader/base_loader.py
                ``BaseModelLoader.__init__``
Why           : Quant Methods and Engram/DFly need a single truth source for
                ``--load-format dummy``. The weight-cache daemon calls
                ``create_model`` without ``load_model``, so bind happens at
                loader construction. Every community loader that overrides
                ``load_model`` still calls ``super().__init__``.
How           : wrap loader ``__init__``; bind from
                ``isinstance(self, DummyModelLoader)``. Worker reload guards
                live in ``patch_dummy_reload_guard`` so a missing private
                Worker method cannot skip this bind. Wrap only — no
                full-body fingerprint.
Remove        : if upstream exposes an official load-mode hook on the loader.
"""

from __future__ import annotations

import functools

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="bind dummy/real load mode",
    )


def _apply() -> None:
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    from vllm_iluvatar.model_executor.layers.quantization.common.load_mode import (
        bind_load_mode,
    )

    orig_init = BaseModelLoader.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        bind_load_mode(self)

    # Class method: setattr on the class is enough (see general_patch.rebind_module_func).
    BaseModelLoader.__init__ = __init__
