# SPDX-License-Identifier: Apache-2.0
"""Model-level hook for ``--load-format dummy`` side tables (Engram / DFly).

Upstream ``process_weights_after_loading(model)`` already calls
``model.process_weights_after_loading()`` when present. Models that own
mmap'd / non-Parameter tables implement ``install_dummy_side_tables`` once;
VL wrappers forward to ``language_model``.
"""

from __future__ import annotations


class DummySideTablesMixin:
    """Skip real side-table install under dummy; subclasses mark no-op storage."""

    def process_weights_after_loading(self) -> None:
        from vllm_iluvatar.model_executor.layers.quantization.common import (
            weight_utils,
        )

        orig = getattr(super(), "process_weights_after_loading", None)
        if callable(orig):
            orig()
        if not weight_utils.is_dummy_load():
            return
        self.install_dummy_side_tables()

    def install_dummy_side_tables(self) -> None:
        """Default: DeepSeek-style ``self.model.engram_layer_ids`` + ``_engram_layers()``.

        Only the DeepSeek CausalLM layout uses this default. VL wrappers and
        Hy4 override it — they do not share that layout.
        """
        inner = getattr(self, "model", None)
        if inner is None:
            raise NotImplementedError(
                f"{type(self).__name__} must implement install_dummy_side_tables()"
            )
        if not getattr(inner, "engram_layer_ids", None):
            return
        for engram in inner._engram_layers():
            engram.ensure_dummy_storage()
