# SPDX-License-Identifier: Apache-2.0
"""Keep native tower weights in checkpoint precision during construction."""

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__, _apply, detail="Scope native quantization to non-tower layers"
    )


def _apply() -> None:
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    from vllm_iluvatar.model_executor.layers.quantization.configs.native import (
        wrap_mark_tower_model,
    )

    SupportsMultiModal._mark_tower_model = wrap_mark_tower_model(
        SupportsMultiModal._mark_tower_model
    )
