# SPDX-License-Identifier: Apache-2.0
"""Keep Step3.5 MTP per-layer shared heads.

Corresponds to: vllm/v1/worker/gpu/spec_decode/eagle/utils.py
Target   : load_eagle_model
Baseline : v0.31.0 (341bf7d4d1)
Why      : V2 replaces every ``layer.shared_head.head`` with the target
           ``lm_head`` when the draft has no top-level ``lm_head``. Step3.5
           checkpoints store a distinct head on each MTP layer. Sharing the
           target head changes the draft argmax. Eagle load also reuses the
           target ``quant_config`` after VL remaps ignore paths to
           ``language_model.model.*``, which breaks MTP ``model.*`` skips.
How      : use the draft configuration to select Step3.5 before any mutation.
           The draft retains its own head references across upstream loading.
Scope    : Step3.5 / 3.7 MTP only. Never replace the shared get_model binding.
Remove   : when upstream stops replacing per-layer shared heads, grows the
           same flag, and gives eagle drafts an unmapped quant config.
"""

from __future__ import annotations

from functools import wraps
from typing import Any

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="keep Step3.5 per-layer shared_head during eagle load",
    )


def _refresh_draft_quant_config(vllm_config: Any) -> Any:
    """Give MTP drafts a quant_config whose ignore paths still match model.*."""
    if vllm_config is None or getattr(vllm_config, "speculative_config", None) is None:
        return vllm_config
    from vllm.config import replace
    from vllm.model_executor.models.utils import get_draft_quant_config

    draft_quant_config = get_draft_quant_config(vllm_config)
    if draft_quant_config is None:
        return vllm_config
    return replace(vllm_config, quant_config=draft_quant_config)


def _wrap_load_eagle_model(original: Any) -> Any:
    @wraps(original)
    def load_eagle_model(target_model: Any, vllm_config: Any) -> Any:
        spec = getattr(vllm_config, "speculative_config", None)
        if spec is None or not spec.use_step3p5_mtp():
            return original(target_model, vllm_config)
        draft = original(target_model, _refresh_draft_quant_config(vllm_config))
        if getattr(draft, "has_own_shared_head", False):
            draft.restore_checkpoint_heads()
        return draft

    return load_eagle_model


def _apply() -> None:
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

    # [ILU override] load_eagle_model — delta: restore checkpoint
    # shared_head.head when the draft sets has_own_shared_head.
    p.rebind_module_func(
        eagle_utils,
        "load_eagle_model",
        _wrap_load_eagle_model(eagle_utils.load_eagle_model),
    )
