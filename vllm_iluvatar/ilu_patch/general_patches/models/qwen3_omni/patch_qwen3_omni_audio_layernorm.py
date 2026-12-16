# SPDX-License-Identifier: Apache-2.0
"""Wiring for routing the Qwen3-Omni audio encoder's LayerNorm to ixformer.

Corresponds to: vllm/model_executor/models/qwen3_omni_moe_thinker.py

ILU general-plugins patch, auto-discovered from the centralized
``ilu_patch.general_patches`` package during ``register_general``.

The override implementation lives in
``vllm_iluvatar.model_executor.layers.layernorm`` (``IluLayerNorm`` /
``convert_layer_norms_``); this module only performs register-time wiring.

Target   : vllm.model_executor.models.qwen3_omni_moe_thinker.
           Qwen3OmniMoeAudioEncoder.__init__
Baseline : main_61ac3680210
Why      : the encoder builds plain ``nn.LayerNorm`` (2 per layer plus
           ``ln_post``), which dispatches to ``at::native::
           vectorized_layer_norm_kernel``. That kernel is element-rate bound on
           Iluvatar and reaches only ~283 GB/s of the ~1350 GB/s HBM ceiling,
           versus ~1000 GB/s for ixformer's register-cached ``layer_norm``.
           Measured on TG-V300X (ivcore30) at ``[12224, 1024]`` bf16, the shape
           seen at 24 layers x 64 audios x 191 frames: 0.177 ms -> 0.050 ms per
           norm, which is ~13% of audio-encoder time.
           RMSNorm is unaffected -- it already runs at ~1300 GB/s -- so this is
           the only norm on the ASR path with headroom.
How      : delegation wrapper around ``__init__`` (no method-body copy, so no
           fingerprint guard) that retypes the freshly built LayerNorm modules
           via ``convert_layer_norms_``. Patching construction rather than
           ``forward`` keeps the encoder's own forward untouched, and covers
           ``ln_post`` and every future LayerNorm the encoder gains.
Scope    : Qwen3-Omni thinker and Qwen3-ASR audio towers (both instantiate this
           encoder). Gated by ``VLLM_ILU_AUDIO_LAYERNORM_IXF`` (default ON);
           ``IluLayerNorm.forward`` additionally falls back to the community
           path per call for shapes/dtypes the kernel does not accelerate.
Remove   : when community vLLM routes encoder LayerNorm through a
           platform-specific hook, or aten's kernel vectorizes 2-byte loads on
           Iluvatar.

Timing   : the target runs at model construction, so the patch must land before
           the model is loaded; ``apply_general_patches()`` runs from
           ``register_general`` (inside ``create_engine_config``), which is
           early enough. Unit tests must call ``register()`` before building the
           encoder.
"""

from __future__ import annotations

import functools
import logging

from vllm_iluvatar.ilu_patch import general_patch as p

logger = logging.getLogger(__name__)

_SYMBOL = "Qwen3OmniMoeAudioEncoder.__init__"


def register() -> None:
    """Register the Iluvatar audio-encoder LayerNorm conversion."""
    p.register_once(
        __name__,
        _apply,
        detail=f"{_SYMBOL} -> retype nn.LayerNorm to IluLayerNorm",
    )


def _apply() -> None:
    from vllm import envs

    if not envs.VLLM_ILU_AUDIO_LAYERNORM_IXF:
        logger.debug(
            "ILU: VLLM_ILU_AUDIO_LAYERNORM_IXF is off; audio encoder keeps "
            "aten LayerNorm"
        )
        return

    try:
        from vllm.model_executor.models.qwen3_omni_moe_thinker import (
            Qwen3OmniMoeAudioEncoder,
        )
    except ImportError:  # baseline without the Qwen3-Omni audio tower
        logger.debug("ILU: Qwen3OmniMoeAudioEncoder unavailable; skipping patch")
        return

    from vllm_iluvatar.model_executor.layers.layernorm import convert_layer_norms_

    orig_init = Qwen3OmniMoeAudioEncoder.__init__

    # [ILU override] Qwen3OmniMoeAudioEncoder.__init__ - delta: after the
    # community body builds the tower, retype its plain nn.LayerNorm modules so
    # they use the ixformer register-cached kernel instead of aten's.
    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs) -> None:
        orig_init(self, *args, **kwargs)
        converted = convert_layer_norms_(self)
        logger.info(
            "ILU: retyped %d audio-encoder LayerNorm module(s) to IluLayerNorm",
            converted,
        )

    Qwen3OmniMoeAudioEncoder.__init__ = __init__
