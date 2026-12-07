# SPDX-License-Identifier: Apache-2.0
"""Wiring for the Iluvatar ``SpecDecodeBaseProposer.model_returns_tuple`` override.

Corresponds to: vllm/v1/spec_decode/llm_base_proposer.py

ILU general-plugins patch, auto-discovered from the centralized
``ilu_patch.general_patches`` package during ``register_general``.

The override implementation lives in
``vllm_iluvatar.v1.spec_decode.llm_base_proposer``; this module only performs
register-time wiring.

Target   : vllm.v1.spec_decode.llm_base_proposer.SpecDecodeBaseProposer.
           model_returns_tuple
Baseline : v0.31.0 (db9527a468)
Why      : upstream handles DeepSeek V3.2 but does not recognize the plugin
           GLM and HYV4 draft architectures that return separate hidden states
           for logits and feedback.
How      : wrap the instance method with ``make_model_returns_tuple`` and
           setattr it back onto the class (instances resolve through the class
           at call time).
Scope    : mtp-method speculative decoding on Iluvatar.
Remove   : when upstream recognises the ilu MTP draft arch (or exposes a hook).
"""

from __future__ import annotations

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    """Register the Iluvatar model_returns_tuple wrapper."""
    p.register_once(
        __name__,
        _apply,
        detail="SpecDecodeBaseProposer.model_returns_tuple ilu MTP tuple contract",
    )


def _apply() -> None:
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

    from vllm_iluvatar.v1.spec_decode.llm_base_proposer import (
        make_model_returns_tuple,
    )

    orig = SpecDecodeBaseProposer.model_returns_tuple
    # [ILU override] model_returns_tuple - delta: treat IluGlmMoeDsaMTPModel as
    # a DeepSeek-family tuple-returning MTP draft; delegate otherwise.
    SpecDecodeBaseProposer.model_returns_tuple = make_model_returns_tuple(orig)

    if hasattr(SpecDecodeBaseProposer, "_update_positions_dependent_metadata"):
        from vllm_iluvatar.v1.spec_decode.glm_dcp import make_update_positions

        SpecDecodeBaseProposer._update_positions_dependent_metadata = (
            make_update_positions(
                SpecDecodeBaseProposer._update_positions_dependent_metadata
            )
        )
