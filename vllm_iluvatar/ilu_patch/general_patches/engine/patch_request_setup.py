# SPDX-License-Identifier: Apache-2.0
"""Configure model-specific request handling on the engine's first request.

Corresponds to: vllm/v1/engine/core.py
Target: vllm.v1.engine.core.EngineCore.preprocess_add_request on vLLM 0.31.
Baseline: vLLM 0.31.0 at db9527a468
Why: The engine loads general plugins from inside its constructor. Its request
    hasher and scheduler are both available before preprocessing the first
    request. Model-specific setup hooks share this single override.
How: Run registered setup callbacks once before the first request is
    preprocessed, then run the output hooks they return after preprocessing.
Scope: EngineCore request preprocessing for callbacks registered by model patches.
Remove: When upstream EngineCore provides a request-setup hook after scheduler
    construction.
"""

from functools import wraps

from vllm_iluvatar.ilu_patch import general_patch as p

_setups = {}


def register_request_setup(name, setup):
    _setups[name] = setup
    p.register_once(__name__, _apply, detail="configure model request preprocessing")


def _apply():
    from vllm.v1.engine.core import EngineCore

    original = EngineCore.preprocess_add_request

    @wraps(original)
    def preprocess(engine, request):
        hooks = getattr(engine, "_ilu_request_output_hooks", None)
        if hooks is None:
            hooks = []
            for setup in _setups.values():
                hook = setup(engine)
                if hook is not None:
                    hooks.append(hook)
            engine._ilu_request_output_hooks = hooks
        result = original(engine, request)
        for hook in hooks:
            hook(result)
        return result

    EngineCore.preprocess_add_request = preprocess
