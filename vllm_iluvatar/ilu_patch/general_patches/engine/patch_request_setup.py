# SPDX-License-Identifier: Apache-2.0
"""Configure model-specific request handling on the engine's first request.

Target: vllm.v1.engine.core.EngineCore.preprocess_add_request on vLLM 0.31.
The engine loads general plugins from inside its constructor. Its request hasher
and scheduler are both available before preprocessing the first request.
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
