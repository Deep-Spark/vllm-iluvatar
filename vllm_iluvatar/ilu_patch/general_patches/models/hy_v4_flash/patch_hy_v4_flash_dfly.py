# SPDX-License-Identifier: Apache-2.0
"""Adapt EngineArgs.create_speculative_config and the V2 init_speculator factory.

vLLM 0.31 (341bf7d4) can validate a custom proposer but its GPU V2 factory
does not construct the Flash DFly proposer. Remove these wrappers once both
configuration and construction support DFly upstream.
"""

import inspect
from copy import copy
from functools import wraps

from vllm_iluvatar.ilu_patch import general_patch as p

_CLASS = "vllm_iluvatar.models.hy_v4_flash.speculator.FlashDFlySpeculator"


def register():
    p.register_once(
        __name__, _apply, detail="HY4 Flash DFly configuration and V2 proposer"
    )


def _apply():
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.worker.gpu import spec_decode

    original_config = EngineArgs.create_speculative_config
    inspect.signature(original_config).bind(None, None, None)

    @wraps(original_config)
    def config(self, target_model_config, target_parallel_config):
        raw = self.speculative_config or {}
        if raw.get("method", self.spec_method) != "dfly":
            return original_config(self, target_model_config, target_parallel_config)
        if target_model_config.hf_text_config.model_type != "hy_v4_flash":
            raise ValueError("DFly requires a HY4 Flash checkpoint")
        if "method" in raw and self.spec_method is not None:
            raise ValueError(
                "Specify DFly via --spec-method or --speculative-config only once"
            )
        from vllm_iluvatar.models.hy_v4_flash.dfly import resolve_draft_steps

        # EngineArgs merges CLI aliases in place. Keep the caller's options intact.
        args = copy(self)
        args.spec_method = None
        options = {k.replace("-", "_"): v for k, v in raw.items()}
        if "num_speculative_tokens" in options and self.spec_tokens is not None:
            raise ValueError("Do not combine --spec-tokens and num_speculative_tokens")
        steps = resolve_draft_steps(
            target_model_config.hf_config,
            options.get("num_speculative_tokens", self.spec_tokens),
        )
        args.spec_tokens = None
        args.speculative_config = {
            **options,
            "method": "custom_class",
            "model": _CLASS,
            "num_speculative_tokens": steps,
        }
        result = original_config(args, target_model_config, target_parallel_config)
        if result and result.model == _CLASS and result.method == "custom_class":
            result.method = "dfly"
        return result

    original_init = spec_decode.init_speculator
    inspect.signature(original_init).bind(None, None)

    @wraps(original_init)
    def init(vllm_config, device):
        spec = vllm_config.speculative_config
        if spec and spec.method == "dfly" and spec.model == _CLASS:
            from vllm_iluvatar.models.hy_v4_flash.speculator import FlashDFlySpeculator

            return FlashDFlySpeculator(vllm_config, device)
        return original_init(vllm_config, device)

    EngineArgs.create_speculative_config = config
    p.rebind_module_func(spec_decode, "init_speculator", init)
