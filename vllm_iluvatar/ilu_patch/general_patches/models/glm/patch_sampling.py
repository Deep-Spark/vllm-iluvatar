# SPDX-License-Identifier: Apache-2.0
"""Wire the optional V1 sampler for GLM deployments.

Target   : TopKTopPSampler.forward_native
Why      : support sorted and radix sampling on ivcore30.
How      : select the native kernel by environment, hardware and input shape.
Scope    : VLLM_ILU_GLM_SAMPLING_MODE applies to all eligible V1 samplers
           in the process. Enable it only in the intended launch environment.
Remove   : when upstream supports equivalent native GLM sampling.

Corresponds to: vllm/v1/sample/ops/topk_topp_sampler.py
Baseline : v0.31.0 (341bf7d4)
"""

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(__name__, _apply, detail="V1 GLM CQ sampling")


def _apply() -> None:
    import vllm.v1.sample.ops.topk_topp_sampler as _m

    from vllm_iluvatar.v1.sample.ops import glm_sampling as impl

    p.check_signatures(_m.TopKTopPSampler, impl, ["forward_native"], strict=True)
    _m.TopKTopPSampler.forward_native = impl.forward_native
