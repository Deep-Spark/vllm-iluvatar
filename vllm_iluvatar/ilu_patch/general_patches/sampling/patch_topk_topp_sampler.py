# SPDX-License-Identifier: Apache-2.0
"""Wire the model-independent weighted-radix top-p mask.

Target   : apply_top_k_top_p
Why      : accelerate supported MR/CQ distributions.
How      : rebind the function and its imported aliases, including V2 callers.
Scope    : V1 and V2. Unsupported inputs retain the upstream mask.
Remove   : when upstream provides equivalent radix masking.

Corresponds to: vllm/v1/sample/ops/topk_topp_sampler.py
Baseline : v0.31.0 (341bf7d4)
"""

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(__name__, _apply, detail="MR/CQ top-p mask")


def _apply() -> None:
    import vllm.v1.sample.ops.topk_topp_sampler as _m

    import vllm_iluvatar.v1.sample.ops.topk_topp_sampler as impl

    p.check_signatures(_m, impl, ["apply_top_k_top_p"], strict=True)
    p.rebind_module_func(_m, "apply_top_k_top_p", impl.apply_top_k_top_p)
