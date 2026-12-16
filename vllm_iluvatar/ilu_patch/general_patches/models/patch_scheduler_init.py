# SPDX-License-Identifier: Apache-2.0
"""Configure model-specific scheduling policies after scheduler construction.

Corresponds to: vllm/v1/core/sched/scheduler.py
Target   : Scheduler.__init__
Baseline : v0.31.0 (341bf7d4)
Why      : the connector and KV cache managers must already be resolved.
How      : call the original once, then apply model-owned instance policies.
Scope    : GLM5Next EAGLE proof refresh and DeepSeek V4.1 indexer hits,
              replay alignment and producer prefill budgeting.
Remove   : when upstream exposes a post-init hook or all policies retire.
"""

from functools import wraps

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(__name__, _apply, detail="model-specific scheduler policies")


def _apply() -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_iluvatar.models.deepseek_v41.indexer_prefix_cache import (
        configure_indexer_prefix_hits,
    )
    from vllm_iluvatar.models.glm5next.eagle_proof_lru import (
        make_eagle_proof_configurator,
    )

    from .deepseek_v41.patch_prefill_budget import configure_prefill_budget
    from .deepseek_v41.patch_prefix_replay_alignment import (
        configure_prefix_replay_alignment,
    )

    configure_eagle = make_eagle_proof_configurator()
    original = Scheduler.__init__

    # [ILU override] Scheduler.__init__ — preserve GLM then DSV4.1 ordering.
    @wraps(original)
    def configured(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if configure_eagle is not None:
            configure_eagle(self)
        configure_indexer_prefix_hits(self)
        configure_prefix_replay_alignment(self)
        configure_prefill_budget(self)

    Scheduler.__init__ = configured
