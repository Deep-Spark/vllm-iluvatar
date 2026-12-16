# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Connect the GLM5Next pooled layout to the upstream HiSparse resolver.

Corresponds to: vllm/v1/hisparse/{binding,layout}.py
Target: resolve_hisparse_specs, get_hisparse_kv_cache_groups
Baseline: 341bf7d4
Why: Pooled MQA and token KV have different physical page sizes.
How: Delegate only pooled GLM5Next requests to the model implementation.
Scope: GLM5Next HiSparse with pooled indexer specs.
Remove: When upstream resolves pooled indexer storage pages directly.
"""

from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

from vllm_iluvatar.ilu_patch import general_patch as p


def _uses_pooled_layout(config, specs):
    if (
        getattr(getattr(config, "attention_config", None), "hisparse_config", None)
        is None
    ):
        return False
    from vllm_iluvatar.models.glm5next.attention import is_glm5next_config

    return is_glm5next_config(config) and any(
        isinstance(spec, MLAAttentionSpec)
        and spec.cache_role is SparseCacheRole.INDEXER
        and spec.tokens_per_state > 1
        for spec in specs.values()
    )


def register():
    p.register_once(__name__, _apply, detail="GLM5Next HiSparse pooled indexer layout")


def _apply():
    from vllm.v1.hisparse import binding, layout

    original_groups = layout.get_hisparse_kv_cache_groups
    original_resolve = binding.resolve_hisparse_specs

    def get_hisparse_kv_cache_groups(vllm_config, kv_cache_spec):
        if _uses_pooled_layout(vllm_config, kv_cache_spec):
            from vllm_iluvatar.models.glm5next.hisparse import pooled_groups

            return pooled_groups(vllm_config, kv_cache_spec)
        return original_groups(vllm_config, kv_cache_spec)

    def resolve_hisparse_specs(vllm_config, kv_cache_spec, attn_layers):
        if _uses_pooled_layout(vllm_config, kv_cache_spec):
            from vllm_iluvatar.models.glm5next.hisparse import resolve_pooled_specs

            return resolve_pooled_specs(vllm_config, kv_cache_spec, attn_layers)
        return original_resolve(vllm_config, kv_cache_spec, attn_layers)

    p.rebind_module_func(
        layout, "get_hisparse_kv_cache_groups", get_hisparse_kv_cache_groups
    )
    p.rebind_module_func(binding, "resolve_hisparse_specs", resolve_hisparse_specs)
