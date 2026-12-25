# SPDX-License-Identifier: Apache-2.0
"""Config-aware indexer KV dtype matches live + Mooncake paths."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_iluvatar.models.glm5next.attention import GLM5NEXT_ARCHS
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    indexer_kv_dtype,
    indexer_kv_dtype_for_config,
)


@pytest.fixture
def ilu_envs_applied(monkeypatch):
    """Register Iluvatar readers so is_set / getattr use blank=unset semantics."""
    import vllm.envs as community_envs

    import vllm_iluvatar.envs as ilu_envs

    monkeypatch.setattr(
        community_envs,
        "environment_variables",
        dict(community_envs.environment_variables),
    )
    community_envs.disable_envs_cache()
    monkeypatch.setattr(ilu_envs, "_applied", False)
    ilu_envs.apply()
    yield ilu_envs
    community_envs.disable_envs_cache()
    monkeypatch.setattr(ilu_envs, "_applied", False)


def _cfg(*, architectures=None, model_type=None, quant_config=None):
    text = SimpleNamespace(model_type=model_type) if model_type is not None else None
    model_config = SimpleNamespace(
        architectures=list(architectures or []),
        hf_text_config=text,
        hf_config=text,
    )
    return SimpleNamespace(model_config=model_config, quant_config=quant_config)


def test_for_config_glm5next_uses_arch_not_model_type(ilu_envs_applied, monkeypatch):
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_DS4_INDEXER_KV_DTYPE", raising=False)

    # architectures hit GLM5Next even if model_type is unrelated / missing.
    glm = _cfg(architectures=[GLM5NEXT_ARCHS[0]], model_type="something_else")
    assert indexer_kv_dtype_for_config(glm) == "bf16"

    # model_type alone must NOT select the GLM5Next resolver.
    fake = _cfg(architectures=["DeepseekV41ForCausalLM"], model_type="glm5_next")
    assert indexer_kv_dtype_for_config(fake) == indexer_kv_dtype()


def test_for_config_v41_matches_indexer_kv_dtype(ilu_envs_applied, monkeypatch):
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.setenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", "int8")
    cfg = _cfg(architectures=["DeepseekV41ForCausalLM"], model_type="deepseek_v41")
    assert indexer_kv_dtype_for_config(cfg) == "int8"
    assert indexer_kv_dtype_for_config(cfg) == indexer_kv_dtype()


def test_mooncake_helper_uses_for_config(ilu_envs_applied, monkeypatch):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
        layout,
    )

    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", raising=False)
    glm = _cfg(architectures=[GLM5NEXT_ARCHS[0]], model_type="not_glm5")
    assert layout._mooncake_indexer_kv_dtype(glm) == "bf16"


def test_glm5next_explicit_dtype_validated(ilu_envs_applied, monkeypatch):
    from vllm_iluvatar.models.glm5next.attention import (
        resolve_glm5next_indexer_kv_dtype,
    )

    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "fp4")
    with pytest.raises(ValueError, match="bf16, fp8, or int8"):
        resolve_glm5next_indexer_kv_dtype(None)


def test_glm5next_blank_indexer_dtype_still_auto_fp8(ilu_envs_applied, monkeypatch):
    """Blank OS value is unset; ivcore30 + IluFp8Config keeps auto fp8."""
    from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import (
        IluFp8Config,
    )
    from vllm_iluvatar.models.glm5next import attention as glm_attn
    from vllm_iluvatar.models.glm5next.attention import (
        resolve_glm5next_indexer_kv_dtype,
    )

    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "  ")
    monkeypatch.setattr(glm_attn, "is_ivcore30", lambda: True)
    assert not ilu_envs_applied.is_set("VLLM_ILU_INDEXER_KV_DTYPE")
    # Checkpoint-serialized flag avoids upstream Fp8Config rejecting "online" fp8.
    quant = IluFp8Config(is_checkpoint_fp8_serialized=True)
    assert resolve_glm5next_indexer_kv_dtype(quant) == "fp8"

    glm = _cfg(
        architectures=[GLM5NEXT_ARCHS[0]],
        quant_config=quant,
    )
    assert indexer_kv_dtype_for_config(glm) == "fp8"


@pytest.mark.parametrize("arch", ["GlmMoeDsaForCausalLM", "IluGlmMoeDsaForCausalLM"])
@pytest.mark.parametrize("override", ["V41", "DS4"])
def test_glm_dsa_dtype_and_mooncake_identity(
    ilu_envs_applied, monkeypatch, arch, override
):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
        layout,
    )

    glm = _cfg(architectures=[arch])
    ds = _cfg(architectures=["DeepseekV41ForCausalLM"])
    monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.is_ivcore30", lambda: True)
    for name in ("V41", "DS4"):
        monkeypatch.delenv(f"VLLM_ILU_{name}_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    assert layout._mooncake_indexer_kv_dtype(glm) == "bf16"
    monkeypatch.setenv(f"VLLM_ILU_{override}_INDEXER_KV_DTYPE", "int8")
    assert indexer_kv_dtype_for_config(glm) == "bf16"
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "bf16")
    assert layout._mooncake_indexer_kv_dtype(glm) == "bf16"
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "fp8")
    assert indexer_kv_dtype_for_config(glm) == "fp8"
    assert layout._mooncake_indexer_kv_dtype(glm) == "fp8"
    assert indexer_kv_dtype_for_config(ds) == "int8"
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "int8")
    with pytest.raises(ValueError, match="ivcore30.*bf16.*fp8"):
        indexer_kv_dtype_for_config(glm)
    with pytest.raises(ValueError, match="ivcore30.*bf16.*fp8"):
        layout._mooncake_indexer_kv_dtype(glm)


def test_glm_store_namespace_matches_live_page_bytes(ilu_envs_applied, monkeypatch):
    import torch

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
        layout,
    )
    from vllm_iluvatar.models.glm_moe_dsa import attention

    monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", "int8")
    namespaces = {}
    for arch in ("GlmMoeDsaForCausalLM", "IluGlmMoeDsaForCausalLM"):
        cfg = _cfg(architectures=[arch])
        cfg.parallel_config = SimpleNamespace()
        cfg.cache_config = SimpleNamespace(block_size=64)
        cfg.compilation_config = SimpleNamespace(static_forward_context={})
        monkeypatch.setattr(attention, "get_current_vllm_config", lambda cfg=cfg: cfg)
        for fmt, dtype, token_bytes in [
            ("bf16", torch.bfloat16, 256),
            ("fp8", torch.uint8, 132),
        ]:
            monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", fmt)
            assert attention.glm_moe_dsa_indexer_kv_dtype() == fmt
            cache = attention.IluGlmMoeDsaIndexerCache(
                128, dtype, fmt, cfg.cache_config
            )
            spec = cache.get_kv_cache_spec(cfg)
            assert spec.page_size_bytes == 64 * token_bytes
            groups = [SimpleNamespace(kv_cache_spec=spec)]
            plan = SimpleNamespace(
                kv_cache_layout=None,
                kv_cache_groups=groups,
                prefix_cacheable_groups=groups,
            )
            namespace = layout.compute_store_topology_namespace(
                cfg, plan, hash_block_size=64
            )
            assert namespaces.setdefault(fmt, namespace) == namespace
    assert namespaces["bf16"] != namespaces["fp8"]


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("dcp,swa", [(1, False), (2, False), (1, True)])
def test_glm_loop_cache_spec_matches_bound_pages(monkeypatch, fp8, dcp, swa):
    import torch

    from vllm_iluvatar.models.glm_loop.attention import GlmLoopIndexerCache
    from vllm_iluvatar.models.glm_moe_dsa import attention

    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        cache_config=SimpleNamespace(block_size=64),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(loop_kv_cache_swa=swa)
        ),
    )
    monkeypatch.setattr(attention, "get_current_vllm_config", lambda: cfg)
    dtype = torch.uint8 if fp8 else torch.bfloat16
    cache = GlmLoopIndexerCache(128, dtype, "loop", cfg.cache_config)
    spec = cache.get_kv_cache_spec(cfg)
    assert spec.head_size == (132 if fp8 else 128)
    assert spec.dcp_sharded == (dcp > 1 or swa)
    pages = torch.empty((4, 1, 64, spec.head_size), dtype=dtype)[::2]
    cache.bind_kv_cache(pages)
    assert cache.kv_cache.shape == (2, 64, spec.head_size)
    assert cache.kv_cache.stride(0) == pages.stride(0)
    if fp8:
        with pytest.raises(ValueError, match="page layout"):
            cache.bind_kv_cache(torch.empty((2, 64, 136), dtype=dtype))


def test_glm_dsa_policy_owned_by_model_module_and_non_target_inherits_default(
    ilu_envs_applied, monkeypatch
):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
        layout,
    )
    from vllm_iluvatar.models.glm_moe_dsa import attention as glm_dsa_attn
    from vllm_iluvatar.v1.attention.backends.mla import ilu_indexer

    # GLM DSA arch allowlist and default resolver live in the model module.
    assert not hasattr(ilu_indexer, "_GLM_MOE_DSA_ARCHS")
    assert not hasattr(ilu_indexer, "glm_moe_dsa_indexer_kv_dtype")
    assert hasattr(glm_dsa_attn, "GLM_MOE_DSA_ARCHS")
    assert hasattr(glm_dsa_attn, "is_glm_moe_dsa_config")
    assert hasattr(glm_dsa_attn, "resolve_glm_moe_dsa_indexer_kv_dtype")

    monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.is_ivcore30", lambda: True)
    for name in (
        "VLLM_ILU_INDEXER_KV_DTYPE",
        "VLLM_ILU_V41_INDEXER_KV_DTYPE",
        "VLLM_ILU_DS4_INDEXER_KV_DTYPE",
    ):
        monkeypatch.delenv(name, raising=False)

    glm = _cfg(architectures=[glm_dsa_attn.GLM_MOE_DSA_ARCHS[0]])
    other = _cfg(architectures=["DeepseekV32ForCausalLM"])
    assert glm_dsa_attn.is_glm_moe_dsa_config(glm) is True
    assert glm_dsa_attn.is_glm_moe_dsa_config(other) is False

    # Unset: GLM DSA defaults to bf16, non-target inherits original fp8 default.
    assert indexer_kv_dtype_for_config(glm) == "bf16"
    assert layout._mooncake_indexer_kv_dtype(glm) == "bf16"
    assert indexer_kv_dtype_for_config(other) == "fp8"
    assert layout._mooncake_indexer_kv_dtype(other) == "fp8"

    # Explicit overrides: bf16 / fp8 apply consistently across runtime and Mooncake.
    for explicit in ("bf16", "fp8"):
        monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", explicit)
        assert glm_dsa_attn.resolve_glm_moe_dsa_indexer_kv_dtype() == explicit
        assert indexer_kv_dtype_for_config(glm) == explicit
        assert layout._mooncake_indexer_kv_dtype(glm) == explicit
        assert indexer_kv_dtype_for_config(other) == explicit
