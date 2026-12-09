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


def test_for_config_v41_matches_via_canonical_env(ilu_envs_applied, monkeypatch):
    """Old V41 OS key feeds canonical envs attribute; business helper only reads that."""
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_DS4_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.setenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", "int8")
    assert ilu_envs_applied.VLLM_ILU_INDEXER_KV_DTYPE == "int8"
    cfg = _cfg(architectures=["DeepseekV41ForCausalLM"], model_type="deepseek_v41")
    assert indexer_kv_dtype_for_config(cfg) == "int8"
    assert indexer_kv_dtype_for_config(cfg) == indexer_kv_dtype()


def test_indexer_v41_feeds_canonical_is_set_stays_global(ilu_envs_applied, monkeypatch):
    """Merged attr prefers V41; is_set and GLM5Next only see the global OS key."""
    from vllm_iluvatar.models.glm5next.attention import (
        resolve_glm5next_indexer_kv_dtype,
    )

    monkeypatch.setenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", "int8")
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "bf16")
    assert ilu_envs_applied.VLLM_ILU_INDEXER_KV_DTYPE == "int8"
    assert indexer_kv_dtype() == "int8"
    assert ilu_envs_applied.is_set("VLLM_ILU_INDEXER_KV_DTYPE")
    # GLM5Next ignores V41/DS4 synonyms and keeps the explicit global override.
    assert resolve_glm5next_indexer_kv_dtype(None) == "bf16"
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    assert not ilu_envs_applied.is_set("VLLM_ILU_INDEXER_KV_DTYPE")
    assert ilu_envs_applied.VLLM_ILU_INDEXER_KV_DTYPE == "int8"
    assert indexer_kv_dtype() == "int8"
    # Global unset → GLM5Next model default (bf16 without ivcore30+FP8).
    assert resolve_glm5next_indexer_kv_dtype(None) == "bf16"


def test_indexer_unset_attribute_empty_effective_fp8(ilu_envs_applied, monkeypatch):
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_DS4_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_V41_INDEXER_KV_DTYPE", raising=False)
    assert ilu_envs_applied.VLLM_ILU_INDEXER_KV_DTYPE == ""
    assert indexer_kv_dtype() == "fp8"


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
    assert ilu_envs_applied.VLLM_ILU_INDEXER_KV_DTYPE == ""
    # Checkpoint-serialized flag avoids upstream Fp8Config rejecting "online" fp8.
    quant = IluFp8Config(is_checkpoint_fp8_serialized=True)
    assert resolve_glm5next_indexer_kv_dtype(quant) == "fp8"

    glm = _cfg(
        architectures=[GLM5NEXT_ARCHS[0]],
        quant_config=quant,
    )
    assert indexer_kv_dtype_for_config(glm) == "fp8"
