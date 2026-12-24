# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for GLM5Next compressed MLA decode kpool=4 dispatch."""

from __future__ import annotations

import contextlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_iluvatar.models.glm5next import compressed_kv as ckv


def test_decode_kpool4_env_and_signature_probe(monkeypatch):
    import os
    from unittest.mock import patch

    import vllm.envs as community_envs
    from vllm.platforms.interface import Platform

    from vllm_iluvatar import envs as ilu_envs

    monkeypatch.setattr(ckv, "_QMLA_KPOOL_CHECKED_FN", None)
    monkeypatch.setattr(ckv, "_QMLA_KPOOL_SUPPORTED", False)
    monkeypatch.delenv("VLLM_ILU_GLM5_COMPRESSED_DECODE_KPOOL4", raising=False)
    monkeypatch.delenv("VLLM_ILU_GLM5_COMPRESSED_PREFILL_DEQUANT", raising=False)
    assert ckv._decode_kpool4_enabled() is True
    assert ckv._prefill_dequant_enabled() is True
    monkeypatch.setenv("VLLM_ILU_GLM5_COMPRESSED_DECODE_KPOOL4", "0")
    monkeypatch.setenv("VLLM_ILU_GLM5_COMPRESSED_PREFILL_DEQUANT", "0")
    assert ckv._decode_kpool4_enabled() is False
    assert ckv._prefill_dequant_enabled() is False
    monkeypatch.setenv("VLLM_ILU_GLM5_COMPRESSED_DECODE_KPOOL4", "1")
    monkeypatch.setenv("VLLM_ILU_GLM5_COMPRESSED_PREFILL_DEQUANT", "1")
    assert ckv._decode_kpool4_enabled() is True
    assert ckv._prefill_dequant_enabled() is True

    # Ensure new VLLM_ILU_* env vars are registered and pass vLLM strict validation.
    monkeypatch.setattr(
        community_envs,
        "environment_variables",
        dict(community_envs.environment_variables),
    )
    monkeypatch.setattr(ilu_envs, "_applied", False)
    ilu_envs.apply()
    with patch.dict(
        os.environ,
        {
            "VLLM_ILU_COMPRESSED_KV_FORMAT": "i4g32",
            "VLLM_ILU_GLM5_COMPRESSED_PREFILL_DEQUANT": "1",
            "VLLM_ILU_GLM5_COMPRESSED_DECODE_KPOOL4": "1",
        },
        clear=True,
    ):
        Platform.validate_environ(hard_fail=True)

    def legacy_fn(
        q,
        swa,
        si,
        sl,
        cache,
        scales,
        ci,
        cl,
        sm_scale,
        *,
        format,
        output=None,
        workspace=None,
    ):
        return output

    def kpool_fn(
        q,
        swa,
        si,
        sl,
        cache,
        scales,
        ci,
        cl,
        sm_scale,
        *,
        format,
        output=None,
        workspace=None,
        kpool=1,
    ):
        return output

    assert ckv._quantized_sparse_mla_supports_kpool(legacy_fn) is False
    assert ckv._quantized_sparse_mla_supports_kpool(kpool_fn) is True
    # Switching back must invalidate the identity cache cleanly.
    assert ckv._quantized_sparse_mla_supports_kpool(legacy_fn) is False


@pytest.mark.parametrize(
    "env_val,has_kpool_param,rows_per_page,expect_expand,expect_kpool",
    [
        ("1", True, 256, False, 4),
        ("0", True, 256, True, None),
        ("1", False, 256, True, None),
        ("1", True, 250, True, None),
    ],
)
def test_compressed_mla_forward_mqa_decode_kpool4_dispatch(
    monkeypatch,
    env_val,
    has_kpool_param,
    rows_per_page,
    expect_expand,
    expect_kpool,
):
    monkeypatch.setattr(ckv, "_QMLA_KPOOL_CHECKED_FN", None)
    monkeypatch.setattr(ckv, "_QMLA_KPOOL_SUPPORTED", False)
    monkeypatch.setenv("VLLM_ILU_GLM5_COMPRESSED_DECODE_KPOOL4", env_val)
    monkeypatch.setattr(ckv, "_try_active_block_prefill_mqa", lambda *a, **kw: False)

    recorded: dict[str, object] = {}

    def fake_global_pool_indices(
        pool_ids,
        req_id_per_token,
        block_table,
        seq_lens,
        query_start_loc,
        block_size,
        *,
        expand=True,
    ):
        recorded["expand"] = expand
        cols = pool_ids.shape[1] * (4 if expand else 1)
        phys = torch.zeros((pool_ids.shape[0], cols), dtype=torch.int32)
        lens = torch.full(
            (pool_ids.shape[0],), pool_ids.shape[1] * 4, dtype=torch.int32
        )
        return phys, lens

    if has_kpool_param:

        def fake_qmla(
            q,
            swa,
            si,
            sl,
            cache,
            scales,
            ci,
            cl,
            sm_scale,
            *,
            format,
            output=None,
            workspace=None,
            kpool=1,
        ):
            recorded["kpool"] = kpool
            recorded["ci_shape"] = tuple(ci.shape)
            output.fill_(1.5)
            return output
    else:

        def fake_qmla(
            q,
            swa,
            si,
            sl,
            cache,
            scales,
            ci,
            cl,
            sm_scale,
            *,
            format,
            output=None,
            workspace=None,
        ):
            recorded["kpool"] = None
            recorded["ci_shape"] = tuple(ci.shape)
            output.fill_(1.5)
            return output

    fake_qmla_mod = ModuleType(
        "ixformer.inference.functions.models.deepseek_v41.mla_sparse.common.quantized_sparse_mla"
    )
    fake_qmla_mod.quantized_sparse_mla = fake_qmla
    fake_glm5_mod = ModuleType("ixformer.inference.functions.models.glm5next")
    fake_glm5_mod.global_pool_indices = fake_global_pool_indices
    monkeypatch.setitem(sys.modules, fake_qmla_mod.__name__, fake_qmla_mod)
    monkeypatch.setitem(sys.modules, fake_glm5_mod.__name__, fake_glm5_mod)

    num_tokens = 6
    heads = 32
    dim = 512
    fmt = SimpleNamespace(
        name="i4g32",
        rows_per_page=lambda _d: rows_per_page,
        payload_bytes=lambda _d: 256,
        scale_groups=lambda _d: 16,
    )

    class FakeWsPool:
        @contextlib.contextmanager
        def read_scope(self):
            yield torch.empty(1024, dtype=torch.uint8)

    impl = SimpleNamespace(
        num_heads=heads,
        kv_lora_rank=dim,
        softmax_scale=dim**-0.5,
        topk_indices_buffer=torch.zeros((num_tokens, 64), dtype=torch.int32),
        _compressed_mla_scratch={
            "attn_out": torch.zeros((16, heads, dim), dtype=torch.bfloat16),
            "dummy_swa_cache": torch.zeros((0, 64, 1, dim), dtype=torch.bfloat16),
            "dummy_swa_indices": torch.zeros((16, 1, 0), dtype=torch.int32),
            "dummy_swa_lens": torch.zeros((16, 1), dtype=torch.int32),
        },
    )
    layer = SimpleNamespace(
        compressed_kv_format=fmt,
        kv_cache_scales=torch.zeros((2, rows_per_page, 16), dtype=torch.float16),
        compressed_kv_workspace=FakeWsPool(),
    )
    attn_metadata = SimpleNamespace(
        topk_tokens=64,
        req_id_per_token=torch.zeros(num_tokens, dtype=torch.int32),
        block_table=torch.zeros((1, 4), dtype=torch.int32),
        seq_lens=torch.tensor([64], dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
        block_size=4864,
    )
    q = torch.zeros((num_tokens, heads, dim), dtype=torch.bfloat16)
    kv_cache = torch.zeros((2, rows_per_page, 256), dtype=torch.uint8)

    out = ckv._compressed_mla_forward_mqa(impl, q, kv_cache, attn_metadata, layer)
    assert out.shape == (num_tokens, heads, dim)
    assert recorded["expand"] is expect_expand
    if expect_kpool is None:
        assert recorded["kpool"] in (None, 1)
        assert recorded["ci_shape"] == (num_tokens, 1, 64)
    else:
        assert recorded["kpool"] == expect_kpool
        assert recorded["ci_shape"] == (num_tokens, 1, 16)
