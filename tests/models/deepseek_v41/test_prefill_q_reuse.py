"""Fused Q buffers must follow views of the current batch, never stale pointers."""

from types import SimpleNamespace

import pytest
import torch

import vllm_iluvatar.models.deepseek_v41.attention as attention
from vllm_iluvatar import envs as ilu_envs


@pytest.fixture
def reuse(monkeypatch):
    ilu_envs.apply()
    monkeypatch.setenv("VLLM_ILU_V41_PREFILL_FUSED_Q", "1")
    obj = attention.IluDeepseekV41Attention.__new__(attention.IluDeepseekV41Attention)
    torch.nn.Module.__init__(obj)
    q = torch.zeros(256, 64, 512, dtype=torch.bfloat16)
    obj._q_fp8_pt = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    obj._q_scale_pt = torch.empty(256)
    obj._q_quant_workspace_pt = torch.empty(256)
    obj.swa_cache_layer = SimpleNamespace(
        kv_cache=torch.empty(1, 128, 512, dtype=torch.float8_e4m3fn)
    )
    obj.scale, obj.kv_scale = 512**-0.5, 1.0
    obj.attn_sink = torch.zeros(64)
    obj._tile_window = lambda x: x
    obj._prefill_q_source = (q.data_ptr(), 256, q.stride(0) * q.element_size())
    calls = []

    def quant(query, out, scale, workspace, **kwargs):
        calls.append(("quant", out.data_ptr(), scale.data_ptr()))

    def sparse(out, scale, *args, **kwargs):
        calls.append(("attention", out.data_ptr(), scale.data_ptr()))

    monkeypatch.setattr(attention.ixfops, "quant_mla_q_fp8_pt", quant)
    monkeypatch.setattr(attention.ixfops, "sparse_mla_fp8_pt", sparse)
    return obj, q, calls


@pytest.mark.parametrize("begin,end", [(0, 256), (0, 64), (37, 142), (192, 256)])
def test_current_batch_slices(reuse, begin, end):
    obj, q, calls = reuse
    obj._sparse_fp8_pt_mla(q[begin:end], None, None, None, None, None, None)
    assert calls == [
        (
            "attention",
            obj._q_fp8_pt[begin:end].data_ptr(),
            obj._q_scale_pt[begin:end].data_ptr(),
        )
    ]


@pytest.mark.parametrize("reason", ["unrelated", "stale", "disabled"])
def test_requantizes_when_reuse_is_invalid(reuse, monkeypatch, reason):
    obj, q, calls = reuse
    if reason == "unrelated":
        q = q.clone()
    elif reason == "stale":
        obj._fused_qnorm_rope_kv_insert(q, None, None, None)
        assert obj._prefill_q_source is None
    else:
        obj._prefill_q_source = None
    obj._sparse_fp8_pt_mla(q[:64], None, None, None, None, None, None)
    assert [call[0] for call in calls] == ["quant", "attention"]


@pytest.mark.parametrize(
    ("heads", "with_rope", "enabled", "expected"),
    [
        (8, False, True, "sparse"),
        (8, True, True, "inv_rope"),
        (16, True, True, "fmhadsa"),
        (16, True, False, "inv_rope"),
    ],
)
def test_prefill_fp8_reader_respects_fmhadsa_head_buckets(
    reuse, monkeypatch, heads, with_rope, enabled, expected
):
    obj, _, calls = reuse
    q = torch.zeros(2, heads, 512, dtype=torch.bfloat16)
    obj._q_fp8_pt = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    obj.attn_sink = torch.zeros(heads)
    obj._prefill_q_source = None
    seen = []

    def reader(name):
        def call(query, scale, cache, indices, output, *args, **kwargs):
            assert query.shape == output.shape == (2, heads, 512)
            seen.append(name)

        return call

    obj.kv_cache_dtype = "fp8_e4m3"
    obj.compressed_kv_format = None
    obj._prefill_inv_rope_applied = False
    monkeypatch.setattr(obj, "_uses_prefill_fp8_o_proj", lambda rows: False)
    monkeypatch.setattr(attention, "_v41_prefill_fmhadsa", lambda: enabled)
    monkeypatch.setattr(attention.ixfops, "fmhadsa", reader("fmhadsa"))
    monkeypatch.setattr(attention.ixfops, "sparse_mla_fp8_pt", reader("sparse"))
    monkeypatch.setattr(
        attention.ixfops, "sparse_mla_fp8_pt_inv_rope", reader("inv_rope")
    )
    obj._sparse_mla(
        q,
        None,
        None,
        None,
        None,
        None,
        torch.empty_like(q),
        use_fmhadsa=True,
        prefill=True,
        positions=torch.arange(2) if with_rope else None,
        cos_sin_cache=torch.zeros(2, 64) if with_rope else None,
    )
    assert seen == [expected]
    assert obj._prefill_inv_rope_applied is (expected == "inv_rope")
    assert [call[0] for call in calls] == ["quant"]


def test_decode_insert_folds_q_quant(monkeypatch):
    ilu_envs.apply()
    monkeypatch.setenv("VLLM_ILU_V41_FUSED_Q_QUANT", "1")
    monkeypatch.setenv("VLLM_ILU_V41_PREFILL_FUSED_Q", "0")
    obj = SimpleNamespace()
    q = torch.zeros(1, 16, 512, dtype=torch.bfloat16)
    kv = torch.zeros(1, 512, dtype=torch.bfloat16)
    obj.kv_cache_dtype = "fp8_e4m3"
    obj.cos_sin = torch.zeros(8, 64)
    obj.kv_scale = 1.0
    obj._q_fp8_pt = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    obj._q_scale_pt = torch.empty(1)
    obj.swa_cache_layer = SimpleNamespace(
        prefix="swa", kv_cache=torch.empty(1, 8, 512, dtype=torch.float8_e4m3fn)
    )
    obj._padded_insert_slots = lambda slots, n: slots[:n]
    seen = {}

    def insert(*args, **kwargs):
        seen["q_fp8"] = kwargs.get("q_fp8")
        seen["q_scale"] = kwargs.get("q_scale")

    monkeypatch.setattr(attention.ixfops, "qkv_rope_fp8_pt_insert", insert)
    meta = {
        "swa": SimpleNamespace(slot_mapping=torch.zeros(1, dtype=torch.int64)),
    }
    attention.IluDeepseekV41Attention._fused_qnorm_rope_kv_insert(
        obj, q, kv, torch.zeros(1, dtype=torch.int64), meta
    )
    assert seen["q_fp8"] is not None and seen["q_fp8"].shape[0] == 1
    assert seen["q_scale"] is not None and seen["q_scale"].shape[0] == 1
    assert obj._prefill_q_source is not None
    assert obj._prefill_q_source[1] == 1


@pytest.mark.parametrize(
    ("canonical", "legacy", "expected"),
    [(None, None, True), ("0", None, False), ("0", "1", True)],
)
def test_q_quant_has_one_effective_switch(monkeypatch, canonical, legacy, expected):
    for name in (
        "VLLM_ILU_V41_FUSED_Q_QUANT",
        "VLLM_V41_FUSED_Q_QUANT",
        "VLLM_ILU_V41_PREFILL_FUSED_Q",
        "VLLM_V41_PREFILL_FUSED_Q",
    ):
        monkeypatch.delenv(name, raising=False)
    if canonical is not None:
        monkeypatch.setenv("VLLM_ILU_V41_FUSED_Q_QUANT", canonical)
    if legacy is not None:
        monkeypatch.setenv("VLLM_V41_PREFILL_FUSED_Q", legacy)
    assert ilu_envs.VLLM_ILU_V41_FUSED_Q_QUANT is expected
    assert ilu_envs.VLLM_ILU_V41_PREFILL_FUSED_Q is expected
    assert ilu_envs.VLLM_V41_PREFILL_FUSED_Q is expected
