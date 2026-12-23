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


@pytest.mark.parametrize("decode_tokens", [0, 3])
def test_prefill_maps_only_prefill_rows_and_writes_output(
    reuse, monkeypatch, decode_tokens
):
    layer, _, _ = reuse
    n = 257
    total = n + decode_tokens
    layer.compress_ratio = 2
    layer.topk_indices_buffer = torch.arange(total, dtype=torch.int32)[:, None]
    req = torch.arange(total, dtype=torch.int32)
    valid = req % 2 == 0
    table = torch.zeros(1, 16, dtype=torch.int32)
    pos = torch.arange(n)
    q = torch.empty(n, 64, 512, device="meta", dtype=torch.bfloat16)
    output = torch.empty_like(q)
    extra = torch.empty(1, 64, 512, device="meta")
    swa = SimpleNamespace(
        num_decode_tokens=decode_tokens,
        num_prefill_tokens=n,
        prefill_swa_indices=torch.empty(n, 1, 128, dtype=torch.int32),
        prefill_swa_lens=torch.full((n,), 128, dtype=torch.int32),
        token_to_req_indices=req,
        is_valid_token=valid,
    )
    md = SimpleNamespace(block_table=table, block_size=128)
    physical = torch.ones(n, 512, dtype=torch.int32)
    lengths = torch.full((n,), 512, dtype=torch.int32)

    def map_ids(ids, requests, blocks, block_size, mask, positions):
        assert torch.equal(ids, layer.topk_indices_buffer[decode_tokens:])
        assert torch.equal(requests, req[decode_tokens:])
        assert torch.equal(mask, valid[decode_tokens:])
        assert blocks is table and block_size == 64 and positions is pos
        return physical, lengths

    calls = []
    monkeypatch.setattr(layer, "_global_indices", map_ids)
    monkeypatch.setattr(layer, "_mla_inv_rope_kwargs", lambda positions: {})
    monkeypatch.setattr(
        layer, "_sparse_mla", lambda *args, **kw: calls.append((args, kw))
    )
    assert layer._forward_prefill_as_decode(q, pos, extra, output, md, swa) is None
    ((args, kwargs),) = calls
    assert args[3] is extra and args[4] is physical and args[5] is lengths
    assert args[6] is output and kwargs["prefill"]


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
        torch.zeros(2, 1, 128, dtype=torch.int32),
        torch.ones(2, dtype=torch.int32),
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
    # Effective switch is FUSED_Q_QUANT (ORs the legacy PREFILL OS env).
    assert ilu_envs.VLLM_ILU_V41_FUSED_Q_QUANT is expected


@pytest.mark.parametrize("native,expected_stride", [(True, 128), (False, 256)])
def test_swa_row_stride_follows_attention_backend(
    reuse, monkeypatch, native, expected_stride
):
    layer, q, _ = reuse
    q = q[:4]
    window = torch.arange(4 * 128, dtype=torch.int32).view(4, 1, 128)
    layer._window_idx = torch.empty(4, 256, dtype=torch.int32)
    monkeypatch.delattr(layer, "_tile_window")

    def check_indices(*args, **kwargs):
        indices = args[3]
        assert indices.stride(0) == expected_stride
        torch.testing.assert_close(indices, window[:, 0])
        storage = window if native else layer._window_idx
        assert indices.data_ptr() == storage.data_ptr()

    backend = "fmhadsa" if native else "sparse_mla_fp8_pt"
    monkeypatch.setattr(attention.ixfops, backend, check_indices)
    layer._sparse_fp8_pt_mla(
        q, window, None, None, None, None, None, use_fmhadsa=native
    )


@pytest.mark.parametrize(
    "cache_only,decode_tokens,has_kv_writer,calls_expected",
    [
        (True, 0, True, ["kv", "index_cache", "handoff"]),
        (True, 1, True, ["q", "qkv", "index_query", "handoff"]),
        (True, 0, False, ["q", "qkv", "index_query", "handoff"]),
        (False, 0, True, ["q", "qkv", "index_query", "handoff", "attention"]),
    ],
)
def test_prefill_terminal_layer_handoff(
    monkeypatch, cache_only, decode_tokens, has_kv_writer, calls_expected
):
    calls = []
    meta = SimpleNamespace(
        num_decode_tokens=decode_tokens,
        num_prefill_tokens=4,
        slot_mapping=torch.arange(4),
    )
    monkeypatch.setattr(
        attention,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"swa": meta}),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(attention, "has_kv_transfer_group", lambda: True)
    group = SimpleNamespace(save_kv_layer=lambda *a: calls.append("handoff"))
    monkeypatch.setattr(attention, "get_kv_transfer_group", lambda: group)
    if has_kv_writer:
        monkeypatch.setattr(
            attention.ixfops,
            "kv_rope_fp8_pt_insert",
            lambda *a, **kw: calls.append("kv"),
            raising=False,
        )
    else:
        monkeypatch.delattr(attention.ixfops, "kv_rope_fp8_pt_insert", raising=False)

    def prepare_index(*args, cache_only=False):
        calls.append("index_cache" if cache_only else "index_query")
        return None, None, None

    q = torch.empty(4, 1, 512)
    layer = SimpleNamespace(
        swa_cache_layer=SimpleNamespace(prefix="swa", kv_cache=None),
        compressor=None,
        indexer=prepare_index,
        indexer_rotary_emb=None,
        cos_sin=None,
        kv_cache=None,
        kv_cache_dtype="fp8_e4m3",
        kv_scale=1.0,
        prefix="layer",
        _padded_insert_slots=lambda slots, count: slots,
        _wq_b_proj=lambda *a: (calls.append("q"), q)[1],
        _fused_qnorm_rope_kv_insert=lambda *a: calls.append("qkv"),
        _sparse_indexer_and_attn=lambda *a: calls.append("attention"),
    )
    terminal_swa = (
        attention.IluDeepseekV41Attention._terminal_prefill_metadata(layer)
        if cache_only
        else None
    )
    attention.IluDeepseekV41Attention._prepare_and_attn(
        layer,
        None,
        None,
        q[:, 0],
        None,
        None,
        torch.arange(4),
        q,
        cache_only=cache_only,
        terminal_swa=terminal_swa,
    )
    assert calls == calls_expected


@pytest.mark.parametrize("short", [True, False])
@pytest.mark.parametrize("owns_k", [True, False])
def test_terminal_indexer_preserves_keys_and_short_topk(monkeypatch, short, owns_k):
    calls = []
    meta = SimpleNamespace(
        max_seq_len=32 if short else 16384, num_decode_tokens=0, num_prefill_tokens=3
    )
    monkeypatch.setattr(
        attention,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"idx": meta}),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        attention.ixfops, "fill_short_context_topk", lambda *args: calls.append("topk")
    )
    indexer = SimpleNamespace(
        k_cache=SimpleNamespace(prefix="idx"),
        compress_ratio=4,
        topk_tokens=512,
        owns_k=owns_k,
        _produce_k=lambda *args: calls.append("key"),
        topk_indices_buffer=torch.empty(4, 512),
        topk_lens_buffer=torch.empty(4),
    )
    result = attention.IluDeepseekV41Indexer.forward(
        indexer, None, None, None, torch.arange(3), None, cache_only=True
    )
    assert result == (None, None, None)
    assert calls == (["key"] if owns_k else []) + (["topk"] if short else [])


@pytest.mark.parametrize("need_weights", [True, False])
def test_index_weights_only_run_if_consumed(need_weights):
    seen = []
    inputs = torch.ones(3, 2)

    def weights(x):
        seen.append(x)
        return x, None

    layer = SimpleNamespace(
        compressor=None,
        indexer=SimpleNamespace(weights_proj=weights),
        fused_wqa_wkv=lambda x: (x, None),
    )
    raw, score, index_weights = (
        attention.IluDeepseekV41Attention._run_parallel_input_projections(
            layer, inputs, need_index_weights=need_weights
        )
    )
    assert raw is inputs and score is None
    assert len(seen) == int(need_weights)
    assert index_weights is (inputs if need_weights else None)
