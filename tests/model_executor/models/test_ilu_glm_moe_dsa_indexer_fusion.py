# SPDX-License-Identifier: Apache-2.0
"""Exercise GLM indexer preparation through the real plugin call chain."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from vllm.config import CUDAGraphMode
from vllm.v1.worker.workspace import WorkspaceManager

from vllm_iluvatar.model_executor.layers import indexer_workspace as ws
from vllm_iluvatar.model_executor.layers import sparse_attn_indexer as sparse
from vllm_iluvatar.models.glm_moe_dsa import attention as attn
from vllm_iluvatar.v1.attention.backends.mla import ilu_indexer as backend


def rotate(x, positions, trig):
    angles = trig[positions].float()
    c, s = angles[:, :32], angles[:, 32:]
    if x.ndim == 3:
        c, s = c[:, None], s[:, None]
    even, odd = x[..., 0:64:2].float(), x[..., 1:64:2].float()
    a, b = even * c - odd * s, even * s + odd * c
    x[..., 0:64:2] = a.to(x.dtype)
    x[..., 1:64:2] = b.to(x.dtype)


def cache_insert(k, cache, slots):
    valid = slots >= 0
    cache[slots[valid] // cache.shape[1], slots[valid] % cache.shape[1]] = k[valid]


def reference_ops(monkeypatch):
    def q_op(q, weights, positions, trig, softmax_scale, head_scale):
        rotate(q, positions, trig)
        return (weights * softmax_scale) * head_scale

    def k_op(k, weight, bias, positions, trig, cache, slots, eps):
        assert weight.dtype == bias.dtype == torch.float32
        norm = F.layer_norm(k.float(), (128,), weight, bias, eps).to(k.dtype)
        rotate(norm, positions, trig)
        cache_insert(norm, cache, slots)

    for name, func in [
        ("glm_dsa_indexer_q_rope_weights", q_op),
        ("glm_dsa_indexer_k_norm_rope_cache", k_op),
    ]:
        monkeypatch.setattr(attn.ixf_ops, name, func, raising=False)
    monkeypatch.setattr(
        torch.ops,
        "_ixformer_C",
        SimpleNamespace(
            glm_dsa_indexer_q_rope_weights=q_op, glm_dsa_indexer_k_norm_rope_cache=k_op
        ),
    )


def make_indexer(
    monkeypatch, *, tokens=8, enabled=True, device="cpu", pcp_size=1, fp8=False
):
    monkeypatch.setattr(
        attn, "glm_moe_dsa_indexer_kv_dtype", lambda: "fp8" if fp8 else "bf16"
    )
    monkeypatch.setattr(attn.envs, "VLLM_ILU_GLM_DSA_INDEXER_PREPARE_FUSION", enabled)
    generator = torch.Generator().manual_seed(81)
    q = torch.randn(tokens, 32 * 128, generator=generator).bfloat16()
    kw = torch.randn(tokens, 160, generator=generator).bfloat16()

    class Projection(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.register_buffer("value", value)
            # Match the real parallel-linear interface without entering the
            # unrelated small-batch BF16 GEMM fast path in this fusion test.
            self.register_buffer(
                "weight", torch.empty(0, dtype=torch.float32, device=value.device)
            )

        def forward(self, x):
            return self.value.clone(), None

    monkeypatch.setattr(attn, "ReplicatedLinear", lambda *a, **k: Projection(q))
    monkeypatch.setattr(
        attn, "MergedColumnParallelLinear", lambda *a, **k: Projection(kw)
    )
    monkeypatch.setattr(backend, "get_max_prefill_buffer_size", lambda _: 64)
    config = SimpleNamespace(
        index_topk=4, index_n_heads=32, index_head_dim=128, qk_rope_head_dim=64
    )
    vc = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=tokens),
        compilation_config=SimpleNamespace(static_forward_context={}),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size, decode_context_parallel_size=1
        ),
    )
    monkeypatch.setattr(attn, "get_current_vllm_config", lambda: vc)
    layer = attn.IluGlmMoeDsaIndexer(
        vc,
        config,
        6144,
        2048,
        None,
        SimpleNamespace(block_size=64 if fp8 else 4),
        torch.full((tokens, 4), -7, dtype=torch.int32, device=device),
        prefix="model.layers.0.self_attn.indexer",
    ).to(device)
    cache_shape = (4, 64, 132) if fp8 else (16, 4, 128)
    layer.k_cache.kv_cache = torch.full(
        cache_shape, 17, dtype=layer.k_cache.dtype, device=device
    )
    if device == "cpu":

        def forward(h, q, k, w, skip_k_cache_insert=False):
            return sparse.ilu_sparse_attn_indexer(
                h,
                layer.k_cache.prefix,
                layer.k_cache.kv_cache,
                q,
                k,
                w,
                4,
                128,
                64,
                64,
                layer.topk_indices_buffer,
                skip_k_cache_insert=skip_k_cache_insert,
            )

        layer.indexer_op._forward_method = forward
    else:
        layer.indexer_op._forward_method = layer.indexer_op.forward_cuda
    return layer


class Rotary(torch.nn.Module):
    is_neox_style = False

    def __init__(self, device):
        super().__init__()
        angles = torch.arange(64 * 32).reshape(64, 32).float() / 100
        self.trig = torch.cat((angles.cos(), angles.sin()), -1).bfloat16().to(device)

    def _match_cos_sin_cache_dtype(self, q):
        return self.trig

    def forward(self, positions, q, k):
        rotate(q, positions, self.trig)
        rotate(k, positions, self.trig)
        return q, k


def install_metadata(monkeypatch, layer, slots, mode):
    # The real cache in no_compile_layers enables prefill workspace reuse.
    manager = WorkspaceManager(layer.k_cache.kv_cache.device)
    monkeypatch.setattr(ws, "current_workspace_manager", lambda: manager)
    n = slots.numel()
    num_decode = n if mode == "decode" else n // 2 if mode == "mixed" else 0
    chunk = SimpleNamespace(
        token_start=num_decode,
        token_end=n,
        max_context_len=16,
        max_q_len=1,
        max_kv_len=16,
        valid_lens=None,
        cu_seqlens_q=None,
        cu_seq_lens=None,
        block_table=None,
        cu_seqlen_ks=None,
        cu_seqlen_ke=None,
    )
    # The real dataclass, not a stand-in: it carries behaviour (score-query
    # packing) that the indexer calls, and a stand-in would go stale silently
    # the next time that behaviour grows.
    decode = backend.IluDeepSeekV32IndexerDecodeMetadata(
        block_table=None,
        seq_lens=None,
        decode_lens=None,
        requires_padding=False,
        cu_seqlen_ks=None,
        cu_seqlen_ke=None,
        valid_lens=None,
        cu_seqlens_kv=None,
        cu_seqlens_q=None,
        max_context_len=16,
        max_q_len=1,
        max_kv_len=16,
    )
    meta = backend.IluDeepseekV32IndexerMetadata(
        seq_lens=None,
        num_reqs=1,
        max_query_len=1,
        max_seq_len=16,
        num_actual_tokens=n,
        query_start_loc=None,
        slot_mapping=slots,
        head_dim=128,
        num_decodes=int(num_decode > 0),
        num_decode_tokens=num_decode,
        num_prefills=int(num_decode < n),
        num_prefill_tokens=n - num_decode,
        decode=decode,
        prefill=SimpleNamespace(chunks=[chunk]),
    )
    # Eager, so score-query packing stays off: a packed launch is only valid
    # under a uniform graph key, which this suite never captures.
    context = SimpleNamespace(
        attn_metadata={layer.k_cache.prefix: meta},
        no_compile_layers={layer.k_cache.prefix: layer.k_cache},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        batch_descriptor=None,
    )
    for module in (attn, sparse, backend):
        monkeypatch.setattr(module, "get_forward_context", lambda: context)
    return context


@pytest.mark.parametrize("mode", ["decode", "prefill", "mixed"])
@pytest.mark.parametrize("short_slots", [False, True])
def test_cpu_wiring_matches_split_and_never_reinserts_raw_k(
    monkeypatch, default_vllm_config, mode, short_slots
):
    reference_ops(monkeypatch)
    _compare_paths(monkeypatch, mode, short_slots, "cpu", graph=False)


@torch.inference_mode()
def _compare_paths(monkeypatch, mode, short_slots, device, graph):
    tokens = 8
    layer = make_indexer(monkeypatch, tokens=tokens, device=device)
    slots = torch.tensor([3, 7, -1, 10, 15, 17, -1, 25], device=device)
    if short_slots:
        slots = slots[:6]
    install_metadata(monkeypatch, layer, slots, mode)
    rotary = Rotary(device)
    positions = torch.arange(tokens, device=device)
    hidden = torch.zeros(tokens, 6144, dtype=torch.bfloat16, device=device)
    records = []

    def logits(q, cuq, cuk, cache, table, weights, **kwargs):
        records.append((q.clone(), weights.clone(), cache.clone()))
        return torch.zeros(q.shape[0], 16, device=device)

    monkeypatch.setattr(sparse.ixfops, "dsa_indexer_mqa_logits_with_kvcache", logits)
    monkeypatch.setattr(
        sparse.ixfops,
        "dsa_update_topk_indices",
        lambda logits, ks, ke, topk, out: out.fill_(3),
    )
    insert = Mock(side_effect=cache_insert)
    monkeypatch.setattr(sparse.ops, "indexer_k_cache", insert)
    layer.use_prepare_fusion = False
    expected = layer(hidden, hidden, positions, rotary).clone()
    expected_records = list(records)
    assert insert.call_count == 1
    insert.side_effect = AssertionError("old cache insert overwrites fused K")
    records.clear()
    layer.k_cache.kv_cache.fill_(17)
    layer.use_prepare_fusion = True
    actual = layer(hidden, hidden, positions, rotary)
    assert torch.equal(actual, expected)

    def check_records():
        assert len(records) == len(expected_records)
        for actual, expected in zip(records, expected_records):
            for i, (a, b) in enumerate(zip(actual, expected)):
                if i < 2:
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                else:
                    torch.testing.assert_close(a, b, rtol=0.01, atol=0.01)

    check_records()
    if graph:
        records.clear()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            layer(hidden, hidden, positions, rotary)
        # Inputs are cloned by the projection stubs on every replay, so the
        # in-place Q rotation must not compound across decode steps.
        for _ in range(2):
            layer.k_cache.kv_cache.fill_(17)
            g.replay()
            check_records()


@pytest.mark.parametrize("mode", ["decode", "prefill", "mixed"])
@pytest.mark.parametrize("short_slots", [False, True])
def test_native_indexer_prepare_and_graph(
    monkeypatch, default_vllm_config, cuda_device, mode, short_slots
):
    _compare_paths(monkeypatch, mode, short_slots, cuda_device, graph=True)


@torch.inference_mode()
def test_dummy_run_does_not_call_fused_cache_ops(monkeypatch, default_vllm_config):
    reference_ops(monkeypatch)
    layer = make_indexer(monkeypatch)
    context = SimpleNamespace(attn_metadata=None)
    monkeypatch.setattr(attn, "get_forward_context", lambda: context)
    monkeypatch.setattr(sparse, "get_forward_context", lambda: context)
    for name in ["glm_dsa_indexer_q_rope_weights", "glm_dsa_indexer_k_norm_rope_cache"]:
        monkeypatch.setattr(attn.ixf_ops, name, Mock(side_effect=AssertionError(name)))
    h = torch.zeros(8, 6144, dtype=torch.bfloat16)
    out = layer(h, h, torch.arange(8), Rotary("cpu"))
    assert torch.equal(out, torch.full_like(out, -7))


def test_opt_in_fails_early_when_new_native_ops_are_missing(
    monkeypatch, default_vllm_config
):
    monkeypatch.setattr(torch.ops, "_ixformer_C", SimpleNamespace())
    with pytest.raises(RuntimeError, match="requires ixformer"):
        make_indexer(monkeypatch)
    assert not make_indexer(monkeypatch, enabled=False).use_prepare_fusion


def test_meta_registered_fused_path(monkeypatch, default_vllm_config):
    """Check native schemas and the custom-op fake path without a GPU launch."""
    from ixformer.core import config

    layer = make_indexer(monkeypatch, device="meta")
    slots = torch.empty(8, dtype=torch.int64, device="meta")
    install_metadata(monkeypatch, layer, slots, "mixed")
    with config.enable_torch_ops(True):
        out = layer(
            torch.empty(8, 6144, dtype=torch.bfloat16, device="meta"),
            torch.empty(8, 2048, dtype=torch.bfloat16, device="meta"),
            torch.empty(8, dtype=torch.int64, device="meta"),
            Rotary("meta"),
        )
    assert out.device.type == "meta"
    assert out.shape == (8, 4)


@torch.inference_mode()
def test_pcp_uses_split_preparation_without_local_fusion_ops(
    monkeypatch, default_vllm_config
):
    monkeypatch.setattr(torch.ops, "_ixformer_C", SimpleNamespace())
    layer = make_indexer(monkeypatch, pcp_size=2)
    assert not layer.use_prepare_fusion
    q = torch.zeros(8, 32, 128, dtype=torch.bfloat16)
    layer.indexer_op._forward_method = Mock(return_value=q)
    hidden = torch.zeros(8, 6144, dtype=torch.bfloat16)
    layer(hidden, hidden, torch.arange(8), Rotary("cpu"))
    args, kwargs = layer.indexer_op._forward_method.call_args
    assert not kwargs.get("skip_k_cache_insert", False)
    # K must have passed through normalization/RoPE before PCP gathers it.
    raw_k = layer.wk_weights_proj.value[:, :128]
    expected_k = layer.k_norm(raw_k)
    rotate(expected_k, torch.arange(8), Rotary("cpu").trig)
    torch.testing.assert_close(args[2], expected_k)


def test_grouped_fp8_requires_native_insert(monkeypatch, default_vllm_config):
    monkeypatch.setattr(attn, "is_ivcore30", lambda: True)
    monkeypatch.setattr(attn.ixf_ops, "hy4_indexer_k_fp8_insert", None)
    with pytest.raises(RuntimeError, match="hy4_indexer_k_fp8_insert"):
        make_indexer(monkeypatch, fp8=True)


def test_grouped_fp8_page_binding(monkeypatch, default_vllm_config):
    monkeypatch.setattr(attn, "is_ivcore30", lambda: True)
    cache = make_indexer(monkeypatch, fp8=True).k_cache
    pages = torch.empty((4, 1, 64, 132), dtype=torch.uint8)
    cache.bind_kv_cache(pages[::2])
    assert cache.kv_cache.shape == (2, 64, 132)
    assert cache.kv_cache.stride(0) == 2 * 64 * 132
    valid = cache.kv_cache
    for invalid in (
        pages.float(),
        pages[:, :, :, :-1],
        pages[:, :, ::2, :],
        pages.expand(4, 2, 64, 132),
        pages[:1].expand_as(pages),
    ):
        with pytest.raises(ValueError, match="page layout"):
            cache.bind_kv_cache(invalid)
        assert cache.kv_cache is valid


def test_grouped_fp8_page_alignment(monkeypatch, default_vllm_config):
    monkeypatch.setattr(attn, "is_ivcore30", lambda: True)
    cache = make_indexer(monkeypatch, fp8=True).k_cache
    page_bytes = 64 * 132
    raw = torch.empty(2 * page_bytes + 8, dtype=torch.uint8)
    valid = raw.as_strided((2, 64, 132), (page_bytes + 4, 132, 1), 4)
    cache.bind_kv_cache(valid)
    assert cache.kv_cache is valid

    # An externally allocated unaligned buffer can have storage_offset() == 0.
    external = torch.frombuffer(
        bytearray(2 * page_bytes + 1), dtype=torch.uint8, offset=1
    )
    for invalid in (
        raw[1 : 1 + 2 * page_bytes].view(2, 1, 64, 132),
        raw.as_strided((2, 64, 132), (page_bytes + 1, 132, 1)),
        external.view(2, 64, 132),
    ):
        with pytest.raises(ValueError, match="page layout"):
            cache.bind_kv_cache(invalid)
        assert cache.kv_cache is valid


@pytest.mark.parametrize("heads", [32, 64])
def test_grouped_fp8_insert_and_empty_context(monkeypatch, default_vllm_config, heads):
    monkeypatch.setattr(attn, "is_ivcore30", lambda: True)
    layer = make_indexer(monkeypatch, fp8=True)
    slots = torch.tensor([0, 1, 63, 64, 127, 128, -1, -1])
    context = install_metadata(monkeypatch, layer, slots, "prefill")
    meta = context.attn_metadata[layer.k_cache.prefix]
    chunk = meta.prefill.chunks[0]
    chunk.token_start, chunk.token_end, chunk.max_context_len = 1, 7, 0
    insert = Mock()
    monkeypatch.setattr(sparse.ixfops, "hy4_indexer_k_fp8_insert", insert)
    monkeypatch.setattr(sparse.ops, "indexer_k_cache", Mock(side_effect=AssertionError))
    q = torch.empty((8, heads, 128), dtype=torch.float8_e4m3fn)
    k = torch.empty((8, 160), dtype=torch.bfloat16)[:, :128]

    def run(query, keys):
        return layer.indexer_op._forward_method(
            torch.empty(8, 1), query, keys, torch.empty(8, heads)
        )

    out = run(q, k)
    assert torch.all(out[1:7] == -1)
    assert torch.all(out[[0, 7]] == -7)
    assert insert.call_count == 1
    assert insert.call_args.args[0].is_contiguous()
    assert insert.call_args.args[1] is layer.k_cache.kv_cache
    assert torch.equal(insert.call_args.args[2], slots)
    assert insert.call_args.kwargs["backend"] == "ixformer_native"
    for query, keys in [(q.bfloat16(), k), (q, k.half()), (q, k[:7]), (q, k[:, :64])]:
        with pytest.raises(ValueError, match="grouped FP8 indexer cache insert"):
            run(query, keys)
    meta.slot_mapping = slots.int()
    with pytest.raises(ValueError, match="grouped FP8 indexer cache insert"):
        run(q, k)
    assert insert.call_count == 1


@torch.inference_mode()
def test_fp8_grouped_cache_and_mixed_graph(
    monkeypatch, default_vllm_config, cuda_device
):
    from ixformer.inference.functions.models.deepseek_v41.indexer.fp8.indexer_mqa_topk_fp8 import (
        ref_indexer_mqa_topk_fp8,
    )
    from ixformer.inference.functions.models.hy4.indexer.fp8.fp8_indexer import (
        ref_hy4_indexer_k_fp8_insert,
    )

    if not attn.is_ivcore30():
        pytest.skip("FP8 indexer requires ivcore30")

    device = cuda_device
    layer = make_indexer(monkeypatch, device=device, fp8=True)
    cache = layer.k_cache.kv_cache
    spec = layer.k_cache.get_kv_cache_spec(default_vllm_config)
    assert spec.dtype == torch.uint8
    assert spec.head_size == 132
    assert not layer.use_prepare_fusion
    slots = torch.tensor([78, 79, 80, 81, 218, 219, 220, -1], device=device)
    context = install_metadata(monkeypatch, layer, slots, "mixed")
    meta = context.attn_metadata[layer.k_cache.prefix]
    chunk = meta.prefill.chunks[0]
    int32 = dict(dtype=torch.int32, device=device)
    starts = torch.zeros(4, **int32)
    cu_q = torch.tensor([0, 4], **int32)
    cu_k = torch.tensor([0, 64], **int32)
    decode_lens = torch.tensor([15, 16, 17, 18], **int32)
    prefill_lens = torch.tensor([27, 28, 29, 0], **int32)
    dec_table = torch.tensor([[1]], **int32)
    pre_table = torch.tensor([[3]], **int32)
    meta.decode.cu_seqlens_q, meta.decode.cu_seqlens_kv = cu_q, cu_k
    chunk.cu_seqlens_q, chunk.cu_seq_lens = cu_q, cu_k
    for section, table, lengths in (
        (meta.decode, dec_table, decode_lens),
        (chunk, pre_table, prefill_lens),
    ):
        section.block_table = table
        section.cu_seqlen_ks = starts
        section.cu_seqlen_ke = lengths
        section.valid_lens = lengths
        section.max_context_len = section.max_kv_len = 64
        section.max_q_len = 4

    rotary = Rotary(device)
    positions = torch.arange(8, device=device)
    hidden = torch.zeros((8, 6144), device=device, dtype=torch.bfloat16)
    rng = torch.Generator().manual_seed(2008)
    previous = torch.randn((40, 128), generator=rng).bfloat16().to(device)
    previous_slots = torch.cat(
        (torch.arange(64, 78, device=device), torch.arange(192, 218, device=device))
    )
    ref_hy4_indexer_k_fp8_insert(previous, cache, previous_slots)
    initial = cache.clone()

    expected_cache = attn.ixf_ops.hy4_indexer_k_norm_rope_fp8_insert(
        layer.wk_weights_proj.value[:, :128].contiguous(),
        layer.k_norm.weight.float().contiguous(),
        layer.k_norm.bias.float().contiguous(),
        positions,
        rotary.trig,
        initial.clone(),
        slots,
        float(layer.k_norm.eps),
        backend="torch",
    )
    quantized_q, weighted_scales = attn.ixf_ops.fused_indexer_q_rope_quant(
        layer.wq_b.value.view(8, 32, 128).contiguous(),
        positions,
        rotary.trig,
        layer.wk_weights_proj.value[:, 128:].contiguous(),
        layer.softmax_scale,
        layer.n_head_scale,
        layer.rope_dim,
        backend="torch",
    )
    expected = torch.full_like(layer.topk_indices_buffer, -7)
    for rows, table, lengths in (
        (slice(4), dec_table, decode_lens),
        (slice(4, None), pre_table, prefill_lens),
    ):
        ref_indexer_mqa_topk_fp8(
            quantized_q[rows],
            expected_cache,
            cu_q,
            cu_k,
            table,
            weighted_scales[rows],
            starts,
            lengths,
            4,
            expected[rows],
            4,
            64,
            64,
            lengths,
        )

    eager = layer(hidden, hidden, positions, rotary).clone()
    torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0)
    torch.testing.assert_close(
        eager.sort(dim=-1).values, expected.sort(dim=-1).values, rtol=0, atol=0
    )
    assert (eager[-1] == -1).all()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = layer(hidden, hidden, positions, rotary)
    for _ in range(2):
        cache.copy_(initial)
        layer.topk_indices_buffer.fill_(-7)
        graph.replay()
        torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0)
        torch.testing.assert_close(replayed, eager, rtol=0, atol=0)


@pytest.mark.parametrize(
    "override",
    [
        None,
        "decode",
        "native",
        "logits",
        "owned_logits",
        "previous_extent",
        "candidate_blocks",
        "kv_scales",
        "dcp",
        "no_lengths",
        "other_arch",
        "opt_out",
    ],
)
def test_exterior_elision_requires_private_visible_prefill(monkeypatch, override):
    monkeypatch.setattr(
        sparse, "cuda_arch", "ivcore11" if override == "other_arch" else "ivcore30"
    )
    monkeypatch.setattr(
        sparse.envs, "VLLM_ILU_GLM_DSA_NATIVE_MQA_LOGITS", override == "native"
    )
    seen = Mock(return_value=torch.empty((1, 1)))
    monkeypatch.setattr(sparse, "_mqa_logits_for_candidates", seen)
    monkeypatch.setattr(sparse, "_two_level_filter", Mock())
    monkeypatch.setattr(sparse, "_merge_dcp_topk_global_ilu", Mock())
    monkeypatch.setattr(sparse.ixfops, "dsa_update_topk_indices", Mock())
    index = torch.ones(1, dtype=torch.int32)
    q = torch.ones((1, 32, 128), dtype=torch.bfloat16)
    extra = {
        key: index
        for key in ("logits", "owned_logits", "previous_extent", "kv_scales")
        if override == key
    }
    sparse._indexer_logits_and_topk(
        candidate_blocks=index[:, None] if override == "candidate_blocks" else None,
        candidate_block_size=8,
        candidate_write=False,
        q=q,
        cu_seqlens_q=index,
        cu_seqlens_kv=index,
        kv_cache=q,
        block_table=index,
        weights=q,
        cu_seqlen_ks=index,
        cu_seqlen_ke=index,
        topk_tokens=2048,
        topk_indices_buffer=index,
        max_q_len=1,
        max_kv_len=1,
        max_context_len=1,
        valid_lens=None if override == "no_lengths" else index,
        token_start=0,
        token_end=1,
        is_prefill=override != "decode",
        dcp_world_size=2 if override == "dcp" else 1,
        skip_prefill_invalid_mask=override != "opt_out",
        **extra,
    )
    assert seen.call_args.kwargs.get("mask_invalid", True) is (override is not None)


def test_prefill_invalid_mask_elision_opt_in_scoped_to_glm_dsa(
    monkeypatch, default_vllm_config
):
    """Only IluGlmMoeDsaIndexer opts into skip_prefill_invalid_mask; other caches stay False."""
    layer = make_indexer(monkeypatch, enabled=False, device="cpu")
    assert layer.k_cache.skip_prefill_invalid_mask is True

    # Default IluGlmMoeDsaIndexerCache (and subclasses like GlmLoopIndexerCache)
    # must stay opted out so non-GLM models preserve mask_invalid=True.
    vc = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(attn, "get_current_vllm_config", lambda: vc)
    default_cache = attn.IluGlmMoeDsaIndexerCache(
        128, torch.bfloat16, "default_k", SimpleNamespace(block_size=64)
    )
    assert default_cache.skip_prefill_invalid_mask is False


@pytest.mark.parametrize("arch", ["ivcore11", "ivcore30"])
@pytest.mark.parametrize("enabled", [False, True])
@torch.inference_mode()
def test_prefill_logits_workspace(monkeypatch, default_vllm_config, enabled, arch):
    reference_ops(monkeypatch)
    monkeypatch.setattr(sparse, "cuda_arch", arch)
    monkeypatch.setattr(sparse.envs, "VLLM_ILU_GLM_DSA_NATIVE_MQA_LOGITS", False)
    monkeypatch.setattr(
        sparse.ilu_envs, "VLLM_ILU_SKIP_BF16_INDEXER_EXTERIOR_FILL", False
    )
    layer = make_indexer(monkeypatch)
    slots = torch.arange(8, dtype=torch.int64)
    ctx = install_metadata(monkeypatch, layer, slots, "mixed")
    if not enabled:
        ctx.no_compile_layers = {}
    hidden = torch.zeros(8, 6144, dtype=torch.bfloat16)
    args = hidden, hidden, slots, Rotary("cpu")
    metadata, ctx.attn_metadata = ctx.attn_metadata, None
    layer(*args)
    ws.current_workspace_manager().lock()
    ctx.attn_metadata = metadata
    chunk = metadata[layer.k_cache.prefix].prefill.chunks[0]
    chunk.valid_lens = torch.arange(13, 17, dtype=torch.int32)
    chunk.cu_seqlen_ks = torch.zeros_like(chunk.valid_lens)
    chunk.cu_seqlen_ke = chunk.valid_lens
    score = Mock()
    monkeypatch.setattr(sparse.ixfops, "dsa_indexer_mqa_logits_with_kvcache", score)
    monkeypatch.setattr(sparse.ixfops, "dsa_update_topk_indices", Mock())
    layer(*args)
    prefill, decode = score.call_args_list
    assert prefill.kwargs["packed_queries"]
    expect_mask = not (enabled and arch == "ivcore30")
    assert prefill.kwargs.get("mask_invalid", True) is expect_mask
    assert decode.kwargs.get("mask_invalid", True)
    assert decode.kwargs["logits"] is None
    logits = prefill.kwargs.get("logits")
    if enabled:
        assert logits.shape == (4, 16) and logits.stride() == (32, 1)
        assert logits.data_ptr() == ws.prefill_logits_view(8, 64).data_ptr()
    else:
        assert logits is None


@torch.inference_mode()
def test_bf16_prefill_topk_ignores_dirty_workspace(
    monkeypatch, default_vllm_config, cuda_device
):
    if sparse.cuda_arch != "ivcore30":
        pytest.skip("BF16 prefill mask elision requires ivcore30")
    monkeypatch.setattr(sparse.envs, "VLLM_ILU_GLM_DSA_NATIVE_MQA_LOGITS", False)
    monkeypatch.setattr(
        sparse.ilu_envs, "VLLM_ILU_SKIP_BF16_INDEXER_EXTERIOR_FILL", False
    )
    rows, cols, topk = 256, 4096, 2048
    layer = make_indexer(monkeypatch, tokens=rows, device=cuda_device)
    cache = layer.k_cache
    cache.prefill_logits_elements = rows * cols
    slots = torch.arange(cols - rows, cols, device=cuda_device)
    ctx = install_metadata(monkeypatch, layer, slots, "prefill")
    chunk = ctx.attn_metadata[cache.prefix].prefill.chunks[0]
    chunk.max_context_len = chunk.max_kv_len = cols
    chunk.max_q_len = rows
    chunk.valid_lens = (slots + 1).int()
    chunk.cu_seqlen_ks = torch.zeros_like(chunk.valid_lens)
    chunk.cu_seqlen_ke = chunk.valid_lens
    chunk.cu_seqlens_q = torch.tensor([0, rows], dtype=torch.int32, device=cuda_device)
    chunk.cu_seq_lens = torch.tensor([0, cols], dtype=torch.int32, device=cuda_device)
    chunk.block_table = torch.arange(cols // 64, dtype=torch.int32, device=cuda_device)[
        None
    ]
    generator = torch.Generator(device=cuda_device).manual_seed(81)

    def random_bf16(*shape):
        return torch.randn(
            *shape, dtype=torch.bfloat16, device=cuda_device, generator=generator
        )

    q = random_bf16(rows, 32, 128)
    kv = random_bf16(cols // 64, 64, 128)
    weights = random_bf16(rows, 32)
    indices = torch.empty((rows, topk), dtype=torch.int32, device=cuda_device)
    score = Mock(wraps=sparse.ixfops.dsa_indexer_mqa_logits_with_kvcache)
    monkeypatch.setattr(sparse.ixfops, "dsa_indexer_mqa_logits_with_kvcache", score)

    def run():
        indices.fill_(-1)
        sparse.ilu_sparse_attn_indexer(
            q,
            cache.prefix,
            kv,
            q,
            None,
            weights,
            topk,
            128,
            cols,
            cols,
            indices,
            skip_k_cache_insert=True,
        )

    ws.reserve_prefill_logits(cache.prefill_logits_elements)
    ws.current_workspace_manager().lock()
    scratch = ws.prefill_logits_view(rows, cols)
    cache.skip_prefill_invalid_mask = False
    run()
    assert score.call_args.kwargs.get("mask_invalid", True)
    expected = indices.clone()
    assert ((expected >= 0) & (expected < chunk.valid_lens[:, None])).all()

    scratch.fill_(torch.inf)
    cache.skip_prefill_invalid_mask = True
    run()
    kwargs = score.call_args.kwargs
    assert kwargs["logits"].data_ptr() == scratch.data_ptr()
    assert kwargs["packed_queries"] and not kwargs.get("mask_invalid", True)
    torch.testing.assert_close(indices, expected, rtol=0, atol=0)
