# SPDX-License-Identifier: Apache-2.0
import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import requires_cuda
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.attention.cross_attention import (
    create_cross_attention_backend,
)
from vllm.model_executor.layers.attention.encoder_only_attention import (
    create_encoder_only_attention_backend,
)
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionType,
    CommonAttentionMetadata,
)
from vllm.v1.kv_cache_interface import (
    CrossAttentionSpec,
    FullAttentionSpec,
    UniformTypeKVCacheSpecs,
)

import vllm_iluvatar.v1.attention.backends.ilu_flash_attn as ilu_flash_attn


def test_non_causal_attention_uses_varlen_path(monkeypatch):
    metadata = SimpleNamespace(
        causal=False,
        num_reqs=4,
        num_actual_tokens=64,
    )
    monkeypatch.setattr(
        ilu_flash_attn,
        "split_decodes_and_prefills",
        lambda *args, **kwargs: pytest.fail("causal decode split was called"),
    )

    split = ilu_flash_attn._split_attention_batch(
        metadata,
        decode_threshold=31,
        require_uniform=True,
        route_non_causal=True,
    )

    assert split == (0, 4, 0, 64)


@pytest.mark.parametrize(
    ("causal", "route_non_causal"),
    [
        (True, True),
        (True, False),
        (False, False),  # e.g. cached cross attention
        (torch.tensor([True, False]), True),
    ],
)
def test_other_attention_keeps_decode_split(monkeypatch, causal, route_non_causal):
    metadata = SimpleNamespace(
        causal=causal,
        num_reqs=4,
        num_actual_tokens=64,
    )
    expected = (4, 0, 64, 0)

    def split(
        common_attn_metadata,
        decode_threshold,
        require_uniform,
        treat_short_extends_as_decodes=True,
    ):
        assert common_attn_metadata is metadata
        assert decode_threshold == 31
        assert require_uniform
        assert treat_short_extends_as_decodes
        return expected

    monkeypatch.setattr(ilu_flash_attn, "split_decodes_and_prefills", split)

    assert (
        ilu_flash_attn._split_attention_batch(
            metadata,
            decode_threshold=31,
            require_uniform=True,
            route_non_causal=route_non_causal,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("window", "causal", "expected"),
    [
        ((2047, 0), False, (2047, 2047)),
        ((2047, 0), True, (2047, 0)),
        ((-1, -1), False, (-1, -1)),
        ((15, 15), False, (15, 15)),
        (None, False, None),
    ],
)
def test_maybe_symmetrize_window(window, causal, expected):
    assert ilu_flash_attn._maybe_symmetrize_window(window, causal) == expected


def test_gather_paged_kv_skips_non_causal():
    dummy = torch.zeros(1, dtype=torch.int32)
    assert (
        ilu_flash_attn._maybe_gather_paged_kv_for_prefill(
            q=dummy,
            key_cache=dummy,
            value_cache=dummy,
            cu_seqlens_q=dummy,
            cu_seqlens_k=dummy,
            max_seqlen_q=4096,
            max_seqlen_k=8192,
            causal=False,
            alibi_slopes=None,
            sinks=None,
            window_size=(-1, -1),
            block_table=dummy.unsqueeze(0),
            softcap=0.0,
        )
        is None
    )


@pytest.mark.parametrize(
    (
        "head_size",
        "gqa",
        "max_query_len",
        "alibi",
        "softcap",
        "sinks",
        "uniform",
        "expected",
    ),
    [
        (128, 6, 1, None, 0.0, None, True, False),
        (128, 6, 1, None, 0.0, None, False, False),
        (256, 6, 8, None, 0.0, None, True, False),
        (256, 6, 4, None, 0.0, None, False, True),
        (256, 6, 9, None, 0.0, None, True, True),
        (256, 6, 16, None, 0.0, None, True, True),
        (512, 6, 1, None, 0.0, None, True, True),
        (128, 2, 2, None, 0.0, None, True, True),
        (128, 2, 3, None, 0.0, None, True, False),
        (128, 6, 4, None, 0.0, torch.ones(6), True, True),
        (128, 6, 1, None, 0.0, torch.ones(6), True, False),
        # ALiBi and logit softcap stay on paged_attention_mtp, which rejects them.
        (128, 6, 4, torch.ones(6), 0.0, None, True, False),
        (128, 6, 4, torch.ones(6), 0.0, None, False, False),
        (128, 6, 4, None, 50.0, None, True, False),
        (128, 6, 4, None, 50.0, None, False, False),
        (128, 6, 16, torch.ones(6), 0.0, None, True, False),
        (128, 6, 16, None, 50.0, torch.ones(6), True, False),
        (128, 2, 1, torch.ones(2), 50.0, None, True, False),
    ],
)
def test_needs_varlen_decode(
    head_size, gqa, max_query_len, alibi, softcap, sinks, uniform, expected
):
    assert (
        ilu_flash_attn._needs_varlen_decode(
            head_size=head_size,
            num_queries_per_kv=gqa,
            max_query_len=max_query_len,
            alibi_slopes=alibi,
            logits_soft_cap=softcap,
            sinks=sinks,
            uniform_query_len=uniform,
        )
        is expected
    )


def _make_cpu_attn_impl(monkeypatch, impl_cls, attn_type):
    fake_vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(num_key_value_heads=2)),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            dcp_comm_backend="ag_rs",
        ),
    )
    monkeypatch.setattr(
        ilu_flash_attn, "get_current_vllm_config_or_none", lambda: fake_vllm_config
    )
    impl = impl_cls(
        num_heads=8,
        head_size=64,
        scale=0.125,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        attn_type=attn_type,
    )
    impl.dcp_world_size = 1
    return impl


@pytest.mark.parametrize("method", [None, "mtp", "dflash"])
@pytest.mark.parametrize("q_len", [1, 12])
def test_cached_cross_attention_accepts_missing_kv(monkeypatch, method, q_len):
    backend = create_cross_attention_backend(ilu_flash_attn.IluFlashAttentionBackend)
    spec = CrossAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: 8,
            get_num_kv_heads=lambda _: 2,
            get_head_size=lambda: 64,
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, cp_kv_cache_interleave_size=1
        ),
        cache_config=SimpleNamespace(),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            max_cudagraph_capture_size=128,
        ),
        attention_config=SimpleNamespace(use_non_causal=method == "dflash"),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        speculative_config=SimpleNamespace(
            method=method, num_speculative_tokens=7, parallel_drafting=False
        )
        if method
        else None,
        use_v2_model_runner=True,
    )
    builder = backend.get_builder_cls()(spec, [], config, torch.device("cpu"))
    cu = torch.tensor([0, q_len], dtype=torch.int32)
    common = CommonAttentionMetadata(
        num_reqs=1,
        num_actual_tokens=q_len,
        max_query_len=q_len,
        max_seq_len=20,
        query_start_loc=cu,
        query_start_loc_cpu=cu,
        seq_lens=torch.tensor([20], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([20], dtype=torch.int32),
        block_table_tensor=torch.zeros(1, 4, dtype=torch.int32),
        slot_mapping=torch.full((q_len,), -1, dtype=torch.int64),
        encoder_seq_lens=torch.tensor([40], dtype=torch.int32),
        encoder_seq_lens_cpu=np.array([40], dtype=np.int32),
    )
    metadata = builder.build(0, common)
    assert metadata.causal is False
    assert metadata.num_decodes == (1 if q_len == 1 else 0)

    calls = []

    def record(name):
        def kernel(*args, **kwargs):
            calls.append((name, kwargs))
            return kwargs.get("out")

        return kernel

    monkeypatch.setattr(ilu_flash_attn, "flash_attn_with_kvcache", record("kvcache"))
    monkeypatch.setattr(ilu_flash_attn, "flash_attn_varlen_func", record("varlen"))
    impl = _make_cpu_attn_impl(
        monkeypatch, backend.get_impl_cls(), AttentionType.ENCODER_DECODER
    )
    query = torch.zeros(q_len, 8, 64, dtype=torch.bfloat16)
    kv_cache = torch.zeros(4, 2, 16, 128, dtype=torch.bfloat16)
    out = torch.empty_like(query)
    layer = SimpleNamespace(kv_sharing_target_layer_name=None)
    assert impl.forward(layer, query, None, None, kv_cache, metadata, out) is out
    assert [name for name, _ in calls] == ["kvcache" if q_len == 1 else "varlen"]


def _make_prefix_lm_builder(
    device,
    *,
    num_heads=12,
    num_kv_heads=12,
    head_dim=64,
    n_spec=3,
    use_v2=True,
    cudagraph_mode=CUDAGraphMode.NONE,
):
    backend = create_encoder_only_attention_backend(
        ilu_flash_attn.IluFlashAttentionBackend
    )
    spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        dtype=torch.bfloat16,
        non_causal=True,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: num_heads,
            get_num_kv_heads=lambda _: num_kv_heads,
            get_head_size=lambda: head_dim,
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, cp_kv_cache_interleave_size=1
        ),
        cache_config=SimpleNamespace(),
        compilation_config=SimpleNamespace(
            cudagraph_mode=cudagraph_mode,
            max_cudagraph_capture_size=128,
        ),
        attention_config=SimpleNamespace(use_non_causal=False),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        speculative_config=SimpleNamespace(
            method="ngram", num_speculative_tokens=n_spec, parallel_drafting=False
        )
        if n_spec
        else None,
        use_v2_model_runner=use_v2,
    )
    builder = backend.get_builder_cls()(spec, [], config, torch.device(device))
    return backend, builder


@pytest.mark.parametrize(
    ("use_v2", "non_causal", "wrapped", "expected"),
    [
        (False, True, False, AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE),
        (False, True, True, AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE),
        (True, True, False, AttentionCGSupport.UNIFORM_BATCH),
        (True, True, True, AttentionCGSupport.UNIFORM_BATCH),
        (False, False, False, AttentionCGSupport.UNIFORM_BATCH),
        (False, False, True, AttentionCGSupport.UNIFORM_BATCH),
    ],
)
def test_prefix_lm_cudagraph_support(use_v2, non_causal, wrapped, expected):
    backend = create_encoder_only_attention_backend(
        ilu_flash_attn.IluFlashAttentionBackend
    )
    target_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=12,
        head_size=128,
        dtype=torch.bfloat16,
        non_causal=non_causal,
    )
    if wrapped:
        draft_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            non_causal=False,
        )
        spec = UniformTypeKVCacheSpecs(
            block_size=16,
            kv_cache_specs={"target": target_spec, "draft": draft_spec},
        )
    else:
        spec = target_spec
    config = SimpleNamespace(use_v2_model_runner=use_v2)
    assert backend.get_builder_cls().get_cudagraph_support(config, spec) is expected


@pytest.mark.parametrize(
    ("draft_index", "q_lens", "seq_lens", "is_prefilling", "expected_split"),
    [
        (0, [8], [8], None, (0, 1)),
        (0, [4, 2], [12, 11], None, (2, 0)),
        (0, [4, 4], [12, 4], None, (1, 1)),
        (1, [1, 1], [13, 5], None, (2, 0)),
        (1, [1], [1], [True], (1, 0)),
    ],
)
def test_prefix_lm_build_for_drafting_infers_missing_phase(
    draft_index, q_lens, seq_lens, is_prefilling, expected_split
):
    """V1 prepare_inputs_padded drops is_prefilling on draft metadata."""
    _, builder = _make_prefix_lm_builder("cpu", n_spec=4, use_v2=False)
    cu = torch.tensor([0, *itertools.accumulate(q_lens)], dtype=torch.int32)
    seqs = torch.tensor(seq_lens, dtype=torch.int32)
    common = CommonAttentionMetadata(
        num_reqs=len(q_lens),
        num_actual_tokens=sum(q_lens),
        max_query_len=max(q_lens),
        max_seq_len=max(seq_lens),
        query_start_loc=cu,
        query_start_loc_cpu=cu,
        seq_lens=seqs,
        seq_lens_cpu_upper_bound=seqs,
        block_table_tensor=torch.zeros(len(q_lens), 4, dtype=torch.int32),
        slot_mapping=torch.full((sum(q_lens),), -1, dtype=torch.int64),
        is_prefilling=(
            torch.tensor(is_prefilling, dtype=torch.bool)
            if is_prefilling is not None
            else None
        ),
    )
    metadata = builder.build_for_drafting(common, draft_index)
    assert (metadata.num_decodes, metadata.num_prefills) == expected_split


@pytest.mark.parametrize("method_name", ["_forward_k_int8", "_forward_kv_int8"])
@pytest.mark.parametrize("q_lens", [[1, 1], [8, 1]])
def test_int8_multi_token_decode_writes_kv_explicitly(monkeypatch, method_name, q_lens):
    """ixinfer MTP int8/mix rejects fused save_* with packed queries."""
    num_heads, num_kv_heads, head_dim = 8, 2, 64
    block_size, num_blocks = 16, 4
    num_reqs = len(q_lens)
    num_tokens = sum(q_lens)
    max_q = max(q_lens)
    impl = _make_cpu_attn_impl(
        monkeypatch, ilu_flash_attn.IluFlashAttentionImpl, AttentionType.DECODER
    )
    impl.sliding_window = (-1, -1)

    events = []

    def fake_quant(x, mode, transpose_scale=False, scale=None):
        q = torch.zeros_like(x, dtype=torch.int8)
        s = torch.ones((x.shape[0], x.shape[1]), dtype=torch.float32)
        if transpose_scale:
            s = s.t().contiguous()
        return q, s

    monkeypatch.setattr(
        ilu_flash_attn.ixf_ops, "scaled_int8_quant_for_attn", fake_quant
    )
    monkeypatch.setattr(
        torch.ops._C,
        "reshape_and_cache_mix",
        lambda *a, **kw: events.append(("cache_mix", len(a))),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops._C,
        "reshape_and_cache_with_scale",
        lambda *a, **kw: events.append(("cache_int8", len(a))),
        raising=False,
    )
    for op_name in (
        "paged_attention_mix",
        "paged_attention_mtp_mix",
        "paged_attention_int8",
        "paged_attention_mtp_int8",
    ):
        monkeypatch.setattr(
            ilu_flash_attn.ixf_ops,
            op_name,
            lambda _n=op_name, **kw: events.append(
                (
                    _n,
                    tuple(
                        k
                        for k in ("save_key", "save_value", "save_key_scale")
                        if k in kw
                    ),
                )
            ),
        )

    q = torch.zeros(num_tokens, num_heads, head_dim, dtype=torch.bfloat16)
    k = torch.zeros(num_tokens, num_kv_heads, head_dim, dtype=torch.bfloat16)
    v = torch.zeros(num_tokens, num_kv_heads, head_dim, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    cu = torch.tensor([0, *itertools.accumulate(q_lens)], dtype=torch.int32)
    seq_lens = torch.tensor([16, 16], dtype=torch.int32)
    table = torch.zeros(num_reqs, 4, dtype=torch.int32)
    metadata = ilu_flash_attn.IluFlashAttentionMetadata(
        num_actual_tokens=num_tokens,
        max_query_len=max_q,
        query_start_loc=cu,
        key_start_loc=torch.tensor([0, 16, 32], dtype=torch.int32),
        max_seq_len=16,
        seq_lens=seq_lens,
        block_table=table,
        slot_mapping=torch.zeros(num_tokens, dtype=torch.int64),
        num_decodes=num_reqs,
        num_decode_tokens=num_tokens,
        num_prefills=0,
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
        cu_prefix_kv_lens=None,
        cu_suffix_kv_lens=None,
        prefill=None,
        decode=ilu_flash_attn.IluFlashAttentionDecodeMetadata(
            block_table=table,
            query_start_loc=cu,
            seq_lens=seq_lens,
            max_query_len=max_q,
            max_decode_seq_len=16,
            use_graph=False,
            cu_seqlens_q=cu,
            cu_seqlens_k=torch.tensor([0, 16, 32], dtype=torch.int32),
            uniform_query_len=(max_q == 1),
        ),
        causal=False,
    )
    key_scale_cache = torch.ones(
        num_blocks, num_kv_heads, block_size, dtype=torch.float32
    )
    if method_name == "_forward_k_int8":
        kv_cache = torch.zeros(
            num_blocks, num_kv_heads, block_size, head_dim, dtype=torch.int8
        )
        v_cache = torch.zeros(
            num_blocks, num_kv_heads, block_size, head_dim, dtype=torch.bfloat16
        )
        layer = SimpleNamespace(kv_cache_scale=(key_scale_cache, v_cache))
    else:
        kv_cache = torch.zeros(
            num_blocks, num_kv_heads, block_size, head_dim, dtype=torch.int8
        )
        i8_v_cache = torch.zeros_like(kv_cache)
        v_scale = torch.ones(num_kv_heads, head_dim, dtype=torch.float32)
        layer = SimpleNamespace(kv_cache_scale=(key_scale_cache, i8_v_cache, v_scale))

    getattr(impl, method_name)(layer, q, k, v, kv_cache, metadata, out)

    is_kint8 = method_name == "_forward_k_int8"
    if max_q == 1:
        assert events == [
            (
                "paged_attention_mix" if is_kint8 else "paged_attention_int8",
                ("save_key", "save_value", "save_key_scale"),
            )
        ]
    else:
        assert events == [
            ("cache_mix" if is_kint8 else "cache_int8", 7),
            (
                "paged_attention_mtp_mix" if is_kint8 else "paged_attention_mtp_int8",
                (),
            ),
        ]


def test_prefix_lm_spec_pad_guard():
    """PrefixLM 1-token prompts must not be padded with -1 spec placeholders."""
    from vllm_iluvatar.ilu_patch.general_patches.scheduler import (
        patch_prefix_lm_spec_pad as pad_patch,
    )

    helper = pad_patch.SCHEDULE_TRANSFORM.helper
    non_causal_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=12,
        head_size=128,
        dtype=torch.bfloat16,
        non_causal=True,
    )
    causal_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.bfloat16,
        non_causal=False,
    )
    wrapped_spec = UniformTypeKVCacheSpecs(
        block_size=16,
        kv_cache_specs={"target": non_causal_spec, "draft": causal_spec},
    )
    req = SimpleNamespace(num_prompt_tokens=1)

    for spec, expect_prompt_pad in [
        (non_causal_spec, False),
        (wrapped_spec, False),
        (causal_spec, True),
    ]:
        sched = SimpleNamespace(
            kv_cache_config=SimpleNamespace(
                kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]
            )
        )
        assert helper(sched, req, 0) is expect_prompt_pad
        assert helper(sched, req, 1) is True


@pytest.mark.parametrize(
    ("n_spec", "q_lens"),
    [
        (0, [1, 1, 1, 0]),  # V2 FULL graph padding: 3 real reqs padded to 4
        (3, [4, 4, 4, 0]),  # V2 FULL graph padding under spec decode
    ],
)
def test_prefix_lm_v2_padded_is_prefilling(n_spec, q_lens):
    """V2 passes unpadded is_prefilling alongside padded FULL-graph metadata."""
    _, builder = _make_prefix_lm_builder(
        "cpu", n_spec=n_spec, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
    )
    cu = torch.tensor([0, *itertools.accumulate(q_lens)], dtype=torch.int32)
    seqs = [12 if q else 0 for q in q_lens]
    seq_lens = torch.tensor(seqs, dtype=torch.int32)
    common = CommonAttentionMetadata(
        num_reqs=len(q_lens),
        num_actual_tokens=sum(q_lens),
        max_query_len=max(q_lens),
        max_seq_len=max(seqs),
        query_start_loc=cu,
        query_start_loc_cpu=cu,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        block_table_tensor=torch.zeros(len(q_lens), 4, dtype=torch.int32),
        slot_mapping=torch.full((sum(q_lens),), -1, dtype=torch.int64),
        is_prefilling=torch.zeros(3, dtype=torch.bool),
    )
    metadata = builder.build(0, common)
    assert metadata.num_decodes == 4
    assert metadata.num_prefills == 0
    assert metadata.decode is not None
    assert metadata.decode.uniform_query_len is True


@pytest.mark.parametrize("num_kv_heads", [12, 2])
@pytest.mark.parametrize(
    (
        "q_lens",
        "is_prefilling",
        "seq_lens",
        "expected_split",
        "expected_uniform",
        "expected_causals",
    ),
    [
        ([4], [True], [4], (0, 1), None, [False]),
        ([4], [False], [8], (1, 0), True, [True]),
        ([4, 4], [False, True], [8, 4], (1, 1), True, [False, True]),
        ([4, 2], [False, False], [12, 11], (2, 0), False, [True]),
        ([4, 2, 4], [False, False, True], [12, 11, 4], (2, 1), False, [False, True]),
    ],
)
def test_prefix_lm_short_prompt_vs_spec_verify(
    monkeypatch,
    num_kv_heads,
    q_lens,
    is_prefilling,
    seq_lens,
    expected_split,
    expected_uniform,
    expected_causals,
):
    """HRM-Text uses PrefillPrefixLMAttention (FullAttentionSpec.non_causal=True).

    Under ngram speculative decoding (k=3, decode_threshold=4), short prompts
    stay on the non-causal prefill path while uniform and non-uniform
    speculative verification runs on the causal decode path.
    """
    num_heads, head_dim = 12, 64
    num_reqs = len(q_lens)
    num_tokens = sum(q_lens)
    backend, builder = _make_prefix_lm_builder(
        "cpu", num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim
    )
    cu = torch.tensor([0, *itertools.accumulate(q_lens)], dtype=torch.int32)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32)
    common = CommonAttentionMetadata(
        num_reqs=num_reqs,
        num_actual_tokens=num_tokens,
        max_query_len=max(q_lens),
        max_seq_len=max(seq_lens),
        query_start_loc=cu,
        query_start_loc_cpu=cu,
        seq_lens=seq_lens_t,
        seq_lens_cpu_upper_bound=seq_lens_t,
        block_table_tensor=torch.zeros(num_reqs, 4, dtype=torch.int32),
        slot_mapping=torch.full((num_tokens,), -1, dtype=torch.int64),
        is_prefilling=torch.tensor(is_prefilling, dtype=torch.bool),
    )
    metadata = builder.build(0, common)
    assert metadata.causal is False
    assert (metadata.num_decodes, metadata.num_prefills) == expected_split
    if expected_uniform is not None:
        assert metadata.decode is not None
        assert metadata.decode.uniform_query_len is expected_uniform

    causals = []

    def record_kernel(*args, **kwargs):
        causals.append(kwargs["causal"])
        return kwargs.get("out")

    monkeypatch.setattr(ilu_flash_attn, "flash_attn_varlen_func", record_kernel)
    monkeypatch.setattr(
        ilu_flash_attn,
        "flash_attn_with_kvcache",
        (
            (lambda *args, **kwargs: pytest.fail("non-uniform/gqa=1 must use varlen"))
            if (num_kv_heads == num_heads or expected_uniform is False)
            else record_kernel
        ),
    )
    monkeypatch.setattr(
        ilu_flash_attn.ops, "reshape_and_cache_flash", lambda *args, **kwargs: None
    )
    fake_vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(num_key_value_heads=num_kv_heads)
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            dcp_comm_backend="ag_rs",
        ),
    )
    monkeypatch.setattr(
        ilu_flash_attn, "get_current_vllm_config_or_none", lambda: fake_vllm_config
    )
    impl = backend.get_impl_cls()(
        num_heads=num_heads,
        head_size=head_dim,
        scale=1.0 / math.sqrt(head_dim),
        num_kv_heads=num_kv_heads,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        attn_type=AttentionType.DECODER,
    )
    impl.dcp_world_size = 1

    q = torch.zeros(num_tokens, num_heads, head_dim, dtype=torch.bfloat16)
    k = torch.zeros(num_tokens, num_kv_heads, head_dim, dtype=torch.bfloat16)
    v = torch.zeros(num_tokens, num_kv_heads, head_dim, dtype=torch.bfloat16)
    kv_cache = torch.zeros(4, num_kv_heads, 16, 2 * head_dim, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    layer = SimpleNamespace(
        kv_sharing_target_layer_name=None, _k_scale=None, _v_scale=None
    )
    assert impl.forward(layer, q, k, v, kv_cache, metadata, out) is out
    assert causals == expected_causals


@requires_cuda
def test_prefix_lm_short_prompt_and_spec_verify_numerical(monkeypatch):
    """Verify HRM-Text (12Q/12KV, ngram k=3) produces bidirectional output on a
    4-token prompt and causal output on 4-token speculative verification.
    """
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads, num_kv_heads, head_dim = 12, 12, 64
    block_size = 16
    q_len = 4
    backend, builder = _make_prefix_lm_builder(
        device, num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim
    )
    fake_vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(num_key_value_heads=num_kv_heads)
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            dcp_comm_backend="ag_rs",
        ),
    )
    monkeypatch.setattr(
        ilu_flash_attn, "get_current_vllm_config_or_none", lambda: fake_vllm_config
    )
    impl = backend.get_impl_cls()(
        num_heads=num_heads,
        head_size=head_dim,
        scale=1.0 / math.sqrt(head_dim),
        num_kv_heads=num_kv_heads,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        attn_type=AttentionType.DECODER,
    )
    impl.dcp_world_size = 1
    layer = SimpleNamespace(
        kv_sharing_target_layer_name=None, _k_scale=None, _v_scale=None
    )

    q = torch.zeros(q_len, num_heads, head_dim, dtype=dtype, device=device)
    k = torch.zeros(q_len, num_kv_heads, head_dim, dtype=dtype, device=device)
    v = torch.zeros(q_len, num_kv_heads, head_dim, dtype=dtype, device=device)
    v[3] = 4.0

    # 1. Short 4-token prompt (is_prefilling=True): bidirectional -> [1, 1, 1, 1].
    kv_cache_prompt = torch.zeros(
        4, num_kv_heads, block_size, 2 * head_dim, dtype=dtype, device=device
    )
    kv_cache_prompt[0, :, 3, head_dim:] = 4.0
    cu_cpu = torch.tensor([0, q_len], dtype=torch.int32)
    seq_prompt_cpu = torch.tensor([q_len], dtype=torch.int32)
    md_prompt = builder.build(
        0,
        CommonAttentionMetadata(
            num_reqs=1,
            num_actual_tokens=q_len,
            max_query_len=q_len,
            max_seq_len=q_len,
            query_start_loc=cu_cpu.to(device),
            query_start_loc_cpu=cu_cpu,
            seq_lens=seq_prompt_cpu.to(device),
            seq_lens_cpu_upper_bound=seq_prompt_cpu,
            block_table_tensor=torch.zeros(1, 4, dtype=torch.int32, device=device),
            slot_mapping=torch.full((q_len,), -1, dtype=torch.int64, device=device),
            is_prefilling=torch.tensor([True], dtype=torch.bool),
        ),
    )
    out_prompt = torch.empty_like(q)
    impl.forward(layer, q, k, v, kv_cache_prompt, md_prompt, out_prompt)

    # 2. 4-token speculative verify after 4-token prefix (is_prefilling=False):
    # causal over 8 KV tokens where only token 7 has V=4 -> [0, 0, 0, 0.5].
    kv_cache_verify = torch.zeros(
        4, num_kv_heads, block_size, 2 * head_dim, dtype=dtype, device=device
    )
    kv_cache_verify[0, :, 7, head_dim:] = 4.0
    seq_verify_cpu = torch.tensor([8], dtype=torch.int32)
    md_verify = builder.build(
        0,
        CommonAttentionMetadata(
            num_reqs=1,
            num_actual_tokens=q_len,
            max_query_len=q_len,
            max_seq_len=8,
            query_start_loc=cu_cpu.to(device),
            query_start_loc_cpu=cu_cpu,
            seq_lens=seq_verify_cpu.to(device),
            seq_lens_cpu_upper_bound=seq_verify_cpu,
            block_table_tensor=torch.zeros(1, 4, dtype=torch.int32, device=device),
            slot_mapping=torch.full((q_len,), -1, dtype=torch.int64, device=device),
            is_prefilling=torch.tensor([False], dtype=torch.bool),
        ),
    )
    out_verify = torch.empty_like(q)
    impl.forward(layer, q, k, v, kv_cache_verify, md_verify, out_verify)
    torch.cuda.synchronize()

    expected_prompt = torch.ones_like(q)
    expected_verify = torch.zeros_like(q)
    expected_verify[3] = 0.5
    torch.testing.assert_close(out_prompt, expected_prompt, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_verify, expected_verify, rtol=1e-2, atol=1e-2)


@requires_cuda
@pytest.mark.parametrize("num_kv_heads", [12, 2])
@pytest.mark.parametrize(
    ("q_lens", "seq_lens", "is_prefilling", "expected"),
    [
        ([4, 2], [12, 11], [False, False], [0.0, 0.0, 0.0, 1.0, 0.0, 1.0]),
        (
            [4, 2, 4],
            [12, 11, 4],
            [False, False, True],
            [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ),
    ],
)
def test_prefix_lm_non_uniform_spec_verify_numerical(
    monkeypatch, num_kv_heads, q_lens, seq_lens, is_prefilling, expected
):
    """Non-uniform PrefixLM spec verification must stay causal for all decode rows."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads, head_dim, block_size = 12, 64, 16
    backend, builder = _make_prefix_lm_builder(
        device, num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim
    )
    fake_vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(num_key_value_heads=num_kv_heads)
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            dcp_comm_backend="ag_rs",
        ),
    )
    monkeypatch.setattr(
        ilu_flash_attn, "get_current_vllm_config_or_none", lambda: fake_vllm_config
    )
    impl = backend.get_impl_cls()(
        num_heads=num_heads,
        head_size=head_dim,
        scale=1.0 / math.sqrt(head_dim),
        num_kv_heads=num_kv_heads,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        attn_type=AttentionType.DECODER,
    )
    impl.dcp_world_size = 1
    layer = SimpleNamespace(
        kv_sharing_target_layer_name=None, _k_scale=None, _v_scale=None
    )

    num_reqs = len(q_lens)
    num_tokens = sum(q_lens)
    q = torch.zeros(num_tokens, num_heads, head_dim, dtype=dtype, device=device)
    k = torch.zeros(num_tokens, num_kv_heads, head_dim, dtype=dtype, device=device)
    v = torch.zeros(num_tokens, num_kv_heads, head_dim, dtype=dtype, device=device)
    kv_cache = torch.zeros(
        8, num_kv_heads, block_size, 2 * head_dim, dtype=dtype, device=device
    )
    table = torch.zeros(num_reqs, 4, dtype=torch.int32, device=device)
    table[:, 0] = torch.arange(1, num_reqs + 1, dtype=torch.int32, device=device)
    slots = []
    offset = 0
    for req_idx, (q_len, seq_len) in enumerate(zip(q_lens, seq_lens)):
        v[offset + q_len - 1] = float(seq_len)
        slots.extend(
            (req_idx + 1) * block_size + pos for pos in range(seq_len - q_len, seq_len)
        )
        offset += q_len
    cu_cpu = torch.tensor([0, *itertools.accumulate(q_lens)], dtype=torch.int32)
    seq_cpu = torch.tensor(seq_lens, dtype=torch.int32)
    metadata = builder.build(
        0,
        CommonAttentionMetadata(
            num_reqs=num_reqs,
            num_actual_tokens=num_tokens,
            max_query_len=max(q_lens),
            max_seq_len=max(seq_lens),
            query_start_loc=cu_cpu.to(device),
            query_start_loc_cpu=cu_cpu,
            seq_lens=seq_cpu.to(device),
            seq_lens_cpu_upper_bound=seq_cpu,
            block_table_tensor=table,
            slot_mapping=torch.tensor(slots, dtype=torch.int64, device=device),
            is_prefilling=torch.tensor(is_prefilling, dtype=torch.bool),
        ),
    )
    out = torch.empty_like(q)
    impl.forward(layer, q, k, v, kv_cache, metadata, out)
    torch.cuda.synchronize()

    ref = (
        torch.tensor(expected, dtype=dtype, device=device)
        .view(num_tokens, 1, 1)
        .expand_as(out)
    )
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@requires_cuda
@pytest.mark.parametrize(("q_len", "use_sinks"), [(16, False), (9, True), (4, True)])
def test_causal_decode_falls_back_to_varlen(monkeypatch, q_len, use_sinks):
    """DFlash1 block_size=16 verifies max_query_len=16 on the target model.

    cuInferPageAttentionV7 rejects max_query_len > 8 and attention sinks, so
    decode must route to paged varlen and match causal paged attention.
    """
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0)
    dtype = torch.bfloat16
    num_heads, num_kv_heads, head_dim = 6, 1, 256
    block_size = 16
    k_len = 48
    sinks = (
        torch.full((num_heads,), 4.0, dtype=dtype, device=device) if use_sinks else None
    )
    scale = 1.0 / math.sqrt(head_dim)

    fake_vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(num_key_value_heads=num_kv_heads)
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            dcp_comm_backend="ag_rs",
        ),
    )
    monkeypatch.setattr(
        ilu_flash_attn, "get_current_vllm_config_or_none", lambda: fake_vllm_config
    )
    impl = ilu_flash_attn.IluFlashAttentionImpl(
        num_heads=num_heads,
        head_size=head_dim,
        scale=scale,
        num_kv_heads=num_kv_heads,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        attn_type=AttentionType.DECODER,
        sinks=sinks,
    )
    impl.dcp_world_size = 1

    num_blocks = 8
    kv_cache = (
        torch.randn(
            num_blocks,
            num_kv_heads,
            block_size,
            2 * head_dim,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        * 0.2
    )
    if use_sinks:
        kv_cache[..., head_dim:] += 1.0
    q = (
        torch.randn(
            q_len, num_heads, head_dim, dtype=dtype, device=device, generator=generator
        )
        * 0.2
    )
    block_table = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, k_len], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([k_len], dtype=torch.int32, device=device)
    metadata = ilu_flash_attn.IluFlashAttentionMetadata(
        num_actual_tokens=q_len,
        max_query_len=q_len,
        query_start_loc=cu_q,
        key_start_loc=cu_k,
        max_seq_len=k_len,
        seq_lens=seq_lens,
        block_table=block_table,
        slot_mapping=torch.full((q_len,), -1, dtype=torch.int64, device=device),
        num_decodes=1,
        num_decode_tokens=q_len,
        num_prefills=0,
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
        cu_prefix_kv_lens=None,
        cu_suffix_kv_lens=None,
        prefill=None,
        decode=ilu_flash_attn.IluFlashAttentionDecodeMetadata(
            block_table=block_table,
            query_start_loc=cu_q,
            seq_lens=seq_lens,
            max_query_len=q_len,
            max_decode_seq_len=k_len,
            use_graph=False,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
        ),
        causal=True,
    )
    k_dummy = torch.zeros(q_len, num_kv_heads, head_dim, dtype=dtype, device=device)
    v_dummy = torch.zeros(q_len, num_kv_heads, head_dim, dtype=dtype, device=device)
    layer = SimpleNamespace(_k_scale=None, _v_scale=None)
    out = torch.empty_like(q)
    impl.forward(layer, q, k_dummy, v_dummy, kv_cache, metadata, out)
    torch.cuda.synchronize()

    k_flat = (
        kv_cache[:3, :, :, :head_dim]
        .permute(0, 2, 1, 3)
        .reshape(-1, num_kv_heads, head_dim)[:k_len]
        .float()
        .repeat_interleave(num_heads // num_kv_heads, dim=1)
    )
    v_flat = (
        kv_cache[:3, :, :, head_dim:]
        .permute(0, 2, 1, 3)
        .reshape(-1, num_kv_heads, head_dim)[:k_len]
        .float()
        .repeat_interleave(num_heads // num_kv_heads, dim=1)
    )
    scores = torch.einsum("qhd,khd->hqk", q.float(), k_flat) * scale
    qi = torch.arange(k_len - q_len, k_len, device=device)[:, None]
    ki = torch.arange(k_len, device=device)[None, :]
    scores = scores.masked_fill((ki > qi)[None], float("-inf"))
    if use_sinks:
        column = sinks.float()[:, None, None].expand(num_heads, q_len, 1)
        probs = torch.softmax(torch.cat([scores, column], dim=-1), dim=-1)[..., :-1]
    else:
        probs = torch.softmax(scores, dim=-1)
    ref = torch.einsum("hqk,khd->qhd", probs, v_flat).to(dtype)

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@requires_cuda
def test_non_causal_swa_forward_is_bidirectional_within_block(monkeypatch):
    """DFlash2 uses DECODER layers with sliding_window and causal=False.

    Without symmetrizing (w, 0) to (w, w), query position 0 cannot attend to
    later tokens in the same draft block.
    """
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0)
    dtype = torch.bfloat16
    num_heads, num_kv_heads, head_dim = 8, 2, 128
    block_size = 16
    sliding_window = 16  # self.sliding_window == (15, 0) -> symmetrized (15, 15)
    q_len, k_len = 8, 40
    scale = 1.0 / math.sqrt(head_dim)

    fake_vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(num_key_value_heads=num_kv_heads)
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            dcp_comm_backend="ag_rs",
        ),
    )
    monkeypatch.setattr(
        ilu_flash_attn, "get_current_vllm_config_or_none", lambda: fake_vllm_config
    )
    impl = ilu_flash_attn.IluFlashAttentionImpl(
        num_heads=num_heads,
        head_size=head_dim,
        scale=scale,
        num_kv_heads=num_kv_heads,
        alibi_slopes=None,
        sliding_window=sliding_window,
        kv_cache_dtype="auto",
        attn_type=AttentionType.DECODER,
    )
    impl.dcp_world_size = 1
    assert impl.sliding_window == (15, 0)

    num_blocks = 8
    kv_cache = (
        torch.randn(
            num_blocks,
            num_kv_heads,
            block_size,
            2 * head_dim,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        * 0.2
    )
    q = (
        torch.randn(
            q_len, num_heads, head_dim, dtype=dtype, device=device, generator=generator
        )
        * 0.2
    )
    # Place distinct large values in the last block tokens (future within block)
    # so causal vs bidirectional masking produces a large, unmistakable delta.
    kv_cache[2, :, 7, head_dim:] = 5.0

    block_table = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, k_len], dtype=torch.int32, device=device)
    metadata = ilu_flash_attn.IluFlashAttentionMetadata(
        num_actual_tokens=q_len,
        max_query_len=q_len,
        query_start_loc=cu_q,
        key_start_loc=cu_k,
        max_seq_len=k_len,
        seq_lens=torch.tensor([k_len], dtype=torch.int32, device=device),
        block_table=block_table,
        slot_mapping=torch.full((q_len,), -1, dtype=torch.int64, device=device),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
        cu_prefix_kv_lens=None,
        cu_suffix_kv_lens=None,
        prefill=ilu_flash_attn.IluFlashAttentionPrefillMetadata(
            block_table=block_table,
            query_start_loc=cu_q,
            key_start_loc=cu_k,
            max_query_len=q_len,
            max_seq_len=None,
        ),
        decode=None,
        causal=False,
    )
    k_dummy = torch.zeros(q_len, num_kv_heads, head_dim, dtype=dtype, device=device)
    v_dummy = torch.zeros(q_len, num_kv_heads, head_dim, dtype=dtype, device=device)
    layer = SimpleNamespace(_k_scale=None, _v_scale=None)
    out = torch.empty_like(q)
    impl.forward(layer, q, k_dummy, v_dummy, kv_cache, metadata, out)
    torch.cuda.synchronize()

    k_flat = (
        kv_cache[:3, :, :, :head_dim]
        .permute(0, 2, 1, 3)
        .reshape(-1, num_kv_heads, head_dim)[:k_len]
        .float()
        .repeat_interleave(num_heads // num_kv_heads, dim=1)
    )
    v_flat = (
        kv_cache[:3, :, :, head_dim:]
        .permute(0, 2, 1, 3)
        .reshape(-1, num_kv_heads, head_dim)[:k_len]
        .float()
        .repeat_interleave(num_heads // num_kv_heads, dim=1)
    )
    scores = torch.einsum("qhd,khd->hqk", q.float(), k_flat) * scale
    qi = torch.arange(q_len, device=device)[:, None]
    ki = torch.arange(k_len, device=device)[None, :]
    abs_q = qi + (k_len - q_len)
    w = sliding_window - 1
    mask = (ki >= abs_q - w) & (ki <= abs_q + w)
    scores = scores.masked_fill(~mask[None], float("-inf"))
    ref = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v_flat).to(dtype)

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("quant_type", ["KINT8", "KVINT8"])
def test_do_kv_cache_update_int8_dispatch(monkeypatch, quant_type):
    """DFlash/DSpark context KV precompute must quantize and write to INT8 caches."""
    impl = ilu_flash_attn.IluFlashAttentionImpl.__new__(
        ilu_flash_attn.IluFlashAttentionImpl
    )
    impl.attn_type = ilu_flash_attn.AttentionType.DECODER
    impl.kv_sharing_target_layer_name = None
    impl.head_size = 128
    impl.is_fp8 = False
    impl.kv_cache_dtype = "auto"
    impl.quant_type = quant_type

    events = []

    def fake_quant(x, mode, transpose_scale=False, scale=None):
        events.append(("quant", mode, transpose_scale, scale is not None))
        q_out = torch.zeros_like(x, dtype=torch.int8)
        s_out = (
            scale
            if scale is not None
            else torch.ones(x.shape[0], x.shape[1], dtype=torch.float32)
        )
        return q_out, s_out

    monkeypatch.setattr(
        ilu_flash_attn.ixf_ops, "scaled_int8_quant_for_attn", fake_quant
    )
    monkeypatch.setattr(
        torch.ops._C,
        "reshape_and_cache_mix",
        lambda k, v, ks, kc, vc, ksc, sm: events.append(
            ("cache_mix", k.dtype, v.dtype, kc.shape, vc.shape, sm.shape)
        ),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops._C,
        "reshape_and_cache_with_scale",
        lambda k, v, ks, kc, vc, ksc, sm: events.append(
            ("cache_int8", k.dtype, v.dtype, kc.shape, vc.shape, sm.shape)
        ),
        raising=False,
    )
    monkeypatch.setattr(
        ilu_flash_attn.ops,
        "reshape_and_cache_flash",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("INT8 context write must not call unquantized flash writer")
        ),
    )

    k = torch.zeros(4, 2, 128, dtype=torch.bfloat16)
    v = torch.zeros(4, 2, 128, dtype=torch.bfloat16)
    kv_cache = torch.zeros(1, 2, 16, 128, dtype=torch.int8)
    k_scale_cache = torch.zeros(1, 2, 16, dtype=torch.float32)
    slot_mapping = torch.arange(4, dtype=torch.int64)
    if quant_type == "KINT8":
        v_cache = torch.zeros(1, 2, 16, 128, dtype=torch.bfloat16)
        layer = SimpleNamespace(kv_cache_scale=(k_scale_cache, v_cache))
    else:
        v_cache = torch.zeros(1, 2, 16, 128, dtype=torch.int8)
        v_scale_cache = torch.ones(2, 128, dtype=torch.float32)
        layer = SimpleNamespace(kv_cache_scale=(k_scale_cache, v_cache, v_scale_cache))

    impl.do_kv_cache_update(layer, k, v, kv_cache, slot_mapping)

    if quant_type == "KINT8":
        assert events == [
            ("quant", 2, False, False),
            (
                "cache_mix",
                torch.int8,
                torch.bfloat16,
                (1, 2, 16, 128),
                (1, 2, 16, 128),
                (4,),
            ),
        ]
    else:
        assert events == [
            ("quant", 2, False, False),
            ("quant", 0, False, True),
            (
                "cache_int8",
                torch.int8,
                torch.int8,
                (1, 2, 16, 128),
                (1, 2, 16, 128),
                (4,),
            ),
        ]


@requires_cuda
@pytest.mark.parametrize("quant_type", ["KINT8", "KVINT8"])
def test_do_kv_cache_update_int8_context_then_non_causal_forward(
    monkeypatch, quant_type
):
    """DFlash context written via do_kv_cache_update must match reference after
    non-causal INT8 forward (covering both KINT8 and KVINT8 and PAD_SLOT_ID).
    """
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0)
    dtype = torch.bfloat16
    num_heads, num_kv_heads, head_dim = 8, 2, 128
    block_size = 16
    ctx_len = 12
    q_len = 8
    total_len = ctx_len + q_len
    scale = head_dim**-0.5

    impl = ilu_flash_attn.IluFlashAttentionImpl.__new__(
        ilu_flash_attn.IluFlashAttentionImpl
    )
    impl.num_heads = num_heads
    impl.num_kv_heads = num_kv_heads
    impl.head_size = head_dim
    impl.scale = scale
    impl.num_queries_per_kv = num_heads // num_kv_heads
    impl.attn_type = ilu_flash_attn.AttentionType.DECODER
    impl.kv_sharing_target_layer_name = None
    impl.sliding_window = (-1, -1)
    impl.alibi_slopes = None
    impl.logits_soft_cap = 0
    impl.sinks = None
    impl.is_fp8 = False
    impl.kv_cache_dtype = "auto"
    impl.quant_type = quant_type
    impl.dcp_world_size = 1
    impl.forward = (
        impl._forward_k_int8 if quant_type == "KINT8" else impl._forward_kv_int8
    )

    num_blocks = 2
    kv_cache = torch.zeros(
        num_blocks, num_kv_heads, block_size, head_dim, dtype=torch.int8, device=device
    )
    k_scale_cache = torch.zeros(
        num_blocks, num_kv_heads, block_size, dtype=torch.float32, device=device
    )

    ctx_k = (
        torch.randn(
            ctx_len,
            num_kv_heads,
            head_dim,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        * 0.3
    )
    ctx_v = (
        torch.randn(
            ctx_len,
            num_kv_heads,
            head_dim,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        * 0.3
    )
    blk_k = (
        torch.randn(
            q_len,
            num_kv_heads,
            head_dim,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        * 0.3
    )
    blk_v = (
        torch.randn(
            q_len,
            num_kv_heads,
            head_dim,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        * 0.3
    )
    q = (
        torch.randn(
            q_len, num_heads, head_dim, dtype=dtype, device=device, generator=generator
        )
        * 0.3
    )

    if quant_type == "KINT8":
        v_cache = torch.zeros(
            num_blocks,
            num_kv_heads,
            block_size,
            head_dim,
            dtype=dtype,
            device=device,
        )
        layer = SimpleNamespace(kv_cache_scale=(k_scale_cache, v_cache))
    else:
        v_cache = torch.zeros(
            num_blocks,
            num_kv_heads,
            block_size,
            head_dim,
            dtype=torch.int8,
            device=device,
        )
        all_v = torch.cat([ctx_v, blk_v], dim=0).float()
        v_scale = (all_v.abs().amax(dim=0) / 127.0).clamp_min(1e-6).to(torch.float32)
        layer = SimpleNamespace(kv_cache_scale=(k_scale_cache, v_cache, v_scale))

    # Include a PAD_SLOT_ID (-1) trailing row as DFlash CUDA graph capture does.
    pad_k = torch.full((1, num_kv_heads, head_dim), 9.0, dtype=dtype, device=device)
    pad_v = torch.full((1, num_kv_heads, head_dim), 9.0, dtype=dtype, device=device)
    ctx_slots = torch.cat(
        [
            torch.arange(ctx_len, dtype=torch.int64, device=device),
            torch.tensor([-1], dtype=torch.int64, device=device),
        ]
    )
    impl.do_kv_cache_update(
        layer,
        torch.cat([ctx_k, pad_k], dim=0),
        torch.cat([ctx_v, pad_v], dim=0),
        kv_cache,
        ctx_slots,
    )

    block_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, total_len], dtype=torch.int32, device=device)
    blk_slots = torch.arange(ctx_len, total_len, dtype=torch.int64, device=device)
    metadata = ilu_flash_attn.IluFlashAttentionMetadata(
        num_actual_tokens=q_len,
        max_query_len=q_len,
        query_start_loc=cu_q,
        key_start_loc=cu_k,
        max_seq_len=total_len,
        seq_lens=torch.tensor([total_len], dtype=torch.int32, device=device),
        block_table=block_table,
        slot_mapping=blk_slots,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
        cu_prefix_kv_lens=None,
        cu_suffix_kv_lens=None,
        prefill=ilu_flash_attn.IluFlashAttentionPrefillMetadata(
            block_table=block_table,
            query_start_loc=cu_q,
            key_start_loc=cu_k,
            max_query_len=q_len,
            max_seq_len=None,
        ),
        decode=None,
        causal=False,
    )
    out = torch.empty_like(q)
    impl.forward(layer, q, blk_k, blk_v, kv_cache, metadata, out)
    torch.cuda.synchronize()

    k_all = (
        torch.cat([ctx_k, blk_k], dim=0)
        .float()
        .repeat_interleave(num_heads // num_kv_heads, dim=1)
    )
    v_all = (
        torch.cat([ctx_v, blk_v], dim=0)
        .float()
        .repeat_interleave(num_heads // num_kv_heads, dim=1)
    )
    scores = torch.einsum("qhd,khd->hqk", q.float(), k_all) * scale
    ref = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v_all).to(dtype)

    # INT8 quantization error is ~1-2e-2; verify both context and current block
    # contribute accurately (without context KV, error would exceed 0.1).
    torch.testing.assert_close(out, ref, rtol=3e-2, atol=3e-2)


def test_dcp_builder_respects_replicated_draft_and_prefill_context(monkeypatch):
    """Replicated DFlash drafts stay DCP=1 even inside a DCP>1 target worker,
    while DCP-sharded non-causal prefill records historical DCP context lengths.
    """
    monkeypatch.setattr(
        ilu_flash_attn,
        "get_dcp_world_size_and_rank",
        lambda enabled=True: (2, 0) if enabled else (1, 0),
    )

    def make_builder(dcp_size: int, dcp_sharded: bool):
        cfg = SimpleNamespace(
            model_config=SimpleNamespace(
                get_num_attention_heads=lambda _: 8,
                get_num_kv_heads=lambda _: 2,
                get_head_size=lambda: 128,
            ),
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=dcp_size,
                cp_kv_cache_interleave_size=1,
            ),
            cache_config=SimpleNamespace(),
            compilation_config=SimpleNamespace(
                cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: False),
                max_cudagraph_capture_size=None,
            ),
            attention_config=SimpleNamespace(use_non_causal=True),
            scheduler_config=SimpleNamespace(max_num_seqs=8),
            speculative_config=SimpleNamespace(
                num_speculative_tokens=3,
                parallel_drafting=True,
                method="dflash",
            ),
            use_v2_model_runner=True,
        )
        spec = SimpleNamespace(
            dtype=torch.bfloat16, block_size=16, dcp_sharded=dcp_sharded
        )
        return ilu_flash_attn.IluFlashAttentionMetadataBuilder(
            spec, [], cfg, torch.device("cpu")
        )

    # Replicated non-MLA draft inside a DCP=2 worker keeps dcp_world_size == 1.
    assert make_builder(dcp_size=1, dcp_sharded=True).dcp_world_size == 1
    assert make_builder(dcp_size=2, dcp_sharded=False).dcp_world_size == 1

    # Sharded DCP=2 builder distinguishes fresh prefill vs prefill with history.
    builder = make_builder(dcp_size=2, dcp_sharded=True)
    assert builder.dcp_world_size == 2

    def build_meta(q_len: int, seq_len: int):
        cu_q = torch.tensor([0, q_len], dtype=torch.int32)
        seq = torch.tensor([seq_len], dtype=torch.int32)
        common = CommonAttentionMetadata(
            query_start_loc=cu_q,
            query_start_loc_cpu=cu_q,
            seq_lens=seq,
            seq_lens_cpu_upper_bound=seq,
            num_reqs=1,
            num_actual_tokens=q_len,
            max_query_len=q_len,
            max_seq_len=seq_len,
            block_table_tensor=torch.zeros(1, 4, dtype=torch.int32),
            slot_mapping=torch.arange(q_len, dtype=torch.int64),
            causal=False,
        )
        return builder.build(0, common)

    fresh = build_meta(q_len=4, seq_len=4)
    assert fresh.num_decodes == 0 and fresh.num_prefills == 1
    assert fresh.prefill is not None
    assert fresh.prefill.max_dcp_context_kv_len == 0
    assert fresh.prefill.dcp_cu_seqlens_k is None

    with_ctx = build_meta(q_len=4, seq_len=12)
    assert with_ctx.num_decodes == 0 and with_ctx.num_prefills == 1
    assert with_ctx.prefill is not None
    assert with_ctx.prefill.max_dcp_context_kv_len > 0
    assert with_ctx.prefill.dcp_cu_seqlens_k is not None
    assert with_ctx.prefill.dcp_cu_seqlens_k.tolist() == [0, 4]


def test_dcp_non_causal_prefill_merges_history_context(monkeypatch):
    """When DCP>1 runs a non-causal prefill with historical KV context,
    _forward_prefill_with_dcp must merge history KV and current block rather
    than dropping historical KV.
    """
    impl = ilu_flash_attn.IluFlashAttentionImpl.__new__(
        ilu_flash_attn.IluFlashAttentionImpl
    )
    impl.scale = 1.0
    impl.sinks = None
    impl.alibi_slopes = None
    impl.logits_soft_cap = 0
    impl.sliding_window = (3, 0)
    impl.dcp_world_size = 2

    class FakeDcpGroup:
        def all_gather(self, x, dim=1):
            return x

    monkeypatch.setattr(ilu_flash_attn, "get_dcp_group", lambda: FakeDcpGroup())
    impl.dcp_combine = lambda out, lse, group, return_lse=True: (out, lse)

    fa_calls = []

    def fake_varlen(**kw):
        fa_calls.append(
            (
                kw.get("block_table") is not None,
                kw["cu_seqlens_q"].tolist(),
                kw["cu_seqlens_k"].tolist(),
                kw["causal"],
                kw["window_size"],
            )
        )
        q_len = kw["q"].shape[0]
        k_len = int(kw["cu_seqlens_k"][-1].item())
        val = 1.0 if kw.get("block_table") is not None else 0.0
        out = torch.full((q_len, 1, 4), val, dtype=torch.float32)
        if kw.get("return_softmax_lse"):
            lse = torch.full(
                (1, q_len),
                float(torch.tensor(float(k_len)).log()),
                dtype=torch.float32,
            )
            return out, lse
        kw["out"].copy_(out)
        return None

    def fake_merge(o1, lse1, o2, lse2, out):
        # lse shape is (num_heads, num_tokens); o shape is (num_tokens, num_heads, hd)
        m = torch.maximum(lse1, lse2)
        w1 = torch.exp(lse1 - m).transpose(0, 1).unsqueeze(-1)
        w2 = torch.exp(lse2 - m).transpose(0, 1).unsqueeze(-1)
        out.copy_((w1 * o1 + w2 * o2) / (w1 + w2))

    monkeypatch.setattr(ilu_flash_attn, "flash_attn_varlen_func", fake_varlen)
    monkeypatch.setattr(ilu_flash_attn, "merge_attn_states", fake_merge)

    q = torch.zeros(4, 1, 4, dtype=torch.float32)
    k = torch.zeros(4, 1, 4, dtype=torch.float32)
    v = torch.zeros(4, 1, 4, dtype=torch.float32)
    key_cache = torch.zeros(1, 1, 16, 4, dtype=torch.float32)
    value_cache = torch.ones(1, 1, 16, 4, dtype=torch.float32)
    cu_q = torch.tensor([0, 4], dtype=torch.int32)
    dcp_cu_k = torch.tensor([0, 4], dtype=torch.int32)
    block_table = torch.zeros(1, 1, dtype=torch.int32)

    def make_meta(max_dcp_k: int):
        return ilu_flash_attn.IluFlashAttentionMetadata(
            num_actual_tokens=4,
            max_query_len=4,
            query_start_loc=cu_q,
            key_start_loc=torch.tensor([0, 4 + max_dcp_k], dtype=torch.int32),
            max_seq_len=4 + max_dcp_k,
            seq_lens=torch.tensor([4 + max_dcp_k], dtype=torch.int32),
            block_table=block_table,
            slot_mapping=torch.arange(4, dtype=torch.int64),
            num_decodes=0,
            num_decode_tokens=0,
            num_prefills=1,
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
            cu_prefix_kv_lens=None,
            cu_suffix_kv_lens=None,
            max_dcp_context_kv_len=max_dcp_k,
            dcp_cu_seqlens_k=dcp_cu_k if max_dcp_k > 0 else None,
            prefill=ilu_flash_attn.IluFlashAttentionPrefillMetadata(
                block_table=block_table,
                query_start_loc=cu_q,
                key_start_loc=torch.tensor([0, 4 + max_dcp_k], dtype=torch.int32),
                max_query_len=4,
                dcp_cu_seqlens_k=dcp_cu_k if max_dcp_k > 0 else None,
                max_dcp_context_kv_len=max_dcp_k,
            ),
            decode=None,
            causal=False,
        )

    # Case 1: with historical context -> merges 4 history (V=1) + 4 current (V=0) -> 0.5
    out_with_ctx = torch.empty_like(q)
    impl._forward_prefill_with_dcp(
        q,
        k,
        v,
        out_with_ctx,
        make_meta(max_dcp_k=4),
        key_cache=key_cache,
        value_cache=value_cache,
    )
    torch.testing.assert_close(out_with_ctx, torch.full_like(q, 0.5))
    assert fa_calls == [
        (True, [0, 4], [0, 4], False, [3, 0]),
        (False, [0, 4], [0, 4], False, [3, 3]),
    ]

    # Case 2: fresh prefill (no history) -> single-phase varlen without history merge
    fa_calls.clear()
    out_fresh = torch.empty_like(q)
    impl._forward_prefill_with_dcp(
        q,
        k,
        v,
        out_fresh,
        make_meta(max_dcp_k=0),
        key_cache=key_cache,
        value_cache=value_cache,
    )
    torch.testing.assert_close(out_fresh, torch.zeros_like(q))
    assert fa_calls == [(False, [0, 4], [0, 4], False, [3, 3])]


@pytest.mark.parametrize(
    ("mode", "q_len", "causal"),
    [
        ("prefill_causal", 4, True),
        ("prefill_non_causal", 4, False),
        ("decode", 1, True),
    ],
)
def test_dcp_two_phase_sinks_head_expansion_and_single_count(
    monkeypatch, mode, q_len, causal
):
    """DCP two-phase attention must not pass local sinks into the all-gathered
    context phase (which expands Q heads by dcp_world_size), and must count
    each local head's sink mass exactly once when merging history + current.
    """
    gen = torch.Generator(device="cpu").manual_seed(11)
    local_heads = 4
    dcp_world_size = 2
    gathered_heads = local_heads * dcp_world_size
    num_kv_heads = 1
    head_dim = 16
    scale = head_dim**-0.5
    ctx_per_rank = 4

    q_rank0 = torch.randn(q_len, local_heads, head_dim, generator=gen) * 0.4
    q_rank1 = torch.randn(q_len, local_heads, head_dim, generator=gen) * 0.4
    ctx_k_r0 = torch.randn(ctx_per_rank, num_kv_heads, head_dim, generator=gen) * 0.4
    ctx_v_r0 = torch.randn(ctx_per_rank, num_kv_heads, head_dim, generator=gen) * 0.4
    ctx_k_r1 = torch.randn(ctx_per_rank, num_kv_heads, head_dim, generator=gen) * 0.4
    ctx_v_r1 = torch.randn(ctx_per_rank, num_kv_heads, head_dim, generator=gen) * 0.4
    cur_k = torch.randn(q_len, num_kv_heads, head_dim, generator=gen) * 0.4
    cur_v = torch.randn(q_len, num_kv_heads, head_dim, generator=gen) * 0.4
    sinks_r0 = torch.tensor([1.5, -0.5, 2.0, 0.25], dtype=torch.float32)

    def ref_attn_with_lse(q_in, k_in, v_in, is_causal, sinks):
        if sinks is not None:
            # Enforce the native ixinfer check: sinks.size(0) == query.size(1).
            assert sinks.shape[0] == q_in.shape[1]
        h_q = q_in.shape[1]
        k_exp = k_in.repeat_interleave(h_q // k_in.shape[1], dim=1)
        v_exp = v_in.repeat_interleave(h_q // v_in.shape[1], dim=1)
        scores = torch.einsum("qhd,khd->hqk", q_in, k_exp) * scale
        if is_causal:
            qi = torch.arange(q_in.shape[0])[:, None]
            ki = torch.arange(k_in.shape[0])[None, :]
            scores = scores.masked_fill(
                ki > qi + (k_in.shape[0] - q_in.shape[0]), float("-inf")
            )
        if sinks is not None:
            sink_col = sinks[:, None, None].expand(h_q, q_in.shape[0], 1)
            scores_ext = torch.cat([scores, sink_col], dim=-1)
            lse = torch.logsumexp(scores_ext, dim=-1)
            probs = torch.softmax(scores_ext, dim=-1)[..., :-1]
        else:
            lse = torch.logsumexp(scores, dim=-1)
            probs = torch.softmax(scores, dim=-1)
        out = torch.einsum("hqk,khd->qhd", probs, v_exp)
        return out, lse

    # Rank 1's context contribution for rank 0's local heads (4 heads).
    r1_ctx_out, r1_ctx_lse = ref_attn_with_lse(
        q_rank0, ctx_k_r1, ctx_v_r1, is_causal=False, sinks=None
    )

    impl = ilu_flash_attn.IluFlashAttentionImpl.__new__(
        ilu_flash_attn.IluFlashAttentionImpl
    )
    impl.scale = scale
    impl.sinks = sinks_r0
    impl.alibi_slopes = None
    impl.logits_soft_cap = 0
    impl.sliding_window = (-1, -1)
    impl.dcp_world_size = dcp_world_size

    class FakeDcpGroup:
        def all_gather(self, x, dim=1):
            return torch.cat([x, q_rank1], dim=dim)

    monkeypatch.setattr(ilu_flash_attn, "get_dcp_group", lambda: FakeDcpGroup())

    def fake_dcp_combine(ctx_out, ctx_lse_qh, group, return_lse=True):
        # ctx_out: [q, 8, d], ctx_lse_qh: [q, 8]; slice rank 0's 4 local heads
        # and combine with rank 1's shard (matching cp_lse_ag_out_rs semantics).
        r0_out = ctx_out[:, :local_heads, :]
        r0_lse = ctx_lse_qh[:, :local_heads].transpose(0, 1)  # [4, q]
        m = torch.maximum(r0_lse, r1_ctx_lse)
        w0 = torch.exp(r0_lse - m).transpose(0, 1).unsqueeze(-1)
        w1 = torch.exp(r1_ctx_lse - m).transpose(0, 1).unsqueeze(-1)
        comb_out = (w0 * r0_out + w1 * r1_ctx_out) / (w0 + w1)
        comb_lse_qh = (
            m + torch.log(torch.exp(r0_lse - m) + torch.exp(r1_ctx_lse - m))
        ).transpose(0, 1)
        return comb_out, comb_lse_qh

    impl.dcp_combine = fake_dcp_combine

    seen_phases = []

    def fake_varlen(**kw):
        is_ctx = kw.get("block_table") is not None
        seen_phases.append((is_ctx, kw["q"].shape[1], kw.get("sinks") is not None))
        if is_ctx:
            assert kw["q"].shape[1] == gathered_heads
            return ref_attn_with_lse(
                kw["q"], ctx_k_r0, ctx_v_r0, is_causal=kw["causal"], sinks=kw["sinks"]
            )
        assert kw["q"].shape[1] == local_heads
        return ref_attn_with_lse(
            kw["q"], kw["k"], kw["v"], is_causal=kw["causal"], sinks=kw["sinks"]
        )

    def fake_merge(o1, lse1, o2, lse2, out):
        m = torch.maximum(lse1, lse2)
        w1 = torch.exp(lse1 - m).transpose(0, 1).unsqueeze(-1)
        w2 = torch.exp(lse2 - m).transpose(0, 1).unsqueeze(-1)
        out.copy_((w1 * o1 + w2 * o2) / (w1 + w2))

    monkeypatch.setattr(ilu_flash_attn, "flash_attn_varlen_func", fake_varlen)
    monkeypatch.setattr(ilu_flash_attn, "merge_attn_states", fake_merge)

    cu_q = torch.tensor([0, q_len], dtype=torch.int32)
    dcp_cu_k = torch.tensor([0, ctx_per_rank], dtype=torch.int32)
    block_table = torch.zeros(1, 1, dtype=torch.int32)
    dummy_cache = torch.zeros(1, num_kv_heads, 16, head_dim)

    out = torch.empty_like(q_rank0)
    if mode == "decode":
        meta = ilu_flash_attn.IluFlashAttentionMetadata(
            num_actual_tokens=q_len,
            max_query_len=q_len,
            query_start_loc=cu_q,
            key_start_loc=torch.tensor(
                [0, 2 * ctx_per_rank + q_len], dtype=torch.int32
            ),
            max_seq_len=2 * ctx_per_rank + q_len,
            seq_lens=torch.tensor([2 * ctx_per_rank + q_len], dtype=torch.int32),
            block_table=block_table,
            slot_mapping=torch.arange(q_len, dtype=torch.int64),
            num_decodes=1,
            num_decode_tokens=q_len,
            num_prefills=0,
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
            cu_prefix_kv_lens=None,
            cu_suffix_kv_lens=None,
            max_dcp_context_kv_len=ctx_per_rank,
            dcp_cu_seqlens_k=dcp_cu_k,
            prefill=None,
            decode=ilu_flash_attn.IluFlashAttentionDecodeMetadata(
                block_table=block_table,
                query_start_loc=cu_q,
                seq_lens=torch.tensor([2 * ctx_per_rank + q_len], dtype=torch.int32),
                max_query_len=q_len,
                max_decode_seq_len=2 * ctx_per_rank + q_len,
                use_graph=False,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=dcp_cu_k,
            ),
            causal=True,
        )
        impl._forward_with_dcp(
            q_rank0, cur_k, cur_v, dummy_cache, dummy_cache, out, meta
        )
    else:
        meta = ilu_flash_attn.IluFlashAttentionMetadata(
            num_actual_tokens=q_len,
            max_query_len=q_len,
            query_start_loc=cu_q,
            key_start_loc=torch.tensor(
                [0, 2 * ctx_per_rank + q_len], dtype=torch.int32
            ),
            max_seq_len=2 * ctx_per_rank + q_len,
            seq_lens=torch.tensor([2 * ctx_per_rank + q_len], dtype=torch.int32),
            block_table=block_table,
            slot_mapping=torch.arange(q_len, dtype=torch.int64),
            num_decodes=0,
            num_decode_tokens=0,
            num_prefills=1,
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
            cu_prefix_kv_lens=None,
            cu_suffix_kv_lens=None,
            max_dcp_context_kv_len=ctx_per_rank,
            dcp_cu_seqlens_k=dcp_cu_k,
            prefill=ilu_flash_attn.IluFlashAttentionPrefillMetadata(
                block_table=block_table,
                query_start_loc=cu_q,
                key_start_loc=torch.tensor(
                    [0, 2 * ctx_per_rank + q_len], dtype=torch.int32
                ),
                max_query_len=q_len,
                dcp_cu_seqlens_k=dcp_cu_k,
                max_dcp_context_kv_len=ctx_per_rank,
            ),
            decode=None,
            causal=causal,
        )
        impl._forward_prefill_with_dcp(
            q_rank0,
            cur_k,
            cur_v,
            out,
            meta,
            key_cache=dummy_cache,
            value_cache=dummy_cache,
        )

    # Phase 1: gathered 8 heads, sinks=None. Phase 2: local 4 heads, sinks=sinks_r0.
    assert seen_phases == [(True, gathered_heads, False), (False, local_heads, True)]

    full_k = torch.cat([ctx_k_r0, ctx_k_r1, cur_k], dim=0)
    full_v = torch.cat([ctx_v_r0, ctx_v_r1, cur_v], dim=0)
    ref_out, _ = ref_attn_with_lse(
        q_rank0, full_k, full_v, is_causal=causal, sinks=sinks_r0
    )
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)


@requires_cuda
@pytest.mark.parametrize("causal", [True, False])
def test_dcp_two_phase_sinks_gpu_numerical(monkeypatch, causal):
    """Verify real ixformer varlen + merge_attn_states with gathered 8-head
    paged context (sinks=None) + local 4-head current block (sinks=self.sinks)
    matches exact full-sequence attention with sinks on GPU.
    """
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(13)
    dtype = torch.bfloat16
    local_heads = 4
    gathered_heads = 8
    num_kv_heads = 1
    head_dim = 128
    block_size = 16
    ctx_len = 8
    q_len = 4
    scale = head_dim**-0.5

    q_local = (
        torch.randn(
            q_len, local_heads, head_dim, dtype=dtype, device=device, generator=gen
        )
        * 0.3
    )
    q_peer = (
        torch.randn(
            q_len, local_heads, head_dim, dtype=dtype, device=device, generator=gen
        )
        * 0.3
    )
    ctx_k = (
        torch.randn(
            ctx_len, num_kv_heads, head_dim, dtype=dtype, device=device, generator=gen
        )
        * 0.3
    )
    ctx_v = (
        torch.randn(
            ctx_len, num_kv_heads, head_dim, dtype=dtype, device=device, generator=gen
        )
        * 0.3
    )
    cur_k = (
        torch.randn(
            q_len, num_kv_heads, head_dim, dtype=dtype, device=device, generator=gen
        )
        * 0.3
    )
    cur_v = (
        torch.randn(
            q_len, num_kv_heads, head_dim, dtype=dtype, device=device, generator=gen
        )
        * 0.3
    )
    sinks = torch.tensor([1.5, -0.5, 2.0, 0.0], dtype=dtype, device=device)

    kv_cache = torch.zeros(
        1, num_kv_heads, block_size, 2 * head_dim, dtype=dtype, device=device
    )
    kv_cache[0, :, :ctx_len, :head_dim] = ctx_k.transpose(0, 1)
    kv_cache[0, :, :ctx_len, head_dim:] = ctx_v.transpose(0, 1)
    key_cache = kv_cache[..., :head_dim]
    value_cache = kv_cache[..., head_dim:]

    impl = ilu_flash_attn.IluFlashAttentionImpl.__new__(
        ilu_flash_attn.IluFlashAttentionImpl
    )
    impl.scale = scale
    impl.sinks = sinks
    impl.alibi_slopes = None
    impl.logits_soft_cap = 0
    impl.sliding_window = (-1, -1)
    impl.dcp_world_size = 2

    class FakeDcpGroup:
        def all_gather(self, x, dim=1):
            out_cat = torch.cat([x, q_peer], dim=dim)
            assert out_cat.shape[1] == gathered_heads
            return out_cat

    monkeypatch.setattr(ilu_flash_attn, "get_dcp_group", lambda: FakeDcpGroup())
    impl.dcp_combine = lambda ctx_o, ctx_lse_qh, grp, return_lse=True: (
        ctx_o[:, :local_heads, :].contiguous(),
        ctx_lse_qh[:, :local_heads].contiguous(),
    )

    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    cu_ctx = torch.tensor([0, ctx_len], dtype=torch.int32, device=device)
    block_table = torch.zeros(1, 1, dtype=torch.int32, device=device)
    meta = ilu_flash_attn.IluFlashAttentionMetadata(
        num_actual_tokens=q_len,
        max_query_len=q_len,
        query_start_loc=cu_q,
        key_start_loc=torch.tensor(
            [0, ctx_len + q_len], dtype=torch.int32, device=device
        ),
        max_seq_len=ctx_len + q_len,
        seq_lens=torch.tensor([ctx_len + q_len], dtype=torch.int32, device=device),
        block_table=block_table,
        slot_mapping=torch.arange(
            ctx_len, ctx_len + q_len, dtype=torch.int64, device=device
        ),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
        cu_prefix_kv_lens=None,
        cu_suffix_kv_lens=None,
        max_dcp_context_kv_len=ctx_len,
        dcp_cu_seqlens_k=cu_ctx,
        prefill=ilu_flash_attn.IluFlashAttentionPrefillMetadata(
            block_table=block_table,
            query_start_loc=cu_q,
            key_start_loc=torch.tensor(
                [0, ctx_len + q_len], dtype=torch.int32, device=device
            ),
            max_query_len=q_len,
            dcp_cu_seqlens_k=cu_ctx,
            max_dcp_context_kv_len=ctx_len,
        ),
        decode=None,
        causal=causal,
    )

    out = torch.empty_like(q_local)
    impl._forward_prefill_with_dcp(
        q_local,
        cur_k,
        cur_v,
        out,
        meta,
        key_cache=key_cache,
        value_cache=value_cache,
    )
    torch.cuda.synchronize()

    k_all = (
        torch.cat([ctx_k, cur_k], dim=0)
        .float()
        .repeat_interleave(local_heads // num_kv_heads, dim=1)
    )
    v_all = (
        torch.cat([ctx_v, cur_v], dim=0)
        .float()
        .repeat_interleave(local_heads // num_kv_heads, dim=1)
    )
    scores = torch.einsum("qhd,khd->hqk", q_local.float(), k_all) * scale
    if causal:
        qi = torch.arange(q_len, device=device)[:, None]
        ki = torch.arange(ctx_len + q_len, device=device)[None, :]
        scores = scores.masked_fill(ki > qi + ctx_len, float("-inf"))
    scores_ext = torch.cat(
        [scores, sinks.float()[:, None, None].expand(local_heads, q_len, 1)], dim=-1
    )
    probs = torch.softmax(scores_ext, dim=-1)[..., :-1]
    ref = torch.einsum("hqk,khd->qhd", probs, v_all).to(dtype)

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
