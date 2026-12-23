# SPDX-License-Identifier: Apache-2.0
"""MR switches must not select CQ FP8 or an alternate unrequested backend."""

import importlib
import itertools
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import requires_cuda
from vllm_iluvatar import envs
from vllm_iluvatar.ilu_util import arch
from vllm_iluvatar.models.hy_v4 import flashmla_sparse as sparse
from vllm_iluvatar.models.hy_v4 import model

FLAGS = [
    "VLLM_ILU_MLA_ATTN_QUANT_TYPE",
    "VLLM_ILU_HYV4_FUSED_Q_INT8",
    "VLLM_ILU_HYV4_INT8_MLA_VALID_PREFIX",
    "VLLM_ILU_HYV4_PREFILL_IHC",
    "VLLM_ILU_HYV4_FUSE_IHC",
    "VLLM_ILU_HYV4_FUSED_GATE_INT8",
]


@pytest.fixture(autouse=True)
def clean_options(monkeypatch):
    for key in FLAGS + [
        "VLLM_ILU_FLASH_ATTN_QUANT_TYPE",
        "VLLM_ILU_HYV4_FUSE_GATE_POST_QUANT",
        "VLLM_ILU_HYV4_PP_ACT_FP8",
        "VLLM_ILU_PP_ACT_FP8_FUSED",
        "VLLM_ILU_HYV4_IHC_FP8_RES",
        "VLLM_ILU_IHC_FP8_RES",
        "VLLM_ILU_HYV4_PP_OFFLOAD_FIRST_INDEXER",
    ]:
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def config():
    return SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
    )


def test_old_ixformer_only_rejected_for_prefill(monkeypatch, config):
    monkeypatch.setattr(arch, "is_ivcore11", lambda: True)
    probe = Mock(return_value=None)
    monkeypatch.setattr(model, "find_spec", probe)
    model._validate_mr_prefill_options(config)
    probe.assert_not_called()
    monkeypatch.setenv("VLLM_ILU_HYV4_PREFILL_IHC", "1")
    with pytest.raises(RuntimeError, match="ihc_split"):
        model._validate_mr_prefill_options(config)


def test_int8_requires_resident_cache_and_local_prefill(monkeypatch, config):
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setenv(FLAGS[0], "INT8")
    config.attention_config.hisparse_config = object()
    with pytest.raises(ValueError, match="HiSparse"):
        model._validate_mr_prefill_options(config)
    config.attention_config.hisparse_config = None
    config.parallel_config.prefill_context_parallel_size = 2
    with pytest.raises(ValueError, match="PCP=1"):
        model._validate_mr_prefill_options(config)
    config.parallel_config.prefill_context_parallel_size = 1
    config.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="DCP=1"):
        model._validate_mr_prefill_options(config)


@pytest.mark.parametrize("flash_type", ["KINT8", "KVINT8"])
def test_mla_and_flash_int8_layouts_cannot_be_mixed(monkeypatch, config, flash_type):
    monkeypatch.setattr(arch, "is_ivcore11", lambda: True)
    monkeypatch.setenv("VLLM_ILU_FLASH_ATTN_QUANT_TYPE", flash_type)
    model._validate_mr_prefill_options(config)
    monkeypatch.setenv(FLAGS[0], "INT8")
    with pytest.raises(ValueError, match="FLASH_ATTN_QUANT_TYPE"):
        model._validate_mr_prefill_options(config)


@pytest.mark.parametrize("mr", [False, True])
@pytest.mark.parametrize("bits", list(itertools.product([False, True], repeat=6)))
def test_option_matrix(monkeypatch, mr, bits, config):
    int8, q, prefix, prefill, fuse, gate = bits
    monkeypatch.setattr(arch, "is_ivcore11", lambda: mr)
    for name, value in zip(FLAGS, bits):
        monkeypatch.setenv(
            name, ("INT8" if value else "") if name == FLAGS[0] else str(int(value))
        )
    active = int8 or q or prefix or prefill or gate
    invalid = active and (
        not mr or ((q or prefix) and not int8) or (prefill and not fuse)
    )
    if invalid:
        with pytest.raises(ValueError):
            model._validate_mr_prefill_options(config)
    else:
        model._validate_mr_prefill_options(config)
    # Selection of the MR layer implementation is separately guarded by arch
    # and both iHC switches; no row statistics are carried on CQ.
    x = torch.empty(65, 6144, dtype=torch.bfloat16)
    assert model._use_mr_prefill_ihc(x) is (mr and prefill and fuse)
    assert not model._use_mr_prefill_ihc(x[:64])


@pytest.mark.parametrize(
    "flag",
    [
        "VLLM_ILU_HYV4_PP_ACT_FP8",
        "VLLM_ILU_PP_ACT_FP8_FUSED",
        "VLLM_ILU_HYV4_IHC_FP8_RES",
        "VLLM_ILU_IHC_FP8_RES",
        "VLLM_ILU_HYV4_PP_OFFLOAD_FIRST_INDEXER",
    ],
)
def test_mr_rejects_fp8_transport(monkeypatch, flag, config):
    monkeypatch.setattr(arch, "is_ivcore11", lambda: True)
    monkeypatch.setenv(FLAGS[0], "INT8")
    monkeypatch.setenv(flag, "1")
    with pytest.raises(ValueError, match="FP8 PP/residual/indexer offload"):
        model._validate_mr_prefill_options(config)


@pytest.mark.parametrize(
    "canonical,legacy,expected",
    [
        (None, None, False),
        (None, "1", True),
        ("0", "1", False),
        ("1", "0", True),
        ("0", "0", False),
        ("1", "1", True),
    ],
)
def test_gate_alias_has_one_native_path(monkeypatch, canonical, legacy, expected):
    for key, value in [
        (FLAGS[-1], canonical),
        ("VLLM_ILU_HYV4_FUSE_GATE_POST_QUANT", legacy),
    ]:
        if value is not None:
            monkeypatch.setenv(key, value)
    assert envs.VLLM_ILU_HYV4_FUSED_GATE_INT8 is expected


@pytest.mark.parametrize(
    "rows,heads,mr,mla_native,flash_native",
    [
        (2560, 64, True, True, True),
        (4096, 64, True, False, False),
        (4480, 64, True, True, False),
        (6144, 64, True, True, False),
        (6144, 32, True, False, False),
        (6144, 64, False, False, False),
    ],
)
def test_large_mrope_dispatch(monkeypatch, rows, heads, mr, mla_native, flash_native):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm_iluvatar.models.hy_v4 import attention
    from vllm_iluvatar.models.hy_v4_flash.attention import FlashAttention

    native = Mock(return_value=None)
    mrope = Mock(side_effect=lambda positions, q, k: (q, k))
    mrope._ixf_mrope_section = (12, 10, 10)
    monkeypatch.setattr(attention, "is_ivcore11", lambda: mr)
    monkeypatch.setattr(attention._ixf_functions(), "m_rotary_embedding", native)

    # Exercise both callers of the shared helper without launching large GEMMs.
    with FakeTensorMode(), torch.device("cuda"):
        positions = torch.empty(3, rows, dtype=torch.long)
        kv = torch.empty(rows, 576, dtype=torch.bfloat16)
        q = kv.new_empty(rows, heads, 192)
        mla = SimpleNamespace(
            mla_attn=Mock(),
            _try_fuse_mla_kv=lambda *args: False,
            kv_a_layernorm=torch.nn.Identity(),
            qk_nope_head_dim=128,
            rotary_emb=None,
            mrope_emb=mrope,
        )
        attention.HYV4MLAAttention._prepare_mla_qkv(
            mla, q, kv[:, :512], kv[:, None, 512:], positions
        )
        assert native.called is mla_native
        assert mrope.called is not mla_native
        native.reset_mock()
        mrope.reset_mock()

        flash = SimpleNamespace(
            heads=heads,
            qkv_a_sizes=(2048, 576),
            fused_qkv_a_proj=lambda x: kv.new_empty(rows, 2048 + 576),
            q_a_layernorm=torch.nn.Identity(),
            kv_a_layernorm=torch.nn.Identity(),
            q_b_proj=lambda x: kv.new_empty(rows, heads * 256),
            kv_b_proj=SimpleNamespace(weight=kv.new_empty(heads, 448, 512)),
            rotary=None,
            mrope=mrope,
        )
        FlashAttention.projections(flash, positions, kv.new_empty(rows, 3072))
        assert native.called is flash_native
        assert mrope.called is not flash_native


@requires_cuda
@pytest.mark.parametrize(
    "fused_q,prefix", list(itertools.product([False, True], repeat=2))
)
def test_real_forward_mqa_keeps_int8_backend(monkeypatch, fused_q, prefix):
    if not arch.is_ivcore11():
        pytest.skip("MR INT8 path")
    quant = importlib.import_module(
        "ixformer.inference.functions.ops.data_quant.int8.scaled_int8_quant_for_attn"
    )
    concat = importlib.import_module(
        "ixformer.inference.functions.ops.data_quant.int8.concat_mla_q_int8"
    )
    native = importlib.import_module(
        "ixformer.inference.functions.ops.attn.flash.int8.sparse_flash_attn_int8"
    )
    qi_calls = Mock(wraps=quant.scaled_int8_quant_for_attn)
    concat_calls = Mock(wraps=concat.concat_mla_q_int8)
    native_calls = Mock(wraps=native.sparse_flash_attn_int8)
    monkeypatch.setattr(quant, "scaled_int8_quant_for_attn", qi_calls)
    monkeypatch.setattr(concat, "concat_mla_q_int8", concat_calls)
    monkeypatch.setattr(native, "sparse_flash_attn_int8", native_calls)
    monkeypatch.setenv(FLAGS[2], str(int(prefix)))
    # A global reference override must not redirect the explicitly native calls.
    monkeypatch.setenv("IXFORMER_KERNEL_BACKEND", "torch")
    n, h, k = 2, 64, 64
    q = torch.randn(n, h, 576, device="cuda", dtype=torch.bfloat16)
    kv = torch.randint(-100, 100, (1, k, 576), device="cuda", dtype=torch.int8)
    indices = (
        torch.arange(k, device="cuda", dtype=torch.int32).expand(n, -1).contiguous()
    )
    lengths = torch.full((n,), k, device="cuda", dtype=torch.int32)
    impl = sparse.HYV4FlashMLASparseImpl.__new__(sparse.HYV4FlashMLASparseImpl)
    impl.index_group = None
    impl._fuse_q_int8 = fused_q
    impl.use_int8_mla = True
    impl.use_fp8_attn = False
    impl.topk_indices_buffer = indices
    impl.q_concat_buffer = torch.empty_like(q)
    impl.hyv4_kv_cache_scale = torch.full((1, k, 2), 0.01, device="cuda")
    impl.attn_sink = torch.zeros(h, device="cuda")
    impl.softmax_scale = 576**-0.5
    impl._global_topk = lambda *a, **kw: (indices, lengths)
    result, lse = impl.forward_mqa((q[..., :512], q[..., 512:]), kv, None, None)
    torch.cuda.synchronize()
    assert result.shape == (n, h, 512) and torch.isfinite(result).all() and lse is None
    assert concat_calls.call_count == int(fused_q)
    assert qi_calls.call_count == int(not fused_q)
    chosen = concat_calls if fused_q else qi_calls
    assert chosen.call_args.kwargs["backend"] == "ixformer_native"
    assert native_calls.call_args.kwargs["backend"] == "ixinfer"
    assert ("topk_length" in native_calls.call_args.kwargs) is prefix


@pytest.mark.parametrize(
    "remap,fused_supported", list(itertools.product([False, True], repeat=2))
)
def test_int8_remap_cannot_fall_into_cq_remap(monkeypatch, remap, fused_supported):
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSE_MLA_REMAP", str(int(remap)))
    impl = sparse.HYV4FlashMLASparseImpl.__new__(sparse.HYV4FlashMLASparseImpl)
    impl._topk_cache = None
    impl._reuses_topk_indices = False
    indices = torch.zeros(2, 8, dtype=torch.int32)
    lengths = torch.full((2,), 8, dtype=torch.int32)
    mr = Mock(return_value=(indices, lengths) if fused_supported else None)
    community = Mock(return_value=indices)
    monkeypatch.setattr(sparse, "try_fused_prefill_remap", mr)
    monkeypatch.setattr(sparse, "triton_convert_req_index_to_global_index", community)
    monkeypatch.setattr(
        sparse,
        "_supports_ixf_mla_remap_valid_counts",
        lambda: pytest.fail("INT8 entered CQ/generic remap"),
    )
    md = SimpleNamespace(
        req_id_per_token=torch.zeros(2, dtype=torch.int32),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        block_size=64,
    )
    actual = impl._global_topk(2, indices, md, int8_kv=True)
    assert mr.call_count == int(remap)
    assert community.call_count == int(not (remap and fused_supported))
    torch.testing.assert_close(actual[1], lengths)


def test_official_draft_weights_are_not_loaded_into_target(monkeypatch):
    class Loader:
        def __init__(self, target):
            pass

        def load_weights(self, weights, mapper):
            return {name for name, _ in mapper.apply(weights)}

    monkeypatch.setattr(model, "AutoWeightsLoader", Loader)
    target = SimpleNamespace(
        config=SimpleNamespace(
            num_hidden_layers=78, num_nextn_predict_layers=1, tie_word_embeddings=False
        ),
        hf_to_vllm_mapper=model.WeightsMapper(),
    )
    names = [
        "model.layers.0.weight",
        "model.dfly_layers.0.weight",
        "model.mtp_layers.0.weight",
        "model.layers.78.weight",
        "lm_head.weight",
    ]
    loaded = model.HYV4ForCausalLM.load_weights(
        target, [(n, torch.empty(0)) for n in names]
    )
    assert loaded == {"model.layers.0.weight", "lm_head.weight"}


@requires_cuda
@pytest.mark.parametrize("rows", [2048, 4096, 6144])
@torch.inference_mode()
def test_split_ihc_uses_reviewed_api_and_reuses_statistics(monkeypatch, rows):
    from vllm_iluvatar.models.hy_v4 import ihc_prefill

    if not arch.is_ivcore11():
        pytest.skip("MR lossless split projection")
    torch.manual_seed(1844)
    x = torch.randn(rows, 4, 6144, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(8, 24576, device="cuda") * 0.006
    layer = SimpleNamespace(
        hc_fn=SimpleNamespace(weight=weight),
        hc_scale=torch.tensor([0.25, 0.5], device="cuda"),
        hc_base=torch.zeros(8, device="cuda"),
        layernorm_epsilon=1e-5,
        hc_eps=1e-6,
        magnitude=2.0,
    )
    from ixformer.inference.functions.models.hy4.ihc.float.ihc import ref_fuse_ihc_pre

    expected = ref_fuse_ihc_pre(x, weight, layer.hc_scale, layer.hc_base)
    split = importlib.import_module(
        "ixformer.inference.functions.models.hy4.ihc.float.ihc_split"
    )
    stats_calls = Mock(wraps=split.ihc_prefill_statistics)
    projection_calls = Mock(wraps=split.ihc_split_projection)
    monkeypatch.setattr(split, "ihc_prefill_statistics", stats_calls)
    monkeypatch.setattr(split, "ihc_split_projection", projection_calls)
    actual = ihc_prefill.try_projection(layer, x)
    assert actual is not None
    torch.testing.assert_close(actual[0], expected[0], atol=0.015625, rtol=0.01)
    torch.testing.assert_close(actual[1], expected[1], atol=2e-6, rtol=1e-5)
    assert stats_calls.call_args.kwargs["backend"] == "ixformer_native"
    assert projection_calls.call_args.kwargs["backend"] == "ixformer_native"
    stats = stats_calls(x, backend="ixformer_native")[1]
    stats_calls.reset_mock()
    reused = ihc_prefill.try_projection(layer, x, row_stats=stats)
    stats_calls.assert_not_called()
    for a, b in zip(actual, reused):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    # Packing needs a host-side losslessness check. Graph capture must use
    # the ordinary native projection instead, even with reusable statistics.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    projection_calls.reset_mock()
    assert ihc_prefill.try_projection(layer, x, row_stats=stats) is None
    projection_calls.assert_not_called()


@requires_cuda
@pytest.mark.parametrize("empty_context", [False, True])
@torch.inference_mode()
def test_int8_indexer_uses_native_mqa_and_topk(monkeypatch, empty_context):
    from vllm_iluvatar.models.hy_v4 import int8_indexer
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepseekV32IndexerMetadata,
    )

    if not arch.is_ivcore11():
        pytest.skip("MR INT8 indexer")
    n, heads, width = 128, 32, 128
    torch.manual_seed(150)
    q = torch.randn(n, heads, width, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(n, width, device="cuda", dtype=torch.bfloat16)
    weights = torch.rand(n, heads, device="cuda")
    indices = torch.empty(n, 2048, device="cuda", dtype=torch.int32)
    scratch = torch.empty(n * n, device="cuda", dtype=torch.bfloat16)
    cache = torch.zeros(2, 64, width + 4, device="cuda", dtype=torch.uint8)
    cu = torch.tensor([0, n], device="cuda", dtype=torch.int32)
    ends = torch.arange(1, n + 1, device="cuda", dtype=torch.int32)
    chunk = SimpleNamespace(
        token_start=0,
        token_end=n,
        cu_seqlens_q=cu,
        cu_seq_lens=cu,
        block_table=torch.tensor([[0, 1]], device="cuda", dtype=torch.int32),
        max_q_len=n,
        max_kv_len=n,
        max_context_len=n,
        valid_lens=ends,
        cu_seqlen_ks=torch.zeros_like(ends),
        cu_seqlen_ke=ends,
    )
    if empty_context:
        chunk.max_context_len = 0
        indices.fill_(99)
    md = object.__new__(IluDeepseekV32IndexerMetadata)
    md.num_prefills = 1
    md.num_decodes = 0
    md.prefill = SimpleNamespace(chunks=[chunk])
    md.slot_mapping = torch.arange(n, device="cuda", dtype=torch.int64)
    monkeypatch.setattr(
        int8_indexer,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"test": md}),
    )
    indexer = SimpleNamespace(
        topk_indices_buffer=indices,
        topk_tokens=2048,
        k_cache=SimpleNamespace(
            prefix="test", kv_cache=cache, logits_workspace=lambda: scratch
        ),
        prepare_inputs=lambda *a: (None, q, k, weights),
    )
    mqa = Mock(wraps=int8_indexer.dsa_indexer_mqa_logits_with_kvcache)
    topk = Mock(wraps=int8_indexer.dsa_update_topk_indices)
    monkeypatch.setattr(int8_indexer, "dsa_indexer_mqa_logits_with_kvcache", mqa)
    monkeypatch.setattr(int8_indexer, "dsa_update_topk_indices", topk)
    monkeypatch.setenv("IXFORMER_KERNEL_BACKEND", "torch")
    output = int8_indexer.hy4_int8_indexer_forward(indexer, None, None, None, None)
    torch.cuda.synchronize()
    assert output is indices
    if empty_context:
        mqa.assert_not_called()
        topk.assert_not_called()
        assert (output == -1).all()
        return
    assert mqa.call_args.kwargs["backend"] == "ixinfer"
    assert topk.call_args.kwargs["backend"] == "ixformer_native"
    torch.testing.assert_close((output >= 0).sum(1).int(), ends)
    assert ((output < ends[:, None]) | (output == -1)).all()


@requires_cuda
def test_grouped_int8_empty_and_bad_layout(monkeypatch):
    from vllm_iluvatar.models.hy_v4 import int8_indexer

    monkeypatch.setattr(int8_indexer, "_insert_grouped_int8", None)
    k = torch.empty(0, 128, device="cuda", dtype=torch.int8)
    scales = torch.empty(0, 1, device="cuda")
    slots = torch.empty(0, device="cuda", dtype=torch.int64)
    cache = torch.empty(1, 64, 132, device="cuda", dtype=torch.uint8)
    int8_indexer.insert_grouped_int8(k, scales, cache, slots)
    with pytest.raises(ValueError, match="aligned grouped"):
        int8_indexer.insert_grouped_int8(k, scales, cache.transpose(1, 2), slots)


@pytest.mark.parametrize("learnable_sink", [False, True])
def test_int8_sparse_layers_bind_hy4_backend(monkeypatch, config, learnable_sink):
    from vllm_iluvatar.models.hy_v4 import attention
    from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
        IluFlashMLASparseBackend,
    )

    monkeypatch.setenv(FLAGS[0], "INT8")
    monkeypatch.setattr(attention, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attention, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        attention, "get_attn_backend", lambda **kw: IluFlashMLASparseBackend
    )
    monkeypatch.setattr(attention, "build_hy4_ropes", lambda *args: (None, None))
    for name in (
        "MergedColumnParallelLinear",
        "ColumnParallelLinear",
        "RowParallelLinear",
        "RMSNorm",
    ):
        monkeypatch.setattr(attention, name, torch.nn.Identity)
    mla = Mock()
    monkeypatch.setattr(attention, "HYV4MLAAttentionLayer", mla)
    config.attention_config.sparse_mla_force_mqa = False
    # A shared layer reads the preceding layer's indices without a local indexer.
    text_config = SimpleNamespace(
        num_hidden_layers=2,
        layer_types=["deepseek_sparse_attention"] * 2,
        index_topk=2048,
        indexer_types=["full", "shared"],
        rms_norm_eps=1e-5,
        rope_parameters={},
        learnable_sink=learnable_sink,
    )
    attention.HYV4MLAAttention(
        config,
        text_config,
        hidden_size=6144,
        num_heads=64,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=256,
        q_lora_rank=2048,
        kv_lora_rank=512,
        prefix="layers.1.self_attn",
    )
    assert mla.call_args.kwargs["attn_backend"] is sparse.HYV4FlashMLASparseBackend
    assert ("sinks" in mla.call_args.kwargs) is learnable_sink
    assert config.attention_config.sparse_mla_force_mqa
