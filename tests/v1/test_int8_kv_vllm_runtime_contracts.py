# SPDX-License-Identifier: Apache-2.0
"""Real vLLM 0.31.0 + PyTorch CPU contract tests for INT8 KV mainline.

Designed to run inside the real vLLM 0.31.0 CPU container (zero GPU required),
and cleanly skip individual tests if ``torch`` or ``vllm`` is absent in bare
Python dev environments.
"""

from __future__ import annotations

import inspect
import pickle
import sys
import types
from dataclasses import replace
from types import SimpleNamespace

import pytest


def _require_torch():
    return pytest.importorskip("torch")


def _require_vllm():
    torch = pytest.importorskip("torch")
    vllm = pytest.importorskip("vllm")
    return torch, vllm


def test_real_vllm_cache_config_pydantic_int8_hook_and_plan():
    _torch, _vllm = _require_vllm()
    import vllm.config.cache as cache_mod
    from vllm.config.cache import CacheConfig

    from vllm_iluvatar.config.ilu_kv import resolve_int8_kv_plan
    from vllm_iluvatar.ilu_patch.patch_paged_int8_config import (
        _add_paged_int8_cache_dtype,
    )

    _add_paged_int8_cache_dtype(cache_mod)
    cache_cfg = CacheConfig(cache_dtype="int8", block_size=16)
    assert cache_cfg.cache_dtype == "int8"

    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="Step5ForCausalLM",
            architectures=["Step5ForCausalLM"],
            dtype="bfloat16",
            enforce_eager=True,
            hf_config=SimpleNamespace(architectures=["Step5ForCausalLM"]),
        ),
        cache_config=cache_cfg,
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(cudagraph_mode="NONE"),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=None,
        speculative_config=None,
        additional_config={
            "ilu_kv": {
                "schema_version": 1,
                "scale_mode": "static",
                "scale_path": "/scales/v.json",
            }
        },
    )
    plan = resolve_int8_kv_plan(vllm_cfg)
    assert plan is not None
    assert plan.model_id == "step5"
    assert plan.uses_companion_planes is True


def test_real_vllm_companion_specs_registry_merge_pickle_and_stripping_rejection():
    torch, _vllm = _require_vllm()
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheGroupSpec,
        SlidingWindowSpec,
    )
    from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

    from vllm_iluvatar.models.step5.kv_descriptor import (
        MR_INT8_GQA_STATIC_V,
        MR_INT8_GQA_TOKENWISE_V,
    )
    from vllm_iluvatar.v1.core.companion_kv_specs import (
        CompanionFullAttentionSpec,
        CompanionSlidingWindowSpec,
        TaggedCircularBufferSpec,
    )
    from vllm_iluvatar.v1.core.kv_cache_utils import make_get_kv_cache_groups

    full_a = CompanionFullAttentionSpec(
        block_size=16,
        num_kv_heads=4,
        head_size=192,
        head_size_v=192,
        dtype=torch.int8,
        state_content_bytes=192,
        cache_dtype_str=MR_INT8_GQA_STATIC_V,
    )
    full_b = CompanionFullAttentionSpec(
        block_size=16,
        num_kv_heads=4,
        head_size=192,
        head_size_v=192,
        dtype=torch.int8,
        state_content_bytes=192,
        cache_dtype_str=MR_INT8_GQA_STATIC_V,
    )
    swa_a = CompanionSlidingWindowSpec(
        block_size=16,
        num_kv_heads=4,
        head_size=192,
        head_size_v=192,
        dtype=torch.int8,
        sliding_window=512,
        state_content_bytes=192,
        cache_dtype_str=MR_INT8_GQA_STATIC_V,
    )
    swa_b = CompanionSlidingWindowSpec(
        block_size=16,
        num_kv_heads=4,
        head_size=192,
        head_size_v=192,
        dtype=torch.int8,
        sliding_window=512,
        state_content_bytes=192,
        cache_dtype_str=MR_INT8_GQA_STATIC_V,
    )
    ring = TaggedCircularBufferSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=1024,
        head_size_v=0,
        dtype=torch.float32,
        kv_cache_grouping_role="compressor_ring",
    )

    # 1. Upstream KVCacheSpecRegistry resolves managers cleanly via MRO.
    assert KVCacheSpecRegistry.get_manager_class(full_a) is (
        KVCacheSpecRegistry.get_manager_class(
            FullAttentionSpec(
                block_size=16, num_kv_heads=4, head_size=192, dtype=torch.int8
            )
        )
    )
    assert KVCacheSpecRegistry.get_manager_class(swa_a) is (
        KVCacheSpecRegistry.get_manager_class(
            SlidingWindowSpec(
                block_size=16,
                num_kv_heads=4,
                head_size=192,
                dtype=torch.int8,
                sliding_window=512,
            )
        )
    )

    # 2. merge() delegates to upstream and preserves Companion*Spec + cache_dtype_str.
    merged_full = CompanionFullAttentionSpec.merge([full_a, full_b])
    assert isinstance(merged_full, CompanionFullAttentionSpec)
    assert merged_full.cache_dtype_str == MR_INT8_GQA_STATIC_V

    merged_swa = CompanionSlidingWindowSpec.merge([swa_a, swa_b])
    assert isinstance(merged_swa, CompanionSlidingWindowSpec)
    assert merged_swa.cache_dtype_str == MR_INT8_GQA_STATIC_V

    # Mixing mismatched companion tags or plain specs fails fast.
    full_tok = replace(full_b, cache_dtype_str=MR_INT8_GQA_TOKENWISE_V)
    with pytest.raises(ValueError, match="share cache_dtype_str"):
        CompanionFullAttentionSpec.merge([full_a, full_tok])
    plain_full = FullAttentionSpec(
        block_size=16,
        num_kv_heads=4,
        head_size=192,
        head_size_v=192,
        dtype=torch.int8,
        state_content_bytes=192,
    )
    with pytest.raises(ValueError, match="CompanionFullAttentionSpec"):
        CompanionFullAttentionSpec.merge([full_a, plain_full])  # type: ignore[list-item]

    # 3. Pickling round-trip preserves exact class & tags across EngineCore/Worker.
    for spec in (full_a, swa_a, ring):
        restored = pickle.loads(pickle.dumps(spec))
        assert type(restored) is type(spec)
        assert restored == spec

    # 4. replace_as stripping companion tag into plain FullAttentionSpec fails fast.
    with pytest.raises(ValueError, match="silently strip companion-plane metadata"):
        swa_a.replace_as(FullAttentionSpec)
    with pytest.raises(ValueError, match="silently strip companion-plane metadata"):
        full_a.replace_as(FullAttentionSpec)
    preserved = swa_a.replace_as(CompanionFullAttentionSpec, sliding_window=512)
    assert isinstance(preserved, CompanionFullAttentionSpec)
    assert preserved.cache_dtype_str == MR_INT8_GQA_STATIC_V

    # 5. make_get_kv_cache_groups rejects disable_hybrid_kv_cache_manager AND
    #    catches any upstream grouper that strips cache_dtype_str.
    wrapped_reject_hma = make_get_kv_cache_groups(
        lambda _cfg, _specs: [KVCacheGroupSpec(["l0"], plain_full)]
    )
    hma_off_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        cache_config=SimpleNamespace(cache_dtype="int8"),
    )
    with pytest.raises(ValueError, match="disable-hybrid-kv-cache-manager"):
        wrapped_reject_hma(hma_off_cfg, {"l0": swa_a})

    hma_on_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(cache_dtype="int8"),
    )
    with pytest.raises(ValueError, match="stripped companion tag"):
        wrapped_reject_hma(hma_on_cfg, {"l0": swa_a})


def test_real_workspace_manager_device_lookup_paths(monkeypatch):
    torch, _vllm = _require_vllm()
    import vllm.v1.worker.workspace as ws_mod

    from vllm_iluvatar.v1.attention.paged_int8 import borrow_workspace_tensors

    calls: list[tuple] = []

    class _FakeWS:
        def __init__(self, dev):
            self._device = dev

        def get_simultaneous(self, *specs):
            calls.append(specs)
            return [torch.empty(shape, dtype=dt, device="cpu") for shape, dt in specs]

    # 1. Uninitialized WorkspaceManager falls back to fresh CPU allocation cleanly.
    monkeypatch.setattr(ws_mod, "is_workspace_manager_initialized", lambda: False)
    (t_uninit,) = borrow_workspace_tensors(
        ((64,), torch.uint8), device=torch.device("cpu")
    )
    assert t_uninit.shape == (64,) and t_uninit.dtype == torch.uint8
    assert calls == []

    # 2. Initialized with wrong _device falls back cleanly without hitting manager.
    monkeypatch.setattr(ws_mod, "is_workspace_manager_initialized", lambda: True)
    monkeypatch.setattr(
        ws_mod, "current_workspace_manager", lambda: _FakeWS(torch.device("meta"))
    )
    (t_wrong,) = borrow_workspace_tensors(
        ((32,), torch.uint8), device=torch.device("cpu")
    )
    assert t_wrong.shape == (32,) and calls == []

    # 3. Initialized with matching _device borrows directly from WorkspaceManager.
    monkeypatch.setattr(
        ws_mod, "current_workspace_manager", lambda: _FakeWS(torch.device("cpu"))
    )
    (t_ok,) = borrow_workspace_tensors(
        ((128,), torch.uint8), device=torch.device("cpu")
    )
    assert t_ok.shape == (128,) and len(calls) == 1


def test_real_deepseek_v4_wo_a_registry_and_load_time_binding(monkeypatch):
    torch, _vllm = _require_vllm()
    from vllm_iluvatar.model_executor.layers.quantization import IluvatarQuantRegistry
    from vllm_iluvatar.model_executor.layers.quantization.backends.grouped_bmm import (
        deepseek_v4_wo_a as wo_a,
    )

    assert (
        IluvatarQuantRegistry.get_method("IluV4W8A8BMMLinearMethod")
        is wo_a.IluV4W8A8BMMLinearMethod
    )

    def _run_case(fake_w8a8, expect_batched_kw: bool):
        recorded: list[dict] = []

        def _wrap(*args, **kwargs):
            recorded.append(dict(kwargs))
            return fake_w8a8(*args, **kwargs)

        # Preserve signature for inspect.signature() at load time.
        _wrap.__signature__ = inspect.signature(fake_w8a8)
        try:
            import ixformer.inference.functions as real_ixf_ops

            monkeypatch.setattr(real_ixf_ops, "w8a8", _wrap, raising=False)
        except ImportError:
            fake_ops = types.ModuleType("ixformer.inference.functions")
            fake_ops.w8a8 = _wrap
            monkeypatch.setitem(sys.modules, "ixformer", types.ModuleType("ixformer"))
            monkeypatch.setitem(
                sys.modules,
                "ixformer.inference",
                types.ModuleType("ixformer.inference"),
            )
            monkeypatch.setitem(sys.modules, "ixformer.inference.functions", fake_ops)

        method = wo_a.IluV4W8A8BMMLinearMethod(None, {"bmm_w8a8_gemm_format": "NN"})
        layer = torch.nn.Module()
        layer.bmm_geom = SimpleNamespace(
            n_local_groups=2, o_lora_rank=64, heads_per_group=1, head_dim=64
        )
        layer.weight = torch.nn.Parameter(
            torch.zeros((128, 64), dtype=torch.int8), requires_grad=False
        )
        layer.weight_scale = torch.nn.Parameter(
            torch.ones((128, 1), dtype=torch.float32), requires_grad=False
        )

        # Load-time binding happens inside process_weights_after_loading().
        method.process_weights_after_loading(layer)
        assert callable(getattr(layer, "_w8a8_grouped_fn", None))

        # Poison inspect.signature AFTER loading to prove forward does ZERO probing.
        with monkeypatch.context() as mp:
            mp.setattr(
                wo_a.inspect,
                "signature",
                lambda *_a, **_k: (_ for _ in ()).throw(
                    AssertionError("forward must not probe w8a8 signature")
                ),
            )
            acts = torch.zeros((2, 3, 64), dtype=torch.int8)
            scales = torch.ones((2, 3), dtype=torch.float32)
            out = method.apply_quantized(
                layer, acts, scales, output_dtype=torch.bfloat16
            )
        assert out.shape == (3, 2, 64) and out.dtype == torch.bfloat16
        assert len(recorded) == 1
        assert recorded[0]["format"] == "NN"
        assert ("batched_scales" in recorded[0]) is expect_batched_kw

    def _w8a8_with_batched(
        a, b, sa, sb, *, output=None, format="NN", batched_scales=False
    ):
        output.fill_(1.0)
        return output

    def _w8a8_legacy(a, b, sa, sb, *, output=None, format="NN"):
        output.fill_(2.0)
        return output

    _run_case(_w8a8_with_batched, expect_batched_kw=True)
    _run_case(_w8a8_legacy, expect_batched_kw=False)


def test_step5_mixed_prefill_decode_with_prefix_verifies_both_q_scales_and_outputs(
    monkeypatch,
):
    torch, _vllm = _require_vllm()
    from vllm_iluvatar.config.ilu_kv import KvPlan
    from vllm_iluvatar.models.step5 import int8_attention as s5_attn
    from vllm_iluvatar.models.step5.kv_descriptor import MR_INT8_GQA_TOKENWISE_V

    # Mixed batch: 2 decode tokens (indices 0..1) + 3 prefill tokens (indices 2..4)
    # where the prefill request already has a 5-token cached prefix (total kv=8).
    num_decode = 2
    num_prefill = 3
    active = num_decode + num_prefill
    num_heads = 4
    num_kv_heads = 2
    head_dim = 192
    block_size = 16
    num_blocks = 4

    calls: dict[str, list] = {"write": [], "fmha": [], "gqa": []}

    def _fake_write(
        query,
        key,
        value,
        slots,
        key_cache,
        value_cache,
        key_scale_cache,
        *,
        value_scale=None,
        value_scale_cache=None,
        q_codes=None,
        q_scales=None,
        prefill_q_scales=None,
    ):
        calls["write"].append(
            (tuple(query.shape), tuple(slots.shape), prefill_q_scales is not None)
        )
        # Fill distinct per-token marker values into q_codes, q_scales, prefill_q_scales.
        for t in range(query.shape[0]):
            q_codes[t].fill_(t + 1)
            q_scales[t].fill_(float(10 + t))
            if prefill_q_scales is not None:
                prefill_q_scales[:, t].fill_(float(100 + t))

    def _fake_fmha(
        q,
        k_cache,
        v_cache,
        block_table,
        cu_seqlens_q,
        cu_seqlens_kv,
        output,
        *,
        q_scales,
        k_scales,
        v_scales,
        max_seqlen_q,
        max_seqlen_kv,
        softmax_scale,
        is_causal,
        window_left,
        window_right,
        global_window_size,
        tokenwise_v,
    ):
        calls["fmha"].append(
            {
                "q_shape": tuple(q.shape),
                "q_scales_shape": tuple(q_scales.shape),
                "q_scales_vals": q_scales[0].tolist(),
                "cu_seqlens_q": cu_seqlens_q.tolist(),
                "cu_seqlens_kv": cu_seqlens_kv.tolist(),
                "max_seqlen_kv": max_seqlen_kv,
                "tokenwise_v": tokenwise_v,
            }
        )
        output.fill_(7.0)

    def _fake_gqa_ws(*_a, **_k):
        return 0

    def _fake_gqa(
        q,
        k_cache,
        v_cache,
        block_tables,
        context_lens,
        output,
        *,
        k_scales,
        v_scales,
        max_context_len,
        max_query_len,
        q_scales,
        q_token_offsets,
        workspace,
        window,
        scale,
        enable_cuda_graph,
    ):
        calls["gqa"].append(
            {
                "q_shape": tuple(q.shape),
                "q_scales_shape": tuple(q_scales.shape),
                "q_scales_vals": q_scales[:, 0].tolist(),
                "context_lens": context_lens.tolist(),
            }
        )
        output.fill_(3.0)

    # Install lightweight fake L2 op modules (wiring parent attributes too so
    # both container-installed ixformer and bare CPU resolve our stubs cleanly).
    def _install_fake_mod(dotted_name: str, **attrs):
        parts = dotted_name.split(".")
        for i in range(1, len(parts)):
            pkg_name = ".".join(parts[:i])
            if pkg_name not in sys.modules:
                pkg = types.ModuleType(pkg_name)
                pkg.__path__ = []
                monkeypatch.setitem(sys.modules, pkg_name, pkg)
                if i > 1:
                    monkeypatch.setattr(
                        sys.modules[".".join(parts[: i - 1])],
                        parts[i - 1],
                        pkg,
                        raising=False,
                    )
        leaf = types.ModuleType(dotted_name)
        for k, v in attrs.items():
            setattr(leaf, k, v)
        monkeypatch.setitem(sys.modules, dotted_name, leaf)
        monkeypatch.setattr(
            sys.modules[".".join(parts[:-1])], parts[-1], leaf, raising=False
        )

    _install_fake_mod(
        "ixformer.inference.functions.ops.kv_cache.int8.paged_writers",
        quantize_and_cache_qkv_int8=_fake_write,
    )
    _install_fake_mod(
        "ixformer.inference.functions.ops.attn.paged.int8.paged_fmha_int8",
        paged_fmha_int8=_fake_fmha,
    )
    _install_fake_mod(
        "ixformer.inference.functions.ops.attn.paged.int8.paged_gqa_int8",
        paged_gqa_int8=_fake_gqa,
        paged_gqa_int8_workspace_size=_fake_gqa_ws,
    )

    monkeypatch.setattr(s5_attn, "is_ivcore11", lambda: True)

    plan = KvPlan(
        model_id="step5",
        architecture="Step5ForCausalLM",
        layout_kind="gqa_companion_planes",
        cache_dtype_tag=MR_INT8_GQA_TOKENWISE_V,
        supported_archs=("ivcore11",),
        required_l2_capabilities=(
            "decode_gqa_mr_int8_d192",
            "decode_gqa_mr_int8_d192_tokenwise_v",
            "fmha_dense_mr_int8_tokenwise_v",
        ),
        kv_layout="LBHNC",
        block_size=16,
        state_content_bytes=192,
        uses_companion_planes=True,
        companion_planes_kind=MR_INT8_GQA_TOKENWISE_V,
        scale_mode="dynamic",
    )
    impl = s5_attn.Step5Int8GqaImpl(
        num_heads=num_heads,
        head_size=head_dim,
        scale=head_dim**-0.5,
        num_kv_heads=num_kv_heads,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="int8",
        plan=plan,
        prefix="model.layers.0.self_attn",
    )

    kv_cache = torch.zeros(
        (num_blocks, num_kv_heads, block_size, head_dim), dtype=torch.int8
    )
    layer = SimpleNamespace(
        ilu_kv_companion_planes={
            "v_cache": torch.zeros_like(kv_cache),
            "k_scale": torch.zeros(
                (num_blocks, num_kv_heads, block_size), dtype=torch.float32
            ),
            "v_scale": torch.zeros(
                (num_blocks, num_kv_heads, block_size), dtype=torch.float32
            ),
        }
    )
    prefill_md = SimpleNamespace(
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_prefill], dtype=torch.int32),
        key_start_loc=torch.tensor(
            [0, 5 + num_prefill], dtype=torch.int32
        ),  # 5 prefix + 3 new
        max_query_len=num_prefill,
        max_seq_len=5 + num_prefill,
    )
    decode_md = SimpleNamespace(
        block_table=torch.tensor([[2], [3]], dtype=torch.int32),
        seq_lens=torch.tensor([6, 9], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        max_decode_seq_len=9,
        max_query_len=1,
        use_graph=False,
    )
    attn_md = SimpleNamespace(
        num_actual_tokens=active,
        num_decode_tokens=num_decode,
        num_decodes=2,
        num_prefills=1,
        max_seq_len=9,
        causal=True,
        slot_mapping=torch.arange(active, dtype=torch.int64),
        prefill=prefill_md,
        decode=decode_md,
    )

    q = torch.randn((active, num_heads, head_dim), dtype=torch.bfloat16)
    k = torch.randn((active, num_kv_heads, head_dim), dtype=torch.bfloat16)
    v = torch.randn((active, num_kv_heads, head_dim), dtype=torch.bfloat16)
    out = torch.zeros_like(q)

    res = impl.forward(layer, q, k, v, kv_cache, attn_md, out)
    assert res is out

    # Both prefill & decode Q-scale sets were produced and sliced accurately.
    assert len(calls["write"]) == 1 and calls["write"][0][2] is True
    assert len(calls["fmha"]) == 1
    assert calls["fmha"][0]["q_shape"] == (num_prefill, num_heads, head_dim)
    assert calls["fmha"][0]["q_scales_shape"] == (num_heads, num_prefill)
    assert calls["fmha"][0]["q_scales_vals"] == [102.0, 103.0, 104.0]
    assert calls["fmha"][0]["cu_seqlens_kv"] == [0, 8]
    assert calls["fmha"][0]["max_seqlen_kv"] == 8
    assert calls["fmha"][0]["tokenwise_v"] is True

    assert len(calls["gqa"]) == 1
    assert calls["gqa"][0]["q_shape"] == (num_decode, num_heads, head_dim)
    assert calls["gqa"][0]["q_scales_shape"] == (num_decode, num_heads)
    assert calls["gqa"][0]["q_scales_vals"] == [10.0, 11.0]

    # Both output segments contain exact expected outputs with no overlap.
    assert torch.all(out[:num_decode] == 3.0)
    assert torch.all(out[num_decode:active] == 7.0)

    # FP16 query under dynamic mode is also rejected at runtime as defense-in-depth.
    q_fp16 = q.to(torch.float16)
    with pytest.raises(ValueError, match="bfloat16"):
        impl.forward(layer, q_fp16, k, v, kv_cache, attn_md, torch.zeros_like(q_fp16))


def test_real_torch_companion_cow_and_zeroer_data_integrity():
    torch = _require_torch()
    from vllm_iluvatar.models.step5.kv_descriptor import MR_INT8_GQA_TOKENWISE_V
    from vllm_iluvatar.v1.core.companion_kv import (
        CompanionKVState,
        plan_companion_planes,
    )

    page = 2 * 16 * 192
    spec = SimpleNamespace(
        cache_dtype_str=MR_INT8_GQA_TOKENWISE_V,
        num_kv_heads=2,
        block_size=16,
        head_size=192,
        head_size_v=192,
        page_size_bytes=page,
    )
    num_blocks = 4
    kv_cfg = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=["l0"],
                kv_cache_spec=SimpleNamespace(kv_cache_specs={"l0": spec}),
            )
        ],
        kv_cache_tensors=[
            SimpleNamespace(
                layers=["l0"],
                offset=0,
                layer_stride=0,
                block_stride=page,
                size=num_blocks * page,
            )
        ],
    )
    layout = plan_companion_planes(kv_cfg)
    primary_k = torch.zeros((num_blocks, 2, 16, 192), dtype=torch.int8)
    layer = SimpleNamespace(ilu_kv_companion_planes=None)
    state = CompanionKVState(
        layout, device=torch.device("cpu"), forward_context={"l0": layer}
    )

    registered_for_zero: list[torch.Tensor] = []

    class _CpuZeroer:
        def __init__(self):
            self._meta = None

        def zero_block(self, block_id: int):
            for t in registered_for_zero:
                t[block_id].zero_()

    zeroer = _CpuZeroer()
    runner = SimpleNamespace(kv_caches=[primary_k], kv_block_zeroer=zeroer)

    def _cpu_extend_zeroer(z, _nb, planes):
        registered_for_zero.extend(planes)
        z._meta = tuple(p.data_ptr() for p in registered_for_zero)

    state.register_with_runner(runner, extend_zeroer_fn=_cpu_extend_zeroer)
    assert len(runner.kv_caches) == 4  # primary K + v_cache + k_scale + v_scale

    # Populate block 0 across primary K and all companion planes.
    primary_k[0].fill_(11)
    layer.ilu_kv_companion_planes["v_cache"][0].fill_(22)
    layer.ilu_kv_companion_planes["k_scale"][0].fill_(3.5)
    layer.ilu_kv_companion_planes["v_scale"][0].fill_(4.25)

    # Simulate normal V2 COW block copy (block 0 -> block 1 across runner.kv_caches).
    for cache_tensor in runner.kv_caches:
        cache_tensor[1].copy_(cache_tensor[0])

    # Simulate physical block zeroing of block 0 across zeroer planes.
    zeroer.zero_block(0)

    # Block 0 companion planes are zeroed; block 1 retains exact copied values.
    assert torch.all(layer.ilu_kv_companion_planes["v_cache"][0] == 0)
    assert torch.all(layer.ilu_kv_companion_planes["k_scale"][0] == 0.0)
    assert torch.all(layer.ilu_kv_companion_planes["v_scale"][0] == 0.0)
    assert torch.all(primary_k[1] == 11)
    assert torch.all(layer.ilu_kv_companion_planes["v_cache"][1] == 22)
    assert torch.all(layer.ilu_kv_companion_planes["k_scale"][1] == 3.5)
    assert torch.all(layer.ilu_kv_companion_planes["v_scale"][1] == 4.25)

    state.release()
    assert runner.kv_caches == [primary_k]
    assert zeroer._meta is None
    assert layer.ilu_kv_companion_planes is None


def test_real_vllm_non_regression_w4a8_indexer_sparse_pool4_and_compressor_spec(
    monkeypatch,
):
    torch, _vllm = _require_vllm()
    from vllm.v1.kv_cache_interface import CircularBufferSpec

    from vllm_iluvatar.config.ilu_kv import resolve_int8_kv_plan
    from vllm_iluvatar.models.deepseek_v41.compressor import IluCompressorStateCache
    from vllm_iluvatar.models.minimax_m3.w4a8 import indexer as w4a8_idx
    from vllm_iluvatar.v1.attention.backends.mla import (
        ilu_flashmla_sparse as sparse_mod,
    )
    from vllm_iluvatar.v1.core.companion_kv_specs import TaggedCircularBufferSpec

    # 1. IluCompressorStateCache emits plain CircularBufferSpec under BF16
    #    and TaggedCircularBufferSpec(kv_cache_grouping_role="compressor_ring") under INT8.
    comp_cache = object.__new__(IluCompressorStateCache)
    comp_cache.block_size = 8
    comp_cache.state_dim = 1024
    comp_cache.dtype = torch.float32

    bf16_cfg = SimpleNamespace(
        model_config=SimpleNamespace(architecture="DeepseekV41ForCausalLM"),
        cache_config=SimpleNamespace(cache_dtype="bfloat16"),
    )
    bf16_spec = comp_cache.get_kv_cache_spec(bf16_cfg)
    assert type(bf16_spec) is CircularBufferSpec

    int8_cfg = SimpleNamespace(
        model_config=SimpleNamespace(architecture="DeepseekV41ForCausalLM"),
        cache_config=SimpleNamespace(cache_dtype="int8", block_size=64),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=2,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        kv_transfer_config=None,
        additional_config=None,
    )
    assert resolve_int8_kv_plan(int8_cfg) is not None
    int8_spec = comp_cache.get_kv_cache_spec(int8_cfg)
    assert isinstance(int8_spec, TaggedCircularBufferSpec)
    assert int8_spec.kv_cache_grouping_role == "compressor_ring"

    # 2. Both MiniMax formats reserve score scratch without an INT8 KV plan.
    from vllm_iluvatar.models.minimax_m3 import index_decode as shared_index_decode

    baseline_calls: list[dict] = []
    ws_calls: list[dict] = []

    def _fake_baseline_decode(*args, out=None):
        baseline_calls.append({"out": out})
        return out

    def _fake_ws_decode(*args, out=None, workspace=None):
        ws_calls.append({"out": out, "workspace": workspace})
        return out

    monkeypatch.setattr(
        shared_index_decode,
        "_resolve_index_decode_ops",
        lambda: (_fake_baseline_decode, None),
    )

    fake_md = w4a8_idx.IluMiniMaxM3IndexerMetadata(
        seq_lens=torch.tensor([4], dtype=torch.int32),
        max_seq_len=4,
        slot_mapping=torch.tensor([0], dtype=torch.int64),
        num_actual_tokens=1,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=0,
        num_prefill_tokens=0,
        prefill=None,
        decode=SimpleNamespace(
            block_table=torch.zeros((1, 2), dtype=torch.int32),
            seq_lens=torch.tensor([4], dtype=torch.int32),
            max_seq_len=4,
            decode_query_len=1,
            max_decode_query_len=1,
        ),
    )
    monkeypatch.setattr(
        w4a8_idx,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"idx.cache": fake_md}),
    )

    def _make_idx():
        idx = object.__new__(w4a8_idx.IluMiniMaxM3Indexer)
        idx.num_kv_heads = 2
        idx.topk_blocks = 2
        idx.init_blocks = 0
        idx.local_blocks = 1
        idx.num_index_heads = 2
        idx.index_head_dim = 8
        idx.topk_indices_buffer = torch.zeros((4, 2, 2), dtype=torch.int32)
        idx.index_cache = SimpleNamespace(
            prefix="idx.cache", kv_cache=torch.zeros((2, 1, 8), dtype=torch.bfloat16)
        )
        return idx

    iq = torch.zeros((1, 2, 8), dtype=torch.bfloat16)
    _make_idx().forward(iq)
    assert len(baseline_calls) == 1 and len(ws_calls) == 0

    monkeypatch.setattr(
        shared_index_decode,
        "_resolve_index_decode_ops",
        lambda: (_fake_ws_decode, lambda *_a: 64),
    )
    _make_idx().forward(iq)
    assert len(baseline_calls) == 1 and len(ws_calls) == 1
    assert ws_calls[0]["workspace"].numel() == 64

    # 3. IluFlashMLASparseImpl._forward_mr_int8_kv follows ilu_kv.pool4
    #    (use_mr_int8_pool4_decode) without being overridden by legacy use_pool4_decode.
    recorded_kpools: list[int] = []
    monkeypatch.setattr(
        sparse_mod,
        "global_pool_indices",
        lambda idx, *_a, expand=False: (
            torch.zeros((idx.shape[0], 4), dtype=torch.int32),
            torch.full((idx.shape[0],), 4, dtype=torch.int32),
        ),
    )
    for cli_pool4, legacy_env_pool4, expected_kpool in (
        (True, False, 4),
        (False, True, 1),
    ):
        recorded_kpools.clear()
        impl = object.__new__(sparse_mod.IluFlashMLASparseImpl)
        impl.use_mr_int8_pool4_decode = cli_pool4
        impl.use_pool4_decode = legacy_env_pool4
        impl._indexer = SimpleNamespace(compact_pool_indices=True)
        impl.softmax_scale = 0.1
        impl.mr_int8_get_workspace = lambda *_a, kpool=1: 0
        impl.mr_int8_sparse_mla = lambda *_a, workspace=None, kpool=1: (
            recorded_kpools.append(kpool)
        )
        q = torch.zeros((2, 32, 512), dtype=torch.bfloat16)
        cache = torch.zeros((4, 16, 1, 512), dtype=torch.int8)
        topk = torch.zeros((2, 16), dtype=torch.int32)
        md = SimpleNamespace(
            block_size=16,
            topk_tokens=16,
            req_id_per_token=torch.zeros(2, dtype=torch.int32),
            block_table=torch.zeros((2, 2), dtype=torch.int32),
            seq_lens=torch.tensor([8, 8], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
            num_prefills=0,
        )
        impl._forward_mr_int8_kv(q, cache, topk, md)
        assert recorded_kpools == [expected_kpool]


def test_glm_mtp_snapshot_follows_platform_kda_alignment(monkeypatch):
    _require_vllm()
    from vllm_iluvatar.config.ilu_kv import (
        apply_draft_kv_cache_policy,
        get_target_kv_cache_context,
        resolve_draft_cache_config,
        resolve_int8_kv_plan,
    )
    from vllm_iluvatar.platforms.ilu_platform import IluPlatform

    arch = "Glm5NextForCausalLM"
    spec = SimpleNamespace(method="mtp", kv_cache_dtype=None, num_speculative_tokens=5)
    cache = SimpleNamespace(
        cache_dtype="int8",
        block_size=64,
        mamba_block_size=64,
        mamba_cache_mode="align",
        mamba_cache_dtype="auto",
        mamba_ssm_cache_dtype="float32",
        mamba_page_size_padded=None,
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture=arch,
            architectures=[arch],
            dtype="bfloat16",
            hf_text_config=SimpleNamespace(
                linear_num_heads=64,
                linear_head_dim=128,
                linear_conv_kernel_dim=4,
            ),
        ),
        cache_config=cache,
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        speculative_config=spec,
    )
    plan = resolve_int8_kv_plan(cfg)
    assert apply_draft_kv_cache_policy(cfg, plan) == "int8"

    # Supply the CPU equivalent of the host selecting the backend and calling
    # the hybrid aligner. The plugin's sizing and snapshot update are real.
    def align_host(cls, config):
        cls._align_hybrid_block_size(config, None)

    monkeypatch.setattr(
        IluPlatform.__mro__[1], "update_block_size_for_backend", classmethod(align_host)
    )
    monkeypatch.setattr(
        IluPlatform,
        "_get_indexer_block_alignment",
        classmethod(lambda cls, config: 128),
    )
    IluPlatform.update_block_size_for_backend(cfg)
    assert get_target_kv_cache_context(cfg).block_size == cache.block_size == 4480
    assert cache.mamba_block_size == 4480
    draft = SimpleNamespace(
        cache_dtype=spec.kv_cache_dtype, block_size=cache.block_size
    )
    assert (
        resolve_draft_cache_config(
            get_target_kv_cache_context(cfg), draft, "shared_cache"
        ).block_size
        == 4480
    )
