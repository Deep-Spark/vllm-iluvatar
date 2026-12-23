# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for companion-plane lifecycle and opt-in PP group policy."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from vllm_iluvatar.config.ilu_kv import resolve_int8_kv_plan
from vllm_iluvatar.models.step5.kv_descriptor import (
    MR_INT8_GQA_STATIC_V,
    MR_INT8_GQA_TOKENWISE_V,
)
from vllm_iluvatar.v1.core.companion_kv import (
    CompanionKVState,
    initialize_companion_kv_atomic,
    plan_companion_planes,
    reserve_companion_plane_memory,
)


def _step5_spec(tag: str, *, num_kv_heads: int = 4, block_size: int = 16):
    return SimpleNamespace(
        cache_dtype_str=tag,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        head_size=192,
        head_size_v=192,
        page_size_bytes=num_kv_heads * block_size * 192,
    )


def _kv_config(specs: dict, num_blocks: int, *, aliased_pair: bool = False):
    """Build a minimal KVCacheConfig stub matching vLLM 0.31 tensor geometry."""
    names = list(specs.keys())
    page_bytes = next(iter(specs.values())).page_size_bytes
    if aliased_pair:
        # layer.0 and layer.1 share slot 0 (same offset=0, block_stride=page_bytes);
        # layer.2 owns a disjoint slot at offset = num_blocks * page_bytes.
        slot_bytes = num_blocks * page_bytes
        total_size = 2 * slot_bytes
        tensors = [
            SimpleNamespace(
                layers=["layer.0.attn"],
                offset=0,
                layer_stride=0,
                block_stride=page_bytes,
                size=total_size,
            ),
            SimpleNamespace(
                layers=["layer.1.attn"],
                offset=0,
                layer_stride=0,
                block_stride=page_bytes,
                size=total_size,
            ),
            SimpleNamespace(
                layers=["layer.2.attn"],
                offset=slot_bytes,
                layer_stride=0,
                block_stride=page_bytes,
                size=total_size,
            ),
        ]
    else:
        slot_bytes = num_blocks * page_bytes
        total_size = len(names) * slot_bytes
        tensors = [
            SimpleNamespace(
                layers=names,
                offset=0,
                layer_stride=slot_bytes,
                block_stride=page_bytes,
                size=total_size,
            )
        ]
    groups = [
        SimpleNamespace(
            layer_names=names,
            kv_cache_spec=SimpleNamespace(kv_cache_specs=specs),
        )
    ]
    return SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=groups,
        kv_cache_tensors=tensors,
    )


def test_companion_plane_planning_dedup_and_budget_reservation():
    # Two layers alias physical slot 0; third layer owns slot 1.
    specs = {
        "layer.0.attn": _step5_spec(
            MR_INT8_GQA_STATIC_V, num_kv_heads=4, block_size=16
        ),
        "layer.1.attn": _step5_spec(
            MR_INT8_GQA_STATIC_V, num_kv_heads=4, block_size=16
        ),
        "layer.2.attn": _step5_spec(
            MR_INT8_GQA_STATIC_V, num_kv_heads=4, block_size=16
        ),
    }
    kv_config = _kv_config(specs, num_blocks=64, aliased_pair=True)
    layout = plan_companion_planes(kv_config)
    # 2 unique physical slots (not 3), each with v_cache (12,288 B) + k_scale (256 B).
    assert len(layout.slots) == 2
    assert layout.layer_to_slot["layer.0.attn"] == layout.layer_to_slot["layer.1.attn"]
    assert layout.layer_to_slot["layer.2.attn"] != layout.layer_to_slot["layer.0.attn"]
    per_slot_bytes = 4 * 16 * 192 + 4 * 16 * 4
    assert layout.nbytes == 64 * 2 * per_slot_bytes

    # Budget reservation deducts companion-plane bytes BEFORE num_blocks selection.
    # Primary K-plane = 2 * 12,288 = 24,576 B/block; companion = 2 * 12,544 = 25,088 B/block.
    # Total = 49,664 B/block. For 100 blocks budget -> exactly 100 blocks!
    k_per_block = 2 * (4 * 16 * 192)
    total_per_block = k_per_block + 2 * per_slot_bytes
    budget = 100 * total_per_block
    seen_budgets: list[int] = []

    def fake_plan(_vllm_cfg, _specs, avail_mem):
        seen_budgets.append(avail_mem[0])
        nb = avail_mem[0] // k_per_block
        return [_kv_config(specs, num_blocks=nb, aliased_pair=True)]

    vllm_cfg = SimpleNamespace(
        kv_transfer_config=None,
        cache_config=SimpleNamespace(num_gpu_blocks_override=None),
    )
    res = reserve_companion_plane_memory(fake_plan, vllm_cfg, [specs], [budget])
    assert res[0].num_blocks == 100
    assert res[0].num_blocks * total_per_block <= budget
    assert len(seen_budgets) == 2 and seen_budgets[1] < budget

    # Unverified KV connector rejected during reservation.
    bad_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector="NixlConnector"),
        cache_config=SimpleNamespace(num_gpu_blocks_override=None),
    )
    with pytest.raises(ValueError, match="kv_transfer_config"):
        reserve_companion_plane_memory(fake_plan, bad_cfg, [specs], [budget])

    # Tokenwise V adds third plane (v_scale = 256 B/slot/block).
    tok_specs = {
        "layer.0.attn": _step5_spec(
            MR_INT8_GQA_TOKENWISE_V, num_kv_heads=4, block_size=16
        )
    }
    tok_layout = plan_companion_planes(_kv_config(tok_specs, num_blocks=10))
    assert tok_layout.nbytes == 10 * 4 * 16 * (192 + 4 + 4)


def test_companion_kv_state_registration_cow_zeroer_cleanup(monkeypatch):
    # Use real CPU torch when installed (container CI); otherwise inject a
    # lightweight synthetic torch stub for bare CPU dev environments.
    if importlib.util.find_spec("torch") is not None:
        device = "cpu"
    else:

        class _FakeTensor:
            def __init__(self, shape, dtype, dev):
                self.shape = tuple(shape)
                self.dtype = dtype
                self.device = dev
                self._contiguous = True

            def is_contiguous(self):
                return self._contiguous

        fake_torch = types.ModuleType("torch")
        for dt in (
            "int8",
            "uint8",
            "float8_e4m3fn",
            "float16",
            "bfloat16",
            "int16",
            "float32",
            "int32",
        ):
            setattr(fake_torch, dt, dt)
        fake_torch.zeros = lambda shape, dtype, device: _FakeTensor(
            shape, dtype, device
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        device = "cuda:0"

    class _FakeLayer:
        def __init__(self):
            self.bound = None
            self.ilu_kv_companion_planes = None

        def bind_companion_kv_caches(self, planes):
            self.bound = planes
            self.ilu_kv_companion_planes = planes

        def clear_companion_kv_caches(self):
            self.bound = None
            self.ilu_kv_companion_planes = None

    l0, l1, l2 = _FakeLayer(), _FakeLayer(), _FakeLayer()
    specs = {
        "layer.0.attn": _step5_spec(
            MR_INT8_GQA_TOKENWISE_V, num_kv_heads=4, block_size=16
        ),
        "layer.1.attn": _step5_spec(
            MR_INT8_GQA_TOKENWISE_V, num_kv_heads=4, block_size=16
        ),
        "layer.2.attn": _step5_spec(
            MR_INT8_GQA_TOKENWISE_V, num_kv_heads=4, block_size=16
        ),
    }
    kv_config = _kv_config(specs, num_blocks=8, aliased_pair=True)
    layout = plan_companion_planes(kv_config)
    fwd_ctx = {"layer.0.attn": l0, "layer.1.attn": l1, "layer.2.attn": l2}

    state = CompanionKVState(layout, device=device, forward_context=fwd_ctx)
    planes = state.all_planes()
    # 2 unique physical slots x 3 planes (v_cache, k_scale, v_scale) = 6 tensors.
    assert len(planes) == 6
    assert [tuple(t.shape) for t in planes[:3]] == [
        (8, 4, 16, 192),
        (8, 4, 16),
        (8, 4, 16),
    ]
    assert all(t.is_contiguous() for t in planes)
    # Aliased layers share identical plane tensors; disjoint layer owns distinct tensors.
    assert l0.bound["v_cache"] is l1.bound["v_cache"]
    assert l0.bound["k_scale"] is l1.bound["k_scale"]
    assert l0.bound["v_scale"] is l1.bound["v_scale"]
    assert l2.bound["v_cache"] is not l0.bound["v_cache"]

    # Registering onto normal V2 GPUModelRunner extends runner.kv_caches (native V2 COW)
    # and extends kv_block_zeroer with the exact same contiguous tensors.
    zeroer_calls: list[tuple] = []
    fake_zeroer = SimpleNamespace(name="zeroer", _meta="orig_meta")
    runner = SimpleNamespace(
        kv_caches=["existing_k_plane"], kv_block_zeroer=fake_zeroer
    )

    def _extend_zeroer(z, nb, extra):
        zeroer_calls.append((z, nb, tuple(extra)))
        z._meta = ("extended_meta", nb, len(tuple(extra)))

    state.register_with_runner(runner, extend_zeroer_fn=_extend_zeroer)
    assert runner.kv_caches == ["existing_k_plane", *planes]
    assert zeroer_calls == [(fake_zeroer, 8, planes)]
    assert fake_zeroer._meta == ("extended_meta", 8, 6)

    # Double registration fails fast without duplicating planes.
    with pytest.raises(RuntimeError, match="already registered"):
        state.register_with_runner(runner, extend_zeroer_fn=_extend_zeroer)
    assert len(runner.kv_caches) == 1 + len(planes)

    # Cleanup atomically undoes runner.kv_caches, zeroer._meta, and layer bindings.
    state.release()
    assert state.all_planes() == ()
    assert runner.kv_caches == ["existing_k_plane"]
    assert fake_zeroer._meta == "orig_meta"
    assert l0.bound is None and l1.bound is None and l2.bound is None


def test_companion_single_backing_o_slots_and_atomic_rollback_retry(monkeypatch):
    # 1. Single-backing precondition rejects distinct tensor sizes & distinct buffer IDs.
    specs = {
        "layer.0.attn": _step5_spec(
            MR_INT8_GQA_STATIC_V, num_kv_heads=4, block_size=16
        ),
        "layer.1.attn": _step5_spec(
            MR_INT8_GQA_STATIC_V, num_kv_heads=4, block_size=16
        ),
    }
    page = 4 * 16 * 192
    bad_sizes_cfg = SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=list(specs),
                kv_cache_spec=SimpleNamespace(kv_cache_specs=specs),
            )
        ],
        kv_cache_tensors=[
            SimpleNamespace(
                layers=["layer.0.attn"],
                offset=0,
                layer_stride=0,
                block_stride=page,
                size=8 * page,
            ),
            SimpleNamespace(
                layers=["layer.1.attn"],
                offset=0,
                layer_stride=0,
                block_stride=page,
                size=16 * page,
            ),
        ],
    )
    with pytest.raises(ValueError, match="single shared backing allocation"):
        plan_companion_planes(bad_sizes_cfg)

    bad_buf_id_cfg = SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=bad_sizes_cfg.kv_cache_groups,
        kv_cache_tensors=[
            SimpleNamespace(
                layers=["layer.0.attn"],
                offset=0,
                layer_stride=0,
                block_stride=page,
                size=8 * page,
                shared_by="buf_a",
            ),
            SimpleNamespace(
                layers=["layer.1.attn"],
                offset=0,
                layer_stride=0,
                block_stride=page,
                size=8 * page,
                shared_by="buf_b",
            ),
        ],
    )
    with pytest.raises(ValueError, match="independent backing buffers"):
        plan_companion_planes(bad_buf_id_cfg)

    # 2. O(slots) validation handles huge num_blocks (100,000) instantly on BLNHC
    #    and catches partial overlap without iterating num_blocks.
    blnhc_ok = SimpleNamespace(
        num_blocks=100_000,
        kv_cache_groups=bad_sizes_cfg.kv_cache_groups,
        kv_cache_tensors=[
            SimpleNamespace(
                layers=["layer.0.attn", "layer.1.attn"],
                offset=0,
                layer_stride=page,
                block_stride=2 * page,
                size=100_000 * 2 * page,
            )
        ],
    )
    layout_big = plan_companion_planes(blnhc_ok)
    assert len(layout_big.slots) == 2

    blnhc_overlap = SimpleNamespace(
        num_blocks=100_000,
        kv_cache_groups=bad_sizes_cfg.kv_cache_groups,
        kv_cache_tensors=[
            SimpleNamespace(
                layers=["layer.0.attn", "layer.1.attn"],
                offset=0,
                layer_stride=page // 2,
                block_stride=2 * page,
                size=100_000 * 2 * page,
            )
        ],
    )
    with pytest.raises(ValueError, match="partial aliases"):
        plan_companion_planes(blnhc_overlap)

    # 3. Atomic rollback on failure (missing zeroer, zeroer error, post-init error)
    #    followed by clean retry with zero duplicate planes or stale addresses.
    if importlib.util.find_spec("torch") is not None:
        device = "cpu"
    else:

        class _FakeTensor:
            def __init__(self, shape, dtype, dev):
                self.shape = tuple(shape)
                self.dtype = dtype
                self.device = dev

            def is_contiguous(self):
                return True

            def data_ptr(self):
                return id(self)

        fake_torch = types.ModuleType("torch")
        for dt in (
            "int8",
            "uint8",
            "float8_e4m3fn",
            "float16",
            "bfloat16",
            "int16",
            "float32",
            "int32",
        ):
            setattr(fake_torch, dt, dt)
        fake_torch.zeros = lambda shape, dtype, device: _FakeTensor(
            shape, dtype, device
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        device = "cuda:0"

    class _Layer:
        def __init__(self):
            self.ilu_kv_companion_planes = None

        def bind_companion_kv_caches(self, planes):
            self.ilu_kv_companion_planes = planes

        def clear_companion_kv_caches(self):
            self.ilu_kv_companion_planes = None

    l0, l1 = _Layer(), _Layer()
    fwd_ctx = {"layer.0.attn": l0, "layer.1.attn": l1}
    kv_cfg = _kv_config(specs, num_blocks=4, aliased_pair=False)
    vllm_cfg = SimpleNamespace(
        use_v2_model_runner=True,
        kv_transfer_config=None,
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(num_gpu_blocks_override=None),
    )

    # 3a. Budget failure happens BEFORE any allocation or layer/runner mutation.
    runner_no_mut = SimpleNamespace(
        kv_caches=["base"], kv_block_zeroer=SimpleNamespace(_meta="orig")
    )
    primary_called = False

    def _primary():
        nonlocal primary_called
        primary_called = True

    with pytest.raises(ValueError, match="exceeds its profiled budget"):
        initialize_companion_kv_atomic(
            kv_cfg,
            vllm_config=vllm_cfg,
            model_runner=runner_no_mut,
            device=device,
            forward_context=fwd_ctx,
            init_primary=_primary,
            available_memory=1024,
        )
    assert primary_called is False
    assert l0.ilu_kv_companion_planes is None and l1.ilu_kv_companion_planes is None
    assert runner_no_mut.kv_caches == ["base"]

    # 3b. Missing zeroer fails explicitly and rolls back layer bindings & runner.kv_caches.
    runner_no_zeroer = SimpleNamespace(kv_caches=["base"], kv_block_zeroer=None)
    with pytest.raises(RuntimeError, match="kv_block_zeroer"):
        initialize_companion_kv_atomic(
            kv_cfg,
            vllm_config=vllm_cfg,
            model_runner=runner_no_zeroer,
            device=device,
            forward_context=fwd_ctx,
            init_primary=lambda: None,
        )
    assert l0.ilu_kv_companion_planes is None and l1.ilu_kv_companion_planes is None
    assert runner_no_zeroer.kv_caches == ["base"]

    # 3c. Injected zeroer failure rolls back runner.kv_caches, zeroer._meta, & layers.
    zeroer = SimpleNamespace(_meta="orig_meta")
    runner = SimpleNamespace(kv_caches=["base"], kv_block_zeroer=zeroer)

    def _boom_zeroer(z, _nb, _planes):
        z._meta = "corrupted_partial_meta"
        raise RuntimeError("injected zeroer failure")

    original_caches = runner.kv_caches
    primary_view = object()
    l0.kv_cache = primary_view

    def _init_primary():
        runner.kv_caches.append("indexer-sidecar")
        runner.kv_caches = ["new-primary"]
        runner.kv_cache_config = kv_cfg
        l0.kv_cache = object()
        l1.kv_cache = object()

    with pytest.raises(RuntimeError, match="injected zeroer failure"):
        initialize_companion_kv_atomic(
            kv_cfg,
            vllm_config=vllm_cfg,
            model_runner=runner,
            device=device,
            forward_context=fwd_ctx,
            init_primary=_init_primary,
            extend_zeroer_fn=_boom_zeroer,
        )
    assert runner.kv_caches is original_caches
    assert runner.kv_caches == ["base"]
    assert l0.kv_cache is primary_view and not hasattr(l1, "kv_cache")
    assert not hasattr(runner, "kv_cache_config")
    assert zeroer._meta == "orig_meta"
    assert l0.ilu_kv_companion_planes is None and l1.ilu_kv_companion_planes is None

    def _half_bind(planes):
        l1.ilu_kv_companion_planes = planes
        raise RuntimeError("binding interrupted")

    l1.bind_companion_kv_caches = _half_bind
    try:
        with pytest.raises(RuntimeError, match="binding interrupted"):
            initialize_companion_kv_atomic(
                kv_cfg,
                vllm_config=vllm_cfg,
                model_runner=runner,
                device=device,
                forward_context=fwd_ctx,
                init_primary=_init_primary,
            )
        assert l0.ilu_kv_companion_planes is None
        assert l1.ilu_kv_companion_planes is None
        assert l0.kv_cache is primary_view and runner.kv_caches == ["base"]
    finally:
        del l1.bind_companion_kv_caches

    # 3d. Retry after failure succeeds cleanly with exact unique planes and zero duplicates.
    def _ok_zeroer(z, nb, planes):
        z._meta = ("ok_meta", nb, tuple(id(p) for p in planes))

    def _fail_warmup():
        assert len(runner.kv_caches) == 5
        raise RuntimeError("warmup interrupted")

    with pytest.raises(RuntimeError, match="warmup interrupted"):
        initialize_companion_kv_atomic(
            kv_cfg,
            vllm_config=vllm_cfg,
            model_runner=runner,
            device=device,
            forward_context=fwd_ctx,
            init_primary=_init_primary,
            finalize=_fail_warmup,
            extend_zeroer_fn=_ok_zeroer,
        )
    assert runner.kv_caches is original_caches and runner.kv_caches == ["base"]
    assert l0.kv_cache is primary_view and not hasattr(l1, "kv_cache")
    assert zeroer._meta == "orig_meta"

    state, _ = initialize_companion_kv_atomic(
        kv_cfg,
        vllm_config=vllm_cfg,
        model_runner=runner,
        device=device,
        forward_context=fwd_ctx,
        init_primary=lambda: None,
        extend_zeroer_fn=_ok_zeroer,
    )
    assert state is not None
    expected_planes = state.all_planes()
    assert len(expected_planes) == 4  # 2 slots x (v_cache, k_scale)
    assert runner.kv_caches == ["base", *expected_planes]
    assert len({id(x) for x in runner.kv_caches}) == 1 + len(expected_planes)
    assert zeroer._meta == ("ok_meta", 4, tuple(id(p) for p in expected_planes))

    # Release restores runner & zeroer cleanly so a second init also works cleanly.
    state.release()
    assert runner.kv_caches == ["base"]
    assert zeroer._meta == "orig_meta"
    assert l0.ilu_kv_companion_planes is None and l1.ilu_kv_companion_planes is None


def _load_apply_pp_circular_group_policy(monkeypatch):
    """Import apply_pp_circular_group_policy using real vllm when available or
    lightweight CPU stubs when vllm is not installed."""
    if importlib.util.find_spec("vllm") is not None:
        import torch
        from vllm.v1.kv_cache_interface import (
            CircularBufferSpec,
            KVCacheGroupSpec,
            MLAAttentionSpec,
            UniformTypeKVCacheSpecs,
        )

        from vllm_iluvatar.v1.core.companion_kv_specs import (
            TaggedCircularBufferSpec,
        )
        from vllm_iluvatar.v1.core.kv_cache_utils import apply_pp_circular_group_policy

        def _make_mla(page_size_bytes: int):
            return MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=512,
                dtype=torch.uint8,
                state_content_bytes=page_size_bytes // 64,
            )

        def _make_circ(page_size_bytes: int, kv_cache_grouping_role: str | None = None):
            if kv_cache_grouping_role:
                return TaggedCircularBufferSpec(
                    block_size=8,
                    num_kv_heads=1,
                    head_size=page_size_bytes // (8 * 4),
                    head_size_v=0,
                    dtype=torch.float32,
                    kv_cache_grouping_role=kv_cache_grouping_role,
                )
            return CircularBufferSpec(
                block_size=8,
                num_kv_heads=1,
                head_size=page_size_bytes // (8 * 4),
                head_size_v=0,
                dtype=torch.float32,
            )

        def _make_group(layer_names, kv_cache_spec, extra_tag="preserved"):
            del extra_tag
            return KVCacheGroupSpec(
                layer_names=layer_names, kv_cache_spec=kv_cache_spec
            )

        return (
            apply_pp_circular_group_policy,
            _make_circ,
            _make_mla,
            UniformTypeKVCacheSpecs,
            _make_group,
            False,
        )

    @dataclass(frozen=True)
    class _CircularBufferSpec:
        page_size_bytes: int
        block_size: int = 8
        kv_cache_grouping_role: str | None = None

    @dataclass(frozen=True)
    class _MLASpec:
        page_size_bytes: int
        block_size: int = 64

    @dataclass(frozen=True)
    class _UniformSpecs:
        block_size: int
        kv_cache_specs: dict

        @property
        def first_spec(self):
            return next(iter(self.kv_cache_specs.values()))

        @classmethod
        def from_specs(cls, mapping):
            first = next(iter(mapping.values()))
            return cls(block_size=first.block_size, kv_cache_specs=dict(mapping))

    @dataclass(frozen=True)
    class _GroupSpec:
        layer_names: list[str]
        kv_cache_spec: object
        extra_tag: str = "preserved"

    if "vllm.v1.core.kv_cache_utils" not in sys.modules:
        # Install minimal stubs so kv_cache_utils.py can be imported cleanly on CPU.
        def _stub_mod(name, **attrs):
            m = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(m, k, v)
            monkeypatch.setitem(sys.modules, name, m)
            return m

        _stub_mod("torch")
        _stub_mod("vllm")
        _stub_mod("vllm.config", VllmConfig=object)
        _stub_mod(
            "vllm.envs",
            VLLM_ILU_FLASH_ATTN_QUANT_TYPE="",
            VLLM_ILU_MLA_ATTN_QUANT_TYPE="",
        )
        _stub_mod(
            "vllm.logger",
            init_logger=lambda _n: SimpleNamespace(
                info=lambda *a, **k: None,
                debug=lambda *a, **k: None,
                warning=lambda *a, **k: None,
            ),
        )
        _stub_mod("vllm.v1")
        _stub_mod("vllm.v1.core")
        _stub_mod(
            "vllm.v1.core.kv_cache_utils",
            get_kv_cache_config_from_groups=lambda *a, **k: None,
            _get_kv_cache_bytes_per_block=lambda *a, **k: 0,
            _pool_bytes_per_block=lambda *a, **k: 0,
            compute_layout_strides=lambda *a, **k: None,
            may_override_num_blocks=lambda *a, **k: None,
        )
        _stub_mod(
            "vllm.v1.kv_cache_interface",
            CircularBufferSpec=_CircularBufferSpec,
            FullAttentionSpec=type("FullAttentionSpec", (), {}),
            KVCacheConfig=object,
            KVCacheGroupSpec=_GroupSpec,
            KVCacheSpec=object,
            KVCacheTensor=object,
            MLAAttentionSpec=_MLASpec,
            SlidingWindowMLASpec=type("SlidingWindowMLASpec", (), {}),
            SlidingWindowSpec=type("SlidingWindowSpec", (), {}),
            UniformTypeKVCacheSpecs=_UniformSpecs,
        )
        for wire_mod, attrs in [
            (
                "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl.fp8_layout",
                {
                    "FP8_WIRE_SCRATCH_BUFFER_COUNT": 2,
                    "build_fp8_ds_mla_wire_config": lambda *a, **k: None,
                    "get_fp8_ds_mla_wire_groups": lambda *a, **k: [],
                    "get_fp8_wire_scratch_blocks": lambda *a, **k: 0,
                    "packed_bytes_per_block": lambda *a, **k: 0,
                    "use_fp8_ds_mla_wire_staging": lambda *a, **k: False,
                },
            ),
            (
                "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.wire_layout",
                {
                    "build_wire_config": lambda *a, **k: None,
                    "get_wire_groups": lambda *a, **k: [],
                    "use_host_staging_wire": lambda *a, **k: False,
                    "wire_scratch_bytes": lambda *a, **k: 0,
                },
            ),
        ]:
            _stub_mod(wire_mod, **attrs)
        monkeypatch.delitem(
            sys.modules, "vllm_iluvatar.v1.core.kv_cache_utils", raising=False
        )

    mod = importlib.import_module("vllm_iluvatar.v1.core.kv_cache_utils")
    return (
        mod.apply_pp_circular_group_policy,
        _CircularBufferSpec,
        _MLASpec,
        _UniformSpecs,
        _GroupSpec,
        True,
    )


def test_pp_circular_group_policy_dsv41_int8_pp2_and_negative_controls(monkeypatch):
    (
        apply_policy,
        CircularSpec,
        MLASpec,
        UniformSpecs,
        GroupSpec,
        has_extra_tag,
    ) = _load_apply_pp_circular_group_policy(monkeypatch)

    # Construct 16 global groups mirroring DSV4.1 PP2 geometry:
    # - 15 non-circular groups whose PP0 max is 80,256 B and PP1 max is 74,240 B
    # - 1 CircularBufferSpec compressor group with 3 PP0 layers (3 * 32,768 = 98,304 B)
    pp0_layers: set[str] = set()
    pp1_layers: set[str] = set()
    groups = []

    # Group 0: anchors PP0 at 80,256 B and PP1 at 74,240 B.
    g0_specs = {
        "model.layers.0.attn.swa_cache": MLASpec(page_size_bytes=80256),
        "model.layers.20.attn.swa_cache": MLASpec(page_size_bytes=74240),
    }
    pp0_layers.add("model.layers.0.attn.swa_cache")
    pp1_layers.add("model.layers.20.attn.swa_cache")
    groups.append(
        GroupSpec(
            layer_names=list(g0_specs),
            kv_cache_spec=UniformSpecs.from_specs(g0_specs),
            extra_tag="g0",
        )
    )

    # Groups 1..14: 14 smaller non-circular groups.
    for i in range(1, 15):
        l_pp0 = f"model.layers.{i}.attn"
        l_pp1 = f"model.layers.{20 + i}.attn"
        pp0_layers.add(l_pp0)
        pp1_layers.add(l_pp1)
        sp = {
            l_pp0: MLASpec(page_size_bytes=37120),
            l_pp1: MLASpec(page_size_bytes=37120),
        }
        groups.append(
            GroupSpec(
                layer_names=list(sp),
                kv_cache_spec=UniformSpecs.from_specs(sp),
                extra_tag=f"g{i}",
            )
        )

    # Group 15: 3 compressor rings owned on PP0 (3 * 32,768 = 98,304 B > 80,256 B)
    # explicitly declaring kv_cache_grouping_role="compressor_ring".
    ring_names = [
        "model.layers.2.attn.compressor.state_cache",
        "model.layers.8.attn.compressor.state_cache",
        "model.layers.14.attn.compressor.state_cache",
    ]
    ring_specs = {
        name: CircularSpec(
            page_size_bytes=32768, kv_cache_grouping_role="compressor_ring"
        )
        for name in ring_names
    }
    pp0_layers.update(ring_names)
    groups.append(
        GroupSpec(
            layer_names=ring_names,
            kv_cache_spec=UniformSpecs.from_specs(ring_specs),
            extra_tag="rings_meta",
        )
    )
    assert len(groups) == 16

    worker_sets = (frozenset(pp0_layers), frozenset(pp1_layers))

    def _cfg(cache_dtype: str, pp_size: int, is_block_outermost: bool):
        c = SimpleNamespace(
            model_config=SimpleNamespace(
                architectures=["DeepseekV41ForCausalLM"],
                architecture="DeepseekV41ForCausalLM",
                dtype="bfloat16",
                hf_config=SimpleNamespace(architectures=["DeepseekV41ForCausalLM"]),
            ),
            cache_config=SimpleNamespace(
                cache_dtype=cache_dtype,
                block_size=64,
                get_resolved_kv_cache_layout=lambda: SimpleNamespace(
                    name="BLNHC" if is_block_outermost else "LBNHC",
                    is_block_outermost=is_block_outermost,
                ),
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=pp_size,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            kv_transfer_config=None,
            additional_config=None,
        )
        resolve_int8_kv_plan(c)
        return c

    def _stage_stride(out_groups, stage_set):
        return max(
            sum(
                g.kv_cache_spec.kv_cache_specs[name].page_size_bytes
                for name in g.layer_names
                if name in stage_set
            )
            for g in out_groups
        )

    # 1. DSV4.1 INT8 PP2 BLNHC: splits 16 -> 18, PP0 98,304 -> 80,256 B, PP1 74,240 B,
    #    and preserves extra group metadata via dataclasses.replace in original order.
    assert _stage_stride(groups, worker_sets[0]) == 98304
    split = apply_policy(
        _cfg("int8", pp_size=2, is_block_outermost=True), groups, worker_sets
    )
    assert len(split) == 18
    assert [g.layer_names for g in split[-3:]] == [[n] for n in ring_names]
    if has_extra_tag:
        assert [g.extra_tag for g in split[-3:]] == ["rings_meta"] * 3
    assert _stage_stride(split, worker_sets[0]) == 80256
    assert _stage_stride(split, worker_sets[1]) == 74240

    # 2. Negative control: BF16 / FP8 NEVER splits even on PP2 BLNHC.
    for non_int8 in ("bfloat16", "fp8_e4m3"):
        out = apply_policy(
            _cfg(non_int8, pp_size=2, is_block_outermost=True), groups, worker_sets
        )
        assert len(out) == 16 and out == groups

    # 3. Negative control: PP=1 INT8 NEVER splits.
    out_pp1 = apply_policy(
        _cfg("int8", pp_size=1, is_block_outermost=True),
        groups,
        (frozenset(pp0_layers | pp1_layers),),
    )
    assert len(out_pp1) == 16 and out_pp1 == groups

    # 4. A conflicting resolved layout fails before projecting PP groups.
    with pytest.raises(ValueError, match="requires BLNHC"):
        apply_policy(
            _cfg("int8", pp_size=2, is_block_outermost=False), groups, worker_sets
        )

    # 5. Negative control: circular buffer WITHOUT declared kv_cache_grouping_role
    #    NEVER splits, even if the layer name contains '.compressor.'.
    untagged_groups = groups[:-1] + [
        GroupSpec(
            layer_names=ring_names,
            kv_cache_spec=UniformSpecs.from_specs(
                {n: CircularSpec(page_size_bytes=32768) for n in ring_names}
            ),
            extra_tag="untagged_compressor",
        )
    ]
    out_untagged = apply_policy(
        _cfg("int8", pp_size=2, is_block_outermost=True), untagged_groups, worker_sets
    )
    assert len(out_untagged) == 16 and out_untagged == untagged_groups
