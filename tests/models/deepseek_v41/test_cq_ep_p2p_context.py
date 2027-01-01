from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def test_context_ownership_retry_and_teardown(monkeypatch, require_dsv41_kernels):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p, online_eplb

    group_a = SimpleNamespace(cpu_group=object())
    group_b = SimpleNamespace(cpu_group=object())
    device = 0
    monkeypatch.setattr(ep_p2p, "_STATES", {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: device)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)

    def context(group, index):
        ctx = ep_p2p.EpP2PContext.__new__(ep_p2p.EpP2PContext)
        ctx.pg, ctx.dev_idx, ctx.device = group.cpu_group, index, index
        ctx.local_experts, ctx.top_k = 24, 6
        ctx._closed = False
        ctx._alloc_records = []
        return ctx

    a0, a1, b0 = context(group_a, 0), context(group_a, 1), context(group_b, 0)
    create = Mock(side_effect=[None, a0, b0, a1])
    monkeypatch.setattr(ep_p2p.EpP2PContext, "try_create", create)
    get = ep_p2p.get_ep_p2p_context
    monkeypatch.delenv("VLLM_ILU_DSV41_EP_P2P", raising=False)
    assert get(group_a, 24, 6) is None
    assert create.call_count == 0
    monkeypatch.setenv("VLLM_ILU_DSV41_EP_P2P", "1")
    assert get(group_a, 24, 6) is None
    assert get(group_a, 24, 6) is a0
    assert get(group_a, 24, 6) is a0
    assert get(group_b, 24, 6) is b0
    device = 1
    assert get(group_a, 24, 6) is a1
    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: group_a)
    reset_eplb = Mock()
    monkeypatch.setattr(online_eplb, "reset_eplb_state", reset_eplb)
    device = 0
    worker_state = online_eplb.CQWorkerState(
        SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=8))
    )
    device = 1
    worker_state.close()
    reset_eplb.assert_not_called()
    assert a0._closed and not b0._closed and not a1._closed
    device = 0
    assert ep_p2p.cached_context(group_a, 24, 6) is None
    assert ep_p2p.cached_context(group_b, 24, 6) is b0
    assert create.call_count == 4


def test_invalid_world_size_never_allocates(monkeypatch, require_dsv41_kernels):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p

    ops = Mock()
    monkeypatch.setattr(ep_p2p, "load_ep_p2p_ops", lambda world_size: ops)
    for size in (1, 17):
        group = SimpleNamespace(world_size=size, rank_in_group=0)
        assert ep_p2p.EpP2PContext.try_create(group, 24, 6) is None
        with pytest.raises(ValueError, match="world_size"):
            ep_p2p.EpP2PContext(group, 24, 6)
    ops.alloc_cumem_slab.assert_not_called()


@pytest.mark.parametrize(
    "phase", ["veto", "alloc", "import", "table", "register", None]
)
@pytest.mark.parametrize("direct", [True, False])
def test_peer_init_faults_release_each_resource_once(
    monkeypatch, require_dsv41_kernels, phase, direct
):
    import threading
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p

    local = threading.local()

    class Settings:
        @property
        def DSV41_FORCE_COLLECTIVE_EP(self):
            return phase == "veto" and local.rank == 2

    monkeypatch.setattr(ep_p2p, "settings", Settings())
    size = 3
    group = SimpleNamespace(cpu_group=object(), world_size=size)
    barrier = threading.Barrier(size, timeout=5)
    exchange = [None] * size
    zeros = torch.zeros

    def gather(out, value, **kwargs):
        exchange[local.rank] = value
        barrier.wait()
        out[:] = exchange
        barrier.wait()

    register = ep_p2p.atexit.register

    def register_callback(callback):
        if phase == "register" and local.rank == 2:
            raise RuntimeError("register")
        return register(callback)

    monkeypatch.setattr(ep_p2p.atexit, "register", register_callback)
    monkeypatch.setattr(ep_p2p.dist, "all_gather_object", gather)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: local.rank)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda *a, **kw: zeros(*a, **{**kw, "device": "cpu"}),
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.in_the_same_node_as",
        lambda pg: [True] * size,
    )

    acquired = []
    released = []

    def alloc(world, rank):
        if phase == "alloc" and rank == 2:
            raise RuntimeError("alloc")
        rec = (100 + rank, 4096, 200 + rank, 10 + rank)
        acquired.append(rec)
        ptr, sz, handle, fd = rec
        return ptr, fd, sz, handle

    def import_peer(pid, fd, sz, rank):
        if phase == "import" and rank == 2 and fd == 11:
            raise RuntimeError("import")
        ptr = 1000 + 100 * rank + fd
        acquired.append((ptr, sz, ptr + 1000, -1))
        return ptr, ptr + 1000

    def table(*args):
        if phase == "table" and local.rank == 2:
            raise RuntimeError("table")

    ops = SimpleNamespace(
        alloc_cumem_slab=alloc,
        import_cumem_slab=import_peer,
        init_peer_table_from_slabs=table,
        peer_table_bytes=lambda: 10,
        release_cumem_slab=lambda *rec: released.append(rec),
    )
    monkeypatch.setattr(ep_p2p, "load_ep_p2p_ops", lambda world_size: ops)

    def run(rank):
        local.rank = rank
        peer = SimpleNamespace(**vars(group), rank_in_group=rank)
        ctor = ep_p2p.EpP2PContext
        try:
            context = ctor(peer, 24, 6) if direct else ctor.try_create(peer, 24, 6)
        except ep_p2p._PeerInitializationError:
            return False
        if context is None:
            return False
        context.close()
        context.close()
        return True

    with ThreadPoolExecutor(size) as pool:
        assert list(pool.map(run, range(size))) == [phase is None] * size
    assert acquired
    assert Counter(released) == Counter(acquired)


def test_ep8_target_and_draft_paths(require_dsv41_kernels):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.ep_p2p import _ep8_path

    assert _ep8_path(6, 24, "vote6") == "direct"
    assert _ep8_path(6, 96, "vote6") == "relay"
    assert not _ep8_path(6, 96, "")
    assert _ep8_path(3, 20, "") == "direct"
    assert _ep8_path(3, 25, "vote6") == "relay"
    assert _ep8_path(3, 192, "vote6-front") == "relay"
    assert not _ep8_path(3, 25, "")
    assert not _ep8_path(3, 193, "vote6")


def test_draft_shared_relay_teardown_and_relay_allgather(
    monkeypatch, require_dsv41_kernels
):
    from contextlib import nullcontext

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p

    group = SimpleNamespace(cpu_group=object(), world_size=8, rank_in_group=0)
    monkeypatch.setattr(ep_p2p, "_STATES", {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)

    events = []
    ops = SimpleNamespace(
        release_cumem_slab=lambda *rec: events.append(("release", rec)),
        relay_allgather=lambda src, dst, tbl, bank: events.append(("ag", bank)),
    )

    target = ep_p2p.EpP2PContext.__new__(ep_p2p.EpP2PContext)
    target.pg, target.dev_idx, target.device = group.cpu_group, 0, torch.device("cpu")
    target.local_experts, target.top_k = 48, 6
    target.relay_profile = "vote6-front"
    target.direct = None
    target._owns_slabs = True
    target._closed = False
    target._alloc_records = [(1000, 256 << 20, 1, 10)]
    target.slab_bases = [1000 + i for i in range(8)]
    target.slab_bytes = 256 << 20
    target.table_buf = torch.zeros(16, dtype=torch.uint8)
    target.ops = ops
    target.ag_bank_counter = 0

    draft = ep_p2p.EpP2PContext.__new__(ep_p2p.EpP2PContext)
    draft.pg, draft.dev_idx, draft.device = group.cpu_group, 0, torch.device("cpu")
    draft.local_experts, draft.top_k = 16, 3
    draft.relay_profile = "vote6-front"
    draft.direct = None
    draft._owns_slabs = False
    draft._closed = False
    draft._alloc_records = []
    draft.slab_bases = list(target.slab_bases)
    draft.slab_bytes = target.slab_bytes
    draft.ops = ops

    ep_p2p._STATES[(group.cpu_group, 0, 48, 6)] = target
    ep_p2p._STATES[(group.cpu_group, 0, 16, 3)] = draft

    # CPU tensors must cleanly fall back (False) without invoking relay_allgather.
    src_cpu = torch.zeros(16, dtype=torch.int32)
    dst_cpu = torch.zeros((8, 16), dtype=torch.int32)
    assert not ep_p2p.try_relay_allgather(group, src_cpu, dst_cpu)

    # Closing Target first must close the borrowed Draft relay context before releasing slabs.
    target.close()
    assert draft._closed and target._closed
    assert events == [("release", (1000, 256 << 20, 1, 10))]
    assert not ep_p2p._STATES


@pytest.mark.parametrize("cross,profile", [(4, "vote6"), (6, "vote6-front")])
def test_ep8_topology(require_dsv41_kernels, cross, profile):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.ep8_topology import (
        relay_profile,
    )

    links = [[r ^ 1, r ^ 1, r ^ 2, r ^ 2, r ^ cross] for r in range(8)]
    assert relay_profile(links) == profile
    links[3].pop()
    assert not relay_profile(links)


def test_relay_mismatch_is_caught_before_import(require_dsv41_kernels):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p

    ctx = ep_p2p.EpP2PContext.__new__(ep_p2p.EpP2PContext)
    ctx.ops = Mock()
    ctx.relay_profile = "vote6"
    peers = [(i, 1, 256 << 20, "vote6") for i in range(7)]
    peers.append((7, 1, 256 << 20, "vote6-front"))
    with pytest.raises(ValueError, match="differs across ranks"):
        ctx._import_and_init_table(peers)
    ctx.ops.import_cumem_slab.assert_not_called()


def test_target_relay_init_failure_falls_back_to_direct_p2p(
    monkeypatch, require_dsv41_kernels
):
    from contextlib import nullcontext

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p

    group = SimpleNamespace(cpu_group=object(), world_size=8, rank_in_group=0)
    monkeypatch.setattr(ep_p2p, "_STATES", {})
    monkeypatch.setattr(ep_p2p, "_relay_profile", lambda ws: "vote6")
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.in_the_same_node_as",
        lambda pg: [True] * 8,
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    zeros = torch.zeros
    monkeypatch.setattr(
        torch, "zeros", lambda *a, **kw: zeros(*a, **{**kw, "device": "cpu"})
    )

    def fake_all_gather(out, val, group=None):
        out[:] = [val] * 8

    monkeypatch.setattr(ep_p2p.dist, "all_gather_object", fake_all_gather)

    alloc_calls = []
    released = []

    def alloc(world, dev, **kwargs):
        alloc_calls.append(kwargs)
        if kwargs.get("relay"):
            raise TypeError("legacy dsv41_kernels has no relay kwarg")
        return 1000, 10, 4096, 200

    ops = SimpleNamespace(
        alloc_cumem_slab=alloc,
        import_cumem_slab=lambda pid, fd, sz, dev: (2000 + dev, 300),
        init_peer_table_from_slabs=lambda *a, **kw: None,
        peer_table_bytes=lambda: 16,
        release_cumem_slab=lambda *rec: released.append(rec),
    )
    monkeypatch.setattr(ep_p2p, "load_ep_p2p_ops", lambda ws: ops)

    ctx = ep_p2p.EpP2PContext.try_create(group, 48, 6)
    try:
        assert ctx is not None
        assert ctx.relay_profile == ""
        assert ctx.direct is None
        assert alloc_calls == [{"relay": True}, {}]
    finally:
        if ctx is not None:
            ctx.close()
    assert released


@pytest.mark.parametrize("reason", ["no_state", "no_relay_profile", "no_op", "ready"])
def test_sharded_vocab_skips_allocation_when_relay_unavailable(
    default_vllm_config, monkeypatch, require_dsv41_kernels, reason
):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p, sharded_vocab

    group = SimpleNamespace(
        cpu_group=object(),
        world_size=8,
        rank_in_group=0,
        all_gather=Mock(
            side_effect=lambda t, dim=0: t.repeat(8, *([1] * (t.ndim - 1)))
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: group)

    relay_mock = Mock()
    states = {}
    if reason != "no_state":
        ctx = ep_p2p.EpP2PContext.__new__(ep_p2p.EpP2PContext)
        ctx.pg, ctx.dev_idx = group.cpu_group, 0
        ctx.local_experts, ctx.top_k = 48, 6
        ctx.relay_profile = "" if reason == "no_relay_profile" else "vote6"
        ctx.table_buf = torch.zeros(16, dtype=torch.uint8)
        ctx.ag_bank_counter = 0
        ctx.ops = (
            SimpleNamespace()
            if reason == "no_op"
            else SimpleNamespace(relay_allgather=relay_mock)
        )
        states[(group.cpu_group, 0, 48, 6)] = ctx
    monkeypatch.setattr(ep_p2p, "_STATES", states)

    class _FakeCUDA(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    orig_empty = torch.empty
    allocated_shapes = []

    def tracked_empty(*size, **kwargs):
        shape = size[0] if len(size) == 1 and isinstance(size[0], tuple) else size
        allocated_shapes.append(shape)
        return orig_empty(*size, **kwargs).as_subclass(_FakeCUDA)

    monkeypatch.setattr(sharded_vocab.torch, "empty", tracked_empty)
    monkeypatch.setattr(sharded_vocab, "preflight", lambda *a, **kw: True)
    # CPU FakeCUDA tensors must not dispatch into real GPU draft_vocab ops.
    monkeypatch.setattr(sharded_vocab, "_steady_draft_enabled", lambda: False)
    monkeypatch.setattr(
        torch.ops.dsv41_ivcore30,
        "draft_vocab",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("unexpected real draft_vocab op on CPU FakeCUDA")
        ),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.dsv41_ivcore30,
        "draft_vocab_pair",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("unexpected real draft_vocab_pair op on CPU FakeCUDA")
        ),
        raising=False,
    )
    monkeypatch.setattr(
        sharded_vocab.F,
        "linear",
        lambda x, w: torch.zeros((x.shape[0], 16160), dtype=x.dtype),
    )

    class _DummyExact:
        def __init__(self, *a, **kw):
            pass

        def run(self, ids, base):
            return torch.zeros((ids.numel(), 2), dtype=torch.float32).as_subclass(
                _FakeCUDA
            )

    monkeypatch.setattr(sharded_vocab, "ExactShard", _DummyExact)
    monkeypatch.setattr(sharded_vocab, "select", lambda *a, **kw: None)

    head = ParallelLMHead.__new__(ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.quant_method = UnquantizedEmbeddingMethod()
    head.weight = torch.zeros((129280, 5120), dtype=torch.bfloat16).as_subclass(
        _FakeCUDA
    )

    hidden = torch.zeros((10, 5120), dtype=torch.bfloat16).as_subclass(_FakeCUDA)
    input_ids = torch.zeros(8, dtype=torch.int32).as_subclass(_FakeCUDA)
    spec = SimpleNamespace(
        num_speculative_steps=5,
        _d2t_scatter_index=None,
        _draft_vocab=None,
        _anchor_idx=torch.arange(2, dtype=torch.long),
        draft_tokens=torch.empty((2, 5), dtype=torch.int64),
        input_buffers=SimpleNamespace(input_ids=input_ids),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(enable_expert_parallel=True)
        ),
        model=SimpleNamespace(
            lm_head=head,
            logits_processor=LogitsProcessor(129280),
            get_draft_vocab_shard=lambda: (0, 0),
            model=SimpleNamespace(
                norm=lambda x: x,
                markov_head=SimpleNamespace(
                    markov_w1=SimpleNamespace(
                        weight=torch.empty((129280, 256), dtype=torch.bfloat16)
                    )
                ),
            ),
        ),
    )

    allocated_shapes.clear()
    assert sharded_vocab.sample(spec, hidden, 2, sampler=SimpleNamespace()) is True
    if reason == "ready":
        assert relay_mock.call_count == 7
        group.all_gather.assert_not_called()
        assert allocated_shapes == [(80, 5120), (16,), *((128, 2),) * 5]
    else:
        # 1 query + 1 anchor + 5 step pairs = 7 direct group.all_gather calls, zero 8x pre-allocations.
        assert group.all_gather.call_count == 7
        relay_mock.assert_not_called()
        assert not allocated_shapes


@pytest.mark.parametrize("grouped_arity", [9, 10])
@pytest.mark.parametrize("use_panels", [False, True])
def test_draft_direct_p2p_adapts_legacy_and_10arg_grouped_ops(
    monkeypatch, require_dsv41_kernels, grouped_arity, use_panels
):
    from contextlib import nullcontext

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p

    def _make_op_mock(arity: int):
        args = [
            SimpleNamespace(has_default_value=(lambda i=i: i >= 9))
            for i in range(arity)
        ]
        m = Mock()
        m.default = SimpleNamespace(_schema=SimpleNamespace(arguments=args))
        return m

    rows = 16
    n_local = 16
    cap_rows = rows * 3
    group = SimpleNamespace(cpu_group=object(), world_size=8, rank_in_group=0)
    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: group)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(ep_p2p, "_side_stream", lambda dev: Mock())
    monkeypatch.setattr(ep_p2p, "_relay_profile", lambda ws: "")

    class _FakeStreamTensor(torch.Tensor):
        def record_stream(self, stream):
            pass

    def _wrap(t):
        return t.as_subclass(_FakeStreamTensor)

    ctx = ep_p2p.EpP2PContext.__new__(ep_p2p.EpP2PContext)
    ctx.pg, ctx.dev_idx = group.cpu_group, 0
    ctx.local_experts, ctx.top_k = n_local, 3
    ctx.relay_profile = ""
    ctx.direct = None
    ctx.bank_counter = 0
    ctx.dispatch_expand_owner = Mock(
        return_value=(
            _wrap(torch.zeros((cap_rows, 5120), dtype=torch.int8)),
            _wrap(torch.zeros((cap_rows,), dtype=torch.float32)),
            _wrap(torch.zeros((n_local, 2), dtype=torch.int32)),
            _wrap(torch.zeros((cap_rows,), dtype=torch.int64)),
            _wrap(torch.zeros((cap_rows,), dtype=torch.float32)),
            _wrap(torch.zeros((1,), dtype=torch.int32)),
        )
    )
    ctx.dispatch_expand = Mock(
        return_value=(
            _wrap(torch.zeros((cap_rows, 5120), dtype=torch.int8)),
            _wrap(torch.zeros((cap_rows,), dtype=torch.float32)),
            _wrap(torch.zeros((n_local, 2), dtype=torch.int32)),
            _wrap(torch.zeros((rows + 1,), dtype=torch.int32)),
            _wrap(torch.zeros((cap_rows,), dtype=torch.int32)),
            _wrap(torch.zeros((cap_rows,), dtype=torch.float32)),
            _wrap(torch.zeros((1,), dtype=torch.int32)),
        )
    )
    ctx.owner_w2_and_finish = Mock(
        return_value=torch.zeros((rows, 5120), dtype=torch.bfloat16)
    )
    ctx.combine = Mock(return_value=torch.zeros((rows, 5120), dtype=torch.bfloat16))
    monkeypatch.setattr(ep_p2p, "_STATES", {(group.cpu_group, 0, n_local, 3): ctx})

    w13_mock = _make_op_mock(grouped_arity)
    w2_mock = _make_op_mock(grouped_arity)
    fake_routed = SimpleNamespace(
        draft_grouped_w13_16=w13_mock,
        draft_routed_swiglu_2304=Mock(),
        draft_grouped_w2_16=w2_mock,
    )
    monkeypatch.setattr(ep_p2p, "routed_expert", fake_routed)
    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.nn_moe._get_ilu_output_scale",
        lambda layer: 1.0,
    )

    if use_panels:
        w13 = torch.empty((n_local, 9, 5120, 256), dtype=torch.int8, device="meta")
        w2 = torch.empty((n_local, 10, 2304, 256), dtype=torch.int8, device="meta")
    else:
        w13 = torch.empty((n_local, 5120, 2304), dtype=torch.int8, device="meta")
        w2 = torch.empty((n_local, 2304, 2560), dtype=torch.int8, device="meta")

    layer = SimpleNamespace(
        global_num_experts=128,
        local_num_experts=n_local,
        w13_input_scale=None,
        swiglu_limit=10,
        w13_weight=w13,
        w13_weight_scale=torch.zeros((n_local, 4608), dtype=torch.float32),
        w2_weight=w2,
        w2_weight_scale=torch.zeros((n_local, 5120), dtype=torch.float32),
    )
    runner = SimpleNamespace(
        router=SimpleNamespace(top_k=3, capture_fn=None),
        moe_config=SimpleNamespace(
            moe_parallel_config=SimpleNamespace(enable_eplb=False)
        ),
        routed_experts=layer,
        _quant_method=None,
    )
    pkt = _wrap(torch.zeros((rows, 5184), dtype=torch.int8))

    out = ep_p2p.try_run_ep_p2p_moe(runner, pkt, None, None, False, [rows] * 8)
    assert out is not None and tuple(out.shape) == (rows, 5120)
    assert len(w13_mock.call_args.args) == grouped_arity
    if grouped_arity == 10:
        assert w13_mock.call_args.args[-1] == 128
    if use_panels:
        ctx.owner_w2_and_finish.assert_called_once()
        w2_mock.assert_not_called()
    else:
        assert len(w2_mock.call_args.args) == grouped_arity
        if grouped_arity == 10:
            assert w2_mock.call_args.args[-1] == 128
        ctx.combine.assert_called_once()


def test_relay_max_rows_config_and_r4_fallback(
    monkeypatch, stub_dsv41_kernels_ivcore30
):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p, settings

    monkeypatch.setattr(ep_p2p, "ep_comm", SimpleNamespace(relay_max_rows=lambda: 256))
    monkeypatch.delenv("VLLM_ILU_DSV41_EP8_RELAY_MAX_ROWS", raising=False)
    assert ep_p2p._relay_max_rows() == 192
    assert ep_p2p._ep8_path(6, 192, "vote6") == "relay"
    assert ep_p2p._ep8_path(6, 240, "vote6") == ""

    monkeypatch.setenv("VLLM_ILU_DSV41_EP8_RELAY_MAX_ROWS", "256")
    assert settings.VLLM_ILU_DSV41_EP8_RELAY_MAX_ROWS == 256
    assert ep_p2p._relay_max_rows() == 256
    assert ep_p2p._ep8_path(6, 240, "vote6") == "relay"
    assert ep_p2p._ep8_path(6, 252, "vote6") == "relay"
    assert ep_p2p._ep8_path(3, 240, "vote6") == "relay"
    assert ep_p2p._ep8_path(6, 257, "vote6") == ""

    # R4 cross-repo fallback: older ds4.1f-iluvatar without ep_comm.relay_max_rows clamps to 192
    monkeypatch.setattr(ep_p2p, "ep_comm", SimpleNamespace())
    assert ep_p2p._relay_max_rows() == 192
    assert ep_p2p._ep8_path(6, 240, "vote6") == ""


def test_cross_rank_comm_caps_negotiation(stub_dsv41_kernels_ivcore30):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p

    ctx = ep_p2p.EpP2PContext.__new__(ep_p2p.EpP2PContext)
    ctx.disp_max_tok, ctx.owner_max_tok, ctx.relay_max_rows = 192, 192, 256
    # One rank probed a lower DISP (16) and lower relay cap (192).
    ctx._apply_negotiated_caps([(192, 192, 256), (16, 192, 192), (192, 192, 256)])
    assert (ctx.disp_max_tok, ctx.owner_max_tok, ctx.relay_max_rows) == (16, 192, 192)
    assert ep_p2p._ep8_path(6, 240, "vote6", max_rows=ctx.relay_max_rows) == ""
    assert ep_p2p._ep8_path(6, 192, "vote6", max_rows=ctx.relay_max_rows) == "relay"
