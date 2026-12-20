"""Causal decode (including CUDA-graph padded batches) on CQ may reuse SWA metadata."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from tests.conftest import requires_corex30
from vllm_iluvatar.models.deepseek_v41.model_state import IluDeepseekV41ModelState
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.model_state import CQModelState


@pytest.fixture
def decode(monkeypatch):
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import swa_groups

    batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=2,
        num_tokens=12,
        num_tokens_after_padding=12,
        is_prefilling_np=np.zeros(2, dtype=bool),
        max_query_len=None,
        num_scheduled_tokens=np.array([6, 6]),
        query_start_loc_np=np.array([0, 6, 12]),
        query_start_loc=torch.tensor([0, 6, 12]),
        seq_lens=torch.tensor([25, 30]),
        fast_prefill=None,
        prompt_lens=None,
        dcp_local_seq_lens=None,
        dcp_local_seq_lens_cpu_upper_bound=None,
    )
    state = object.__new__(CQModelState)
    state._replay = (0, None)
    state.supports_mm_inputs = True
    state.encoder_cache = None
    groups = []
    parent = Mock(return_value={"fallback": True})
    monkeypatch.setattr(IluDeepseekV41ModelState, "prepare_attn", parent)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    planner = Mock()
    planner.return_value.run.return_value = {"selected": True}
    monkeypatch.setattr(swa_groups, "DecodeGroups", planner)
    args = (batch, CUDAGraphMode.FULL, (), torch.empty((0, 12)), groups, object())
    return state, args, parent, planner


@requires_corex30
def test_stable_uniform_decode(decode):
    state, args, parent, planner = decode
    assert state.prepare_attn(*args) == {"selected": True}
    parent.assert_not_called()
    assert planner.call_args.kwargs["single_member_only"]
    build, frame = planner.return_value.run.call_args.args
    assert frame["max_query_len"] == 6
    kept = [["anchor"]]
    assert build(attn_groups=kept) == {"fallback": True}
    assert parent.call_args.args[4] is kept


@requires_corex30
def test_padded_cudagraph_decode(decode):
    state, args, parent, planner = decode
    batch = args[0]
    batch.num_reqs = 2
    batch.num_reqs_after_padding = 4
    batch.num_tokens = 10
    batch.num_tokens_after_padding = 15
    batch.max_query_len = 5
    batch.num_scheduled_tokens = np.array([5, 5])
    batch.query_start_loc_np = np.array([0, 5, 10, 10, 10], dtype=np.int32)
    batch.query_start_loc = torch.tensor([0, 5, 10, 10, 10], dtype=torch.int32)
    batch.seq_lens = torch.tensor([25, 30, 0, 0], dtype=torch.int32)
    assert state.prepare_attn(*args) == {"selected": True}
    parent.assert_not_called()
    _, frame = planner.return_value.run.call_args.args
    assert frame["num_reqs"] == 4
    assert frame["num_tokens"] == 15
    assert frame["pure_decode"] is True


@requires_corex30
@pytest.mark.parametrize(
    "reason",
    [
        "shrunk_padding",
        "prefill",
        "exceeds_max_query",
        "capture",
        "ubatch",
        "mixed_metadata",
        "rswa",
        "dcp",
        "fast_prefill",
        "mm_prefix",
        "prefix_state",
        "no_replay_state",
    ],
)
def test_other_preparation_runs_parent(decode, reason):
    state, args, parent, planner = decode
    batch = args[0]
    kwargs = {}
    if reason == "shrunk_padding":
        batch.num_tokens_after_padding -= 1
    elif reason == "prefill":
        batch.is_prefilling_np[1] = True
    elif reason == "exceeds_max_query":
        batch.max_query_len = 5
        batch.query_start_loc_np[1] = 7
    elif reason == "capture":
        kwargs["for_capture"] = True
    elif reason == "ubatch":
        kwargs["ubatch_idx"] = 1
    elif reason == "mixed_metadata":
        kwargs["model_specific_attn_metadata"] = object()
    elif reason == "rswa":
        batch.prompt_lens = object()
    elif reason == "dcp":
        batch.dcp_local_seq_lens = object()
    elif reason == "fast_prefill":
        batch.fast_prefill = object()
    elif reason == "mm_prefix":
        state.encoder_cache = object()
        state.model_config = SimpleNamespace(is_mm_prefix_lm=True)
    elif reason == "prefix_state":
        state.prefix_state = object()
    else:
        state._replay = None
    assert state.prepare_attn(*args, **kwargs) == {"fallback": True}
    assert parent.call_args.args[4] is args[4]
    planner.assert_not_called()


@requires_corex30
def test_mixed_window_groups_cache_hit_and_replay():
    pytest.importorskip("dsv41_kernels.ivcore30")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for NativeRefresh replay")
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import swa_groups

    dev = torch.device("cuda")

    class DummyBuilder:
        def __init__(self, window_size: int):
            self.block_size = 64
            self.window_size = window_size
            self.decode_threshold = 1
            self._valid_slots = torch.zeros((2,), dtype=torch.int64, device=dev)
            self.is_valid_token = torch.zeros((2,), dtype=torch.bool, device=dev)
            self.decode_swa_indices = torch.full(
                (2, window_size), -1, dtype=torch.int32, device=dev
            )
            self.decode_swa_lens = torch.zeros((4,), dtype=torch.int32, device=dev)
            self.no_replay_start = torch.zeros((2,), dtype=torch.int32, device=dev)

    b0 = DummyBuilder(128)
    b1 = DummyBuilder(128)
    b2 = DummyBuilder(256)

    def make_group(name: str, builder: DummyBuilder):
        return SimpleNamespace(
            layer_names=[name],
            get_metadata_builder=lambda _idx, b=builder: b,
        )

    groups = [
        [make_group("layer.0", b0)],
        [make_group("layer.1", b1)],
        [make_group("layer.2", b2)],
    ]
    replayed = []
    dg = swa_groups.DecodeGroups(
        groups,
        (DummyBuilder,),
        single_member_only=True,
        on_first_replay=lambda: replayed.append(True),
    )

    qsl_cpu = torch.tensor([0, 1, 2], dtype=torch.int32)
    qsl_gpu = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    seq_gpu = torch.tensor([160, 100], dtype=torch.int32, device=dev)
    slot_mappings = torch.tensor(
        [[64, 128], [64, 128], [64, 128]], dtype=torch.int64, device=dev
    )
    block_tables = tuple(
        torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32, device=dev)
        for _ in range(3)
    )
    req_indices = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    kv_cfg = object()

    built_layers = []

    def original(**kw):
        out = {}
        for i, row in enumerate(kw["attn_groups"]):
            for g in row:
                b = g.get_metadata_builder(0)
                name = g.layer_names[0]
                built_layers.append(name)
                out[name] = SimpleNamespace(
                    causal=True,
                    num_decodes=kw["num_reqs"],
                    num_prefills=0,
                    num_decode_tokens=kw["num_tokens"],
                    query_start_loc=kw["query_start_loc_gpu"],
                    seq_lens=kw["seq_lens"],
                    token_to_req_indices=req_indices,
                    slot_mapping=b._valid_slots,
                    is_valid_token=b.is_valid_token,
                    block_table=kw["block_tables"][i],
                    replay_start=b.no_replay_start,
                    query_start_loc_cpu=kw["query_start_loc_cpu"],
                    flashinfer_sparse_index_cache={},
                )
        return out

    frame = dict(
        num_reqs=2,
        num_tokens=2,
        max_query_len=1,
        query_start_loc_cpu=qsl_cpu,
        query_start_loc_gpu=qsl_gpu,
        seq_lens=seq_gpu,
        slot_mappings=slot_mappings,
        block_tables=block_tables,
        attn_groups=groups,
        kv_cache_config=kv_cfg,
        model_specific_attn_metadata=None,
    )

    # Step 1: cache miss -> records NativeRefresh plan with mixed windows (width == 0)
    res1 = dg.run(original, frame)
    assert set(res1) == {"layer.0", "layer.1", "layer.2"}
    assert dg.plans[(2, 2)][1].width == 0
    assert not replayed

    # Step 2: mutate seq_lens in-place to [200, 90] and poison decode_swa_lens before replay
    seq_gpu.copy_(torch.tensor([200, 90], dtype=torch.int32, device=dev))
    b1.decode_swa_lens.fill_(-99)
    b2.decode_swa_lens.fill_(-99)
    built_layers.clear()

    res2 = dg.run(original, frame)
    torch.cuda.synchronize()
    assert replayed == [True]
    assert built_layers == ["layer.0"]
    assert set(res2) == {"layer.0", "layer.1", "layer.2"}
    assert b1.decode_swa_lens[:2].cpu().tolist() == [128, 90]
    assert b2.decode_swa_lens[:2].cpu().tolist() == [200, 90]
    assert b1.decode_swa_lens[2:].cpu().tolist() == [0, 0]
    assert b2.decode_swa_lens[2:].cpu().tolist() == [0, 0]


@requires_corex30
def test_padded_pure_decode_replay_and_stale_replay_isolation():
    pytest.importorskip("dsv41_kernels.ivcore30")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for NativeRefresh replay")
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import swa_groups

    dev = torch.device("cuda")
    n_pad, t_pad, q = 4, 15, 5

    class DummyBuilder:
        def __init__(self, window_size: int):
            self.block_size = 64
            self.window_size = window_size
            self.decode_threshold = 5
            self._valid_slots = torch.full((t_pad,), -1, dtype=torch.int64, device=dev)
            self.is_valid_token = torch.zeros((t_pad,), dtype=torch.bool, device=dev)
            self.decode_swa_indices = torch.full(
                (t_pad, window_size), -1, dtype=torch.int32, device=dev
            )
            self.decode_swa_lens = torch.zeros(
                (t_pad + 4,), dtype=torch.int32, device=dev
            )
            self.no_replay_start = torch.zeros(
                (n_pad + 2,), dtype=torch.int32, device=dev
            )
            self._replay_start_buffer = torch.zeros(
                (n_pad + 2,), dtype=torch.int32, device=dev
            )

    b0 = DummyBuilder(128)
    b1 = DummyBuilder(128)
    b2 = DummyBuilder(256)

    def make_group(name, builder):
        g = SimpleNamespace(layer_names=[name])
        g.get_metadata_builder = lambda _idx=0: builder
        return [g]

    groups = [
        make_group("layer.0", b0),
        make_group("layer.1", b1),
        make_group("layer.2", b2),
    ]
    replayed = []
    dg = swa_groups.DecodeGroups(
        groups,
        (DummyBuilder,),
        single_member_only=True,
        on_first_replay=lambda: replayed.append(True),
    )

    # 2 real reqs of 5 tokens + 2 zero-len padded reqs; tokens 10..14 are padded (-1)
    qsl_cpu = torch.tensor([0, 5, 10, 10, 10], dtype=torch.int32)
    qsl_gpu = qsl_cpu.to(dev)
    seq_gpu = torch.tensor([80, 150, 0, 0], dtype=torch.int32, device=dev)
    req_indices = torch.tensor(
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=torch.int32, device=dev
    )
    slots_row = torch.tensor(
        [64, 65, 66, 67, 68, 128, 129, 130, 131, 132, -1, -1, -1, -1, -1],
        dtype=torch.int64,
        device=dev,
    )
    slot_mappings = torch.stack([slots_row.clone() for _ in range(3)], dim=0)
    block_tables = tuple(
        torch.tensor(
            [[1, 2, 3, 4], [2, 3, 4, 5], [0, 0, 0, 0], [0, 0, 0, 0]],
            dtype=torch.int32,
            device=dev,
        )
        for _ in range(3)
    )
    kv_cfg = object()
    built_layers = []

    def original(**kw):
        out = {}
        for i, members in enumerate(kw["attn_groups"]):
            for g in members:
                b = g.get_metadata_builder(0)
                name = g.layer_names[0]
                built_layers.append(name)
                # Simulate padded builder switching to _replay_start_buffer
                out[name] = SimpleNamespace(
                    causal=True,
                    num_decodes=kw["num_reqs"],
                    num_prefills=0,
                    num_decode_tokens=kw["num_tokens"],
                    query_start_loc=kw["query_start_loc_gpu"],
                    seq_lens=kw["seq_lens"],
                    token_to_req_indices=req_indices,
                    slot_mapping=b._valid_slots,
                    is_valid_token=b.is_valid_token,
                    block_table=kw["block_tables"][i],
                    replay_start=b._replay_start_buffer,
                    query_start_loc_cpu=kw["query_start_loc_cpu"],
                    flashinfer_sparse_index_cache={},
                )
        return out

    frame = dict(
        num_reqs=n_pad,
        num_tokens=t_pad,
        max_query_len=q,
        pure_decode=True,
        query_start_loc_cpu=qsl_cpu,
        query_start_loc_gpu=qsl_gpu,
        seq_lens=seq_gpu,
        slot_mappings=slot_mappings,
        block_tables=block_tables,
        attn_groups=groups,
        kv_cache_config=kv_cfg,
        model_specific_attn_metadata=None,
    )

    # Step 1: cache miss records plan keyed by (n_pad, t_pad)
    res1 = dg.run(original, frame)
    assert res1["layer.1"].replay_start.data_ptr() == b1._replay_start_buffer.data_ptr()
    assert (n_pad, t_pad) in dg.plans
    assert not replayed

    # Simulate an intervening prefill/replay polluting _replay_start_buffer
    b1._replay_start_buffer.fill_(100)
    b2._replay_start_buffer.fill_(100)
    seq_gpu.copy_(torch.tensor([140, 200, 0, 0], dtype=torch.int32, device=dev))
    b1.decode_swa_lens.fill_(-99)
    b2.decode_swa_lens.fill_(-99)
    b1.is_valid_token.fill_(True)
    b2.is_valid_token.fill_(True)
    built_layers.clear()

    # Step 2: cache hit must replay cleanly with immutable zero replay_start
    res2 = dg.run(original, frame)
    torch.cuda.synchronize()
    assert replayed == [True]
    assert built_layers == ["layer.0"]
    assert res2["layer.1"].replay_start.data_ptr() == b1.no_replay_start.data_ptr()
    # Req 0 (seq_len=140): token ends are 136..140 -> win=128 -> all 128; win=256 -> 136..140
    # Req 1 (seq_len=200): token ends are 196..200 -> win=128 -> all 128; win=256 -> 196..200
    # Padded tokens 10..14: lens=0, is_valid=False, slot=-1, indices=-1
    assert b1.decode_swa_lens[:10].cpu().tolist() == [128] * 10
    assert b1.decode_swa_lens[10:15].cpu().tolist() == [0] * 5
    assert b1.decode_swa_lens[15:].cpu().tolist() == [0] * 4
    assert b2.decode_swa_lens[:10].cpu().tolist() == [
        136,
        137,
        138,
        139,
        140,
        196,
        197,
        198,
        199,
        200,
    ]
    assert b2.decode_swa_lens[10:15].cpu().tolist() == [0] * 5
    assert b1.is_valid_token[:10].all().item() is True
    assert b1.is_valid_token[10:15].any().item() is False
    assert (b1._valid_slots[10:15] == -1).all().item() is True
    assert (b1.decode_swa_indices[10:15] == -1).all().item() is True
