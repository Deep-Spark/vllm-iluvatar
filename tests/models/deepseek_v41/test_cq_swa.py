"""Only unpadded causal decode on the CQ state may reuse SWA metadata."""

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
@pytest.mark.parametrize(
    "reason",
    [
        "padded",
        "prefill",
        "nonuniform",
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
    if reason == "padded":
        batch.num_tokens_after_padding += 1
    elif reason == "prefill":
        batch.is_prefilling_np[1] = True
    elif reason == "nonuniform":
        batch.query_start_loc_np[1] = 5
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
    assert dg.plans[2][1].width == 0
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
