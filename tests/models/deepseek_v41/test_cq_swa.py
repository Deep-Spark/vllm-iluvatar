"""Only unpadded causal decode on the CQ state may reuse SWA metadata."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_iluvatar.models.deepseek_v41.model_state import IluDeepseekV41ModelState
from vllm_iluvatar.models.deepseek_v41.perf.model_state import CQModelState


@pytest.fixture
def decode(monkeypatch):
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm_iluvatar.models.deepseek_v41.perf import swa_groups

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
