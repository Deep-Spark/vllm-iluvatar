# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch tests for batched SWA on the ivcore11 target."""

from copy import copy
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch

from vllm_iluvatar.models.deepseek_v41 import grouped_swa
from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import replay, sparse_mla


@pytest.fixture
def decode(monkeypatch):
    # Use the real replay entry and planner, mocking only the runner and GPU.
    class Builder:
        pass

    monkeypatch.setattr(
        sparse_mla, "IluDeepseekSparseSWAFlashMLAMetadataBuilder", Builder
    )
    monkeypatch.setattr(replay, "envs", SimpleNamespace(VLLM_ILU_V41_GROUPED_SWA=True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _: SimpleNamespace(cuda_stream=1)
    )
    native = Mock()
    monkeypatch.setattr(grouped_swa, "NativeRefresh", native)
    state = object.__new__(replay.DeepseekV41ModelState)
    state._batch_swa_slots = True
    state._swa_plan_groups = None
    state.device = torch.device("cpu")
    state._replay = (128, None)
    state._replay_start = torch.zeros(2, dtype=torch.int32)
    state._replay_start_np = np.zeros(2, dtype=np.int32)
    state._replay_start_staging = SimpleNamespace(copy_to_gpu=lambda src, out: out)
    state.supports_mm_inputs = False
    state.prefix_state = SimpleNamespace(_p21_builder_scope=False)
    batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=2,
        num_tokens=12,
        num_tokens_after_padding=12,
        idx_mapping_np=np.arange(2),
        is_prefilling_np=np.zeros(2, dtype=bool),
        query_start_loc_np=np.array([0, 6, 12], dtype=np.int32),
        query_start_loc=torch.tensor([0, 6, 12], dtype=torch.int32),
        seq_lens=torch.tensor([120, 50], dtype=torch.int32),
        max_query_len=None,
        num_scheduled_tokens=np.array([6, 6]),
        prompt_lens=None,
        fast_prefill=None,
        dcp_local_seq_lens=None,
        dcp_local_seq_lens_cpu_upper_bound=None,
    )
    groups, live = [], {}
    req = torch.arange(12, dtype=torch.int32) // 6
    for name in ("anchor", "batched"):
        b = Builder()
        b._valid_slots = torch.zeros(12, dtype=torch.int64)
        b.is_valid_token = torch.ones(12, dtype=torch.bool)
        b.decode_swa_indices = torch.zeros((12, 1, 128), dtype=torch.int32)
        b.decode_swa_lens = torch.zeros(12, dtype=torch.int32)
        b.block_size, b.window_size, b.decode_threshold = 64, 128, 6
        groups.append(
            [SimpleNamespace(layer_names=[name], get_metadata_builder=lambda _, b=b: b)]
        )
        live[name] = SimpleNamespace(
            token_to_req_indices=req,
            causal=True,
            num_decodes=2,
            num_decode_tokens=12,
            num_prefills=0,
            replay_start=state._replay_start,
            decode_swa_indices=b.decode_swa_indices,
        )
    monkeypatch.setattr(replay, "_prepare_swa_slots_kernel", MagicMock())
    calls = []

    def build(self, batch, mode, tables, slots, selected, config, **kw):
        calls.append(selected)
        return {
            name: live[name] for row in selected for g in row for name in g.layer_names
        }

    monkeypatch.setattr(replay.DefaultModelState, "prepare_attn", build)
    args = dict(
        input_batch=batch,
        cudagraph_mode=replay.CUDAGraphMode.FULL,
        block_tables=[torch.ones((2, 4), dtype=torch.int32) for _ in groups],
        slot_mappings=torch.ones((2, 12), dtype=torch.int64),
        attn_groups=groups,
        kv_cache_config=object(),
    )
    return state, args, native, calls, live


@pytest.mark.parametrize("change", ["_valid_slots", "is_valid_token", "builder"])
def test_rebuild_slot_plan_before_launch(decode, change):
    state, args, native, calls, _ = decode
    launch = replay._prepare_swa_slots_kernel.__getitem__.return_value
    state.prepare_attn(**args)
    plan = launch.call_args.args[2]
    previous = state._grouped_swa
    state.prepare_attn(**args)
    assert launch.call_args.args[2].tolist() == plan[:1].tolist()
    # Mutate the anchor, which is not in the grouped refresh signature.
    group = args["attn_groups"][0][0]
    b = group.get_metadata_builder(0)
    if change == "builder":
        b = copy(b)  # All tensor pointers stay the same.
        group.get_metadata_builder = lambda _: b
    else:
        setattr(b, change, getattr(b, change).clone())
    state.prepare_attn(**args)
    current = launch.call_args.args[2]
    assert launch.call_count == 3
    assert current is not plan
    assert current[0].tolist() == [
        0,
        b.block_size,
        b._valid_slots.data_ptr(),
        b.is_valid_token.data_ptr(),
    ]
    assert b in state._swa_builders
    assert state._grouped_swa is not previous
    assert calls[-1] is args["attn_groups"]
    assert native.call_count == 2
    native.return_value.replay.assert_called_once()


def test_reuse_only_stable_live_buffers(decode):
    state, args, native, calls, live = decode
    launch = replay._prepare_swa_slots_kernel.__getitem__.return_value
    state.prepare_attn(**args)
    full_plan = launch.call_args.args[2]
    assert full_plan.shape == (2, 4)
    result = state.prepare_attn(**args)
    native.return_value.replay.assert_called_once()
    assert launch.call_args.args[2].tolist() == full_plan[:1].tolist()
    assert calls[0] is args["attn_groups"]
    assert calls[1] == [calls[0][0], []]
    assert result["batched"].decode_swa_indices is live["batched"].decode_swa_indices
    args["block_tables"][1] = args["block_tables"][1].clone()
    state.prepare_attn(**args)
    assert calls[-1] is args["attn_groups"]
    assert launch.call_args.args[2] is full_plan
    assert native.call_count == 2
    live["anchor"].causal = False
    state.prepare_attn(**args)
    assert calls[-1] is args["attn_groups"]
    filtered, fallback = launch.call_args_list[-2:]
    assert filtered.args[2].tolist() == full_plan[:1].tolist()
    assert fallback.args[2] is full_plan
    native.return_value.replay.assert_called_once()


@pytest.mark.parametrize(
    "reason",
    [
        "off",
        "role",
        "capture",
        "ubatch",
        "eager",
        "p21",
        "prefill",
        "padded",
        "ragged",
        "rswa",
        "dcp",
    ],
)
def test_non_target_and_mixed_frames_keep_original_builders(decode, reason):
    state, args, native, calls, _ = decode
    batch = args["input_batch"]
    if reason == "off":
        replay.envs.VLLM_ILU_V41_GROUPED_SWA = False
    elif reason == "role":
        state._batch_swa_slots = False
    elif reason == "capture":
        args["for_capture"] = True
    elif reason == "ubatch":
        args["ubatch_idx"] = 1
    elif reason == "eager":
        args["cudagraph_mode"] = replay.CUDAGraphMode.NONE
    elif reason == "p21":
        state.prefix_state._p21_builder_scope = True
    elif reason == "prefill":
        batch.is_prefilling_np[1] = True
    elif reason == "padded":
        batch.num_tokens_after_padding = 18
    elif reason == "ragged":
        batch.query_start_loc_np[1] = 5
    elif reason == "rswa":
        batch.prompt_lens = torch.zeros(2)
    elif reason == "dcp":
        batch.dcp_local_seq_lens = torch.zeros(2)
    state.prepare_attn(**args)
    assert calls == [args["attn_groups"]]
    native.assert_not_called()
