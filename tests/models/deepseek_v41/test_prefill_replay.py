# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_iluvatar.models.deepseek_v41.attention import IluDeepseekV41Attention
from vllm_iluvatar.models.deepseek_v41.model import IluDeepseekV41Model
from vllm_iluvatar.models.deepseek_v41.model_state import IluDeepseekV41ModelState
from vllm_iluvatar.models.deepseek_v41.prefill_replay import (
    PrefillReplay,
    ReplayBatch,
    tail_layout,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_chunk_tail_preserves_each_requests_absolute_slots(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU unavailable")
    lengths = np.array([127, 128, 129, 384], dtype=np.int32)
    starts = np.r_[np.int32(0), lengths.cumsum(dtype=np.int32)]
    seq_ends = lengths + [0, 512, 1024, 2000]
    compact, rows, floors = tail_layout(starts, seq_ends, 128)
    np.testing.assert_array_equal(np.diff(compact), [127, 128, 128, 128])
    np.testing.assert_array_equal(floors, [0, 0, 1025, 2256])
    expected = np.concatenate(
        [
            np.arange(max(begin, end - 128), end)
            for begin, end in zip(starts, starts[1:])
        ]
    )
    np.testing.assert_equal(rows, expected)
    indices = torch.from_numpy(rows).to(device)
    tokens = torch.arange(int(starts[-1]), device=device)
    selected = tokens.index_select(0, indices)
    result = ReplayBatch(indices, {}, {}).restore(selected, tokens.numel())
    torch.testing.assert_close(result[indices], selected)
    assert result[255].item() == 0
    torch.testing.assert_close(
        result[torch.as_tensor(starts[1:] - 1, device=device)],
        tokens[torch.as_tensor(starts[1:] - 1, device=device)],
    )


def test_protected_request_rows_survive_in_a_mixed_batch():
    _, rows, floors = tail_layout(
        np.array([0, 256, 512, 513]),
        np.array([256, 256, 1024]),
        128,
        keep_all=np.array([False, True, True]),
    )
    np.testing.assert_array_equal(rows, np.arange(128, 513))
    np.testing.assert_array_equal(floors, [128, 0, 0])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("cpu_decode_lens", "device_decode_lens", "draft_caps", "query_bound"),
    [
        ([1], [1], None, None),
        ([2], [2], [1], None),
        ([2, 2], [1, 3], [2, 2], 256),
    ],
    ids=["decode", "fixed-drafts", "redistributed-drafts"],
)
def test_mixed_replay_keeps_verification_rows_and_boundaries(
    device, cpu_decode_lens, device_decode_lens, draft_caps, query_bound
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU unavailable")
    window, prompt = 128, 256
    n = len(cpu_decode_lens) + 1
    decode_rows = sum(device_decode_lens)
    total = decode_rows + prompt
    device = torch.device(device)
    batch = InputBatch.make_dummy(n, total, InputBuffers(n, total, device))
    batch.query_start_loc_np = np.cumsum([0, *cpu_decode_lens, prompt], dtype=np.int32)
    batch.query_start_loc = torch.tensor(
        [0, *device_decode_lens, prompt], device=device
    ).cumsum(0, dtype=torch.int32)
    batch.num_scheduled_tokens = np.diff(batch.query_start_loc_np)
    batch.is_prefilling_np[:] = False
    batch.is_prefilling_np[-1] = True
    batch.has_prefill = True
    batch.prefill_len_np[-1] = prompt
    batch.seq_lens_cpu_upper_bound = torch.tensor([32] * (n - 1) + [prompt])
    batch.max_query_len = query_bound
    batch.num_draft_tokens = decode_rows - len(device_decode_lens)
    if draft_caps is not None:
        batch.num_draft_tokens_per_req = np.array([*draft_caps, 0], dtype=np.int32)
        batch.num_scheduled_tokens[:-1] = 1 + np.asarray(draft_caps)
    positions = torch.cat([torch.arange(32 - k, 32) for k in device_decode_lens])
    batch.positions.copy_(torch.cat([positions, torch.arange(prompt)]))
    batch.is_padding.zero_()
    slots = torch.arange(total, device=device)[None, :]
    state = SimpleNamespace(
        device=device, _replay_start=torch.zeros(n, dtype=torch.int32, device=device)
    )
    replay = PrefillReplay(20, window, "swa20", {"swa20"})
    replay.groups = []

    with patch.object(DefaultModelState, "prepare_attn", return_value={}) as build:
        kept = replay.prepare(
            state, batch, (), slots, [], SimpleNamespace(kv_cache_groups=[])
        )
    assert kept is not None
    assert replay._h2d_ring is None
    small, kept_slots = build.call_args.args[1], build.call_args.args[4]
    rows = torch.tensor(
        [*range(decode_rows), *range(total - window, total)], device=device
    )
    torch.testing.assert_close(kept.rows, rows)
    torch.testing.assert_close(kept_slots, slots[:, rows])
    torch.testing.assert_close(small.positions, batch.positions[rows])
    np.testing.assert_array_equal(
        small.query_start_loc_np, np.cumsum([0, *cpu_decode_lens, window])
    )
    assert (
        small.query_start_loc.tolist()
        == np.cumsum([0, *device_decode_lens, window]).tolist()
    )
    assert small.max_query_len == (query_bound or window)
    floors = build.call_args.kwargs["model_specific_attn_metadata"].replay_start
    assert floors.tolist() == [0] * (n - 1) + [prompt - window]
    # The sampler uses original batch indices after the model restores hidden states.
    logits_rows = torch.tensor([*range(decode_rows), total - 1], device=device)
    torch.testing.assert_close(kept.restore(rows, total)[logits_rows], logits_rows)


def test_nonfinal_chunk_can_keep_one_row_for_an_eligible_long_prompt():
    _, rows, floors = tail_layout(
        np.array([0, 512]), np.array([512]), 128, tail_start=np.array([8192 - 256])
    )
    np.testing.assert_array_equal(rows, [511])
    np.testing.assert_array_equal(floors, [511])


@pytest.mark.parametrize(
    ("start", "end", "cut"),
    [
        (0, 5, None),
        (15, 20, None),
        (20, 25, None),
        (25, 30, None),
        (30, 35, None),
        (35, 40, None),
        (0, 40, 20),
        (15, 40, 20),
    ],
)
def test_replay_stages_with_replicated_moe_rows(start, end, cut):
    parallel = SimpleNamespace(
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        use_ubatching=False,
        use_sequence_parallel_moe=False,
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(supports_multimodal_inputs=True),
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
        aux_output_config=SimpleNamespace(enable_return_routed_experts=False),
        parallel_config=parallel,
    )
    config = SimpleNamespace(
        num_hidden_layers=40,
        kv_source_layer_ids=[2, 8, 14, 20],
        engram_layer_ids=[0, 14],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        candidate_topk_blocks=2048,
        candidate_source_layer_id=20,
        sliding_window=128,
    )
    moe_config = SimpleNamespace(is_sequence_parallel=False)
    model = SimpleNamespace(
        config=config,
        start_layer=start,
        end_layer=end,
        layers={
            i: SimpleNamespace(
                attn=SimpleNamespace(
                    swa_cache_layer=SimpleNamespace(
                        prefix=f"swa{i}", bounded_replay=True
                    ),
                    compress_ratio=1,
                    compressed_cache_prefix=None,
                    indexer=None,
                ),
                ffn=SimpleNamespace(experts=SimpleNamespace(moe_config=moe_config)),
            )
            for i in range(start, end)
        },
    )
    plan = PrefillReplay.for_model(cfg, model)
    if cut is None:
        assert plan is None
        return
    assert plan.cut == cut
    assert plan.prefixes == {f"swa{i}" for i in range(cut, end)}
    cfg.speculative_config = SimpleNamespace(
        use_dspark=lambda: True,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(sliding_window=None)
        ),
    )
    assert PrefillReplay.for_model(cfg, model) is None
    cfg.speculative_config = None
    parallel.use_sequence_parallel_moe = True
    assert PrefillReplay.for_model(cfg, model) is None
    parallel.use_sequence_parallel_moe = False
    moe_config.is_sequence_parallel = True
    assert PrefillReplay.for_model(cfg, model) is None


@pytest.mark.parametrize("enabled", [True, False])
def test_cold_prefill_matches_upstream_attention_windows(monkeypatch, enabled):
    window, length = 128, 256
    device = torch.device("cpu")
    pos = torch.arange(length)
    batch = InputBatch.make_dummy(1, length, InputBuffers(1, length, device))
    batch.positions.copy_(pos)
    batch.is_prefilling_np[:] = True
    batch.is_padding.zero_()
    batch.prefill_len_np[:] = length
    batch.has_prefill = True
    # Only a real target is eligible for the plugin's standalone replay.
    model = IluDeepseekV41Model.__new__(IluDeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.start_layer, model.end_layer = 0, 3
    model.config = SimpleNamespace(
        num_hidden_layers=3,
        kv_source_layer_ids=[0],
        index_source_layer_ids=[0],
        engram_layer_ids=[],
        candidate_topk_blocks=0,
        sliding_window=window,
    )
    model.layers = [
        SimpleNamespace(
            attn=SimpleNamespace(
                swa_cache_layer=SimpleNamespace(prefix=f"swa{i}", bounded_replay=True),
                compress_ratio=1,
                compressed_cache_prefix=None,
                indexer=None,
            ),
            ffn=SimpleNamespace(
                experts=SimpleNamespace(
                    moe_config=SimpleNamespace(is_sequence_parallel=False),
                )
            ),
        )
        for i in range(3)
    ]
    cfg = MagicMock()
    cfg.kv_transfer_config = cfg.speculative_config = cfg.lora_config = None
    cfg.model_config.enable_prompt_embeds = cfg.model_config.uses_mrope = False
    cfg.model_config.is_multimodal_model = False
    cfg.scheduler_config.max_num_seqs = 1
    cfg.scheduler_config.max_num_batched_tokens = length
    cfg.cache_config.swa_bounded_replay = enabled
    cfg.parallel_config.use_sequence_parallel_moe = False
    cfg.model_config.supports_multimodal_inputs = True
    cfg.aux_output_config.enable_return_routed_experts = False
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.parallel_config.use_ubatching = False
    # Supply CPU staging before the upstream constructor allocates pinned memory.
    staging = SimpleNamespace(copy_to_gpu=lambda x, out: out.copy_(torch.as_tensor(x)))
    with patch(
        "vllm.models.deepseek_v41.nvidia.model_state.UvaBufferPool",
        return_value=staging,
    ):
        state = IluDeepseekV41ModelState(
            cfg, SimpleNamespace(model=model, token_lookback_depth=0), None, device
        )
    state._replay = (window, torch.empty(0, dtype=torch.int64))
    table = torch.arange(1, 1 + length // 16).view(1, -1)
    computed_rows = []
    outputs = []
    values = (pos < window).to(torch.float32)

    def build(_, scheduled, mode, tables, slots, groups, cache, *args, **kwargs):
        rows = scheduled.positions
        computed_rows.append(len(rows))
        metadata = kwargs["model_specific_attn_metadata"]
        # The source's KV exists for all rows. Each later layer writes its own KV.
        x = values
        for i in range(3):
            floor = getattr(metadata, "source_floor", metadata.replay_start)
            if i:
                floor = metadata.replay_start
            md = SimpleNamespace(
                token_to_req_indices=torch.zeros_like(rows),
                is_valid_token=torch.ones_like(rows, dtype=torch.bool),
                block_table=table,
                block_size=16,
                replay_start=floor,
                causal=True,
            )
            layer = SimpleNamespace(
                window_size=window,
                _window_offsets=torch.arange(window),
                _window_idx=torch.empty(len(rows), window, dtype=torch.int64),
                _window_lens=torch.empty_like(rows),
            )
            ids, counts = IluDeepseekV41Attention._window_indices(
                layer, md, 0, len(rows), rows
            )
            # Uniform attention (zero queries and keys), identity value projection.
            attended = torch.where(ids >= 0, x[(ids - 16).clamp_min(0)], 0).sum(1)
            x = torch.zeros_like(values).index_copy_(0, rows, attended / counts)
        outputs.append(x[-1])
        return {f"swa{i}": SimpleNamespace() for i in range(3)}

    monkeypatch.setattr(DefaultModelState, "prepare_attn", build)
    state.prepare_attn(
        batch,
        CUDAGraphMode.NONE,
        (table,),
        pos[None, :],
        [],
        SimpleNamespace(kv_cache_groups=[]),
    )
    expected = values
    mask = (pos[:, None] >= pos) & (pos[:, None] - pos < window)
    for layer_index in range(3):
        # Upstream writes full source KV, then truncates later private windows.
        active = (
            mask if not enabled or layer_index == 0 else mask & (pos >= length - window)
        )
        expected = (active * expected).sum(1) / active.sum(1).clamp_min(1)
    torch.testing.assert_close(outputs[-1], expected[-1])
    assert computed_rows == ([length, window] if enabled else [length])


def test_all_decode_skips_collective_but_a_mixed_idle_rank_participates(monkeypatch):
    replay = PrefillReplay(20, 128, "swa20", {"swa20"})
    dp = SimpleNamespace(
        num_tokens_across_dp_cpu=torch.tensor([129, 129]), all_ranks_decode_only=True
    )
    ctx = SimpleNamespace(
        cudagraph_runtime_mode=CUDAGraphMode.NONE, attn_metadata={}, dp_metadata=dp
    )
    parallel = SimpleNamespace(data_parallel_size=2, data_parallel_rank=0)
    monkeypatch.setattr(
        "vllm.v1.worker.dp_utils.should_skip_dp_coordination", lambda: False
    )
    group = SimpleNamespace(cpu_group=object())
    monkeypatch.setattr(
        "vllm_iluvatar.models.deepseek_v41.prefill_replay.get_dp_group", lambda: group
    )

    def peer_trims(counts, group):
        counts[1] = 128
        counts[-1] = 1

    with patch("torch.distributed.all_reduce", side_effect=peer_trims) as reduce:
        assert replay.context(ctx, parallel, 129) == (None, None)
        reduce.assert_not_called()
        dp.all_ranks_decode_only = False
        with patch(
            "vllm.forward_context.DPMetadata.make", return_value=SimpleNamespace()
        ) as make:
            local, shared = replay.context(ctx, parallel, 129)
        reduce.assert_called_once()
        assert local is None and shared is not None
        assert make.call_args.args[2].tolist() == [129, 128]
