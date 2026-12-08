# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest
import torch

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


def test_prompt_logprobs_batch_keeps_every_row():
    replay = PrefillReplay(20, 128, "first", {"first"})
    replay.full_requests.add("want_all")
    batch = SimpleNamespace(
        num_reqs=2,
        is_prefilling_np=np.array([True, True]),
        num_draft_tokens=0,
        fast_prefill=None,
        req_ids=["normal", "want_all"],
    )
    assert replay.prepare(None, batch, None, None, None, None) is None


@pytest.mark.parametrize(
    ("start", "end", "cut", "writes_source"),
    [
        (0, 5, None, False),
        (15, 20, None, False),
        (20, 25, 20, True),
        (25, 30, 25, False),
        (30, 35, 30, False),
        (35, 40, 35, False),
        (0, 40, 20, True),
    ],
)
def test_replay_stages_with_replicated_moe_rows(start, end, cut, writes_source):
    parallel = SimpleNamespace(
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        use_ubatching=False,
        use_sequence_parallel_moe=True,
    )
    cfg = SimpleNamespace(
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
        aux_output_config=SimpleNamespace(enable_return_routed_experts=False),
        parallel_config=parallel,
    )
    config = SimpleNamespace(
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
    assert (plan.cut, plan.writes_source) == (cut, writes_source)
    assert plan.prefixes == {f"swa{i}" for i in range(cut, end)}
    cfg.speculative_config = SimpleNamespace(
        use_dspark=lambda: True,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(sliding_window=None)
        ),
    )
    assert PrefillReplay.for_model(cfg, model) is None
    cfg.speculative_config = None
    moe_config.is_sequence_parallel = True
    assert PrefillReplay.for_model(cfg, model) is None
