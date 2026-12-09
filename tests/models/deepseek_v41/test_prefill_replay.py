# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm import SamplingParams
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_iluvatar.models.deepseek_v41.attention import IluDeepseekV41Attention
from vllm_iluvatar.models.deepseek_v41.model import IluDeepseekV41Model
from vllm_iluvatar.models.deepseek_v41.model_state import IluDeepseekV41ModelState
from vllm_iluvatar.models.deepseek_v41.sparse_mla import (
    IluDeepseekV41SparseSWAMetadataBuilder,
)


@pytest.mark.parametrize(
    ("enabled", "prompt_logprobs"),
    [
        pytest.param(False, None, id="full-prefill"),
        pytest.param(True, None, id="bounded-replay"),
        pytest.param(True, 0, id="sampled-prompt-logprobs"),
        pytest.param(True, 1, id="top-prompt-logprobs"),
    ],
)
def test_cold_prefill_matches_full_window(monkeypatch, enabled, prompt_logprobs):
    window, length = 128, 256
    device = torch.device("cpu")
    pos = torch.arange(length)
    batch = InputBatch.make_dummy(1, length, InputBuffers(1, length, device))
    batch.positions.copy_(pos)
    batch.is_prefilling_np[:] = True
    batch.is_padding.zero_()
    batch.prefill_len_np[:] = length
    batch.has_prefill = True
    # Exercise the target model state with one KV source and two consumers.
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
    state = IluDeepseekV41ModelState(
        cfg, SimpleNamespace(model=model, token_lookback_depth=0), None, device
    )
    # No prefix hit. Use CPU staging so the metadata regression runs without a GPU.
    state._replay = (window if enabled else 0, torch.empty(0, dtype=torch.int64))
    state._replay_start_staging = SimpleNamespace(
        copy_to_gpu=lambda x, out: out.copy_(torch.as_tensor(x))
    )
    state.add_request(
        0,
        SimpleNamespace(
            req_id=batch.req_ids[0],
            replay_start=0,
            sampling_params=SamplingParams(prompt_logprobs=prompt_logprobs),
            mm_features=[],
            prompt_embeds=None,
        ),
    )
    table = torch.arange(1, 1 + length // 16).view(1, -1)
    computed_rows = []
    outputs = []
    values = (pos < window).to(torch.float32)

    def build(_, scheduled, mode, tables, slots, groups, cache, *args, **kwargs):
        rows = scheduled.positions
        computed_rows.append(len(rows))
        metadata = kwargs.get("model_specific_attn_metadata")
        # The source's KV exists for all rows. Each later layer writes its own KV.
        x = values
        for i in range(3):
            builder = MagicMock(spec=IluDeepseekV41SparseSWAMetadataBuilder)
            builder.layer_names = [f"swa{i}"]
            floor = (
                metadata.get_extra_attn_kwargs(builder, 1).get("replay_start")
                if metadata is not None
                else None
            )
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
            # Inspect the physical slots for the first kept query and the last query.
            # Page zero is reserved, so logical position zero maps to physical slot 16.
            for query in (window, length - 1):
                start = query - window + 1
                row = (rows == query).nonzero().item()
                assert counts[row].item() == window
                torch.testing.assert_close(
                    ids[row][ids[row] >= 0] - 16, torch.arange(start, query + 1)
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
    # Dense full-window attention is the reference for every request mode.
    mask = (pos[:, None] >= pos) & (pos[:, None] - pos < window)
    full = values
    for _ in range(3):
        full = (mask * full).sum(1) / mask.sum(1)

    torch.testing.assert_close(outputs[-1], full[-1])
    assert computed_rows == [length]
