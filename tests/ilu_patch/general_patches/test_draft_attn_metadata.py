# SPDX-License-Identifier: Apache-2.0
"""V2 draft positions must reach GLM5Next's circular Kpool tail cache."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from vllm_iluvatar.ilu_patch.general_patches.spec_decode import (
    patch_draft_attn_metadata,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluKpoolTailMetadataBuilder,
)
from vllm_iluvatar.v1.worker.gpu.spec_decode import speculator as impl


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
def test_glm5next_draft_tail_wraps_with_current_positions(monkeypatch, mode):
    # Plugins may already have run in the test process.
    name = "_build_attn_metadata"
    if getattr(DraftModelSpeculator, name) is not impl._build_attn_metadata:
        with monkeypatch.context() as patch:
            patch.setattr(
                DraftModelSpeculator, name, getattr(DraftModelSpeculator, name)
            )
            patch_draft_attn_metadata._apply()
            build = getattr(DraftModelSpeculator, name)
    else:
        build = getattr(DraftModelSpeculator, name)
    assert build is impl._build_attn_metadata

    # CPU-only builder with one 8-slot ring for each request (blocks 5 and 7).
    builder = object.__new__(IluKpoolTailMetadataBuilder)
    builder.kv_cache_spec = NS(block_size=8)
    builder.decode_threshold = 4
    builder.slot_mapping_buffer = torch.empty(4, dtype=torch.int64)
    group = NS(layer_names=["tail"], get_metadata_builder=lambda _: builder)
    positions = torch.tensor([9, 18, 0, 0, 99])
    slots = torch.full((1, 4), -1, dtype=torch.int64)
    draft = NS(
        draft_model_config=NS(hf_config=NS(model_type="glm5_next_mtp")),
        attn_groups=[[group]],
        kv_cache_config=NS(kv_cache_groups=[group]),
        block_tables=NS(
            input_block_tables=[torch.tensor([[5], [7], [0], [0]], dtype=torch.int32)],
            slot_mappings=slots,
        ),
        input_buffers=NS(
            positions=positions,
            query_start_loc=torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32),
            seq_lens=torch.tensor([10, 19, 0, 0], dtype=torch.int32),
        ),
        draft_is_prefilling=torch.zeros(4, dtype=torch.bool),
        max_model_len=128,
        draft_max_seq_len=128,
        dcp_size=1,
    )
    batch = NS(num_reqs=4, num_tokens=4, cg_mode=mode)
    n = 4 if mode == CUDAGraphMode.FULL else 2
    for step, (current, expected) in enumerate(
        [([9, 18], [41, 58]), ([16, 23], [40, 63])], start=1
    ):
        positions[:2] = torch.tensor(current)
        draft.input_buffers.seq_lens[:2] = positions[:2] + 1
        result = build(
            draft,
            2,
            batch,
            np.array([0, 1, 2], dtype=np.int32),
            draft.input_buffers.seq_lens[:2] - step,
            step,
        )["tail"]
        assert result.num_actual_tokens == n
        assert result.positions.tolist() == positions[:n].tolist()
        assert result.slot_mapping[:2].tolist() == expected
        assert slots.tolist() == [[-1] * 4]
