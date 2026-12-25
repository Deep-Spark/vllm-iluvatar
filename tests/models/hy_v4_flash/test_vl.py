# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch
from vllm.model_executor.models.interfaces import requires_raw_input_tokens

from tests.conftest import requires_cuda
from vllm_iluvatar.models.hy_v4_flash.config import HYV4FlashVLConfig
from vllm_iluvatar.models.hy_v4_flash.vl_model import HYV4FlashForConditionalGeneration


def test_flash_image_positions_preserve_token_history():
    assert requires_raw_input_tokens(HYV4FlashForConditionalGeneration)
    cfg = HYV4FlashVLConfig()
    grid = torch.tensor([1, 4, 6])
    # 2 x (3 columns + newline), sandwiched between two ordinary tokens.
    ids = (
        [3, cfg.image_start_token_id]
        + [cfg.image_token_id] * 8
        + [cfg.image_end_token_id, 5]
    )
    pos, delta = HYV4FlashForConditionalGeneration.get_mrope_input_positions(
        SimpleNamespace(config=cfg),
        ids,
        [SimpleNamespace(data={"image_grid_thw": grid})],
    )
    assert pos[:, 2:10].tolist() == [
        [2] * 8,
        [2] * 4 + [3] * 4,
        [2, 3, 4, 5] * 2,
    ]
    assert pos[:, -1].tolist() == [7] * 3
    assert delta == -4


@requires_cuda
def test_flash_draft_uses_request_delta_after_reordering():
    from vllm_iluvatar.models.hy_v4_flash.dfly_inputs import prepare_dfly_inputs

    with torch.device("cuda"):

        def ints(*values):
            return torch.tensor(values, dtype=torch.int32)

        raw = torch.zeros(6, dtype=torch.int64)
        rope = torch.zeros_like(raw).unsqueeze(0)
        anchors = ints(0, 0, 0)
        prepare_dfly_inputs(
            input_ids=torch.zeros_like(raw),
            positions=raw,
            is_padding=torch.zeros(6, dtype=torch.bool),
            query_start_loc=ints(0, 0, 0, 0),
            seq_lens=ints(0, 0, 0),
            active=torch.zeros(3, dtype=torch.bool),
            source_rows=ints(0, 0, 0),
            anchors=anchors,
            target_hidden_out=torch.zeros(3, 32),
            mrope_positions=rope,
            draft_idx_mapping=ints(0, 0, 0),
            out_temperature=torch.zeros(2),
            out_seeds=ints(0, 0),
            target_query_start_loc=ints(0, 1, 2),
            target_positions=ints(11, 20),
            idx_mapping=ints(1, 0),
            num_sampled=ints(1, 1),
            num_rejected=ints(0, 0),
            last_sampled=ints(9, 10),
            target_hidden=torch.zeros(2, 32),
            mrope_delta=ints(0, -4),
            temperature=torch.zeros(2),
            seeds=ints(7, 8),
            max_model_len=ints(128),
            mask_token_id=0,
            query_width=2,
            num_reqs=2,
            padded_batch=3,
        )
    assert anchors[:2].tolist() == [12, 21]
    assert raw[:4].tolist() == [12, 13, 21, 22]
    assert rope.tolist() == [[8, 9, 21, 22, 0, 0]]
