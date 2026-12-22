# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm_iluvatar.models.qwen4_exp.model import _mtp_spec_allowed


@pytest.mark.parametrize(
    ("layers", "drafts", "allowed"),
    [(1, 3, True), (2, 4, True), (2, 3, False), (1, 0, False)],
)
def test_mtp_depth(layers, drafts, allowed):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(mtp_num_hidden_layers=layers)
        ),
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=drafts),
    )
    assert _mtp_spec_allowed(config) is allowed


def test_mtp_local_argmax_matches_full_vocab(default_vllm_config, monkeypatch):
    from vllm_iluvatar.model_executor.layers import logits_processor
    from vllm_iluvatar.models.qwen4_exp.mtp import Qwen4ExpMTP

    # Simulate TP rank 1 with an identity head. Rank 0 wins the first row
    # and the tie on the last row. Rank 1 owns IDs 3 and 4 plus one pad.
    peer = torch.tensor(
        [[2.0, 6.0, 0.0], [1.0, 0.0, 2.0], [5.0, 1.0, 0.0]], device="cpu"
    )
    local = torch.tensor(
        [[1.0, 3.0, 99.0], [2.0, 7.0, 99.0], [5.0, 4.0, 99.0]], device="cpu"
    )
    draft = Qwen4ExpMTP.__new__(Qwen4ExpMTP)
    torch.nn.Module.__init__(draft)
    draft.lm_head = SimpleNamespace(
        tp_size=2,
        shard_indices=SimpleNamespace(org_vocab_start_index=3, num_org_vocab_padding=1),
    )
    processor = logits_processor.IluLogitsProcessor(5)
    draft.logits_processor = processor
    monkeypatch.setattr(logits_processor, "is_ivcore30", lambda: True)
    monkeypatch.setattr(processor, "_apply_head", lambda head, x, bias: x.clone())

    def gather_pairs(pair, tp_size):
        assert tp_size == 2
        torch.testing.assert_close(
            pair, local.new_tensor([[3.0, 4.0], [7.0, 4.0], [5.0, 3.0]])
        )
        values, ids = peer.max(dim=-1)
        peer_pair = torch.stack((values, ids.float()), dim=-1)
        return torch.stack((peer_pair, pair), dim=1)

    monkeypatch.setattr(processor, "_gather_rank_pairs", gather_pairs)
    monkeypatch.setattr(
        processor, "_gather_logits", lambda *_: pytest.fail("full gather")
    )
    expected = torch.cat((peer, local[:, :2]), dim=-1).argmax(dim=-1)
    torch.testing.assert_close(draft.get_top_tokens(local), expected)
