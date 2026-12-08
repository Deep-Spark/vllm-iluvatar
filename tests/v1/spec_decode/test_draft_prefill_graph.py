# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    _prefill_graph_part,
    make_propose,
)


def test_padded_prefill_replay_samples_only_live_requests():
    last_hidden = torch.arange(8).reshape(4, 2)
    recurrent = torch.arange(16).reshape(4, 4)
    sp = SimpleNamespace(
        last_token_indices=torch.tensor([2, 1, 0]),
        input_buffers=SimpleNamespace(positions=torch.tensor([10, 20, 30, 40])),
        _run_model=lambda *args, **kwargs: (last_hidden, recurrent),
        pcp_manager=None,
        _cg_out_last_hidden=torch.empty_like(last_hidden),
        hidden_states=torch.empty_like(recurrent),
        sample_src_positions=torch.zeros(3, dtype=torch.long),
        idx_mapping=torch.tensor([1, 0, 2]),
        draft_tokens=torch.full((3, 2), -1),
        temperature=None,
        seeds=None,
        current_draft_step=None,
        draft_logits=None,
    )

    def replay(desc):
        _prefill_graph_part(sp, desc.num_reqs, 4, None, None, None)

    def sample(hidden, positions, indices, *args):
        assert hidden.tolist() == [[4, 5], [2, 3]]
        assert positions.tolist() == [31, 21]
        assert indices.tolist() == [1, 0]
        return torch.tensor([7, 9])

    mgr = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL, run_fullgraph=replay)
    sp.prefill_cudagraph_manager = mgr
    sp.sample_draft = sample

    def propose(self, input_batch):
        self.prefill_cudagraph_manager.run_fullgraph(SimpleNamespace(num_reqs=3))

    make_propose(propose)(sp, SimpleNamespace(num_reqs=2))
    assert mgr.run_fullgraph is replay
    assert sp.draft_tokens.tolist() == [[7, -1], [9, -1], [-1, -1]]
    assert sp.hidden_states[:2].tolist() == recurrent[[2, 1]].tolist()
