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
        num_speculative_steps=2,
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


def test_uses_in_graph_local_argmax_requires_opt_in_and_ilu_logits_processor(
    monkeypatch,
):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    from vllm_iluvatar.model_executor.layers.logits_processor import IluLogitsProcessor
    from vllm_iluvatar.models.glm5next.mtp import IluGlm5NextMTP
    from vllm_iluvatar.models.step5.logits import Step5LogitsProcessor
    from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive import (
        speculator as sp_mod,
    )

    assert IluGlm5NextMTP.supports_in_graph_local_argmax is True

    monkeypatch.setattr(sp_mod, "is_ivcore11", lambda: True)
    ilu_lp = object.__new__(IluLogitsProcessor)
    step5_lp = object.__new__(Step5LogitsProcessor)
    vanilla_lp = object.__new__(LogitsProcessor)

    # Explicit opt-in on model or nested `.model` + IluLogitsProcessor -> True.
    sp_direct = SimpleNamespace(
        use_local_argmax_reduction=True,
        draft_logits=None,
        model=SimpleNamespace(
            supports_in_graph_local_argmax=True, logits_processor=ilu_lp
        ),
    )
    sp_nested = SimpleNamespace(
        use_local_argmax_reduction=True,
        draft_logits=None,
        model=SimpleNamespace(
            supports_in_graph_local_argmax=True,
            model=SimpleNamespace(logits_processor=ilu_lp),
        ),
    )
    assert sp_mod._uses_in_graph_local_argmax(sp_direct) is True
    assert sp_mod._uses_in_graph_local_argmax(sp_nested) is True

    # Unvalidated models without explicit opt-in must remain on TP>1 Option B
    # even when using the global OOT IluLogitsProcessor.
    sp_no_opt_in = SimpleNamespace(
        use_local_argmax_reduction=True,
        draft_logits=None,
        model=SimpleNamespace(logits_processor=ilu_lp),
    )
    sp_nested_no_opt_in = SimpleNamespace(
        use_local_argmax_reduction=True,
        draft_logits=None,
        model=SimpleNamespace(model=SimpleNamespace(logits_processor=ilu_lp)),
    )
    assert sp_mod._uses_in_graph_local_argmax(sp_no_opt_in) is False
    assert sp_mod._uses_in_graph_local_argmax(sp_nested_no_opt_in) is False

    # Non-IluLogitsProcessor subclasses (e.g. Step5LogitsProcessor) must stay on Option B.
    for lp in (step5_lp, vanilla_lp, None):
        sp_other = SimpleNamespace(
            use_local_argmax_reduction=True,
            draft_logits=None,
            model=SimpleNamespace(
                supports_in_graph_local_argmax=True, logits_processor=lp
            ),
        )
        assert sp_mod._uses_in_graph_local_argmax(sp_other) is False

    # Non-None draft_logits or non-ivcore11 disables in-graph local argmax.
    sp_with_logits = SimpleNamespace(
        use_local_argmax_reduction=True,
        draft_logits=torch.empty(1),
        model=SimpleNamespace(
            supports_in_graph_local_argmax=True, logits_processor=ilu_lp
        ),
    )
    assert sp_mod._uses_in_graph_local_argmax(sp_with_logits) is False
    monkeypatch.setattr(sp_mod, "is_ivcore11", lambda: False)
    assert sp_mod._uses_in_graph_local_argmax(sp_direct) is False
