# SPDX-License-Identifier: Apache-2.0
"""Exercise the shared prefill dispatch on CPU without model bindings."""

from types import SimpleNamespace

import pytest
import torch

from vllm_iluvatar.model_executor.layers import sparse_attn_indexer as indexer


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("absent", ["regular"]),
        ("writer", ["regular"]),
        ("dcp", ["regular"]),
        ("split", ["regular"]),
        ("no_candidates", ["regular"]),
        ("accept", ["hook"]),
        ("decline", ["hook", "regular"]),
        ("partial", ["hook", "regular"]),
    ],
)
def test_prefill_candidate_topk_dispatch(monkeypatch, case, expected):
    start, end, width = 2, 302, 4
    q = torch.arange(end + 3).view(-1, 1)
    weights = q + 10
    candidates = q + 20
    cache = torch.empty(1)
    out = torch.full((len(q), width), -7, dtype=torch.int32)
    calls = []
    chunk = SimpleNamespace(
        token_start=start,
        token_end=end,
        max_context_len=512,
        max_q_len=end - start,
        max_kv_len=512,
        cu_seqlens_q=None,
        cu_seq_lens=None,
        block_table=None,
        cu_seqlen_ks=None,
        cu_seqlen_ke=None,
        valid_lens=None,
    )
    metadata = SimpleNamespace(
        slot_mapping=None,
        num_decodes=0,
        num_prefills=1,
        num_decode_tokens=0,
        dcp_world_size=2 if case == "dcp" else 1,
        dcp_rank=0,
        pcp_world_size=1,
        cp_kv_cache_interleave_size=1,
        prefill=SimpleNamespace(chunks=[chunk]),
    )
    owner = SimpleNamespace(split_indexer=case == "split")
    if owner.split_indexer:
        owner.kv_cache_scales = torch.empty(1)

    def hook(meta, queries, kv, w, blocks, output, *, block_size, topk):
        calls.append("hook")
        assert meta is chunk and kv is cache and (block_size, topk) == (8, width)
        assert torch.equal(queries, q[start:end])
        assert torch.equal(w, weights[start:end])
        assert torch.equal(blocks, candidates[start:end])
        assert output.shape == (300, width)
        if case == "partial":
            # The first 150 rows succeeded before the second segment declined.
            output[:150].fill_(91)
            return False
        if case == "decline":
            return False
        output.fill_(13)
        return True

    def regular(**kwargs):
        calls.append("regular")
        rows = kwargs["topk_indices_buffer"]
        assert rows.shape == (300, width)
        if case == "partial":
            assert (rows[:150] == 91).all() and (rows[150:] == -7).all()
        rows.fill_(17)

    if case != "absent":
        owner.prefill_candidate_topk = hook
    context = SimpleNamespace(
        attn_metadata={"k": metadata}, no_compile_layers={"k": owner}
    )
    monkeypatch.setattr(indexer, "get_forward_context", lambda: context)
    monkeypatch.setattr(indexer, "IluDeepseekV32IndexerMetadata", SimpleNamespace)
    monkeypatch.setattr(indexer, "_indexer_logits_and_topk", regular)
    monkeypatch.setattr(
        indexer, "envs", SimpleNamespace(VLLM_ILU_DS4_CANDIDATE_FILTER=False)
    )
    result = indexer.ilu_sparse_attn_indexer(
        q,
        "k",
        cache,
        q,
        None,
        weights,
        width,
        128,
        512,
        512,
        out,
        skip_k_cache_insert=True,
        candidate_blocks=None if case == "no_candidates" else candidates,
        candidate_block_size=8,
        candidate_write=case == "writer",
    )
    assert result is out and calls == expected
    assert (out[start:end] == (13 if case == "accept" else 17)).all()
    assert (out[:start] == -7).all() and (out[end:] == -7).all()
