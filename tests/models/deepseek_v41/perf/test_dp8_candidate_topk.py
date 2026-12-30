# SPDX-License-Identifier: Apache-2.0
"""Exercise the cache-owned FP8 candidate path through the shared indexer."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_iluvatar.model_executor.layers import sparse_attn_indexer as indexer
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import (
    dp8_candidate_topk as compact,
)


@pytest.mark.parametrize(
    "case", ["consume", "decline", "writer", "other", "dcp", "split"]
)
def test_candidate_dispatch_and_fallback(monkeypatch, case):
    # A nonzero start catches double slicing or overwriting the previous chunk.
    n = 300
    shape = (n + 1, 32, 128)
    q = torch.empty(shape, dtype=torch.float8_e4m3fn)
    kv = torch.empty((1, 64, 132), dtype=torch.uint8)
    weights = torch.empty((n + 1, 32))
    candidates = torch.empty((n + 1, 2048), dtype=torch.int32)
    output = torch.full((n + 1, 512), -1, dtype=torch.int32)
    chunk = SimpleNamespace(
        token_start=1,
        token_end=n + 1,
        block_table=torch.tensor([[3], [7]], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 120, n], dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, 65536, 131072], dtype=torch.int32),
        cu_seqlen_ks=torch.zeros(n, dtype=torch.int32),
        cu_seqlen_ke=torch.full((n,), 65536, dtype=torch.int32),
        valid_lens=torch.full((n,), 65536, dtype=torch.int32),
        max_context_len=65536,
        max_q_len=180,
        max_kv_len=65536,
    )
    md = indexer.IluDeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([65536, 65536]),
        max_seq_len=65536,
        slot_mapping=torch.empty(n + 1, dtype=torch.int64),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=2,
        num_prefill_tokens=n,
        prefill=SimpleNamespace(chunks=[chunk]),
        dcp_world_size=2 if case == "dcp" else 1,
    )
    owner = SimpleNamespace(
        split_indexer=case == "split", kv_cache_scales=torch.empty(1)
    )
    if case != "other":
        owner.prefill_candidate_topk = compact.try_candidate_topk
    ctx = SimpleNamespace(
        attn_metadata={"cache": md}, no_compile_layers={"cache": owner}
    )
    monkeypatch.setattr(indexer, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(compact, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(indexer.envs, "VLLM_ILU_DS4_CANDIDATE_FILTER", False)
    monkeypatch.setattr(
        compact.ilu_envs, "VLLM_ILU_V41_FP8_INDEXER_BACKEND", "ixformer_native"
    )

    def native(
        q, kv, cu_q, cu_kv, table, weights, ks, ke, lens, blocks, out, stride, width
    ):
        assert q.shape[0] == 150 and stride == 1 and width == 65536
        assert cu_q[-1] == 150 and cu_kv[-1] == 150 * width
        out.copy_(table)
        return case != "decline" or table[0, 0].item() == 3

    op = Mock(side_effect=native)
    fallback = Mock(side_effect=lambda **kw: kw["topk_indices_buffer"].fill_(42))
    monkeypatch.setattr(
        compact.ixfops, "try_indexer_mqa_candidate_topk_fp8", op, raising=False
    )
    monkeypatch.setattr(indexer, "_indexer_logits_and_topk", fallback)

    def run():
        indexer.ilu_sparse_attn_indexer(
            torch.empty(0),
            "cache",
            kv,
            q,
            None,
            weights,
            512,
            128,
            131072,
            131072,
            output,
            skip_k_cache_insert=True,
            candidate_blocks=candidates,
            candidate_block_size=8,
            candidate_write=case == "writer",
        )
        assert (output[0] == -1).all()

    run()
    if case == "consume":
        fallback.assert_not_called()
        assert (output[1:121] == 3).all() and (output[121:] == 7).all()
        # The next forward may reuse the very same chunk and tensor addresses.
        ctx = SimpleNamespace(
            attn_metadata=ctx.attn_metadata, no_compile_layers=ctx.no_compile_layers
        )
        chunk.block_table.fill_(9)
        run()
        assert (output[1:] == 9).all()
        assert op.call_count == 4
    else:
        # A late decline must overwrite the already completed first subchunk.
        fallback.assert_called_once()
        assert (output[1:] == 42).all()
        assert op.call_count == (2 if case == "decline" else 0)
