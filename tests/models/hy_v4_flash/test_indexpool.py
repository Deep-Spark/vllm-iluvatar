# SPDX-License-Identifier: Apache-2.0
"""Paged IndexPool scoring bounds and causal recall on eager and capture shapes."""

from types import SimpleNamespace

import pytest
import torch

from tests.conftest import requires_cuda
from vllm_iluvatar.models.hy_v4_flash import indexpool


@requires_cuda
@pytest.mark.parametrize("context_limit", [4096, 32768])
@torch.inference_mode()
def test_batch_bounded_group_recall(context_limit, monkeypatch):
    page = 64
    positions = [2047, 2048, 2061, 2062]
    n = len(positions)
    device = "cuda"
    # The last request schedules two tokens within the batch.
    seq_lens = torch.tensor([2048, 2049, 2063], dtype=torch.int32, device=device)
    starts = torch.tensor([0, 1, 2, 4], dtype=torch.int32, device=device)
    owners = torch.tensor([0, 1, 2, 2], dtype=torch.int32, device=device)
    pages = 33
    table = (
        torch.arange(3 * pages, dtype=torch.int32, device=device)
        .view(3, pages)
        .flip(1)
        .contiguous()
    )
    pooled = torch.empty(
        (3 * pages * page // 4, 128), dtype=torch.bfloat16, device=device
    )
    # Monotone unique scores for complete groups, independent of their physical page.
    for req in range(3):
        group = torch.arange(pages * page // 4, device=device)
        slots = table[req, group // (page // 4)].long() * (page // 4) + group % (
            page // 4
        )
        pooled[slots] = 0
        # Two exact BF16 components encode integer scores above 256 without ties.
        pooled[slots, 0] = (group // 16).to(torch.bfloat16)
        pooled[slots, 1] = (group % 16).to(torch.bfloat16)
    q = torch.zeros((n, 16, 128), dtype=torch.bfloat16, device=device)
    q[:, :, 0] = 16
    q[:, :, 1] = 1
    weights = torch.ones((n, 16), dtype=torch.bfloat16, device=device)
    meta = SimpleNamespace(
        block_size=page,
        block_table=table,
        req_id_per_token=owners,
        query_start_loc=starts,
        seq_lens=seq_lens,
        num_actual_tokens=n,
    )
    idx = torch.empty((n, 1, 2048), dtype=torch.int32, device=device)
    lens = torch.empty(n, dtype=torch.int32, device=device)
    pool = SimpleNamespace(
        max_groups=context_limit // 4, fuse_topk=context_limit <= 4096
    )
    grids = []
    scores = indexpool._scores

    class RecordGrid:
        def __getitem__(self, grid):
            grids.append(grid)
            return scores[grid]

    monkeypatch.setattr(indexpool, "_scores", RecordGrid())
    for limit in (2063, context_limit):
        meta.max_seq_len = limit
        indexpool.FlashIndexPool._select_groups(
            pool, q, weights, pooled, meta, idx, lens
        )
        assert grids[-1] == ((limit + page - 1) // page * (page // 4), n)
        for i, p in enumerate(positions):
            group, offset = divmod(p, 4)
            first = max(0, group - 511)
            tokens = torch.arange(first * 4, p + 1, device=device)
            request = min(i, 2)
            expected = table[request, tokens // page] * page + tokens % page
            count = min(511, group) * 4 + offset + 1
            assert lens[i].item() == count
            torch.testing.assert_close(
                idx[i, 0, :count].long().sort().values,
                expected.sort().values,
                atol=0,
                rtol=0,
            )
            assert (idx[i, 0, count:] == -1).all()


@requires_cuda
@torch.inference_mode()
def test_indexpool_group_origin_replay():
    """Split two groups across decode, then reclose after speculative rejection."""
    # Requests in distinct physical blocks close their groups on later replays.
    page = 64
    with torch.device("cuda"):
        raw = torch.zeros(3 * page, 128, dtype=torch.bfloat16)
        groups = torch.full((3 * page,), -1, dtype=torch.int32)
        table = torch.tensor([[2], [1]], dtype=torch.int32)
        owners = torch.arange(2, dtype=torch.int32)
        start = torch.arange(3, dtype=torch.int32)
        seq = torch.ones(2, dtype=torch.int32)
        slots = table[:, 0].long() * page
        axes = torch.tensor([[2, 8], [3, 9], [4, 10]])
        origins = torch.empty_like(axes)
        closed = torch.empty(2, dtype=torch.long)
        rows = torch.zeros(2, 128, dtype=torch.bfloat16)
        out = torch.empty(2, 4, 128)

    def step():
        indexpool._group_inputs[(2,)](
            rows,
            owners,
            start,
            seq,
            table,
            slots,
            raw,
            out,
            closed,
            origins,
            axes,
            groups,
            2,
            page,
            1,
            len(raw),
        )

    step()
    expected = axes.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for offset in (1, 2, 3, 2, 3):
        seq.fill_(offset + 1)
        slots.copy_(table[:, 0].long() * page + offset)
        axes.add_(1)
        graph.replay()
        if offset == 3:
            torch.testing.assert_close(origins, expected)


def _ropes():
    from vllm_iluvatar.models.hy_v4.attention import build_hy4_ropes

    with torch.device("cuda"):
        return build_hy4_ropes(
            64,
            4096,
            dict(
                rope_type="default",
                rope_theta=10000000,
                mrope_section=[12, 10, 10],
                mrope_interleaved=True,
            ),
        )


@requires_cuda
@pytest.mark.parametrize("heads", [1, 16])
@torch.inference_mode()
@pytest.mark.parametrize("cuda_op", [True, False])
def test_indexpool_mrope_matches_axis_reference(default_vllm_config, heads, cuda_op):
    rotary, mrope = _ropes()
    with torch.device("cuda"):
        x = torch.randn(3, heads, 64, dtype=torch.bfloat16)
        positions = torch.tensor([[2, 2049, 2057], [3, 2050, 2057], [4, 2051, 2057]])
    if heads == 1:
        x = x.squeeze(1)
    # Interleave 10 triples of complex channels, then two temporal pairs.
    rotate = rotary.forward_cuda if cuda_op else rotary.forward_native
    planes = [rotate(row, x.clone(), None)[0] for row in positions]
    expected = planes[0].clone()
    for pair in range(30):
        part = slice(2 * pair, 2 * pair + 2)
        expected[..., part] = planes[pair % 3][..., part]
    actual = indexpool._index_rope(rotary, mrope, positions, x, cuda_op)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    text = positions[:1].expand(3, -1)
    torch.testing.assert_close(
        indexpool._index_rope(rotary, mrope, text, x, cuda_op),
        planes[0],
        rtol=0,
        atol=0,
    )


@requires_cuda
@torch.inference_mode()
def test_indexpool_visual_chunk_recall(default_vllm_config, monkeypatch):
    """Compare against a full coordinate table even when the group spans calls."""
    with torch.device("cuda"):
        rotary, mrope = _ropes()
        pool = indexpool.FlashIndexPool(
            SimpleNamespace(q_lora_rank=128, hidden_size=128, rms_norm_eps=1e-5), 4096
        )
        pool.intra_group_ape.zero_()
        table = torch.arange(48, dtype=torch.int32).view(1, -1)
        tokens = torch.arange(3072)
        x = torch.randn(3072, 128)
        # Same visual grid as test_flash_image_positions_preserve_token_history.
        axes = tokens.repeat(3, 1)
        axes[:, 2:10] = torch.tensor([[2] * 8, [2] * 4 + [3] * 4, [2, 3, 4, 5] * 2])
        axes[:, 10:] -= 4
        meta = SimpleNamespace(
            block_size=64,
            block_table=table,
            req_id_per_token=torch.zeros(3072, dtype=torch.int32),
        )
        cache = SimpleNamespace(
            raw_index_keys=torch.empty_like(x),
            pooled_index_keys=torch.empty(768, 128),
            group_positions=SimpleNamespace(
                kv_cache=torch.empty(3072, dtype=torch.int32)
            ),
        )

    rotate = indexpool._index_rope

    def run():
        cache.group_positions.kv_cache.fill_(-1)
        result = []
        for start, end in ((0, 6), (6, 1030), (1030, 2054), (2054, 3071), (3071, 3072)):
            meta.num_actual_tokens = end - start
            meta.max_seq_len = end
            meta.seq_lens = torch.tensor([end], device="cuda", dtype=torch.int32)
            meta.query_start_loc = torch.tensor(
                [0, end - start], device="cuda", dtype=torch.int32
            )
            meta.slot_mapping = tokens[start:end]
            inp = x[start:end]
            idx, _ = pool(
                inp, inp, axes[:, start:end], rotary, cache, meta, mrope=mrope
            )
            if end == 1030:
                early = cache.pooled_index_keys[1].clone()
            if end > 2048:
                result.append(idx.sort(-1).values)
        return early, torch.cat(result)

    def reference(rotary, mrope, positions, values, fp32_compute):
        rows = meta.slot_mapping
        if values.ndim == 2:
            rows = rows // 4 * 4
        return rotate(rotary, mrope, axes[:, rows], values, fp32_compute)

    actual = run()
    monkeypatch.setattr(indexpool, "_index_rope", reference)
    torch.testing.assert_close(actual, run(), rtol=0, atol=0)
