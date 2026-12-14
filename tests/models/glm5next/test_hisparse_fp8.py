# SPDX-License-Identifier: Apache-2.0
"""GLM5Next HiSparse E4M3 cache and pool4 regression tests."""

import pytest
import torch

from vllm_iluvatar.v1.attention.backends.mla.index_group import hisparse_row_layout


def test_nope_fp8_cache_layout():
    assert hisparse_row_layout(None, head_size=512, kv_cache_dtype="fp8_e4m3") == (
        512,
        torch.float8_e4m3fn,
    )
    assert hisparse_row_layout(None, head_size=640, kv_cache_dtype="fp8_glm_dsa") == (
        640,
        torch.uint8,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_hisparse_pool4_compaction():
    from vllm_iluvatar.models.glm5next.attention import _pack_hisparse_fp8

    # Logical pools can be scattered across hot slots, with a partial tail
    # after unused selections. Each output row must begin on its own pool.
    ids = torch.full((3, 2304), -1, device="cuda", dtype=torch.int32)
    ids[0, :4] = torch.tensor([17, 6, 0, 91], device="cuda")
    ids[0, 2048:2051] = torch.tensor([12, 13, 51], device="cuda")
    ids[1, 2048] = 7
    ordered = torch.zeros((3, 2176), device="cuda", dtype=torch.int32)
    starts = torch.empty((3, 576), device="cuda", dtype=torch.int32)
    _pack_hisparse_fp8[(3,)](ids, ordered, starts, ids.stride(0), 2176, 576, 4096)
    assert ordered[0, :7].tolist() == [17, 6, 0, 91, 12, 13, 51]
    assert ordered[1, 0].item() == 7
    assert starts[0, :3].tolist() == [0, 4, -1]
    assert starts[1, :2].tolist() == [2176, -1]
    assert (starts[2] == -1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("paged", [False, True])
def test_hisparse_pool4_kv_rows(paged):
    from vllm_iluvatar.models.glm5next.attention import _hisparse_pool4_inputs

    ids = torch.full((3, 2304), -1, device="cuda", dtype=torch.int32)
    first = [12, 13, 14, 15] if paged else [13, 6, 19, 2]
    tail = [4, 5, 6] if paged else [17, 1, 0]
    ids[0, :4] = torch.tensor(first, device="cuda")
    ids[0, 2048:2051] = torch.tensor(tail, device="cuda")
    ids[1, 2048] = 8
    lengths = torch.tensor([7, 1, 0], device="cuda", dtype=torch.int32)
    kv = (
        torch.arange(20, device="cuda", dtype=torch.uint8)[:, None]
        .expand(-1, 512)
        .contiguous()
        .view(torch.float8_e4m3fn)
    )
    cache, pools = _hisparse_pool4_inputs(kv, ids[:, :2176], lengths, paged=paged)
    assert (cache.data_ptr() == kv.data_ptr()) == paged
    for row, expected in enumerate([first + tail, [8], []]):
        valid = pools[row, 0]
        used = (len(expected) + 3) // 4
        assert (valid[used:] == -1).all()
        rows = (valid[:used, None] + torch.arange(4, device="cuda")).flatten()[
            : len(expected)
        ]
        assert cache.view(torch.uint8)[rows, 0, 0].tolist() == expected
