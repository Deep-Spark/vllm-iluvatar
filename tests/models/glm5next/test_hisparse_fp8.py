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
