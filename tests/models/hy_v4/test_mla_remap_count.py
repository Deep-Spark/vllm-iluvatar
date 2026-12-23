# SPDX-License-Identifier: Apache-2.0
"""Sparse remapping preserves logical order and the valid-prefix count."""

from types import SimpleNamespace

import pytest
import torch

from vllm_iluvatar.models.hy_v4.mla_remap_count import try_fused_prefill_remap

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)


@pytest.mark.parametrize("rows", [4096, 4480, 6144])
def test_remap_matches_indexing(rows):
    torch.manual_seed(79)
    table = torch.randperm(4 * 67, device="cuda", dtype=torch.int32).view(4, 67)
    request_ids = torch.arange(rows, device="cuda", dtype=torch.int32) % 4
    indices = torch.randint(0, 67 * 64, (rows, 2048), dtype=torch.int32, device="cuda")
    lengths = torch.arange(rows, device="cuda") % 2049
    indices[torch.arange(2048, device="cuda")[None, :] >= lengths[:, None]] = -1
    # Include a page outside the block table, which must remain invalid.
    indices[1, 0] = 67 * 64
    metadata = SimpleNamespace(
        req_id_per_token=request_ids,
        block_table=table,
        block_size=64,
        num_decodes=0,
        num_prefills=4,
    )
    mapped, count = try_fused_prefill_remap(indices, metadata)
    pages = indices.long() // 64
    valid = (indices >= 0) & (pages < table.shape[1])
    expected = (
        table[request_ids.long()[:, None], pages.clamp(0, 66)] * 64 + indices % 64
    )
    expected = torch.where(valid, expected, -1)
    torch.testing.assert_close(mapped, expected, rtol=0, atol=0)
    torch.testing.assert_close(count, (expected >= 0).sum(1).int(), rtol=0, atol=0)


def test_mixed_decode_keeps_original_path():
    indices = torch.zeros(4096, 2048, device="cuda", dtype=torch.int32)
    metadata = SimpleNamespace(
        req_id_per_token=torch.zeros(4096, device="cuda", dtype=torch.int32),
        block_table=torch.zeros(1, 64, device="cuda", dtype=torch.int32),
        block_size=64,
        num_decodes=1,
        num_prefills=1,
    )
    assert try_fused_prefill_remap(indices, metadata) is None
