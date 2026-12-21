# SPDX-License-Identifier: Apache-2.0
"""FP8 cache pages must zero even when the block tensor is not contiguous."""

import torch

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl.base_worker import (
    _zero_cache_rows,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common import (
    fp8_zero,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_zero import (
    zero_cache_block_tail,
    zero_cache_rows,
    zero_tensor,
)


def test_zero_cache_rows_contiguous_fp8():
    cache = torch.arange(24, dtype=torch.uint8).reshape(4, 6).to(torch.float8_e4m3fn)
    rows = torch.tensor([1, 3])
    _zero_cache_rows(cache, rows)
    assert torch.count_nonzero(cache[1].float()) == 0
    assert torch.count_nonzero(cache[3].float()) == 0
    assert torch.count_nonzero(cache[0].float()) != 0
    assert torch.count_nonzero(cache[2].float()) != 0


def test_zero_cache_rows_noncontiguous_fp8():
    storage = torch.arange(24, dtype=torch.uint8)
    cache = torch.as_strided(storage, (4, 6), (1, 4)).view(torch.float8_e4m3fn)
    assert not cache.is_contiguous()
    before = cache.clone()
    _zero_cache_rows(cache, torch.tensor([0, 2]))
    assert torch.count_nonzero(cache[0].float()) == 0
    assert torch.count_nonzero(cache[2].float()) == 0
    assert torch.equal(cache[1], before[1])
    assert torch.equal(cache[3], before[3])


def test_zero_cache_rows_noncontiguous_last_stride_one():
    storage = torch.arange(48, dtype=torch.uint8).reshape(4, 12)
    cache = storage[:, :6].view(torch.float8_e4m3fn)
    assert not cache.is_contiguous()
    assert cache.stride(-1) == 1
    before_gap = storage[:, 6:].clone()
    _zero_cache_rows(cache, torch.tensor([0, 2]))
    assert torch.count_nonzero(cache[0].float()) == 0
    assert torch.count_nonzero(cache[2].float()) == 0
    assert torch.count_nonzero(cache[1].float()) != 0
    assert torch.equal(storage[:, 6:], before_gap)


def test_zero_cache_block_tail_fp8_partial():
    cache = torch.arange(24, dtype=torch.uint8).reshape(4, 6).to(torch.float8_e4m3fn)
    before = cache.clone()
    zero_cache_block_tail(cache, 1, 3)
    assert torch.count_nonzero(cache[1, 3:].float()) == 0
    assert torch.equal(cache[1, :3], before[1, :3])
    assert torch.equal(cache[0], before[0])


def test_zero_cache_rows_fp8_last_stride_not_one_uses_byte_view():
    storage = torch.arange(24, dtype=torch.uint8)
    cache = torch.as_strided(storage, (4, 6), (1, 4)).view(torch.float8_e4m3fn)
    assert cache.stride(-1) != 1
    before = cache.clone()
    zero_cache_rows(cache, torch.tensor([1, 3]))
    assert torch.count_nonzero(cache[1].float()) == 0
    assert torch.count_nonzero(cache[3].float()) == 0
    assert torch.equal(cache[0], before[0])
    assert torch.equal(cache[2], before[2])


def test_zero_tensor_fp8_noncontiguous_row():
    storage = torch.arange(24, dtype=torch.uint8)
    cache = torch.as_strided(storage, (4, 6), (1, 4)).view(torch.float8_e4m3fn)
    row = cache[2]
    assert not row.is_contiguous()
    before = cache.clone()
    zero_tensor(row)
    assert torch.count_nonzero(cache[2].float()) == 0
    assert torch.equal(cache[1], before[1])
    assert torch.equal(cache[3], before[3])


def test_byte_view_falls_back_to_set(monkeypatch):
    cache = torch.arange(12, dtype=torch.uint8).reshape(3, 4).to(torch.float8_e4m3fn)
    real_view = torch.Tensor.view

    def _view(self, *args, **kwargs):
        if args == (torch.uint8,) or kwargs.get("dtype") == torch.uint8:
            raise RuntimeError("forced view failure")
        return real_view(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "view", _view)
    before = cache.clone()
    view = fp8_zero._byte_view(cache)
    assert view.dtype == torch.uint8
    assert view.data_ptr() == cache.data_ptr()
    zero_cache_rows(cache, torch.tensor([1]))
    assert torch.count_nonzero(cache[1].float()) == 0
    assert torch.equal(cache[0], before[0])
    assert torch.equal(cache[2], before[2])
