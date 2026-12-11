# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import vllm_iluvatar._C  # noqa: F401  (registers the CUDA kernels)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
ops = torch.ops._C_cache_ops


def indices(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def host_rows(n):
    # Distinguish both the source row and the lane within each row.
    return torch.arange(n * 144, dtype=torch.int32).reshape(n, 144).pin_memory()


@pytest.mark.parametrize("width", [64, 77])
def test_resolve_residency_independent_half_warp_votes(width):
    # The two logical warps of each ivcore11 wave vote differently.
    # The second case also leaves a partially populated final logical warp.
    hits = [i % 64 < 32 for i in range(width)]
    requested = [i if hits[i] else width + i for i in range(width)]
    host = host_rows(2 * width)
    hot = torch.empty(((width + 7) // 8, 8, 144), device="cuda", dtype=host.dtype)
    state = indices([list(range(width))])
    lru = state.short()
    out = torch.full_like(state, -99)
    miss = torch.full_like(out, -99)
    stats = torch.zeros(2, dtype=torch.uint64, device="cuda")

    ops.hisparse_resolve_residency(
        host,
        hot,
        indices([list(range(hot.size(0)))]),
        indices([requested]),
        out,
        state,
        lru,
        None,
        width,
        width,
        miss,
        stats,
    )

    slots = out.cpu()[0].tolist()
    assert sorted(slots) == list(range(width))
    assert state.cpu()[0, slots].tolist() == requested
    assert all(slots[i] == i for i in range(width) if hits[i])
    assert miss.tolist() == [[int(not hit) for hit in hits]]
    assert stats.tolist() == [sum(hits), width - sum(hits)]
    order = lru.tolist()[0]
    assert sorted(order) == list(range(width))
    assert set(order[-sum(hits) :]) == {i for i in range(width) if hits[i]}


def test_invalidate_written_slots_uses_request_state_row():
    initial = torch.arange(300, dtype=torch.int32).repeat(2, 1)
    initial[:, [31, 32, 63, 299]] = 17
    state = initial.cuda()
    args = (
        state,
        indices([1, -1, 0, 2]),
        indices([0, 1, 2, -1, 4, 3, 0]),
        torch.tensor([17, 17, 64, 17, 17, 17, -1], device="cuda"),
    )
    expected = initial.clone()
    expected[1, initial[1] == 17] = -1
    expected[0, 64] = -1
    for _ in range(2):
        ops.hisparse_invalidate_written_slots(*args)
        assert torch.equal(state.cpu(), expected)


@pytest.mark.parametrize("block_padding", [0, 3])
def test_gather_plan_misses_padding_and_attention_stride(block_padding):
    host = host_rows(8)
    expected = torch.full((3, 2 + block_padding, 144), -7, dtype=host.dtype)
    storage = expected.cuda()
    hot = storage[:, :2]
    attention = indices([[-99] * 4] * 2)
    ops.hisparse_gather_plan(
        host,
        hot,
        indices([[6, 3, 8, -1], [4, 5, 6, 7]]),
        indices([[4, 1, 3, -1], [0, 1, 2, 3]]),
        indices([[1, 0, 1, 1], [1, 1, 1, 1]]),
        indices([0, -1]),
        attention,
        5,
    )
    expected[2, 0] = host[6]
    expected[1, 1].zero_()
    assert torch.equal(storage.cpu(), expected)
    assert attention.tolist() == [[10, 1, 6, -1], [-1] * 4]


@pytest.mark.parametrize("block_padding", [0, 3])
def test_gather_compact_respects_per_request_counts(block_padding):
    host = host_rows(8)
    expected = torch.full((3, 2 + block_padding, 144), -7, dtype=host.dtype)
    storage = expected.cuda()
    hot = storage[:, :2]
    ops.hisparse_gather_compact(
        host,
        hot,
        indices([[7, 8, 1, 6, 5], [3, 4, 5, 0, 0], [2, 1, 0, 0, 0]]),
        indices([[2, 5, -1, 6, 0], [3, 4, 0, 0, 0], [0, 1, 4, 0, 0]]),
        indices([4, 1, 0]),
    )
    expected[1, 0] = host[7]
    expected[2, 1].zero_()
    expected[1, 1] = host[3]
    assert torch.equal(storage.cpu(), expected)


def test_resolve_residency_interleaved_hits_follow_lru():
    width = 77
    host = host_rows(2 * width)
    hot = torch.empty((10, 8, 144), device="cuda", dtype=host.dtype)
    slots = list(range(width))
    initial_lru = slots[::-1]
    hit_slots = {i for i in slots if i % 5 in (0, 2)}
    victims = [i for i in initial_lru if i not in hit_slots]
    requested = [i if i in hit_slots else width + i for i in slots]
    next_victim = iter(victims)
    expected_slots = [i if i in hit_slots else next(next_victim) for i in slots]
    state = indices([slots])
    lru = indices([initial_lru]).short()
    out = torch.full_like(state, -99)
    ops.hisparse_resolve_residency(
        host,
        hot,
        indices([list(range(10))]),
        indices([requested]),
        out,
        state,
        lru,
        None,
        width,
        width,
    )
    assert out.tolist() == [expected_slots]
    assert state.cpu()[0, expected_slots].tolist() == requested
    assert lru.tolist() == [victims + [i for i in initial_lru if i in hit_slots]]


def test_resolve_then_gather_compact_shared_cold_row():
    host = host_rows(8)
    # Two addressable rows plus three guard rows in each physical block.
    expected = torch.full((5, 5, 144), -7, dtype=host.dtype)
    expected[4, 1] = host[7]  # Logical token 1 is already hot.
    storage = expected.cuda()
    hot = storage[:, :2]
    # Logical tokens 0,1,2 map through source blocks [3,1] to host rows 6,7,2.
    requests = indices([[0, 1, 0], [2, 0, 1]])
    state = indices([[-1, 7, -1, -1]])
    lru = indices([[2, 0, 3, 1]]).short()
    out, miss, sources, destinations = [
        torch.full_like(requests, -99) for _ in range(4)
    ]
    counts = indices([-99, -99])

    ops.hisparse_resolve_residency(
        host,
        hot,
        indices([[4, 1]]),
        requests,
        out,
        state,
        lru,
        indices([0]),
        4,
        4,
        miss,
        request_ids=indices([0, 0]),
        source_block_table=indices([[3, 1]]),
        source_block_size=2,
        swap_host_physical_rows=sources,
        swap_device_physical_rows=destinations,
        swap_counts=counts,
    )
    # Victims 2 and 0 map through hot blocks [4,1] to physical rows 2 and 8.
    assert counts.tolist() == [2, 0]
    assert sources[0, :2].tolist() == [6, 2]
    assert destinations[0, :2].tolist() == [2, 8]
    assert miss.tolist() == [[1, 0, 0], [1, 0, 0]]
    assert out.tolist() == [[2, 9, 2], [8, 2, 9]]
    assert state.tolist() == [[2, 7, 6, -1]]

    ops.hisparse_gather_compact(host, hot, sources, destinations, counts)
    expected[1, 0] = host[6]
    expected[4, 0] = host[2]
    assert torch.equal(storage.cpu(), expected)
