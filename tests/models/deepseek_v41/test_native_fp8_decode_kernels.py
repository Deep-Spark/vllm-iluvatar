# SPDX-License-Identifier: Apache-2.0
"""GPU contracts for the grouped native FP8 metadata and greedy verification paths."""

from types import SimpleNamespace

import pytest
import torch
import triton
from ixformer.inference.functions.models.deepseek_v41 import (
    compute_swa_decode_indices_and_lens,
    qkv_rope_fp8_pt_insert,
)

from vllm_iluvatar.ilu_util.arch import is_ivcore30
from vllm_iluvatar.model_executor.kernels.attention.dsa.draft_context_kv import (
    store_context,
    supported,
)
from vllm_iluvatar.model_executor.kernels.attention.dsa.grouped_swa import NativeRefresh
from vllm_iluvatar.models.deepseek_v41.target_vocab import _greedy_key, _verify

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize("n,q,w", [(1, 1, 128), (4, 6, 128), (9, 4, 65), (20, 6, 128)])
def test_grouped_swa_updates_live_buffers(n, q, w):
    t = n * q

    def tensor(x, dtype=torch.int32):
        return torch.as_tensor(x, device="cuda", dtype=dtype)

    qsl = tensor([q * i for i in range(n + 1)])
    seq = tensor([q + 129 + (i * 17) for i in range(n)])
    req = tensor([i // q for i in range(t)])
    rows = []
    for g in range(3):
        source = torch.arange(t, device="cuda", dtype=torch.int64) + 16
        source[::7] = -1
        source[1::13] = 0
        block = (
            torch.arange(64 * n, device="cuda", dtype=torch.int32).reshape(n, 64) % 19
        )
        block[:, 2::7] = 0
        block[:, 3::11] = -1
        b = SimpleNamespace(
            block_size=16,
            window_size=w,
            decode_swa_indices=torch.full(
                (t + 5, 1, w), -99, device="cuda", dtype=torch.int32
            ),
            decode_swa_lens=torch.full((t + 5,), -9, device="cuda", dtype=torch.int32),
        )
        m = SimpleNamespace(
            query_start_loc=qsl,
            seq_lens=seq,
            token_to_req_indices=req,
            replay_start=tensor([i * 2 for i in range(n)]),
            block_table=block,
            slot_mapping=source.clone(),
            is_valid_token=source >= 0,
            causal=True,
            num_prefills=0,
            num_decode_tokens=t,
        )
        rows.append((source, b, m))
    p = NativeRefresh(rows, t)
    for j in range(2):
        if j:
            seq.add_(2)
            rows[0][0][0] = 17
        expected = []
        for src, b, m in rows:
            valid = src >= 16
            ind = b.decode_swa_indices.clone()
            lens = b.decode_swa_lens.clone()
            lens[t:] = 0
            compute_swa_decode_indices_and_lens(
                swa_indices=ind,
                swa_lens=lens,
                window_size=w,
                query_start_loc=qsl,
                seq_lens=seq,
                token_to_req_indices=req,
                is_valid_token=valid,
                block_table=m.block_table,
                block_size=16,
                num_decode_tokens=t,
                replay_start=m.replay_start,
            )
            expected.append((src.masked_fill(~valid, -1), valid, ind, lens))
        p.replay()
        for (_, b, m), expect in zip(rows, expected):
            for actual, want in zip(
                (
                    m.slot_mapping,
                    m.is_valid_token,
                    b.decode_swa_indices,
                    b.decode_swa_lens,
                ),
                expect,
            ):
                torch.testing.assert_close(actual, want, rtol=0, atol=0)


@pytest.mark.skipif(
    not is_ivcore30(), reason="native FP8 KV insertion requires ivcore30"
)
def test_grouped_context_kv_avoids_double_rounding():
    # The first pair yields +/-1.064453125. BF16 would round to the E4M3
    # midpoint +/-1.0625 and then to +/-1.0 instead of +/-1.125.
    kv = torch.zeros((1, 512), dtype=torch.bfloat16, device="cuda")
    kv[0, 448:452] = torch.tensor([1, -1, -1, -1], device="cuda")
    trig = torch.zeros((1, 64), device="cuda", dtype=torch.float32)
    trig[:, :32] = 0.998046875
    trig[:, 32:] = 0.06640625
    cache = torch.zeros((1, 8, 512), device="cuda").to(torch.float8_e4m3fn)
    slots = torch.zeros(1, device="cuda", dtype=torch.int32)
    pos = torch.zeros(1, device="cuda", dtype=torch.int64)
    store_context([(kv, cache, slots, trig, 1.0)], pos)
    assert cache[0, 0, 448:452].float().tolist() == [1.125, -0.9375, -0.9375, -1.125]


@pytest.mark.skipif(
    not is_ivcore30(), reason="native FP8 KV insertion requires ivcore30"
)
@pytest.mark.parametrize("n,count", [(7, 1), (120, 3), (121, 3)])
def test_grouped_context_kv_bytes(n, count):
    dev = "cuda"
    pos = torch.arange(n, device=dev, dtype=torch.int64)
    pos[0] = -1
    cat = []
    refs = []
    for layer in range(count):
        kv = torch.randn(n, 512, device=dev, dtype=torch.bfloat16)
        slots = torch.arange(n, device=dev, dtype=torch.int32)
        slots[::9] = -1
        cache = torch.zeros((n // 8 + 1, 8, 512), device=dev).to(torch.float8_e4m3fn)
        cs = torch.rand(n, 64, device=dev)
        scale = (1.0, 0.25, 1.5)[layer]
        rq = torch.zeros((n, 1, 512), device=dev, dtype=torch.bfloat16)
        ref = cache.clone()
        qkv_rope_fp8_pt_insert(
            rq, ref, kv.clone(), slots, pos, cs, scale, backend="ixformer_native"
        )
        assert supported(kv, cache, slots, pos, cs, scale)
        cat.append((kv, cache, slots, cs, scale))
        refs.append(ref)
    store_context(cat, pos)
    for ref, row in zip(refs, cat):
        assert torch.equal(ref.view(torch.uint8), row[1].view(torch.uint8)), int(
            (ref.view(torch.uint8) != row[1].view(torch.uint8)).sum()
        )


@pytest.mark.parametrize(
    "peers,n,width,cap,v", [(8, 20, 6, 123, 16160), (16, 9, 4, 54, 8080)]
)
def test_target_shard_ties_and_rejection(peers, n, width, cap, v):
    dev = "cuda"
    rows = peers * cap
    keys = torch.empty(peers, rows, dtype=torch.int64, device=dev)
    parts = torch.randint(-5, 6, (peers, rows, v), device=dev).to(torch.bfloat16)
    for i in range(peers):
        _greedy_key[(rows,)](
            parts[i], keys[i], v, i * v, TILE=triton.next_power_of_2(v)
        )
    wins = parts.transpose(0, 1).reshape(rows, -1).argmax(1)
    assert torch.equal(wins, (2147483647 - (keys.max(0).values & 0x7FFFFFFF)))
    owner = 1
    w = wins[owner * cap : owner * cap + n * width].view(n, width)
    ids = torch.zeros_like(w, dtype=torch.int32)
    ids[:, 1:] = w[:, :-1]
    for i in range(n):
        if i % width:
            ids[i, i % width] = -1
    indices = torch.arange(n * width, device=dev, dtype=torch.int64)
    mapping = indices[:n].int()
    pos = torch.full_like(indices, 1000)
    p = torch.zeros_like(mapping)
    seq = p + 100
    out = w.clone()
    counts = mapping.clone()
    rej = mapping.clone()
    _verify[(n,)](
        keys,
        ids,
        pos,
        indices,
        mapping,
        p,
        seq,
        out,
        counts,
        rej,
        owner * cap,
        rows,
        peers,
        width,
        triton.next_power_of_2(width),
    )
    for i in range(n):
        cnt = i % width or width
        assert counts[i].item() == cnt and rej[i].item() == width - cnt
        assert torch.equal(w[i, :cnt], out[i, :cnt]) and torch.all(out[i, cnt:] == -1)
