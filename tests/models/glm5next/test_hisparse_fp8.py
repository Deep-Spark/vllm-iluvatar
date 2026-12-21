# SPDX-License-Identifier: Apache-2.0
"""GLM5Next HiSparse FP8 per-token index regression tests."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("width", [2176, 2177])
def test_hisparse_token_indices(width):
    from vllm_iluvatar.models.glm5next.attention import _hisparse_token_indices

    ids = torch.full((3, 2304), -1, device="cuda", dtype=torch.int32)
    ids[0, :4] = torch.tensor([17, 6, 0, 91], device="cuda")
    ids[0, 2048:2051] = torch.tensor([12, 13, 51], device="cuda")
    ids[1, width - 1] = 7
    kv = torch.full((92, 1, 512), 127, device="cuda", dtype=torch.uint8)
    compact = _hisparse_token_indices(ids[:, :width], kv)
    assert torch.count_nonzero(kv[0]).item() == 0
    assert torch.all(kv[1:] == 127)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compact = _hisparse_token_indices(ids[:, :width], kv)
    kv[0].fill_(127)
    graph.replay()
    assert torch.count_nonzero(kv[0]).item() == 0
    assert torch.all(kv[1:] == 127)

    assert compact.shape == (3, 1, (width + 63) // 64 * 64)
    assert compact[0, 0, :7].tolist() == [17, 6, 0, 91, 12, 13, 51]
    assert compact[1, 0, 0].item() == 7
    assert torch.count_nonzero(compact[0, 0, 7:]).item() == 0
    assert torch.count_nonzero(compact[1, 0, 1:]).item() == 0
    assert torch.count_nonzero(compact[2]).item() == 0


def test_hisparse_fp8_dispatch_uses_original_kv(monkeypatch):
    from types import SimpleNamespace

    from vllm_iluvatar.models.glm5next import attention

    q = torch.zeros((3, 16, 512), dtype=torch.bfloat16)
    q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    q_scale = torch.ones((3, 16))
    kv_scale = torch.ones(1)
    decode_kv = torch.empty((2, 64, 512), dtype=torch.float8_e4m3fn)
    prefill_kv = torch.empty_like(decode_kv)
    segments = [
        (q[:1], decode_kv, torch.zeros((1, 64), dtype=torch.int32)),
        (q[1:], prefill_kv, torch.zeros((2, 64), dtype=torch.int32)),
    ]

    calls = []
    monkeypatch.setattr(
        attention.ixfops, "dynamic_scaled_fp8_quant", lambda *args: None
    )
    monkeypatch.setattr(
        attention, "_hisparse_token_indices", lambda ids, kv: ids.unsqueeze(1)
    )
    monkeypatch.setattr(
        attention.ixfops, "flash_mla_sparse_fwd", lambda **kwargs: calls.append(kwargs)
    )

    def run_segments(query, cache, metadata, backend, attend):
        for rows, kv, indices in segments:
            lengths = torch.full((rows.shape[0],), 64, dtype=torch.int32)
            attend(rows, kv, indices, lengths, backend=backend)
        return query

    impl = SimpleNamespace(
        _fp8_mla_scratch={
            "q_fp8": q_fp8,
            "q_scale": q_scale,
            "unit_kv_scale": kv_scale,
        },
        _forward_hisparse=run_segments,
        softmax_scale=1 / 16,
    )
    layer = SimpleNamespace(hisparse_cache=object())
    assert attention._fp8_mla_forward_mqa(impl, q, decode_kv, None, layer) is q

    assert len(calls) == 2
    for offset, (call, (rows, kv, indices)) in zip((0, 1), zip(calls, segments)):
        assert call["backend"] == "ixattn"
        assert call["kpool"] == 1
        assert call["kv"].data_ptr() == kv.data_ptr()
        assert call["kv"].shape == (128, 1, 512)
        assert call["indices"].data_ptr() == indices.data_ptr()
        assert call["output"] is rows
        assert call["q"].data_ptr() == q_fp8[offset:].data_ptr()
        assert call["q_scale"].data_ptr() == q_scale[offset:].data_ptr()
        assert call["kv_scale"] is kv_scale
        assert call["topk_length"].tolist() == [64] * rows.shape[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("heads", [16, 32, 64])
def test_hisparse_fp8_ixattn_replay(heads):
    """Replay sparse MLA with new physical rows and a poisoned null row."""
    from types import SimpleNamespace

    from vllm_iluvatar.models.glm5next import attention

    if not attention.is_ivcore30():
        pytest.skip("FP8 NoPE MLA requires ivcore30")

    sizes = [1, 3, 63, 64, 65]
    n = len(sizes)
    rng = torch.Generator(device="cuda").manual_seed(1)
    query = torch.randn(n, heads, 512, device="cuda", generator=rng).bfloat16()
    q = torch.empty_like(query)
    kv = torch.randn(512, 1, 512, device="cuda", generator=rng).to(torch.float8_e4m3fn)
    ids = torch.full((n, 2176), -1, device="cuda", dtype=torch.int32)
    lengths = torch.tensor(sizes, device="cuda", dtype=torch.int32)
    for i, size in enumerate(sizes):
        # Leave holes between valid entries, including across the 64-token tile.
        physical = torch.randperm(511, device="cuda", generator=rng)[:size] + 1
        ids[i, : 2 * size : 2] = physical

    def dispatch(rows, cache, metadata, backend, attend):
        return attend(rows, cache, ids, lengths, backend=backend)

    q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    scales = torch.empty((n, heads), device="cuda")
    impl = SimpleNamespace(
        _fp8_mla_scratch={
            "q_fp8": q_fp8,
            "q_scale": scales,
            "unit_kv_scale": torch.ones(1, device="cuda"),
        },
        _forward_hisparse=dispatch,
        softmax_scale=1 / 16,
    )
    layer = SimpleNamespace(hisparse_cache=object())

    def run():
        q.copy_(query)  # Forward overwrites the query with the attention output.
        attention._fp8_mla_forward_mqa(impl, q, kv, None, layer)

    def check():
        assert torch.isfinite(q).all()
        decoded = q_fp8.float() * scales.unsqueeze(-1)
        cache = kv.float()[:, 0]
        for i, size in enumerate(sizes):
            values = cache[ids[i, : 2 * size : 2].long()]
            scores = decoded[i] @ values.T * impl.softmax_scale
            ref = scores.softmax(-1) @ values
            # Allow FP8 attention rounding while checking each head independently.
            error = torch.linalg.vector_norm(q[i].float() - ref, dim=-1)
            assert torch.all(error < 0.08 * torch.linalg.vector_norm(ref, dim=-1))

    run()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    ids.copy_(torch.where(ids > 0, 512 - ids, ids))
    kv[0].view(torch.uint8).fill_(0x7F)  # E4M3 NaN in masked lanes.
    graph.replay()
    assert torch.count_nonzero(kv[0].view(torch.uint8)) == 0
    check()
