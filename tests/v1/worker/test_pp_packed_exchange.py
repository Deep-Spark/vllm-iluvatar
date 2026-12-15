# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ivcore30 packed async PP exchange and async INT8 decode."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_iluvatar.distributed import parallel_state as ps_impl
from vllm_iluvatar.models.deepseek_v41 import _prefill_pp_codec as codec
from vllm_iluvatar.v1.worker.pp_exchange import (
    PackedPPExchange,
    exchange_for_step,
    int8_prefill_schema,
    pack_layout,
    schema_pp_exchange,
    tensor_schema,
)

BASE = (("hidden_states", (4, 5120), torch.bfloat16),)
INT8 = (
    ("hidden_states", (4, 5120), torch.int8),
    ("prefill_pp_scale", (40,), torch.float32),
)


def _group(rank=0, size=2):
    return SimpleNamespace(
        rank_in_group=rank,
        is_first_rank=rank == 0,
        world_size=size,
        ranks=list(range(size)),
        device_group="g",
        isend_tensor_dict=None,
        irecv_tensor_dict=None,
    )


def _step(rows, counts):
    return SimpleNamespace(
        total_num_scheduled_tokens=rows, num_scheduled_tokens=dict(enumerate(counts))
    )


def test_schema_order_and_int8_sender_selection(monkeypatch):
    tensors = {
        "pre_mix": torch.empty(1, 4),
        "hidden_states": torch.empty(1, 4, 5120, dtype=torch.bfloat16),
        "input_ids": torch.empty(1, dtype=torch.int32),
    }
    schema = tensor_schema(tensors)
    assert schema == tensor_schema(dict(reversed(tensors.items())))
    assert [e[0] for e in schema] == ["hidden_states", "input_ids", "pre_mix"]
    monkeypatch.setattr(codec, "codec_available", lambda: True)
    assert int8_prefill_schema(schema, _group(), "0, 2") == (
        INT8[0],
        *schema[1:],
        INT8[1],
    )
    assert int8_prefill_schema(schema, _group(1), "0, 2") is None
    assert (
        int8_prefill_schema(
            (("hidden_states", (513,), torch.bfloat16),), _group(), "all"
        )
        is None
    )
    monkeypatch.setattr(codec, "codec_available", lambda: False)
    assert int8_prefill_schema(schema, _group(), "all") is None


@pytest.mark.parametrize(
    "rows,counts,encoded",
    [
        (1, [1], False),
        (128, [128], False),
        (129, [129], True),
        (8192, [4096, 4096], True),
    ],
)
def test_pp4_partial_quantization_both_ends_agree(rows, counts, encoded):
    # Only hop 1 -> 2 is quantized. Check both endpoints of every hop.
    wires = []
    for rank in range(4):
        group = _group(rank, 4)
        packed = PackedPPExchange("cuda", rank, [BASE] * 3, [None, INT8, None])
        with (
            patch.object(packed, "send") as send,
            patch.object(packed, "recv") as recv,
            packed.for_step(group, _step(rows, counts)),
        ):
            if rank:
                group.irecv_tensor_dict()
                assert recv.call_args.args[2] == wires[-1]
            if rank < 3:
                group.isend_tensor_dict({})
                wires.append(send.call_args.args[3])
        assert group.isend_tensor_dict is None and group.irecv_tensor_dict is None
    assert wires == [BASE, INT8 if encoded else BASE, BASE]


@pytest.mark.parametrize("counts", [[8191, 1], [], [8191]])
def test_mixed_or_unknown_batch_falls_back_on_every_rank(counts):
    for rank in range(4):
        group = _group(rank, 4)
        packed = PackedPPExchange("cuda", rank, [BASE] * 3, [INT8, None, None])
        waited = []
        packed._send_works[0] = SimpleNamespace(
            wait=lambda waited=waited: waited.append(1)
        )
        with packed.for_step(group, _step(8192, counts)):
            assert group.isend_tensor_dict is None and group.irecv_tensor_dict is None
            assert waited == [1]
        assert packed.stats["fallbacks"] == 1


def test_unquantized_mixed_batch_and_error_restore_hooks():
    group = _group()
    packed = PackedPPExchange("cuda", 0, [BASE], [None])
    with (
        pytest.raises(ValueError, match="keys"),
        packed.for_step(group, _step(129, [128, 1])),
    ):
        group.isend_tensor_dict({})
    assert group.isend_tensor_dict is None and group.irecv_tensor_dict is None
    assert packed.stats["fallbacks"] == 0


def test_idle_step_drains_packed_sends_once():
    packed = PackedPPExchange("cuda", 0, [BASE], [INT8])
    waited = []
    packed._send_works[1] = SimpleNamespace(wait=lambda waited=waited: waited.append(1))
    worker = SimpleNamespace(_pp_packed_exchange=packed)
    with exchange_for_step(worker, _step(0, [])):
        assert waited == [1]
    packed.drain_sends()
    assert waited == [1]


def test_budget_checks_bf16_even_with_int8_prefill():
    rows = 8192
    required = 4 * pack_layout(BASE, rows)[1] + (256 << 20)
    info = [
        dict(send_schema=BASE, int8_send_schema=INT8, free_bytes=required),
        dict(free_bytes=required - 1),
    ]
    assert PackedPPExchange.negotiate("cuda", _group(), info, rows) is None
    info[1]["free_bytes"] = required
    assert PackedPPExchange.negotiate("cuda", _group(), info, rows) is not None


def test_async_irecv_attaches_prefill_pp_decode(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PP_SYNC_SENDRECV", "0")
    monkeypatch.setattr(ps_impl, "_is_ivcore30_fn", lambda: True)
    h_q = torch.ones((4, 512), dtype=torch.int8)
    s_q = torch.ones((4, 1), dtype=torch.float32)
    decoded_out = torch.full((4, 512), 2.0, dtype=torch.bfloat16)

    def orig_irecv(self, *args, **kwargs):
        return {"hidden_states": h_q, "prefill_pp_scale": s_q}, ["h1"], []

    gc = SimpleNamespace(world_size=2, rank_in_group=1)
    td, handles, postprocess = ps_impl._make_irecv_tensor_dict(orig_irecv)(gc)
    assert handles == ["h1"]
    assert len(postprocess) == 1
    assert td["hidden_states"] is h_q and "prefill_pp_scale" in td
    with patch(
        "vllm_iluvatar.models.deepseek_v41._prefill_pp_codec.decode",
        return_value=decoded_out,
    ) as mock_dec:
        for fn in postprocess:
            fn()
        mock_dec.assert_called_once()
    assert "prefill_pp_scale" not in td
    assert torch.equal(td["hidden_states"], decoded_out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_pp_exchange_roundtrip_all_dtypes_and_deferred_wait():
    device = torch.device("cuda")
    schema = (
        ("hidden_states", (4, 512), torch.int8),
        ("prefill_pp_scale", (4,), torch.float32),
        ("pre_mix", (4,), torch.float32),
        ("main_kv", (64,), torch.float8_e4m3fn),
        ("main_kv_scales", (16,), torch.float16),
        ("input_ids", (), torch.int32),
    )
    rows = 16
    layout, total_bytes = pack_layout(schema, rows)
    assert total_bytes % 256 == 0
    assert all(off % 256 == 0 for _, _, _, off, _ in layout)

    wire_buf = {}
    wait_calls = []

    class FakeWork:
        def __init__(self, tag):
            self.tag = tag

        def wait(self):
            wait_calls.append(self.tag)

    def fake_isend(buf, dst, group):
        wire_buf["data"] = buf.clone()
        return FakeWork(f"send_{len(wait_calls)}")

    def fake_irecv(buf, src, group):
        buf.copy_(wire_buf["data"])
        return FakeWork("recv")

    pp_s, pp_r = _group(), _group(1)
    sender = PackedPPExchange(device, 0, [schema], [None])
    receiver = PackedPPExchange(device, 1, [schema], [None])

    with (
        patch("torch.distributed.isend", side_effect=fake_isend),
        patch("torch.distributed.irecv", side_effect=fake_irecv),
    ):
        for step in range(3):
            tensors = {
                "hidden_states": torch.randint(
                    -50, 50, (rows, 4, 512), dtype=torch.int8, device=device
                ),
                "prefill_pp_scale": torch.randn(
                    (rows, 4), dtype=torch.float32, device=device
                ),
                "pre_mix": torch.randn((rows, 4), dtype=torch.float32, device=device),
                "main_kv": torch.randint(
                    0, 100, (rows, 64), dtype=torch.uint8, device=device
                ).view(torch.float8_e4m3fn),
                "main_kv_scales": torch.randn(
                    (rows, 16), dtype=torch.float16, device=device
                ),
                "input_ids": torch.arange(rows, dtype=torch.int32, device=device)
                + step,
            }
            with schema_pp_exchange(
                pp_s, rows, device, packed=sender, send_schema=schema
            ):
                handles = pp_s.isend_tensor_dict(tensors)
            assert handles == [None]
            assert len(wait_calls) == (0 if step < 2 else 1)

            with schema_pp_exchange(
                pp_r, rows, device, packed=receiver, recv_schema=schema
            ):
                recvd, rhandles, post = pp_r.irecv_tensor_dict()
            assert len(rhandles) == 1
            assert len(post) == 1
            for k in tensors:
                assert recvd[k].shape == tensors[k].shape
                assert recvd[k].dtype == tensors[k].dtype
                assert torch.equal(
                    recvd[k].reshape(-1).view(torch.uint8),
                    tensors[k].reshape(-1).view(torch.uint8),
                )

        sender.drain_sends()
        assert len(wait_calls) == 3
        assert sender.stats["sends"] == 3
        assert receiver.stats["recvs"] == 3
