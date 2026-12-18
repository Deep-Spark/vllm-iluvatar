# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ivcore30 packed async PP exchange and async INT8 decode."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from conftest import requires_corex30

from vllm_iluvatar.models.deepseek_v41 import _prefill_pp_codec as codec
from vllm_iluvatar.models.deepseek_v41._packed_pp import (
    PackedPPExchange,
    int8_prefill_schema,
    pack_layout,
)
from vllm_iluvatar.v1.worker.pp_exchange import (
    exchange_for_step,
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


@pytest.mark.parametrize("send,recv", [(False, True), (False, False), (True, False)])
def test_loop_subring_only_installs_outer_schemas(monkeypatch, send, recv):
    pp = _group()
    monkeypatch.setattr("vllm.distributed.get_pp_group", lambda: pp)
    worker = SimpleNamespace(
        device=torch.device("cpu"), _pp_send_schema=BASE, _pp_recv_schema=BASE
    )
    with exchange_for_step(worker, _step(1, [1]), send_enabled=send, recv_enabled=recv):
        assert callable(pp.isend_tensor_dict) is send
        assert callable(pp.irecv_tensor_dict) is recv
    assert pp.isend_tensor_dict is pp.irecv_tensor_dict is None


def test_schema_order_and_int8_sender_selection(monkeypatch):
    tensors = {
        "pre_mix": torch.empty(1, 4),
        "hidden_states": torch.empty(1, 4, 5120, dtype=torch.bfloat16),
        "input_ids": torch.empty(1, dtype=torch.int32),
    }
    schema = tensor_schema(tensors)
    assert schema == tensor_schema(dict(reversed(tensors.items())))
    assert [x[0] for x in tensor_schema(tensors, canonical=False)] == list(tensors)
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
        dict(can_decode_int8=True, free_bytes=required - 1),
    ]
    assert PackedPPExchange.negotiate("cuda", _group(), info, rows) is None
    info[1]["free_bytes"] = required
    assert PackedPPExchange.negotiate("cuda", _group(), info, rows) is not None


@requires_corex30
def test_packed_prefill_encodes_only_negotiated_hops():
    rows = 129
    sender = PackedPPExchange("cuda", 0, [BASE], [INT8])
    receiver = PackedPPExchange("cuda", 1, [BASE], [INT8])
    x = torch.randn(rows, 4, 5120, device="cuda", dtype=torch.bfloat16)
    payload = {"hidden_states": x}
    with patch("torch.distributed.isend") as send:
        sender.send(_group(), payload, rows, INT8)
    assert list(payload) == ["hidden_states"] and payload["hidden_states"] is x
    wire = send.call_args.args[0]
    with patch(
        "torch.distributed.irecv", side_effect=lambda buf, **kw: buf.copy_(wire)
    ):
        tensors, _, postprocess = receiver.recv(_group(1), rows, INT8)
    assert tensors["hidden_states"].dtype == torch.int8
    scales = tensors["prefill_pp_scale"]
    assert len(postprocess) == 1
    postprocess[0]()
    assert list(tensors) == ["hidden_states"]
    error = (tensors["hidden_states"].float() - x.float()).abs()
    assert (error.view(rows, 40, 512).amax(-1) <= scales).all()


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


def test_auxiliary_fields_and_receiver_without_int8(monkeypatch):
    monkeypatch.setattr(codec, "codec_available", lambda: True)
    aux = ("aux_hidden_states", (512,), torch.bfloat16)
    base = (aux, *BASE)
    quant = int8_prefill_schema(base, _group(), "all")
    assert quant == (aux, *INT8)
    assert int8_prefill_schema(quant, _group(), "all") is None
    gathered = [
        dict(send_schema=base, int8_send_schema=quant, free_bytes=2 << 30),
        dict(can_decode_int8=False, free_bytes=2 << 30),
    ]
    for rank in range(2):
        packed = PackedPPExchange.negotiate("cuda", _group(rank), gathered, 4096)
        assert not packed.has_int8
        assert packed.prefill == packed.base


@pytest.mark.parametrize(
    "failure", ["schema", "memory", "other_model", "sync", "spec", "off", "arch", None]
)
def test_worker_preserves_full_buffers_on_fallback(monkeypatch, failure):
    from vllm import distributed
    from vllm.sequence import IntermediateTensors

    from vllm_iluvatar import envs
    from vllm_iluvatar.models.deepseek_v41 import model as v41
    from vllm_iluvatar.models.deepseek_v41.vl_model import IluDeepseekV41VLForCausalLM
    from vllm_iluvatar.v1.worker import gpu_worker

    monkeypatch.setattr(gpu_worker, "is_ivcore11", lambda: False)
    monkeypatch.setattr(gpu_worker, "is_ivcore30", lambda: failure != "arch")
    monkeypatch.setattr(v41, "is_ivcore30", lambda: failure != "arch")
    monkeypatch.setenv("VLLM_ILU_PP_SYNC_SENDRECV", "1" if failure == "sync" else "0")
    monkeypatch.delenv("VLLM_ILU_PP_PACKED_EXCHANGE", raising=False)
    assert not envs.VLLM_ILU_PP_PACKED_EXCHANGE
    if failure != "off":
        monkeypatch.setenv("VLLM_ILU_PP_PACKED_EXCHANGE", "1")
    group = _group(1)
    group.cpu_group = None
    group.is_last_rank = True
    group.use_cpu_custom_send_recv = False
    monkeypatch.setattr(distributed, "get_pp_group", lambda: group)
    original = IntermediateTensors(
        {
            "hidden_states": SimpleNamespace(
                is_cuda=True,
                is_contiguous=lambda: True,
                ndim=2,
                shape=(512, 512),
                dtype=torch.bfloat16,
            )
        }
    )

    class PackedModel(torch.nn.Identity):
        get_packed_pp_exchange = staticmethod(
            IluDeepseekV41VLForCausalLM.get_packed_pp_exchange
        )

    assert (
        PackedModel.get_packed_pp_exchange
        is v41.IluDeepseekV41ForCausalLM.get_packed_pp_exchange
    )
    model = torch.nn.Identity() if failure == "other_model" else PackedModel()
    model.make_empty_intermediate_tensors = lambda **kw: kw["batch_size"]
    runner = SimpleNamespace(
        intermediate_tensors=original, model=model, _dummy_run=lambda *a, **kw: None
    )
    worker = SimpleNamespace(
        model_runner=runner,
        device=torch.device("cuda"),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        vllm_config=SimpleNamespace(
            speculative_config=object() if failure == "spec" else None
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=2, tensor_parallel_size=1
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=512),
        _eager_pp_direct_input_supported=lambda: True,
    )

    calls = []

    def gather(results, info, group):
        if not isinstance(info, dict):
            calls.append("capability")
            results[:] = [info, info]
            return
        calls.append("schema")
        assert failure in (None, "schema", "memory")
        results[0] = dict(
            info, send_schema=None if failure == "schema" else info["recv_schema"]
        )
        results[1] = info

    free = 0 if failure == "memory" else 1 << 30
    monkeypatch.setattr(gpu_worker.dist, "all_gather_object", gather)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, 2 << 30))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    gpu_worker.IluWorker._configure_eager_pp_exchange(worker)
    if failure in ("arch", "other_model"):
        assert calls == []
    elif failure in ("off", "spec", "sync"):
        assert calls == ["capability"]
    else:
        assert calls == ["capability", "schema"]
    if failure is not None:
        assert worker._pp_packed_exchange is None
        assert runner.intermediate_tensors is original
    else:
        assert isinstance(worker._pp_packed_exchange, PackedPPExchange)
        assert runner.intermediate_tensors == 16


@pytest.mark.parametrize("rank", range(4))
def test_pp4_one_disabled_rank_skips_probe_on_all_ranks(monkeypatch, rank):
    from vllm import distributed

    from vllm_iluvatar.models.deepseek_v41 import model as v41
    from vllm_iluvatar.v1.worker import gpu_worker

    monkeypatch.setattr(gpu_worker, "is_ivcore11", lambda: False)
    monkeypatch.setattr(gpu_worker, "is_ivcore30", lambda: True)
    monkeypatch.setattr(v41, "is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_PP_SYNC_SENDRECV", "0")
    monkeypatch.setenv("VLLM_ILU_PP_PACKED_EXCHANGE", "0" if rank == 2 else "1")
    pp = _group(rank, size=4)
    pp.cpu_group = object()
    pp.use_cpu_custom_send_recv = False
    monkeypatch.setattr(distributed, "get_pp_group", lambda: pp)

    class PackedModel(torch.nn.Identity):
        get_packed_pp_exchange = staticmethod(
            v41.IluDeepseekV41ForCausalLM.get_packed_pp_exchange
        )

    model = PackedModel()
    original = object()
    runner = SimpleNamespace(
        model=model, intermediate_tensors=original, _dummy_run=pytest.fail
    )
    worker = SimpleNamespace(
        model_runner=runner,
        device=torch.device("cuda"),
        vllm_config=SimpleNamespace(speculative_config=None),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=4, tensor_parallel_size=1
        ),
        _eager_pp_direct_input_supported=lambda: True,
    )
    enabled = [True, True, False, True]

    def gather(results, local, group):
        assert group is pp.cpu_group and local is enabled[rank]
        results[:] = enabled

    with patch.object(gpu_worker.dist, "all_gather_object", side_effect=gather) as vote:
        gpu_worker.IluWorker._configure_eager_pp_exchange(worker)
    vote.assert_called_once()
    assert worker._pp_packed_exchange is None
    assert worker._pp_send_schema is worker._pp_recv_schema is None
    assert runner.intermediate_tensors is original
