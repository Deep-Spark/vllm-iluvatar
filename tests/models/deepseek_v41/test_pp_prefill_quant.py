from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from conftest import requires_corex30

from vllm_iluvatar.models.deepseek_v41 import _prefill_pp_codec as codec


@pytest.mark.parametrize(
    ("prefill", "decode", "expected"),
    [(256, 0, True), (0, 256, False), (192, 64, False), (255, 0, False)],
)
def test_pp_quant_requires_pure_prefill_batch(prefill, decode, expected):
    swa = MagicMock(spec=codec.DeepseekSparseSWAMetadata)
    swa.num_prefill_tokens = prefill
    swa.num_decode_tokens = decode
    # A different layer can report a different token count in the same batch.
    other = SimpleNamespace(num_prefill_tokens=256, num_decode_tokens=0)
    assert codec.is_pure_prefill({"other": other, "swa": swa}, 256) is expected
    assert not codec.is_pure_prefill({"other": other}, 256)


@pytest.mark.parametrize("metadata", [None, {}, []])
def test_pp_quant_rejects_profile_metadata(metadata):
    assert not codec.is_pure_prefill(metadata, 256)


@requires_corex30
@pytest.mark.parametrize(
    ("shape", "offset", "senders", "tp", "encoded"),
    [
        ((129, 512), 0, "0, 2", 1, True),
        ((129, 2, 512), 0, "all", 1, True),
        ((129, 511), 0, "all", 1, False),
        ((129, 512), 1, "all", 1, False),
        ((128, 512), 0, "all", 1, False),
        ((129, 512), 0, "1", 1, False),
        ((129, 512), 0, "all", 2, False),
    ],
)
def test_pp_sender_payload(monkeypatch, shape, offset, senders, tp, encoded):
    from math import prod

    swa = MagicMock(spec=codec.DeepseekSparseSWAMetadata)
    swa.num_prefill_tokens, swa.num_decode_tokens = shape[0], 0
    monkeypatch.setattr(codec, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(
        codec,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"layer": swa}),
    )
    monkeypatch.setenv("VLLM_ILU_PP_SYNC_SENDRECV", "1")
    group = SimpleNamespace(
        rank_in_group=2, use_cpu_custom_send_recv=False, isend_tensor_dict=None
    )
    x = torch.randn(prod(shape) + offset, dtype=torch.bfloat16, device="cuda")[
        offset:
    ].view(shape)
    payload = {"hidden_states": x}
    codec.maybe_encode_hidden_states(payload, senders, group)
    if not encoded:
        assert payload["hidden_states"] is x and "prefill_pp_scale" not in payload
        return
    q, scales = payload["hidden_states"], payload["prefill_pp_scale"]
    assert q.dtype == torch.int8 and q.shape == x.shape
    assert scales.shape == (shape[0], prod(shape[1:]) // 512)
    recovered = codec.decode(q, scales)
    error = (recovered.float() - x.float()).abs().view(*scales.shape, 512).amax(-1)
    # One quantization step includes BF16 rounding on reconstruction.
    assert (error <= scales).all()


def test_async_sender_keeps_original_payload(monkeypatch):
    from vllm_iluvatar.distributed import parallel_state

    monkeypatch.setattr(parallel_state, "_is_ivcore30_fn", lambda: True)
    monkeypatch.setenv("VLLM_ILU_PP_SYNC_SENDRECV", "0")
    monkeypatch.setattr(codec, "get_tensor_model_parallel_world_size", lambda: 1)
    group = SimpleNamespace(rank_in_group=0, use_cpu_custom_send_recv=False)
    # Reaching any tensor operation means the transport gate was bypassed.
    hidden = object()
    tensors = {"hidden_states": hidden}
    codec.maybe_encode_hidden_states(tensors, "all", group)
    assert tensors == {"hidden_states": hidden}


def test_receive_plan_requires_tp1_only_for_compressed_payload():
    assert codec.receive_plan([("hidden_states", object())], 2) == ((), None)
    with pytest.raises(RuntimeError, match="requires TP1"):
        codec.receive_plan([("prefill_pp_scale", object())], 2)


@pytest.mark.parametrize(
    "first,ivcore30,sync,tp,cpu",
    [
        (True, True, True, 1, False),
        (False, False, True, 1, False),
        (False, True, False, 1, False),
        (False, True, True, 2, False),
        (False, True, True, 1, True),
    ],
)
def test_ineligible_receiver_stays_unbound(monkeypatch, first, ivcore30, sync, tp, cpu):
    from vllm_iluvatar.distributed import parallel_state

    monkeypatch.setattr(parallel_state, "_is_ivcore30_fn", lambda: ivcore30)
    monkeypatch.setenv("VLLM_ILU_PP_SYNC_SENDRECV", str(int(sync)))
    monkeypatch.setattr(codec, "get_tensor_model_parallel_world_size", lambda: tp)
    group = SimpleNamespace(is_first_rank=first, use_cpu_custom_send_recv=cpu)
    codec.configure_receiver(group)
    assert not hasattr(group, "_ilu_pp_receive_plan")


def test_receiver_binding_is_idempotent_and_preserves_other_plans(monkeypatch):
    monkeypatch.setattr(codec, "uses_sync_pp_transport", lambda: True)
    monkeypatch.setattr(codec, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.delenv("VLLM_ILU_V41_PREFILL_PP_QUANT_SENDERS", raising=False)
    group = SimpleNamespace(is_first_rank=False, use_cpu_custom_send_recv=False)
    codec.configure_receiver(group)
    codec.configure_receiver(group)
    assert group._ilu_pp_receive_plan is codec.receive_plan
    other = object()
    group._ilu_pp_receive_plan = other
    with pytest.raises(RuntimeError, match="different receive plan"):
        codec.configure_receiver(group)
    assert group._ilu_pp_receive_plan is other


def test_fixed_schema_only_disables_quant_for_active_send(monkeypatch):
    from vllm_iluvatar.v1.worker.pp_exchange import schema_pp_exchange

    monkeypatch.setattr(codec, "uses_sync_pp_transport", lambda: True)
    monkeypatch.setattr(codec, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        codec, "get_forward_context", lambda: SimpleNamespace(attn_metadata={})
    )
    monkeypatch.setattr(codec, "is_pure_prefill", lambda *args: True)
    quant = MagicMock()
    monkeypatch.setattr(
        torch.ops,
        "_ixformer_C",
        SimpleNamespace(v41_pp_quant_int8=quant, v41_pp_dequant_int8=MagicMock()),
    )
    monkeypatch.setattr(torch.distributed, "isend", MagicMock())
    group = SimpleNamespace(
        rank_in_group=1,
        world_size=3,
        ranks=[0, 1, 2],
        device_group=object(),
        use_cpu_custom_send_recv=False,
        isend_tensor_dict=None,
        irecv_tensor_dict=None,
    )
    x = SimpleNamespace(
        is_cuda=True,
        ndim=2,
        shape=(256, 512),
        dtype=torch.bfloat16,
        is_contiguous=lambda: True,
        numel=lambda: 256 * 512,
        data_ptr=lambda: 4096,
        device="cpu",
    )
    monkeypatch.setattr(
        torch, "empty_like", lambda x, dtype: torch.empty(x.shape, dtype=dtype)
    )
    schema = (("hidden_states", (512,), torch.bfloat16),)
    device = torch.device("cpu")
    with schema_pp_exchange(group, 256, device, recv_schema=schema):
        with (
            pytest.raises(RuntimeError, match="abort step"),
            schema_pp_exchange(group, 256, device, send_schema=schema),
        ):
            payload = {"hidden_states": x}
            codec.maybe_encode_hidden_states(payload, "all", group)
            assert payload == {"hidden_states": x}
            quant.assert_not_called()
            group.isend_tensor_dict(payload)
            raise RuntimeError("abort step")
        # Restored dynamic send must still encode, even with a fixed receive schema.
        codec.maybe_encode_hidden_states(payload, "all", group)
        assert payload["hidden_states"].dtype == torch.int8
        assert payload["prefill_pp_scale"].shape == (256, 1)
        quant.assert_called_once()
