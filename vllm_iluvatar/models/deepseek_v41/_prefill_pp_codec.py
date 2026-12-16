"""Optional CQ prefill PP transport: symmetric INT8 blocks of 512 elements."""

from math import prod

import torch
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

from vllm_iluvatar.distributed.parallel_state import uses_sync_pp_transport

_BLOCK_SIZE = 512
_DIRECT_KEYS = frozenset(("hidden_states", "prefill_pp_scale"))


def _supports_codec(pp_group) -> bool:
    return (
        uses_sync_pp_transport()
        and not pp_group.use_cpu_custom_send_recv
        and get_tensor_model_parallel_world_size() == 1
    )


def configure_receiver(pp_group) -> None:
    """A receiving rank must accept compressed batches even if it never encodes."""
    if pp_group.is_first_rank or not _supports_codec(pp_group):
        return
    existing = getattr(pp_group, "_ilu_pp_receive_plan", None)
    if existing is receive_plan:
        return
    if existing is not None:
        raise RuntimeError("PP group already has a different receive plan")
    pp_group._ilu_pp_receive_plan = receive_plan


def receive_plan(metadata, all_gather_size: int):
    """Preserve both wire shapes until the TP1 payload has been decoded."""
    if not any(key == "prefill_pp_scale" for key, _ in metadata):
        return (), None
    if all_gather_size != 1:
        raise RuntimeError("DeepSeek V4.1 compressed prefill PP requires TP1")
    return _DIRECT_KEYS, _decode_hidden_states


def _decode_hidden_states(tensors: dict) -> None:
    tensors["hidden_states"] = decode(
        tensors["hidden_states"], tensors.pop("prefill_pp_scale")
    )


def is_pure_prefill(attn_metadata: object, num_tokens: int) -> bool:
    if not isinstance(attn_metadata, dict):
        return False
    metadata = next(
        (
            value
            for value in attn_metadata.values()
            if isinstance(value, DeepseekSparseSWAMetadata)
        ),
        None,
    )
    return (
        metadata is not None
        and metadata.num_decode_tokens == 0
        and metadata.num_prefill_tokens == num_tokens
    )


def maybe_encode_hidden_states(tensors: dict, senders: str, pp_group) -> None:
    """Replace the PP payload only when the native per-token codec can encode it."""
    x = tensors["hidden_states"]
    if senders != "all" and str(pp_group.rank_in_group) not in (
        rank.strip() for rank in senders.split(",")
    ):
        return
    if (
        not _supports_codec(pp_group)
        or getattr(pp_group.isend_tensor_dict, "_ilu_fixed_schema", False)
        or not x.is_cuda
        or x.ndim < 2
        or x.shape[0] <= 128
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        return
    row = prod(x.shape[1:])
    if (
        row == 0
        or row % _BLOCK_SIZE
        or x.numel() // _BLOCK_SIZE > 2**31 - 1
        or x.data_ptr() % 16
        or not is_pure_prefill(get_forward_context().attn_metadata, x.shape[0])
        or not hasattr(torch.ops._ixformer_C, "v41_pp_quant_int8")
        or not hasattr(torch.ops._ixformer_C, "v41_pp_dequant_int8")
    ):
        return
    # Token stays the leading dimension for IntermediateTensors slicing.
    out = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty(
        (x.shape[0], row // _BLOCK_SIZE), device=x.device, dtype=torch.float32
    )
    torch.ops._ixformer_C.v41_pp_quant_int8(x, out, scales)
    tensors["hidden_states"] = out
    tensors["prefill_pp_scale"] = scales


def decode(x: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x, dtype=torch.bfloat16)
    torch.ops._ixformer_C.v41_pp_dequant_int8(x, scales, out)
    return out
