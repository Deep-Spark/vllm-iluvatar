"""Lend completed attention workspaces to the synchronous expert GEMM stages."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

_current = ContextVar("v41_attention_ffn_scratch", default=None)


@contextmanager
def lend(query_fp8, attention_out):
    # Inputs and outputs of collectives have distinct storage and can stay in
    # flight. Only the expand/quant input and local GEMM output are borrowed.
    storage = {
        "a": query_fp8.view(torch.uint8).view(-1),
        "b": attention_out.view(torch.uint8).view(-1),
    }
    token = _current.set(storage)
    try:
        yield
    finally:
        _current.reset(token)


def take(device, tag, required):
    buffers = _current.get()
    if buffers is not None:
        buf = buffers.get(tag)
        if buf is not None and buf.device == device and buf.numel() >= required:
            return buf
    return None
