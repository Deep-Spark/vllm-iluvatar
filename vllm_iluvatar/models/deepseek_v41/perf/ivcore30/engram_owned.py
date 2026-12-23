# SPDX-License-Identifier: Apache-2.0
"""Engram gate on a private, row-contiguous mHC post result."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv


@lru_cache(maxsize=1)
def report_active(path: str | None) -> None:
    directory = dp8_getenv("DP8_IDENTITY_DIR")
    if directory:
        from dsv41_kernels import _prefill_libraries as _prefill_libs

        lib = _prefill_libs.library_path("prefill_dp8_mhc").resolve()
        record = {
            "pid": os.getpid(),
            "path": str(lib),
            "sha256": hashlib.sha256(lib.read_bytes()).hexdigest(),
        }
        (Path(directory) / f"engram-owned-{os.getpid()}.json").write_text(
            json.dumps(record)
        )


def apply_owned(
    path,
    x,
    kv,
    qk,
    pre_mix,
    norm,
    sqrsum,
    h_out,
    fp8,
    scales,
    gate_eps,
    clamp,
    norm_eps,
) -> bool:
    if not x.is_cuda or x.ndim != 3 or tuple(x.shape[1:]) != (4, 5120):
        return False
    t, _, h = x.shape
    tensors = (x, kv, qk, pre_mix, norm, sqrsum, h_out, fp8, scales)
    bf16, f32 = torch.bfloat16, torch.float32
    formats = (
        (4 * t * h, bf16, 4),
        (5 * t * h, bf16, 4),
        (4 * h, f32, 8),
        (4 * t, f32, 16),
        (h, bf16, 4),
        (t, f32, 4),
        (t * h, bf16, 4),
        (t * h, torch.float8_e4m3fn, 4),
        (t, f32, 4),
    )
    spans = []
    for i, (tensor, (count, dtype, alignment)) in enumerate(zip(tensors, formats)):
        if i == 6 and tensor is None:
            continue
        if (
            tensor is None
            or tensor.device != x.device
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
            or tensor.numel() != count
        ):
            return False
        pointer = tensor.data_ptr()
        if pointer % alignment:
            return False
        if count:
            spans.append((pointer, pointer + count * tensor.element_size()))
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        return False
    with torch.cuda.device(x.device):
        from dsv41_kernels import prefill_dp8_ops as _dp8_ops

        _dp8_ops.engram_owned_gate(
            x,
            kv,
            qk,
            pre_mix,
            norm,
            sqrsum,
            h_out,
            fp8,
            scales,
            gate_eps=float(gate_eps),
            clamp_value=float(clamp),
            norm_eps=float(norm_eps),
        )
    report_active(path)
    return True
