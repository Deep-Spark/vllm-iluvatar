# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic packed INT8 geometry, workspace, and L2 capability helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .workspace import borrow_workspace_tensors as borrow_workspace_tensors


def _align64(size: int) -> int:
    return (size + 63) // 64 * 64


@dataclass(frozen=True)
class MlaPagedRowSpec:
    """Physical row + page-footer FP32 scale layout for packed INT8 MLA."""

    latent: int
    rope: int

    def __post_init__(self) -> None:
        if (self.latent, self.rope) not in ((512, 0), (448, 64), (512, 64)):
            raise ValueError(
                f"Unsupported MR INT8 MLA layout: latent={self.latent}, rope={self.rope}"
            )

    @property
    def row_bytes(self) -> int:
        return self.latent + self.rope * 2

    @property
    def bytes_per_token(self) -> int:
        return self.row_bytes + 4

    def scale_offset(self, page_rows: int) -> int:
        return page_rows * self.row_bytes

    def block_bytes(self, page_rows: int) -> int:
        return _align64(page_rows * self.bytes_per_token)


MR_INT8_GLM_MLA = "mr_int8_glm_mla"
MR_INT8_GLM_MLA_BYTES = MlaPagedRowSpec(512, 0).bytes_per_token
MR_INT8_DS_MLA = "mr_int8_ds_mla"
MR_INT8_DS_MLA_BYTES = MlaPagedRowSpec(448, 64).bytes_per_token
MR_INT8_HYV4_MLA = "mr_int8_hyv4_mla"
MR_INT8_HYV4_MLA_BYTES = MlaPagedRowSpec(512, 64).bytes_per_token


def packed_kv_view(
    cache: torch.Tensor,
    latent_width: int,
    *,
    rope_width: int | None = None,
) -> torch.Tensor:
    """Bind allocator storage to signed MLA rows without moving page scales."""
    if cache.ndim == 4:
        if cache.size(1) == 1 and cache.size(2) != 1:
            cache = cache.squeeze(1)
        elif cache.size(2) == 1:
            cache = cache.squeeze(2)
    if cache.ndim != 3 or cache.dtype not in (torch.uint8, torch.int8):
        raise ValueError(
            "MR INT8 KV storage must be byte-addressed [pages, rows, bytes]"
        )
    if rope_width is None:
        rope_width = 512 - latent_width
    spec = MlaPagedRowSpec(latent_width, rope_width)
    pages, rows, _ = cache.shape
    row_bytes = spec.row_bytes
    stride = cache.stride(0)
    page_bytes = rows * spec.bytes_per_token
    if (
        cache.stride(-1) != 1
        or stride < page_bytes
        or stride % 64
        or cache.data_ptr() % 64
    ):
        raise ValueError(
            "MR INT8 KV pages require room for scales and 64-byte alignment"
        )
    if pages and (
        cache.storage_offset() + (pages - 1) * stride + page_bytes
        > cache.untyped_storage().nbytes()
    ):
        raise ValueError("MR INT8 KV storage is missing the last page's scale footer")
    return cache.view(torch.int8).as_strided(
        (pages, rows, 1, row_bytes), (stride, row_bytes, row_bytes, 1)
    )


def write_scale_record(path: Path, record: dict) -> None:
    """Publish a complete calibration record by replacing it on the same filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


# Semantic L2 capability names -> lightweight ixattn_backend probe functions.
# Primary names match ixformer.inference.ixattn_backend (ixattn_decode_capabilities
# and ixattn_decode_*_available); fallback aliases cover legacy/custom stubs.
_CAPABILITY_PROBES: dict[str, tuple[str, ...]] = {
    "decode_gqa": (
        "ixattn_decode_gqa_available",
        "has_decode_gqa",
        "gqa_decode_ixattn_available",
    ),
    "decode_gqa_mr_int8_d192": (
        "ixattn_decode_gqa_mr_int8_d192_available",
        "has_decode_gqa_mr_int8_d192",
        "gqa_mr_int8_d192_ixattn_available",
    ),
    "decode_gqa_mr_int8_d192_tokenwise_v": (
        "ixattn_decode_gqa_mr_int8_d192_tokenwise_v_available",
        "has_decode_gqa_mr_int8_d192_tokenwise_v",
        "gqa_mr_int8_d192_tokenwise_v_ixattn_available",
    ),
    "fmha_dense_mr_int8_tokenwise_v": (
        "ixattn_fmha_dense_mr_int8_tokenwise_v_available",
        "has_fmha_dense_mr_int8_tokenwise_v",
    ),
    "decode_sparse_mla": (
        "ixattn_decode_sparse_mla_available",
        "has_decode_sparse_mla",
        "sparse_mla_decode_ixattn_available",
    ),
    "decode_sparse_mla_mr_int8": (
        "ixattn_decode_sparse_mla_mr_int8_available",
        "has_decode_sparse_mla_mr_int8",
        "sparse_mla_mr_int8_ixattn_available",
    ),
    "decode_sparse_mla_mr_int8_pool4": (
        "ixattn_decode_sparse_mla_mr_int8_pool4_available",
        "has_decode_sparse_mla_mr_int8_pool4",
        "sparse_mla_mr_int8_pool4_ixattn_available",
    ),
    "decode_sparse_mla_mr_int8_s8_mma": (
        "ixattn_decode_sparse_mla_mr_int8_s8_mma_available",
        "has_decode_sparse_mla_mr_int8_s8_mma",
        "sparse_mla_mr_int8_s8_mma_ixattn_available",
    ),
}


def has_ixattn_capability(capability: str) -> bool:
    """Lightweight semantic capability check against ``ixformer.inference.ixattn_backend``."""
    try:
        from ixformer.inference import ixattn_backend
    except Exception:
        return False

    caps_fn = getattr(ixattn_backend, "ixattn_decode_capabilities", None)
    if callable(caps_fn):
        try:
            caps = caps_fn()
            if isinstance(caps, dict) and capability in caps:
                return bool(caps[capability])
        except Exception:
            return False

    query = getattr(ixattn_backend, "has_capability", None)
    if callable(query):
        try:
            return bool(query(capability))
        except Exception:
            return False

    probe_names = _CAPABILITY_PROBES.get(
        capability,
        (f"ixattn_{capability}_available", f"has_{capability}"),
    )
    for name in probe_names:
        fn = getattr(ixattn_backend, name, None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:
                return False
    return False
