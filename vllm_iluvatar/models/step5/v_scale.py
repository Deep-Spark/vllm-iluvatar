# SPDX-License-Identifier: Apache-2.0
"""Static V scale files and first-request calibration for Step-5 INT8."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch

from vllm_iluvatar.v1.attention.paged_int8 import write_scale_record

logger = logging.getLogger(__name__)


class Step5FirstVScale:
    """Per-layer static V scale calibrated on the first armed prefill forward."""

    def __init__(self, directory: Path, tp_rank: int, layer_id: str) -> None:
        self.arm = directory / "calibrate"
        self.record = directory / f"tp{tp_rank}" / f"{layer_id}.json"
        self.frozen: torch.Tensor | None = None

    def prepare(
        self,
        values: torch.Tensor,
        slots: torch.Tensor,
        scale: torch.Tensor,
        *,
        slot_limit: int,
        num_prefills: int,
        num_decode_tokens: int,
    ) -> None:
        if self.frozen is not None:
            if self.frozen is not scale:
                scale.copy_(self.frozen)
                self.frozen = scale
            return
        if not values.shape[0]:
            return
        if values.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Step-5 first V scale requires eager calibration")
        slots = slots.flatten()
        if slots.numel() != values.shape[0]:
            raise ValueError("Step-5 first V scale requires one slot per V row")
        valid = (slots >= 0) & (slots < slot_limit)
        count = int(valid.sum().item())
        if count == 0:
            return
        if not self.arm.is_file():
            raise RuntimeError(
                "Step-5 first V scale requires an armed calibration request"
            )
        if not num_prefills or num_decode_tokens:
            raise RuntimeError("Step-5 first V scale requires a prefill-only batch")
        peak = values.float().abs().masked_fill(~valid[:, None, None], 0.0).amax(dim=0)
        if not peak.isfinite().all().item():
            raise ValueError("Step-5 first V scale saw nonfinite values")
        prepared = torch.where(peak > 0, peak / 127.0, 1.0)
        report = {
            "mode": "first",
            "phase": "prefill",
            "valid_rows": count,
            "v_scale": prepared.cpu().tolist(),
        }
        write_scale_record(self.record, report)
        scale.copy_(prepared)
        self.frozen = scale


def load_static_v_scale(
    scale_dir: str | Path,
    *,
    tp_rank: int,
    layer_id: str,
    shape: tuple[int, int],
) -> torch.Tensor:
    """Read the per-layer, per-TP-shard JSON emitted by first calibration."""
    directory = Path(scale_dir) / f"tp{tp_rank}"
    record = directory / f"{layer_id}.json"
    if layer_id.startswith("mtp.") and not record.is_file():
        candidates = [
            path for path in directory.glob("*.json") if path.stem.isdecimal()
        ]
        if candidates:
            record = max(candidates, key=lambda path: int(path.stem))
            logger.warning(
                "[Step5-INT8] missing MTP V scale for %s, using %s", layer_id, record
            )
    try:
        report = json.loads(record.read_text(encoding="utf-8"))
        scale = torch.tensor(report["v_scale"], dtype=torch.float32, device="cpu")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        raise ValueError(f"Cannot load Step-5 static V scale from {record}") from error
    if tuple(scale.shape) != shape:
        raise ValueError(
            f"{record}: expected V scale shape {shape}, got {tuple(scale.shape)}"
        )
    if not (torch.isfinite(scale).all() & (scale > 0).all()).item():
        raise ValueError(f"{record}: V scale must be finite and positive")
    return scale
