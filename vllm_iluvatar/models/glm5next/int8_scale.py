# SPDX-License-Identifier: Apache-2.0
"""Fixed-scale calibration and read-only serving state for GLM-5.3 INT8 MLA KV."""

from __future__ import annotations

import json
import math
from ctypes import c_float
from pathlib import Path

import torch

from vllm_iluvatar.v1.attention.paged_int8 import write_scale_record


class GlmInt8Scale:
    """Explicitly configured GLM-5.3 INT8 latent scale (no ambient env reads).

    * ``mode == "static", observe == False``: strictly read-only serving;
      loads the frozen scale once at init and performs zero host syncs or
      filesystem writes in forward.
    * ``mode == "first"`` / ``observe == True``: DP=1 calibration/observation
      only (enforced by ``GLM5_NEXT_INT8_KV_DESCRIPTOR`` and verified here).
    """

    def __init__(
        self,
        mode: str,
        scale_dir: str | Path,
        layer_name: str,
        tp_rank: int,
        device: torch.device,
        *,
        observe: bool = False,
        dp_size: int = 1,
    ) -> None:
        if mode not in ("first", "static"):
            raise ValueError(f"Unknown GLM INT8 scale mode {mode!r}")
        if (mode == "first" or observe) and dp_size > 1:
            raise ValueError(
                "GLM-5.3 INT8 online calibration/observation requires "
                f"data_parallel_size == 1, got {dp_size}"
            )
        root = Path(scale_dir)
        self.mode = mode
        self.observe = bool(observe)
        self.arm_file = root / "calibrate"
        self.record = root / f"tp{tp_rank}" / f"{layer_name}.json"
        self.observe_flag = root / "observe"
        self.observation = self.record.with_suffix(".saturation.json")
        self.observed_elements = 0
        self.clipped_elements = 0
        self.maximum = 0.0
        self.calibrated = mode == "static"
        if self.calibrated:
            record = json.loads(self.record.read_text(encoding="utf-8"))
            scale = c_float(float(record["scale"])).value
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid GLM INT8 cache scale in {self.record}")
        else:
            # Warmup and graph capture use dynamic scales until the first armed
            # prefill copies its scale into this stable device address.
            scale = 0.0
        self.value = torch.tensor(scale, dtype=torch.float32, device=device)

    def prepare_prefill(self, rows: torch.Tensor, slots: torch.Tensor) -> None:
        if self.calibrated and not self.observe:
            return
        calibrate = not self.calibrated and self.arm_file.is_file()
        observe = self.calibrated and self.observe and self.observe_flag.is_file()
        if not (calibrate or observe) or rows.size(0) == 0:
            return
        if rows.is_cuda and torch.cuda.is_current_stream_capturing():
            return

        values = rows.float().abs().masked_fill(slots[:, None] < 0, 0.0)
        peak = values.amax()
        count = (slots >= 0).sum()
        if calibrate:
            peak_value, count_value = torch.stack((peak, count)).cpu().tolist()
            if count_value == 0:
                return
            if not math.isfinite(peak_value):
                raise ValueError("GLM INT8 calibration saw a non-finite KV value")
            scale = peak_value / 127.0 if peak_value else 1.0
            write_scale_record(
                self.record,
                {"scale": scale, "peak": peak_value, "rows": int(count_value)},
            )
            self.value.fill_(scale)
            self.calibrated = True
            return

        clipped = (values / self.value).round().gt(127).sum()
        peak_value, count_value, clipped_value = (
            torch.stack((peak, count, clipped)).cpu().tolist()
        )
        self.maximum = max(self.maximum, peak_value)
        self.observed_elements += int(count_value) * rows.size(-1)
        self.clipped_elements += int(clipped_value)
        write_scale_record(
            self.observation,
            {
                "peak": self.maximum,
                "elements": self.observed_elements,
                "clipped": self.clipped_elements,
            },
        )
