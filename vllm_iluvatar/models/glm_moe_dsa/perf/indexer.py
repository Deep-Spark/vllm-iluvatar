# SPDX-License-Identifier: Apache-2.0
"""GLM FP8 indexer scratch shared across serial layers on one device."""

import weakref

import torch

_BUFFERS: weakref.WeakValueDictionary[tuple[str, int, int, int], torch.Tensor] = (
    weakref.WeakValueDictionary()
)


def get_buffer(device: torch.device, max_rows: int, max_cols: int) -> torch.Tensor:
    key = (device.type, device.index or 0, max_rows, max_cols)
    buf = _BUFFERS.get(key)
    if buf is None:
        buf = torch.empty((max_rows, max_cols), dtype=torch.bfloat16, device=device)
        _BUFFERS[key] = buf
    return buf


def logits_shape(vllm_config) -> tuple[int, int]:
    max_seqs = int(getattr(vllm_config.scheduler_config, "max_num_seqs", 32) or 32)
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    num_spec = int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0)
    max_cg = int(
        getattr(vllm_config.compilation_config, "max_cudagraph_capture_size", 0) or 0
    )
    shared_rows = max(64, max_cg, max_seqs * (num_spec + 2))
    shared_cols = ((int(vllm_config.model_config.max_model_len) + 7) // 8) * 8
    return shared_rows, shared_cols
