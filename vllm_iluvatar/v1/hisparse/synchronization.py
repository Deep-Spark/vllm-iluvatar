# SPDX-License-Identifier: Apache-2.0
"""ivcore30 multi-step HiSparse decode rendezvous before eager TP gather."""

import torch
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.distributed import get_tp_group

from vllm_iluvatar.ilu_util.arch import is_ivcore30


def requires_logits_sync(use_all_gather: bool) -> bool:
    if not is_ivcore30() or not use_all_gather:
        return False
    config = get_current_vllm_config()
    return (
        config.attention_config.hisparse_config is not None
        and config.num_speculative_tokens > 1
        and config.compilation_config.cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
        and get_tp_group().world_size > 1
    )


def synchronize_before_logits_gather() -> None:
    # Fast ranks must wait for peers finishing FULL replay outside capture.
    if not torch.cuda.is_current_stream_capturing():
        torch.cuda.current_stream().synchronize()
        get_tp_group().barrier()
