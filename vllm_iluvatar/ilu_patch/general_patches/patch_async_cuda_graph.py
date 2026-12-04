# SPDX-License-Identifier: Apache-2.0
"""Wire opt-in MR graph replay without the legacy device-wide completion wait."""

from __future__ import annotations

import os

from vllm_iluvatar import envs
from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__, _apply, detail="MR asynchronous stateless CUDA graph replay"
    )


def _apply() -> None:
    if not envs.VLLM_ILU_CUDAGRAPH_ASYNC_REPLAY:
        return

    import ixformer.cuda
    import torch

    if ixformer.cuda.cuda_arch != "ivcore11":
        raise RuntimeError("Asynchronous CUDA graph replay is supported on MR")
    if os.environ.get("NCCL_GRAPH_REGISTER") != "0":
        raise ValueError("Asynchronous graph replay requires NCCL_GRAPH_REGISTER=0")
    if "NCCL_CUMEM_ENABLE" in os.environ:
        raise ValueError("Asynchronous graph replay requires NCCL_CUMEM_ENABLE unset")

    from ixformer.cuda import AsyncCUDAGraph

    torch.cuda.CUDAGraph = AsyncCUDAGraph
    torch.cuda.graphs.CUDAGraph = AsyncCUDAGraph
