# SPDX-License-Identifier: Apache-2.0
"""Iluvatar HiSparseRuntime: CoreX-safe copy_stream under CUDA-graph capture.

Upstream always forks ``group.copy_stream`` for resolve/swap and hard-codes
``HiSparseRuntime`` in ``create_hisparse_cache_handle`` — there is no
``runtime_cls`` / ``_use_side_copy_stream`` hook. Rather than copy the factory
and index-group builder, ``ilu_patch.general_patches.patch_hisparse`` injects
this subclass in place of community ``HiSparseRuntime``.

Trade-off: less duplicated wiring, but the three overridden methods can drift
when upstream changes resolve/swap control flow; the patch fingerprints those
methods at startup (``VLLM_ILU_PATCH_CHECK_FINGERPRINT``).
"""

from __future__ import annotations

import os

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, in_piecewise_cudagraph
from vllm.utils.torch_utils import current_stream
from vllm.v1.hisparse.runtime import HiSparseCacheHandle, HiSparseRuntime

# Debug A/B: VLLM_ILU_HISPARSE_COPY_STREAM=0 forces compute-stream swap.
# Capture / FULL still refuse the side stream on CoreX.


def _ilu_hisparse_side_copy_stream_allowed() -> bool:
    """Whether swap/resolve may fork onto the HiSparse copy stream.

    FULL cudagraph capture records work on the capture stream only. Forking
    ``copy_stream`` (wait_stream / Event / masked_fill on that stream) raises
    on CoreX and is generally unsafe under ``torch.cuda.graph``. Eager and
    non-capturing PIECEWISE keep the side stream for host-gather overlap.
    """
    if os.environ.get("VLLM_ILU_HISPARSE_COPY_STREAM", "1").strip() in ("0", "false"):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    try:
        mode = get_forward_context().cudagraph_runtime_mode
    except Exception:
        return True
    # FULL replay is graph.replay() (Python swap_in does not run). Keep the
    # guard for any FULL eager fallback that still executes Python.
    return mode != CUDAGraphMode.FULL


class IluHiSparseRuntime(HiSparseRuntime):
    """HiSparseRuntime with capture-safe side-stream policy for CoreX."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._swap_used_side_stream = False

    def _resolve_and_stage_group(
        self,
        *,
        resident: HiSparseCacheHandle,
        req_id_per_token: torch.Tensor,
        block_table: torch.Tensor,
        logical_topk_indices: torch.Tensor,
        block_size: int,
        return_valid_counts: bool,
        shared_rows: slice,
        attention_indices_out: torch.Tensor | None,
        valid_counts_out: torch.Tensor | None,
        num_valid_rows: torch.Tensor,
    ) -> None:
        group = self.index_group
        compute_stream = current_stream()
        use_side_stream = _ilu_hisparse_side_copy_stream_allowed()

        def _body() -> None:
            # CUDA-graph padding rows past the batch's tokens map to request 0;
            # mark them -1 so residency resolution skips them.
            num_tokens = logical_topk_indices.shape[0]
            request_ids = group.request_ids[:num_tokens]
            request_ids.copy_(req_id_per_token)
            request_ids.masked_fill_(
                group.row_indices[:num_tokens] >= num_valid_rows, -1
            )
            self._resolve_residency(
                resident=resident,
                req_id_per_token=request_ids,
                block_table=block_table,
                topk_indices=logical_topk_indices,
                block_size=block_size,
                return_valid_counts=return_valid_counts,
                shared_rows=shared_rows,
                attention_indices_out=attention_indices_out,
                valid_counts_out=valid_counts_out,
            )
            runtimes = [self]
            if resident.decode_batch:
                runtimes.extend(group.followers)
            for runtime in runtimes:
                runtime._swap_rows(shared_rows)
                if use_side_stream:
                    if runtime._layer_ready_event is None:
                        runtime._layer_ready_event = torch.Event()
                    runtime._layer_ready_event.record(group.copy_stream)
                runtime._swap_used_side_stream = use_side_stream
                runtime._swap_staged = True

        if use_side_stream:
            if group.logical_topk_ready is not None and not in_piecewise_cudagraph():
                group.copy_stream.wait_event(group.logical_topk_ready)
            else:
                group.copy_stream.wait_stream(compute_stream)
            with group.copy_stream:
                _body()
        else:
            _body()

    def _stage_this_layer(self, shared_rows: slice) -> None:
        group = self.index_group
        compute_stream = current_stream()
        use_side_stream = _ilu_hisparse_side_copy_stream_allowed()
        if use_side_stream:
            group.copy_stream.wait_stream(compute_stream)
            with group.copy_stream:
                self._swap_rows(shared_rows)
                if self._layer_ready_event is None:
                    self._layer_ready_event = torch.Event()
                self._layer_ready_event.record(group.copy_stream)
        else:
            self._swap_rows(shared_rows)
        self._swap_used_side_stream = use_side_stream
        self._swap_staged = True

    def wait_for_staged_swap(self) -> None:
        if not self._swap_staged:
            raise RuntimeError("HiSparse layer swap was not prefetched.")
        if getattr(self, "_swap_used_side_stream", False):
            if self._layer_ready_event is None:
                raise RuntimeError("HiSparse layer swap was not prefetched.")
            current_stream().wait_event(self._layer_ready_event)
        self._swap_staged = False
        self._swap_used_side_stream = False
