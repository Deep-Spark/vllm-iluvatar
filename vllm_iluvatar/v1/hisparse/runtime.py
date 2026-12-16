# SPDX-License-Identifier: Apache-2.0
"""Iluvatar HiSparseRuntime: resolve/swap always on the compute stream.

Upstream always forks ``group.copy_stream`` for resolve/swap and hard-codes
``HiSparseRuntime`` in ``create_hisparse_cache_handle`` — there is no
``runtime_cls`` / ``_use_side_copy_stream`` hook. Rather than copy the factory
and index-group builder, ``ilu_patch.general_patches.hisparse.patch_hisparse`` injects
this subclass in place of community ``HiSparseRuntime``.

Why compute-stream only
-----------------------
1. CoreX FULL / CUDA-graph capture: forking ``copy_stream`` (wait_stream /
   Event / masked_fill on that stream) raises or is unsafe under
   ``torch.cuda.graph``.
2. Short-context A/B (B1/E7/H6) showed no meaningful gain from the side
   stream; hot-window sizing dominates concurrency more than the copy
   stream. Unset ``device_buffer_size`` stays upstream
   ``(q+1)*top_k`` (non-MTP 4096); verify serve alone defaults to 2048
   via ``verify/vllm/0005-hisparse/run_serve.sh``.

Trade-off: less duplicated wiring, but the three overridden methods can drift
when upstream changes resolve/swap control flow — re-sync
``IluHiSparseRuntime`` against community ``HiSparseRuntime`` on vLLM bumps.
"""

from __future__ import annotations

import torch
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.forward_context import in_piecewise_cudagraph
from vllm.utils.torch_utils import current_stream
from vllm.v1.hisparse.runtime import HiSparseCacheHandle, HiSparseRuntime


class IluHiSparseCacheHandle(HiSparseCacheHandle):
    def finish_kv_update(self) -> None:
        # Capture forwards have attention metadata but no scheduled KV transfer.
        if has_kv_transfer_group() and get_kv_transfer_group().has_connector_metadata():
            super().finish_kv_update()


class IluHiSparseRuntime(HiSparseRuntime):
    """HiSparseRuntime with resolve/swap on the compute stream only.

    Does not fork ``group.copy_stream`` for residency resolve or row swap.
    Upstream helpers may still wait on / record that stream (e.g.
    ``reset_hot_state``, connector metrics, all-resident ``_convert_once``);
    those paths stay as community side-stream sync, not Ilu resolve/swap.
    """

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
        if group.logical_topk_ready is not None and not in_piecewise_cudagraph():
            current_stream().wait_event(group.logical_topk_ready)

        # CUDA-graph padding rows past the batch's tokens map to request 0;
        # mark them -1 so residency resolution skips them.
        num_tokens = logical_topk_indices.shape[0]
        request_ids = group.request_ids[:num_tokens]
        request_ids.copy_(req_id_per_token)
        request_ids.masked_fill_(group.row_indices[:num_tokens] >= num_valid_rows, -1)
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
            runtime._swap_staged = True

    def _stage_this_layer(self, shared_rows: slice) -> None:
        self._swap_rows(shared_rows)
        self._swap_staged = True

    def wait_for_staged_swap(self) -> None:
        # Same-stream staging: no cross-stream Event to wait on.
        if not self._swap_staged:
            raise RuntimeError("HiSparse layer swap was not prefetched.")
        self._swap_staged = False
