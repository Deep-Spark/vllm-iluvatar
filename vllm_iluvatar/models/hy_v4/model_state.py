# SPDX-License-Identifier: Apache-2.0
"""Compact host staging for HY4 V2 M-RoPE positions."""

from collections.abc import Iterable

import numpy as np
import torch
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor, _apply_write_kernel
from vllm.v1.worker.gpu.model_states.default import DefaultModelState


class PackedPositionWrites:
    """Batch int32 rows using the V2 RopeState's existing UVA buffers."""

    def __init__(self, target: StagedWriteTensor):
        self.target = target
        self._indices: list[int] = []
        self._starts: list[int] = []
        self._cu_lens: list[int] = []
        self._position_chunks: list[np.ndarray] = []

    def stage_write(
        self, index: int, start: int, x: Iterable[int] | Iterable[float] | np.ndarray
    ) -> None:
        assert index >= 0
        assert start >= 0
        values = x if isinstance(x, np.ndarray) else list(x)
        if (
            isinstance(values, np.ndarray)
            and values.dtype.kind in "iu"
            and values.size
            and not np.can_cast(values.dtype, np.int32, casting="safe")
        ):
            bounds = np.iinfo(np.int32)
            if int(values.min()) < bounds.min or int(values.max()) > bounds.max:
                raise OverflowError("M-RoPE position exceeds int32 storage")
        chunk = np.array(values, dtype=np.int32, copy=True)
        if not chunk.size:
            return
        if chunk.ndim != 1:
            raise ValueError("A staged position write must contain one row")

        previous = self._cu_lens[-1] if self._cu_lens else 0
        self._position_chunks.append(chunk)
        self._indices.append(index)
        self._starts.append(start)
        self._cu_lens.append(previous + len(chunk))

    def apply_write(self) -> None:
        count = len(self._indices)
        if not count:
            return

        target = self.target
        assert target.write_contents is not None
        _apply_write_kernel[(count,)](
            target.gpu,
            target.gpu.stride(0),
            target.write_indices.copy_to_uva(self._indices),
            target.write_starts.copy_to_uva(self._starts),
            target.write_contents.copy_to_uva(np.concatenate(self._position_chunks)),
            target.write_cu_lens.copy_to_uva(self._cu_lens),
            None,
            BLOCK_SIZE=1024,
            MULTI_GROUP=False,
        )
        self._indices.clear()
        self._starts.clear()
        self._cu_lens.clear()
        self._position_chunks.clear()


class HYV4VLModelState(DefaultModelState):
    """Keep the original RopeState and its references in the V2 runner."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        assert self.rope_state is not None
        self._position_writes = PackedPositionWrites(self.rope_state.prefill_positions)

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        rope = self.rope_state
        assert rope is not None and new_req_data.prefill_token_ids is not None
        # As in DefaultModelState, prompt embeddings have no M-RoPE grid.
        features = [
            f for f in new_req_data.mm_features if f.modality != "prompt_embeds"
        ]
        positions, delta = self.model.get_mrope_input_positions(
            new_req_data.prefill_token_ids, features
        )
        rope.prefill_delta.np[req_index] = delta
        for dim in range(rope.num_dims):
            row = positions[dim]
            values = (
                row.numpy(force=True)
                if row.device.type == "cpu" and row.dtype in (torch.int32, torch.int64)
                else row.tolist()
            )
            self._position_writes.stage_write(
                rope.num_dims * req_index + dim, 0, values
            )
        if self.prompt_embeds_state is not None:
            self.prompt_embeds_state.add_request(req_index, new_req_data)

    def apply_staged_writes(self) -> None:
        self._position_writes.apply_write()
        # V2 still owns the position deltas and any prompt embedding writes.
        super().apply_staged_writes()
