# SPDX-License-Identifier: Apache-2.0
"""Iluvatar SparseMLA index-group helpers (HiSparse + CoreX copy_stream).

- GLM ``--kv-cache-dtype fp8`` uses uint8[640] packed rows (upstream only
  special-cases ``fp8_ds_mla``).
- All HiSparse layers use ``IluHiSparseRuntime`` so FULL capture does not fork
  ``copy_stream`` on CoreX.

Models should construct groups via ``IluSparseMLAIndexGroupBuilder`` only.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from vllm.config import VllmConfig
from vllm.v1.attention.backends.mla import index_group as upstream
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
    SparseMLAIndexGroup,
    SparseMLAIndexGroupBuilder,
)
from vllm.v1.hisparse.runtime import FP8_DS_MLA_ROW_BYTES

from vllm_iluvatar.v1.hisparse.runtime import create_ilu_hisparse_cache_handle

# Must match ``_GLM_DSA_FP8_ROW_BYTES`` in glm_moe_dsa/attention.py.
_GLM_DSA_FP8_ROW_BYTES = 640


def _is_glm_packed_fp8(kv_cache_dtype: str, head_size: int) -> bool:
    return kv_cache_dtype == "fp8_glm_dsa" or (
        kv_cache_dtype in ("fp8", "fp8_e4m3") and head_size == _GLM_DSA_FP8_ROW_BYTES
    )


def _hisparse_row_layout(
    vllm_config: VllmConfig,
    *,
    head_size: int,
    kv_cache_dtype: str,
) -> tuple[int, torch.dtype]:
    if _is_glm_packed_fp8(kv_cache_dtype, head_size):
        return head_size, torch.uint8
    if kv_cache_dtype == "fp8_ds_mla":
        return FP8_DS_MLA_ROW_BYTES, torch.uint8
    from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype

    return head_size, kv_cache_dtype_str_to_dtype(
        kv_cache_dtype, vllm_config.model_config
    )


@dataclass
class IluHiSparseMLAIndexGroup(HiSparseMLAIndexGroup):
    """HiSparse index group that builds ``IluHiSparseRuntime`` for every layer."""

    def register_layer(
        self,
        vllm_config: VllmConfig | None = None,
        *,
        head_size: int | None = None,
        kv_cache_dtype: str | None = None,
    ) -> int:
        assert vllm_config is not None
        assert head_size is not None
        assert kv_cache_dtype is not None

        # Bump layer count only — do not call upstream HiSparse register_layer
        # (that constructs community ``HiSparseRuntime``).
        layer_index = SparseMLAIndexGroup.register_layer(self)
        if self.prefill_stream is None:
            self.prefill_stream = upstream._create_side_stream(
                self.logical_topk_indices.device
            )
        row_width, kv_dtype = _hisparse_row_layout(
            vllm_config, head_size=head_size, kv_cache_dtype=kv_cache_dtype
        )
        cache = create_ilu_hisparse_cache_handle(
            vllm_config,
            self.logical_topk_indices.shape[1],
            is_index_group_leader=layer_index == 0,
            row_width=row_width,
            kv_dtype=kv_dtype,
            index_group=self,
        )
        assert cache is not None
        self.caches.append(cache)
        cache.index_group_caches = self.caches
        self.prefill_ready_events.append(upstream._create_event())
        return layer_index


class IluSparseMLAIndexGroupBuilder(SparseMLAIndexGroupBuilder):
    """Same as upstream, but HiSparse groups are ``IluHiSparseMLAIndexGroup``."""

    def register_layer(
        self,
        is_index_producing_layer: bool,
        vllm_config: VllmConfig | None = None,
        *,
        head_size: int | None = None,
        kv_cache_dtype: str | None = None,
    ) -> tuple[SparseMLAIndexGroup, int]:
        if is_index_producing_layer or self.current_group is None:
            group_cls: type[SparseMLAIndexGroup] = (
                IluHiSparseMLAIndexGroup
                if vllm_config is not None
                and vllm_config.attention_config.hisparse_config is not None
                else SparseMLAIndexGroup
            )
            workspace_rows = self.max_decode_rows
            physical_topk_indices = torch.empty(
                (workspace_rows + 1, self.logical_topk_indices.shape[1]),
                dtype=self.logical_topk_indices.dtype,
                device=self.logical_topk_indices.device,
            )
            self.current_group = group_cls(
                logical_topk_indices=self.logical_topk_indices,
                physical_topk_indices=physical_topk_indices,
                valid_topk_counts=torch.empty(
                    workspace_rows + 1,
                    dtype=torch.int32,
                    device=self.logical_topk_indices.device,
                ),
                side_stream=upstream._create_side_stream(
                    self.logical_topk_indices.device
                ),
                logical_topk_ready=upstream._create_event(),
                physical_topk_ready=upstream._create_event(),
                has_indexer=is_index_producing_layer,
            )
        group = self.current_group
        group_index = group.register_layer(
            vllm_config,
            head_size=head_size,
            kv_cache_dtype=kv_cache_dtype,
        )
        return group, group_index
