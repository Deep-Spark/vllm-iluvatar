# SPDX-License-Identifier: Apache-2.0
"""HiSparse index-group helpers for Iluvatar (GLM packed-fp8 row layout).

Upstream ``HiSparseMLAIndexGroup.register_layer`` only maps ``fp8_ds_mla`` to
``uint8`` rows. GLM DSA ``--kv-cache-dtype fp8`` uses ``uint8[640]`` under
names ``fp8`` / ``fp8_e4m3`` / ``fp8_glm_dsa``.

Wired by ``ilu_patch.general_patches.patch_hisparse`` (no builder/factory
fork): patch replaces ``register_layer`` with
``ilu_hisparse_register_layer`` below. Upstream left no layout hook; this
method can drift when community ``register_layer`` changes — fingerprint in
the patch catches that.
"""

from __future__ import annotations

import torch
from vllm.config import VllmConfig
from vllm.v1.attention.backends.mla import index_group as upstream
from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroup
from vllm.v1.hisparse.runtime import FP8_DS_MLA_ROW_BYTES, create_hisparse_cache_handle

# Must match ``_GLM_DSA_FP8_ROW_BYTES`` in glm_moe_dsa/attention.py.
_GLM_DSA_FP8_ROW_BYTES = 640


def _is_glm_packed_fp8(kv_cache_dtype: str, head_size: int) -> bool:
    return kv_cache_dtype == "fp8_glm_dsa" or (
        kv_cache_dtype in ("fp8", "fp8_e4m3") and head_size == _GLM_DSA_FP8_ROW_BYTES
    )


def hisparse_row_layout(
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


def ilu_hisparse_register_layer(
    self: upstream.HiSparseMLAIndexGroup,
    vllm_config: VllmConfig | None = None,
    *,
    head_size: int | None = None,
    kv_cache_dtype: str | None = None,
) -> int:
    """Like upstream ``HiSparseMLAIndexGroup.register_layer``, plus GLM 640B.

    Uses community ``create_hisparse_cache_handle``; after patch_hisparse,
    that factory constructs ``IluHiSparseRuntime``.
    """
    assert vllm_config is not None
    assert head_size is not None
    assert kv_cache_dtype is not None

    layer_index = SparseMLAIndexGroup.register_layer(self)
    if self.prefill_stream is None:
        self.prefill_stream = upstream._create_side_stream(
            self.logical_topk_indices.device
        )
    row_width, kv_dtype = hisparse_row_layout(
        vllm_config, head_size=head_size, kv_cache_dtype=kv_cache_dtype
    )
    cache = create_hisparse_cache_handle(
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
