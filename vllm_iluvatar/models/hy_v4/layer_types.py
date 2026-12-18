# SPDX-License-Identifier: Apache-2.0
"""Attention layer classification shared by HYV4 planning and construction."""

_SPARSE_LAYER_TYPES = (
    "sparse_attention",
    "sparse",
    "deepseek_sparse_attention",
    "indexed_attention",
)


def is_hyv4_sparse_layer(config, layer_id: int) -> bool:
    layer_types = getattr(config, "layer_types", None)
    return (
        hasattr(config, "index_topk")
        and layer_types is not None
        and 0 <= layer_id < len(layer_types)
        and layer_types[layer_id] in _SPARSE_LAYER_TYPES
    )
