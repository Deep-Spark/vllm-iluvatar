# SPDX-License-Identifier: Apache-2.0
"""Logical GLM state represented by a registered transfer region."""

from dataclasses import dataclass
from math import prod
from typing import Any

GLM5NEXT_ARCHS = (
    "Glm5NextForConditionalGeneration",
    "Glm5NextForCausalLM",
)
STATE_LAYOUT_VERSION = 1
# V1 peers accepted different MTP depths. Keep this separate from the
# physical layout version used by the Store cache key.
PUSH_STATE_WIRE_VERSION = 2


def is_glm5next_config(vllm_config: Any) -> bool:
    archs = getattr(getattr(vllm_config, "model_config", None), "architectures", None)
    return any(arch in GLM5NEXT_ARCHS for arch in archs or ())


@dataclass(frozen=True)
class StateLayout:
    """Shapes use global channel/head counts. Local padded strides may differ."""

    version: int
    kind: str
    shapes: tuple[tuple[int, ...], ...]
    dtypes: tuple[str, ...]
    item_sizes: tuple[int, ...]
    pool_size: int = 0

    def kda_segments(self, tp: int) -> list[tuple[int, int]]:
        channels, history = self.shapes[0]
        heads, value_dim, key_dim = self.shapes[1]
        if channels % (3 * tp) or heads % tp:
            raise ValueError("KDA state does not divide evenly across TP ranks")
        part = channels // (3 * tp) * history * self.item_sizes[0]
        recurrent = heads // tp * value_dim * key_dim * self.item_sizes[1]
        return [(0, part), (part, part), (2 * part, part), (3 * part, recurrent)]


def validate_state_pair(
    identity: str, local: StateLayout | None, remote: StateLayout | None
) -> None:
    if local is None or local.version != STATE_LAYOUT_VERSION or local != remote:
        raise ValueError(f"{identity}: incompatible or missing GLM state layout")


def spec_layout(spec, tp: int, pool_size: int) -> StateLayout | None:
    """Describe the replicated ring or DS Q/K/V segments supported by NIXL."""
    from vllm.v1.kv_cache_interface import KpoolTailSpec, MambaSpec

    if isinstance(spec, KpoolTailSpec):
        shape = (spec.num_kv_heads, spec.block_size, spec.head_size)
        if spec.num_kv_heads != 2 or spec.sliding_window != spec.block_size:
            raise ValueError("Unsupported GLM K/gate tail slot layout")
        return StateLayout(
            STATE_LAYOUT_VERSION,
            "k_gate_mod_ring",
            (shape,),
            (str(spec.dtype),),
            (spec.dtype.itemsize,),
            pool_size,
        )
    if isinstance(spec, MambaSpec):
        conv, recurrent = spec.shapes
        channels, history = conv
        heads, value_dim, key_dim = recurrent
        if channels != 3 * heads * key_dim or value_dim != key_dim:
            raise ValueError("Unsupported GLM KDA Q/K/V partition")
        return StateLayout(
            STATE_LAYOUT_VERSION,
            "qkv_ds_recurrent",
            ((channels * tp, history), (heads * tp, value_dim, key_dim)),
            tuple(map(str, spec.dtypes)),
            tuple(dtype.itemsize for dtype in spec.dtypes),
        )
    return None


def registered_layout(config, name, spec, cache, tp, conv_decomp) -> StateLayout | None:
    """Check the actual bound kernel views against the bytes the connector moves."""
    if not is_glm5next_config(config):
        return None
    text_config = config.model_config.hf_text_config
    layout = spec_layout(spec, tp, getattr(text_config, "index_kpool", 0))
    if layout is None:
        return None
    module = config.compilation_config.static_forward_context[name]
    if layout.kind == "k_gate_mod_ring":
        if module._index_kpool != layout.pool_size or layout.pool_size <= 1:
            raise ValueError(f"{name}: KPool group size differs from the bound layer")
        views = (cache,)
        shapes = layout.shapes
        offsets = (0,)
    else:
        views = module.kv_cache
        shapes = spec.shapes
        segments = layout.kda_segments(tp)
        conv, ssm = conv_decomp.ssm_sizes
        if [*conv_decomp.local_conv_offsets, (conv, ssm)] != segments:
            raise ValueError(f"{name}: KDA descriptors disagree with state views")
        offsets = (0, conv)
    if len(views) != len(shapes):
        raise ValueError(f"{name}: wrong number of bound state views")
    for view, shape, dtype, offset in zip(views, shapes, layout.dtypes, offsets):
        if (
            tuple(view.shape[1:]) != tuple(shape)
            or str(view.dtype) != dtype
            or any(
                view.stride(i + 1) != prod(shape[i + 1 :]) for i in range(len(shape))
            )
            or view.data_ptr() != cache.data_ptr() + offset
            or view.stride(0) * view.element_size() != spec.page_size_bytes
        ):
            raise ValueError(f"{name}: bound view differs from the GLM state layout")
    return layout


def encode_state_metadata(config, payload: bytes) -> bytes | tuple[int, bytes]:
    # An old decoder requires a byte string here. An additive metadata field
    # alone would let an old producer ignore the contract and issue a WRITE.
    if is_glm5next_config(config):
        return PUSH_STATE_WIRE_VERSION, payload
    return payload


def decode_state_metadata(config, payload: bytes | tuple[int, bytes]) -> bytes:
    if is_glm5next_config(config):
        if (
            isinstance(payload, tuple)
            and len(payload) == 2
            and type(payload[0]) is int
            and payload[0] == PUSH_STATE_WIRE_VERSION
            and isinstance(payload[1], bytes)
        ):
            return payload[1]
        raise ValueError("Peer is missing the supported GLM state layout version")
    if not isinstance(payload, bytes):
        raise ValueError("Unexpected GLM state layout from remote engine")
    return payload
