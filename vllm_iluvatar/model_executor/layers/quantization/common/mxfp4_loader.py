# SPDX-License-Identifier: Apache-2.0
"""MXFP4 checkpoint loaders: convert paired shards directly to final storage.

This module owns source interpretation, TP slicing and bounded load-time staging.
Expert compute sees only MoEWeights and never imports these loaders.
"""

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    MoEWeightSpec,
)

from .paired_moe_loader import ExpertUploadBuffer as Mxfp4UploadBuffer  # noqa: F401
from .paired_moe_loader import PairedMoEWeightLoader, _native_converter


@dataclass(frozen=True)
class Mxfp4LoadSpec:
    experts: int
    hidden: int
    intermediate: int
    tp_size: int = 1
    tp_rank: int = 0
    intermediate_unpadded: int | None = None
    w2_k_padded: int | None = None
    w13_k_padded: int | None = None
    w2_n_padded: int | None = None
    quant_method: str = "legacy"

    @property
    def source_intermediate(self):
        return (
            self.intermediate
            if self.intermediate_unpadded is None
            else self.intermediate_unpadded
        )


class Mxfp4WeightLoader(PairedMoEWeightLoader, ABC):
    """One loader per layer. A shard is committed only after both parts arrive.

    create_weights binds the community callback signature to load_shard. There
    is no full-layer source allocation and no post-load conversion fallback.
    """

    source_name = "MXFP4"
    source_alignment = 256

    def __init__(self, weight_spec: MoEWeightSpec, load_spec: Mxfp4LoadSpec):
        self.weight_spec = weight_spec
        self.load_spec = load_spec
        if (
            load_spec.experts < 1
            or not 0 <= load_spec.tp_rank < load_spec.tp_size
            or not 0 < load_spec.source_intermediate <= load_spec.intermediate
            or load_spec.source_intermediate % self.source_alignment
            or load_spec.hidden % self.source_alignment
            or load_spec.intermediate % self.source_alignment
            or self.w2_k < load_spec.intermediate
            or self.w2_k % self.source_alignment
            or self.w13_k < load_spec.hidden
            or self.w13_k % self.source_alignment
            or self.w2_n < load_spec.hidden
            or self.w2_n % self.source_alignment
        ):
            raise ValueError("Invalid or unaligned MXFP4 load geometry")
        self._layer = None
        self._pending = None
        self._upload_buffer = None
        self._load_session = None
        self._loaded = set()
        self._finalized = False
        self._failed = False

    @property
    def w13_k(self):
        cfg = self.load_spec
        return cfg.hidden if cfg.w13_k_padded is None else cfg.w13_k_padded

    @property
    def w2_n(self):
        cfg = self.load_spec
        return cfg.hidden if cfg.w2_n_padded is None else cfg.w2_n_padded

    @property
    def w2_k(self):
        cfg = self.load_spec
        return cfg.intermediate if cfg.w2_k_padded is None else cfg.w2_k_padded

    @property
    def staging_bytes(self):
        values = max(self.load_spec.intermediate * self.w13_k, self.w2_n * self.w2_k)
        return values // 2 + values // 32

    def source_shape(self, group, is_scale):
        cfg = self.load_spec
        divisor = 32 if is_scale else 2
        global_i = cfg.source_intermediate * cfg.tp_size
        return (
            (global_i, cfg.hidden // divisor)
            if group == "w13"
            else (cfg.hidden, global_i // divisor)
        )

    def validate_source_metadata(self, group, is_scale, shape, dtype):
        allowed = ("U8", "F8_E8M0") if is_scale else ("U8", "I8")
        if tuple(shape) != self.source_shape(group, is_scale) or dtype not in allowed:
            raise ValueError(
                f"Invalid MXFP4 metadata: {group} scale={is_scale} {shape} {dtype}"
            )

    def load_shard(self, group, is_scale, tensor, shard_id, expert_id):
        if self._layer is None or self._finalized or self._failed:
            raise RuntimeError("MXFP4 loader is uninitialized, finalized or failed")
        expert = self._layer._map_global_expert_id_to_local_expert_id(expert_id)
        if expert == -1:
            return False
        cfg = self.load_spec
        if not 0 <= expert < cfg.experts:
            raise ValueError("Invalid local expert mapping")
        if shard_id not in (("w1", "w3") if group == "w13" else ("w2",)):
            raise ValueError("MXFP4 shard does not belong to this projection")
        key = (expert, shard_id)
        pending = self._pending
        if key in self._loaded or (pending is not None and pending == (key, is_scale)):
            raise ValueError("Duplicate MXFP4 shard")
        if is_scale and tensor.dtype == torch.float8_e8m0fnu:
            tensor = tensor.view(torch.uint8)
        allowed = (torch.uint8,) if is_scale else (torch.int8, torch.uint8)
        divisor = 32 if is_scale else 2
        shape = self.source_shape(group, is_scale)
        if tensor.dtype not in allowed or tuple(tensor.shape) != shape:
            raise ValueError(
                f"MXFP4 {shard_id}: expected {allowed} {shape}, got {tensor.dtype} {tuple(tensor.shape)}"
            )
        if self._load_session is not None and self._load_session.collecting:
            self._load_session.add(
                self, group, is_scale, tensor, shard_id, expert_id, expert
            )
            return True
        # TP partitioning occurs before quantization, matching the existing
        # per-partition conversion semantics. EP supplies tp_size=1 here.
        dim, length = (
            (0, cfg.source_intermediate)
            if group == "w13"
            else (1, cfg.source_intermediate // divisor)
        )
        tensor = tensor.narrow(dim, cfg.tp_rank * length, length)
        buffer = self._upload_buffer
        if buffer is None or buffer.host is None:
            raise RuntimeError("MXFP4 requires a paired checkpoint upload session")
        owner = (id(self), key)
        if buffer.owner not in (None, owner) or (pending and pending[0] != key):
            raise RuntimeError("MXFP4 checkpoint reader must deliver adjacent pairs")
        if tensor.device.type != "cpu":
            raise ValueError("MXFP4 paired reader must supply CPU tensors")
        n, k = (
            (cfg.intermediate, self.w13_k) if group == "w13" else (self.w2_n, self.w2_k)
        )
        nw, ns = n * k // 2, n * k // 32
        try:
            buffer.owner = owner
            # Copy a possibly strided TP view directly into contiguous staging.
            offset, size = (nw, ns) if is_scale else (0, nw)
            staged = buffer.host[offset : offset + size].view(n, k // divisor)
            if staged.shape != tensor.shape:
                # Padding follows the TP slice. Clear both tails in the
                # shared staging buffer before copying the logical rectangle.
                staged.zero_()
                staged = staged[: tensor.shape[0], : tensor.shape[1]]
            staged.copy_(tensor.view(torch.uint8))
            if pending is None:
                self._pending = (key, is_scale)
                return True
            buffer.gpu[: nw + ns].copy_(buffer.host[: nw + ns], non_blocking=True)
            weight = buffer.gpu[:nw].view(n, k // 2)
            scale = buffer.gpu[nw : nw + ns].view(n, k // 32)
            self._write(group, expert, shard_id, weight, scale)
            # Protect both pinned CPU storage and GPU inputs before reuse.
            buffer.synchronize()
        except Exception:
            # A failed conversion may have touched final storage; never expose
            # or retry it as a successfully loaded layer.
            self._failed = True
            self._pending = None
            raise
        self._pending = None
        buffer.owner = None
        self._loaded.add(key)
        return True

    @abstractmethod
    def convert_shard(self, weight, scale, target, target_scale):
        """Convert one local source shard into its final parameter slice."""


class Mxfp4ToW4A8Loader(Mxfp4WeightLoader):
    source_alignment = 32

    def __init__(self, weight_spec, load_spec, weight_format):
        self.weight_format = weight_format
        super().__init__(weight_spec, load_spec)

    def convert_shard(self, weight, scale, target, target_scale):
        _native_converter("mxfp4_to_w4a8")(
            weight,
            scale,
            target,
            target_scale,
            weight_format=self.weight_format,
            **(
                {"quant_method": self.load_spec.quant_method}
                if self.load_spec.quant_method != "legacy"
                else {}
            ),
            backend="ixformer_native",
        )


class Mxfp4ToIxMMFP4FP8Loader(Mxfp4WeightLoader):
    source_alignment = 32

    def __init__(self, weight_spec, load_spec):
        super().__init__(weight_spec, load_spec)
        if load_spec.hidden % weight_spec.scale_group_size:
            raise ValueError("MXFP4 IxMM gate/up K must be aligned to 256")

    def convert_shard(self, weight, scale, target, target_scale):
        # Pad after TP slicing. Packed zero FP4 codes and the smallest E8M0
        # scale do not change the maximum scale of the real blocks.
        extra_bytes = target.shape[0] - weight.shape[1]
        if extra_bytes:
            weight = torch.nn.functional.pad(weight, (0, extra_bytes))
            scale = torch.nn.functional.pad(scale, (0, extra_bytes // 16))
        _native_converter("mxfp4_to_fp4fp8")(
            weight,
            scale,
            target,
            target_scale,
            backend="ixformer_native",
        )


class Mxfp4ToIxMMMXFP4FP8Loader(Mxfp4WeightLoader):
    source_alignment = 64

    def convert_shard(self, weight, scale, target, target_scale):
        from ixformer.inference import functions as ops

        ops.pack_mxfp4_for_ixmm(weight, scale, target, target_scale)


_DIRECT_QUANT_FORMATS = (
    "ixinfer_w4a8_nn_v2",
    "ixinfer_w4a8_tn_v2",
    "ixmm_w4a8_nn",
)


def validate_mxfp4_quant_method(weight_spec, quant_method):
    if quant_method != "legacy" and weight_spec.format_id not in _DIRECT_QUANT_FORMATS:
        supported = ", ".join(_DIRECT_QUANT_FORMATS)
        raise ValueError(
            f"ilu_compute.moe.quant_method={quant_method!r} requires one of "
            f"({supported}), got {weight_spec.format_id}"
        )


def _require_quant_method_converter(weight_format: str):
    converter = _native_converter("mxfp4_to_w4a8")
    try:
        parameter = inspect.signature(converter).parameters.get("quant_method")
    except (TypeError, ValueError):
        parameter = None
    if parameter is None or parameter.kind not in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        raise RuntimeError(
            "MXFP4 non-legacy quantization requires an ixformer "
            "mxfp4_to_w4a8 converter with a quant_method keyword; "
            "upgrade ixformer before loading weights"
        )
    supported = getattr(converter, "direct_quant_formats", ("ixinfer_nn",))
    if weight_format not in supported:
        raise RuntimeError(
            f"MXFP4 non-legacy quantization for weight_format={weight_format!r} "
            f"is not supported by the installed ixformer mxfp4_to_w4a8 "
            f"(supports {tuple(sorted(supported))}); "
            "upgrade ixformer before loading weights"
        )


def make_mxfp4_loader(weight_spec, load_spec):
    # Match complete semantic contracts, not just a shared TN/NN spelling.
    if weight_spec.format_id == "ixinfer_w4a8_nn_v1" and load_spec.tp_size != 1:
        raise ValueError(
            "NN/v1 row scales require the full expert K before quantization"
        )
    contracts = {
        "ixinfer_w4a8_nn_v1": (
            "ixinfer_nn_v1",
            MoEWeightSpec("ixinfer_w4a8_nn_v1", "NN", torch.int8),
        ),
        "ixinfer_w4a8_tn_v2": (
            "ixinfer_tn",
            MoEWeightSpec("ixinfer_w4a8_tn_v2", "TN", torch.int8, code_multiplier=18),
        ),
        "ixinfer_w4a8_nn_v2": (
            "ixinfer_nn",
            MoEWeightSpec("ixinfer_w4a8_nn_v2", "NN", torch.int8, code_multiplier=18),
        ),
        "ixmm_w4a8_nn": (
            "ixmm_nn",
            MoEWeightSpec("ixmm_w4a8_nn", "NN", torch.int8),
        ),
        "ixmm_mxfp4fp8": (
            Mxfp4ToIxMMMXFP4FP8Loader,
            MoEWeightSpec(
                "ixmm_mxfp4fp8",
                "mxfp4fp8",
                torch.uint8,
                torch.uint8,
                scale_group_size=32,
                alignment=64,
            ),
        ),
        "ixmm_fp4fp8": (
            Mxfp4ToIxMMFP4FP8Loader,
            MoEWeightSpec(
                "ixmm_fp4fp8", "fp4fp8", torch.uint8, scale_group_size=256, alignment=32
            ),
        ),
    }
    entry = contracts.get(weight_spec.format_id)
    if entry is None or entry[1] != weight_spec:
        raise ValueError(f"No MXFP4 loader for weight contract {weight_spec}")
    validate_mxfp4_quant_method(weight_spec, load_spec.quant_method)
    converter, _ = entry
    if load_spec.quant_method != "legacy" and isinstance(converter, str):
        _require_quant_method_converter(converter)
    if isinstance(converter, str):
        return Mxfp4ToW4A8Loader(weight_spec, load_spec, converter)
    return converter(weight_spec, load_spec)
