# SPDX-License-Identifier: Apache-2.0
"""Runtime expert contracts, independent of checkpoint and vLLM Method classes."""

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar

import torch

from vllm_iluvatar.model_executor.layers.fused_moe import local_expert_range

# Tag carried by pre-packed EP FP8 tuples handed from IluMoERunner to compute backends.
ROUTED_PACKED_TAG = "routed_packed"


@dataclass(frozen=True)
class PackedSharedResidual:
    """Packed FP8 tag carrying a local shared branch until the routed gather."""

    row_offset: int
    join: Callable[[], torch.Tensor]


@dataclass(frozen=True)
class MoEWeightSpec:
    format_id: str
    layout: str
    weight_dtype: torch.dtype
    scale_dtype: torch.dtype = torch.float32
    scale_group_size: int = -1
    # IxInfer v2 interprets INT4 codes as multiples of 18; IxMM does not.
    code_multiplier: int = 1
    alignment: int = 256
    min_k: int = 1

    def is_compatible(self, other: "MoEWeightSpec") -> bool:
        """Compare weight encoding. Each backend validates its own kernel dimensions."""
        return (
            self.layout == other.layout
            and self.weight_dtype == other.weight_dtype
            and self.scale_dtype == other.scale_dtype
            and self.scale_group_size == other.scale_group_size
            and self.code_multiplier == other.code_multiplier
        )

    def shapes(self, experts, n, k):
        if self.scale_group_size == 32:
            return (experts, k // 2, n), (experts, k // 32, n)
        if self.scale_group_size == 256:
            k = (k + 255) // 256 * 256
            return (experts, k // 2, n), (experts, k // 256, n)
        weight = (experts, n, k // 2) if self.layout == "TN" else (experts, k, n // 2)
        if self.scale_group_size == 128:
            return weight, (experts, k // 128, n)
        return weight, (experts, 1, n)


@dataclass(frozen=True)
class MoEWeights:
    """Non-owning parameter views: no clone, conversion, or checkpoint state."""

    spec: MoEWeightSpec
    w13_weight: torch.Tensor
    w13_weight_scale: torch.Tensor
    w2_weight: torch.Tensor
    w2_weight_scale: torch.Tensor

    @classmethod
    def from_layer(cls, layer, spec):
        return cls(
            spec,
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
        )


@dataclass(frozen=True)
class MoEComputeConfig:
    hidden: int
    intermediate: int
    local_num_experts: int
    global_num_experts: int
    ep_rank: int = 0
    activation: str = "silu"
    limit: float | None = None
    output_scale: float = 1.0
    apply_router_weight_on_input: bool = False
    # SwiGLU-OAI coefficients, None for every other activation. A backend whose
    # activation op bakes them in has to reject a disagreeing checkpoint.
    alpha: float | None = None
    beta: float | None = None
    # The logical intermediate is shared by gate/up and the activation.
    w2_k_padded: int | None = None
    w13_k_padded: int | None = None
    w2_n_padded: int | None = None
    ep_size: int | None = None
    quantize_before_expand: bool = False

    @property
    def w13_k(self):
        return self.hidden if self.w13_k_padded is None else self.w13_k_padded

    @property
    def w2_n(self):
        return self.hidden if self.w2_n_padded is None else self.w2_n_padded

    @property
    def w2_k(self):
        return self.intermediate if self.w2_k_padded is None else self.w2_k_padded


@dataclass(frozen=True)
class MoEWorkspaceSpec:
    buffers: dict[str, tuple[tuple[int, ...], torch.dtype]]

    def allocate(self, device):
        return MoEWorkspace(self, device)


class MoEWorkspace:
    """Call-scoped lazy scratch. Graph captures own their allocator-pool storage.

    No layer/global cache retains buffers between calls or graph captures.
    Individual operators may also allocate their returned tensors internally.
    """

    def __init__(self, spec, device):
        self.spec = spec
        self.device = device
        self.buffers = {}

    def get(self, name, rows=None):
        shape, dtype = self.spec.buffers[name]
        if rows is not None and not 0 <= rows <= shape[0]:
            raise ValueError(f"{name}: {rows} exceeds workspace capacity {shape[0]}")
        if name not in self.buffers:
            self.buffers[name] = torch.empty(shape, dtype=dtype, device=self.device)
        value = self.buffers[name]
        return value if rows is None else value[:rows]

    def release(self, *names):
        for name in names:
            self.buffers.pop(name, None)


class MoEComputeBackend(ABC):
    """One instance per layer; holds static execution data, never the layer."""

    # Each implementation declares capabilities once. Tuple order defines its
    # default layout; priority makes automatic choice independent of import order.
    name: ClassVar[str]
    supported_layouts: ClassVar[Mapping[str, tuple[str, ...]]]
    # Conversion uses the backend default unless a method requests a group.
    default_group_size: ClassVar[int] = -1
    weight_specs: ClassVar[Mapping[tuple[str, int], MoEWeightSpec]]
    priority: ClassVar[int]
    activation_dtype: ClassVar[torch.dtype] = torch.int8
    standard_layout_columns: ClassVar[int] = 2
    requires_contiguous_experts: ClassVar[bool] = True
    supports_batched_experts: ClassVar[bool] = True
    prefer_hybrid_ep: ClassVar[bool] = True
    supported_activations: ClassVar[tuple[str, ...]] = ("silu", "swiglu")
    supported_batched_activations: ClassVar[tuple[str, ...] | None] = None
    requires_activation_limit: ClassVar[bool] = True
    supports_prequantized_fp8: ClassVar[bool] = False
    supports_prequantized_int8: ClassVar[bool] = False
    supports_packed_int8_prefill: ClassVar[bool] = False
    supports_packed_int8_decode: ClassVar[bool] = False

    def __init__(self, config: MoEComputeConfig, selection):
        self.config = config
        self.selection = selection
        self.hidden = config.hidden
        self.intermediate = config.intermediate
        self.local_num_experts = config.local_num_experts
        self.global_num_experts = config.global_num_experts
        self.output_scale = config.output_scale
        self.limit = config.limit
        error = self.support_error(config, selection)
        if error is not None:
            raise NotImplementedError(error)

    def validate_batched_activation(self):
        allowed = self.supported_batched_activations
        if allowed is not None and self.config.activation not in allowed:
            raise NotImplementedError(
                f"{self.name} batched experts do not support {self.config.activation}"
            )

    @classmethod
    def get_weight_spec(
        cls, layout: str, group_size: int | None = None
    ) -> MoEWeightSpec:
        if group_size is None:
            group_size = cls.default_group_size
        spec = cls.weight_specs.get((layout, group_size))
        if spec is None:
            raise ValueError(
                f"{cls.name} has no weight spec for {layout=} and {group_size=}"
            )
        return spec

    @classmethod
    def support_error(cls, config, selection):
        layouts = cls.supported_layouts.get(selection.arch, ())
        if selection.name != cls.name or selection.layout not in layouts:
            return f"{cls.name} cannot consume {selection.layout} on {selection.arch}"
        if selection.group_size is not None:
            spec = cls.weight_specs.get((selection.layout, selection.group_size))
            if spec is None:
                return f"{cls.name} cannot consume {selection.layout} group_size={selection.group_size}"
            if min(config.w13_k, config.w2_k) < spec.min_k:
                return f"{spec.format_id} requires both K dimensions >= {spec.min_k}"
            if spec.scale_group_size > 0 and any(
                k % spec.scale_group_size for k in (config.w13_k, config.w2_k)
            ):
                return (
                    f"{spec.format_id} requires K divisible by {spec.scale_group_size}"
                )
        if min(config.hidden, config.intermediate, config.local_num_experts) <= 0:
            return "Expert dimensions and local expert count must be positive"
        dimensions = cls.dimension_error(config, selection.layout)
        if dimensions is not None:
            return dimensions
        if config.apply_router_weight_on_input:
            return "Compute backends require output TopK weighting"
        if config.activation not in cls.supported_activations:
            return f"{cls.name} does not support activation {config.activation}"
        if cls.requires_activation_limit and config.limit is None:
            return f"{cls.name} requires clamped SwiGLU"
        return None

    @classmethod
    def padded_config(cls, config):
        """Runtime dims this backend needs. Default: keep the logical config."""
        return config

    @classmethod
    def dimension_error(cls, config, layout):
        """Why this layout's kernels cannot take these dimensions, or None.

        The default is the weight spec's single alignment, which a backend
        overrides when its kernels state a rule per projection -- ``w13`` and
        ``w2`` do not use hidden and intermediate in the same role.
        """
        spec = cls.get_weight_spec(layout)
        if config.hidden % spec.alignment or config.intermediate % spec.alignment:
            return f"{cls.name} requires {spec.alignment}-aligned dimensions"
        return None

    @property
    def weight_spec(self) -> MoEWeightSpec:
        return self.get_weight_spec(self.selection.layout, self.selection.group_size)

    def validate_weights(self, weights):
        if weights.spec != self.weight_spec:
            raise ValueError(
                f"Expected {self.weight_spec.format_id}, got {weights.spec.format_id}"
            )
        device = weights.w13_weight.device
        for prefix, n, k in (
            ("w13", 2 * self.intermediate, self.config.w13_k),
            ("w2", self.config.w2_n, self.config.w2_k),
        ):
            w = getattr(weights, prefix + "_weight")
            s = getattr(weights, prefix + "_weight_scale")
            expected_w, expected_s = self.weight_spec.shapes(
                self.local_num_experts, n, k
            )
            if (tuple(w.shape), tuple(s.shape)) != (expected_w, expected_s):
                raise ValueError(
                    f"{prefix}: expected weight {expected_w}, scale {expected_s}; got {tuple(w.shape)}, {tuple(s.shape)}"
                )
            if (
                w.dtype != self.weight_spec.weight_dtype
                or s.dtype != self.weight_spec.scale_dtype
            ):
                raise TypeError(
                    f"{prefix}: invalid weight/scale dtype for {self.weight_spec.format_id}"
                )
            if (
                w.device != device
                or s.device != device
                or not w.is_contiguous()
                or not s.is_contiguous()
            ):
                raise ValueError(
                    f"{prefix}: weights/scales must be contiguous on one device"
                )

    def standard_layout_width(self, rows, skip_sort):
        """Columns of the Standard group layout; the width selects the kernel.

        A backend whose routing op sorts experts by token count encodes that in
        a third column, and reading a two-column layout is how the caller asks
        it not to sort. The default has no such choice.
        """
        return self.standard_layout_columns

    def workspace_spec(self, rows, dtype, *, batched=False, skip_sort=False):
        # rows is expanded Standard capacity (T * topk) or padded Batched rows.
        qdtype = self.activation_dtype
        return MoEWorkspaceSpec(
            {
                "layout": (
                    (
                        self.local_num_experts,
                        2 if batched else self.standard_layout_width(rows, skip_sort),
                    ),
                    torch.int32,
                ),
                "mapping": ((rows,), torch.int32),
                "input": ((rows, self.config.w13_k), qdtype),
                "input_scale": ((rows, 1), torch.float32),
                "gemm1": ((rows, 2 * self.intermediate), dtype),
                "gemm2": ((rows, self.config.w2_n), dtype),
            }
        )

    def local_range(self, expert_map):
        if expert_map is None:
            return 0, self.local_num_experts
        return local_expert_range(
            self.global_num_experts,
            self.local_num_experts,
            self.config.ep_rank,
            self.config.ep_size,
        )

    @staticmethod
    def empty_standard_output(x, output, residual):
        if output is None:
            output = torch.empty_like(x)
        if residual is None:
            return output.zero_()
        return output.copy_(residual)

    @abstractmethod
    def run_standard(
        self,
        x,
        weights,
        topk_weights,
        topk_ids,
        expert_map,
        *,
        workspace,
        output=None,
        residual=None,
        w13_gemm_mode=None,
    ):
        """Write/return weighted [T,H]; allocate only if output is None.

        The caller owns output. No collective or post-reduce output copy.
        """

    @abstractmethod
    def run_batched(self, x, weights, scale, counts, *, output, workspace):
        """Write unweighted [E,capacity,H]; communication combine owns TopK."""

    def ixmm_nn_support_error(self, weights: MoEWeights) -> str | None:
        """Return why 3-column IXMM W4A8 NN grouped execution is unsupported, or None."""
        return f"{self.name} does not support IXMM W4A8 NN grouped execution"

    def prepare_ixmm_nn_weights(self, weights: MoEWeights) -> MoEWeights:
        """Return non-owning W4A8 NN weights with IXMM-convention 2D FP32 scales."""
        raise NotImplementedError(
            f"{self.name} does not support IXMM W4A8 NN grouped execution"
        )

    def run_ixmm_fc1_act_quant(
        self,
        x: torch.Tensor,
        scale_x: torch.Tensor,
        weights: MoEWeights,
        group_layout: torch.Tensor,
        *,
        fc1_out: torch.Tensor,
        act_out: torch.Tensor,
        act_scale_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run grouped W4A8 NN FC1 + SwiGLU INT8 quantization on a 3-column layout."""
        raise NotImplementedError(
            f"{self.name} does not support IXMM W4A8 NN grouped execution"
        )


@dataclass(frozen=True)
class MoEComputeSelection:
    name: str
    layout: str
    arch: str
    group_size: int | None = None


_BACKENDS: dict[str, type[MoEComputeBackend]] = {}
_BUILTINS_LOADED = False
_COMPUTE_EXTENSIONS: dict[str, object] = {}


def register_compute_extension(name: str, extension: object) -> None:
    """Attach an optional implementation that a backend may delegate to.

    The extension is supplied by its owner. This registry does not choose an
    implementation from a model name or an environment variable.
    """
    _COMPUTE_EXTENSIONS[name] = extension


def get_compute_extension(name: str) -> object | None:
    return _COMPUTE_EXTENSIONS.get(name)


def unregister_compute_extension(name: str) -> None:
    _COMPUTE_EXTENSIONS.pop(name, None)


def register_moe_backend(cls):
    """Register a concrete compute implementation; duplicate names are errors."""
    if not issubclass(cls, MoEComputeBackend) or inspect.isabstract(cls):
        raise TypeError("A backend must implement MoEComputeBackend")
    if not cls.name or cls.name in _BACKENDS:
        raise ValueError(f"Duplicate/empty MoE backend name: {cls.name!r}")
    if any(
        key != (spec.layout, spec.scale_group_size)
        for key, spec in cls.weight_specs.items()
    ):
        raise ValueError(f"Inconsistent weight spec key for {cls.name}")
    if not cls.supported_layouts or not all(cls.supported_layouts.values()):
        raise ValueError(f"Incomplete weight contracts for {cls.name}")
    for layouts in cls.supported_layouts.values():
        for layout in layouts:
            cls.get_weight_spec(layout)
    cls.supported_layouts = MappingProxyType(dict(cls.supported_layouts))
    cls.weight_specs = MappingProxyType(dict(cls.weight_specs))
    _BACKENDS[cls.name] = cls
    return cls


def _load_builtin_backends():
    global _BUILTINS_LOADED
    if not _BUILTINS_LOADED:
        # Explicit discovery avoids package scanning and import-order priorities.
        from . import ilu_ixinfer_w4a8, ilu_ixmm_fp4fp8, ilu_ixmm_w4a8  # noqa: F401

        _BUILTINS_LOADED = True


def select_moe_backend(arch, *, name="auto", layout="auto", config=None):
    """Select by compute capabilities only; no quantization/config dependencies."""
    _load_builtin_backends()
    if name != "auto" and name not in _BACKENDS:
        raise ValueError(f"Unknown MoE backend {name!r}")
    candidates = sorted(_BACKENDS.values(), key=lambda cls: (cls.priority, cls.name))
    reasons = []
    for cls in candidates:
        if name != "auto" and name != cls.name:
            continue
        layouts = cls.supported_layouts.get(arch, ())
        if not layouts or (layout != "auto" and layout not in layouts):
            reasons.append(f"{cls.name}: {arch}/{layout} unsupported")
            continue
        selection = MoEComputeSelection(
            cls.name, layouts[0] if layout == "auto" else layout, arch
        )
        error = cls.support_error(config, selection) if config is not None else None
        if error is None:
            return selection
        reasons.append(error)
    raise ValueError("No compatible MoE compute backend: " + "; ".join(reasons))


def get_moe_backend(selection):
    _load_builtin_backends()
    try:
        cls = _BACKENDS[selection.name]
    except KeyError:
        raise ValueError(f"Unknown MoE backend {selection.name!r}") from None
    if selection.layout not in cls.supported_layouts.get(selection.arch, ()):
        raise ValueError(f"Unsupported selection {selection}")
    return cls


def make_moe_compute(config, selection):
    return get_moe_backend(selection)(config, selection)
