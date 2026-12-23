# SPDX-License-Identifier: Apache-2.0
"""iHC (independent Hyper-Connections) layers for HY V4 on Iluvatar.

Corresponds to: vllm/models/hy_v4/nvidia/hc.py (upstream #54160)

iHC replaces the single residual stream of a standard transformer with
``hc_mult`` parallel residual channels. Each decoder sub-block reduces the
channels to one hidden state (`HYV4HCPreLayer`), runs the sub-block, then
scatters the result back over the channels (`HYV4HCPostLayer`). The final
`HYV4HCHeadLayer` merges the channels before the model's output norm.

Uses ixformer's ``fuse_ihc_pre`` / ``fuse_ihc_post`` / ``fuse_ihc_head`` on
ivcore11 and ivcore30. On ivcore11, pre/head keep FP32 projection weights.
The native split-K kernels handle up to 64 tokens. Larger batches can opt in
to native FP32 prefill at widths 4096 and 6144 with a separate RMSNorm.
Other inputs keep the existing FP32 projection.
"""

from __future__ import annotations

import inspect
from functools import cache

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import ReplicatedLinear

from vllm_iluvatar import envs
from vllm_iluvatar.ilu_util.arch import is_ivcore11

logger = init_logger(__name__)

# ixformer's native iHC kernels hard-reject every other shape; these constants
# describe the kernel contract, while each layer's hc_mult/hidden_size still
# comes from the model config and is checked against that contract below.
_NATIVE_HC_MULT = 4
_NATIVE_HIDDEN_DIMS = (3072, 4096, 6144)
_PREFILL_HIDDEN_DIMS = (4096, 6144)
_SMALL_BATCH = 64  # ixformer kIhcPreSmallBatch


def _ihc_ops() -> object | None:
    """Return the ixformer iHC op namespace, or None when unavailable.

    Imported lazily and per call site rather than at module import: this module
    is imported during model construction on the host too (unit tests), where
    ixformer may be absent, and the arch gate can only be evaluated once a
    device is up.

    Every rejection is logged once. Falling back is correct but costs two
    ``[num_tokens, hc, d]`` fp32 reductions per sub-block, and under
    ``FULL_DECODE_ONLY`` the graph captures whichever path was live -- so a
    silent fallback means capturing a slow graph and measuring it as if it were
    the fused one. The log is what tells the two apart after the fact.
    """
    from vllm_iluvatar.ilu_util.arch import cuda_arch

    if not envs.VLLM_ILU_HYV4_FUSE_IHC:
        return None
    if cuda_arch() not in ("ivcore11", "ivcore30"):
        logger.warning_once(
            "HYV4 iHC is running the eager fallback: fused iHC requires "
            "ivcore11 or ivcore30."
        )
        return None
    try:
        import ixformer.inference.functions.models.hy4.ihc.float.ihc as ixf_ops
    except ImportError:
        logger.warning_once(
            "HYV4 iHC is running the eager fallback: ixformer is not "
            "importable. Correct, but far slower than fuse_ihc_*."
        )
        return None
    if not all(
        hasattr(ixf_ops, name)
        for name in ("fuse_ihc_pre", "fuse_ihc_post", "fuse_ihc_head")
    ):
        logger.warning_once(
            "HYV4 iHC is running the eager fallback: this ixformer build has "
            "no fuse_ihc_pre. Correct, but far slower than fuse_ihc_*."
        )
        return None
    logger.info_once("HYV4 iHC is using ixformer's fused fuse_ihc_* kernels.")
    return ixf_ops


@cache
def _native_supports_3072(device):
    """The older pinned binary exports the same ops but rejects this width."""
    import ixformer.inference.functions.models.hy4.ihc.float.ihc as ops

    residual = torch.zeros((1, 4, 3072), dtype=torch.bfloat16, device=device)
    gates = torch.zeros((1, 4), dtype=torch.float32, device=device)
    try:
        ops.fuse_ihc_post(residual[:, 0], residual, gates, backend="ixformer_native")
    except RuntimeError as error:
        if "hidden dim must be 6144 (HYV4 production) or 4096" not in str(error):
            raise
        logger.warning_once(
            "Installed IxFormer lacks native 3072-wide iHC; using the FP32 fallback."
        )
        return False
    return True


def _native_shape(x: torch.Tensor, *, hc_mult: int, hidden_dim: int) -> bool:
    if hc_mult != _NATIVE_HC_MULT or hidden_dim not in _NATIVE_HIDDEN_DIMS:
        logger.warning_once(
            "HYV4 iHC is running the eager fallback: fused iHC supports "
            "hc_mult=%d and hidden_size in %s, but the model config has "
            "hc_mult=%d and hidden_size=%d.",
            _NATIVE_HC_MULT,
            _NATIVE_HIDDEN_DIMS,
            hc_mult,
            hidden_dim,
        )
        return False
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 3
        and x.shape[0] > 0
        and x.shape[1] == hc_mult
        and x.shape[2] == hidden_dim
        and x.is_contiguous()
        and (hidden_dim != 3072 or _native_supports_3072(x.device))
    )


def _native_projection_shape(
    x: torch.Tensor,
    *,
    hc_mult: int,
    hidden_dim: int,
    fused: bool = False,
    allow_prefill: bool = True,
) -> bool:
    # Above the split-K limit ixformer uses BF16 GEMM for width 3072 or
    # fused RMSNorm/quantization. The caller must apply the norm separately.
    return (
        _native_shape(x, hc_mult=hc_mult, hidden_dim=hidden_dim)
        and x.data_ptr() % 16 == 0
        and (
            not is_ivcore11()
            or x.shape[0] <= _SMALL_BATCH
            or (
                allow_prefill
                and envs.VLLM_ILU_HYV4_PREFILL_IHC
                and hidden_dim in _PREFILL_HIDDEN_DIMS
                and not fused
            )
        )
    )


def _native_post_shape(
    branch: torch.Tensor,
    residual: torch.Tensor,
    gates: torch.Tensor,
    *,
    hc_mult: int,
    hidden_dim: int,
) -> bool:
    if not _native_shape(residual, hc_mult=hc_mult, hidden_dim=hidden_dim):
        return False
    rows = residual.shape[0]
    # The MR prefill kernels use pairs of BF16 values. Generic post kernels
    # use 16-byte vector loads for the branch, residual and gates.
    prefill = (
        is_ivcore11() and rows > _SMALL_BATCH and hidden_dim in _PREFILL_HIDDEN_DIMS
    )
    alignment = 4 if prefill else 16
    return (
        branch.shape == (rows, hidden_dim)
        and branch.dtype == torch.bfloat16
        and gates.shape == (rows, hc_mult)
        and gates.dtype == torch.float32
        and all(
            t.device == residual.device
            and t.is_contiguous()
            and t.data_ptr() % alignment == 0
            for t in (branch, residual, gates)
        )
    )


@cache
def _supports_op_kwarg(fn: object, kwarg: str) -> bool:
    try:
        return kwarg in inspect.signature(fn).parameters  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def _valid_fused_rms_weight(
    rms_weight: torch.Tensor | None, *, hidden_dim: int
) -> bool:
    if rms_weight is None:
        return True
    return (
        rms_weight.is_cuda
        and rms_weight.dtype == torch.bfloat16
        and rms_weight.dim() == 1
        and rms_weight.shape[0] == hidden_dim
        and rms_weight.is_contiguous()
        and rms_weight.data_ptr() % 16 == 0
    )


def _native_projection(module: nn.Module, weight: torch.Tensor) -> torch.Tensor:
    """Keep FP32 for BI split-K; cache the existing BF16 path on ivcore30.

    The small-batch native kernel accepts FP32 weights directly.
    """

    if is_ivcore11():
        return weight
    if weight.dtype != torch.float32:
        return weight
    cached = getattr(module, "_ihc_w_bf16", None)
    if cached is None or cached.shape != weight.shape:
        cached = weight.to(torch.bfloat16).contiguous()
        module._ihc_w_bf16 = cached
    return cached


class HYV4HCPreLayer(nn.Module):
    """iHC pre-processing layer.

    Steps:
        1. RMS-normalize the flattened ``[num_tokens, hc * d]`` input.
        2. Project to the pre/post gating logits.
        3. Turn the logits into sigmoid gates.
        4. Reduce over the channel dim with the pre gates.
    """

    def __init__(
        self,
        config: PretrainedConfig,
        hidden_dim: int,
        hc_mult: int = 4,
        magnitude: float = 2.0,
        init_std: float = 6e-3,
        base_noise_std: float = 0.0,
        hc_eps: float = 1e-6,
        layernorm_epsilon: float = 1e-5,
        prefix: str = "",
        *,
        fused_fp32_projection: bool = False,
    ):
        super().__init__()
        self.config = config
        self.fused_fp32_projection = fused_fp32_projection
        self.hidden_dim = hidden_dim
        self.hc_mult = hc_mult
        self.magnitude = magnitude
        self.hc_eps = hc_eps
        self.layernorm_epsilon = layernorm_epsilon
        hc_in_dim = hc_mult * hidden_dim
        mix_hc = 2 * hc_mult  # pre + post only, no comb

        # Preserve a version counter for split weights even if vLLM constructs
        # the model in inference mode. A reload can update the same parameter.
        with torch.inference_mode(False), torch.no_grad():
            self.hc_fn = ReplicatedLinear(
                input_size=hc_in_dim,
                output_size=mix_hc,
                params_dtype=torch.float32,
                bias=False,
                prefix=f"{prefix}.hc_fn",
            )
        self.hc_scale = nn.Parameter(torch.empty(2, dtype=torch.float32))
        self.hc_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))

        self.reset_parameters(init_std, base_noise_std)

    def reset_parameters(self, init_std: float, base_noise_std: float = 0.0) -> None:
        """Initialize the gate scale and per-channel gate bias."""
        del init_std  # hc_fn is initialized by ReplicatedLinear
        nn.init.constant_(self.hc_scale, 0.01)
        with torch.no_grad():
            self.hc_base[: self.hc_mult].fill_(
                -torch.log(torch.tensor(self.hc_mult - 1.0, dtype=self.hc_base.dtype))
            )
            self.hc_base[self.hc_mult : 2 * self.hc_mult].fill_(0.0)
            if base_noise_std > 0.0:
                self.hc_base.add_(torch.randn_like(self.hc_base) * base_noise_std)

    def forward(
        self,
        x: torch.Tensor,
        *,
        row_stats: torch.Tensor | None = None,
        rms_weight: torch.Tensor | None = None,
        rms_eps: float = 0.0,
        q_out: torch.Tensor | None = None,
        scale_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce the iHC channels and emit the post gates.

        Args:
            x: Input of shape ``[num_tokens, hc, d]``.

        Returns:
            A tuple of the pre-gated reduction ``[num_tokens, d]`` and the post
            gates ``[num_tokens, hc]`` consumed by `HYV4HCPostLayer`.
        """
        ops = _ihc_ops()
        fused = rms_weight is not None or q_out is not None or scale_out is not None
        if ops is not None and _native_projection_shape(
            x,
            hc_mult=self.hc_mult,
            hidden_dim=self.hidden_dim,
            fused=fused,
            # HY4 Flash owns its FP32 path and its checkpoint reload lifecycle.
            allow_prefill=not self.fused_fp32_projection,
        ):
            prefill = is_ivcore11() and x.shape[0] > _SMALL_BATCH
            if prefill:
                from .ihc_prefill import try_projection

                accelerated = try_projection(self, x, row_stats=row_stats)
                if accelerated is not None:
                    return accelerated
            return ops.fuse_ihc_pre(
                x,
                _native_projection(self, self.hc_fn.weight),
                self.hc_scale,
                self.hc_base,
                norm_eps=self.layernorm_epsilon,
                hc_eps=self.hc_eps,
                magnitude=self.magnitude,
                rms_weight=rms_weight,
                rms_eps=rms_eps,
                q_out=q_out,
                scale_out=scale_out,
                backend="ixformer_native" if prefill else None,
            )
        if fused:
            raise RuntimeError(
                "HYV4HCPreLayer: fused rms_weight/q_out requires native iHC projection"
            )

        if (
            ops is not None
            and self.fused_fp32_projection
            and _native_shape(x, hc_mult=self.hc_mult, hidden_dim=self.hidden_dim)
        ):
            from .ihc_fused import fp32_ihc

            return fp32_ihc(
                x,
                self.hc_fn,
                self.hc_scale,
                self.hc_base,
                self.layernorm_epsilon,
                self.hc_eps,
                self.magnitude,
            )

        shape = x.size()  # [num_tokens, hc, d]
        hc = self.hc_mult
        hc_eps = self.hc_eps

        x_flat = x.flatten(1).float()  # [num_tokens, hc*d]

        rsqrt = torch.rsqrt(
            x_flat.square().mean(-1, keepdim=True) + self.layernorm_epsilon
        )
        mixes = self.hc_fn(x_flat)[0] * rsqrt  # [num_tokens, 2*hc]

        pre_raw = mixes[..., :hc]
        post_raw = mixes[..., hc : 2 * hc]

        pre = (
            torch.sigmoid(
                pre_raw * self.hc_scale[0].float() + self.hc_base[:hc].float()
            )
            + hc_eps
        )
        post = (
            self.magnitude
            * torch.sigmoid(
                post_raw * self.hc_scale[1].float() + self.hc_base[hc : 2 * hc].float()
            )
            + hc_eps
        )

        y = torch.sum(pre.unsqueeze(-1) * x.reshape(shape), dim=1)  # [num_tokens, d]
        return y.to(x.dtype), post


class HYV4HCPostLayer(nn.Module):
    """iHC post-processing layer.

    Applies post-gating to the sub-block output and adds the multi-channel
    residual (no comb mixing)::

        y[n, i, d] = post[n, i] * x[n, d] + residual[n, i, d]
    """

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.config = config
        self.hc_mult = config.hc_mult
        self.hidden_dim = config.hidden_size

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor
    ) -> torch.Tensor:
        """Scatter the sub-block output back onto the iHC channels.

        Args:
            x: Attention/MLP output of shape ``[num_tokens, d]``.
            residual: Multi-channel residual ``[num_tokens, hc, d]``.
            post: Post gates ``[num_tokens, hc]`` from `HYV4HCPreLayer`.

        Returns:
            The updated residual channels ``[num_tokens, hc, d]``.
        """
        ops = _ihc_ops()
        if ops is not None and _native_post_shape(
            x, residual, post, hc_mult=self.hc_mult, hidden_dim=self.hidden_dim
        ):
            return ops.fuse_ihc_post(x, residual, post)

        dtype = x.dtype
        x = x.float()
        residual = residual.float()
        post = post.float()

        post_gated = post.unsqueeze(-1) * x.unsqueeze(-2)  # [num_tokens, hc, d]
        y = post_gated + residual
        return y.to(dtype)


class HYV4HCHeadLayer(nn.Module):
    """iHC head layer.

    Merges the iHC channels back into a single hidden state before the final
    layer norm, using an RMS-normed projection plus sigmoid-gated reduction.
    """

    def __init__(
        self,
        config: PretrainedConfig,
        hidden_size: int,
        hc_mult: int = 4,
        hc_eps: float = 1e-6,
        init_std: float = 6e-3,
        base_noise_std: float = 0.0,
        prefix: str = "",
        *,
        fused_fp32_projection: bool = False,
    ):
        super().__init__()
        self.config = config
        self.fused_fp32_projection = fused_fp32_projection
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.hc_eps = hc_eps
        self.hc_head_fn = ReplicatedLinear(
            input_size=hc_mult * hidden_size,
            output_size=hc_mult,
            params_dtype=torch.float32,
            bias=False,
            prefix=f"{prefix}.hc_head_fn",
        )
        self.hc_head_base = nn.Parameter(torch.empty(hc_mult, dtype=torch.float32))
        self.hc_head_scale = nn.Parameter(torch.empty(1, dtype=torch.float32))

        self.reset_parameters(init_std, base_noise_std)

    def reset_parameters(
        self, init_std: float = 6e-3, base_noise_std: float = 0.0
    ) -> None:
        """Initialize the head gate scale and per-channel gate bias."""
        del init_std  # hc_head_fn is initialized by ReplicatedLinear
        nn.init.constant_(self.hc_head_scale, 0.01)
        with torch.no_grad():
            self.hc_head_base.fill_(
                -torch.log(
                    torch.tensor(self.hc_mult - 1.0, dtype=self.hc_head_base.dtype)
                )
            )
            if base_noise_std > 0.0:
                self.hc_head_base.add_(
                    torch.randn_like(self.hc_head_base) * base_noise_std
                )

    def can_fuse_norm(
        self, x: torch.Tensor, rms_weight: torch.Tensor | None = None
    ) -> bool:
        ops = _ihc_ops()
        return (
            ops is not None
            and _supports_op_kwarg(ops.fuse_ihc_head, "rms_weight")
            and _native_projection_shape(
                x, hc_mult=self.hc_mult, hidden_dim=self.hidden_size, fused=True
            )
            and _valid_fused_rms_weight(rms_weight, hidden_dim=self.hidden_size)
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        rms_weight: torch.Tensor | None = None,
        rms_eps: float = 0.0,
    ) -> torch.Tensor:
        """Merge the iHC channels into a single hidden state.

        Args:
            x: Input of shape ``[num_tokens, hc, d]``.

        Returns:
            The merged hidden state ``[num_tokens, d]``.
        """
        ops = _ihc_ops()
        if ops is not None and _native_projection_shape(
            x,
            hc_mult=self.hc_mult,
            hidden_dim=self.hidden_size,
            fused=rms_weight is not None,
            allow_prefill=not self.fused_fp32_projection,
        ):
            prefill = is_ivcore11() and x.shape[0] > _SMALL_BATCH
            return ops.fuse_ihc_head(
                x,
                _native_projection(self, self.hc_head_fn.weight),
                self.hc_head_scale,
                self.hc_head_base,
                norm_eps=self.config.rms_norm_eps,
                hc_eps=self.hc_eps,
                rms_weight=rms_weight,
                rms_eps=rms_eps,
                backend="ixformer_native" if prefill else None,
            )
        if rms_weight is not None:
            raise RuntimeError(
                "HYV4HCHeadLayer: fused rms_weight requires native iHC projection"
            )

        if (
            ops is not None
            and self.fused_fp32_projection
            and _native_shape(x, hc_mult=self.hc_mult, hidden_dim=self.hidden_size)
        ):
            from .ihc_fused import fp32_ihc

            y, _ = fp32_ihc(
                x,
                self.hc_head_fn,
                self.hc_head_scale,
                self.hc_head_base,
                self.config.rms_norm_eps,
                self.hc_eps,
            )
            return y

        shape, x_dtype = x.size(), x.dtype

        x = x.flatten(1).float()  # [num_tokens, hc*d]
        rsqrt = torch.rsqrt(
            x.square().mean(-1, keepdim=True) + self.config.rms_norm_eps
        )
        mixes = self.hc_head_fn(x)[0] * rsqrt  # [num_tokens, hc]
        pre = (
            torch.sigmoid(
                mixes * self.hc_head_scale.float() + self.hc_head_base.float()
            )
            + self.hc_eps
        )
        y = torch.sum(pre.unsqueeze(-1) * x.reshape(shape), dim=1)  # [num_tokens, d]
        return y.to(x_dtype)


class HYV4HCLayer(nn.Module):
    """Wrapper owning one iHC boundary (pre + post) of a decoder sub-block."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_idx: int,
        init_std: float = 6e-3,
        base_noise_std: float = 0.0,
        prefix: str = "",
        *,
        fused_fp32_projection: bool = False,
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.enable_ihc = getattr(config, "enable_ihc", False)
        if self.enable_ihc:
            self.hc_pre = HYV4HCPreLayer(
                config,
                config.hidden_size,
                config.hc_mult,
                config.hc_magnitude,
                init_std,
                base_noise_std,
                config.hc_eps,
                config.rms_norm_eps,
                prefix=f"{prefix}.hc_pre",
                fused_fp32_projection=fused_fp32_projection,
            )
            self.hc_post = HYV4HCPostLayer(config)

    def invalidate_projection_cache(self) -> None:
        """Checkpoint loading through param.data bypasses the version counter."""
        if self.enable_ihc:
            self.hc_pre._hy4_split_projection = None

    def prepare_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize the sub-block input to 3D when iHC is enabled."""
        if not self.enable_ihc:
            return hidden_states
        return self._prepare_input_to_3d(hidden_states)

    def _prepare_input_to_3d(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Reshape the iHC input to ``[num_tokens, hc, h]``.

        Accepted inputs are ``[num_tokens, hc, h]`` (no-op), ``[num_tokens, h]``
        (broadcast over the channels) and ``[num_tokens, hc * h]`` (reshape).
        """
        if hidden_states.dim() == 3:
            return hidden_states
        if hidden_states.dim() != 2:
            raise RuntimeError(
                f"HC expects a 2D/3D tensor, got shape={tuple(hidden_states.shape)}"
            )

        d0, d1 = hidden_states.shape
        h = self.config.hidden_size
        hc = self.config.hc_mult

        if d1 == h:
            return hidden_states.unsqueeze(1).repeat(1, hc, 1)

        expected = hc * h
        if d1 == expected:
            return hidden_states.reshape(d0, hc, h)

        raise RuntimeError(
            f"HC expects last dim to be hidden_size ({h})"
            f"or hc_mult*hidden_size ({expected}), got {d1}. "
            f"hc_mult={hc}, hidden_size={h}."
        )

    def can_fuse_norm(
        self,
        hidden_states: torch.Tensor,
        rms_weight: torch.Tensor | None = None,
    ) -> bool:
        ops = _ihc_ops()
        return (
            self.enable_ihc
            and ops is not None
            and _supports_op_kwarg(ops.fuse_ihc_pre, "rms_weight")
            and _native_projection_shape(
                hidden_states,
                hc_mult=self.config.hc_mult,
                hidden_dim=self.config.hidden_size,
                fused=True,
            )
            and _valid_fused_rms_weight(rms_weight, hidden_dim=self.config.hidden_size)
        )

    def can_fuse_fp8_quant(self) -> bool:
        ops = _ihc_ops()
        return (
            self.enable_ihc
            and ops is not None
            and _supports_op_kwarg(ops.fuse_ihc_pre, "q_out")
        )

    def pre(
        self,
        hidden_states: torch.Tensor,
        *,
        row_stats: torch.Tensor | None = None,
        rms_weight: torch.Tensor | None = None,
        rms_eps: float = 0.0,
        q_out: torch.Tensor | None = None,
        scale_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Reduce the iHC channels and produce the post gates.

        Returns:
            A tuple of the reduced hidden states ``[num_tokens, d]``, the post
            gates ``[num_tokens, hc]`` (``None`` when iHC is disabled) and the
            residual (the untouched input).
        """
        if not self.enable_ihc:
            return hidden_states, None, hidden_states
        reduced, post_gates = self.hc_pre(
            hidden_states,
            row_stats=row_stats,
            rms_weight=rms_weight,
            rms_eps=rms_eps,
            q_out=q_out,
            scale_out=scale_out,
        )
        return reduced, post_gates, hidden_states

    def post(
        self,
        output_with_bias: torch.Tensor,
        residual: torch.Tensor,
        post_gates: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply post-gating and add the residual."""
        if not self.enable_ihc:
            return output_with_bias + residual
        assert post_gates is not None
        return self.hc_post(output_with_bias, residual, post_gates)

    def post_with_statistics(
        self,
        output: torch.Tensor,
        residual: torch.Tensor,
        post_gates: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if (
            post_gates is not None
            and envs.VLLM_ILU_HYV4_PREFILL_IHC
            and is_ivcore11()
            and _ihc_ops() is not None
        ):
            from .ihc_prefill import try_post_with_statistics

            prepared = try_post_with_statistics(output, residual, post_gates)
            if prepared is not None:
                return prepared
        return self.post(output, residual, post_gates), None

    def post_then_pre(
        self,
        output: torch.Tensor,
        residual: torch.Tensor,
        post_gates: torch.Tensor | None,
        next_layer: HYV4HCLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Fuse a local sub-block boundary; no prepared state crosses PP stages."""

        ops = _ihc_ops()
        pre = getattr(next_layer, "hc_pre", None)
        if (
            pre is not None
            and post_gates is not None
            and envs.VLLM_ILU_HYV4_PREFILL_IHC
            and is_ivcore11()
            and ops is not None
            and hasattr(ops, "fuse_ihc_post_pre")
            and residual.shape[0] > _SMALL_BATCH
            and pre.hidden_dim in _PREFILL_HIDDEN_DIMS
            and pre.hc_fn.weight.dtype == torch.float32
            and _native_post_shape(
                output,
                residual,
                post_gates,
                hc_mult=pre.hc_mult,
                hidden_dim=pre.hidden_dim,
            )
        ):
            from .ihc_prefill import try_projection

            accelerated = try_projection(pre, residual, output, post_gates)
            if accelerated is not None:
                return accelerated
            updated, reduced, next_gates = ops.fuse_ihc_post_pre(
                output,
                residual,
                post_gates,
                pre.hc_fn.weight,
                pre.hc_scale,
                pre.hc_base,
                norm_eps=pre.layernorm_epsilon,
                hc_eps=pre.hc_eps,
                magnitude=pre.magnitude,
                backend="ixformer_native",
            )
            return reduced, next_gates, updated
        updated = self.post(output, residual, post_gates)
        return next_layer.pre(next_layer.prepare_input(updated))
