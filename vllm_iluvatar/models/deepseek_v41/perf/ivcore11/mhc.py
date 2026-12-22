# SPDX-License-Identifier: Apache-2.0
"""Multi-stream Hyper-Connections (MHC) for DeepSeek-V4.1."""

from __future__ import annotations

from collections.abc import Callable
from inspect import Parameter, signature

import torch
from ixformer.inference.functions.models import deepseek_v41 as ixfops


def _bind_mhc_pre(op: Callable) -> Callable:
    """Adapt older ixformer pre-ops once, before the model's forward path."""
    try:
        parameters = signature(op).parameters
    except (TypeError, ValueError):
        parameters = {}
    flag = parameters.get("fuse_reductions")
    if (flag is not None and flag.kind != Parameter.POSITIONAL_ONLY) or any(
        param.kind == Parameter.VAR_KEYWORD for param in parameters.values()
    ):
        return op

    def legacy_pre(*args, fuse_reductions: bool):
        return op(*args)

    return legacy_pre


_mhc_pre_with_pre_mix = _bind_mhc_pre(ixfops.mhc_pre_with_pre_mix)
_mhc_pre_with_sqrsum = _bind_mhc_pre(ixfops.mhc_pre_with_sqrsum)


def hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    return ixfops.hc_collapse(x.contiguous(), pre_mix.contiguous())


def hc_pre_mixes(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre_mix_in: torch.Tensor,
    norm_eps: float,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    post_mult: float = 2.0,
    hc_fn_io: torch.Tensor | None = None,
    sqrsum: torch.Tensor | None = None,
    layer_norm_weight: torch.Tensor | None = None,
    layer_norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project, split and collapse ``x``.

    ``sqrsum`` carries the sum of squares of ``x`` per token (dense or partial), from
    :func:`hc_post_sqrsum`. Given it, the epilogue has no token-wide reduction
    left to do and streams instead, which is ~2x on the kernel; without it the
    op reduces the rms itself.

    ``layer_norm_weight`` folds the layer's own RMSNorm into ``layer_input``, so
    the caller does not run it separately over the row this just wrote. Only the
    streaming path can do that, so callers must apply the norm themselves when
    they pass no ``sqrsum``.
    """
    fn = hc_fn if hc_fn_io is None else hc_fn_io
    if sqrsum is None:
        assert layer_norm_weight is None
        post, comb, layer_input, pre_out = _mhc_pre_with_pre_mix(
            x.contiguous(),
            fn,
            hc_scale,
            hc_base,
            norm_eps,
            hc_eps,
            hc_eps,
            post_mult,
            sinkhorn_iters,
            pre_mix_in,
            fuse_reductions=True,
        )
    else:
        post, comb, layer_input, pre_out = _mhc_pre_with_sqrsum(
            x.contiguous(),
            fn,
            hc_scale,
            hc_base,
            sqrsum,
            norm_eps,
            hc_eps,
            hc_eps,
            post_mult,
            sinkhorn_iters,
            pre_mix_in,
            layer_norm_weight,
            layer_norm_eps,
            fuse_reductions=True,
        )
    return post.squeeze(-1), comb, layer_input, pre_out


def hc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    return ixfops.mhc_post(
        x.contiguous(),
        residual.contiguous(),
        post.contiguous(),
        comb.contiguous(),
    )


def allreduce_hc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused attention-output all-reduce + V4.1 hc_post.

    The all-reduce of the (tensor-parallel) attention output is folded into
    mhc_post, and the kernel still emits the per-token sum of squares of the
    residual it writes -- the same second output :func:`hc_post_sqrsum` returns.
    ``x`` is the local, unreduced o_proj output (``wo_b`` with
    ``reduce_results=False``). Numerically this matches the two-step path
    except for floating-point reduction order (NCCL ring/tree vs the kernel's
    own tree).

    Returns ``(residual, sqrsum)`` exactly like :func:`hc_post_sqrsum`.
    """
    return ixfops.allreduce_mhc_post_with_sqrsum(
        x,
        residual,
        post,
        comb,
        group=group,
    )


def hc_post_with_sqrsum(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``hc_post`` that always returns dense 1D ``[T]`` FP32 ``sqrsum``.

    Used at PP stage boundaries so the wire contract carries a fixed
    ``(batch_size,)`` FP32 tensor for all batch sizes (unlike
    :func:`hc_post_sqrsum`, which switches to 2D partials for ``T <= 16``).
    """
    return ixfops.mhc_post_with_sqrsum(
        x.contiguous(),
        residual.contiguous(),
        post.contiguous(),
        comb.contiguous(),
    )


def hc_post_sqrsum(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``hc_post`` that also returns the sum of squares of the residual it writes.

    The next sub-block's ``pre`` needs exactly that to form its rms, and post
    holds the values in registers anyway, so the second output is free. Pass it
    to :func:`hc_pre_mixes` as ``sqrsum`` -- but only if nothing rewrites the
    residual in between.
    """
    post_op = (
        ixfops.mhc_post_partials
        if residual.shape[0] <= 16
        else ixfops.mhc_post_with_sqrsum
    )
    return post_op(
        x.contiguous(),
        residual.contiguous(),
        post.contiguous(),
        comb.contiguous(),
    )
