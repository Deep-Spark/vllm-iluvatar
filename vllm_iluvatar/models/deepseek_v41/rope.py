from __future__ import annotations

import torch
from ixformer.inference.functions.models import deepseek_v41 as ixfops


def apply_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    inverse: bool = False,
) -> None:
    """Rotate ``x`` in place. ``x`` is ``[1, s, d]`` or ``[1, s, h, d]``."""
    v = x.squeeze(0)
    if v.ndim == 2:
        v = v.unsqueeze(1)
    op = ixfops.inv_rope if inverse else ixfops.rope
    op(v, positions, cos_sin, True, None)
