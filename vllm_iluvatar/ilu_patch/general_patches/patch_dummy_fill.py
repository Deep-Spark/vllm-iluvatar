# SPDX-License-Identifier: Apache-2.0
"""Dummy bringup fill: <16-bit scratch OOM guard and neutral scale mark.

Corresponds to: vllm/model_executor/model_loader/weight_utils.py
                ``initialize_single_dummy_weight``;
                vllm/model_executor/model_loader/dummy_loader.py
                ``DummyModelLoader.load_weights``
Why           : Community path for <16-bit dtypes allocates a full FP16 twin
                (``empty_like(..., float16)`` + ``uniform_``). Large MoE FP8
                experts at TP=1 can request tens of GiB scratch and OOM during
                ``--load-format dummy`` bringup. BF16/FP16 never enter that
                branch. Dummy fill also randomizes scale tensors unless
                ``dummy_weight_value`` is set first.
How           : wrap the community helper; for FP8 (and other <16-bit floats)
                use in-place ``fill_(1e-3)`` (bringup does not need real
                uniform noise, and all-zero FP8 MoE routing is not a useful
                dummy baseline). All other dtypes / meta /
                ``dummy_weight_value`` / TPU / ROCm integer paths stay on
                the original function.
                Wrap ``DummyModelLoader.load_weights`` to
                ``mark_dummy_scale_values`` before the community fill.
                No full-body fingerprint — wrap only, so upstream edits to
                non-FP8 paths do not break plugin load.
Remove        : when upstream drops the full-tensor FP16 scratch for FP8 dummy
                and keeps dummy scales at a neutral value.
"""

from __future__ import annotations

import functools

import torch

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="dummy <16-bit fill_ + mark neutral dummy scales",
    )


def _apply() -> None:
    from vllm.model_executor.model_loader import weight_utils

    orig = weight_utils.initialize_single_dummy_weight

    @functools.wraps(orig)
    def initialize_single_dummy_weight(
        param: torch.Tensor,
        low: float = -1e-3,
        high: float = 1e-3,
        seed: int = 1234,
    ) -> None:
        if (
            param.device.type != "meta"
            and torch.is_floating_point(param)
            and getattr(param, "dummy_weight_value", None) is None
            and torch.finfo(param.data.dtype).bits < 16
        ):
            # Bringup / profiling only: avoid allocating a same-shaped FP16 twin.
            param.fill_(1e-3)
            return
        return orig(param, low=low, high=high, seed=seed)

    p.rebind_module_func(
        weight_utils, "initialize_single_dummy_weight", initialize_single_dummy_weight
    )

    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

    orig_load = DummyModelLoader.load_weights

    @functools.wraps(orig_load)
    def load_weights(self, model, model_config):
        from vllm_iluvatar.model_executor.layers.quantization.common.weight_utils import (
            mark_dummy_scale_values,
        )

        mark_dummy_scale_values(model)
        return orig_load(self, model, model_config)

    DummyModelLoader.load_weights = load_weights
