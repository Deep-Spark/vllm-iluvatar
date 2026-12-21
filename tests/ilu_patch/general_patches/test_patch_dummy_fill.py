# SPDX-License-Identifier: Apache-2.0
"""Dummy FP8 fill avoids the community FP16 twin and stays nonzero."""

import torch
from vllm.model_executor.model_loader import weight_utils as community_weight_utils

from vllm_iluvatar.ilu_patch.general_patches import patch_dummy_fill


def test_dummy_fill_writes_nonzero_fp8_without_fp16_twin():
    from vllm.model_executor.model_loader import dummy_loader
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

    orig = community_weight_utils.initialize_single_dummy_weight
    orig_loader_ref = dummy_loader.initialize_single_dummy_weight
    orig_load = DummyModelLoader.load_weights
    try:
        patch_dummy_fill._apply()
        param = torch.empty(4, 4, dtype=torch.float8_e4m3fn)
        community_weight_utils.initialize_single_dummy_weight(param)
        filled = param.float()
        assert torch.isfinite(filled).all()
        assert torch.count_nonzero(filled) == filled.numel()
        assert float(filled.abs().max()) < 0.01
        assert dummy_loader.initialize_single_dummy_weight is (
            community_weight_utils.initialize_single_dummy_weight
        )
    finally:
        community_weight_utils.initialize_single_dummy_weight = orig
        dummy_loader.initialize_single_dummy_weight = orig_loader_ref
        DummyModelLoader.load_weights = orig_load
