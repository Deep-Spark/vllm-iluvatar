# SPDX-License-Identifier: Apache-2.0
"""Dispatch registration checks for vllm_iluvatar._C operators."""

from __future__ import annotations

import pytest
import torch
import vllm_iluvatar._C  # noqa: F401

DEVICE_OPS = [
    "_C::rms_norm",
    "_C::rotary_embedding",
    "_C::static_scaled_fp8_quant",
    "_C::reshape_and_cache_fp8",
    "_C::apply_rotary_emb",
    "_C::fused_qk_rmsnorm_rope_gate",
    "_C::fused_qk_rmsnorm_gate",
    "_C::concat_and_cache_dsa_int8",
    "_C::reshape_and_cache_with_scale",
    "_C::reshape_and_cache_mix",
    "_C::minimax_qk_var",
    "_C::minimax_qk_rms_apply",
    "_C::weak_ref_tensor",
]

META_OPS = [
    "_C::apply_rotary_emb",
    "_C::fused_qk_rmsnorm_rope_gate",
    "_C::fused_qk_rmsnorm_gate",
    "_C::minimax_qk_var",
    "_C::minimax_qk_rms_apply",
]

CUDA_UTILS_OPS = [
    "_C_cuda_utils::get_device_attribute",
    "_C_cuda_utils::get_max_shared_memory_per_block_device_attribute",
]


@pytest.mark.parametrize("op_name", DEVICE_OPS)
def test_c_device_ops_registered_on_privateuse1(op_name: str) -> None:
    has_kernel = torch._C._dispatch_has_kernel_for_dispatch_key
    assert has_kernel(op_name, "PrivateUse1")


def test_c_cpu_meta_and_cuda_utils_dispatch_keys() -> None:
    has_kernel = torch._C._dispatch_has_kernel_for_dispatch_key
    assert has_kernel("_C::get_cuda_view_from_cpu_tensor", "CPU")
    assert not has_kernel("_C::get_cuda_view_from_cpu_tensor", "PrivateUse1")
    assert not has_kernel("_C::get_cuda_view_from_cpu_tensor", "CUDA")

    for op_name in META_OPS:
        assert has_kernel(op_name, "Meta")

    for op_name in CUDA_UTILS_OPS:
        assert has_kernel(op_name, "CompositeExplicitAutograd")
