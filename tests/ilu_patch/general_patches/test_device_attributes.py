# SPDX-License-Identifier: Apache-2.0
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_device_attributes_are_independent():
    import vllm_iluvatar._C  # noqa: F401

    ops = torch.ops._C_cuda_utils
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    # cudaDevAttrMaxThreadsPerBlock and cudaDevAttrMultiProcessorCount.
    assert ops.get_device_attribute(1, device) == props.max_threads_per_block
    assert ops.get_device_attribute(16, -1) == props.multi_processor_count
    assert ops.get_max_shared_memory_per_block_device_attribute(
        device
    ) == ops.get_device_attribute(97, device)
    assert ops.get_device_attribute(1, -1) == props.max_threads_per_block
