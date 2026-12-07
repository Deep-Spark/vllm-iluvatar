// SPDX-License-Identifier: Apache-2.0
// Host-side cudaDeviceGetAttribute wrappers for torch.ops._C_cuda_utils.
// Ported from vLLM csrc/libtorch_stable/cuda_utils_kernels.cu.
#include "community/cuda_utils.h"

namespace vllm_iluvatar {

int64_t get_device_attribute(int64_t attribute, int64_t device_id) {
  // Same first-call cache as upstream (attribute/device from the first invoke).
  static int value = [=]() {
    int device = static_cast<int>(device_id);
    if (device < 0) {
      VLLM_ILUVATAR_CUDA_CHECK(cudaGetDevice(&device));
    }
    int attr_value = 0;
    VLLM_ILUVATAR_CUDA_CHECK(cudaDeviceGetAttribute(
        &attr_value, static_cast<cudaDeviceAttr>(attribute), device));
    return attr_value;
  }();

  return value;
}

int64_t get_max_shared_memory_per_block_device_attribute(int64_t device_id) {
  // https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html
  // cudaDevAttrMaxSharedMemoryPerBlockOptin = 97
  constexpr int64_t attribute =
      static_cast<int64_t>(cudaDevAttrMaxSharedMemoryPerBlockOptin);
  return get_device_attribute(attribute, device_id);
}

}  // namespace vllm_iluvatar
