// SPDX-License-Identifier: Apache-2.0
// Device-attribute helpers for torch.ops._C_cuda_utils.
// Mirrors vLLM upstream csrc/cuda_utils.h (query ops only; no ceil_div helpers).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime_api.h>

#define VLLM_ILUVATAR_CUDA_CHECK(cmd)                                     \
  do {                                                                    \
    cudaError_t e = (cmd);                                                \
    if (e != cudaSuccess) {                                               \
      printf("Failed: Cuda error %s:%d '%s'\n", __FILE__, __LINE__,       \
             cudaGetErrorString(e));                                      \
      exit(EXIT_FAILURE);                                                 \
    }                                                                     \
  } while (0)

namespace vllm_iluvatar {

int64_t get_device_attribute(int64_t attribute, int64_t device_id);

int64_t get_max_shared_memory_per_block_device_attribute(int64_t device_id);

}  // namespace vllm_iluvatar
