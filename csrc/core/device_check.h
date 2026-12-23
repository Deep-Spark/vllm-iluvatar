// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/all.h>

namespace vllm_iluvatar {

// Accept both legacy CUDA tensors and CoreX 5.1.0+ PrivateUse1 device tensors,
// even when compiled against stock PyTorch without __ILUVATAR__ C++ patches.
inline bool is_cuda_or_privateuseone(const torch::Tensor& tensor) {
  return tensor.is_cuda() || tensor.is_privateuseone();
}

}  // namespace vllm_iluvatar
