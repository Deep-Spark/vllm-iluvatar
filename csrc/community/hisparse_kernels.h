// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <c10/util/Optional.h>
#include <cstdint>

namespace vllm_iluvatar {

// HiSparse host↔hot residency / gather ops (ported from vLLM hisparse_kernels.cu).
void hisparse_resolve_residency(
        at::Tensor const &host_cache, at::Tensor &hot_cache,
        at::Tensor const &hot_block_table, at::Tensor const &global_indices,
        at::Tensor &hot_indices, at::Tensor &device_global_indices,
        at::Tensor &lru_slots,
        c10::optional<at::Tensor> const &request_state_indices,
        int64_t region_stride, int64_t max_union_rows,
        c10::optional<at::Tensor> const &miss_mask,
        c10::optional<at::Tensor> const &stats,
        c10::optional<at::Tensor> const &attention_indices,
        int64_t attention_block_stride,
        c10::optional<at::Tensor> const &request_ids,
        c10::optional<at::Tensor> const &source_block_table,
        int64_t source_block_size,
        c10::optional<at::Tensor> const &resolved_global_indices,
        c10::optional<at::Tensor> const &valid_counts,
        c10::optional<at::Tensor> const &swap_host_physical_rows,
        c10::optional<at::Tensor> const &swap_device_physical_rows,
        c10::optional<at::Tensor> const &swap_counts,
        c10::optional<at::Tensor> const &resident_block_table,
        int64_t resident_block_size, int64_t resident_null_block);

void hisparse_invalidate_written_slots(
        at::Tensor &device_global_indices,
        at::Tensor const &request_state_indices,
        at::Tensor const &req_id_per_token,
        at::Tensor const &written_slots);

void hisparse_gather_plan(
        at::Tensor const &host_cache, at::Tensor &hot_cache,
        at::Tensor const &global_indices, at::Tensor const &hot_indices,
        at::Tensor const &miss_mask,
        c10::optional<at::Tensor> const &request_state_indices,
        c10::optional<at::Tensor> const &attention_indices,
        int64_t attention_block_stride);

void hisparse_gather_compact(at::Tensor const &host_cache,
                             at::Tensor &hot_cache,
                             at::Tensor const &miss_global_indices,
                             at::Tensor const &miss_hot_indices,
                             at::Tensor const &miss_counts);

}// namespace vllm_iluvatar
