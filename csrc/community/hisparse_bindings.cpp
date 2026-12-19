// SPDX-License-Identifier: Apache-2.0
#include <torch/library.h>

#include "hisparse_kernels.h"

// The upstream HiSparse runtime resolves these ops through _C_cache_ops.
TORCH_LIBRARY_FRAGMENT(_C_cache_ops, m) {
    m.def(
            "hisparse_resolve_residency(Tensor host_cache, Tensor! hot_cache, "
            "Tensor hot_block_table, Tensor global_indices, Tensor! hot_indices, "
            "Tensor! device_global_indices, Tensor! lru_slots, "
            "Tensor? request_state_indices, int region_stride, int max_union_rows, "
            "Tensor(a!)? miss_mask=None, Tensor(b!)? stats=None, "
            "Tensor(c!)? attention_indices=None, int attention_block_stride=0, "
            "Tensor? request_ids=None, Tensor? source_block_table=None, "
            "int source_block_size=0, Tensor(d!)? resolved_global_indices=None, "
            "Tensor(e!)? valid_counts=None, "
            "Tensor(f!)? swap_host_physical_rows=None, "
            "Tensor(g!)? swap_device_physical_rows=None, "
            "Tensor(h!)? swap_counts=None, Tensor? resident_block_table=None, "
            "int resident_block_size=0, int resident_null_block=0) -> ()");
    m.def(
            "hisparse_invalidate_written_slots(Tensor! device_global_indices, "
            "Tensor request_state_indices, Tensor req_id_per_token, "
            "Tensor written_slots) -> ()");
    m.def(
            "hisparse_gather_plan(Tensor host_cache, Tensor! hot_cache, "
            "Tensor global_indices, Tensor hot_indices, Tensor miss_mask, "
            "Tensor? request_state_indices=None, "
            "Tensor(a!)? attention_indices=None, "
            "int attention_block_stride=0) -> ()");
    m.def(
            "hisparse_gather_compact(Tensor host_cache, Tensor! hot_cache, "
            "Tensor miss_global_indices, Tensor miss_hot_indices, "
            "Tensor miss_counts) -> ()");
}

namespace {
void register_hisparse_device_ops(torch::Library& m) {
    m.impl("hisparse_resolve_residency",
           &vllm_iluvatar::hisparse_resolve_residency);
    m.impl("hisparse_invalidate_written_slots",
           &vllm_iluvatar::hisparse_invalidate_written_slots);
    m.impl("hisparse_gather_plan", &vllm_iluvatar::hisparse_gather_plan);
    m.impl("hisparse_gather_compact", &vllm_iluvatar::hisparse_gather_compact);
}

}  // namespace

TORCH_LIBRARY_IMPL(_C_cache_ops, CUDA, m) {
    register_hisparse_device_ops(m);
}

// CoreX can expose GPU tensors through the Iluvatar PrivateUse1 backend.
TORCH_LIBRARY_IMPL(_C_cache_ops, PrivateUse1, m) {
    register_hisparse_device_ops(m);
}

TORCH_LIBRARY_IMPL(_C_cache_ops, Meta, m) {
    m.impl("hisparse_resolve_residency",
           [](at::Tensor const &, at::Tensor &, at::Tensor const &, at::Tensor const &,
              at::Tensor &, at::Tensor &, at::Tensor &,
              c10::optional<at::Tensor> const &, int64_t, int64_t,
              c10::optional<at::Tensor> const &, c10::optional<at::Tensor> const &,
              c10::optional<at::Tensor> const &, int64_t,
              c10::optional<at::Tensor> const &, c10::optional<at::Tensor> const &,
              int64_t, c10::optional<at::Tensor> const &,
              c10::optional<at::Tensor> const &, c10::optional<at::Tensor> const &,
              c10::optional<at::Tensor> const &, c10::optional<at::Tensor> const &,
              c10::optional<at::Tensor> const &, int64_t, int64_t) -> void {});
    m.impl("hisparse_invalidate_written_slots",
           [](at::Tensor &, at::Tensor const &, at::Tensor const &,
              at::Tensor const &) -> void {});
    m.impl("hisparse_gather_plan",
           [](at::Tensor const &, at::Tensor &, at::Tensor const &, at::Tensor const &,
              at::Tensor const &, c10::optional<at::Tensor> const &,
              c10::optional<at::Tensor> const &, int64_t) -> void {});
    m.impl("hisparse_gather_compact",
           [](at::Tensor const &, at::Tensor &, at::Tensor const &, at::Tensor const &,
              at::Tensor const &) -> void {});
}
