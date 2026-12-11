// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// HiSparse decode hot-buffer kernels for sparse MLA (GLM-5 / DeepSeek-V3.2).
//
// The swap-in algorithm is a port of SGLang's hisparse
// load_cache_to_device_buffer kernel (sgl jit_kernel/csrc/hisparse.cuh),
// adapted to vLLM addressing:
//  - tokens are keyed by their global KV slot id (block_table-converted
//    indexer output) instead of in-request positions, so no per-request
//    host-location table is needed: host pool row i is global slot i.
//  - each batch row owns a fixed region of `region_stride` hot rows;
//    slots [0, hot_size) are LRU-managed, slot `hot_size` holds the row's
//    newest token (written directly by the KV-cache update).
//
// The kernels only move bytes; they are dtype agnostic.

#include "hisparse_kernels.h"

#include <algorithm>
#include <cstdint>
#include <optional>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

constexpr int kWarpSize = 32;

__device__ __forceinline__ unsigned ballot32(bool predicate) {
#if defined(__IVCORE_ARCH__) && (__IVCORE_ARCH__ == 11 || __IVCORE_ARCH__ == 30)
    // Each logical 32-lane group needs its own half of the 64-lane vote.
    const unsigned long long lanes = __ivcorex_vote_ballot(predicate);
    return static_cast<unsigned>(lanes >> (threadIdx.x & 32));
#else
    return __ballot_sync(0xffffffff, predicate);
#endif
}

// Empty key in the shared open-addressing table of host rows.
constexpr int32_t kHashEmpty = -1;
constexpr int kResidencyCounters = 5;
// Target open-addressing load ≤ 1/kHashLoadInverse when smem allows.
constexpr int kHashLoadInverse = 4;

bool is_pinned_cpu_tensor(const at::Tensor &tensor) {
    if (tensor.is_pinned()) {
        return true;
    }
    cudaPointerAttributes attributes{};
    const auto status =
            cudaPointerGetAttributes(&attributes, tensor.data_ptr());
    if (status != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return attributes.type == cudaMemoryTypeHost;
}

__device__ __forceinline__ int32_t hash_slot(int32_t key, int size) {
    // Knuth multiplicative hash. Power-of-two tables use a mask; other sizes
    // scale with multiply-high so the host may still fall back to union+1.
    // Portable substitute for __umulhi (CoreX llc rejects that libcall).
    const uint32_t mixed = static_cast<uint32_t>(key) * 2654435761u;
    if ((size & (size - 1)) == 0) {
        return static_cast<int32_t>(mixed & static_cast<uint32_t>(size - 1));
    }
    const uint64_t product =
            static_cast<uint64_t>(mixed) * static_cast<uint32_t>(size);
    return static_cast<int32_t>(product >> 32);
}

__device__ __forceinline__ int next_slot(int h, int size) {
    if ((size & (size - 1)) == 0) {
        return (h + 1) & (size - 1);
    }
    return h + 1 == size ? 0 : h + 1;
}

// Shared-memory bytes for one residency block (mirrors the kernel layout).
inline size_t residency_smem_bytes(int hot_size, int hash_size) {
    const int num_buffer_chunks = (hot_size + kWarpSize - 1) / kWarpSize;
    return sizeof(int32_t) * (2 * hash_size + 2 * (num_buffer_chunks + 1) +
                              kResidencyCounters + num_buffer_chunks) +
           sizeof(int16_t) * static_cast<size_t>(hot_size);
}

inline int next_pow2_int(int x) {
    int p = 1;
    while (p < x) {
        p <<= 1;
    }
    return p;
}

// Largest open-addressing table that fits in per-block smem. Prefer 4× then
// 2× power-of-two (load ≤ 1/4 or 1/2); fall back to union+1 when MTP/hot
// push the working set against the device smem cap (ivcore11: 128 KiB).
inline int choose_residency_hash_size(int max_union_rows, int hot_size,
                                      int max_smem_bytes) {
    int candidates[4];
    int n = 0;
    auto push = [&](int h) {
        if (h <= max_union_rows) {
            return;
        }
        for (int i = 0; i < n; ++i) {
            if (candidates[i] == h) {
                return;
            }
        }
        candidates[n++] = h;
    };
    push(next_pow2_int(kHashLoadInverse * max_union_rows));
    push(next_pow2_int(2 * max_union_rows));
    push(next_pow2_int(max_union_rows));
    push(max_union_rows + 1);
    for (int i = 0; i < n; ++i) {
        if (residency_smem_bytes(hot_size, candidates[i]) <=
            static_cast<size_t>(max_smem_bytes)) {
            return candidates[i];
        }
    }
    return max_union_rows + 1;
}

// Copy one row of `row_bytes` bytes with a single warp. MLA rows take the
// 16-byte vectorized path; packed indexer rows use the scalar tail-safe path.
//
// CoreX only overloads __ldcg/__stcg for half/bf16; for byte/int/uint4 paths
// use plain loads/stores (same correctness, loses NVIDIA L2-bypass hint).
__device__ __forceinline__ void copy_row_warp(int lane_id, const char *src,
                                              char *dst, int64_t row_bytes) {
    const auto alignment = reinterpret_cast<uintptr_t>(src) |
                           reinterpret_cast<uintptr_t>(dst) |
                           static_cast<uintptr_t>(row_bytes);
    if ((alignment & 15) == 0) {
        const int64_t num_vec = row_bytes / 16;
        const uint4 *src4 = reinterpret_cast<const uint4 *>(src);
        uint4 *dst4 = reinterpret_cast<uint4 *>(dst);
        for (int64_t j = lane_id; j < num_vec; j += kWarpSize) {
            dst4[j] = src4[j];
        }
        return;
    }

    if ((alignment & 3) == 0) {
        const int64_t num_words = row_bytes / 4;
        const unsigned int *src_words = reinterpret_cast<const unsigned int *>(src);
        unsigned int *dst_words = reinterpret_cast<unsigned int *>(dst);
        for (int64_t j = lane_id; j < num_words; j += kWarpSize) {
            dst_words[j] = src_words[j];
        }
        return;
    }

    for (int64_t j = lane_id; j < row_bytes; j += kWarpSize) {
        dst[j] = src[j];
    }
}

// Zero one row with a single warp (16B vectorized), same addressing contract
// as copy_row_warp. Avoids NVIDIA-only PTX `st.global.cg.v2.b64`.
__device__ __forceinline__ void zero_row_warp(int lane_id, char *dst,
                                              int64_t row_bytes) {
    const auto alignment =
            reinterpret_cast<uintptr_t>(dst) | static_cast<uintptr_t>(row_bytes);
    if ((alignment & 15) == 0) {
        const int64_t num_vec = row_bytes / 16;
        uint4 *dst4 = reinterpret_cast<uint4 *>(dst);
        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        for (int64_t j = lane_id; j < num_vec; j += kWarpSize) {
            dst4[j] = zero4;
        }
        return;
    }

    if ((alignment & 3) == 0) {
        const int64_t num_words = row_bytes / 4;
        unsigned int *dst_words = reinterpret_cast<unsigned int *>(dst);
        for (int64_t j = lane_id; j < num_words; j += kWarpSize) {
            dst_words[j] = 0u;
        }
        return;
    }

    for (int64_t j = lane_id; j < row_bytes; j += kWarpSize) {
        dst[j] = static_cast<char>(0);
    }
}

__device__ __forceinline__ char *cache_row_ptr(char *cache, int64_t row,
                                               int32_t block_size,
                                               int64_t block_stride,
                                               int64_t row_bytes) {
    return cache + (row / block_size) * block_stride +
           (row % block_size) * row_bytes;
}

__device__ __forceinline__ void zero_cache_row_warp(int lane_id, char *cache,
                                                    int64_t row,
                                                    int32_t block_size,
                                                    int64_t block_stride,
                                                    int64_t row_bytes) {
    zero_row_warp(lane_id,
                  cache_row_ptr(cache, row, block_size, block_stride, row_bytes),
                  row_bytes);
}

// In-place inclusive scan over s_data[offset, count) performed by warp 0,
// carrying `accumulator` across calls. Returns the running total.
__device__ __forceinline__ int warp_inclusive_scan(int32_t *s_data, int lane_id,
                                                   int offset, int count,
                                                   int accumulator) {
    int idx = lane_id + offset;
    int val = (idx < count) ? s_data[idx] : 0;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
        int n = __shfl_up_sync(0xffffffff, val, i);
        if (lane_id >= i) val += n;
    }
    val += accumulator;
    if (idx < count) {
        s_data[idx] = val;
    }
    return __shfl_sync(0xffffffff, val, 31);
}

__device__ __forceinline__ int64_t
get_physical_hot_row(const int32_t *hot_block_table, int32_t row,
                     int64_t table_stride, int32_t block_size, int32_t slot) {
    const int32_t block =
            hot_block_table[static_cast<int64_t>(row) * table_stride +
                            slot / block_size];
    return static_cast<int64_t>(block) * block_size + slot % block_size;
}

__device__ __forceinline__ void store_hot_index(
        int32_t *hot_indices, int32_t *attention_indices, int32_t index,
        int32_t physical_row, int32_t hot_block_size,
        int64_t attention_block_stride) {
    hot_indices[index] = physical_row;
    if (attention_indices != nullptr) {
        attention_indices[index] =
                physical_row < 0
                        ? -1
                        : (physical_row / hot_block_size) * attention_block_stride +
                                  physical_row % hot_block_size;
    }
}

// A union entry's value holds its first (row, top-k) position until phase 2
// or 3 resolves it to a hot slot tagged with how it was resolved.
constexpr int32_t kEntryHit = 1 << 30;
constexpr int32_t kEntryMiss = 1 << 29;
constexpr int32_t kEntryInvalid = 1 << 28;
constexpr int32_t kEntrySlotMask = 0xFFFF;

// Translate a request-relative top-k position to its resident GPU row (-1 when
// the page is not resident) and returns its host row (-1 when not host-backed).
__device__ __forceinline__ int32_t translate_topk_entry(
        const int32_t token_index, const int32_t request_row,
        const int32_t *__restrict__ source_block_table,
        const int32_t *__restrict__ resident_block_table, const int64_t host_rows,
        const int64_t source_bt_stride, const int32_t source_num_reqs,
        const int32_t source_num_blocks, const int32_t source_block_size,
        const int64_t resident_bt_stride, const int32_t resident_num_reqs,
        const int32_t resident_num_blocks, const int32_t resident_block_size,
        const int32_t resident_null_block, int32_t &resident_row) {
    int32_t g = token_index;
    resident_row = -1;
    if (source_block_table != nullptr) {
        const int32_t source_block =
                token_index >= 0 ? token_index / source_block_size : -1;
        if (request_row >= 0 && request_row < source_num_reqs &&
            source_block >= 0 && source_block < source_num_blocks) {
            const int32_t physical_block =
                    source_block_table[static_cast<int64_t>(request_row) *
                                               source_bt_stride +
                                       source_block];
            g = physical_block > 0 ? physical_block * source_block_size +
                                             token_index % source_block_size
                                   : -1;
        } else {
            g = -1;
        }
        if (resident_block_table != nullptr) {
            const int32_t resident_block =
                    token_index >= 0 ? token_index / resident_block_size : -1;
            if (request_row >= 0 && request_row < resident_num_reqs &&
                resident_block >= 0 && resident_block < resident_num_blocks) {
                const int32_t physical_block =
                        resident_block_table[static_cast<int64_t>(request_row) *
                                                     resident_bt_stride +
                                             resident_block];
                if (physical_block != resident_null_block && physical_block >= 0) {
                    resident_row = physical_block * resident_block_size +
                                   token_index % resident_block_size;
                }
            }
        }
    }
    return g >= host_rows ? -1 : g;
}

// Write the hot index of one reference to a resolved union entry and tally it.
__device__ __forceinline__ void write_entry_index(
        const int32_t entry, const int row, const int i, const int32_t top_k,
        int32_t *__restrict__ hot_indices, int32_t *__restrict__ attention_indices,
        const int64_t attention_row_stride, int32_t *__restrict__ miss_mask,
        const int32_t *__restrict__ hot_block_table, const int request_row,
        const int64_t hot_table_stride, const int32_t hot_block_size,
        const int64_t attention_block_stride, const bool first_reference, int &hits,
        int &misses) {
    int32_t *row_out = hot_indices + static_cast<int64_t>(row) * top_k;
    int32_t *row_attention =
            attention_indices != nullptr
                    ? attention_indices + static_cast<int64_t>(row) * attention_row_stride
                    : nullptr;
    if (entry & kEntryInvalid) {
        store_hot_index(row_out, row_attention, i, -1, hot_block_size,
                        attention_block_stride);
        return;
    }
    store_hot_index(row_out, row_attention, i,
                    static_cast<int32_t>(get_physical_hot_row(
                            hot_block_table, request_row, hot_table_stride,
                            hot_block_size, entry & kEntrySlotMask)),
                    hot_block_size, attention_block_stride);
    // Only an entry's first reference loads it; later references reuse the
    // slot like a hit.
    if ((entry & kEntryMiss) && first_reference) {
        if (miss_mask != nullptr) {
            miss_mask[static_cast<int64_t>(row) * top_k + i] = 1;
        }
        ++misses;
    } else {
        ++hits;
    }
}

// One block per request, launched per batch row. A request's rows (several
// with speculative decoding) are contiguous and share its hot-buffer state, so
// the block of its first row resolves the union of their host misses once and
// maps every row onto it; the other blocks exit. The union is bounded by the
// caller's max_union_rows (every decode query's top-k), which
// device_buffer_size covers; a larger union traps. Misses take eviction slots
// in (row, top-k) order of first reference, so the plan is deterministic.
//
// Shared memory layout (int32 region followed by int16 region):
//   s_hash_keys[hash_size]   open addressing: union of the rows' host ids
//   s_hash_vals[hash_size]   first position, then slot | kEntry* tag
//   s_chunk_off[nbc + 1]     prefix sums for hit, then miss, compaction
//   s_evict_off[nbc + 1]     prefix sums for evictable compaction
//   s_counters[5]            distinct hits, union size, per-row valid count,
//                            misses, per-entry hits
//   s_done[nbc]              positions phase 3 resolved, one word per chunk
//   s_lru_out[hot_size]      int16, compacted slots: [hits fwd | evict bwd]
// Valid global ids must be unique within each row.
__global__ __launch_bounds__(1024) void hisparse_resolve_residency_kernel(
        const int32_t *__restrict__ hot_block_table,   // [max_rows, hot_blocks]
        const int32_t *__restrict__ global_indices,    // global or request-relative
        const int32_t *__restrict__ request_ids,       // [num_rows] or nullptr
        const int32_t *__restrict__ source_block_table,// [num_reqs, max_blocks]
        const int32_t *__restrict__ resident_block_table,
        int32_t *__restrict__ resolved_global_indices,    // [num_rows, top_k]
        int32_t *__restrict__ valid_counts,               // [num_rows] or nullptr
        int32_t *__restrict__ swap_host_physical_rows,    // [num_rows, top_k]
        int32_t *__restrict__ swap_device_physical_rows,  // [num_rows, top_k]
        int32_t *__restrict__ swap_counts,                // [num_rows]
        int32_t *__restrict__ hot_indices,                // [num_rows, top_k]
        int32_t *__restrict__ attention_indices,          // [num_rows, top_k]
        int32_t *__restrict__ miss_mask,                  // [num_rows, top_k] or nullptr
        int32_t *__restrict__ device_global_indices,      // [max_rows, region_stride]
        int16_t *__restrict__ lru_slots,                  // [max_rows, hot_size]
        unsigned long long *__restrict__ stats,           // [2] hits,misses or nullptr
        const int32_t *__restrict__ request_state_indices,// [num_requests] or
                                                          // nullptr
        const int32_t request_state_count, const int64_t host_rows,
        const int64_t hot_table_stride, const int32_t hot_block_size,
        const int32_t top_k, const int32_t hot_size, const int32_t hash_size,
        const int32_t max_union_rows, const int64_t region_stride,
        const int64_t attention_block_stride,
        const int64_t source_bt_stride, const int32_t source_num_reqs,
        const int32_t source_num_blocks, const int32_t source_block_size,
        const int64_t resident_bt_stride, const int32_t resident_num_reqs,
        const int32_t resident_num_blocks, const int32_t resident_block_size,
        const int32_t resident_null_block, const int64_t input_row_stride,
        const int64_t attention_row_stride, const int64_t valid_count_stride) {
    const int NUM_WARPS = blockDim.x / kWarpSize;
    const int num_buffer_chunks = (hot_size + kWarpSize - 1) / kWarpSize;

    // The first row of each contiguous run of a request's rows leads it. FULL
    // CUDA-graph padding rows map to request 0 after the real rows, forming a
    // second run, but carry no valid top-k: that run returns before phase 2
    // touches the request's shared state.
    const int first_row = blockIdx.x;
    const int request_row =
            request_ids != nullptr ? request_ids[first_row] : first_row;
    if (request_ids != nullptr && first_row > 0 &&
        request_ids[first_row - 1] == request_row) {
        return;
    }
    int end_row = first_row + 1;
    if (request_ids != nullptr) {
        while (end_row < static_cast<int>(gridDim.x) &&
               request_ids[end_row] == request_row) {
            ++end_row;
        }
    }
    const int state_row =
            request_state_indices != nullptr && request_row >= 0 &&
                            request_row < request_state_count
                    ? request_state_indices[request_row]
                    : (request_state_indices == nullptr ? request_row : -1);
    // V2 publishes -1 for CUDA-graph padding rows.
    if (state_row < 0) {
        for (int row = first_row; row < end_row; ++row) {
            for (int i = threadIdx.x; i < top_k; i += blockDim.x) {
                const int64_t index = static_cast<int64_t>(row) * top_k + i;
                hot_indices[index] = -1;
                if (attention_indices != nullptr) {
                    attention_indices[static_cast<int64_t>(row) * attention_row_stride +
                                      i] = -1;
                }
                if (resolved_global_indices != nullptr) {
                    resolved_global_indices[index] = -1;
                }
            }
            if (valid_counts != nullptr && threadIdx.x == 0) {
                valid_counts[static_cast<int64_t>(row) * valid_count_stride] = 0;
            }
            if (swap_counts != nullptr && threadIdx.x == 0) {
                swap_counts[row] = 0;
            }
        }
        return;
    }
    const int tid = threadIdx.x;
    const int warp_id = tid / kWarpSize;
    const int lane_id = tid % kWarpSize;
    const unsigned int lanes_before = ((unsigned int) 1 << lane_id) - 1;

    int32_t *row_dgi =
            device_global_indices + static_cast<int64_t>(state_row) * region_stride;
    int16_t *row_lru = lru_slots + static_cast<int64_t>(state_row) * hot_size;

    // Prefer load ≤ 1/kHashLoadInverse; hash_size is the host-chosen allocation
    // (4×/2× power-of-two when smem allows, else union+1). Always keep at least
    // one empty slot so linear probing terminates.
    const int table_size =
            min(hash_size, kHashLoadInverse * (end_row - first_row) * top_k);

    extern __shared__ char smem_raw[];
    int32_t *s_hash_keys = reinterpret_cast<int32_t *>(smem_raw);
    int32_t *s_hash_vals = s_hash_keys + hash_size;
    int32_t *s_chunk_off = s_hash_vals + hash_size;
    int32_t *s_evict_off = s_chunk_off + (num_buffer_chunks + 1);
    int32_t *s_counters = s_evict_off + (num_buffer_chunks + 1);
    unsigned int *s_done =
            reinterpret_cast<unsigned int *>(s_counters + kResidencyCounters);
    int16_t *s_lru_out = reinterpret_cast<int16_t *>(s_done + num_buffer_chunks);

    for (int i = tid; i < table_size; i += blockDim.x) {
        s_hash_keys[i] = kHashEmpty;
        s_hash_vals[i] = INT32_MAX;
    }
    for (int i = tid; i < num_buffer_chunks + 1; i += blockDim.x) {
        s_chunk_off[i] = 0;
        s_evict_off[i] = 0;
    }
    if (tid < kResidencyCounters) {
        s_counters[tid] = 0;
    }
    __syncthreads();

    // Phase 1: translate every row's request-relative positions, resolve
    // resident rows directly, and collect the union of host rows.
    for (int row = first_row; row < end_row; ++row) {
        const int32_t *row_topk =
                global_indices + static_cast<int64_t>(row) * input_row_stride;
        int32_t *row_out = hot_indices + static_cast<int64_t>(row) * top_k;
        int32_t *row_attention =
                attention_indices != nullptr
                        ? attention_indices +
                                  static_cast<int64_t>(row) * attention_row_stride
                        : nullptr;
        int32_t *row_miss = miss_mask != nullptr
                                    ? miss_mask + static_cast<int64_t>(row) * top_k
                                    : nullptr;
        for (int i = tid; i < top_k; i += blockDim.x) {
            int32_t resident_row;
            const int32_t g = translate_topk_entry(
                    row_topk[i], request_row, source_block_table, resident_block_table,
                    host_rows, source_bt_stride, source_num_reqs, source_num_blocks,
                    source_block_size, resident_bt_stride, resident_num_reqs,
                    resident_num_blocks, resident_block_size, resident_null_block,
                    resident_row);
            if (resolved_global_indices != nullptr) {
                resolved_global_indices[static_cast<int64_t>(row) * top_k + i] = g;
            }
            if (resident_row >= 0 || g >= 0) atomicAdd(&s_counters[2], 1);
            if (row_miss != nullptr) row_miss[i] = 0;
            if (resident_row >= 0) {
                store_hot_index(row_out, row_attention, i, resident_row, hot_block_size,
                                attention_block_stride);
            } else if (g < 0) {
                store_hot_index(row_out, row_attention, i, -1, hot_block_size,
                                attention_block_stride);
            } else {
                int h = hash_slot(g, table_size);
                bool inserted = false;
                for (int probe = 0; probe < table_size; ++probe) {
                    const int32_t old = atomicCAS(&s_hash_keys[h], kHashEmpty, g);
                    if (old == kHashEmpty) {
                        atomicAdd(&s_counters[1], 1);
                        inserted = true;
                        break;
                    }
                    if (old == g) {
                        inserted = true;
                        break;
                    }
                    h = next_slot(h, table_size);
                }
                if (inserted) {
                    atomicMin(&s_hash_vals[h], (row - first_row) * top_k + i);
                } else {
                    // A full table: push the union count past max_union_rows so the
                    // check below traps (hash_size may be larger than the union cap).
                    atomicAdd(&s_counters[1], max_union_rows + 1);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            if (valid_counts != nullptr) {
                valid_counts[static_cast<int64_t>(row) * valid_count_stride] =
                        s_counters[2];
            }
            s_counters[2] = 0;
        }
        __syncthreads();
    }
    // Eviction planning assumes the union stays within max_union_rows; a larger
    // set is a caller contract violation even when the hash table still has room.
    if (s_counters[1] > max_union_rows) {
        if (tid == 0) {
            printf(
                    "HiSparse residency: request %d resolves %d host rows, above the "
                    "configured bound of %d\n",
                    request_row, s_counters[1], max_union_rows);
        }
        __trap();
    }
    // Fully resident rows need only request-relative page translation. Avoid
    // scanning or rewriting the hot LRU when no selected row can consult it.
    if (s_counters[1] == 0) {
        for (int row = first_row + tid; row < end_row; row += blockDim.x) {
            if (swap_counts != nullptr) swap_counts[row] = 0;
        }
        return;
    }

    // Phase 2: walk hot slots in LRU order, classify hit / evictable, and
    // compact them (hits forward, evictables backward) into s_lru_out. A hit
    // records its slot on the union entry.
    const int iters_buffer = (num_buffer_chunks + NUM_WARPS - 1) / NUM_WARPS;
    int total_hit_count = 0;
    int total_evict_count = 0;
    for (int iter = 0; iter < iters_buffer; iter++) {
        const int chunk_idx = warp_id + iter * NUM_WARPS;
        const bool has_valid_chunk = chunk_idx < num_buffer_chunks;

        const int pos = chunk_idx * kWarpSize + lane_id;
        const bool has_valid_pos = has_valid_chunk && (pos < hot_size);
        const int16_t slot = has_valid_pos ? row_lru[pos] : int16_t(-1);
        // Corruption tripwire: lru/dgi are long-lived device state; if some
        // external writer (e.g. stray RDMA into reused VRAM) corrupts a slot
        // out of [0, region_stride), treat it as no-hit so it degrades to a
        // re-miss instead of an unbounded dgi read (phase 3 bounds the write
        // side).
        const int32_t cached_g =
                (slot >= 0 && slot < region_stride) ? row_dgi[slot] : -1;

        bool is_hit = false;
        if (cached_g >= 0) {
            int h = hash_slot(cached_g, table_size);
            while (true) {
                const int32_t k = s_hash_keys[h];
                if (k == cached_g) {
                    s_hash_vals[h] = kEntryHit | slot;
                    is_hit = true;
                    break;
                }
                if (k == kHashEmpty) break;
                h = next_slot(h, table_size);
            }
        }
        const bool is_evictable = has_valid_pos && !is_hit;

        int local_hit_off = 0;
        int local_evict_off = 0;
        if (has_valid_chunk) {
            const unsigned int hit_mask = ballot32(is_hit);
            const unsigned int evict_mask = ballot32(is_evictable);
            local_hit_off = __popc(hit_mask & lanes_before);
            local_evict_off = __popc(evict_mask & lanes_before);
            if (lane_id == 0) {
                s_chunk_off[chunk_idx + 1] = __popc(hit_mask);
                s_evict_off[chunk_idx + 1] = __popc(evict_mask);
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            total_hit_count =
                    warp_inclusive_scan(s_chunk_off, lane_id, chunk_idx + 1,
                                        num_buffer_chunks + 1, total_hit_count);
            total_evict_count =
                    warp_inclusive_scan(s_evict_off, lane_id, chunk_idx + 1,
                                        num_buffer_chunks + 1, total_evict_count);
            if (tid == 0) {
                s_counters[0] = total_hit_count;
            }
        }
        __syncthreads();

        if (is_hit) {
            const int off = s_chunk_off[chunk_idx] + local_hit_off;
            s_lru_out[off] = slot;
        }
        if (is_evictable) {
            const int off = s_evict_off[chunk_idx] + local_evict_off;
            s_lru_out[hot_size - 1 - off] = slot;
        }
    }
    __syncthreads();

    for (int i = tid; i < num_buffer_chunks + 1; i += blockDim.x) {
        s_chunk_off[i] = 0;
    }
    __syncthreads();

    // Phase 3: walk the rows' positions in (row, top-k) order; the first
    // reference to a union entry no slot holds is a miss. Assign misses
    // eviction slots (oldest first) and record the new ownership in
    // device_global_indices. Swaps fill the rows' swap segments in order; the
    // union never exceeds their combined capacity, and position chunks never
    // exceed buffer chunks because hot_size covers every row's top-k.
    const int num_positions = (end_row - first_row) * top_k;
    const int num_position_chunks = (num_positions + kWarpSize - 1) / kWarpSize;
    const int iters_position = (num_position_chunks + NUM_WARPS - 1) / NUM_WARPS;
    int miss_running_total = 0;
    int entry_hits = 0;
    int entry_misses = 0;
    for (int iter = 0; iter < iters_position; iter++) {
        const int chunk_idx = warp_id + iter * NUM_WARPS;
        const bool has_valid_chunk = chunk_idx < num_position_chunks;

        const int position = chunk_idx * kWarpSize + lane_id;
        int32_t g = -1;
        int h = -1;
        int32_t entry = 0;
        bool is_miss = false;
        if (has_valid_chunk && position < num_positions) {
            const int row = first_row + position / top_k;
            int32_t resident_row;
            g = translate_topk_entry(
                    global_indices[static_cast<int64_t>(row) * input_row_stride +
                                   position % top_k],
                    request_row, source_block_table, resident_block_table, host_rows,
                    source_bt_stride, source_num_reqs, source_num_blocks,
                    source_block_size, resident_bt_stride, resident_num_reqs,
                    resident_num_blocks, resident_block_size, resident_null_block,
                    resident_row);
            if (resident_row < 0 && g >= 0) {
                h = hash_slot(g, table_size);
                while (s_hash_keys[h] != g) {
                    h = next_slot(h, table_size);
                }
                entry = s_hash_vals[h];
                is_miss = entry == position;
            }
        }

        int local_miss_off = 0;
        if (has_valid_chunk) {
            const unsigned int miss_mask_bits = ballot32(is_miss);
            local_miss_off = __popc(miss_mask_bits & lanes_before);
            if (lane_id == 0) {
                s_chunk_off[chunk_idx + 1] = __popc(miss_mask_bits);
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            miss_running_total =
                    warp_inclusive_scan(s_chunk_off, lane_id, chunk_idx + 1,
                                        num_position_chunks + 1, miss_running_total);
            if (tid == 0) {
                s_counters[3] = miss_running_total;
            }
        }
        __syncthreads();

        if (is_miss) {
            const int m = s_chunk_off[chunk_idx] + local_miss_off;
            const int16_t evict_slot = s_lru_out[hot_size - 1 - m];
            const int64_t compact_index = static_cast<int64_t>(first_row) * top_k + m;
            if (evict_slot < 0 || evict_slot >= region_stride) {
                // Corruption tripwire: an out-of-range slot (corrupted lru state,
                // see phase 2) must not become a hot-cache/dgi write. Resolve the
                // entry as invalid (-1, masked by attention); it re-misses on a later
                // step, and its copy is skipped.
                s_hash_vals[h] = kEntryInvalid;
                if (swap_host_physical_rows != nullptr) {
                    swap_host_physical_rows[compact_index] = g;
                    swap_device_physical_rows[compact_index] = -1;
                }
            } else {
                s_hash_vals[h] = kEntryMiss | evict_slot;
                if (swap_host_physical_rows != nullptr) {
                    swap_host_physical_rows[compact_index] = g;
                    swap_device_physical_rows[compact_index] =
                            static_cast<int32_t>(get_physical_hot_row(
                                    hot_block_table, request_row, hot_table_stride,
                                    hot_block_size, evict_slot));
                }
                row_dgi[evict_slot] = g;
            }
            entry = s_hash_vals[h];
        }

        // Hits, first references and references to entries resolved in an
        // earlier chunk write their hot index now; later references to an entry
        // resolved in this same chunk (within or across rows) are left to phase 4.
        const bool resolved =
                h >= 0 && (entry & (kEntryHit | kEntryMiss | kEntryInvalid));
        if (resolved) {
            write_entry_index(
                    entry, first_row + position / top_k, position % top_k, top_k,
                    hot_indices, attention_indices, attention_row_stride, miss_mask,
                    hot_block_table, request_row, hot_table_stride, hot_block_size,
                    attention_block_stride, is_miss, entry_hits, entry_misses);
        }
        if (has_valid_chunk) {
            const unsigned int done_bits = ballot32(resolved);
            if (lane_id == 0) {
                s_done[chunk_idx] = done_bits;
            }
        }
    }
    __syncthreads();

    const int total_hits = s_counters[0];
    const int total_misses = s_counters[3];
    if (swap_counts != nullptr) {
        for (int row = first_row + tid; row < end_row; row += blockDim.x) {
            const int remaining = total_misses - (row - first_row) * top_k;
            swap_counts[row] = max(0, min(top_k, remaining));
        }
    }

    // Phase 4: references phase 3 left unresolved map onto the union's slots.
    // That covers later references in the same chunk — both across rows and
    // within one row's top-k (duplicate indices). Positions already written in
    // phase 3 are skipped via s_done.
    for (int position = tid; position < num_positions; position += blockDim.x) {
        if (s_done[position / kWarpSize] & (1u << (position % kWarpSize))) {
            continue;
        }
        const int row = first_row + position / top_k;
        int32_t resident_row;
        const int32_t g = translate_topk_entry(
                global_indices[static_cast<int64_t>(row) * input_row_stride +
                               position % top_k],
                request_row, source_block_table, resident_block_table, host_rows,
                source_bt_stride, source_num_reqs, source_num_blocks, source_block_size,
                resident_bt_stride, resident_num_reqs, resident_num_blocks,
                resident_block_size, resident_null_block, resident_row);
        if (resident_row >= 0 || g < 0) continue;
        int h = hash_slot(g, table_size);
        while (s_hash_keys[h] != g) {
            h = next_slot(h, table_size);
        }
        write_entry_index(
                s_hash_vals[h], row, position % top_k, top_k, hot_indices,
                attention_indices, attention_row_stride, miss_mask, hot_block_table,
                request_row, hot_table_stride, hot_block_size, attention_block_stride,
                false, entry_hits, entry_misses);
    }
    if (stats != nullptr) {
        atomicAdd(&s_counters[4], entry_hits);
        atomicAdd(&s_counters[2], entry_misses);
        __syncthreads();
        if (tid == 0) {
            // CoreX llc crashes on 64-bit atomicAdd libcall; keep stats in the
            // low 32 bits via 32-bit atomics (overflow wraps — debug counters only).
            atomicAdd(reinterpret_cast<unsigned int *>(&stats[0]),
                      static_cast<unsigned int>(s_counters[4]));
            atomicAdd(reinterpret_cast<unsigned int *>(&stats[1]),
                      static_cast<unsigned int>(s_counters[2]));
        }
    }

    // Phase 5: write back the LRU order: stale evictables at the front,
    // freshly loaded misses next, then hits at MRU.
    const int total_evictable = hot_size - total_hits;
    const int remaining_evictable = total_evictable - total_misses;
    for (int i = tid; i < hot_size; i += blockDim.x) {
        if (i < remaining_evictable) {
            row_lru[i] = s_lru_out[hot_size - 1 - total_misses - i];
        } else if (i < remaining_evictable + total_misses) {
            row_lru[i] = s_lru_out[hot_size - 1 - (i - remaining_evictable)];
        } else {
            row_lru[i] = s_lru_out[i - remaining_evictable - total_misses];
        }
    }
}

// Shared-layer plan replay. Given a plan (hot_indices + miss_mask) already
// computed by the group's index-producing layer, gather THIS
// layer's own missed KV rows into the planned hot slots. No LRU resolution:
// index-sharing shared layers see identical global_indices/hot_indices, so the
// slot assignment is identical -- only the per-layer bytes differ. Fixed shape
// (num_rows x top_k), so it is CUDA-graph-capture safe.
__global__ void hisparse_gather_plan_kernel(
        const char *__restrict__ host_cache,              // [host_rows, row_bytes]
        char *__restrict__ hot_cache,                     // [hot_rows, row_bytes]
        const int32_t *__restrict__ global_indices,       // [num_rows, top_k]
        const int32_t *__restrict__ hot_indices,          // [num_rows, top_k] abs hot rows
        const int32_t *__restrict__ miss_mask,            // [num_rows, top_k]
        int32_t *__restrict__ attention_indices,          // [num_rows, top_k]
        const int32_t *__restrict__ request_state_indices,// [num_rows] or nullptr
        const int64_t host_rows, const int64_t hot_rows, const int64_t row_bytes,
        const int64_t hot_block_stride, const int32_t hot_block_size,
        const int32_t top_k, const int64_t attention_block_stride) {
    const int NUM_WARPS = blockDim.x / kWarpSize;
    // Columns are interleaved across gridDim.y blocks per row so few-row
    // launches (local-prefill staging's single-row layout, small decode
    // batches) still fill the device with outstanding host reads instead of
    // starving on one block per row.
    const int row = blockIdx.x;
    const bool is_padding =
            request_state_indices != nullptr && request_state_indices[row] < 0;
    const int warp_id = threadIdx.x / kWarpSize;
    const int lane_id = threadIdx.x % kWarpSize;
    const int col_start = blockIdx.y * NUM_WARPS + warp_id;
    const int col_stride = gridDim.y * NUM_WARPS;
    const int64_t base = static_cast<int64_t>(row) * top_k;
    for (int col = col_start; col < top_k; col += col_stride) {
        const int32_t dst = hot_indices[base + col];
        if (lane_id == 0 && attention_indices != nullptr) {
            attention_indices[base + col] =
                    is_padding
                            ? -1
                            : (dst < 0 ? -1
                                       : (dst / hot_block_size) * attention_block_stride +
                                                 dst % hot_block_size);
        }
        if (is_padding) {
            continue;
        }
        if (miss_mask[base + col] == 0) {
            continue;
        }
        const int32_t g = global_indices[base + col];
        if (g < 0 || dst < 0 || dst >= hot_rows) {
            continue;
        }
        if (g < host_rows) {
            copy_row_warp(lane_id, host_cache + static_cast<int64_t>(g) * row_bytes,
                          cache_row_ptr(hot_cache, dst, hot_block_size,
                                        hot_block_stride, row_bytes),
                          row_bytes);
        } else {
            // No source row for g: zero the planned slot rather than serving
            // whatever bytes it held (see the swap-in kernel's phase 5).
            zero_cache_row_warp(lane_id, hot_cache, dst, hot_block_size,
                                hot_block_stride, row_bytes);
        }
    }
}

// Copy the compact swap rows produced by the residency resolver.
__global__ void hisparse_gather_compact_kernel(
        const char *__restrict__ host_cache, char *__restrict__ hot_cache,
        const int32_t *__restrict__ miss_global_indices,
        const int32_t *__restrict__ miss_hot_indices,
        const int32_t *__restrict__ miss_counts, const int64_t host_rows,
        const int64_t hot_rows, const int64_t row_bytes,
        const int64_t hot_block_stride, const int32_t hot_block_size,
        const int32_t top_k) {
    const int NUM_WARPS = blockDim.x / kWarpSize;
    const int row = blockIdx.x;
    const int warp_id = threadIdx.x / kWarpSize;
    const int lane_id = threadIdx.x % kWarpSize;
    const int miss_count = min(max(miss_counts[row], 0), top_k);
    const int col_start = blockIdx.y * NUM_WARPS + warp_id;
    const int col_stride = gridDim.y * NUM_WARPS;
    const int64_t base = static_cast<int64_t>(row) * top_k;
    for (int col = col_start; col < miss_count; col += col_stride) {
        const int32_t g = miss_global_indices[base + col];
        const int32_t dst = miss_hot_indices[base + col];
        if (g < 0 || dst < 0 || dst >= hot_rows) {
            continue;
        }
        if (g < host_rows) {
            copy_row_warp(lane_id, host_cache + static_cast<int64_t>(g) * row_bytes,
                          cache_row_ptr(hot_cache, dst, hot_block_size,
                                        hot_block_stride, row_bytes),
                          row_bytes);
        } else {
            zero_cache_row_warp(lane_id, hot_cache, dst, hot_block_size,
                                hot_block_stride, row_bytes);
        }
    }
}

__global__ void hisparse_invalidate_written_slots_kernel(
        int32_t *__restrict__ device_global_indices,
        const int32_t *__restrict__ request_state_indices,
        const int32_t *__restrict__ req_id_per_token,
        const int64_t *__restrict__ written_slots, const int64_t num_tokens,
        const int64_t num_request_ids, const int64_t num_state_rows,
        const int64_t region_stride) {
    const int64_t token_idx = blockIdx.x;
    if (token_idx >= num_tokens) {
        return;
    }
    const int32_t req_idx = req_id_per_token[token_idx];
    if (req_idx < 0 || req_idx >= num_request_ids) {
        return;
    }
    const int32_t state_idx = request_state_indices[req_idx];
    const int64_t written_slot = written_slots[token_idx];
    if (state_idx < 0 || state_idx >= num_state_rows || written_slot < 0) {
        return;
    }
    int32_t *row = device_global_indices + state_idx * region_stride;
    for (int64_t offset = threadIdx.x; offset < region_stride;
         offset += blockDim.x) {
        if (row[offset] == written_slot) {
            row[offset] = -1;
        }
    }
}

int64_t check_2d_rows(const at::Tensor &t, const char *name,
                      int64_t row_bytes) {
    TORCH_CHECK(t.dim() == 2, name, " must be 2D");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.size(1) * t.element_size() == row_bytes, name,
                " row width mismatch");
    return t.size(0);
}

}// namespace

namespace vllm_iluvatar {

void hisparse_invalidate_written_slots(
        at::Tensor &device_global_indices,
        at::Tensor const &request_state_indices,
        at::Tensor const &req_id_per_token,
        at::Tensor const &written_slots) {
    TORCH_CHECK(device_global_indices.is_cuda() &&
                        request_state_indices.is_cuda() &&
                        req_id_per_token.is_cuda() && written_slots.is_cuda(),
                "HiSparse invalidation tensors must be on CUDA");
    TORCH_CHECK(
            device_global_indices.scalar_type() ==
                            at::kInt &&
                    device_global_indices.dim() == 2 &&
                    device_global_indices.is_contiguous(),
            "device_global_indices must be a contiguous 2D int32 CUDA tensor");
    TORCH_CHECK(
            request_state_indices.scalar_type() ==
                            at::kInt &&
                    request_state_indices.dim() == 1 &&
                    request_state_indices.is_contiguous(),
            "request_state_indices must be a contiguous 1D int32 CUDA tensor");
    TORCH_CHECK(
            req_id_per_token.scalar_type() == at::kInt &&
                    req_id_per_token.dim() == 1 && req_id_per_token.is_contiguous(),
            "req_id_per_token must be a contiguous 1D int32 CUDA tensor");
    TORCH_CHECK(
            written_slots.scalar_type() == at::kLong &&
                    written_slots.dim() == 1 && written_slots.is_contiguous(),
            "written_slots must be a contiguous 1D int64 CUDA tensor");
    TORCH_CHECK(req_id_per_token.numel() == written_slots.numel(),
                "req_id_per_token and written_slots must have equal length");
    TORCH_CHECK(
            request_state_indices.device() == device_global_indices.device() &&
                    req_id_per_token.device() == device_global_indices.device() &&
                    written_slots.device() == device_global_indices.device(),
            "HiSparse invalidation tensors must be on the same CUDA device");

    const int64_t num_tokens = written_slots.numel();
    const int64_t num_state_rows = device_global_indices.size(0);
    const int64_t region_stride = device_global_indices.size(1);
    if (num_tokens == 0 || num_state_rows == 0 || region_stride == 0) {
        return;
    }
    TORCH_CHECK(num_tokens <= INT32_MAX,
                "HiSparse invalidation grid exceeds CUDA limits");

    constexpr int kBlockSize = 256;
    const at::cuda::CUDAGuard device_guard(device_global_indices.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    hisparse_invalidate_written_slots_kernel<<<static_cast<int>(num_tokens),
                                               kBlockSize, 0, stream>>>(
            device_global_indices.data_ptr<int32_t>(),
            request_state_indices.data_ptr<int32_t>(),
            req_id_per_token.data_ptr<int32_t>(),
            written_slots.data_ptr<int64_t>(), num_tokens,
            request_state_indices.numel(), num_state_rows, region_stride);
    const cudaError_t launch_error = cudaGetLastError();
    TORCH_CHECK(launch_error == cudaSuccess,
                "HiSparse invalidation kernel launch failed: ",
                cudaGetErrorString(launch_error));
}

void hisparse_resolve_residency(
        at::Tensor const &host_cache, at::Tensor &hot_cache,
        at::Tensor const &hot_block_table,
        at::Tensor const &global_indices,
        at::Tensor &hot_indices,
        at::Tensor &device_global_indices,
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
        int64_t resident_block_size, int64_t resident_null_block) {
    TORCH_CHECK(
            host_cache.device().is_cpu() && is_pinned_cpu_tensor(host_cache),
            "host_cache must be pinned CPU memory");
    TORCH_CHECK(hot_cache.is_cuda(), "hot_cache must be on CUDA");
    TORCH_CHECK(
            hot_block_table.is_cuda() &&
                    hot_block_table.scalar_type() == at::kInt &&
                    hot_block_table.dim() == 2,
            "hot_block_table must be a 2D int32 CUDA tensor");
    TORCH_CHECK(global_indices.is_cuda() && hot_indices.is_cuda() &&
                        device_global_indices.is_cuda() && lru_slots.is_cuda(),
                "index tensors must be on CUDA");
    TORCH_CHECK(
            global_indices.scalar_type() == at::kInt &&
                    hot_indices.scalar_type() == at::kInt,
            "global_indices/hot_indices must be int32");
    TORCH_CHECK(
            device_global_indices.scalar_type() == at::kInt,
            "device_global_indices must be int32");
    TORCH_CHECK(
            lru_slots.scalar_type() == at::kShort,
            "lru_slots must be int16");
    TORCH_CHECK(global_indices.dim() == 2 && global_indices.stride(1) == 1,
                "global_indices must be row-major 2D");
    const int64_t num_rows = global_indices.size(0);
    TORCH_CHECK(num_rows >= 0 && num_rows <= INT32_MAX,
                "num_rows must fit the CUDA grid");
    TORCH_CHECK(hot_indices.size(0) == num_rows &&
                        hot_indices.size(1) == global_indices.size(1) &&
                        hot_indices.is_contiguous(),
                "hot_indices must have one contiguous row per launch row");
    TORCH_CHECK(
            device_global_indices.dim() == 2 && device_global_indices.is_contiguous(),
            "device_global_indices must be contiguous 2D");
    TORCH_CHECK(
            lru_slots.dim() == 2 &&
                    lru_slots.size(0) == device_global_indices.size(0) &&
                    lru_slots.is_contiguous(),
            "lru_slots must be contiguous with one row per request state");
    TORCH_CHECK(hot_cache.dim() == 3,
                "hot_cache must be [num_blocks, block_size, row_width]");
    const int64_t row_bytes = hot_cache.size(-1) * hot_cache.element_size();
    TORCH_CHECK(row_bytes % 16 == 0, "KV rows must be 16-byte aligned");
    TORCH_CHECK(hot_cache.stride(1) * hot_cache.element_size() == row_bytes,
                "hot-cache rows must be contiguous");
    const int64_t hot_block_size = hot_cache.size(1);
    const int64_t hot_rows = hot_cache.size(0) * hot_block_size;
    const int64_t hot_block_stride =
            hot_cache.stride(0) * hot_cache.element_size();
    const int64_t host_rows = check_2d_rows(host_cache, "host_cache", row_bytes);
    const auto launch_rows = static_cast<int32_t>(num_rows);
    const auto top_k = static_cast<int32_t>(global_indices.size(1));
    const auto hot_size = static_cast<int32_t>(lru_slots.size(1));
    TORCH_CHECK(hot_size >= top_k, "hot buffer size must be >= top_k");
    TORCH_CHECK(hot_size <= 32768, "hot buffer size must fit int16 slots");
    TORCH_CHECK(region_stride == hot_size,
                "region_stride must match the LRU size");
    TORCH_CHECK(device_global_indices.size(1) == region_stride,
                "device_global_indices must cover the full hot region");
    TORCH_CHECK(hot_block_table.size(1) >=
                        (region_stride + hot_block_size - 1) / hot_block_size,
                "hot_block_table has too few columns");
    TORCH_CHECK(hot_rows < INT32_MAX, "hot indices must fit int32");

    const int32_t *request_ids_ptr = nullptr;
    const int32_t *source_block_table_ptr = nullptr;
    int64_t source_bt_stride = 0;
    int32_t source_num_reqs = 0;
    int32_t source_num_blocks = 0;
    TORCH_CHECK(
            request_ids.has_value() == source_block_table.has_value(),
            "request_ids and source_block_table must be provided together");
    if (source_block_table.has_value()) {
        auto const &req = request_ids.value();
        auto const &table = source_block_table.value();
        TORCH_CHECK(
                req.is_cuda() &&
                        req.scalar_type() == at::kInt &&
                        req.numel() >= launch_rows && req.is_contiguous(),
                "request_ids must be contiguous int32 on CUDA with one entry per row");
        TORCH_CHECK(
                table.is_cuda() &&
                        table.scalar_type() == at::kInt &&
                        table.dim() == 2 && table.stride(1) == 1,
                "source_block_table must be a row-major 2D int32 CUDA tensor");
        TORCH_CHECK(source_block_size > 0,
                    "source_block_size must be positive");
        request_ids_ptr = req.data_ptr<int32_t>();
        source_block_table_ptr = table.data_ptr<int32_t>();
        source_bt_stride = table.stride(0);
        source_num_reqs = static_cast<int32_t>(table.size(0));
        source_num_blocks = static_cast<int32_t>(table.size(1));
    }
    const int32_t required_hot_rows =
            request_ids_ptr != nullptr ? source_num_reqs : launch_rows;
    TORCH_CHECK(hot_block_table.size(0) >= required_hot_rows,
                "hot_block_table has too few rows");

    const int32_t *resident_block_table_ptr = nullptr;
    int64_t resident_bt_stride = 0;
    int32_t resident_num_reqs = 0;
    int32_t resident_num_blocks = 0;
    if (resident_block_table.has_value()) {
        auto const &table = resident_block_table.value();
        TORCH_CHECK(
                source_block_table.has_value() && request_ids.has_value(),
                "resident lookup requires request_ids and source_block_table");
        TORCH_CHECK(
                table.is_cuda() &&
                        table.scalar_type() == at::kInt &&
                        table.dim() == 2 && table.stride(1) == 1,
                "resident_block_table must be a row-major 2D int32 CUDA tensor");
        TORCH_CHECK(resident_block_size == hot_block_size,
                    "resident and hot block sizes must match");
        TORCH_CHECK(resident_null_block >= 0,
                    "resident null block must be non-negative");
        resident_block_table_ptr = table.data_ptr<int32_t>();
        resident_bt_stride = table.stride(0);
        resident_num_reqs = static_cast<int32_t>(table.size(0));
        resident_num_blocks = static_cast<int32_t>(table.size(1));
    }

    int32_t *resolved_global_indices_ptr = nullptr;
    if (resolved_global_indices.has_value()) {
        auto const &resolved = resolved_global_indices.value();
        TORCH_CHECK(
                resolved.is_cuda() &&
                        resolved.scalar_type() == at::kInt &&
                        resolved.dim() == 2 && resolved.size(0) == launch_rows &&
                        resolved.size(1) == global_indices.size(1) &&
                        resolved.is_contiguous(),
                "resolved_global_indices must be contiguous int32 matching indices");
        resolved_global_indices_ptr = resolved.data_ptr<int32_t>();
    }

    int32_t *valid_counts_ptr = nullptr;
    if (valid_counts.has_value()) {
        auto const &counts = valid_counts.value();
        TORCH_CHECK(
                counts.is_cuda() &&
                        counts.scalar_type() == at::kInt &&
                        counts.dim() == 1 && counts.size(0) == launch_rows,
                "valid_counts must be int32 on CUDA with one entry per row");
        valid_counts_ptr = counts.data_ptr<int32_t>();
    }

    int32_t *swap_host_physical_rows_ptr = nullptr;
    int32_t *swap_device_physical_rows_ptr = nullptr;
    int32_t *swap_counts_ptr = nullptr;
    const bool has_compact_swaps = swap_host_physical_rows.has_value();
    TORCH_CHECK(has_compact_swaps == swap_device_physical_rows.has_value() &&
                        has_compact_swaps == swap_counts.has_value(),
                "compact swap tensors must be provided together");
    if (has_compact_swaps) {
        auto const &globals = swap_host_physical_rows.value();
        auto const &hots = swap_device_physical_rows.value();
        auto const &counts = swap_counts.value();
        TORCH_CHECK(
                globals.is_cuda() && hots.is_cuda() && counts.is_cuda() &&
                        globals.scalar_type() == at::kInt &&
                        hots.scalar_type() == at::kInt &&
                        counts.scalar_type() == at::kInt &&
                        globals.dim() == 2 && hots.dim() == 2 &&
                        globals.size(0) == launch_rows &&
                        globals.size(1) == global_indices.size(1) &&
                        hots.size(0) == launch_rows &&
                        hots.size(1) == global_indices.size(1) &&
                        counts.numel() >= launch_rows && globals.is_contiguous() &&
                        hots.is_contiguous() && counts.is_contiguous(),
                "compact swaps must be contiguous int32 matching indices");
        swap_host_physical_rows_ptr = globals.data_ptr<int32_t>();
        swap_device_physical_rows_ptr = hots.data_ptr<int32_t>();
        swap_counts_ptr = counts.data_ptr<int32_t>();
    }

    const int32_t *request_state_ptr = nullptr;
    int32_t request_state_count = 0;
    if (request_state_indices.has_value()) {
        auto const &state_indices = request_state_indices.value();
        TORCH_CHECK(
                state_indices.is_cuda() &&
                        state_indices.scalar_type() == at::kInt &&
                        state_indices.dim() == 1 && state_indices.is_contiguous() &&
                        state_indices.numel() <= INT32_MAX,
                "request_state_indices must be contiguous 1D int32 on CUDA");
        request_state_ptr = state_indices.data_ptr<int32_t>();
        request_state_count = static_cast<int32_t>(state_indices.numel());
    } else {
        TORCH_CHECK(device_global_indices.size(0) >= launch_rows,
                    "device_global_indices has too few rows");
    }

    // Optional output: 1 at columns requiring a host-to-device swap, 0 elsewhere.
    int32_t *miss_mask_ptr = nullptr;
    if (miss_mask.has_value()) {
        auto const &mm = miss_mask.value();
        TORCH_CHECK(
                mm.is_cuda() &&
                        mm.scalar_type() == at::kInt &&
                        mm.dim() == 2 && mm.is_contiguous() && mm.size(0) == launch_rows &&
                        mm.size(1) == global_indices.size(1),
                "miss_mask must be a contiguous int32 CUDA tensor matching "
                "global_indices");
        miss_mask_ptr = mm.data_ptr<int32_t>();
    }

    unsigned long long *stats_ptr = nullptr;
    if (stats.has_value()) {
        auto const &st = stats.value();
        TORCH_CHECK(
                st.is_cuda() && st.is_contiguous() && st.dim() == 1 &&
                        st.scalar_type() == at::kUInt64 &&
                        st.numel() == 2,
                "stats must be a contiguous two-element uint64 CUDA tensor");
        stats_ptr = static_cast<unsigned long long *>(st.data_ptr());
    }

    int32_t *attention_indices_ptr = nullptr;
    if (attention_indices.has_value()) {
        auto const &indices = attention_indices.value();
        TORCH_CHECK(
                indices.is_cuda() &&
                        indices.scalar_type() == at::kInt &&
                        indices.dim() == 2 && indices.size(0) == launch_rows &&
                        indices.stride(1) == 1 && indices.size(1) == global_indices.size(1),
                "attention_indices must be row-major int32 matching global_indices");
        TORCH_CHECK(attention_block_stride >= hot_block_size,
                    "attention block stride must cover one hot block");
        attention_indices_ptr = indices.data_ptr<int32_t>();
    }

    if (launch_rows == 0 || top_k == 0) {
        return;
    }

    constexpr int kBlockSize = 1024;
    TORCH_CHECK(max_union_rows > 0 && max_union_rows <= hot_size,
                "max_union_rows must be in [1, hot_size], got ",
                max_union_rows);

    const at::cuda::CUDAGuard device_guard(hot_cache.device());
    int max_smem_bytes = 0;
    TORCH_CHECK(cudaDeviceGetAttribute(
                        &max_smem_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                        hot_cache.device().index()) == cudaSuccess,
                "failed to query shared memory per block");
    const int hash_size = choose_residency_hash_size(
            static_cast<int>(max_union_rows), hot_size, max_smem_bytes);
    const size_t smem_bytes = residency_smem_bytes(hot_size, hash_size);
    TORCH_CHECK(smem_bytes <= static_cast<size_t>(max_smem_bytes),
                "HiSparse device_buffer_size=", hot_size, " needs ",
                smem_bytes,
                " bytes of shared memory to resolve residency, "
                "but the device allows ",
                max_smem_bytes,
                "; lower device_buffer_size or the number of speculative "
                "tokens.");
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t attention_row_stride =
            attention_indices.has_value() ? attention_indices.value().stride(0) : 0;
    const int64_t valid_count_stride =
            valid_counts.has_value() ? valid_counts.value().stride(0) : 0;
    auto kernel = hisparse_resolve_residency_kernel;
    if (smem_bytes > 48 * 1024) {
        const cudaError_t attribute_error = cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        TORCH_CHECK(attribute_error == cudaSuccess,
                    "failed to configure HiSparse swap-in shared memory: ",
                    cudaGetErrorString(attribute_error));
    }
    kernel<<<launch_rows, kBlockSize, smem_bytes, stream>>>(
            hot_block_table.data_ptr<int32_t>(),
            global_indices.data_ptr<int32_t>(), request_ids_ptr,
            source_block_table_ptr, resident_block_table_ptr,
            resolved_global_indices_ptr, valid_counts_ptr,
            swap_host_physical_rows_ptr, swap_device_physical_rows_ptr,
            swap_counts_ptr, hot_indices.data_ptr<int32_t>(),
            attention_indices_ptr, miss_mask_ptr,
            device_global_indices.data_ptr<int32_t>(),
            lru_slots.data_ptr<int16_t>(), stats_ptr, request_state_ptr,
            request_state_count, host_rows, hot_block_table.stride(0), hot_block_size,
            top_k, hot_size, hash_size, static_cast<int32_t>(max_union_rows),
            region_stride, attention_block_stride, source_bt_stride, source_num_reqs,
            source_num_blocks, static_cast<int32_t>(source_block_size),
            resident_bt_stride, resident_num_reqs, resident_num_blocks,
            static_cast<int32_t>(resident_block_size),
            static_cast<int32_t>(resident_null_block), global_indices.stride(0),
            attention_row_stride, valid_count_stride);
    const cudaError_t launch_error = cudaGetLastError();
    TORCH_CHECK(launch_error == cudaSuccess,
                "HiSparse residency kernel launch failed: ",
                cudaGetErrorString(launch_error));
}

void hisparse_gather_plan(
        at::Tensor const &host_cache, at::Tensor &hot_cache,
        at::Tensor const &global_indices,
        at::Tensor const &hot_indices,
        at::Tensor const &miss_mask,
        c10::optional<at::Tensor> const &request_state_indices,
        c10::optional<at::Tensor> const &attention_indices,
        int64_t attention_block_stride) {
    TORCH_CHECK(
            host_cache.device().is_cpu() && is_pinned_cpu_tensor(host_cache),
            "host_cache must be pinned CPU memory");
    TORCH_CHECK(hot_cache.is_cuda(), "hot_cache must be on CUDA");
    TORCH_CHECK(
            global_indices.is_cuda() && hot_indices.is_cuda() && miss_mask.is_cuda(),
            "plan tensors must be on CUDA");
    TORCH_CHECK(
            global_indices.scalar_type() == at::kInt &&
                    hot_indices.scalar_type() == at::kInt &&
                    miss_mask.scalar_type() == at::kInt,
            "plan tensors must be int32");
    TORCH_CHECK(global_indices.dim() == 2 && global_indices.is_contiguous(),
                "global_indices must be contiguous 2D");
    TORCH_CHECK(
            hot_indices.size(0) == global_indices.size(0) &&
                    hot_indices.size(1) == global_indices.size(1) &&
                    miss_mask.size(0) == global_indices.size(0) &&
                    miss_mask.size(1) == global_indices.size(1) &&
                    hot_indices.is_contiguous() && miss_mask.is_contiguous(),
            "hot_indices/miss_mask must match contiguous 2D global_indices");

    TORCH_CHECK(hot_cache.dim() == 2 || hot_cache.dim() == 3,
                "hot_cache must be a 2D staging buffer or paged 3D cache");
    const int64_t row_bytes = hot_cache.size(-1) * hot_cache.element_size();
    TORCH_CHECK(row_bytes % 16 == 0, "KV rows must be 16-byte aligned");
    TORCH_CHECK(
            hot_cache.stride(hot_cache.dim() - 2) * hot_cache.element_size() ==
                    row_bytes,
            "hot-cache rows must be contiguous");
    const int64_t host_rows = check_2d_rows(host_cache, "host_cache", row_bytes);

    const auto num_rows = static_cast<int32_t>(global_indices.size(0));
    const auto top_k = static_cast<int32_t>(global_indices.size(1));

    const int32_t *request_state_ptr = nullptr;
    if (request_state_indices.has_value()) {
        auto const &state_indices = request_state_indices.value();
        TORCH_CHECK(
                state_indices.is_cuda() &&
                        state_indices.scalar_type() == at::kInt &&
                        state_indices.numel() >= num_rows,
                "request_state_indices must be int32 on CUDA with one entry per row");
        request_state_ptr = state_indices.data_ptr<int32_t>();
    }

    int32_t *attention_indices_ptr = nullptr;
    if (attention_indices.has_value()) {
        auto const &indices = attention_indices.value();
        TORCH_CHECK(
                indices.is_cuda() &&
                        indices.scalar_type() == at::kInt &&
                        indices.dim() == 2 && indices.is_contiguous() &&
                        indices.size(0) == global_indices.size(0) &&
                        indices.size(1) == global_indices.size(1),
                "attention_indices must be a contiguous int32 CUDA tensor matching "
                "global_indices");
        attention_indices_ptr = indices.data_ptr<int32_t>();
    }

    if (num_rows == 0 || top_k == 0) {
        return;
    }

    // Match the swap-in kernel's block size: the gather serves 3 of every 4
    // layers' misses (index-sharing replay), so per-row copy parallelism is
    // the throughput limiter on cold rows.
    constexpr int kBlockSize = 1024;
    constexpr int kNumWarps = kBlockSize / kWarpSize;
    // Interleave columns over enough blocks per row to cover the device even
    // for few-row launches (local-prefill staging's single-row layout, small
    // decode batches), keeping >= 1 column per warp.
    constexpr int kTargetBlocks = 256;
    const int max_chunks = std::max(1, (top_k + kNumWarps - 1) / kNumWarps);
    const int num_chunks =
            std::min(max_chunks, std::max(1, kTargetBlocks / num_rows));
    const dim3 grid(num_rows, num_chunks);
    const int32_t hot_block_size =
            hot_cache.dim() == 3 ? static_cast<int32_t>(hot_cache.size(1)) : 1;
    if (attention_indices.has_value()) {
        TORCH_CHECK(attention_block_stride >= hot_block_size,
                    "attention block stride must cover one hot block");
    }
    const int64_t hot_rows = hot_cache.size(0) * hot_block_size;
    const int64_t hot_block_stride =
            hot_cache.stride(0) * hot_cache.element_size();
    const at::cuda::CUDAGuard device_guard(hot_cache.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    hisparse_gather_plan_kernel<<<grid, kBlockSize, 0, stream>>>(
            static_cast<const char *>(host_cache.data_ptr()),
            static_cast<char *>(hot_cache.data_ptr()),
            global_indices.data_ptr<int32_t>(),
            hot_indices.data_ptr<int32_t>(),
            miss_mask.data_ptr<int32_t>(), attention_indices_ptr,
            request_state_ptr, host_rows, hot_rows, row_bytes, hot_block_stride,
            hot_block_size, top_k, attention_block_stride);
}

void hisparse_gather_compact(at::Tensor const &host_cache,
                             at::Tensor &hot_cache,
                             at::Tensor const &miss_global_indices,
                             at::Tensor const &miss_hot_indices,
                             at::Tensor const &miss_counts) {
    TORCH_CHECK(
            host_cache.device().is_cpu() && is_pinned_cpu_tensor(host_cache),
            "host_cache must be pinned CPU memory");
    TORCH_CHECK(hot_cache.is_cuda(), "hot_cache must be on CUDA");
    TORCH_CHECK(
            miss_global_indices.is_cuda() && miss_hot_indices.is_cuda() &&
                    miss_counts.is_cuda() &&
                    miss_global_indices.scalar_type() ==
                            at::kInt &&
                    miss_hot_indices.scalar_type() ==
                            at::kInt &&
                    miss_counts.scalar_type() == at::kInt &&
                    miss_global_indices.dim() == 2 && miss_hot_indices.dim() == 2 &&
                    miss_global_indices.size(0) == miss_hot_indices.size(0) &&
                    miss_global_indices.size(1) == miss_hot_indices.size(1) &&
                    miss_counts.numel() >= miss_global_indices.size(0) &&
                    miss_global_indices.is_contiguous() &&
                    miss_hot_indices.is_contiguous() && miss_counts.is_contiguous(),
            "compact miss plan must be matching contiguous int32 CUDA tensors");
    TORCH_CHECK(hot_cache.dim() == 3,
                "hot_cache must be [num_blocks, block_size, row_width]");
    const int64_t row_bytes = hot_cache.size(-1) * hot_cache.element_size();
    TORCH_CHECK(row_bytes % 16 == 0, "KV rows must be 16-byte aligned");
    TORCH_CHECK(hot_cache.stride(1) * hot_cache.element_size() == row_bytes,
                "hot-cache rows must be contiguous");
    const int64_t host_rows = check_2d_rows(host_cache, "host_cache", row_bytes);
    const auto num_rows = static_cast<int32_t>(miss_global_indices.size(0));
    const auto top_k = static_cast<int32_t>(miss_global_indices.size(1));
    if (num_rows == 0 || top_k == 0) {
        return;
    }

    constexpr int kBlockSize = 512;
    constexpr int kTargetBlocks = 64;
    const int num_chunks = std::min(8, std::max(1, kTargetBlocks / num_rows));
    const dim3 grid(num_rows, num_chunks);
    const int32_t hot_block_size = static_cast<int32_t>(hot_cache.size(1));
    const int64_t hot_rows = hot_cache.size(0) * hot_block_size;
    const int64_t hot_block_stride =
            hot_cache.stride(0) * hot_cache.element_size();
    const at::cuda::CUDAGuard device_guard(hot_cache.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    hisparse_gather_compact_kernel<<<grid, kBlockSize, 0, stream>>>(
            static_cast<const char *>(host_cache.data_ptr()),
            static_cast<char *>(hot_cache.data_ptr()),
            miss_global_indices.data_ptr<int32_t>(),
            miss_hot_indices.data_ptr<int32_t>(),
            miss_counts.data_ptr<int32_t>(), host_rows, hot_rows, row_bytes,
            hot_block_stride, hot_block_size, top_k);
}

}// namespace vllm_iluvatar
