// SPDX-License-Identifier: Apache-2.0
// GEMM and replica-check kernels from ixSDC (fd31e1f), limited to fit500.
#pragma once

#include <cstddef>
#include <cstring>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <ixmmahelper.cuh>

namespace ixsdc {

inline constexpr unsigned kWarpSize = 64;

inline unsigned align_up(unsigned x, unsigned a)
{
    return (x + a - 1) / a * a;
}

inline unsigned gcd_u(unsigned a, unsigned b)
{
    while (b)
    {
        unsigned t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Round CTA tile counts so that tiles_m * tiles_n is a multiple of sm_count.
inline void round_tiles_to_sm(unsigned* tiles_m, unsigned* tiles_n, unsigned sm)
{
    if (sm == 0)
        sm = 1;
    if (*tiles_m == 0)
        *tiles_m = sm;
    if (*tiles_n == 0)
        *tiles_n = sm;
    unsigned total = *tiles_m * *tiles_n;
    if (total % sm == 0)
        return;
    unsigned g = gcd_u(*tiles_m, sm);
    unsigned step = sm / g;
    *tiles_n = align_up(*tiles_n, step);
}

template <typename T>
__device__ constexpr unsigned tcu_k()
{
    if constexpr (__IVCORE_ARCH__ == 10)
        return 16;
    if constexpr (__IVCORE_ARCH__ == 11)
        return sizeof(T) == 1 ? 32 : 16;
    return 32 / sizeof(T);
}

__host__ __device__ inline unsigned mix32(unsigned x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__host__ __device__ inline unsigned hash3(unsigned seed, unsigned a, unsigned b)
{
    return mix32(seed ^ mix32(a * 0x9e3779b9u + b + 0x85ebca6bu));
}

__host__ __device__ inline float bits_to_operand(unsigned r)
{
    float m = 1.0f + (float)(r & 0x7fffffu) * (1.0f / 8388608.0f);
    int   e = (int)((r >> 24) & 7) - 3;
    float v = m;
    if (e >= 0)
        v *= (float)(1 << e);
    else
        v /= (float)(1 << (-e));
    return (r >> 27) & 1 ? -v : v;
}

template <typename T>
__host__ __device__ inline T make_operand(unsigned bits)
{
    if constexpr (std::is_same_v<T, signed char>)
        return (T)((int)(bits & 63u) - 32);
    else
        return (T)bits_to_operand(bits);
}

__host__ __device__ inline signed char make_bytesdc_int8_operand(unsigned bits)
{
    int sum = (int)(bits & 255u) + (int)((bits >> 8) & 255u) +
              (int)((bits >> 16) & 255u) + (int)((bits >> 24) & 255u) - 510;
    int value = (sum * 2) / 7;
    if (value < -128)
        value = -128;
    if (value > 127)
        value = 127;
    return (signed char)value;
}

__host__ __device__ inline bool bytesdc_zero_block(unsigned seed, unsigned major,
                                                    unsigned inner_block, float effort)
{
    if (!(effort > 0.f))
        return false;
    if (effort >= 1.f)
        return true;
    unsigned threshold = (unsigned)(effort * 4294967295.0);
    return hash3(seed ^ 0xd1b54a35u, major, inner_block) <= threshold;
}

template <typename CT>
__host__ __device__ inline unsigned as_bits(CT v)
{
    unsigned u = 0;
    memcpy(&u, &v, sizeof(CT));
    return u;
}

// Tensor Core GEMM (ixmma). Row-major A (M x K), B (K x N), C (M x N).
// CTA 256x256 / warp 64x64 fills one ix11 SM's 16 processors.
// ---------------------------------------------------------------------------

// AT and BT are separate so the mixed fp8 encodings (e4m3 x e5m2) instantiate;
// uniform precisions pass the same type twice.
template <unsigned BM, unsigned BN, unsigned BK, unsigned WM, unsigned WN, unsigned STAGE, typename AT,
          typename BT, typename CT>
__global__ void gemm_tcu(CT* C, AT* A, BT* B, unsigned M, unsigned N, unsigned K)
{
#if __IVCORE_ARCH__
    static_assert(sizeof(AT) == sizeof(BT), "A/B element sizes must match for a shared TCU K");
    if (K < STAGE * BK)
        return;
    constexpr ixmma::GemmExtraOptions options = []() {
        ixmma::GemmExtraOptions opt;
        opt.BlockBaseSwizzle = false;
        return opt;
    }();
    ixmma::gemmImpl<BM, BN, BK, WM, WN, 16, 16, tcu_k<AT>(), STAGE, true, true, options, AT, BT, CT, CT>(
        C, A, B, K, N, N, M, N, K, 0, 0);
#endif
}

template <typename T>
__global__ void fill_periodic_a_bytesdc(T* A, unsigned M, unsigned K, unsigned BM, unsigned seed,
                                        float energy_optimization_effort)
{
    size_t n      = (size_t)M * K;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t x = (size_t)blockIdx.x * blockDim.x + threadIdx.x; x < n; x += stride)
    {
        unsigned k = (unsigned)(x % K);
        unsigned m = (unsigned)(x / K) % BM;
        unsigned r = hash3(seed, m, k);
        if constexpr (std::is_same_v<T, signed char>)
            A[x] = bytesdc_zero_block(seed, m, k / 16, energy_optimization_effort)
                       ? (T)0
                       : (T)make_bytesdc_int8_operand(r);
        else
            A[x] = make_operand<T>(r);
    }
}

template <typename T>
__global__ void fill_periodic_b_bytesdc(T* B, unsigned K, unsigned N, unsigned BN, unsigned seed,
                                        float energy_optimization_effort)
{
    size_t n      = (size_t)K * N;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t x = (size_t)blockIdx.x * blockDim.x + threadIdx.x; x < n; x += stride)
    {
        unsigned n_idx = (unsigned)(x % N) % BN;
        unsigned k     = (unsigned)(x / N);
        unsigned r     = hash3(seed + 1, k, n_idx);
        if constexpr (std::is_same_v<T, signed char>)
            B[x] = bytesdc_zero_block(seed + 1, n_idx, k / 16, energy_optimization_effort)
                       ? (T)0
                       : (T)make_bytesdc_int8_operand(r);
        else
            B[x] = make_operand<T>(r);
    }
}

struct CheckReport
{
    unsigned errors;
    unsigned tile_m;
    unsigned tile_n;
    unsigned i;
    unsigned j;
    unsigned want_bits;
    unsigned got_bits;
    float    worst;
};

// Bit-exact SM cross-check: every CTA tile vs tile (0, 0) of C itself.
template <unsigned BM, unsigned BN, typename CT>
__global__ void sm_cross_check(const CT* C, unsigned M, unsigned N, CheckReport* report)
{
    size_t elems  = (size_t)M * N;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t x = (size_t)blockIdx.x * blockDim.x + threadIdx.x; x < elems; x += stride)
    {
        unsigned col = (unsigned)(x % N);
        unsigned row = (unsigned)(x / N);
        unsigned tm  = row / BM;
        unsigned tn  = col / BN;
        unsigned i   = row - tm * BM;
        unsigned j   = col - tn * BN;
        CT       got  = C[x];
        CT       want = C[i * N + j];
        if (as_bits(got) != as_bits(want))
        {
            unsigned n = atomicAdd(&report->errors, 1u);
            if (n == 0)
            {
                report->tile_m    = tm;
                report->tile_n    = tn;
                report->i         = i;
                report->j         = j;
                report->want_bits = as_bits(want);
                report->got_bits  = as_bits(got);
            }
        }
    }
}

__host__ __device__ inline unsigned char sdma_pattern_byte(size_t index, unsigned seed)
{
    unsigned mixed = mix32(seed ^ (unsigned)index ^ (unsigned)(index >> 32));
    return (unsigned char)(mixed & 0xffu);
}

__global__ void fill_sdma_pattern(unsigned char* data, size_t bytes, unsigned seed)
{
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < bytes; i += stride)
        data[i] = sdma_pattern_byte(i, seed);
}

}  // namespace ixsdc
