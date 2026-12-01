// SPDX-License-Identifier: Apache-2.0
// Adapted from ixSDC gemm_stress and the fit500 recipes (fd31e1f).
#include "sdc_check.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>

#include "gemm_kernels.cuh"

namespace ixsdc {
namespace {

constexpr unsigned kBM = 256;
constexpr unsigned kBN = 256;
constexpr unsigned kWM = 64;
constexpr unsigned kWN = 64;
constexpr unsigned kStage = IXSDC_IVCORE == 11 ? 2 : 3;
constexpr unsigned kBlocks = 256;
constexpr unsigned kThreads = 256;
constexpr size_t kSdmaBytes = 32 * 1024 * 1024;

enum class Type { F16, BF16, S8, F32 };

struct Case {
  Type dtype;
  unsigned dim;
  float inner_lambda;
  float energy;
  bool sdma = false;
};

constexpr Case kCases[] = {
    {Type::F16, 3072, 2.7f, 0.2f},
    {Type::BF16, 3072, 2.7f, 0.2f},
    {Type::F16, 3072, 4.0f, 0.2f},
    {Type::BF16, 3072, 4.0f, 0.2f},
    {Type::F16, 3072, 2.7f, 0.2f, true},
    {Type::BF16, 3072, 2.7f, 0.2f, true},
    {Type::F16, 4096, 2.7f, 0.2f},
    {Type::BF16, 4096, 2.7f, 0.2f},
    {Type::BF16, 2048, 0.25f, 0.2f},
    {Type::S8, 4096, 2.7f, 0.05f},
    {Type::S8, 4096, 2.7f, 0.2f},
    {Type::S8, 4096, 4.0f, 0.05f},
    {Type::S8, 4096, 4.0f, 0.2f},
    {Type::S8, 4096, 2.7f, 0.05f, true},
    {Type::S8, 4096, 2.7f, 0.2f, true},
    {Type::S8, 2048, 2.0f, 0.05f},
    {Type::S8, 2048, 5.375f, 0.05f},
#if IXSDC_IVCORE == 11
    {Type::F32, 2048, 2.7f, 0.2f},
    {Type::F32, 3072, 2.7f, 0.2f},
#endif
};

void check(cudaError_t status, const char* action) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(action) + ": " +
                             cudaGetErrorString(status));
  }
}

struct DeviceFree {
  void operator()(void* ptr) const noexcept { cudaFree(ptr); }
};

template <typename T>
std::unique_ptr<T, DeviceFree> allocate(size_t count) {
  T* ptr = nullptr;
  check(cudaMalloc(&ptr, count * sizeof(T)), "cudaMalloc");
  return std::unique_ptr<T, DeviceFree>(ptr);
}

class Stream {
 public:
  explicit Stream(bool enabled = true) {
    if (enabled) {
      check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags");
    }
  }
  ~Stream() {
    if (value) {
      cudaStreamDestroy(value);
    }
  }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  cudaStream_t value = nullptr;
};

template <unsigned BK, typename Input, typename Output>
std::string run_case(const Case& recipe, unsigned index, unsigned sources,
                     unsigned sm_count) {
  unsigned tiles_m = (recipe.dim + kBM - 1) / kBM;
  unsigned tiles_n = (recipe.dim + kBN - 1) / kBN;
  round_tiles_to_sm(&tiles_m, &tiles_n, sm_count);
  const unsigned m = tiles_m * kBM;
  const unsigned n = tiles_n * kBN;
  const auto scaled_k = static_cast<double>(recipe.dim) * recipe.inner_lambda;
  const unsigned k = std::max(
      align_up(static_cast<unsigned>(scaled_k / 64.0) * 64u, BK), kStage * BK);

  auto a = allocate<Input>(static_cast<size_t>(m) * k);
  auto b = allocate<Input>(static_cast<size_t>(k) * n);
  auto c = allocate<Output>(static_cast<size_t>(m) * n);
  auto report = allocate<CheckReport>(1);
  auto source = recipe.sdma ? allocate<unsigned char>(kSdmaBytes) : nullptr;
  auto dest = recipe.sdma ? allocate<unsigned char>(kSdmaBytes) : nullptr;
  Stream gemm;
  Stream sdma(recipe.sdma);

  const dim3 grid(tiles_n, tiles_m);
  const dim3 block((kBM / kWM) * (kBN / kWN) * kWarpSize);
  auto launch_gemm = [&]() {
    gemm_tcu<kBM, kBN, BK, kWM, kWN, kStage, Input, Input, Output>
        <<<grid, block, 0, gemm.value>>>(c.get(), a.get(), b.get(), m, n, k);
    check(cudaGetLastError(), "launch SDC GEMM");
  };

  for (unsigned i = 0; i < sources; ++i) {
    const unsigned seed = 0x1a2b3cu + index * 0x9e37u + i * 0x9e3779b9u;
    fill_periodic_a_bytesdc<Input><<<kBlocks, kThreads, 0, gemm.value>>>(
        a.get(), m, k, kBM, seed, recipe.energy);
    fill_periodic_b_bytesdc<Input><<<kBlocks, kThreads, 0, gemm.value>>>(
        b.get(), k, n, kBN, seed, recipe.energy);
    check(cudaGetLastError(), "initialize SDC operands");
    if (recipe.sdma) {
      fill_sdma_pattern<<<kBlocks, kThreads, 0, sdma.value>>>(
          source.get(), kSdmaBytes, seed);
      check(cudaGetLastError(), "initialize SDC SDMA source");
      check(cudaMemsetAsync(dest.get(), 0, kSdmaBytes, sdma.value),
            "initialize SDC SDMA destination");
      check(cudaStreamSynchronize(sdma.value), "prepare SDC SDMA buffers");
    }

    launch_gemm();  // One warm-up before the checked result for each source.
    check(cudaStreamSynchronize(gemm.value), "warm up SDC GEMM");
    if (recipe.sdma) {
      check(cudaMemcpyAsync(dest.get(), source.get(), kSdmaBytes,
                            cudaMemcpyDeviceToDevice, sdma.value),
            "launch SDC SDMA copy");
    }
    launch_gemm();
    if (recipe.sdma) {
      check(cudaStreamSynchronize(sdma.value), "complete SDC SDMA copy");
    }

    check(cudaMemsetAsync(report.get(), 0, sizeof(CheckReport), gemm.value),
          "reset SDC report");
    // fit500 runs one checked result per source. Every tile's bits must
    // match tile (0,0), since the inputs repeat independently across SMs.
    sm_cross_check<kBM, kBN, Output><<<kBlocks, kThreads, 0, gemm.value>>>(
        c.get(), m, n, report.get());
    check(cudaGetLastError(), "launch SDC replica check");
    CheckReport host_report{};
    check(cudaMemcpyAsync(&host_report, report.get(), sizeof(host_report),
                          cudaMemcpyDeviceToHost, gemm.value),
          "read SDC report");
    check(cudaStreamSynchronize(gemm.value), "complete SDC replica check");
    if (host_report.errors) {
      char message[224];
      std::snprintf(message, sizeof(message),
                    "fit500 case %u source %u: %u mismatches, "
                    "tile(%u,%u) element(%u,%u) got=%08x want=%08x",
                    index, i, host_report.errors, host_report.tile_m,
                    host_report.tile_n, host_report.i, host_report.j,
                    host_report.got_bits, host_report.want_bits);
      return message;
    }
  }
  return {};
}

}  // namespace

std::string check_fit500(int device, unsigned sources, const char* expected_pci) {
  check(cudaSetDevice(device), "select SDC device");
  cudaDeviceProp properties{};
  check(cudaGetDeviceProperties(&properties, device), "query SDC device");
  char pci[32];
  std::snprintf(pci, sizeof(pci), "%04x:%02x:%02x.0",
                static_cast<unsigned>(properties.pciDomainID),
                static_cast<unsigned>(properties.pciBusID),
                static_cast<unsigned>(properties.pciDeviceID));
  if (std::string(pci) != expected_pci) {
    throw std::runtime_error(std::string("SDC device PCI mismatch, expected ") +
                             expected_pci + " but selected " + pci);
  }
  const unsigned sm = properties.multiProcessorCount;
  unsigned index = 0;
  for (const Case& recipe : kCases) {
    ++index;
    std::string fault;
    switch (recipe.dtype) {
      case Type::F16:
        fault = run_case<32, half, float>(recipe, index, sources, sm);
        break;
      case Type::BF16:
        fault = run_case<32, __nv_bfloat16, float>(recipe, index, sources, sm);
        break;
      case Type::S8:
        fault = run_case<64, signed char, int>(recipe, index, sources, sm);
        break;
      case Type::F32:
#if IXSDC_IVCORE == 11
        fault = run_case<16, float, float>(recipe, index, sources, sm);
        break;
#else
        throw std::logic_error("f32 Tensor Core case requires ivcore11");
#endif
    }
    if (!fault.empty()) {
      return fault;
    }
  }
  return {};
}

}  // namespace ixsdc
