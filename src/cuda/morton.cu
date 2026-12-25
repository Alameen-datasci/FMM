#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <thrust/execution_policy.h>
#include <thrust/sort.h>

#include "FMM_CUDA.hpp"
#include "cuda_utils.h"


namespace {
    constexpr int kBlockSize = 256;

} // namespace

__device__ inline std::uint64_t BitExpansionDevice(std::uint32_t v) {
        std::uint64_t x = v & 0x1FFFFF;
        x = (x | (x << 32)) & 0x1F00000000FFFFULL;
        x = (x | (x << 16)) & 0x1F0000FF0000FFULL;
        x = (x | (x << 8)) & 0x100F00F00F00F00FULL;
        x = (x | (x << 4)) & 0x10C30C30C30C30C3ULL;
        x = (x | (x << 2)) & 0x1249249249249249ULL;
        return x;
}

__device__ inline std::uint64_t MortonCodeDevice(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
        return BitExpansionDevice(x) | (BitExpansionDevice(y) << 1) | (BitExpansionDevice(z) << 2);
}

__global__ void generateMortonCodesKernel(
    const double* __restrict__ d_pos_x,
    const double* __restrict__ d_pos_y,
    const double* __restrict__ d_pos_z,
    double xmin, double ymin, double zmin,
    double side, std::uint32_t resolution,
    std::size_t num_particles,
    std::uint64_t* __restrict__ d_morton,
    std::uint32_t* __restrict__ d_particle_id
) {
    std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    std::size_t stride = blockDim.x * gridDim.x;

    const double inv_side = (side > 0.0) ? (1.0 / side) : 0.0;
    const std::uint32_t max_val = resolution - 1;

    for (std::size_t i = idx; i < num_particles; i += stride) {
        const double nx = (d_pos_x[i] - xmin) * inv_side * resolution;
        const double ny = (d_pos_y[i] - ymin) * inv_side * resolution;
        const double nz = (d_pos_z[i] - zmin) * inv_side * resolution;

        const std::uint32_t ux = static_cast<std::uint32_t>(fmin(fmax(nx, 0.0), static_cast<double>(max_val)));
        const std::uint32_t uy = static_cast<std::uint32_t>(fmin(fmax(ny, 0.0), static_cast<double>(max_val)));
        const std::uint32_t uz = static_cast<std::uint32_t>(fmin(fmax(nz, 0.0), static_cast<double>(max_val)));

        d_morton[i] = MortonCodeDevice(ux, uy, uz);
        d_particle_id[i] = static_cast<std::uint32_t>(i);
    }
}

__host__ void computeMortonCodesCUDA(
    const double* d_pos_x, const double* d_pos_y,
    const double* d_pos_z, double xmin, double ymin,
    double zmin, double side, std::uint32_t resolution,
    std::size_t num_particles, std::uint64_t* d_morton,
    std::uint32_t* d_particle_id
) {
    if (num_particles == 0) return;
    if (num_particles >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error(
            "num_particles exceeds the current int-based particle index limit.");
    }
    if (d_pos_x == nullptr || d_pos_y == nullptr || d_pos_z == nullptr ||
        d_morton == nullptr || d_particle_id == nullptr) {
        throw std::invalid_argument("Morton device pointers must be non-null.");
    }
    constexpr std::uint32_t kMaxCoordinateResolution = 1u << 21;
    if (resolution == 0 || resolution > kMaxCoordinateResolution) {
        throw std::invalid_argument(
            "resolution must be between 1 and 2^21 for 21-bit Morton coordinates.");
    }
    if (!std::isfinite(xmin) || !std::isfinite(ymin) ||
        !std::isfinite(zmin) || !std::isfinite(side) || side < 0.0) {
        throw std::invalid_argument(
            "Morton bounds must be finite and side must be non-negative.");
    }

    const std::size_t block_count =
        1 + (num_particles - 1) / static_cast<std::size_t>(kBlockSize);
    const int blocks = static_cast<int>(block_count);

    generateMortonCodesKernel<<<blocks, kBlockSize>>>(
        d_pos_x, d_pos_y, d_pos_z,
        xmin, ymin, zmin, side,
        resolution, num_particles,
        d_morton, d_particle_id
    );

    CUDA_CHECK(cudaGetLastError());
    
    thrust::sort_by_key(thrust::device, d_morton, d_morton + num_particles, d_particle_id);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}
