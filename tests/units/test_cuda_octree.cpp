#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "cuda_buffer.hpp"
#include "FMM_CUDA.hpp"
#include "octree_cpu_reference.hpp"
#include "morton_cpu_reference.hpp"
#include "particle_test_data.hpp"


class OctreeCudaTest : public ::testing::Test {
protected:
    static constexpr std::size_t kParticleCount = 100;
    static constexpr std::size_t kNodeCapacity = 1 + 8 * (kParticleCount - 1);
    static constexpr std::uint32_t morton_resolution = 1u << 21;

    DeviceBuffer<int> d_node_start = makeDeviceBuffer<int>(kNodeCapacity);
    DeviceBuffer<int> d_node_count = makeDeviceBuffer<int>(kNodeCapacity);
    DeviceBuffer<int> d_child_idx = makeDeviceBuffer<int>(kNodeCapacity);
    DeviceBuffer<int> d_node_parent = makeDeviceBuffer<int>(kNodeCapacity);

    int gpu_out_total_nodes = 0;

    std::vector<int> gpu_out_level_bounds;

    DeviceBuffer<std::uint64_t> d_morton = makeDeviceBuffer<std::uint64_t>(kParticleCount);
};

TEST_F(OctreeCudaTest, ZeroParticle) {
    EXPECT_THROW(
        buildTreeCUDA(
            d_morton.get(),
            0, 64,
            d_node_start.get(), d_node_count.get(),
            d_child_idx.get(), d_node_parent.get(),
            &gpu_out_total_nodes, gpu_out_level_bounds
        ),
        std::invalid_argument
    );
}

TEST_F(OctreeCudaTest, RejectsTooManyParticles) {
    const std::size_t num_part = 
        static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1;

    EXPECT_THROW(
        buildTreeCUDA(
            d_morton.get(),
            num_part, 64,
            d_node_start.get(), d_node_count.get(),
            d_child_idx.get(), d_node_parent.get(),
            &gpu_out_total_nodes, gpu_out_level_bounds
        ),
        std::overflow_error
    );
}

TEST_F(OctreeCudaTest, RejectsInvalidN_crit) {
    EXPECT_THROW(
        buildTreeCUDA(
            d_morton.get(),
            100, 0,
            d_node_start.get(), d_node_count.get(),
            d_child_idx.get(), d_node_parent.get(),
            &gpu_out_total_nodes, gpu_out_level_bounds
        ),
        std::invalid_argument
    );
}

TEST_F(OctreeCudaTest, RejectsNullPointers) {
    EXPECT_THROW(
        buildTreeCUDA(
            nullptr,
            100, 64,
            d_node_start.get(), d_node_count.get(),
            d_child_idx.get(), d_node_parent.get(),
            &gpu_out_total_nodes, gpu_out_level_bounds
        ),
        std::invalid_argument
    );
}

TEST_F(OctreeCudaTest, MatchesCpuReferenceForSortedMortonCodes) {
    int node_start[kNodeCapacity],
        node_count[kNodeCapacity],
        child_idx[kNodeCapacity],
        node_parent[kNodeCapacity];

    int out_total_nodes = 0;

    std::vector<int> out_level_bounds;

    const std::uint32_t seed = 42;

    double pos_x[kParticleCount], pos_y[kParticleCount], pos_z[kParticleCount];

    generateParticleCoordinates(pos_x, pos_y, pos_z, kParticleCount, seed, 0.0, 100.0);
    
    double xmin = pos_x[0], ymin = pos_y[0], zmin = pos_z[0];
    double xmax = pos_x[0], ymax = pos_y[0], zmax = pos_z[0];

    for (size_t i = 1; i < kParticleCount; i++) {
        xmin = std::min(xmin, pos_x[i]);
        ymin = std::min(ymin, pos_y[i]);
        zmin = std::min(zmin, pos_z[i]);
        xmax = std::max(xmax, pos_x[i]);
        ymax = std::max(ymax, pos_y[i]);
        zmax = std::max(zmax, pos_z[i]);
    }

    const double side = std::max({xmax - xmin, ymax - ymin, zmax - zmin});
    const double root_cx = 0.5 * (xmax + xmin);
    const double root_cy = 0.5 * (ymax + ymin);
    const double root_cz = 0.5 * (zmax + zmin);

    xmin = root_cx - 0.5 * side;
    ymin = root_cy - 0.5 * side;
    zmin = root_cz - 0.5 * side;

    std::uint64_t morton[kParticleCount];
    std::uint32_t particle_id[kParticleCount];

    morton_cpu(
        pos_x, pos_y, pos_z,
        xmin, ymin, zmin, side,
        morton_resolution, kParticleCount,
        morton, particle_id
    );

    ASSERT_EQ(
        cudaMemcpy(
            d_morton.get(), morton,
            kParticleCount * sizeof(std::uint64_t),
            cudaMemcpyHostToDevice
        ), cudaSuccess
    );
    
    const int N_crit = 10;

    octree_cpu(
        morton, kParticleCount,
        N_crit, node_start, node_count,
        child_idx, node_parent,
        &out_total_nodes, out_level_bounds
    );

    buildTreeCUDA(
        d_morton.get(), kParticleCount,
        N_crit, d_node_start.get(),
        d_node_count.get(), d_child_idx.get(),
        d_node_parent.get(), &gpu_out_total_nodes,
        gpu_out_level_bounds
    );

    int gpu_node_start[kNodeCapacity];
    int gpu_node_count[kNodeCapacity];
    int gpu_child_idx[kNodeCapacity];
    int gpu_node_parent[kNodeCapacity];

    ASSERT_EQ(
        cudaMemcpy(
            gpu_node_start, d_node_start.get(),
            kNodeCapacity * sizeof(int),
            cudaMemcpyDeviceToHost
        ), cudaSuccess
    );

    ASSERT_EQ(
        cudaMemcpy(
            gpu_node_count, d_node_count.get(),
            kNodeCapacity * sizeof(int),
            cudaMemcpyDeviceToHost
        ), cudaSuccess
    );

    ASSERT_EQ(
        cudaMemcpy(
            gpu_child_idx, d_child_idx.get(),
            kNodeCapacity * sizeof(int),
            cudaMemcpyDeviceToHost
        ), cudaSuccess
    );

    ASSERT_EQ(
        cudaMemcpy(
            gpu_node_parent, d_node_parent.get(),
            kNodeCapacity * sizeof(int),
            cudaMemcpyDeviceToHost
        ), cudaSuccess
    );

    ASSERT_EQ(out_total_nodes, gpu_out_total_nodes);

    for (std::size_t i = 0; i < out_total_nodes; i++) {
        EXPECT_EQ(node_start[i], gpu_node_start[i])
            << "Node's starting at index " << i;

        EXPECT_EQ(node_count[i], gpu_node_count[i])
            << "Node's count at index " << i;

        EXPECT_EQ(child_idx[i], gpu_child_idx[i])
            << "Node's child index at index " << i;

        EXPECT_EQ(node_parent[i], gpu_node_parent[i])
            << "Node's parent at index " << i;
    }

    ASSERT_EQ(out_level_bounds.size(), gpu_out_level_bounds.size());
    EXPECT_EQ(out_level_bounds, gpu_out_level_bounds);
}