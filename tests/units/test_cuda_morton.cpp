#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include "cuda_buffer.hpp"
#include "FMM_CUDA.hpp"
#include "morton_cpu_reference.hpp"
#include "particle_test_data.hpp"


class MortonCudaTest : public ::testing::Test {
protected:
    static constexpr std::size_t kCapacity = 100;
    static constexpr std::uint32_t morton_resolution = 1u << 21;

    DeviceBuffer<double> d_pos_x = makeDeviceBuffer<double>(kCapacity);
    DeviceBuffer<double> d_pos_y = makeDeviceBuffer<double>(kCapacity);
    DeviceBuffer<double> d_pos_z = makeDeviceBuffer<double>(kCapacity);
    DeviceBuffer<std::uint64_t> d_morton = makeDeviceBuffer<std::uint64_t>(kCapacity);
    DeviceBuffer<std::uint32_t> d_particle_id = makeDeviceBuffer<std::uint32_t>(kCapacity);

};

TEST_F(MortonCudaTest, RejectsZeroResolution) {
    EXPECT_THROW(
        computeMortonCodesCUDA(
            d_pos_x.get(), d_pos_y.get(), d_pos_z.get(),
            0.0, 0.0, 0.0, 1.0, 0,
            1, d_morton.get(), d_particle_id.get()
        ),
        std::invalid_argument
    );
}

TEST_F(MortonCudaTest, ZeroParticle) {
    EXPECT_NO_THROW(
        computeMortonCodesCUDA(
            nullptr, nullptr, nullptr,
            0.0, 0.0, 0.0, 1.0, morton_resolution, 0,
            nullptr, nullptr
        )
    );
}

TEST_F(MortonCudaTest, OneParticleAtLowerBounds) {
    const double x = 0.0, y = 0.0, z = 0.0;
    ASSERT_EQ(cudaMemcpy(d_pos_x.get(), &x, sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_pos_y.get(), &y, sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_pos_z.get(), &z, sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

    computeMortonCodesCUDA(
        d_pos_x.get(), d_pos_y.get(), d_pos_z.get(),
        0.0, 0.0, 0.0, 1.0, morton_resolution, 1,
        d_morton.get(), d_particle_id.get()
    );

    std::uint64_t morton = 99; // 99 is a placeholder, initializing with value make debugging easy.
    std::uint32_t particle_id = 99; // 99 is a placeholder, initializing with value make debugging easy.
    ASSERT_EQ(cudaMemcpy(&morton, d_morton.get(), sizeof(morton), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&particle_id, d_particle_id.get(), sizeof(particle_id), cudaMemcpyDeviceToHost), cudaSuccess);

    EXPECT_EQ(morton, 0u);
    EXPECT_EQ(particle_id, 0u);
}

TEST_F(MortonCudaTest, RejectsNonFiniteBounds) {
    const double nan = std::numeric_limits<double>::quiet_NaN();

    EXPECT_THROW(
        computeMortonCodesCUDA(
            d_pos_x.get(), d_pos_y.get(), d_pos_z.get(),
            0.0, nan, 0.0,              // Here ymin = nan
            1.0, morton_resolution, 1, d_morton.get(), d_particle_id.get()
        ),
        std::invalid_argument
    );
}

TEST_F(MortonCudaTest, RejectsInvalidResolution) {
    const uint32_t res = 1u << 25;

    EXPECT_THROW(
        computeMortonCodesCUDA(
            d_pos_x.get(), d_pos_y.get(), d_pos_z.get(),
            0.0, 0.0, 0.0, 1.0,
            res, 2, d_morton.get(), d_particle_id.get()
        ),
        std::invalid_argument
    );
}

TEST_F(MortonCudaTest, RejectsNegativeSide) {
    EXPECT_THROW(
        computeMortonCodesCUDA(
            d_pos_x.get(), d_pos_y.get(), d_pos_z.get(),
            0.0, 0.0, 0.0, -2.0,
            morton_resolution, 2, d_morton.get(), d_particle_id.get()
        ),
        std::invalid_argument
    );
}

TEST_F(MortonCudaTest, RejectsTooManyParticles) {
    const std::size_t num_part = 
        static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1;

    EXPECT_THROW(
        computeMortonCodesCUDA(
            d_pos_x.get(), d_pos_y.get(), d_pos_z.get(),
            0.0, 0.0, 0.0, 1.0, morton_resolution, num_part,
            d_morton.get(), d_particle_id.get()
        ),
        std::overflow_error
    );
}

TEST_F(MortonCudaTest, RejectsNullPointers) {
    EXPECT_THROW(
        computeMortonCodesCUDA(
            d_pos_x.get(), d_pos_y.get(), nullptr,
            0.0, 0.0, 0.0, 1.0, morton_resolution, 25,
            d_morton.get(), d_particle_id.get()
        ),
        std::invalid_argument
    );
}


TEST_F(MortonCudaTest, MatchesCpuReferenceForGeneratedParticles) {
    double pos_x[kCapacity], pos_y[kCapacity], pos_z[kCapacity];
    
    const std::uint32_t seed = 42;

    generateParticleCoordinates(pos_x, pos_y, pos_z, kCapacity, seed, 0.0, 100.0);
    
    double xmin = pos_x[0], ymin = pos_y[0], zmin = pos_z[0];
    double xmax = pos_x[0], ymax = pos_y[0], zmax = pos_z[0];

    for (size_t i = 1; i < kCapacity; i++) {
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
    
    ASSERT_EQ(cudaMemcpy(d_pos_x.get(), pos_x, kCapacity * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_pos_y.get(), pos_y, kCapacity * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_pos_z.get(), pos_z, kCapacity * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
    
    std::uint64_t expected_morton[kCapacity];
    std::uint32_t expected_particle_id[kCapacity];

    morton_cpu(
        pos_x, pos_y, pos_z,
        xmin, ymin, zmin, side,
        morton_resolution, kCapacity,
        expected_morton, expected_particle_id
    );
        
    computeMortonCodesCUDA(
        d_pos_x.get(), d_pos_y.get(), d_pos_z.get(),
        xmin, ymin, zmin, side, morton_resolution,
        kCapacity, d_morton.get(), d_particle_id.get()
    );

    std::uint64_t actual_morton[kCapacity];
    std::uint32_t actual_particle_id[kCapacity];

    ASSERT_EQ(cudaMemcpy(actual_morton, d_morton.get(), kCapacity * sizeof(std::uint64_t), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(actual_particle_id, d_particle_id.get(), kCapacity * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);

    for (std::size_t i = 0; i < kCapacity; i++) {
        EXPECT_EQ(actual_morton[i], expected_morton[i])
            << "Morton code at sorted index " << i;
    }

    /*  Compare sorted Morton codes only. Particle IDs may appear in a different
        order for equal Morton codes because CPU and GPU sorting do not guarantee
        the same ordering of equivalent keys. The algorithm primarily relies on
        the Morton code ordering.
    */
}
