#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdint>
#include <limits>
#include "cuda_buffer.hpp"
#include "FMM_CUDA.hpp"


class MortonCudaTest : public ::testing::Test {
protected:
    static constexpr std::size_t kCapacity = 25;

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
            0.0, 0.0, 0.0, 1.0, 1, 0,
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
        0.0, 0.0, 0.0, 1.0, 2, 1,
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
            1.0, 1, 1, d_morton.get(), d_particle_id.get()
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
            1, 2, d_morton.get(), d_particle_id.get()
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
            0.0, 0.0, 0.0, 1.0, 1, num_part,
            d_morton.get(), d_particle_id.get()
        ),
        std::overflow_error
    );
}

TEST_F(MortonCudaTest, RejectsNullPointers) {
    EXPECT_THROW(
        computeMortonCodesCUDA(
            d_pos_x.get(), d_pos_y.get(), nullptr,
            0.0, 0.0, 0.0, 1.0, 1, 25,
            d_morton.get(), d_particle_id.get()
        ),
        std::invalid_argument
    );
}

TEST_F(MortonCudaTest, Sorts25ParticlesAndPreservesIds) {
    // =================== Pre-defined Arrays ===================
    const double x[25] = {
    0.625, 0.375, 0.125, 0.375, 0.125,
    0.375, 0.125, 0.375, 0.125, 0.875,
    0.625, 0.875, 0.625, 0.875, 0.625,
    0.875, 0.625, 0.375, 0.125, 0.375,
    0.125, 0.375, 0.125, 0.375, 0.125
    };

    const double y[25] = {
        0.625, 0.875, 0.875, 0.625, 0.625,
        0.875, 0.875, 0.625, 0.625, 0.375,
        0.375, 0.125, 0.125, 0.375, 0.375,
        0.125, 0.125, 0.375, 0.375, 0.125,
        0.125, 0.375, 0.375, 0.125, 0.125
    };

    const double z[25] = {
        0.125, 0.375, 0.375, 0.375, 0.375,
        0.125, 0.125, 0.125, 0.125, 0.375,
        0.375, 0.375, 0.375, 0.125, 0.125,
        0.125, 0.125, 0.375, 0.375, 0.375,
        0.375, 0.125, 0.125, 0.125, 0.125
    };

    // Expected output after sorting by Morton code:
    const std::uint64_t expected_morton[25] = {
        0,  1,  2,  3,  4,
        5,  6,  7,  8,  9,
        10, 11, 12, 13, 14,
        15, 16, 17, 18, 19,
        20, 21, 22, 23, 24
    };

    const std::uint32_t expected_particle_id[25] = {
        24, 23, 22, 21, 20,
        19, 18, 17, 16, 15,
        14, 13, 12, 11, 10,
        9,  8,  7,  6,  5,
        4,  3,  2,  1,  0
    };
    // ==========================================================

    ASSERT_EQ(cudaMemcpy(d_pos_x.get(), x, 25 * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_pos_y.get(), y, 25 * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_pos_z.get(), z, 25 * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

    computeMortonCodesCUDA(
        d_pos_x.get(), d_pos_y.get(), d_pos_z.get(),
        0.0, 0.0, 0.0, 1.0, 4, 25,
        d_morton.get(), d_particle_id.get()
    );

    std::uint64_t actual_morton[25];
    std::uint32_t actual_particle_id[25];

    ASSERT_EQ(
        cudaMemcpy(actual_morton, d_morton.get(), 25 * sizeof(std::uint64_t), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(actual_particle_id, d_particle_id.get(), 25 * sizeof(std::uint32_t), cudaMemcpyDeviceToHost),
        cudaSuccess
    );

    for (std::size_t i = 0; i < 25; i++) {
        EXPECT_EQ(actual_morton[i], expected_morton[i]) << "at sorted index " << i;
        EXPECT_EQ(actual_particle_id[i], expected_particle_id[i]) << "at sorted index " << i;
    }
}