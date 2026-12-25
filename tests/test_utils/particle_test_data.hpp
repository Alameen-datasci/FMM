#pragma once

#include <cstdint>
#include <cstddef>
#include <random>


inline void generateParticleCoordinates(
    double* pos_x, double* pos_y, double* pos_z,
    std::size_t num_particles, std::uint32_t seed,
    double min_coord, double max_coord
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> coordinate(min_coord, max_coord);

    for (std::size_t i = 0; i < num_particles; i++) {
        pos_x[i] = coordinate(rng);
        pos_y[i] = coordinate(rng);
        pos_z[i] = coordinate(rng);
    }
}