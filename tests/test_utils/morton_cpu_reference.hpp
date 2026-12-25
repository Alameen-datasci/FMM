#pragma once

#include <cstdint>
#include <limits>
#include <algorithm>
#include <vector>
#include <utility>
#include <cmath>

void morton_cpu(
    const double* pos_x, const double* pos_y, const double* pos_z,
    double xmin, double ymin, double zmin, double side,
    std::uint32_t resolution, std::size_t num_particles,
    std::uint64_t* morton, std::uint32_t* particle_id
);