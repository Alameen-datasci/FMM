#include "morton_cpu_reference.hpp"


static inline std::uint64_t BitExpansionDevice(std::uint32_t v) {
    std::uint64_t x = v & 0x1FFFFF;
    x = (x | (x << 32)) & 0x1F00000000FFFFULL;
    x = (x | (x << 16)) & 0x1F0000FF0000FFULL;
    x = (x | (x << 8)) & 0x100F00F00F00F00FULL;
    x = (x | (x << 4)) & 0x10C30C30C30C30C3ULL;
    x = (x | (x << 2)) & 0x1249249249249249ULL;
    return x; 
}

static inline std::uint64_t MortonCodeDevice(
    std::uint32_t x, std::uint32_t y, std::uint32_t z
) {
    return BitExpansionDevice(x)
            | (BitExpansionDevice(y) << 1)
            | (BitExpansionDevice(z) << 2);
}

void morton_cpu(
    const double* pos_x, const double* pos_y, const double* pos_z,
    double xmin, double ymin, double zmin, double side,
    std::uint32_t resolution, std::size_t num_particles,
    std::uint64_t* morton, std::uint32_t* particle_id
) {
    const double inv_side = (side > 0.0) ? (1.0 / side) : 0.0;
    const std::uint32_t max_val = resolution - 1;

    std::vector<std::pair<std::uint64_t, std::uint32_t>> keyed_ids;
    keyed_ids.reserve(num_particles);

    for (std::size_t i = 0; i < num_particles; i++) {
        const double nx = (pos_x[i] - xmin) * inv_side * resolution;
        const double ny = (pos_y[i] - ymin) * inv_side * resolution;
        const double nz = (pos_z[i] - zmin) * inv_side * resolution;

        const std::uint32_t ux = static_cast<std::uint32_t>(fmin(fmax(nx, 0.0), static_cast<double>(max_val)));
        const std::uint32_t uy = static_cast<std::uint32_t>(fmin(fmax(ny, 0.0), static_cast<double>(max_val)));
        const std::uint32_t uz = static_cast<std::uint32_t>(fmin(fmax(nz, 0.0), static_cast<double>(max_val)));

        keyed_ids.emplace_back(
            morton[i] = MortonCodeDevice(ux, uy, uz),
            static_cast<std::uint32_t>(i)
        );
    }

    std::sort(keyed_ids.begin(), keyed_ids.end());

    for (std::size_t i = 0; i < num_particles; i++) {
        morton[i] = keyed_ids[i].first;
        particle_id[i] = keyed_ids[i].second;
    }
}