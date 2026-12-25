#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>


void octree_cpu(
    const std::uint64_t* morton,
    std::size_t num_particles,
    int N_crit,
    int* node_start, int* node_count,
    int* child_idx, int* node_parent,
    int* out_total_nodes,
    std::vector<int>& out_level_bounds
);