#include "octree_cpu_reference.hpp"


namespace {
constexpr int kMortonBits = 63;
constexpr int kOctantBits = 3;
}

static inline int mortonOctantAtDepth(
    std::uint64_t code, int depth
) {
    const int shift = kMortonBits - kOctantBits * (depth + 1);
    return static_cast<int>((code >> shift) & 0x7ULL);
}

static inline int lowerBoundOctant(
    const std::uint64_t* morton,
    int begin, int end,
    int depth, int target_octant
) {
    while (begin < end) {
        const int mid = begin + (end - begin) / 2;
        if (mortonOctantAtDepth(morton[mid], depth) < target_octant) {
            begin = mid + 1;
        } else {
            end = mid;
        }
    }
    return begin;
}

void octree_cpu(
    const std::uint64_t* morton,
    std::size_t num_particles,
    int N_crit,
    int* node_start, int* node_count,
    int* child_idx, int* node_parent,
    int* out_total_nodes,
    std::vector<int>& out_level_bounds
) {
    const int root_start = 0;
    const int root_count = static_cast<int>(num_particles);
    const int root_parent = -1;

    node_start[0] = root_start;
    node_count[0] = root_count;
    node_parent[0] = root_parent;

    int level_start = 0;
    int nodes_in_level = 1;
    int total_nodes = 1;

    out_level_bounds.clear();
    out_level_bounds.push_back(0);

    const int max_depth = 21;

    for (int depth = 0; depth < max_depth && nodes_in_level > 0; depth++) {
        const int level_end = level_start + nodes_in_level;

        for (int node = level_start; node < level_end; node++) {
            if (node_count[node] <= N_crit) {
                child_idx[node] = -1;
                continue;
            }

            const int first_child = total_nodes;
            child_idx[node] = first_child;

            const int parent_begin = node_start[node];
            const int parent_end = parent_begin + node_count[node];

            int cursor = parent_begin;

            for (int octant = 0; octant < 8; octant++) {
                const int child = first_child + octant;
                const int next = (octant == 7)
                    ? parent_end
                    : lowerBoundOctant(morton, cursor, parent_end, depth, octant + 1);

                node_start[child] = cursor;
                node_count[child] = next - cursor;
                child_idx[child] = -1;
                node_parent[child] = node;
                cursor = next;
            }

            total_nodes += 8;
        }

        level_start = level_end;
        nodes_in_level = total_nodes - level_start;

        if (nodes_in_level > 0) {
            out_level_bounds.push_back(level_start);
        }
    }
    out_level_bounds.push_back(level_start + nodes_in_level);

    if (out_total_nodes != nullptr) {
        *out_total_nodes = total_nodes;
    }
}