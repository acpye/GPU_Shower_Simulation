#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iostream>

namespace shower
{
    constexpr float kMinCollisionCellSize = kCollisionRadius * 3.0f;
    constexpr float kMaxCollisionCellSize = kCollisionRadius * 8.0f;
    constexpr float kTargetParticlesPerCell = 0.04f;

    void check_cuda_sim(cudaError_t error, const char* what)
    {
        if (error != cudaSuccess)
        {
            std::cerr << what << ": " << cudaGetErrorString(error) << std::endl;
            std::terminate();
        }
    }

    float compute_collision_cell_size(int particle_count)
    {
        if (particle_count <= 0)
        {
            return kMaxCollisionCellSize;
        }

        const float domain_volume = kWidth * kHeight * kDepth;
        const float desired_cells = fmaxf(1.0f, static_cast<float>(particle_count) / kTargetParticlesPerCell);
        const float adaptive_size = cbrtf(domain_volume / desired_cells);
        return fminf(kMaxCollisionCellSize, fmaxf(kMinCollisionCellSize, adaptive_size));
    }

    GridConfig make_grid_config(int particle_count)
    {
        GridConfig grid{};
        grid.cell_size = compute_collision_cell_size(particle_count);
        grid.dim_x = std::max(1, static_cast<int>(std::ceil(kWidth / grid.cell_size)));
        grid.dim_y = std::max(1, static_cast<int>(std::ceil(kHeight / grid.cell_size)));
        grid.dim_z = std::max(1, static_cast<int>(std::ceil(kDepth / grid.cell_size)));
        grid.origin_x = -kWidth * 0.5f;
        grid.origin_y = 0.0f;
        grid.origin_z = -kDepth * 0.5f;
        return grid;
    }

    int compute_cell_count(const GridConfig& grid)
    {
        return grid.dim_x * grid.dim_y * grid.dim_z;
    }
}
