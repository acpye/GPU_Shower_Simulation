#pragma once

#include "simulation_cuda.h"

#include <cuda_runtime.h>

#include <cmath>

namespace shower
{
    struct GridConfig
    {
        float cell_size;
        int dim_x;
        int dim_y;
        int dim_z;
        float origin_x;
        float origin_y;
        float origin_z;
    };

    __host__ __device__ inline int clamp_int(int value, int lo, int hi)
    {
        return value < lo ? lo : (value > hi ? hi : value);
    }

    __host__ __device__ inline int flatten_cell(const GridConfig& grid, int x, int y, int z)
    {
        return (y * grid.dim_z + z) * grid.dim_x + x;
    }

    __host__ __device__ inline int cell_index(float coord, float origin, float cell_size, int dim)
    {
        const int idx = static_cast<int>(floorf((coord - origin) / cell_size));
        return clamp_int(idx, 0, dim - 1);
    }

    __host__ __device__ inline CellCoord particle_cell_coord(const GridConfig& grid, const Particle& particle)
    {
        CellCoord coord{};
        coord.x = cell_index(particle.position[0], grid.origin_x, grid.cell_size, grid.dim_x);
        coord.y = cell_index(particle.position[1], grid.origin_y, grid.cell_size, grid.dim_y);
        coord.z = cell_index(particle.position[2], grid.origin_z, grid.cell_size, grid.dim_z);
        return coord;
    }

    void check_cuda_sim(cudaError_t error, const char* what);
    float compute_collision_cell_size(int particle_count);
    GridConfig make_grid_config(int particle_count);
    int compute_cell_count(const GridConfig& grid);
}
