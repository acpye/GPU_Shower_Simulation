#pragma once

#include "common.h"
#include "particle.h"

#include <cstddef>

namespace shower
{
    __global__ void physics_kernel(
        Particle* particles,
        int particle_count,
        GridConfig grid,
        CellCoord* particle_cells,
        SimulationParams params,
        unsigned long long* floor_hits,
        int* active_count,
        int target_active_count);

    __global__ void build_grid_kernel(
        const Particle* particles,
        const CellCoord* particle_cells,
        int particle_count,
        GridConfig grid,
        int* cell_heads,
        int* next_indices);

    __global__ void collision_kernel(
        Particle* particles,
        const CellCoord* particle_cells,
        int particle_count,
        GridConfig grid,
        const int* cell_heads,
        const int* next_indices,
        int* claims,
        int* active_count,
        SimulationParams params);

    __global__ void thermo_kernel(
        Particle* particles,
        int particle_count,
        SimulationParams params);

    __global__ void build_render_vertices_kernel(
        const Particle* particles,
        int particle_count,
        DisplayMode display_mode,
        std::size_t render_stride,
        RenderVertex* vertices,
        int* vertex_count);
}
