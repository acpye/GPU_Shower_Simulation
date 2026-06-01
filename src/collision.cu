#include "collision.h"

#include <cmath>
#include <cstdint>

namespace shower
{
    namespace
    {
    __device__ bool try_claim_particle(int* claims, int index)
    {
        return atomicCAS(&claims[index], 0, 1) == 0;
    }

    __device__ void release_particle_claim(int* claims, int index)
    {
        atomicExch(&claims[index], 0);
    }

    __device__ bool try_claim_pair(int* claims, int first, int second)
    {
        const int a = first < second ? first : second;
        const int b = first < second ? second : first;

        if (!try_claim_particle(claims, a))
        {
            return false;
        }

        if (!try_claim_particle(claims, b))
        {
            release_particle_claim(claims, a);
            return false;
        }

        return true;
    }

    __device__ void merge_particles(Particle& first, Particle& second, std::uint64_t frame_seed, int second_index)
    {
        const float m0 = first.mass;
        const float m1 = second.mass;
        const float mnew = m0 + m1;

        const bool first_gliding = fabsf(first.velocity[0]) <= 1e-6f && fabsf(first.velocity[2]) <= 1e-6f;
        const bool second_gliding = fabsf(second.velocity[0]) <= 1e-6f && fabsf(second.velocity[2]) <= 1e-6f;

        if (first_gliding || second_gliding)
        {
            const float vy = (m0 * first.velocity[1] + m1 * second.velocity[1]) / mnew;
            first.velocity[0] = 0.0f;
            first.velocity[1] = vy;
            first.velocity[2] = 0.0f;
        }
        else
        {
            first.velocity[0] = (m0 * first.velocity[0] + m1 * second.velocity[0]) / mnew;
            first.velocity[1] = (m0 * first.velocity[1] + m1 * second.velocity[1]) / mnew;
            first.velocity[2] = (m0 * first.velocity[2] + m1 * second.velocity[2]) / mnew;
        }

        first.mass = mnew;
        first.temperature = (m0 * first.temperature + m1 * second.temperature) / mnew;
        const std::uint64_t seed = frame_seed ^ (static_cast<std::uint64_t>(second_index) * 0x9e3779b97f4a7c15ull);
        respawn_particle(second, seed);
    }
    }

    __global__ void physics_kernel(
        Particle* particles,
        int particle_count,
        GridConfig grid,
        CellCoord* particle_cells,
        SimulationParams params,
        unsigned long long* floor_hits,
        int* active_count,
        int target_active_count)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= particle_count)
        {
            return;
        }

        Particle& particle = particles[index];
        if (!particle.alive)
        {
            int old = atomicAdd(active_count, 0);
            while (old < target_active_count)
            {
                const int prev = atomicCAS(active_count, old, old + 1);
                if (prev == old)
                {
                    respawn_particle(particle, params.frame_seed ^ static_cast<std::uint64_t>(index));
                    break;
                }
                old = prev;
            }
            return;
        }

        particle.velocity[1] += kGravity * params.dt;
        particle.position[0] += particle.velocity[0] * params.dt;
        particle.position[1] += particle.velocity[1] * params.dt;
        particle.position[2] += particle.velocity[2] * params.dt;

        const float hx = kWidth * 0.5f;
        const float hz = kDepth * 0.5f;

        switch (params.wall_mode)
        {
        case WallMode::Sticky:
            if (particle.position[0] <= -hx)
            {
                particle.position[0] = -hx;
                particle.velocity[0] = 0.0f;
                particle.velocity[2] = 0.0f;
            }
            else if (particle.position[0] >= hx)
            {
                particle.position[0] = hx;
                particle.velocity[0] = 0.0f;
                particle.velocity[2] = 0.0f;
            }

            if (particle.position[2] <= -hz)
            {
                particle.position[2] = -hz;
                particle.velocity[0] = 0.0f;
                particle.velocity[2] = 0.0f;
            }
            else if (particle.position[2] >= hz)
            {
                particle.position[2] = hz;
                particle.velocity[0] = 0.0f;
                particle.velocity[2] = 0.0f;
            }
            break;

        case WallMode::Reflective:
            if (particle.position[0] < -hx)
            {
                particle.position[0] = -hx;
                particle.velocity[0] = fabsf(particle.velocity[0]);
            }
            else if (particle.position[0] > hx)
            {
                particle.position[0] = hx;
                particle.velocity[0] = -fabsf(particle.velocity[0]);
            }

            if (particle.position[2] < -hz)
            {
                particle.position[2] = -hz;
                particle.velocity[2] = fabsf(particle.velocity[2]);
            }
            else if (particle.position[2] > hz)
            {
                particle.position[2] = hz;
                particle.velocity[2] = -fabsf(particle.velocity[2]);
            }
            break;

        case WallMode::Toroidal:
            if (particle.position[0] < -hx)
            {
                particle.position[0] += kWidth;
            }
            else if (particle.position[0] > hx)
            {
                particle.position[0] -= kWidth;
            }

            if (particle.position[2] < -hz)
            {
                particle.position[2] += kDepth;
            }
            else if (particle.position[2] > hz)
            {
                particle.position[2] -= kDepth;
            }
            break;
        }

        if (particle.position[1] <= 0.0f)
        {
            atomicAdd(floor_hits, 1ull);
            respawn_particle(particle, params.frame_seed ^ (static_cast<std::uint64_t>(index) + 0x9e3779b9ull));
        }

        particle_cells[index] = particle_cell_coord(grid, particle);
    }

    __global__ void build_grid_kernel(
        const Particle* particles,
        const CellCoord* particle_cells,
        int particle_count,
        GridConfig grid,
        int* cell_heads,
        int* next_indices)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= particle_count)
        {
            return;
        }

        if (!particles[index].alive)
        {
            next_indices[index] = -1;
            return;
        }

        const CellCoord coord = particle_cells[index];
        const int cell = flatten_cell(grid, coord.x, coord.y, coord.z);
        const int previous_head = atomicExch(&cell_heads[cell], index);
        next_indices[index] = previous_head;
    }

    __global__ void collision_kernel(
        Particle* particles,
        const CellCoord* particle_cells,
        int particle_count,
        GridConfig grid,
        const int* cell_heads,
        const int* next_indices,
        int* claims,
        int* active_count,
        SimulationParams params)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= particle_count)
        {
            return;
        }

        if (!particles[index].alive)
        {
            return;
        }

        const CellCoord coord = particle_cells[index];
        const float self_x = particles[index].position[0];
        const float self_y = particles[index].position[1];
        const float self_z = particles[index].position[2];
        const int neighbor_span = max(1, static_cast<int>(ceilf(kCollisionRadius / grid.cell_size)));
        const float radius_sq = kCollisionRadius * kCollisionRadius;

        for (int dx = -neighbor_span; dx <= neighbor_span; ++dx)
        {
            for (int dy = -neighbor_span; dy <= neighbor_span; ++dy)
            {
                for (int dz = -neighbor_span; dz <= neighbor_span; ++dz)
                {
                    const bool same_cell = (dx == 0 && dy == 0 && dz == 0);
                    const bool forward_neighbor = (dx > 0) || (dx == 0 && dy > 0) || (dx == 0 && dy == 0 && dz > 0);
                    if (!same_cell && !forward_neighbor)
                    {
                        continue;
                    }

                    const int nx = coord.x + dx;
                    const int ny = coord.y + dy;
                    const int nz = coord.z + dz;
                    if (nx < 0 || ny < 0 || nz < 0 || nx >= grid.dim_x || ny >= grid.dim_y || nz >= grid.dim_z)
                    {
                        continue;
                    }

                    const int cell = flatten_cell(grid, nx, ny, nz);
                    for (int candidate = cell_heads[cell]; candidate != -1; candidate = next_indices[candidate])
                    {
                        if (same_cell && candidate <= index)
                        {
                            continue;
                        }

                        if (!particles[candidate].alive)
                        {
                            continue;
                        }

                        if (!particles[index].alive)
                        {
                            return;
                        }

                        const float dxp = self_x - particles[candidate].position[0];
                        if (fabsf(dxp) > kCollisionRadius)
                        {
                            continue;
                        }

                        const float dyp = self_y - particles[candidate].position[1];
                        if (fabsf(dyp) > kCollisionRadius)
                        {
                            continue;
                        }

                        const float dzp = self_z - particles[candidate].position[2];
                        if (fabsf(dzp) > kCollisionRadius)
                        {
                            continue;
                        }

                        const float dist_sq = dxp * dxp + dyp * dyp + dzp * dzp;
                        if (dist_sq > radius_sq)
                        {
                            continue;
                        }

                        if (claims[index] != 0 || claims[candidate] != 0)
                        {
                            continue;
                        }

                        if (!try_claim_pair(claims, index, candidate))
                        {
                            continue;
                        }

                        merge_particles(particles[index], particles[candidate], params.frame_seed, candidate);
                    }
                }
            }
        }
    }

    __global__ void thermo_kernel(
        Particle* particles,
        int particle_count,
        SimulationParams params)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= particle_count)
        {
            return;
        }

        Particle& particle = particles[index];
        if (particle.alive)
        {
            const float cooling_amount = (params.dt * params.cooling_factor) / fmaxf(particle.mass, 0.01f);
            particle.temperature = fmaxf(0.0f, particle.temperature - cooling_amount);
        }
    }

    __global__ void build_render_vertices_kernel(
        const Particle* particles,
        int particle_count,
        DisplayMode display_mode,
        std::size_t render_stride,
        RenderVertex* vertices,
        int* vertex_count)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= particle_count)
        {
            return;
        }

        const Particle& particle = particles[index];
        if (!particle.alive || (static_cast<std::size_t>(index) % render_stride) != 0)
        {
            return;
        }

        const int out_index = atomicAdd(vertex_count, 1);
        vertices[out_index] = make_render_vertex(particle, display_mode, static_cast<std::size_t>(index));
    }
}
