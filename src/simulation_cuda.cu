#include "simulation_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace shower
{
    constexpr int kFixedPoolSize = 100000;

    constexpr float kMinCollisionCellSize = kCollisionRadius * 3.0f;
    constexpr float kMaxCollisionCellSize = kCollisionRadius * 8.0f;
    constexpr float kTargetParticlesPerCell = 0.04f;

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

    __host__ __device__ int clamp_int(int value, int lo, int hi)
    {
        return value < lo ? lo : (value > hi ? hi : value);
    }

    __host__ __device__ std::uint64_t hash_u64(std::uint64_t x)
    {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        x ^= x >> 33;
        return x;
    }

    __host__ __device__ float rand01(std::uint64_t seed)
    {
        const std::uint32_t v = static_cast<std::uint32_t>(hash_u64(seed) >> 40);
        return static_cast<float>(v) / static_cast<float>(1u << 24);
    }

    __host__ __device__ int flatten_cell(const GridConfig& grid, int x, int y, int z)
    {
        return (y * grid.dim_z + z) * grid.dim_x + x;
    }

    __host__ __device__ int cell_index(float coord, float origin, float cell_size, int dim)
    {
        const int idx = static_cast<int>(floorf((coord - origin) / cell_size));
        return clamp_int(idx, 0, dim - 1);
    }

    __host__ __device__ CellCoord particle_cell_coord(const GridConfig& grid, const Particle& particle)
    {
        CellCoord coord{};
        coord.x = cell_index(particle.position[0], grid.origin_x, grid.cell_size, grid.dim_x);
        coord.y = cell_index(particle.position[1], grid.origin_y, grid.cell_size, grid.dim_y);
        coord.z = cell_index(particle.position[2], grid.origin_z, grid.cell_size, grid.dim_z);
        return coord;
    }

    __host__ __device__ void respawn_particle(Particle& particle, std::uint64_t seed)
    {
        const float radius = kEmitterDiameter * 0.5f;
        const float r = radius * sqrtf(rand01(seed + 0x9e3779b9ull));
        const float a = rand01(seed + 0x7f4a7c15ull) * 6.28318530717958647692f;
        const float theta = rand01(seed + 0x165667b1ull) * 30.0f * 3.14159265358979323846f / 180.0f;
        const float phi = rand01(seed + 0xd3a2646cull) * 6.28318530717958647692f;
        const float speed = 2.5f;

        const float offset_x = r * cosf(a);
        const float offset_z = r * sinf(a);

        particle.velocity[0] = speed * sinf(theta) * cosf(phi);
        particle.velocity[1] = -speed * cosf(theta);
        particle.velocity[2] = speed * sinf(theta) * sinf(phi);

        const float sub_frame_fraction = rand01(seed + 0x8f1c4b2aull);
        const float dt = kMaxDt;
        particle.position[0] = offset_x + (particle.velocity[0] * dt * sub_frame_fraction);
        particle.position[1] = kHeight - 0.001f + (particle.velocity[1] * dt * sub_frame_fraction);
        particle.position[2] = offset_z + (particle.velocity[2] * dt * sub_frame_fraction);
        particle.temperature = 1.0f;
        particle.mass = 1.0f;
        particle.alive = 1;
    }

    __host__ __device__ RenderVertex make_render_vertex(const Particle& particle, DisplayMode display_mode, std::size_t particle_index)
    {
        RenderVertex vertex{};
        vertex.position[0] = particle.position[0];
        vertex.position[1] = particle.position[1];
        vertex.position[2] = particle.position[2];

        switch (display_mode)
        {
        case DisplayMode::Normal:
            vertex.colour[0] = 0.2f;
            vertex.colour[1] = 0.6f;
            vertex.colour[2] = 0.8f;
            break;
        case DisplayMode::Thermal:
        {
            const float t = fminf(fmaxf(particle.temperature, 0.0f), 1.0f);
            vertex.colour[0] = 0.25f + 0.75f * t;
            vertex.colour[1] = 0.2f + 0.65f * (1.0f - t);
            vertex.colour[2] = 0.35f + 0.55f * (1.0f - t);
            break;
        }
        case DisplayMode::Mass:
        {
            const float normalized = (particle.mass - 0.85f) / (1.15f - 0.85f);
            const float t = fminf(fmaxf(normalized, 0.0f), 1.0f);
            vertex.colour[0] = 0.05f + 0.45f * t;
            vertex.colour[1] = 0.2f + 0.8f * t;
            vertex.colour[2] = 0.05f * (1.0f - t);
            break;
        }
        case DisplayMode::Confetti:
        {
            const float palette[5][3] =
            {
                {0.0f, 0.2f, 0.6f},
                {0.25f, 0.6f, 0.8f},
                {0.2f, 0.8f, 0.4f},
                {0.6f, 0.65f, 0.2f},
                {1.0f, 0.2f, 0.0f},
            };
            const std::size_t idx = particle_index % 5u;
            vertex.colour[0] = palette[idx][0];
            vertex.colour[1] = palette[idx][1];
            vertex.colour[2] = palette[idx][2];
            break;
        }
        }

        return vertex;
    }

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

    __device__ void merge_particles(Particle& first, Particle& second, int* active_count, std::uint64_t frame_seed, int second_index)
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

    __global__ void build_grid_kernel
    (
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

    __global__ void collision_kernel
    (
        Particle* particles,
        const CellCoord* particle_cells,
        int particle_count,
        GridConfig grid,
        const int* cell_heads,
        const int* next_indices,
        int* claims,
        int* active_count,
        SimulationParams params
    )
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

                        merge_particles(particles[index], particles[candidate], active_count, params.frame_seed, candidate);
                    }
                }
            }
        }
    }

    __global__ void thermo_kernel
    (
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

    void check_cuda(cudaError_t error, const char* what)
    {
        if (error != cudaSuccess)
        {
            std::cerr << what << ": " << cudaGetErrorString(error) << std::endl;
            std::terminate();
        }
    }

    std::vector<Particle> init_particles_host(int count, std::uint64_t seed)
    {
        std::vector<Particle> particles;
        particles.reserve(static_cast<std::size_t>(count));

        for (int i = 0; i < count; ++i)
        {
            const std::uint64_t base = seed ^ static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ull;
            const float radius = kEmitterDiameter * 0.5f;
            const float r = radius * std::sqrt(rand01(base + 0x10ull));
            const float angle = rand01(base + 0x11ull) * 6.28318530717958647692f;
            const float px = r * std::cos(angle);
            const float pz = r * std::sin(angle);
            const float theta = rand01(base + 0x12ull) * 30.0f * 3.14159265358979323846f / 180.0f;
            const float phi = rand01(base + 0x13ull) * 6.28318530717958647692f;
            const float sx = 2.5f * std::sin(theta) * std::cos(phi);
            const float sy = -2.5f * std::cos(theta);
            const float sz = 2.5f * std::sin(theta) * std::sin(phi);
            const float sub_frame_fraction = rand01(base + 0x14ull);

            Particle particle{};
            particle.position[0] = px + (sx * kMaxDt * sub_frame_fraction);
            particle.position[1] = kHeight - 0.001f + (sy * kMaxDt * sub_frame_fraction);
            particle.position[2] = pz + (sz * kMaxDt * sub_frame_fraction);
            particle.velocity[0] = sx;
            particle.velocity[1] = sy;
            particle.velocity[2] = sz;
            particle.temperature = 1.0f;
            particle.mass = 1.0f;
            particle.alive = 1;
            particles.push_back(particle);
        }

        return particles;
    }

    struct CudaSimulation::Impl
    {
        int particle_count = 0;
        int target_count = 0;
        GridConfig grid = make_grid_config(0);
        int cell_count = compute_cell_count(grid);
        Particle* d_particles = nullptr;
        CellCoord* d_particle_cells = nullptr;
        int* d_cell_heads = nullptr;
        int* d_next_indices = nullptr;
        int* d_claims = nullptr;
        int* d_active_count = nullptr;
        unsigned long long* d_floor_hits = nullptr;
        int cached_active_count = 0;
        std::uint64_t cached_floor_hits = 0;
    };

    CudaSimulation::CudaSimulation(int particle_count, std::uint64_t seed)
        : impl_(std::make_unique<Impl>())
    {
        reset(particle_count, seed);
    }

    CudaSimulation::~CudaSimulation() = default;

    void CudaSimulation::reset(int particle_count, std::uint64_t seed)
    {
        if (!impl_)
        {
            impl_ = std::make_unique<Impl>();
        }

        if (impl_->d_particles)
        {
            check_cuda(cudaFree(impl_->d_particles), "cudaFree(d_particles)");
            impl_->d_particles = nullptr;
        }
        if (impl_->d_particle_cells)
        {
            check_cuda(cudaFree(impl_->d_particle_cells), "cudaFree(d_particle_cells)");
            impl_->d_particle_cells = nullptr;
        }
        if (impl_->d_cell_heads)
        {
            check_cuda(cudaFree(impl_->d_cell_heads), "cudaFree(d_cell_heads)");
            impl_->d_cell_heads = nullptr;
        }
        if (impl_->d_next_indices)
        {
            check_cuda(cudaFree(impl_->d_next_indices), "cudaFree(d_next_indices)");
            impl_->d_next_indices = nullptr;
        }
        if (impl_->d_claims)
        {
            check_cuda(cudaFree(impl_->d_claims), "cudaFree(d_claims)");
            impl_->d_claims = nullptr;
        }
        if (impl_->d_active_count)
        {
            check_cuda(cudaFree(impl_->d_active_count), "cudaFree(d_active_count)");
            impl_->d_active_count = nullptr;
        }
        if (impl_->d_floor_hits)
        {
            check_cuda(cudaFree(impl_->d_floor_hits), "cudaFree(d_floor_hits)");
            impl_->d_floor_hits = nullptr;
        }

        const int pool_size = std::max(kFixedPoolSize, std::max(0, particle_count));
        impl_->particle_count = pool_size;
        impl_->target_count = std::max(0, particle_count);
        impl_->grid = make_grid_config(impl_->target_count);
        impl_->cell_count = compute_cell_count(impl_->grid);
        impl_->cached_active_count = impl_->target_count;
        impl_->cached_floor_hits = 0;

        std::vector<Particle> host_particles = init_particles_host(impl_->particle_count, seed);

        for (int i = impl_->target_count; i < impl_->particle_count; ++i)
        {
            host_particles[static_cast<std::size_t>(i)].alive = 0;
        }

        if (impl_->particle_count > 0)
        {
            check_cuda(cudaMalloc(&impl_->d_particles, static_cast<std::size_t>(impl_->particle_count) * sizeof(Particle)), "cudaMalloc(d_particles)");
            check_cuda(cudaMalloc(&impl_->d_particle_cells, static_cast<std::size_t>(impl_->particle_count) * sizeof(CellCoord)), "cudaMalloc(d_particle_cells)");
            check_cuda(cudaMalloc(&impl_->d_next_indices, static_cast<std::size_t>(impl_->particle_count) * sizeof(int)), "cudaMalloc(d_next_indices)");
            check_cuda(cudaMalloc(&impl_->d_claims, static_cast<std::size_t>(impl_->particle_count) * sizeof(int)), "cudaMalloc(d_claims)");
            check_cuda(cudaMalloc(&impl_->d_active_count, sizeof(int)), "cudaMalloc(d_active_count)");
            check_cuda(cudaMemcpy(impl_->d_particles, host_particles.data(), static_cast<std::size_t>(impl_->particle_count) * sizeof(Particle), cudaMemcpyHostToDevice), "cudaMemcpy(d_particles)");
            const int active_count = impl_->target_count;
            check_cuda(cudaMemcpy(impl_->d_active_count, &active_count, sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy(active_count)");
        }

        check_cuda(cudaMalloc(&impl_->d_cell_heads, static_cast<std::size_t>(impl_->cell_count) * sizeof(int)), "cudaMalloc(d_cell_heads)");
        check_cuda(cudaMalloc(&impl_->d_floor_hits, sizeof(unsigned long long)), "cudaMalloc(d_floor_hits)");
        check_cuda(cudaMemset(impl_->d_cell_heads, 0xFF, static_cast<std::size_t>(impl_->cell_count) * sizeof(int)), "cudaMemset(d_cell_heads)");
        const unsigned long long floor_hits = 0ull;
        check_cuda(cudaMemcpy(impl_->d_floor_hits, &floor_hits, sizeof(unsigned long long), cudaMemcpyHostToDevice), "cudaMemcpy(floor_hits)");
    }

    void CudaSimulation::step(const SimulationParams& params)
    {
        if (!impl_ || impl_->particle_count <= 0 || params.dt <= 0.0f)
        {
            return;
        }

        const int threads = 256;
        const int blocks = (impl_->particle_count + threads - 1) / threads;

        check_cuda(cudaMemset(impl_->d_claims, 0, static_cast<std::size_t>(impl_->particle_count) * sizeof(int)), "cudaMemset(d_claims)");
        check_cuda(cudaMemset(impl_->d_cell_heads, 0xFF, static_cast<std::size_t>(impl_->cell_count) * sizeof(int)), "cudaMemset(d_cell_heads)");
        physics_kernel<<<blocks, threads>>>(impl_->d_particles, impl_->particle_count, impl_->grid, impl_->d_particle_cells, params, impl_->d_floor_hits, impl_->d_active_count, impl_->target_count);
        check_cuda(cudaGetLastError(), "physics_kernel");

        build_grid_kernel<<<blocks, threads>>>(impl_->d_particles, impl_->d_particle_cells, impl_->particle_count, impl_->grid, impl_->d_cell_heads, impl_->d_next_indices);
        check_cuda(cudaGetLastError(), "build_grid_kernel");

        collision_kernel<<<blocks, threads>>>(impl_->d_particles, impl_->d_particle_cells, impl_->particle_count, impl_->grid, impl_->d_cell_heads, impl_->d_next_indices, impl_->d_claims, impl_->d_active_count, params);
        check_cuda(cudaGetLastError(), "collision_kernel");

        thermo_kernel<<<blocks, threads>>>(impl_->d_particles, impl_->particle_count, params);
        check_cuda(cudaGetLastError(), "thermo_kernel");

        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(step)");

        check_cuda(cudaMemcpy(&impl_->cached_active_count, impl_->d_active_count, sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy(active_count host)");
        check_cuda(cudaMemcpy(&impl_->cached_floor_hits, impl_->d_floor_hits, sizeof(unsigned long long), cudaMemcpyDeviceToHost), "cudaMemcpy(floor_hits host)");
    }

    void CudaSimulation::build_render_vertices(RenderVertex* vertices, int* vertex_count, DisplayMode display_mode, std::size_t render_stride) const
    {
        if (!impl_ || impl_->particle_count <= 0)
        {
            return;
        }

        const std::size_t safe_stride = std::max<std::size_t>(1, render_stride);
        const int threads = 256;
        const int blocks = (impl_->particle_count + threads - 1) / threads;

        check_cuda(cudaMemset(vertex_count, 0, sizeof(int)), "cudaMemset(render_vertex_count)");
        build_render_vertices_kernel<<<blocks, threads>>>(impl_->d_particles, impl_->particle_count, display_mode, safe_stride, vertices, vertex_count);
        check_cuda(cudaGetLastError(), "build_render_vertices_kernel");
    }

    void CudaSimulation::copy_particles(std::vector<Particle>& out) const
    {
        if (!impl_)
        {
            out.clear();
            return;
        }

        out.resize(static_cast<std::size_t>(impl_->particle_count));
        if (impl_->particle_count <= 0)
        {
            return;
        }

        check_cuda(cudaMemcpy(out.data(), impl_->d_particles, static_cast<std::size_t>(impl_->particle_count) * sizeof(Particle), cudaMemcpyDeviceToHost), "cudaMemcpy(particles host)");
    }

    int CudaSimulation::particle_count() const noexcept
    {
        return impl_ ? impl_->target_count : 0;
    }

    int CudaSimulation::active_count() const noexcept
    {
        return impl_ ? impl_->cached_active_count : 0;
    }

    std::uint64_t CudaSimulation::floor_hits() const noexcept
    {
        return impl_ ? impl_->cached_floor_hits : 0ull;
    }
}