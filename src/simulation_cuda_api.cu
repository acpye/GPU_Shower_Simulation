#include "common.h"
#include "collision.h"
#include "particle.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

namespace shower
{
    constexpr int kFixedPoolSize = 100000;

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
            check_cuda_sim(cudaFree(impl_->d_particles), "cudaFree(d_particles)");
            impl_->d_particles = nullptr;
        }
        if (impl_->d_particle_cells)
        {
            check_cuda_sim(cudaFree(impl_->d_particle_cells), "cudaFree(d_particle_cells)");
            impl_->d_particle_cells = nullptr;
        }
        if (impl_->d_cell_heads)
        {
            check_cuda_sim(cudaFree(impl_->d_cell_heads), "cudaFree(d_cell_heads)");
            impl_->d_cell_heads = nullptr;
        }
        if (impl_->d_next_indices)
        {
            check_cuda_sim(cudaFree(impl_->d_next_indices), "cudaFree(d_next_indices)");
            impl_->d_next_indices = nullptr;
        }
        if (impl_->d_claims)
        {
            check_cuda_sim(cudaFree(impl_->d_claims), "cudaFree(d_claims)");
            impl_->d_claims = nullptr;
        }
        if (impl_->d_active_count)
        {
            check_cuda_sim(cudaFree(impl_->d_active_count), "cudaFree(d_active_count)");
            impl_->d_active_count = nullptr;
        }
        if (impl_->d_floor_hits)
        {
            check_cuda_sim(cudaFree(impl_->d_floor_hits), "cudaFree(d_floor_hits)");
            impl_->d_floor_hits = nullptr;
        }

        const int requested_count = std::max(0, particle_count);
        const int pool_size = std::max(kFixedPoolSize, requested_count);
        impl_->particle_count = pool_size;
        impl_->target_count = requested_count;
        impl_->grid = make_grid_config(requested_count);
        impl_->cell_count = compute_cell_count(impl_->grid);
        impl_->cached_active_count = requested_count;
        impl_->cached_floor_hits = 0;

        std::vector<Particle> host_particles = init_particles_host(impl_->particle_count, seed);
        for (int i = impl_->target_count; i < impl_->particle_count; ++i)
        {
            host_particles[static_cast<std::size_t>(i)].alive = 0;
        }

        if (impl_->particle_count > 0)
        {
            check_cuda_sim(cudaMalloc(&impl_->d_particles, static_cast<std::size_t>(impl_->particle_count) * sizeof(Particle)), "cudaMalloc(d_particles)");
            check_cuda_sim(cudaMalloc(&impl_->d_particle_cells, static_cast<std::size_t>(impl_->particle_count) * sizeof(CellCoord)), "cudaMalloc(d_particle_cells)");
            check_cuda_sim(cudaMalloc(&impl_->d_next_indices, static_cast<std::size_t>(impl_->particle_count) * sizeof(int)), "cudaMalloc(d_next_indices)");
            check_cuda_sim(cudaMalloc(&impl_->d_claims, static_cast<std::size_t>(impl_->particle_count) * sizeof(int)), "cudaMalloc(d_claims)");
            check_cuda_sim(cudaMalloc(&impl_->d_active_count, sizeof(int)), "cudaMalloc(d_active_count)");
            check_cuda_sim(cudaMemcpy(impl_->d_particles, host_particles.data(), static_cast<std::size_t>(impl_->particle_count) * sizeof(Particle), cudaMemcpyHostToDevice), "cudaMemcpy(d_particles)");
            const int active_count = impl_->target_count;
            check_cuda_sim(cudaMemcpy(impl_->d_active_count, &active_count, sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy(active_count)");
        }

        check_cuda_sim(cudaMalloc(&impl_->d_cell_heads, static_cast<std::size_t>(impl_->cell_count) * sizeof(int)), "cudaMalloc(d_cell_heads)");
        check_cuda_sim(cudaMalloc(&impl_->d_floor_hits, sizeof(unsigned long long)), "cudaMalloc(d_floor_hits)");
        check_cuda_sim(cudaMemset(impl_->d_cell_heads, 0xFF, static_cast<std::size_t>(impl_->cell_count) * sizeof(int)), "cudaMemset(d_cell_heads)");
        const unsigned long long floor_hits = 0ull;
        check_cuda_sim(cudaMemcpy(impl_->d_floor_hits, &floor_hits, sizeof(unsigned long long), cudaMemcpyHostToDevice), "cudaMemcpy(floor_hits)");
    }

    void CudaSimulation::step(const SimulationParams& params)
    {
        if (!impl_ || impl_->particle_count <= 0 || params.dt <= 0.0f)
        {
            return;
        }

        const int threads = 256;
        const int blocks = (impl_->particle_count + threads - 1) / threads;

        check_cuda_sim(cudaMemset(impl_->d_claims, 0, static_cast<std::size_t>(impl_->particle_count) * sizeof(int)), "cudaMemset(d_claims)");
        check_cuda_sim(cudaMemset(impl_->d_cell_heads, 0xFF, static_cast<std::size_t>(impl_->cell_count) * sizeof(int)), "cudaMemset(d_cell_heads)");
        physics_kernel<<<blocks, threads>>>(impl_->d_particles, impl_->particle_count, impl_->grid, impl_->d_particle_cells, params, impl_->d_floor_hits, impl_->d_active_count, impl_->target_count);
        check_cuda_sim(cudaGetLastError(), "physics_kernel");

        build_grid_kernel<<<blocks, threads>>>(impl_->d_particles, impl_->d_particle_cells, impl_->particle_count, impl_->grid, impl_->d_cell_heads, impl_->d_next_indices);
        check_cuda_sim(cudaGetLastError(), "build_grid_kernel");

        collision_kernel<<<blocks, threads>>>(impl_->d_particles, impl_->d_particle_cells, impl_->particle_count, impl_->grid, impl_->d_cell_heads, impl_->d_next_indices, impl_->d_claims, impl_->d_active_count, params);
        check_cuda_sim(cudaGetLastError(), "collision_kernel");

        thermo_kernel<<<blocks, threads>>>(impl_->d_particles, impl_->particle_count, params);
        check_cuda_sim(cudaGetLastError(), "thermo_kernel");

        check_cuda_sim(cudaDeviceSynchronize(), "cudaDeviceSynchronize(step)");

        check_cuda_sim(cudaMemcpy(&impl_->cached_active_count, impl_->d_active_count, sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy(active_count host)");
        check_cuda_sim(cudaMemcpy(&impl_->cached_floor_hits, impl_->d_floor_hits, sizeof(unsigned long long), cudaMemcpyDeviceToHost), "cudaMemcpy(floor_hits host)");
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

        check_cuda_sim(cudaMemset(vertex_count, 0, sizeof(int)), "cudaMemset(render_vertex_count)");
        build_render_vertices_kernel<<<blocks, threads>>>(impl_->d_particles, impl_->particle_count, display_mode, safe_stride, vertices, vertex_count);
        check_cuda_sim(cudaGetLastError(), "build_render_vertices_kernel");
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

        check_cuda_sim(cudaMemcpy(out.data(), impl_->d_particles, static_cast<std::size_t>(impl_->particle_count) * sizeof(Particle), cudaMemcpyDeviceToHost), "cudaMemcpy(particles host)");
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