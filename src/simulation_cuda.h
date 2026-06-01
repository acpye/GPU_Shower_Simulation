#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace shower
{
    constexpr float kHeight = 2.0f;
    constexpr float kWidth = 1.0f;
    constexpr float kDepth = 1.0f;
    constexpr float kEmitterDiameter = 0.1f;
    constexpr float kGravity = -9.81f;
    constexpr float kMaxDt = 1.0f / 30.0f;
    constexpr float kCollisionCellSize = 0.02f;
    constexpr float kCollisionRadius = 0.0015f;

    enum class WallMode : int
    {
        Sticky = 0,
        Reflective = 1,
        Toroidal = 2,
    };

    enum class DisplayMode : int
    {
        Normal = 0,
        Thermal = 1,
        Mass = 2,
        Confetti = 3,
    };

    struct Particle
    {
        float position[3];
        float velocity[3];
        float temperature;
        float mass;
        int alive;
    };

    struct CellCoord
    {
        int x;
        int y;
        int z;
    };

    struct RenderVertex
    {
        float position[3];
        float colour[3];
    };

    struct SimulationParams
    {
        float dt;
        WallMode wall_mode;
        float cooling_factor;
        float speed_multiplier;
        std::uint64_t frame_seed;
    };

    class CudaSimulation
    {
    public:
        CudaSimulation(int particle_count, std::uint64_t seed);
        ~CudaSimulation();

        CudaSimulation(const CudaSimulation&) = delete;
        CudaSimulation& operator=(const CudaSimulation&) = delete;

        void reset(int particle_count, std::uint64_t seed);
        void step(const SimulationParams& params);
        void build_render_vertices(RenderVertex* vertices, int* vertex_count, DisplayMode display_mode, std::size_t render_stride) const;
        void copy_particles(std::vector<Particle>& out) const;

        int particle_count() const noexcept;
        int active_count() const noexcept;
        std::uint64_t floor_hits() const noexcept;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
}

using Particle = shower::Particle;
using RenderVertex = shower::RenderVertex;
using CellCoord = shower::CellCoord;
using SimulationParams = shower::SimulationParams;
using WallMode = shower::WallMode;
using DisplayMode = shower::DisplayMode;
using CudaSimulation = shower::CudaSimulation;