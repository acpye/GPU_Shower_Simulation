#pragma once

#include "common.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shower
{
    __host__ __device__ inline std::uint64_t hash_u64(std::uint64_t x)
    {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        x ^= x >> 33;
        return x;
    }

    __host__ __device__ inline float rand01(std::uint64_t seed)
    {
        const std::uint32_t v = static_cast<std::uint32_t>(hash_u64(seed) >> 40);
        return static_cast<float>(v) / static_cast<float>(1u << 24);
    }

    __host__ __device__ inline void respawn_particle(Particle& particle, std::uint64_t seed)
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

    __host__ __device__ inline RenderVertex make_render_vertex(const Particle& particle, DisplayMode display_mode, std::size_t particle_index)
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
    std::vector<Particle> init_particles_host(int count, std::uint64_t seed);
}
