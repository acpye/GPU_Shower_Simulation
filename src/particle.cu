#include "particle.h"

#include <cmath>

namespace shower
{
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
}
