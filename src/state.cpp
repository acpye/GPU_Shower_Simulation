#include "internal.h"

#include <algorithm>
#include <exception>
#include <iostream>
#include <stdexcept>

namespace shower
{
    AppState* g_app = nullptr;
    int g_window_width = 1024;
    int g_window_height = 720;

    AppState::AppState(int initial_particle_count)
        : simulation(initial_particle_count, kInitialSeed)
    {
    }

    void check_cuda(cudaError_t error, const char* what)
    {
        if (error != cudaSuccess)
        {
            std::cerr << what << ": " << cudaGetErrorString(error) << std::endl;
            std::terminate();
        }
    }

    void initialize_render_resources(AppState& app)
    {
        const std::size_t buffer_size = kMaxParticleCount * sizeof(RenderVertex);

        glGenBuffers(1, &app.render_vbo);
        glBindBuffer(GL_ARRAY_BUFFER, app.render_vbo);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(buffer_size), nullptr, GL_DYNAMIC_DRAW);
        glBindBuffer(GL_ARRAY_BUFFER, 0);

        check_cuda(cudaGraphicsGLRegisterBuffer(&app.render_resource, app.render_vbo, cudaGraphicsRegisterFlagsWriteDiscard), "cudaGraphicsGLRegisterBuffer(render_vbo)");
        check_cuda(cudaMalloc(&app.d_render_vertex_count, sizeof(int)), "cudaMalloc(render_vertex_count)");
    }

    void destroy_render_resources(AppState& app)
    {
        if (app.render_resource)
        {
            cudaGraphicsUnregisterResource(app.render_resource);
            app.render_resource = nullptr;
        }

        if (app.d_render_vertex_count)
        {
            cudaFree(app.d_render_vertex_count);
            app.d_render_vertex_count = nullptr;
        }

        if (app.render_vbo != 0)
        {
            glDeleteBuffers(1, &app.render_vbo);
            app.render_vbo = 0;
        }
    }
}
