#include "internal.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <numeric>

#include <GL/freeglut.h>
#include <imgui.h>
#include <imgui_impl_glut.h>
#include <imgui_impl_opengl3.h>

namespace shower
{
    void update_simulation(AppState& app, float frame_time_seconds)
    {
        const float dt = app.paused ? 0.0f : frame_time_seconds * app.speed_multiplier;

        app.frame_times.push_back(frame_time_seconds);
        if (app.frame_times.size() > 60)
        {
            app.frame_times.pop_front();
        }

        const float total_frame_time = std::accumulate(app.frame_times.begin(), app.frame_times.end(), 0.0f);
        const float average_frame_time = app.frame_times.empty() ? 0.0f : total_frame_time / static_cast<float>(app.frame_times.size());
        app.current_fps = average_frame_time > 0.0f ? 1.0f / average_frame_time : 0.0f;

        if (app.particle_count != app.previous_particle_count)
        {
            app.simulation.reset(app.particle_count, app.frame_seed++);
            app.previous_particle_count = app.particle_count;
            app.render_dirty = true;
        }

        app.render_stride = static_cast<std::size_t>(std::max(1, app.render_stride_ui));

        if (!app.paused && dt > 0.0f)
        {
            SimulationParams params{};
            params.dt = dt;
            params.wall_mode = app.wall_mode;
            params.cooling_factor = app.cooling_factor;
            params.speed_multiplier = app.speed_multiplier;
            params.frame_seed = app.frame_seed++;
            app.simulation.step(params);
            app.render_dirty = true;
        }

        if (app.display_mode != app.previous_display_mode || app.render_stride != app.previous_render_stride)
        {
            app.render_dirty = true;
            app.previous_display_mode = app.display_mode;
            app.previous_render_stride = app.render_stride;
        }

        if (app.render_dirty)
        {
            cudaGraphicsResource* resource = app.render_resource;
            check_cuda(cudaGraphicsMapResources(1, &resource, 0), "cudaGraphicsMapResources(render_vbo)");

            RenderVertex* d_vertices = nullptr;
            std::size_t mapped_size = 0;
            check_cuda(cudaGraphicsResourceGetMappedPointer(reinterpret_cast<void**>(&d_vertices), &mapped_size, resource), "cudaGraphicsResourceGetMappedPointer(render_vbo)");
            if (mapped_size < kMaxParticleCount * sizeof(RenderVertex))
            {
                std::cerr << "Mapped render buffer is smaller than expected" << std::endl;
                std::terminate();
            }

            app.simulation.build_render_vertices(d_vertices, app.d_render_vertex_count, app.display_mode, app.render_stride);
            check_cuda(cudaMemcpy(&app.render_vertex_count, app.d_render_vertex_count, sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy(render_vertex_count host)");
            check_cuda(cudaGraphicsUnmapResources(1, &resource, 0), "cudaGraphicsUnmapResources(render_vbo)");
            app.render_dirty = false;
        }
    }

    void on_display()
    {
        render_frame();
    }

    void on_reshape(int width, int height)
    {
        g_window_width = width;
        g_window_height = height;
    }

    void on_idle()
    {
        static int previous_time = glutGet(GLUT_ELAPSED_TIME);
        const int now = glutGet(GLUT_ELAPSED_TIME);
        const float frame_time_seconds = static_cast<float>(now - previous_time) / 1000.0f;
        previous_time = now;

        update_simulation(*g_app, frame_time_seconds);
        glutPostRedisplay();
    }

    void on_mouse_button(int button, int state, int x, int y)
    {
        ImGui::GetIO().MousePos = ImVec2(static_cast<float>(x), static_cast<float>(y));

        if (button == GLUT_LEFT_BUTTON)
        {
            ImGui::GetIO().MouseDown[0] = (state == GLUT_DOWN);
            if (!ImGui::GetIO().WantCaptureMouse)
            {
                g_app->camera.set_dragging(state == GLUT_DOWN);
            }
        }
        else if (button == GLUT_MIDDLE_BUTTON)
        {
            ImGui::GetIO().MouseDown[2] = (state == GLUT_DOWN);
        }
        else if (button == GLUT_RIGHT_BUTTON)
        {
            ImGui::GetIO().MouseDown[1] = (state == GLUT_DOWN);
        }

        g_app->camera.handle_cursor_moved(static_cast<float>(x), static_cast<float>(y));
    }

    void on_mouse_motion(int x, int y)
    {
        ImGui::GetIO().MousePos = ImVec2(static_cast<float>(x), static_cast<float>(y));

        if (!ImGui::GetIO().WantCaptureMouse)
        {
            g_app->camera.handle_cursor_moved(static_cast<float>(x), static_cast<float>(y));
        }
    }

    void on_mouse_wheel(int wheel, int direction, int x, int y)
    {
        (void)wheel;
        (void)x;
        (void)y;
        ImGui::GetIO().MouseWheel += static_cast<float>(direction);

        if (!ImGui::GetIO().WantCaptureMouse)
        {
            g_app->camera.handle_scroll(static_cast<float>(direction));
        }
    }

    void on_keyboard(unsigned char key, int, int)
    {
        if (key < 256)
        {
            ImGui::GetIO().KeysDown[key] = true;
            ImGui::GetIO().AddInputCharacter(static_cast<unsigned int>(key));
        }

        if (!ImGui::GetIO().WantCaptureKeyboard)
        {
            if (key == 27)
            {
                std::exit(0);
            }
        }
    }

    void on_keyboard_up(unsigned char key, int, int)
    {
        if (key < 256)
        {
            ImGui::GetIO().KeysDown[key] = false;
        }
    }
}
