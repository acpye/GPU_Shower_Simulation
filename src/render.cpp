#include "internal.h"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <iostream>
#include <numeric>

#include <GL/freeglut.h>
#include <imgui.h>
#include <imgui_impl_glut.h>
#include <imgui_impl_opengl3.h>

namespace shower
{
    void draw_box_wireframe()
    {
        const float hx = shower::kWidth * 0.5f;
        const float hz = shower::kDepth * 0.5f;
        const float y0 = 0.0f;
        const float y1 = shower::kHeight;

        const float corners[8][3] =
        {
            {-hx, y0, -hz},
            {hx, y0, -hz},
            {hx, y0, hz},
            {-hx, y0, hz},
            {-hx, y1, -hz},
            {hx, y1, -hz},
            {hx, y1, hz},
            {-hx, y1, hz},
        };

        const int edges[12][2] =
        {
            {0, 1},
            {1, 2},
            {2, 3},
            {3, 0},
            {4, 5},
            {5, 6},
            {6, 7},
            {7, 4},
            {0, 4},
            {1, 5},
            {2, 6},
            {3, 7},
        };

        glColor3f(0.55f, 0.8f, 0.95f);
        glLineWidth(2.0f);
        glBegin(GL_LINES);
        for (const auto& edge : edges)
        {
            glVertex3fv(corners[edge[0]]);
            glVertex3fv(corners[edge[1]]);
        }
        glEnd();
    }

    void draw_emitter_circle()
    {
        const float radius = shower::kEmitterDiameter * 0.5f;
        const float y = shower::kHeight;

        glColor3f(1.0f, 0.55f, 0.2f);
        glLineWidth(3.0f);
        glBegin(GL_LINE_LOOP);
        for (int i = 0; i < kCircleSegments; ++i)
        {
            const float t = static_cast<float>(i) / static_cast<float>(kCircleSegments);
            const float angle = t * 6.28318530717958647692f;
            const float x = radius * std::cos(angle);
            const float z = radius * std::sin(angle);
            glVertex3f(x, y, z);
        }
        glEnd();
    }

    void draw_particles(const AppState& app)
    {
        if (app.render_vertex_count <= 0)
        {
            return;
        }

        glBindBuffer(GL_ARRAY_BUFFER, app.render_vbo);
        glEnableClientState(GL_VERTEX_ARRAY);
        glEnableClientState(GL_COLOR_ARRAY);
        glVertexPointer(3, GL_FLOAT, sizeof(RenderVertex), reinterpret_cast<const GLvoid*>(offsetof(RenderVertex, position)));
        glColorPointer(3, GL_FLOAT, sizeof(RenderVertex), reinterpret_cast<const GLvoid*>(offsetof(RenderVertex, colour)));
        glPointSize(2.5f);
        glDrawArrays(GL_POINTS, 0, app.render_vertex_count);
        glDisableClientState(GL_COLOR_ARRAY);
        glDisableClientState(GL_VERTEX_ARRAY);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
    }

    void render_frame()
    {
        AppState& app = *g_app;

        const int width = std::max(1, g_window_width);
        const int height = std::max(1, g_window_height);
        const float aspect = static_cast<float>(width) / static_cast<float>(height);

        glViewport(0, 0, width, height);
        glClearColor(0.02f, 0.03f, 0.05f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        gluPerspective(60.0, aspect, 0.05, 50.0);

        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();
        app.camera.apply();

        draw_box_wireframe();
        draw_emitter_circle();
        draw_particles(app);

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGLUT_NewFrame();
        ImGui::GetIO().DisplaySize = ImVec2(static_cast<float>(std::max(1, width)), static_cast<float>(std::max(1, height)));
        ImGui::NewFrame();

        const unsigned long long active_count = static_cast<unsigned long long>(app.simulation.active_count());
        const unsigned long long floor_hits = app.simulation.floor_hits();

        ImGui::SetNextWindowPos(ImVec2(16.0f, 16.0f), ImGuiCond_Once);
        ImGui::SetNextWindowSize(ImVec2(340.0f, 260.0f), ImGuiCond_Once);
        ImGui::Begin("Simulation");
        ImGui::Text("FPS: %.1f", app.current_fps);
        ImGui::Text("Active particles: %llu", active_count);
        ImGui::Text("Floor hits: %llu", floor_hits);
        ImGui::Checkbox("Paused", &app.paused);
        ImGui::SliderFloat("Speed", &app.speed_multiplier, 0.0f, 2.0f);
        ImGui::SliderFloat("Cooling factor", &app.cooling_factor, 0.0f, 3.0f);
        ImGui::SliderInt("Render stride", &app.render_stride_ui, 1, 1000);
        ImGui::SliderInt("Particle count", &app.particle_count, 1000, 200000);
        ImGui::Separator();
        ImGui::Text("Display mode");
        if (ImGui::RadioButton("Normal", app.display_mode == DisplayMode::Normal))
        {
            app.display_mode = DisplayMode::Normal;
        }
        if (ImGui::RadioButton("Thermal", app.display_mode == DisplayMode::Thermal))
        {
            app.display_mode = DisplayMode::Thermal;
        }
        if (ImGui::RadioButton("Mass", app.display_mode == DisplayMode::Mass))
        {
            app.display_mode = DisplayMode::Mass;
        }
        if (ImGui::RadioButton("Confetti", app.display_mode == DisplayMode::Confetti))
        {
            app.display_mode = DisplayMode::Confetti;
        }
        ImGui::Separator();
        ImGui::Text("Wall mode");
        if (ImGui::RadioButton("Sticky", app.wall_mode == WallMode::Sticky))
        {
            app.wall_mode = WallMode::Sticky;
        }
        if (ImGui::RadioButton("Reflective", app.wall_mode == WallMode::Reflective))
        {
            app.wall_mode = WallMode::Reflective;
        }
        if (ImGui::RadioButton("Toroidal", app.wall_mode == WallMode::Toroidal))
        {
            app.wall_mode = WallMode::Toroidal;
        }
        ImGui::End();

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glutSwapBuffers();
    }
}
