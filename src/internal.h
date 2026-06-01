#pragma once

#define NOMINMAX

#include <cuda_runtime.h>
#include <GL/glew.h>
#include <GL/glu.h>
#include <cuda_gl_interop.h>

#include <cstddef>
#include <cstdint>
#include <deque>

#include "simulation_cuda.h"

namespace shower
{
    constexpr int kInitialParticleCount = 100000;
    constexpr float kCoolingFactorDefault = 1.75f;
    constexpr float kSpeedMultiplierDefault = 1.0f;
    constexpr std::size_t kRenderStrideDefault = 1;
    constexpr std::size_t kMaxParticleCount = 200000;
    constexpr int kCircleSegments = 64;
    constexpr std::uint64_t kInitialSeed = 0x6d2b79f5c63c8a57ull;

    class OrbitCamera
    {
        public:
            OrbitCamera();

            void set_dragging(bool dragging);
            void handle_cursor_moved(float x, float y);
            void handle_scroll(float delta);
            void apply() const;

        private:
            float yaw_;
            float pitch_;
            float distance_;
            bool dragging_;
            float last_x_;
            float last_y_;
    };

    struct AppState
    {
        CudaSimulation simulation;
        OrbitCamera camera;
        WallMode wall_mode = WallMode::Sticky;
        DisplayMode display_mode = DisplayMode::Normal;
        float cooling_factor = kCoolingFactorDefault;
        float speed_multiplier = kSpeedMultiplierDefault;
        int render_stride_ui = static_cast<int>(kRenderStrideDefault);
        std::size_t render_stride = kRenderStrideDefault;
        int particle_count = kInitialParticleCount;
        int previous_particle_count = kInitialParticleCount;
        DisplayMode previous_display_mode = DisplayMode::Normal;
        std::size_t previous_render_stride = kRenderStrideDefault;
        bool paused = false;
        bool render_dirty = true;
        float current_fps = 0.0f;
        std::deque<float> frame_times;
        std::uint64_t frame_seed = kInitialSeed;
        GLuint render_vbo = 0;
        cudaGraphicsResource* render_resource = nullptr;
        int* d_render_vertex_count = nullptr;
        int render_vertex_count = 0;

        explicit AppState(int initial_particle_count);
    };

    extern AppState* g_app;
    extern int g_window_width;
    extern int g_window_height;

    void check_cuda(cudaError_t error, const char* what);
    void initialize_render_resources(AppState& app);
    void destroy_render_resources(AppState& app);
    void update_simulation(AppState& app, float frame_time_seconds);
    void render_frame();
    void on_display();
    void on_reshape(int width, int height);
    void on_idle();
    void on_mouse_button(int button, int state, int x, int y);
    void on_mouse_motion(int x, int y);
    void on_mouse_wheel(int wheel, int direction, int x, int y);
    void on_keyboard(unsigned char key, int x, int y);
    void on_keyboard_up(unsigned char key, int x, int y);
    int run_application(int argc, char* argv[]);
}
