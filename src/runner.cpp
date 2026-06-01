#include "internal.h"

#include <iostream>

#include <GL/freeglut.h>
#include <GL/wglew.h>
#include <imgui.h>
#include <imgui_impl_glut.h>
#include <imgui_impl_opengl3.h>

namespace shower
{
    int run_application(int argc, char* argv[])
    {
        int device_count = 0;
        const cudaError_t error = cudaGetDeviceCount(&device_count);
        if (error != cudaSuccess)
        {
            std::cerr << "CUDA Error: " << cudaGetErrorString(error) << std::endl;
        }
        else
        {
            std::cout << "Found " << device_count << " CUDA device(s)" << std::endl;
            for (int i = 0; i < device_count; ++i)
            {
                cudaDeviceProp prop{};
                cudaGetDeviceProperties(&prop, i);
                std::cout << "  Device " << i << ": " << prop.name << std::endl;
            }
        }

        glutInit(&argc, argv);
        glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH);
        glutInitWindowSize(g_window_width, g_window_height);
        glutCreateWindow("Shower Environment");

        glewInit();
        glEnable(GL_DEPTH_TEST);
        glEnable(GL_POINT_SMOOTH);

        check_cuda(cudaSetDevice(0), "cudaSetDevice");

        wglSwapIntervalEXT(0);

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGui::StyleColorsDark();
        ImGui_ImplGLUT_Init();
        ImGui_ImplOpenGL3_Init("#version 120");

        AppState app(kInitialParticleCount);
        g_app = &app;
        initialize_render_resources(app);

        glutDisplayFunc(on_display);
        glutReshapeFunc(on_reshape);
        glutIdleFunc(on_idle);
        glutMouseFunc(on_mouse_button);
        glutMotionFunc(on_mouse_motion);
        glutPassiveMotionFunc(on_mouse_motion);
        glutKeyboardFunc(on_keyboard);
        glutKeyboardUpFunc(on_keyboard_up);
        glutMouseWheelFunc(on_mouse_wheel);

        glutMainLoop();

        destroy_render_resources(app);

        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGLUT_Shutdown();
        ImGui::DestroyContext();
        return 0;
    }
}
