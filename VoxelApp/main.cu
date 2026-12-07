// DDARaytracer.cpp : This file contains the 'main' function. Program execution begins and ends there.
//

#include "VolumeRaytracer.cuh"
#include "Renderer.cuh"
#include "SDLRenderer.h"
#include "ChunkStreamingManager.cuh"
#include <fstream>
#include <iostream>
#include <sstream>
#include "Logger.h"

constexpr uint32_t width = 1280;
constexpr uint32_t height = 720;

int main()
{
    constexpr int factor = GPUDDA::STREAM_BRICK_DIM;
    Renderer renderer("SDL Window");
    if (!renderer.Init(width, height, 1.0f))
    {
        return 1;
    }
    Logger::getInstance().SetInterval(0.25f);
    GPUDDA::VoxelRaytracer3D *raytracer = new GPUDDA::VoxelRaytracer3D(1);

    // Streaming manager owns all GPU voxel memory
    GPUDDA::ChunkStreamingManager streamingMgr;
    const uint32_t brick_words =
        ((uint32_t)factor * (uint32_t)factor * (uint32_t)factor + 31u) / 32u;
    streamingMgr.Init(raytracer, brick_words);

    void *d_pixels;
    struct CamPos { double x, y, z; };
    CamPos cam_pos{2048.0, 400.0, 2048.0};
    float3 cam_up      = {0, 1, 0};
    float3 cam_right   = {1, 0, 0};
    float3 cam_forward = {0, 0, 1};
    float3 cam_eular   = {0, 0, 0};

    // Block until enough chunks around the camera are loaded to show something
    streamingMgr.WaitForInitialChunks(raytracer, cam_pos.x, cam_pos.y, cam_pos.z, /*min_chunks=*/4);

    GPUDDA::Graphics::Environment env{};
    env.LightDirection = {1, 1, 1};
    env.LightDirection = normalize(env.LightDirection);
    env.LightColor = {2, 2, 2};
    env.AmbientColor = {0.5f, 0.5f, 0.5f};
    GPUDDA::Graphics::SetEnvironment(env);
    GPUDDA::Graphics::SetFOV(90);
    auto orthoWindowSize = make_float2(10, 10);
    GPUDDA::Graphics::SetOrthoWindowSize(orthoWindowSize);
    auto minFloatingOriginBounds = make_float3(
        0,
        0,
        0);
    auto maxFloatingOriginBounds = make_float3(
        minFloatingOriginBounds.x + GPUDDA::SC_VOXEL_DIM,
        100000.0f,
        minFloatingOriginBounds.z + GPUDDA::SC_VOXEL_DIM);
    GetGlobalRegistry().set("constantOriginOffset", make_float3(GPUDDA::WORLD_SC_X / 2 * GPUDDA::SC_VOXEL_DIM, 0, GPUDDA::WORLD_SC_Z / 2 * GPUDDA::SC_VOXEL_DIM));
	GPUDDA::Graphics::EnableFloatingOrigin(true, minFloatingOriginBounds, maxFloatingOriginBounds);
    cudaMalloc(&d_pixels, width * height * sizeof(PixelData));
    cudaMemset(d_pixels, 255, width * height * sizeof(PixelData));
    bool clicking = false;
    
    Keyboard keyboard{};

    renderer.AddRenderEventCallback([&](const CallbackData &data) {
        SDL_Event e;
        while (SDL_PollEvent(&e))
        {
            if (e.type == SDL_QUIT)
            {
                data.renderer->Close();
            }
            if (e.type == SDL_MOUSEBUTTONDOWN)
            {
                if (e.button.button == SDL_BUTTON_LEFT)
                {
                    clicking = true;
                    SDL_SetRelativeMouseMode(SDL_TRUE);
                }
            }
            if (e.type == SDL_MOUSEBUTTONUP)
            {
                if (e.button.button == SDL_BUTTON_LEFT)
                {
                    clicking = false;
                    SDL_SetRelativeMouseMode(SDL_FALSE);
                }
            }
            if (e.type == SDL_MOUSEMOTION && clicking)
            {
                // Screen Y grows downward. Positive pitch looks up, so mouse-down
                // must decrease pitch. Relative motion keeps turning at the window edge.
                cam_eular.x -= e.motion.yrel * 0.004f;
                cam_eular.y += e.motion.xrel * 0.004f;
                constexpr float kPitchLimit = 1.55334306f; // just under 90 degrees
                if (cam_eular.x > kPitchLimit) cam_eular.x = kPitchLimit;
                if (cam_eular.x < -kPitchLimit) cam_eular.x = -kPitchLimit;
            }
        }
        keyboard.update();

        // 0.2 voxels/frame at 60 fps, scaled by the previous frame so speed
        // does not change with the frame rate. Clamp hitches.
        double dt = data.deltaTime;
        if (dt < 0.0) dt = 0.0;
        if (dt > 0.1) dt = 0.1;
        double cam_speed = 0.2 * (dt * 60.0);
        if (keyboard.held(SDL_SCANCODE_LSHIFT))
        {
            cam_speed *= 10.0;
        }
        
        if (keyboard.held(SDL_SCANCODE_W))
        {
            cam_pos.x += cam_forward.x * cam_speed;
            cam_pos.y += cam_forward.y * cam_speed;
            cam_pos.z += cam_forward.z * cam_speed;
        }
        if (keyboard.held(SDL_SCANCODE_S))
        {
            cam_pos.x -= cam_forward.x * cam_speed;
            cam_pos.y -= cam_forward.y * cam_speed;
            cam_pos.z -= cam_forward.z * cam_speed;
        }

        if (keyboard.held(SDL_SCANCODE_A))
        {
            cam_pos.x -= cam_right.x * cam_speed;
            cam_pos.y -= cam_right.y * cam_speed;
            cam_pos.z -= cam_right.z * cam_speed;
        }
        if (keyboard.held(SDL_SCANCODE_D))
        {
            cam_pos.x += cam_right.x * cam_speed;
            cam_pos.y += cam_right.y * cam_speed;
            cam_pos.z += cam_right.z * cam_speed;
        }
        if (keyboard.held(SDL_SCANCODE_Q))
        {
            cam_pos.y -= cam_speed;
        }
        if (keyboard.held(SDL_SCANCODE_E))
        {
            cam_pos.y += cam_speed;
        }

        //std::cout << "Cam pos: " << cam_pos.x << ", " << cam_pos.y << ", " << cam_pos.z << std::endl;
        //std::cout << "Cam eular: " << cam_eular.x << ", " << cam_eular.y << ", " << cam_eular.z << std::endl;

        GPUDDA::Graphics::GetDirections(cam_eular, &cam_forward, &cam_up, &cam_right);
        streamingMgr.UpdateCamera(cam_pos.x, cam_pos.y, cam_pos.z, cam_forward);
        streamingMgr.FlushUploads(raytracer);
        GPUDDA::Graphics::RenderScreenFast(raytracer, width, height, d_pixels, cam_pos.x, cam_pos.y, cam_pos.z, cam_forward, cam_up, cam_right);
        const int rowBytes = static_cast<int>(width * sizeof(PixelData));
        const int dstPitch = data.pitch > 0 ? data.pitch : rowBytes;
        cudaMemcpy2D(data.pixels, dstPitch, d_pixels, rowBytes, rowBytes, height, cudaMemcpyDeviceToHost);
    });

    bool running = true;
    double avgFrameTime = 0.0f;
    while (running)
    {
		double frameTime = 0.0f;
        running = renderer.Render(frameTime);
		Logger::getInstance().write("Frame time", std::to_string(frameTime * 1000.0f) + " ms");
		Logger::getInstance().write("FPS", frameTime > 0.0 ? std::to_string(1.0 / frameTime) : std::string("0"));
        Logger::getInstance().update();
    }
    cudaFree(d_pixels);
    delete raytracer;
}
