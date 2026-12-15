// DDARaytracer.cpp : This file contains the 'main' function. Program execution begins and ends there.
//

#include "VolumeRaytracer.cuh"
#include "Renderer.cuh"
#include "SDLRenderer.h"
#include "ChunkStreamingManager.cuh"
#include "PostProcess.cuh"
#include "TerrainGenerator.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include "Logger.h"
#include <vector>
#include <cuda_gl_interop.h>

constexpr uint32_t width = 1920;
constexpr uint32_t height = 1080;
constexpr float kFovDegrees = 90.0f;
// Default start: this high above the ground, in metres (clears the up to 8 m surface overhangs).
constexpr double kStartClearanceMetres = 12.0;

// Command line (all optional):
//   --capture <file.bmp>   render until streaming settles, save a screenshot and exit
//   --capture-seconds s    (capture) save after s seconds instead of waiting for streaming to settle
//   --capture-at-fly-end   (capture) save in the last frame of the --fly-to flight (streaming still busy)
//   --fly-after-settle     (capture) start the flight only once the world at the start position has loaded
//   --pos x y z            start position (world units; WORLD_SCALE = 10 units per metre)
//   --fly-to x y z         (capture) fly in a straight line there first, over --fly-frames frames
//   --yaw deg --pitch deg  start orientation
//   --lod-debug            tint voxels by LOD level (F1 toggles it at runtime)
//   --debug-view m         0 shaded, 1 LOD tint, 2 primary-step heatmap, 3 shading-work heatmap, 4 normals
//                          (F3 cycles them at runtime)
//   --stats                (capture) count trace steps / shadow rays / cache misses per phase (slows rendering)
//   --settle-frames n      (capture) frames to wait once streaming is idle before saving (default 40)
//   --no-fxaa              disable the FXAA post-process pass (F2 toggles it at runtime)
//   --lod-threshold px     max on-screen voxel size used to pick the LOD (default 1.5)
//   --lod-hysteresis l     LOD slack before a chunk is rebuilt (default 0.25)
//   --cascades n           number of nested LOD cascades (1..10, default 10; reach 4096 * 2^(n-1) units = 210 km at 10)
struct Options
{
    std::string capturePath;
    double captureSeconds = 0.0;
    bool captureAtFlyEnd = false;
    bool flyAfterSettle = false;
    bool hasPos = false;
    double pos[3] = {0, 0, 0};
    bool hasFly = false;
    double flyTo[3] = {0, 0, 0};
    int flyFrames = 300;
    float yawDeg = 0.0f;
    float pitchDeg = 0.0f;
    bool lodDebug = false;
    bool fxaa = true;
    int debugView = -1;
    bool stats = false;
    int settleFrames = 40;
    float lodThreshold = 1.5f;
    float lodHysteresis = 0.25f;
    uint32_t cascades = GPUDDA::MAX_CASCADES;
};

static Options ParseOptions(int argc, char **argv)
{
    Options o;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        auto next = [&](int n) { return i + n < argc; };
        if (a == "--capture" && next(1)) o.capturePath = argv[++i];
        else if (a == "--capture-seconds" && next(1)) o.captureSeconds = std::atof(argv[++i]);
        else if (a == "--capture-at-fly-end") o.captureAtFlyEnd = true;
        else if (a == "--fly-after-settle") o.flyAfterSettle = true;
        else if (a == "--pos" && next(3))
        {
            o.hasPos = true;
            o.pos[0] = std::atof(argv[++i]);
            o.pos[1] = std::atof(argv[++i]);
            o.pos[2] = std::atof(argv[++i]);
        }
        else if (a == "--fly-to" && next(3))
        {
            o.hasFly = true;
            o.flyTo[0] = std::atof(argv[++i]);
            o.flyTo[1] = std::atof(argv[++i]);
            o.flyTo[2] = std::atof(argv[++i]);
        }
        else if (a == "--fly-frames" && next(1)) o.flyFrames = std::max(1, std::atoi(argv[++i]));
        else if (a == "--yaw" && next(1)) o.yawDeg = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--pitch" && next(1)) o.pitchDeg = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--lod-debug") o.lodDebug = true;
        else if (a == "--no-fxaa") o.fxaa = false;
        else if (a == "--settle-frames" && next(1)) o.settleFrames = std::max(1, std::atoi(argv[++i]));
        else if (a == "--debug-view" && next(1)) o.debugView = std::atoi(argv[++i]);
        else if (a == "--stats") o.stats = true;
        else if (a == "--lod-threshold" && next(1)) o.lodThreshold = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--lod-hysteresis" && next(1)) o.lodHysteresis = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--cascades" && next(1)) o.cascades = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
    }
    return o;
}

// "n=.. p50=.. p99=.. max=.. ms, k over 6.94 ms (144 fps)" for frame times in seconds.
static std::string FrameStats(std::vector<double> t)
{
    std::ostringstream s;
    if (t.empty()) return "n=0";
    std::sort(t.begin(), t.end());
    auto pct = [&](double p) { return t[std::min(t.size() - 1, static_cast<size_t>(p * (t.size() - 1) + 0.5))] * 1000.0; };
    const size_t over = t.end() - std::upper_bound(t.begin(), t.end(), 1.0 / 144.0);
    s << "n=" << t.size() << " p50=" << pct(0.5) << " p99=" << pct(0.99) << " max=" << t.back() * 1000.0
      << " ms, " << over << " over 6.94 ms (144 fps)";
    return s.str();
}

int main(int argc, char **argv)
{
    const auto appStart = std::chrono::steady_clock::now();
    const Options opts = ParseOptions(argc, argv);
    const bool captureMode = !opts.capturePath.empty();

    constexpr int factor = GPUDDA::STREAM_BRICK_DIM;
    Renderer renderer("SDL Window");
    if (!renderer.Init(width, height, 1.0f))
    {
        return 1;
    }
    Logger::getInstance().SetInterval(0.25f);
    if (captureMode) Logger::getInstance().setEnabled(false);

    // Streaming manager owns all GPU voxel memory
    GPUDDA::ChunkStreamingManager streamingMgr;
    streamingMgr.Init(opts.cascades);

    GPUDDA::LodSettings lodSettings;
    lodSettings.fov_degrees = kFovDegrees;
    lodSettings.screen_height = static_cast<float>(height);
    lodSettings.pixel_threshold = opts.lodThreshold;
    lodSettings.hysteresis = opts.lodHysteresis;
    streamingMgr.SetLodSettings(lodSettings);

    void *d_pixels;
    struct CamPos { double x, y, z; };
    CamPos cam_pos{0.0, 0.0, 0.0};
    if (opts.hasPos)
        cam_pos = {opts.pos[0], opts.pos[1], opts.pos[2]};
    else
        cam_pos.y = GPUDDA::Terrain::SurfaceHeight(0.0, 0.0) + kStartClearanceMetres * GPUDDA::Terrain::WORLD_SCALE;
    float3 cam_up      = {0, 1, 0};
    float3 cam_right   = {1, 0, 0};
    float3 cam_forward = {0, 0, 1};
    constexpr float kDegToRad = 3.14159265f / 180.0f;
    float3 cam_eular   = {opts.pitchDeg * kDegToRad, opts.yawDeg * kDegToRad, 0};

    // Block until the chunks around the camera are loaded to show something
    streamingMgr.WaitForInitialChunks(cam_pos.x, cam_pos.y, cam_pos.z, /*radius_sc=*/1);

    GPUDDA::Graphics::Environment env{};
    env.LightDirection = {1, 1, 1};
    env.LightDirection = normalize(env.LightDirection);
    env.LightColor = {2, 2, 2};
    env.AmbientColor = {0.9f, 0.95f, 1.1f};
    GPUDDA::Graphics::SetEnvironment(env);
    GPUDDA::Graphics::SetFOV(kFovDegrees);
    int debugView = opts.debugView >= 0 ? opts.debugView : (opts.lodDebug ? 1 : 0);
    GPUDDA::Graphics::SetDebugView(debugView);
    GPUDDA::Graphics::SetTraceStats(opts.stats && captureMode);
    auto orthoWindowSize = make_float2(10, 10);
    GPUDDA::Graphics::SetOrthoWindowSize(orthoWindowSize);

    cudaMalloc(&d_pixels, width * height * sizeof(PixelData));
    cudaMemset(d_pixels, 255, width * height * sizeof(PixelData));
    GPUDDA::Graphics::PostProcessor postProcessor;
    GPUDDA::Graphics::PostProcessPass *fxaaPass =
        postProcessor.AddPass(std::make_unique<GPUDDA::Graphics::FXAAPass>());
    fxaaPass->enabled = opts.fxaa;
    bool clicking = false;
    bool lodDebugView = opts.lodDebug;
    // Mouse wheel scales the flight speed; with a view distance of millions of units it
    // needs to range from walking pace to crossing a continent.
    double speedScale = 1.0;

    Keyboard keyboard{};
    int captureFrames = 0;
    int settledFrames = 0;
    double settledFrameTime = 0.0;
    double maxFrameTime = 0.0;
    double maxUpdateMs = 0.0, maxFlushMs = 0.0, maxRenderMs = 0.0, maxKernelMs = 0.0, settledKernelMs = 0.0;
    double sumUpdateMs = 0.0, sumFlushMs = 0.0;
    int timedFrames = 0;
    // Kernel timing: the events of frame N are read in frame N + 1, when they have completed.
    cudaEvent_t evStart[2], evStop[2];
    for (int i = 0; i < 2; ++i) { cudaEventCreate(&evStart[i]); cudaEventCreate(&evStop[i]); }
    int evFrame = 0;

    // The window's OpenGL texture, written by CUDA every frame.
    cudaGraphicsResource *presentResource = nullptr;
    if (cudaGraphicsGLRegisterImage(&presentResource, renderer.GetTexture(), GL_TEXTURE_2D,
                                    cudaGraphicsRegisterFlagsSurfaceLoadStore | cudaGraphicsRegisterFlagsWriteDiscard) != cudaSuccess)
    {
        std::cerr << "Could not register the OpenGL texture with CUDA\n";
        return 1;
    }
    int slowFrames = 0;
    // Capture statistics per phase: frame times, CPU / GPU split and (with --stats) trace counters.
    struct Phase {
        const char* name;
        std::vector<double> times;   // frame times (s)
        double update = 0, flush = 0, kernel = 0;
        unsigned long long trace[GPUDDA::STAT_COUNT] = {};
        void Clear() { times.clear(); update = flush = kernel = 0; std::fill(std::begin(trace), std::end(trace), 0ull); }
    };
    Phase phases[3] = {{"settled"}, {"loading"}, {"flight"}};
    double lastKernelMs = 0.0;
    bool reached50 = false, reached90 = false;
    double t50 = 0.0, t90 = 0.0;
    auto secondsSinceStart = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - appStart).count();
    };
    const CamPos flyStart = cam_pos;
    // With --fly-after-settle the flight starts once the world around the start position has loaded.
    int flyFrame = 0;
    bool flyBegun = !opts.flyAfterSettle;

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
            if (e.type == SDL_MOUSEWHEEL && e.wheel.y != 0)
            {
                speedScale *= std::pow(2.0, e.wheel.y);
                speedScale = std::min(std::max(speedScale, 1.0 / 64.0), 1.0e9);
            }
            if (e.type == SDL_MOUSEMOTION && clicking)
            {
                // Screen Y grows downward. Positive pitch looks up, so mouse-down
                // must decrease pitch. Relative motion keeps turning at the window edge.
                cam_eular.x -= e.motion.yrel * 0.004f;
                cam_eular.y -= e.motion.xrel * 0.004f;
                constexpr float kPitchLimit = 1.55334306f; // just under 90 degrees
                if (cam_eular.x > kPitchLimit) cam_eular.x = kPitchLimit;
                if (cam_eular.x < -kPitchLimit) cam_eular.x = -kPitchLimit;
            }
        }
        keyboard.update();

        if (keyboard.down(SDL_SCANCODE_F3))
        {
            debugView = (debugView + 1) % GPUDDA::Graphics::DEBUG_VIEW_COUNT;
            lodDebugView = debugView == 1;
            GPUDDA::Graphics::SetDebugView(debugView);
        }
        if (keyboard.down(SDL_SCANCODE_F1))
        {
            lodDebugView = !lodDebugView;
            debugView = lodDebugView ? 1 : 0;
            GPUDDA::Graphics::SetDebugView(debugView);
        }

        if (keyboard.down(SDL_SCANCODE_F2)) fxaaPass->enabled = !fxaaPass->enabled;

        // 0.2 voxels/frame at 60 fps, scaled by the previous frame so speed
        // does not change with the frame rate. Clamp hitches.
        double dt = data.deltaTime;
        if (dt < 0.0) dt = 0.0;
        if (dt > 0.1) dt = 0.1;
        double cam_speed = 0.2 * (dt * 60.0) * speedScale;
        if (keyboard.held(SDL_SCANCODE_LSHIFT))
        {
            cam_speed *= 128;
        }

        if (!captureMode)
        {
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
        }

        GPUDDA::Graphics::GetDirections(cam_eular, &cam_forward, &cam_up, &cam_right);
        if (captureMode && opts.hasFly && flyBegun && flyFrame < opts.flyFrames)
        {
            const double t = static_cast<double>(flyFrame + 1) / opts.flyFrames;
            cam_pos.x = flyStart.x + (opts.flyTo[0] - flyStart.x) * t;
            cam_pos.y = flyStart.y + (opts.flyTo[1] - flyStart.y) * t;
            cam_pos.z = flyStart.z + (opts.flyTo[2] - flyStart.z) * t;
        }
        auto tick = []() { return std::chrono::steady_clock::now(); };
        auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto t0 = tick();
        streamingMgr.UpdateCamera(cam_pos.x, cam_pos.y, cam_pos.z, cam_forward);
        const auto t1 = tick();
        streamingMgr.FlushUploads();
        const auto t2 = tick();
        const GPUDDA::CascadeTable table = streamingMgr.BuildCascadeTable(cam_pos.x, cam_pos.y, cam_pos.z);
        const int ev = evFrame & 1;
        cudaEventRecord(evStart[ev], 0);
        GPUDDA::Graphics::RenderScreenCascades(table, width, height, d_pixels, make_double3(cam_pos.x, cam_pos.y, cam_pos.z), cam_forward, cam_up, cam_right);
        cudaEventRecord(evStop[ev], 0);
        const void *d_final = postProcessor.Run(d_pixels, width, height);
        // Present: write the final image into the window's OpenGL texture (stays on the GPU).
        {
            cudaGraphicsMapResources(1, &presentResource, 0);
            cudaArray_t array = nullptr;
            cudaGraphicsSubResourceGetMappedArray(&array, presentResource, 0, 0);
            cudaResourceDesc desc{};
            desc.resType = cudaResourceTypeArray;
            desc.res.array.array = array;
            cudaSurfaceObject_t surface = 0;
            cudaCreateSurfaceObject(&surface, &desc);
            GPUDDA::Graphics::PresentToSurface(d_final, surface, width, height);
            cudaDestroySurfaceObject(surface);
            cudaGraphicsUnmapResources(1, &presentResource, 0);
        }
        const auto t3 = tick();
        if (evFrame > 0)
        {
            float kernelMs = 0.0f;
            if (cudaEventElapsedTime(&kernelMs, evStart[ev ^ 1], evStop[ev ^ 1]) != cudaSuccess) kernelMs = 0.0f;
            lastKernelMs = kernelMs;
            maxKernelMs = std::max(maxKernelMs, static_cast<double>(kernelMs));
            if (settledFrames > 0) settledKernelMs += kernelMs; else settledKernelMs = 0.0;
        }
        ++evFrame;
        maxUpdateMs = std::max(maxUpdateMs, ms(t0, t1));
        sumUpdateMs += ms(t0, t1);
        sumFlushMs += ms(t1, t2);
        ++timedFrames;
        maxFlushMs = std::max(maxFlushMs, ms(t1, t2));
        maxRenderMs = std::max(maxRenderMs, ms(t2, t3));

        // The stats walk every slot; refresh them only a few times a second outside capture mode.
        static GPUDDA::StreamingStats st;
        static uint32_t statsFrame = 0;
        if (captureMode || (statsFrame++ & 7u) == 0u) st = streamingMgr.GetStats();
        Logger::getInstance().write("Streaming", "Loaded: ", st.loaded, "/", st.total_chunks, " (chunk LOD ",
            st.loaded_per_lod[0], "/", st.loaded_per_lod[1], "/", st.loaded_per_lod[2], "/", st.loaded_per_lod[3],
            "/", st.loaded_per_lod[4], "), In-flight: ", st.in_flight, ", Queued: ", st.queued);
        Logger::getInstance().write("Voxel pool", st.pool_used_words * 4 / (1024 * 1024), " / ",
            st.pool_total_words * 4 / (1024 * 1024), " MB, data bricks: ", st.data_bricks,
            ", solid bricks: ", st.solid_bricks, ", starved: ", st.starved, ", LOD bias: ", st.lod_bias);
        Logger::getInstance().write("Camera", cam_pos.x, ", ", cam_pos.y, ", ", cam_pos.z, "  speed x", speedScale);

        if (captureMode)
        {
            ++captureFrames;
            if (flyBegun && opts.hasFly && flyFrame < opts.flyFrames) ++flyFrame;
            if (!reached50 && st.loaded * 2 >= st.total_chunks) { reached50 = true; t50 = secondsSinceStart(); }
            if (!reached90 && st.loaded * 10 >= st.total_chunks * 9) { reached90 = true; t90 = secondsSinceStart(); }
            const bool preFly = opts.hasFly && !flyBegun;
            const bool flyDone = !opts.hasFly || (flyBegun && flyFrame >= opts.flyFrames);
            const bool flying = opts.hasFly && !preFly && !flyDone;
            settledFrames = (!flying && st.in_flight == 0 && st.queued == 0 && st.starved == 0 && st.distance_field_valid) ? settledFrames + 1 : 0;
            if (preFly && settledFrames > opts.settleFrames) { flyBegun = true; settledFrames = 0; }
            if (settledFrames > 0) settledFrameTime += data.deltaTime; else settledFrameTime = 0.0;
            // Only the final settled streak counts as "settled".
            if (settledFrames == 1) phases[0].Clear();
            Phase* phase = flying ? &phases[2] : (settledFrames > 0 ? &phases[0] : (captureFrames > 5 ? &phases[1] : nullptr));
            if (phase)
            {
                phase->times.push_back(data.deltaTime);
                phase->update += ms(t0, t1);
                phase->flush += ms(t1, t2);
                phase->kernel += lastKernelMs;
            }
            { static std::ofstream fk(opts.capturePath + ".k.txt"); fk << captureFrames << " " << lastKernelMs << " " << st.loaded << " " << ms(t0, t1) << " " << ms(t1, t2) << "\n"; } // TMPFRAMES
            if (opts.stats)
            {
                unsigned long long tr[GPUDDA::STAT_COUNT];
                GPUDDA::Graphics::ReadTraceStats(tr);
                GPUDDA::Graphics::ResetTraceStats();
                if (phase) for (int s = 0; s < GPUDDA::STAT_COUNT; ++s) phase->trace[s] += tr[s];
                { static std::ofstream fd(opts.capturePath + ".frames.txt"); const double r = (double)std::max(tr[GPUDDA::STAT_PRIMARY_RAYS], 1ull); fd << captureFrames << " k=" << lastKernelMs << " steps=" << tr[GPUDDA::STAT_PRIMARY_STEPS] / r << " outer=" << tr[GPUDDA::STAT_OUTER_STEPS] / r << " fb=" << tr[GPUDDA::STAT_FALLBACK_STEPS] / r << " miss=" << tr[GPUDDA::STAT_CACHE_MISSES] / r << " shsteps=" << tr[GPUDDA::STAT_SHADOW_STEPS] / r << " df=" << st.distance_field_valid << " loaded=" << st.loaded << "\n"; } // TMPFRAMES
            }
            if (captureFrames > 5) { maxFrameTime = std::max(maxFrameTime, data.deltaTime); if (data.deltaTime > 0.05) ++slowFrames; }
            // Wait for the streamer to go idle (and the distance field to catch up), then save.
            if ((flyDone && settledFrames > opts.settleFrames) || captureFrames > 12000 || (opts.captureSeconds > 0.0 && secondsSinceStart() >= opts.captureSeconds) ||
                (opts.captureAtFlyEnd && opts.hasFly && flyDone))
            {
                // The frame lives on the GPU; read it back only to save it.
                std::vector<PixelData> pixels(static_cast<size_t>(width) * height);
                cudaMemcpy(pixels.data(), d_final, pixels.size() * sizeof(PixelData), cudaMemcpyDeviceToHost);
                SDL_Surface *surf = SDL_CreateRGBSurfaceFrom(pixels.data(), width, height, 32,
                    static_cast<int>(width * sizeof(PixelData)), 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000);
                SDL_SaveBMP(surf, opts.capturePath.c_str());
                SDL_FreeSurface(surf);
                std::cout << "[Capture] frames=" << captureFrames << " loaded=" << st.loaded << "/" << st.total_chunks
                          << " settle=" << secondsSinceStart() << "s"
                          << " (50% loaded at " << t50 << "s, 90% at " << t90 << "s)"
                          << " lod=" << st.loaded_per_lod[0] << "/" << st.loaded_per_lod[1] << "/"
                          << st.loaded_per_lod[2] << "/" << st.loaded_per_lod[3] << "/" << st.loaded_per_lod[4]
                          << " pool=" << st.pool_used_words * 4 / (1024 * 1024) << "MB bias=" << st.lod_bias
                          << " idle frame=" << (settledFrames > 0 ? settledFrameTime / settledFrames * 1000.0 : 0.0) << "ms"
                          << " max frame=" << maxFrameTime * 1000.0 << "ms slow(>50ms)=" << slowFrames
                          << " [max update=" << maxUpdateMs << " (avg " << sumUpdateMs / std::max(timedFrames, 1) << ") flush=" << maxFlushMs
                          << " (avg " << sumFlushMs / std::max(timedFrames, 1) << ") render+copy=" << maxRenderMs
                          << " kernel=" << maxKernelMs << "ms, avg kernel (idle)="
                          << (settledFrames > 0 ? settledKernelMs / settledFrames : 0.0) << "ms]"
                          << " saved " << opts.capturePath << "\n";
                for (const Phase& p : phases)
                {
                    const double n = static_cast<double>(std::max<size_t>(p.times.size(), 1));
                    std::cout << "[Frames] " << p.name << " " << FrameStats(p.times);
                    if (!p.times.empty())
                        std::cout << " | avg update " << p.update / n << " flush " << p.flush / n << " kernel " << p.kernel / n << " ms";
                    std::cout << "\n";
                    if (opts.stats && p.trace[GPUDDA::STAT_PRIMARY_RAYS] > 0)
                    {
                        const double rays = static_cast<double>(p.trace[GPUDDA::STAT_PRIMARY_RAYS]);
                        const double sh = static_cast<double>(std::max(p.trace[GPUDDA::STAT_SHADOW_RAYS], 1ull));
                        std::cout << "[Trace] " << p.name << " per primary ray: steps " << p.trace[GPUDDA::STAT_PRIMARY_STEPS] / rays
                                  << ", fallback traces " << p.trace[GPUDDA::STAT_FALLBACK_TRACES] / rays
                                  << ", cache misses " << p.trace[GPUDDA::STAT_CACHE_MISSES] / rays
                                  << ", shadow rays " << p.trace[GPUDDA::STAT_SHADOW_RAYS] / rays
                                  << " (" << p.trace[GPUDDA::STAT_SHADOW_STEPS] / sh << " steps each)"
                                  << " | all rays: outer " << p.trace[GPUDDA::STAT_OUTER_STEPS] / rays
                                  << " inner " << p.trace[GPUDDA::STAT_INNER_STEPS] / rays
                                  << " fallback " << p.trace[GPUDDA::STAT_FALLBACK_STEPS] / rays
                                  << " DF-skipped cells " << p.trace[GPUDDA::STAT_DF_SKIPPED] / rays
                                  << " column skips " << p.trace[GPUDDA::STAT_COLUMN_SKIPS] / rays << "\n";
                    }
                }
                std::cout << "[Capture] loaded per cascade:";
                for (uint32_t k = 0; k < st.cascades; ++k) std::cout << " " << st.loaded_per_cascade[k];
                std::cout << "\n";
                data.renderer->Close();
            }
        }
    });

    bool running = true;
    while (running)
    {
		double frameTime = 0.0f;
        running = renderer.Render(frameTime);
		Logger::getInstance().write("Frame time", std::to_string(frameTime * 1000.0f) + " ms");
		Logger::getInstance().write("FPS", frameTime > 0.0 ? std::to_string(1.0 / frameTime) : std::string("0"));
        Logger::getInstance().update();
    }
    cudaGraphicsUnregisterResource(presentResource);
    cudaFree(d_pixels);
}
