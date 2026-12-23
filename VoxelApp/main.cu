// DDARaytracer.cpp : This file contains the 'main' function. Program execution begins and ends there.
//

#include "VolumeRaytracer.cuh"
#include "Renderer.cuh"
#include "SDLRenderer.h"
#include "ChunkStreamingManager.cuh"
#include "PostProcess.cuh"
#include "TerrainGenerator.h"
#include "BloomPassOptical.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include "Logger.h"
#include "FrameProfiler.h"
#include "GpuProfiler.h"
#include <cstdio>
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
//   --monte-carlo N        teleport to N random poses and record a per-frame profile, then exit
//   --mc-seed S            RNG seed for --monte-carlo (default 1)
//   --mc-radius metres     disc radius of the random positions (default 30000)
//   --mc-dwell N           frames to stay at each pose (default 48)
//   --mc-stutter-ms X      a frame slower than this is a stutter (default 16.7)
//   --profile file.csv     write the per-frame monte-carlo table once, at the end
//   --timeline file.json   record a Chrome/Perfetto timeline and write it on exit (F4 writes it too)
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
    int monteCarlo = 0;
    uint32_t mcSeed = 1;
    double mcRadiusMetres = 30000.0;
    int mcDwell = 48;
    double mcStutterMs = 16.7;
    std::string profilePath;
    std::string timelinePath;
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
        else if (a == "--monte-carlo" && next(1)) o.monteCarlo = std::max(0, std::atoi(argv[++i]));
        else if (a == "--mc-seed" && next(1)) o.mcSeed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--mc-radius" && next(1)) o.mcRadiusMetres = std::max(0.0, std::atof(argv[++i]));
        else if (a == "--mc-dwell" && next(1)) o.mcDwell = std::max(1, std::atoi(argv[++i]));
        else if (a == "--mc-stutter-ms" && next(1)) o.mcStutterMs = std::max(0.0, std::atof(argv[++i]));
        else if (a == "--profile" && next(1)) o.profilePath = argv[++i];
        else if (a == "--timeline" && next(1)) o.timelinePath = argv[++i];
    }
    return o;
}

struct McPose { double x, y, z; float pitch, yaw; };

struct McRow {
    int sample = 0, frame = 0;
    double x = 0, y = 0, z = 0;
    float yaw = 0, pitch = 0;
    double wall_ms = -1;
    double update_ms = 0, flush_ms = 0, submit_ms = 0, present_ms = 0, kernel_ms = -1;
    GPUDDA::StreamFrameProfile stream{};
    uint32_t loaded = 0, inflight = 0, queued = 0;
    bool df = false;
    float bias = 0;
};

static McPose MakeMonteCarloPose(std::mt19937& rng, double radiusWorld)
{
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double ang = u(rng) * 6.28318530717958647692;
    const double rad = std::sqrt(u(rng)) * radiusWorld;
    McPose p;
    p.x = rad * std::cos(ang);
    p.z = rad * std::sin(ang);
    const double ground = GPUDDA::Terrain::SurfaceHeight(p.x, p.z);
    const double clearance = kStartClearanceMetres * GPUDDA::Terrain::WORLD_SCALE;
    // Most poses sit just above the ground (fine cascades, the expensive case).  A quarter
    // are high enough to look across several cascade boundaries.
    p.y = u(rng) < 0.25
        ? ground + (200.0 + u(rng) * 1800.0) * GPUDDA::Terrain::WORLD_SCALE
        : ground + clearance * (1.0 + u(rng));
    p.yaw = static_cast<float>(u(rng) * 6.28318530717958647692);
    p.pitch = static_cast<float>((u(rng) * 2.0 - 1.0) * 0.7);
    return p;
}

static void DumpTimeline()
{
    GPUDDA::GpuProfiler::Get().Finish();
    auto& p = GPUDDA::FrameProfiler::Get();
    if (p.Dump(p.Path())) {
        std::printf("[Timeline] wrote %s\n", p.Path());
        p.PrintSummary();
    } else {
        std::printf("[Timeline] could not write %s\n", p.Path());
    }
	getchar();
}

static std::string FrameStats(std::vector<double> t);

static double RowCost(const McRow& r)
{
    if (r.wall_ms >= 0.0) return r.wall_ms;
    const double kernel = r.kernel_ms > 0.0 ? r.kernel_ms : 0.0;
    return r.update_ms + r.flush_ms + r.submit_ms + r.present_ms + kernel;
}

static const char* DominantStage(const McRow& r)
{
    const double kernel = r.kernel_ms > 0.0 ? r.kernel_ms : 0.0;
    const char* name = "update";
    double best = r.update_ms;
    auto consider = [&](const char* n, double ms) { if (ms > best) { best = ms; name = n; } };
    consider("flush", r.flush_ms);
    consider("submit", r.submit_ms);
    consider("present", r.present_ms);
    consider("kernel", kernel);
    consider("evict", r.stream.evict_ms);
    consider("scan", r.stream.scan_ms);
    consider("integrate", r.stream.integrate_ms);
    consider("upload", r.stream.upload_ms);
    return name;
}

static void ReportMonteCarlo(const std::vector<McRow>& rows, const std::string& path, double stutterMs)
{
    if (!path.empty())
    {
        std::ofstream out(path);
        out << "sample,frame,x,y,z,yaw,pitch,wall_ms,update_ms,flush_ms,submit_ms,present_ms,kernel_ms,"
               "wait_ms,evict_ms,scan_ms,queue_ms,integrate_ms,upload_ms,df_publish_ms,"
               "evicted,bulk_resets,cascades_scanned,integrated,integrated_words,deferred,sync_copies,upload_bytes,"
               "loaded,inflight,queued,df_valid,lod_bias\n";
        out.setf(std::ios::fixed);
        out.precision(3);
        for (const McRow& r : rows)
        {
            out << r.sample << ',' << r.frame << ',' << r.x << ',' << r.y << ',' << r.z << ','
                << r.yaw << ',' << r.pitch << ',' << RowCost(r) << ','
                << r.update_ms << ',' << r.flush_ms << ',' << r.submit_ms << ',' << r.present_ms << ','
                << (r.kernel_ms < 0 ? 0.0 : r.kernel_ms) << ','
                << r.stream.wait_ms << ',' << r.stream.evict_ms << ',' << r.stream.scan_ms << ','
                << r.stream.queue_ms << ',' << r.stream.integrate_ms << ',' << r.stream.upload_ms << ','
                << r.stream.df_publish_ms << ','
                << r.stream.evicted << ',' << r.stream.bulk_resets << ',' << r.stream.cascades_scanned << ','
                << r.stream.integrated << ',' << r.stream.integrated_words << ',' << r.stream.deferred << ','
                << r.stream.sync_pool_copies << ',' << r.stream.upload_bytes << ','
                << r.loaded << ',' << r.inflight << ',' << r.queued << ',' << (r.df ? 1 : 0) << ','
                << r.bias << '\n';
        }
        std::cout << "[MonteCarlo] wrote " << rows.size() << " frames to " << path << "\n";
    }

    std::vector<double> walls;
    walls.reserve(rows.size());
    size_t stutters = 0, severe = 0, syncs = 0;
    for (const McRow& r : rows)
    {
        const double c = RowCost(r);
        walls.push_back(c / 1000.0);
        if (c > stutterMs) ++stutters;
        if (c > 50.0) ++severe;
        syncs += r.stream.sync_pool_copies;
    }
    std::cout << "[MonteCarlo] frames " << FrameStats(walls)
              << " | stutters(>" << stutterMs << "ms)=" << stutters
              << " severe(>50ms)=" << severe
              << " sync_pool_copies=" << syncs << "\n";

    std::vector<size_t> order(rows.size());
    std::iota(order.begin(), order.end(), 0);
    const size_t shown = std::min<size_t>(8, order.size());
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(shown), order.end(),
                      [&](size_t a, size_t b) { return RowCost(rows[a]) > RowCost(rows[b]); });
    std::cout << "[MonteCarlo] slowest frames (stage is the largest slice):\n";
    for (size_t i = 0; i < shown; ++i)
    {
        const McRow& r = rows[order[i]];
        std::cout << "  sample " << r.sample << " frame " << r.frame
                  << " " << RowCost(r) << " ms stage=" << DominantStage(r)
                  << " update=" << r.update_ms << " (wait " << r.stream.wait_ms
                  << " evict " << r.stream.evict_ms << " scan " << r.stream.scan_ms
                  << " queue " << r.stream.queue_ms << ")"
                  << " flush=" << r.flush_ms << " (integrate " << r.stream.integrate_ms
                  << " upload " << r.stream.upload_ms << " df " << r.stream.df_publish_ms << ")"
                  << " submit=" << r.submit_ms << " present=" << r.present_ms
                  << " kernel=" << (r.kernel_ms < 0 ? 0.0 : r.kernel_ms)
                  << " evicted=" << r.stream.evicted << " bulk=" << r.stream.bulk_resets
                  << " integrated=" << r.stream.integrated
                  << " pos=" << r.x << "," << r.y << "," << r.z << "\n";
    }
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
    if (!GPUDDA::TestOccupancyNormal())
    {
        std::cerr << "Occupancy normal self-test failed\n";
        return 1;
    }
    const auto appStart = std::chrono::steady_clock::now();
    const Options opts = ParseOptions(argc, argv);
    const bool monteCarlo = opts.monteCarlo > 0;
    const bool captureMode = !opts.capturePath.empty() && !monteCarlo;
    if (!opts.timelinePath.empty())
        GPUDDA::FrameProfiler::Get().SetPath(opts.timelinePath.c_str());

    constexpr int factor = GPUDDA::STREAM_BRICK_DIM;
    Renderer renderer("SDL Window");
    if (!renderer.Init(width, height, 1.0f))
    {
        return 1;
    }
    Logger::getInstance().SetInterval(0.25f);
    if (captureMode || monteCarlo) Logger::getInstance().setEnabled(false);

    // Streaming manager owns all GPU voxel memory
    GPUDDA::ChunkStreamingManager streamingMgr;
    streamingMgr.Init(opts.cascades);

    GPUDDA::LodSettings lodSettings;
    lodSettings.fov_degrees = kFovDegrees;
    lodSettings.screen_height = static_cast<float>(height);
    lodSettings.pixel_threshold = opts.lodThreshold;
    lodSettings.hysteresis = opts.lodHysteresis;
    streamingMgr.SetLodSettings(lodSettings);

    void* traceImage = nullptr;
    void* shown[2] = { nullptr, nullptr };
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
    env.LightDirection =
        normalize(make_float3(0.35f, 0.65f, 0.60f));
    env.LightColor =
        make_float3(1.0f, 0.97f, 0.92f) * 10.0f;
    env.AmbientColor =
        make_float3(0.25f, 0.32f, 0.45f);
    GPUDDA::Graphics::SetEnvironment(env);
    GPUDDA::Graphics::SetFOV(kFovDegrees);
    int debugView = opts.debugView >= 0 ? opts.debugView : (opts.lodDebug ? 1 : 0);
    GPUDDA::Graphics::SetDebugView(debugView);
    GPUDDA::Graphics::SetTraceStats(opts.stats && captureMode);
    auto orthoWindowSize = make_float2(10, 10);
    GPUDDA::Graphics::SetOrthoWindowSize(orthoWindowSize);

    const size_t frameBytes = static_cast<size_t>(width) * height * sizeof(PixelData);
    // The trace keeps one image: checkerboard frames fill alternate pixels and leave the
    // other field from the previous frame. Display copies are separate so presenting the
    // last finished image does not wipe that field.
    cudaMalloc(&traceImage, frameBytes);
    cudaMemset(traceImage, 0, frameBytes);
    for (int i = 0; i < 2; ++i) {
        cudaMalloc(&shown[i], frameBytes);
        cudaMemset(shown[i], 0, frameBytes);
    }
    GPUDDA::Graphics::PostProcessor postProcessor;
    GPUDDA::Graphics::PostProcessPass *fxaaPass =
        postProcessor.AddPass(std::make_unique<GPUDDA::Graphics::FXAAPass>());
    GPUDDA::Graphics::PostProcessPass *tonePass =
		postProcessor.AddPass(std::make_unique<GPUDDA::Graphics::ToneMappingPass>());
    GPUDDA::Graphics::PostProcessPass* bloomPass =
		postProcessor.AddPass(std::make_unique<GPUDDA::Graphics::BloomPass>());
    fxaaPass->enabled = opts.fxaa;
	tonePass->enabled = true;
	bloomPass->enabled = true;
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
    // Non-default stream: the legacy default stream would make chunk uploads wait for the
    // previous kernel, and the next frame's buffer reuse would wait for both.
    cudaStream_t renderStream = nullptr;
    if (cudaStreamCreateWithFlags(&renderStream, cudaStreamNonBlocking) != cudaSuccess)
        renderStream = nullptr;
    // Presents the previous frame while the next trace runs on renderStream.
    cudaStream_t presentStream = nullptr;
    if (cudaStreamCreateWithFlags(&presentStream, cudaStreamNonBlocking) != cudaSuccess)
        presentStream = nullptr;
    cudaEvent_t frameReady[2] = {};
    for (int i = 0; i < 2; ++i)
        cudaEventCreateWithFlags(&frameReady[i], cudaEventDisableTiming);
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

    std::mt19937 mcRng(opts.mcSeed);
    std::vector<McRow> mcRows;
    if (monteCarlo) mcRows.reserve(static_cast<size_t>(opts.monteCarlo) * static_cast<size_t>(opts.mcDwell) + 4);
    int mcSample = 0;
    int mcFrame = 0;
    cudaArray_t presentArray = nullptr;
    cudaSurfaceObject_t presentSurface = 0;

    renderer.SetSwapTiming([](double ms) {
        auto& p = GPUDDA::FrameProfiler::Get();
        p.Add("present.swap", p.Frame(), p.NowUs() - ms * 1000.0, static_cast<float>(ms * 1000.0), 0, false);
    });

    renderer.AddRenderEventCallback([&](const CallbackData &data) {
        GPUDDA::FrameProfiler::Get().BeginFrame(static_cast<uint64_t>(evFrame));
		GPUDDA::CpuScope frameScope("frame");
        {
        GPUDDA::CpuScope inputScope("input");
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
        }
        {
        GPUDDA::CpuScope keysScope("input.keys");
        keyboard.update();
        if (monteCarlo && !mcRows.empty())
            mcRows.back().wall_ms = data.deltaTime * 1000.0;

        if (keyboard.down(SDL_SCANCODE_F4)) {
            GPUDDA::CpuScope dumpScope("profiler.dump");
            DumpTimeline();
        }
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
        }
        double camUnitsPerSec = 0.0;
        {
        GPUDDA::CpuScope cameraScope("camera");

        // 0.2 voxels/frame at 60 fps. A hitch used to become one huge step because
        // the whole spike was integrated at once. The step follows a short average
        // and never exceeds two frames at 60 fps.
        double dt = data.deltaTime;
        if (dt < 0.0) dt = 0.0;
        static double smoothDt = 0.0;
        if (dt > 0.0) {
            if (smoothDt <= 0.0) smoothDt = dt;
            else smoothDt += (dt - smoothDt) * 0.15;
        }
        const double stepDt = std::min(smoothDt, 1.0 / 30.0);
        double cam_speed = 0.2 * (stepDt * 60.0) * speedScale;
        if (keyboard.held(SDL_SCANCODE_LSHIFT))
        {
            cam_speed *= 128;
        }

        if (monteCarlo && mcFrame == 0)
        {
            const double radius = opts.mcRadiusMetres * GPUDDA::Terrain::WORLD_SCALE;
            const McPose pose = MakeMonteCarloPose(mcRng, radius);
            cam_pos = {pose.x, pose.y, pose.z};
            cam_eular.x = pose.pitch;
            cam_eular.y = pose.yaw;
        }

        if (!captureMode && !monteCarlo)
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
        camUnitsPerSec = dt > 1.0e-4 ? cam_speed / dt : 0.0;
        }
        auto tick = []() { return std::chrono::steady_clock::now(); };
        auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto t0 = tick();
        {
            GPUDDA::CpuScope updateScope("stream.update");
            streamingMgr.UpdateCamera(cam_pos.x, cam_pos.y, cam_pos.z, cam_forward);
        }
        const auto t1 = tick();
        {
            GPUDDA::CpuScope flushScope("stream.flush");
            streamingMgr.FlushUploads();
        }
        const auto t2 = tick();
        GPUDDA::CascadeTable table;
        {
            GPUDDA::CpuScope tableScope("cascade.table");
            table = streamingMgr.BuildCascadeTable(cam_pos.x, cam_pos.y, cam_pos.z);
        }
        const int ev = evFrame & 1;
        const auto tSubmit = tick();
        // Show the previous frame before queueing a new trace. Mapping the GL texture waits for
        // that frame's event, which has been running during this frame's streaming, and does not
        // wait for the kernel launched below.
        if (evFrame > 0) {
            GPUDDA::CpuScope presentCpu("present");
            cudaStreamWaitEvent(presentStream, frameReady[ev ^ 1], 0);
            cudaGraphicsMapResources(1, &presentResource, presentStream);
            cudaArray_t array = nullptr;
            cudaGraphicsSubResourceGetMappedArray(&array, presentResource, 0, 0);
            if (array != presentArray)
            {
                if (presentSurface) cudaDestroySurfaceObject(presentSurface);
                cudaResourceDesc desc{};
                desc.resType = cudaResourceTypeArray;
                desc.res.array.array = array;
                cudaCreateSurfaceObject(&presentSurface, &desc);
                presentArray = array;
            }
            {
                GPUDDA::GpuScope presentGpu("gpu.present", presentStream);
                GPUDDA::Graphics::PresentToSurface(shown[ev ^ 1], presentSurface, width, height, presentStream);
            }
            cudaGraphicsUnmapResources(1, &presentResource, presentStream);
        }
        {
            GPUDDA::CpuScope submitScope("trace.submit");
            {
                GPUDDA::CpuScope joinScope("stream.join");
                streamingMgr.JoinCopiesTo(renderStream);
            }
            cudaEventRecord(evStart[ev], renderStream);
            {
                GPUDDA::GpuScope traceGpu("gpu.trace", renderStream);
                GPUDDA::Graphics::RenderScreenCascades(table, width, height, traceImage, make_double3(cam_pos.x, cam_pos.y, cam_pos.z), cam_forward, cam_up, cam_right, renderStream);
            }
            cudaEventRecord(evStop[ev], renderStream);
            // Voxel uploads of the next frame must not start until this trace has finished reading them.
            streamingMgr.NoteTraceFinished(evStop[ev]);
        }
        const void *d_final = [&] {
            GPUDDA::CpuScope postCpu("post");
            GPUDDA::GpuScope postGpu("gpu.post", renderStream);
            return postProcessor.Run(traceImage, width, height, renderStream);
        }();
        cudaMemcpyAsync(shown[ev], d_final, frameBytes, cudaMemcpyDeviceToDevice, renderStream);
        cudaEventRecord(frameReady[ev], renderStream);
        const auto t3 = tick();
        {
        GPUDDA::CpuScope queryScope("gpu.query");
        if (evFrame > 0)
        {
            const cudaError_t qs = cudaEventQuery(evStart[ev ^ 1]);
            const cudaError_t qe = cudaEventQuery(evStop[ev ^ 1]);
            if (qs == cudaErrorNotReady || qe == cudaErrorNotReady) cudaGetLastError();
            else if (qs != cudaSuccess || qe != cudaSuccess) { /* leave the previous sample */ }
            else
            {
            float kernelMs = 0.0f;
            if (cudaEventElapsedTime(&kernelMs, evStart[ev ^ 1], evStop[ev ^ 1]) != cudaSuccess) kernelMs = 0.0f;
            lastKernelMs = kernelMs;
            if (monteCarlo && !mcRows.empty()) mcRows.back().kernel_ms = kernelMs;
            maxKernelMs = std::max(maxKernelMs, static_cast<double>(kernelMs));
            if (settledFrames > 0) settledKernelMs += kernelMs; else settledKernelMs = 0.0;
            }
        }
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
        if (captureMode || monteCarlo || (statsFrame++ & 7u) == 0u) {
            GPUDDA::CpuScope statsScope("stream.stats");
            st = streamingMgr.GetStats();
        }
        {
            const GPUDDA::StreamFrameProfile& sp = streamingMgr.LastFrameProfile();
            auto& fp = GPUDDA::FrameProfiler::Get();
            fp.Counter("loaded", static_cast<double>(st.loaded));
            fp.Counter("inflight", static_cast<double>(st.in_flight));
            fp.Counter("queued", static_cast<double>(st.queued));
            fp.Counter("integrated", static_cast<double>(sp.integrated));
            fp.Counter("upload_kb", static_cast<double>(sp.upload_bytes) / 1024.0);
            fp.Counter("speed", camUnitsPerSec);
        }

        if (monteCarlo)
        {
            GPUDDA::CpuScope captureScope("capture");
            McRow row;
            row.sample = mcSample;
            row.frame = mcFrame;
            row.x = cam_pos.x;
            row.y = cam_pos.y;
            row.z = cam_pos.z;
            row.yaw = cam_eular.y;
            row.pitch = cam_eular.x;
            row.update_ms = ms(t0, t1);
            row.flush_ms = ms(t1, t2);
            row.submit_ms = ms(t2, tSubmit);
            row.present_ms = ms(tSubmit, t3);
            row.stream = streamingMgr.LastFrameProfile();
            row.loaded = st.loaded;
            row.inflight = st.in_flight;
            row.queued = st.queued;
            row.df = st.distance_field_valid;
            row.bias = st.lod_bias;
            mcRows.push_back(row);
            if (++mcFrame >= opts.mcDwell)
            {
                mcFrame = 0;
                if (++mcSample >= opts.monteCarlo)
                {
                    ReportMonteCarlo(mcRows, opts.profilePath, opts.mcStutterMs);
                    data.renderer->Close();
                }
            }
        }

        {
            GPUDDA::CpuScope hudScope("hud");
            Logger::getInstance().write("Streaming", "Loaded: ", st.loaded, "/", st.total_chunks, " (chunk LOD ",
                st.loaded_per_lod[0], "/", st.loaded_per_lod[1], "/", st.loaded_per_lod[2], "/", st.loaded_per_lod[3],
                "/", st.loaded_per_lod[4], "), In-flight: ", st.in_flight, ", Queued: ", st.queued);
            Logger::getInstance().write("Voxel pool", st.pool_used_words * 4 / (1024 * 1024), " / ",
                st.pool_total_words * 4 / (1024 * 1024), " MB, data bricks: ", st.data_bricks,
                ", solid bricks: ", st.solid_bricks, ", starved: ", st.starved, ", LOD bias: ", st.lod_bias);
            Logger::getInstance().write("Camera", cam_pos.x, ", ", cam_pos.y, ", ", cam_pos.z, "  speed x", speedScale);
            GPUDDA::GpuProfiler::Get().Resolve();
            const char* slowName[1] = {};
            float slowMs[1] = {};
            if (GPUDDA::FrameProfiler::Get().LastFrame(slowName, slowMs, 1) > 0)
                Logger::getInstance().write("Profile", slowName[0], " ", slowMs[0], " ms");
        }

        if (captureMode)
        {
            GPUDDA::CpuScope captureScope("capture");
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
            if (opts.stats)
            {
                unsigned long long tr[GPUDDA::STAT_COUNT];
                GPUDDA::Graphics::ReadTraceStats(tr);
                GPUDDA::Graphics::ResetTraceStats();
                if (phase) for (int s = 0; s < GPUDDA::STAT_COUNT; ++s) phase->trace[s] += tr[s];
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
        {
            GPUDDA::CpuScope tailScope("frame.tail");
            // One number for the last half-second, so a single hitch does not rewrite the counter.
            static double fpsWindow = 0.0;
            static int fpsFrames = 0;
            static double shownMs = 0.0;
            static double shownFps = 0.0;
            if (frameTime > 0.0) {
                fpsWindow += frameTime;
                ++fpsFrames;
                if (shownFps <= 0.0) {
                    shownMs = frameTime * 1000.0;
                    shownFps = 1.0 / frameTime;
                }
                if (fpsWindow >= 0.5 && fpsFrames > 0) {
                    shownMs = 1000.0 * fpsWindow / fpsFrames;
                    shownFps = fpsFrames / fpsWindow;
                    fpsWindow = 0.0;
                    fpsFrames = 0;
                }
            }
            char msBuf[32];
            char fpsBuf[32];
            std::snprintf(msBuf, sizeof(msBuf), "%.1f ms", shownMs);
            std::snprintf(fpsBuf, sizeof(fpsBuf), "%.0f", shownFps);
            Logger::getInstance().write("Frame time", msBuf);
            Logger::getInstance().write("FPS", fpsBuf);
            Logger::getInstance().update();
        }
    }
    if (GPUDDA::FrameProfiler::Get().DumpOnExit()) {
        GPUDDA::FrameProfiler::Get().EndFrame();
        DumpTimeline();
    }
    if (presentSurface) cudaDestroySurfaceObject(presentSurface);
    if (presentStream) cudaStreamDestroy(presentStream);
    if (renderStream) cudaStreamDestroy(renderStream);
    for (int i = 0; i < 2; ++i) {
        if (frameReady[i]) cudaEventDestroy(frameReady[i]);
        cudaFree(shown[i]);
    }
    cudaFree(traceImage);
    cudaGraphicsUnregisterResource(presentResource);
}
