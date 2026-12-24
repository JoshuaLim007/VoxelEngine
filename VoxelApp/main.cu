// VoxelApp: streamed voxel raytracer.
//

#include "VolumeRaytracer.cuh"
#include "Renderer.cuh"
#include "SDLRenderer.h"
#include "ChunkStreamingManager.cuh"
#include "PostProcess.cuh"
#include "TerrainGenerator.h"
#include "PhysicsWorld.h"
#include "GameWorld.h"
#include "DayNight.h"
#include "BloomPassOptical.cuh"
#include "AgentSession.h"
#include "ObservationWriter.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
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
//   --pos x y z            start position (world units; 1 voxel = 10 cm, 10 voxels = 1 m)
//   --time hours           time of day in hours (default 10)
//   --day-length seconds   real seconds per full day (default 360; 0 pauses the cycle)
//   --fly                  start in free-fly camera mode (Tab toggles fly / walk)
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
//   --observe dir          settle, write an agent observation bundle (PNG + JSON) and exit
//   --observe-dir dir      directory for --agent / --observe output (default agent-out)
//   --agent                live JSON session on stdin/stdout; window stays open
//   --hidden               create a hidden SDL window (CUDA-GL still works)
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
    std::string observePath;
    std::string observeDir = "agent-out";
    bool agent = false;
    bool hidden = false;
    double timeHours = 10.0;
    double dayLength = 360.0;
    bool fly = false;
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
        else if (a == "--observe" && next(1)) o.observePath = argv[++i];
        else if (a == "--observe-dir" && next(1)) o.observeDir = argv[++i];
        else if (a == "--agent") o.agent = true;
        else if (a == "--hidden") o.hidden = true;
        else if (a == "--time" && next(1)) o.timeHours = std::atof(argv[++i]);
        else if (a == "--day-length" && next(1)) o.dayLength = std::atof(argv[++i]);
        else if (a == "--fly") o.fly = true;
    }
    if (!o.observePath.empty()) o.observeDir = o.observePath;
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

static void DumpTimeline(bool waitKey)
{
    GPUDDA::GpuProfiler::Get().Finish();
    auto& p = GPUDDA::FrameProfiler::Get();
    if (p.Dump(p.Path())) {
        std::printf("[Timeline] wrote %s\n", p.Path());
        p.PrintSummary();
    } else {
        std::printf("[Timeline] could not write %s\n", p.Path());
    }
    if (waitKey) getchar();
}

static constexpr float kDegToRad = 3.14159265f / 180.0f;
static constexpr float kRadToDeg = 180.0f / 3.14159265f;
static constexpr float kPitchLimit = 1.55334306f;

static void ClampPitch(float& pitch)
{
    if (pitch > kPitchLimit) pitch = kPitchLimit;
    if (pitch < -kPitchLimit) pitch = -kPitchLimit;
}

// Inverse of Graphics::GetDirections: cam_forward is the look/move direction.
static void LookAtAngles(double camX, double camY, double camZ,
                         double tx, double ty, double tz,
                         float& pitch, float& yaw)
{
    double dx = tx - camX, dy = ty - camY, dz = tz - camZ;
    const double len = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (len < 1.0e-9) return;
    dx /= len; dy /= len; dz /= len;
    pitch = static_cast<float>(std::asin(std::max(-1.0, std::min(1.0, dy))));
    yaw = static_cast<float>(std::atan2(-dx, -dz));
    ClampPitch(pitch);
}

static bool ViewsContain(const std::string& views, const char* name)
{
    if (views == "all") return true;
    if (views == "default" || views.empty())
        return std::strcmp(name, "shaded") == 0 || std::strcmp(name, "overlay") == 0
            || std::strcmp(name, "contact") == 0 || std::strcmp(name, "state") == 0;
    return views.find(name) != std::string::npos;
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
    double sum = 0.0;
    for (double v : t) sum += v;
    s << "n=" << t.size() << " avg=" << (sum / (double)t.size()) * 1000.0
      << " p50=" << pct(0.5) << " p99=" << pct(0.99) << " max=" << t.back() * 1000.0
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
    if (GPUDDA::Terrain::UnitsToMetres(10.0) != 1.0 || GPUDDA::Terrain::MetresToUnits(1.0) != 10.0)
    {
        std::cerr << "World scale self-test failed: expected 1 voxel = 10 cm\n";
        return 1;
    }
    if (!GPUDDA::Terrain::TestSolidAtMatchesChunk())
    {
        std::cerr << "SolidAt self-test failed\n";
        return 1;
    }
    if (!Physics::TestRaycast())
    {
        std::cerr << "Physics raycast self-test failed\n";
        return 1;
    }
    if (!TestPlayerWalk())
    {
        std::cerr << "Player walk self-test failed\n";
        return 1;
    }
    const auto appStart = std::chrono::steady_clock::now();
    Options opts = ParseOptions(argc, argv);
    const bool monteCarlo = opts.monteCarlo > 0;
    const bool captureMode = !opts.capturePath.empty() && !monteCarlo;
    const bool observeMode = !opts.observePath.empty() && !monteCarlo && !opts.agent;
    const bool agentMode = opts.agent && !monteCarlo;
    const bool machineMode = captureMode || monteCarlo || observeMode || agentMode;
    // Scope recording and CUDA timing events stay off unless a timeline was requested.
    GPUDDA::FrameProfiler::Get().SetEnabled(!opts.timelinePath.empty());
    if (!opts.timelinePath.empty())
        GPUDDA::FrameProfiler::Get().SetPath(opts.timelinePath.c_str());

    Renderer renderer("SDL Window");
    if (!renderer.Init(width, height, 1.0f, opts.hidden))
    {
        return 1;
    }
    Logger::getInstance().SetInterval(0.25f);
    if (machineMode) Logger::getInstance().setEnabled(false);

    ObservationWriter observer;
    std::unique_ptr<AgentSession> agentSession;
    if (observeMode || agentMode || captureMode) {
        if (!observer.Init(width, height, opts.observeDir)) {
            std::cerr << "Could not initialise the observation writer\n";
            return 1;
        }
    }
    if (agentMode) {
        agentSession = std::make_unique<AgentSession>();
        agentSession->Start(opts.observeDir);
    }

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
    float3 cam_eular   = {opts.pitchDeg * kDegToRad, opts.yawDeg * kDegToRad, 0};

    // Block until the chunks around the camera are loaded to show something
    streamingMgr.WaitForInitialChunks(cam_pos.x, cam_pos.y, cam_pos.z, /*radius_sc=*/1);

    DayNightCycle dayNight;
    dayNight.SetHours(opts.timeHours);
    dayNight.SetDayLengthSeconds(opts.dayLength);
    if (captureMode || observeMode || monteCarlo) dayNight.SetPaused(true);
    auto applyLighting = [](const DayNightLighting& light) {
        GPUDDA::Graphics::Environment env{};
        env.LightDirection = make_float3(light.lightDir[0], light.lightDir[1], light.lightDir[2]);
        env.LightColor = make_float3(light.lightColor[0], light.lightColor[1], light.lightColor[2]);
        env.AmbientColor = make_float3(light.ambient[0], light.ambient[1], light.ambient[2]);
        env.SunDirection = make_float3(light.sunDir[0], light.sunDir[1], light.sunDir[2]);
        env.MoonDirection = make_float3(light.moonDir[0], light.moonDir[1], light.moonDir[2]);
        env.NightAmount = light.nightAmount;
        env.TimeHours = light.timeHours;
        GPUDDA::Graphics::SetEnvironment(env);
    };
    applyLighting(dayNight.MakeLighting());

    GameWorld gameWorld;
    Entity& playerEntity = gameWorld.CreateEntity();
    PlayerController* player = playerEntity.AddComponent<PlayerController>();
    playerEntity.yaw = cam_eular.y;
    playerEntity.pitch = cam_eular.x;
    player->SpawnOnGround(cam_pos.x, cam_pos.z);
    bool walkMode = !opts.fly && !machineMode;
    if (walkMode) {
        cam_pos = {player->EyePosition().x, player->EyePosition().y, player->EyePosition().z};
        SDL_SetRelativeMouseMode(SDL_TRUE);
    }
    GPUDDA::Graphics::SetFOV(kFovDegrees);
    int debugView = opts.debugView >= 0 ? opts.debugView : (opts.lodDebug ? 1 : 0);
    GPUDDA::Graphics::SetDebugView(debugView);
    GPUDDA::Graphics::SetTraceStats(opts.stats && captureMode);
    auto orthoWindowSize = make_float2(10, 10);
    GPUDDA::Graphics::SetOrthoWindowSize(orthoWindowSize);

    const size_t frameBytes = static_cast<size_t>(width) * height * sizeof(PixelData);
    // The trace keeps one image: checkerboard frames fill alternate pixels and leave the
    // other field from the previous frame. shown[2] is the present-ready pair: the last
    // post pass writes the current slot, and the next frame presents the other slot.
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
    int settledKernelN = 0;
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
        int kernelN = 0;
        unsigned long long trace[GPUDDA::STAT_COUNT] = {};
        void Clear() { times.clear(); update = flush = kernel = 0; kernelN = 0; std::fill(std::begin(trace), std::end(trace), 0ull); }
    };
    Phase phases[3] = {{"settled"}, {"loading"}, {"flight"}};
    double lastKernelMs = 0.0;
    bool kernelSampleFresh = false;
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

    ProfileWindow profileWindow;
    profileWindow.frameMs.reserve(512);
    profileWindow.kernelMs.reserve(512);
    int observeSettle = 0;
    bool observeDone = false;
    std::string pendingOp;
    int pendingId = 0;
    int pendingWait = 0;
    int pendingSettle = 0;
    int pendingMax = 12000;
    AgentCommand pendingCmd;
    bool agentOwnsCamera = agentMode;
    double shownFpsForObserve = 0.0;
    double shownMsForObserve = 0.0;

    auto fillState = [&](const GPUDDA::StreamingStats& st, bool settled) {
        ObserveState s;
        s.frame = static_cast<uint64_t>(evFrame);
        s.hud.fps = shownFpsForObserve;
        s.hud.frameMs = shownMsForObserve;
        s.hud.kernelMs = lastKernelMs;
        s.hud.camX = cam_pos.x; s.hud.camY = cam_pos.y; s.hud.camZ = cam_pos.z;
        s.hud.yawDeg = cam_eular.y * kRadToDeg;
        s.hud.pitchDeg = cam_eular.x * kRadToDeg;
        s.hud.loaded = st.loaded;
        s.hud.total = st.total_chunks;
        s.hud.queued = st.queued;
        s.hud.inFlight = st.in_flight;
        s.hud.poolUsedMb = static_cast<uint32_t>(st.pool_used_words * 4 / (1024 * 1024));
        s.hud.poolTotalMb = static_cast<uint32_t>(st.pool_total_words * 4 / (1024 * 1024));
        s.hud.debugView = debugView;
        s.hud.settled = settled;
        s.loaded = st.loaded;
        s.total = st.total_chunks;
        s.inFlight = st.in_flight;
        s.queued = st.queued;
        s.starved = st.starved;
        s.poolUsedMb = static_cast<uint32_t>(st.pool_used_words * 4 / (1024 * 1024));
        s.poolTotalMb = static_cast<uint32_t>(st.pool_total_words * 4 / (1024 * 1024));
        s.cascades = st.cascades;
        s.distanceFieldValid = st.distance_field_valid;
        s.lodBias = st.lod_bias;
        const GPUDDA::StreamFrameProfile& sp = streamingMgr.LastFrameProfile();
        s.waitMs = sp.wait_ms;
        s.evictMs = sp.evict_ms;
        s.scanMs = sp.scan_ms;
        s.queueMs = sp.queue_ms;
        s.integrateMs = sp.integrate_ms;
        s.uploadMs = sp.upload_ms;
        s.uploadBytes = sp.upload_bytes;
        s.integrated = sp.integrated;
        s.fxaa = fxaaPass->enabled;
        s.bloom = bloomPass->enabled;
        s.statsEnabled = opts.stats;
        s.lodThreshold = lodSettings.pixel_threshold;
        s.settleFrames = observeSettle;
        return s;
    };

    auto retraceView = [&](int view, void* dst) {
        GPUDDA::Graphics::SetDebugView(view);
        GPUDDA::Graphics::GetDirections(cam_eular, &cam_forward, &cam_up, &cam_right);
        const GPUDDA::CascadeTable table = streamingMgr.BuildCascadeTable(cam_pos.x, cam_pos.y, cam_pos.z);
        for (int i = 0; i < 2; ++i) {
            streamingMgr.JoinCopiesTo(renderStream);
            GPUDDA::Graphics::RenderScreenCascades(table, width, height, traceImage,
                make_double3(cam_pos.x, cam_pos.y, cam_pos.z), cam_forward, cam_up, cam_right, renderStream);
            cudaEventRecord(evStop[0], renderStream);
            streamingMgr.NoteTraceFinished(evStop[0]);
            postProcessor.Run(traceImage, width, height, renderStream, dst);
        }
        cudaStreamSynchronize(renderStream);
    };

    auto writeObservation = [&](int id, const std::string& views, const GPUDDA::StreamingStats& st, bool settled) -> ObserveFiles {
        ObserveFiles files;
        const int savedView = debugView;
        std::vector<uint8_t> shaded, lod, normals, steps, shading, overlay, contact;
        retraceView(0, shown[0]);
        observer.Readback(shown[0], renderStream, shaded);
        retraceView(1, shown[0]);
        observer.Readback(shown[0], renderStream, lod);
        retraceView(4, shown[0]);
        observer.Readback(shown[0], renderStream, normals);
        retraceView(2, shown[0]);
        observer.Readback(shown[0], renderStream, steps);
        if (ViewsContain(views, "shading") || views == "all") {
            retraceView(3, shown[0]);
            observer.Readback(shown[0], renderStream, shading);
        }
        retraceView(savedView, shown[0]);
        GPUDDA::Graphics::SetDebugView(savedView);
        debugView = savedView;

        const ObserveState state = fillState(st, settled);
        if (ViewsContain(views, "shaded") || views == "default" || views == "all") {
            files.shaded = observer.FileFor(id, "shaded.png");
            observer.WritePng(files.shaded, shaded, static_cast<int>(width), static_cast<int>(height));
        }
        if (ViewsContain(views, "overlay") || views == "default" || views == "all") {
            observer.MakeOverlay(shaded, state.hud, overlay);
            files.overlay = observer.FileFor(id, "overlay.png");
            observer.WritePng(files.overlay, overlay, static_cast<int>(width), static_cast<int>(height));
        }
        if (ViewsContain(views, "contact") || views == "default" || views == "all") {
            int cw = 0, ch = 0;
            observer.MakeContact(shaded, lod, normals, steps, contact, cw, ch);
            files.contact = observer.FileFor(id, "contact.png");
            observer.WritePng(files.contact, contact, cw, ch);
        }
        if (ViewsContain(views, "lod") || views == "all") {
            files.lod = observer.FileFor(id, "lod.png");
            observer.WritePng(files.lod, lod, static_cast<int>(width), static_cast<int>(height));
        }
        if (ViewsContain(views, "normals") || views == "all") {
            files.normals = observer.FileFor(id, "normals.png");
            observer.WritePng(files.normals, normals, static_cast<int>(width), static_cast<int>(height));
        }
        if (ViewsContain(views, "steps") || views == "all") {
            files.steps = observer.FileFor(id, "steps.png");
            observer.WritePng(files.steps, steps, static_cast<int>(width), static_cast<int>(height));
        }
        if ((ViewsContain(views, "shading") || views == "all") && !shading.empty()) {
            files.shading = observer.FileFor(id, "shading.png");
            observer.WritePng(files.shading, shading, static_cast<int>(width), static_cast<int>(height));
        }
        files.state = observer.FileFor(id, "state.json");
        observer.WriteStateJson(files.state, state);
        files.profile = observer.FileFor(id, "profile.json");
        observer.WriteProfileJson(files.profile, profileWindow, state);
        return files;
    };

    auto filesJson = [&](const ObserveFiles& f) {
        std::ostringstream o;
        o << "{";
        bool first = true;
        auto add = [&](const char* k, const std::string& v) {
            if (v.empty()) return;
            if (!first) o << ',';
            first = false;
            std::string escaped;
            for (char c : v) {
                if (c == '\\') escaped += "\\\\";
                else escaped.push_back(c);
            }
            o << "\"" << k << "\":\"" << escaped << "\"";
        };
        add("shaded", f.shaded);
        add("overlay", f.overlay);
        add("contact", f.contact);
        add("lod", f.lod);
        add("normals", f.normals);
        add("steps", f.steps);
        add("shading", f.shading);
        add("state", f.state);
        add("profile", f.profile);
        add("timeline", f.timeline);
        o << "}";
        return o.str();
    };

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
                if (e.button.button == SDL_BUTTON_LEFT && !agentOwnsCamera)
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
                    if (!walkMode) SDL_SetRelativeMouseMode(SDL_FALSE);
                }
            }
            if (e.type == SDL_MOUSEWHEEL && e.wheel.y != 0)
            {
                speedScale *= std::pow(2.0, e.wheel.y);
                speedScale = std::min(std::max(speedScale, 1.0 / 64.0), 1.0e9);
            }
            if (e.type == SDL_MOUSEMOTION && (clicking || walkMode))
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
            GPUDDA::FrameProfiler::Get().SetEnabled(true);
            GPUDDA::CpuScope dumpScope("profiler.dump");
            DumpTimeline(!machineMode);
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
        if (keyboard.down(SDL_SCANCODE_TAB) && !machineMode)
        {
            walkMode = !walkMode;
            if (walkMode)
            {
                playerEntity.yaw = cam_eular.y;
                playerEntity.pitch = cam_eular.x;
                player->SpawnOnGround(cam_pos.x, cam_pos.z);
                SDL_SetRelativeMouseMode(SDL_TRUE);
            }
            else
            {
                SDL_SetRelativeMouseMode(clicking ? SDL_TRUE : SDL_FALSE);
            }
        }
        if (keyboard.down(SDL_SCANCODE_P)) dayNight.TogglePaused();
        if (keyboard.down(SDL_SCANCODE_LEFTBRACKET)) dayNight.SetDayLengthSeconds(std::max(30.0, dayNight.DayLengthSeconds() * 0.5));
        if (keyboard.down(SDL_SCANCODE_RIGHTBRACKET)) dayNight.SetDayLengthSeconds(dayNight.DayLengthSeconds() * 2.0);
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

        if (walkMode && !captureMode && !monteCarlo && !observeMode && !agentOwnsCamera)
        {
            InputState input;
            input.forward = keyboard.held(SDL_SCANCODE_W);
            input.back = keyboard.held(SDL_SCANCODE_S);
            input.left = keyboard.held(SDL_SCANCODE_A);
            input.right = keyboard.held(SDL_SCANCODE_D);
            input.jump = keyboard.held(SDL_SCANCODE_SPACE);
            input.sprint = keyboard.held(SDL_SCANCODE_LSHIFT);
            playerEntity.yaw = cam_eular.y;
            playerEntity.pitch = cam_eular.x;
            // Fixed 60 Hz steps keep voxel collision from changing with frame time.
            static float walkAccum = 0.0f;
            walkAccum += static_cast<float>(std::min(dt, 0.1));
            const float walkStep = 1.0f / 60.0f;
            int walkIters = 0;
            while (walkAccum >= walkStep && walkIters < 4) {
                gameWorld.Update(input, walkStep);
                walkAccum -= walkStep;
                ++walkIters;
            }
            if (walkIters == 0) gameWorld.Update(input, walkStep);
            cam_eular.y = playerEntity.yaw;
            cam_eular.x = playerEntity.pitch;
            const Physics::Vec3 eye = player->EyePosition();
            cam_pos = {eye.x, eye.y, eye.z};
            const Physics::Vec3 vel = player->Velocity();
            cam_speed = std::sqrt(vel.x * vel.x + vel.z * vel.z) * stepDt;
        }
        else if (!captureMode && !monteCarlo && !observeMode && !agentOwnsCamera)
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
        dayNight.Advance(dt);
        applyLighting(dayNight.MakeLighting());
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
            return postProcessor.Run(traceImage, width, height, renderStream, shown[ev]);
        }();
        cudaEventRecord(frameReady[ev], renderStream);
        const auto t3 = tick();
        {
        GPUDDA::CpuScope queryScope("gpu.query");
        kernelSampleFresh = false;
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
            kernelSampleFresh = true;
            if (monteCarlo && !mcRows.empty()) mcRows.back().kernel_ms = kernelMs;
            maxKernelMs = std::max(maxKernelMs, static_cast<double>(kernelMs));
            if (settledFrames > 0) { settledKernelMs += kernelMs; ++settledKernelN; }
            else { settledKernelMs = 0.0; settledKernelN = 0; }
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
        if (captureMode || monteCarlo || observeMode || agentMode || (statsFrame++ & 7u) == 0u) {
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
            Logger::getInstance().write("Camera", cam_pos.x, ", ", cam_pos.y, ", ", cam_pos.z,
                "  ", GPUDDA::Terrain::UnitsToMetres(cam_pos.x), "m, ", GPUDDA::Terrain::UnitsToMetres(cam_pos.y), "m, ", GPUDDA::Terrain::UnitsToMetres(cam_pos.z), "m",
                walkMode ? "  walk" : "  fly", "  time ", dayNight.Hours(), "h");
            GPUDDA::GpuProfiler::Get().Resolve();
            const char* slowName[1] = {};
            float slowMs[1] = {};
            if (GPUDDA::FrameProfiler::Get().LastFrame(slowName, slowMs, 1) > 0)
                Logger::getInstance().write("Profile", slowName[0], " ", slowMs[0], " ms");
        }

        if (data.deltaTime > 1.0e-6) {
            shownMsForObserve = data.deltaTime * 1000.0;
            shownFpsForObserve = 1.0 / data.deltaTime;
        }
        if (agentMode || observeMode) {
            profileWindow.frameMs.push_back(shownMsForObserve);
            profileWindow.kernelMs.push_back(lastKernelMs);
            if (profileWindow.frameMs.size() > 480) {
                profileWindow.frameMs.erase(profileWindow.frameMs.begin());
                profileWindow.kernelMs.erase(profileWindow.kernelMs.begin());
            }
        }

        const bool streamIdle = st.in_flight == 0 && st.queued == 0 && st.starved == 0 && st.distance_field_valid;
        observeSettle = streamIdle ? observeSettle + 1 : 0;
        const bool settledNow = observeSettle > opts.settleFrames;

        if (agentMode && agentSession)
        {
            GPUDDA::CpuScope agentScope("agent");
            if (agentSession->StdinClosed() && pendingOp.empty())
                data.renderer->Close();

            if (pendingOp.empty())
            {
                AgentCommand cmd;
                if (agentSession->Poll(cmd))
                {
                    if (!cmd.error.empty()) {
                        agentSession->ReplyError(cmd.id, cmd.error);
                    } else if (cmd.op == "hello") {
                        std::ostringstream o;
                        o << "{\"id\":" << cmd.id << ",\"ok\":true,\"protocol\":1"
                          << ",\"width\":" << width << ",\"height\":" << height
                          << ",\"world_scale\":" << GPUDDA::Terrain::WORLD_SCALE
                          << ",\"debug_views\":[\"shaded\",\"lod\",\"steps\",\"shading\",\"normals\"]"
                          << ",\"observe_dir\":\"" << opts.observeDir << "\"}";
                        agentSession->ReplyRaw(o.str());
                    } else if (cmd.op == "set_pose") {
                        if (cmd.hasPos) { cam_pos.x = cmd.x; cam_pos.y = cmd.y; cam_pos.z = cmd.z; }
                        if (cmd.hasYaw) cam_eular.y = cmd.yawDeg * kDegToRad;
                        if (cmd.hasPitch) { cam_eular.x = cmd.pitchDeg * kDegToRad; ClampPitch(cam_eular.x); }
                        GPUDDA::Graphics::GetDirections(cam_eular, &cam_forward, &cam_up, &cam_right);
                        observeSettle = 0;
                        const ObserveState state = fillState(st, false);
                        std::ostringstream o;
                        o << "{\"id\":" << cmd.id << ",\"ok\":true,\"state\":" << observer.StateJson(state) << "}";
                        agentSession->ReplyRaw(o.str());
                    } else if (cmd.op == "look_at") {
                        const double tx = cmd.hasLook ? cmd.lookX : cmd.x;
                        const double ty = cmd.hasLook ? cmd.lookY : cmd.y;
                        const double tz = cmd.hasLook ? cmd.lookZ : cmd.z;
                        LookAtAngles(cam_pos.x, cam_pos.y, cam_pos.z, tx, ty, tz, cam_eular.x, cam_eular.y);
                        GPUDDA::Graphics::GetDirections(cam_eular, &cam_forward, &cam_up, &cam_right);
                        const ObserveState state = fillState(st, settledNow);
                        std::ostringstream o;
                        o << "{\"id\":" << cmd.id << ",\"ok\":true,\"state\":" << observer.StateJson(state) << "}";
                        agentSession->ReplyRaw(o.str());
                    } else if (cmd.op == "move") {
                        cam_pos.x += cam_forward.x * cmd.forward + cam_right.x * cmd.right;
                        cam_pos.y += cam_forward.y * cmd.forward + cam_right.y * cmd.right + cmd.up;
                        cam_pos.z += cam_forward.z * cmd.forward + cam_right.z * cmd.right;
                        observeSettle = 0;
                        const ObserveState state = fillState(st, false);
                        std::ostringstream o;
                        o << "{\"id\":" << cmd.id << ",\"ok\":true,\"state\":" << observer.StateJson(state) << "}";
                        agentSession->ReplyRaw(o.str());
                    } else if (cmd.op == "set") {
                        if (cmd.hasDebugView) {
                            debugView = std::max(0, std::min(cmd.debugView, GPUDDA::Graphics::DEBUG_VIEW_COUNT - 1));
                            GPUDDA::Graphics::SetDebugView(debugView);
                        }
                        if (cmd.hasFxaa) fxaaPass->enabled = cmd.fxaa;
                        if (cmd.hasBloom) bloomPass->enabled = cmd.bloom;
                        if (cmd.hasLodThreshold) {
                            lodSettings.pixel_threshold = cmd.lodThreshold;
                            streamingMgr.SetLodSettings(lodSettings);
                        }
                        if (cmd.hasStats) {
                            opts.stats = cmd.stats;
                            GPUDDA::Graphics::SetTraceStats(opts.stats);
                        }
                        const ObserveState state = fillState(st, settledNow);
                        std::ostringstream o;
                        o << "{\"id\":" << cmd.id << ",\"ok\":true,\"state\":" << observer.StateJson(state) << "}";
                        agentSession->ReplyRaw(o.str());
                    } else if (cmd.op == "state") {
                        const ObserveState state = fillState(st, settledNow);
                        std::ostringstream o;
                        o << "{\"id\":" << cmd.id << ",\"ok\":true,\"frame\":" << evFrame
                          << ",\"settled\":" << (settledNow ? "true" : "false")
                          << ",\"state\":" << observer.StateJson(state) << "}";
                        agentSession->ReplyRaw(o.str());
                    } else if (cmd.op == "profile_reset") {
                        profileWindow.frameMs.clear();
                        profileWindow.kernelMs.clear();
                        agentSession->ReplyRaw(std::string("{\"id\":") + std::to_string(cmd.id) + ",\"ok\":true}");
                    } else if (cmd.op == "wait" || cmd.op == "settle" || cmd.op == "observe" || cmd.op == "profile_dump") {
                        pendingOp = cmd.op;
                        pendingId = cmd.id;
                        pendingWait = cmd.op == "wait" ? cmd.frames : 0;
                        pendingSettle = 0;
                        pendingMax = cmd.maxFrames;
                        pendingCmd = cmd;
                    } else if (cmd.op == "quit") {
                        agentSession->ReplyRaw(std::string("{\"id\":") + std::to_string(cmd.id) + ",\"ok\":true}");
                        data.renderer->Close();
                    } else {
                        agentSession->ReplyError(cmd.id, "unknown op");
                    }
                }
            }

            if (!pendingOp.empty())
            {
                --pendingMax;
                bool done = false;
                if (pendingOp == "wait") {
                    done = --pendingWait <= 0;
                } else if (pendingOp == "settle") {
                    done = settledNow || pendingMax <= 0;
                } else if (pendingOp == "observe") {
                    done = true;
                } else if (pendingOp == "profile_dump") {
                    done = true;
                }
                if (done) {
                    const ObserveState state = fillState(st, settledNow);
                    if (pendingOp == "observe") {
                        const ObserveFiles files = writeObservation(pendingId, pendingCmd.views, st, settledNow);
                        std::ostringstream o;
                        o << "{\"id\":" << pendingId << ",\"ok\":true,\"frame\":" << evFrame
                          << ",\"settled\":" << (settledNow ? "true" : "false")
                          << ",\"files\":" << filesJson(files)
                          << ",\"state\":" << observer.StateJson(state) << "}";
                        agentSession->ReplyRaw(o.str());
                    } else if (pendingOp == "profile_dump") {
                        ObserveFiles files;
                        files.profile = observer.FileFor(pendingId, "profile.json");
                        observer.WriteProfileJson(files.profile, profileWindow, state);
                        if (pendingCmd.timeline) {
                            GPUDDA::FrameProfiler::Get().SetEnabled(true);
                            files.timeline = observer.FileFor(pendingId, "timeline.json");
                            GPUDDA::GpuProfiler::Get().Finish();
                            GPUDDA::FrameProfiler::Get().Dump(files.timeline.c_str());
                        }
                        std::ostringstream o;
                        o << "{\"id\":" << pendingId << ",\"ok\":true,\"files\":" << filesJson(files)
                          << ",\"state\":" << observer.StateJson(state) << "}";
                        agentSession->ReplyRaw(o.str());
                    } else {
                        std::ostringstream o;
                        o << "{\"id\":" << pendingId << ",\"ok\":true,\"frame\":" << evFrame
                          << ",\"settled\":" << (settledNow ? "true" : "false")
                          << ",\"state\":" << observer.StateJson(state) << "}";
                        agentSession->ReplyRaw(o.str());
                    }
                    pendingOp.clear();
                }
            }
        }

        if (observeMode && !observeDone)
        {
            GPUDDA::CpuScope observeScope("observe");
            ++captureFrames;
            if (settledNow || captureFrames > 12000 || (opts.captureSeconds > 0.0 && secondsSinceStart() >= opts.captureSeconds))
            {
                const ObserveFiles files = writeObservation(1, "all", st, settledNow);
                std::cout << "[Observe] wrote bundle under " << opts.observeDir
                          << " contact=" << files.contact
                          << " settled=" << (settledNow ? 1 : 0)
                          << " loaded=" << st.loaded << "/" << st.total_chunks << "\n";
                observeDone = true;
                data.renderer->Close();
            }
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
                if (kernelSampleFresh) {
                    phase->kernel += lastKernelMs;
                    ++phase->kernelN;
                }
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
                // The frame lives on the GPU; convert with the same path as the window, then save.
                std::vector<uint8_t> rgba;
                observer.Readback(d_final, renderStream, rgba);
                observer.WriteBmp(opts.capturePath, rgba);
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
                          << (settledKernelN > 0 ? settledKernelMs / settledKernelN : 0.0) << "ms]"
                          << " saved " << opts.capturePath << "\n";
                for (const Phase& p : phases)
                {
                    const double n = static_cast<double>(std::max<size_t>(p.times.size(), 1));
                    std::cout << "[Frames] " << p.name << " " << FrameStats(p.times);
                    if (!p.times.empty())
                        std::cout << " | avg update " << p.update / n << " flush " << p.flush / n << " kernel " << (p.kernelN > 0 ? p.kernel / p.kernelN : 0.0) << " ms";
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
        DumpTimeline(!machineMode);
    }
    if (agentSession) agentSession->Stop();
    observer.Shutdown();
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
