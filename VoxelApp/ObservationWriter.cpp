#define _CRT_SECURE_NO_WARNINGS
#include "ObservationWriter.h"
#include "PngWrite.h"
#include "PostProcess.cuh"
#include "FrameProfiler.h"

#include <SDL.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <sstream>

namespace {

// 5x7 glyphs for ASCII 32..90 (space through Z). Lowercase is drawn as uppercase.
const uint8_t kFont[][7] = {
    {0x00,0x00,0x00,0x00,0x00,0x00,0x00}, // space
    {0x04,0x04,0x04,0x04,0x04,0x00,0x04}, // !
    {0x0A,0x0A,0x00,0x00,0x00,0x00,0x00}, // "
    {0x0A,0x1F,0x0A,0x0A,0x1F,0x0A,0x00}, // #
    {0x04,0x0F,0x14,0x0E,0x05,0x1E,0x04}, // $
    {0x19,0x1A,0x02,0x04,0x08,0x0B,0x13}, // %
    {0x08,0x14,0x14,0x08,0x15,0x12,0x0D}, // &
    {0x04,0x04,0x00,0x00,0x00,0x00,0x00}, // '
    {0x02,0x04,0x08,0x08,0x08,0x04,0x02}, // (
    {0x08,0x04,0x02,0x02,0x02,0x04,0x08}, // )
    {0x00,0x04,0x15,0x0E,0x15,0x04,0x00}, // *
    {0x00,0x04,0x04,0x1F,0x04,0x04,0x00}, // +
    {0x00,0x00,0x00,0x00,0x00,0x04,0x08}, // ,
    {0x00,0x00,0x00,0x1F,0x00,0x00,0x00}, // -
    {0x00,0x00,0x00,0x00,0x00,0x00,0x04}, // .
    {0x01,0x02,0x02,0x04,0x08,0x08,0x10}, // /
    {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}, // 0
    {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}, // 1
    {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}, // 2
    {0x0E,0x11,0x01,0x06,0x01,0x11,0x0E}, // 3
    {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}, // 4
    {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}, // 5
    {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}, // 6
    {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}, // 7
    {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}, // 8
    {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}, // 9
    {0x00,0x04,0x00,0x00,0x04,0x00,0x00}, // :
    {0x00,0x04,0x00,0x00,0x04,0x04,0x08}, // ;
    {0x02,0x04,0x08,0x10,0x08,0x04,0x02}, // <
    {0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}, // =
    {0x08,0x04,0x02,0x01,0x02,0x04,0x08}, // >
    {0x0E,0x11,0x01,0x02,0x04,0x00,0x04}, // ?
    {0x0E,0x11,0x17,0x15,0x17,0x10,0x0E}, // @
    {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}, // A
    {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}, // B
    {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}, // C
    {0x1E,0x11,0x11,0x11,0x11,0x11,0x1E}, // D
    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}, // E
    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}, // F
    {0x0E,0x11,0x10,0x17,0x11,0x11,0x0E}, // G
    {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}, // H
    {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}, // I
    {0x01,0x01,0x01,0x01,0x11,0x11,0x0E}, // J
    {0x11,0x12,0x14,0x18,0x14,0x12,0x11}, // K
    {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}, // L
    {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}, // M
    {0x11,0x19,0x15,0x13,0x11,0x11,0x11}, // N
    {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}, // O
    {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}, // P
    {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}, // Q
    {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}, // R
    {0x0E,0x11,0x10,0x0E,0x01,0x11,0x0E}, // S
    {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}, // T
    {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}, // U
    {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}, // V
    {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}, // W
    {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}, // X
    {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}, // Y
    {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}, // Z
};

const char* DebugViewName(int mode)
{
    switch (mode) {
    case 1: return "LOD";
    case 2: return "STEPS";
    case 3: return "SHADING";
    case 4: return "NORMALS";
    default: return "SHADED";
    }
}

void PutPixel(std::vector<uint8_t>& img, int w, int h, int x, int y, uint8_t r, uint8_t g, uint8_t b)
{
    if (x < 0 || y < 0 || x >= w || y >= h) return;
    uint8_t* p = img.data() + (static_cast<size_t>(y) * w + x) * 4;
    p[0] = r; p[1] = g; p[2] = b; p[3] = 255;
}

void FillRect(std::vector<uint8_t>& img, int w, int h, int x0, int y0, int rw, int rh,
              uint8_t r, uint8_t g, uint8_t b)
{
    for (int y = y0; y < y0 + rh; ++y)
        for (int x = x0; x < x0 + rw; ++x)
            PutPixel(img, w, h, x, y, r, g, b);
}

void DrawChar(std::vector<uint8_t>& img, int w, int h, int x, int y, char ch, int scale)
{
    if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    if (ch < 32 || ch > 90) ch = '?';
    const uint8_t* g = kFont[ch - 32];
    for (int row = 0; row < 7; ++row) {
        for (int col = 0; col < 5; ++col) {
            if (((g[row] >> (4 - col)) & 1) == 0) continue;
            for (int sy = 0; sy < scale; ++sy)
                for (int sx = 0; sx < scale; ++sx)
                    PutPixel(img, w, h, x + col * scale + sx, y + row * scale + sy, 240, 240, 240);
        }
    }
}

void DrawText(std::vector<uint8_t>& img, int w, int h, int x, int y, const std::string& text, int scale)
{
    int cx = x;
    for (char ch : text) {
        DrawChar(img, w, h, cx, y, ch, scale);
        cx += 6 * scale;
    }
}

void DownsampleBox(const std::vector<uint8_t>& src, int sw, int sh,
                   std::vector<uint8_t>& dst, int dw, int dh)
{
    dst.assign(static_cast<size_t>(dw) * dh * 4, 255);
    for (int y = 0; y < dh; ++y) {
        const int y0 = y * sh / dh;
        const int y1 = std::max(y0 + 1, (y + 1) * sh / dh);
        for (int x = 0; x < dw; ++x) {
            const int x0 = x * sw / dw;
            const int x1 = std::max(x0 + 1, (x + 1) * sw / dw);
            int r = 0, g = 0, b = 0, n = 0;
            for (int yy = y0; yy < y1; ++yy) {
                for (int xx = x0; xx < x1; ++xx) {
                    const uint8_t* p = src.data() + (static_cast<size_t>(yy) * sw + xx) * 4;
                    r += p[0]; g += p[1]; b += p[2];
                    ++n;
                }
            }
            uint8_t* o = dst.data() + (static_cast<size_t>(y) * dw + x) * 4;
            o[0] = static_cast<uint8_t>(r / n);
            o[1] = static_cast<uint8_t>(g / n);
            o[2] = static_cast<uint8_t>(b / n);
            o[3] = 255;
        }
    }
}

std::string JsonEscape(const std::string& s)
{
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\' || c == '"') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n') o += "\\n";
        else o.push_back(c);
    }
    return o;
}

double Percentile(std::vector<double> v, double p)
{
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const size_t i = std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5));
    return v[i];
}

} // namespace

bool ObservationWriter::Init(uint32_t width, uint32_t height, const std::string& dir)
{
    width_ = width;
    height_ = height;
    dir_ = dir;
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    const size_t bytes = static_cast<size_t>(width_) * height_ * 4;
    if (cudaMalloc(&d_rgba_, bytes) != cudaSuccess) {
        d_rgba_ = nullptr;
        return false;
    }
    return true;
}

void ObservationWriter::Shutdown()
{
    if (d_rgba_) {
        cudaFree(d_rgba_);
        d_rgba_ = nullptr;
    }
}

bool ObservationWriter::Readback(const void* d_bgra16, cudaStream_t stream, std::vector<uint8_t>& rgba)
{
    if (!d_rgba_ || !d_bgra16) return false;
    GPUDDA::Graphics::ConvertToRgba8(d_bgra16, d_rgba_, width_, height_, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    rgba.resize(static_cast<size_t>(width_) * height_ * 4);
    return cudaMemcpy(rgba.data(), d_rgba_, rgba.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool ObservationWriter::WritePng(const std::string& path, const std::vector<uint8_t>& rgba, int width, int height) const
{
    return PngWrite::WriteRgba(path.c_str(), rgba.data(), width, height);
}

bool ObservationWriter::WriteBmp(const std::string& path, const std::vector<uint8_t>& rgba) const
{
    std::vector<uint32_t> bgra(static_cast<size_t>(width_) * height_);
    for (size_t i = 0; i < bgra.size(); ++i) {
        const uint8_t* p = rgba.data() + i * 4;
        bgra[i] = static_cast<uint32_t>(p[2])
            | (static_cast<uint32_t>(p[1]) << 8)
            | (static_cast<uint32_t>(p[0]) << 16)
            | (static_cast<uint32_t>(p[3]) << 24);
    }
    SDL_Surface* surf = SDL_CreateRGBSurfaceFrom(bgra.data(), static_cast<int>(width_), static_cast<int>(height_), 32,
        static_cast<int>(width_ * sizeof(uint32_t)), 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000);
    if (!surf) return false;
    const int rc = SDL_SaveBMP(surf, path.c_str());
    SDL_FreeSurface(surf);
    return rc == 0;
}

void ObservationWriter::MakeOverlay(const std::vector<uint8_t>& shaded, const ObserveHud& hud,
                                    std::vector<uint8_t>& overlay) const
{
    overlay = shaded;
    const int w = static_cast<int>(width_);
    const int h = static_cast<int>(height_);
    FillRect(overlay, w, h, 8, 8, 620, 118, 8, 10, 16);
    char line[160];
    const int scale = 2;
    int y = 14;
    auto emit = [&](const char* text) {
        DrawText(overlay, w, h, 16, y, text, scale);
        y += 16;
    };
    std::snprintf(line, sizeof(line), "FPS %.0f   FRAME %.1f MS   KERNEL %.1f MS", hud.fps, hud.frameMs, hud.kernelMs);
    emit(line);
    std::snprintf(line, sizeof(line), "CAM %.1f %.1f %.1f   YAW %.1f   PITCH %.1f",
                  hud.camX, hud.camY, hud.camZ, hud.yawDeg, hud.pitchDeg);
    emit(line);
    std::snprintf(line, sizeof(line), "LOADED %u/%u   QUEUE %u   FLIGHT %u   POOL %u/%u MB",
                  hud.loaded, hud.total, hud.queued, hud.inFlight, hud.poolUsedMb, hud.poolTotalMb);
    emit(line);
    std::snprintf(line, sizeof(line), "VIEW %s   SETTLED %s", DebugViewName(hud.debugView), hud.settled ? "YES" : "NO");
    emit(line);
}

void ObservationWriter::MakeContact(const std::vector<uint8_t>& shaded,
                                    const std::vector<uint8_t>& lod,
                                    const std::vector<uint8_t>& normals,
                                    const std::vector<uint8_t>& steps,
                                    std::vector<uint8_t>& contact, int& outW, int& outH) const
{
    const int panelW = 480;
    const int panelH = 270;
    outW = panelW * 4;
    outH = panelH + 18;
    contact.assign(static_cast<size_t>(outW) * outH * 4, 255);
    FillRect(contact, outW, outH, 0, 0, outW, outH, 12, 12, 16);

    const std::vector<uint8_t>* panels[4] = { &shaded, &lod, &normals, &steps };
    const char* labels[4] = { "SHADED", "LOD", "NORMALS", "STEPS" };
    std::vector<uint8_t> small;
    for (int i = 0; i < 4; ++i) {
        DownsampleBox(*panels[i], static_cast<int>(width_), static_cast<int>(height_), small, panelW, panelH);
        for (int y = 0; y < panelH; ++y) {
            const uint8_t* src = small.data() + static_cast<size_t>(y) * panelW * 4;
            uint8_t* dst = contact.data() + (static_cast<size_t>(y) * outW + i * panelW) * 4;
            std::copy(src, src + panelW * 4, dst);
        }
        DrawText(contact, outW, outH, i * panelW + 8, panelH + 4, labels[i], 2);
    }
}

std::string ObservationWriter::FileFor(int id, const char* suffix) const
{
    char name[64];
    std::snprintf(name, sizeof(name), "%04d_%s", id, suffix);
    return (std::filesystem::path(dir_) / name).string();
}

std::string ObservationWriter::StateJson(const ObserveState& s) const
{
    std::ostringstream o;
    o.setf(std::ios::fixed);
    o.precision(3);
    o << "{"
      << "\"frame\":" << s.frame
      << ",\"settled\":" << (s.hud.settled ? "true" : "false")
      << ",\"settle_frames\":" << s.settleFrames
      << ",\"fps\":" << s.hud.fps
      << ",\"frame_ms\":" << s.hud.frameMs
      << ",\"kernel_ms\":" << s.hud.kernelMs
      << ",\"camera\":{\"x\":" << s.hud.camX << ",\"y\":" << s.hud.camY << ",\"z\":" << s.hud.camZ
      << ",\"yaw\":" << s.hud.yawDeg << ",\"pitch\":" << s.hud.pitchDeg << "}"
      << ",\"debug_view\":" << s.hud.debugView
      << ",\"fxaa\":" << (s.fxaa ? "true" : "false")
      << ",\"bloom\":" << (s.bloom ? "true" : "false")
      << ",\"stats\":" << (s.statsEnabled ? "true" : "false")
      << ",\"lod_threshold\":" << s.lodThreshold
      << ",\"streaming\":{"
      << "\"loaded\":" << s.loaded
      << ",\"total\":" << s.total
      << ",\"in_flight\":" << s.inFlight
      << ",\"queued\":" << s.queued
      << ",\"starved\":" << s.starved
      << ",\"distance_field_valid\":" << (s.distanceFieldValid ? "true" : "false")
      << ",\"lod_bias\":" << s.lodBias
      << ",\"pool_used_mb\":" << s.poolUsedMb
      << ",\"pool_total_mb\":" << s.poolTotalMb
      << ",\"cascades\":" << s.cascades
      << "}"
      << ",\"stream_frame\":{"
      << "\"wait_ms\":" << s.waitMs
      << ",\"evict_ms\":" << s.evictMs
      << ",\"scan_ms\":" << s.scanMs
      << ",\"queue_ms\":" << s.queueMs
      << ",\"integrate_ms\":" << s.integrateMs
      << ",\"upload_ms\":" << s.uploadMs
      << ",\"upload_bytes\":" << s.uploadBytes
      << ",\"integrated\":" << s.integrated
      << "}"
      << "}";
    return o.str();
}

bool ObservationWriter::WriteStateJson(const std::string& path, const ObserveState& state) const
{
    FILE* f = nullptr;
    if (fopen_s(&f, path.c_str(), "wb") != 0 || !f) return false;
    const std::string json = StateJson(state);
    const size_t n = std::fwrite(json.data(), 1, json.size(), f);
    std::fputc('\n', f);
    std::fclose(f);
    return n == json.size();
}

bool ObservationWriter::WriteProfileJson(const std::string& path, const ProfileWindow& window,
                                         const ObserveState& state) const
{
    const char* names[8] = {};
    float ms[8] = {};
    const int nscopes = GPUDDA::FrameProfiler::Get().LastFrame(names, ms, 8);

    double maxFrame = 0, maxKernel = 0, sumFrame = 0;
    int stutters = 0;
    for (double t : window.frameMs) {
        maxFrame = std::max(maxFrame, t);
        sumFrame += t;
        if (t > window.stutterMs) ++stutters;
    }
    for (double t : window.kernelMs) maxKernel = std::max(maxKernel, t);

    std::ostringstream o;
    o.setf(std::ios::fixed);
    o.precision(3);
    o << "{"
      << "\"frames\":" << window.frameMs.size()
      << ",\"p50_ms\":" << Percentile(window.frameMs, 0.50)
      << ",\"p99_ms\":" << Percentile(window.frameMs, 0.99)
      << ",\"max_ms\":" << maxFrame
      << ",\"avg_ms\":" << (window.frameMs.empty() ? 0.0 : sumFrame / window.frameMs.size())
      << ",\"kernel_ms\":" << state.hud.kernelMs
      << ",\"max_kernel_ms\":" << maxKernel
      << ",\"stutters\":" << stutters
      << ",\"stutter_ms\":" << window.stutterMs
      << ",\"scopes\":[";
    for (int i = 0; i < nscopes; ++i) {
        if (i) o << ',';
        o << "{\"name\":\"" << JsonEscape(names[i] ? names[i] : "") << "\",\"ms\":" << ms[i] << "}";
    }
    o << "]"
      << ",\"streaming\":{\"loaded\":" << state.loaded
      << ",\"queued\":" << state.queued
      << ",\"in_flight\":" << state.inFlight
      << ",\"upload_ms\":" << state.uploadMs
      << ",\"integrate_ms\":" << state.integrateMs
      << "}"
      << "}\n";

    FILE* f = nullptr;
    if (fopen_s(&f, path.c_str(), "wb") != 0 || !f) return false;
    const std::string json = o.str();
    const size_t n = std::fwrite(json.data(), 1, json.size(), f);
    std::fclose(f);
    return n == json.size();
}
