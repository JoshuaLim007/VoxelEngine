#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

struct ObserveHud
{
    double fps = 0;
    double frameMs = 0;
    double kernelMs = 0;
    double camX = 0, camY = 0, camZ = 0;
    float yawDeg = 0, pitchDeg = 0;
    uint32_t loaded = 0, total = 0, queued = 0, inFlight = 0;
    uint32_t poolUsedMb = 0, poolTotalMb = 0;
    int debugView = 0;
    bool settled = false;
};

struct ObserveState
{
    uint64_t frame = 0;
    ObserveHud hud;
    uint32_t loaded = 0, total = 0, inFlight = 0, queued = 0, starved = 0;
    uint32_t poolUsedMb = 0, poolTotalMb = 0, cascades = 0;
    bool distanceFieldValid = false;
    float lodBias = 0;
    double waitMs = 0, evictMs = 0, scanMs = 0, queueMs = 0, integrateMs = 0, uploadMs = 0;
    uint64_t uploadBytes = 0;
    uint32_t integrated = 0;
    bool fxaa = true;
    bool bloom = true;
    bool statsEnabled = false;
    float lodThreshold = 1.5f;
    int settleFrames = 0;
};

struct ObserveFiles
{
    std::string shaded;
    std::string overlay;
    std::string contact;
    std::string lod;
    std::string normals;
    std::string steps;
    std::string shading;
    std::string state;
    std::string profile;
    std::string timeline;
};

struct ProfileWindow
{
    std::vector<double> frameMs;
    std::vector<double> kernelMs;
    double stutterMs = 16.7;
};

class ObservationWriter
{
public:
    bool Init(uint32_t width, uint32_t height, const std::string& dir);
    void Shutdown();

    const std::string& Dir() const { return dir_; }
    uint32_t Width() const { return width_; }
    uint32_t Height() const { return height_; }

    // Convert the current BGRA16u frame and copy it to host RGBA8.
    bool Readback(const void* d_bgra16, cudaStream_t stream, std::vector<uint8_t>& rgba);

    bool WritePng(const std::string& path, const std::vector<uint8_t>& rgba, int width, int height) const;
    bool WriteBmp(const std::string& path, const std::vector<uint8_t>& rgba) const;

    void MakeOverlay(const std::vector<uint8_t>& shaded, const ObserveHud& hud, std::vector<uint8_t>& overlay) const;
    void MakeContact(const std::vector<uint8_t>& shaded,
                     const std::vector<uint8_t>& lod,
                     const std::vector<uint8_t>& normals,
                     const std::vector<uint8_t>& steps,
                     std::vector<uint8_t>& contact, int& outW, int& outH) const;

    std::string FileFor(int id, const char* suffix) const;
    bool WriteStateJson(const std::string& path, const ObserveState& state) const;
    bool WriteProfileJson(const std::string& path, const ProfileWindow& window,
                          const ObserveState& state) const;
    std::string StateJson(const ObserveState& state) const;

private:
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    std::string dir_;
    void* d_rgba_ = nullptr;
};
