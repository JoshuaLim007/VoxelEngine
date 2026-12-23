#pragma once

// GPU scope timer.  cudaEventRecord / cudaEventQuery only: the frame never
// waits.  Elapsed times are copied into FrameProfiler once the events have
// completed, which is a later frame.  Finish() may wait, and is for a dump.

#include "FrameProfiler.h"
#include <cuda_runtime.h>

namespace GPUDDA {

class GpuProfiler {
public:
    static constexpr int kSlots = 96;

    static GpuProfiler& Get() {
        static GpuProfiler p;
        return p;
    }

    // False when the event pool is exhausted or profiling is off.  The matching
    // End must then be skipped so a dropped begin cannot close a different scope.
    bool Begin(const char* name, cudaStream_t stream) {
        if (!FrameProfiler::Get().Enabled()) return false;
        if (!Ensure()) return false;
        // Resolve once per frame from the HUD path. Doing it here queried every live
        // event on every scope begin and showed up as render-thread time.
        int slot = -1;
        for (int i = 0; i < kSlots; ++i) if (!slots_[i].live) { slot = i; break; }
        if (slot < 0) { ++dropped_; return false; }
        Slot& s = slots_[slot];
        s.ended = false;
        s.name = name;
        s.frame = FrameProfiler::Get().Frame();
        s.queuedUs = FrameProfiler::Get().NowUs();
        s.stream = stream;
        if (cudaEventRecord(s.start, stream) != cudaSuccess) return false;
        s.live = true;
        if (openN_ < kMaxOpen) open_[openN_++] = slot;
        return true;
    }

    void End(cudaStream_t stream) {
        for (int i = openN_ - 1; i >= 0; --i) {
            Slot& s = slots_[open_[i]];
            if (s.stream != stream || s.ended) continue;
            if (cudaEventRecord(s.end, stream) == cudaSuccess) s.ended = true;
            else s.live = false;
            open_[i] = open_[--openN_];
            return;
        }
    }

    // Publish scopes whose events have already completed.  Does not wait.
    void Resolve() {
        if (!ready_) return;
        for (int i = 0; i < kSlots; ++i) {
            Slot& s = slots_[i];
            if (!s.live || !s.ended) continue;
            const cudaError_t q = cudaEventQuery(s.end);
            if (q == cudaErrorNotReady) { cudaGetLastError(); continue; }
            if (q != cudaSuccess || cudaEventQuery(s.start) != cudaSuccess) {
                s.live = false;
                continue;
            }
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, s.start, s.end) == cudaSuccess)
                FrameProfiler::Get().Add(s.name, s.frame, s.queuedUs, ms * 1000.0f, 0, true);
            s.live = false;
        }
    }

    // For a dump: wait out the scopes that have already been closed.
    void Finish() {
        if (!ready_) return;
        for (int i = 0; i < kSlots; ++i) {
            Slot& s = slots_[i];
            if (!s.live || !s.ended) continue;
            if (cudaEventSynchronize(s.end) != cudaSuccess) { s.live = false; continue; }
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, s.start, s.end) == cudaSuccess)
                FrameProfiler::Get().Add(s.name, s.frame, s.queuedUs, ms * 1000.0f, 0, true);
            s.live = false;
        }
    }

    uint32_t Dropped() const { return dropped_; }

private:
    static constexpr int kMaxOpen = 16;
    struct Slot {
        cudaEvent_t start = nullptr;
        cudaEvent_t end = nullptr;
        const char* name = nullptr;
        cudaStream_t stream = nullptr;
        uint64_t frame = 0;
        double queuedUs = 0;
        bool live = false;
        bool ended = false;
    };

    bool Ensure() {
        if (ready_) return true;
        if (failed_) return false;
        for (int i = 0; i < kSlots; ++i) {
            if (cudaEventCreate(&slots_[i].start) != cudaSuccess) {
                failed_ = true;
                return false;
            }
            if (cudaEventCreate(&slots_[i].end) != cudaSuccess) {
                cudaEventDestroy(slots_[i].start);
                slots_[i].start = nullptr;
                failed_ = true;
                return false;
            }
        }
        ready_ = true;
        return true;
    }

    Slot slots_[kSlots] = {};
    int open_[kMaxOpen] = {};
    int openN_ = 0;
    bool ready_ = false;
    bool failed_ = false;
    uint32_t dropped_ = 0;
};

struct GpuScope {
    cudaStream_t stream;
    bool active;
    GpuScope(const char* name, cudaStream_t s) : stream(s), active(GpuProfiler::Get().Begin(name, s)) {}
    ~GpuScope() { if (active) GpuProfiler::Get().End(stream); }
    GpuScope(const GpuScope&) = delete;
    GpuScope& operator=(const GpuScope&) = delete;
};

} // namespace GPUDDA
