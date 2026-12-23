#pragma once

// Fixed-buffer timeline of CPU (and, via Add, GPU) scopes.
// Recording never allocates and never waits on the device.  Dump() is the only
// place that writes the timeline, and it is called from a key or at exit.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iterator>
#include <set>
#include <vector>

namespace GPUDDA {
namespace detail {
    class RollingMedian {
    private:
        size_t k;
        std::multiset<double> low;
        std::multiset<double> high;
        std::deque<double> history;

        void rebalance() {
            if (low.size() > high.size() + 1) {
                high.insert(*low.rbegin());
                low.erase(std::prev(low.end()));
            }
            else if (high.size() > low.size()) {
                low.insert(*high.begin());
                high.erase(high.begin());
            }
        }

    public:
        explicit RollingMedian(size_t window_size) : k(window_size) {}

        void add(double val) {
            if (history.size() == k) {
                remove(history.front());
                history.pop_front();
            }

            history.push_back(val);

            if (low.empty() || val <= *low.rbegin())
                low.insert(val);
            else
                high.insert(val);

            rebalance();
        }

        void remove(double val) {
            auto it = low.find(val);

            if (it != low.end()) {
                low.erase(it);
            }
            else {
                auto it2 = high.find(val);
                if (it2 != high.end())
                    high.erase(it2);
            }

            rebalance();
        }

        double getMedian() const {
            if (low.empty()) return 0.0;

            if (low.size() > high.size())
                return *low.rbegin();

            return (*low.rbegin() + *high.begin()) / 2.0;
        }

        size_t size() const {
            return history.size();
        }

        template<typename F>
        void forEach(F&& fn) const {
            for (double val : history)
                fn(val);
        }
    };
} // namespace detail

class FrameProfiler {
    static constexpr size_t stutter_history_buffer_size_ = 100;
	detail::RollingMedian timing_median_{ stutter_history_buffer_size_ };

public:
    static constexpr int kMaxNames = 64;
    static constexpr int kMaxSamples = 16384;
    static constexpr int kMaxDepth = 16;
    static constexpr int kMaxStutters = 48;
    static constexpr int kMaxScopesPerFrame = 96;
    static constexpr int kMaxCounterFrames = 8192;

    struct Sample {
        uint64_t frame = 0;
        const char* name = nullptr;
        double startUs = 0;   // microseconds since the profiler epoch
        float durUs = 0;
        uint8_t depth = 0;
        uint8_t gpu = 0;
    };

    static FrameProfiler& Get() {
        static FrameProfiler p;
        return p;
    }

    void SetEnabled(bool on) { enabled_ = on; }
    bool Enabled() const { return enabled_; }
    void SetPath(const char* path) {
        if (!path) return;
        std::snprintf(path_, sizeof(path_), "%s", path);
        dumpOnExit_ = true;
    }
    const char* Path() const { return path_; }
    bool DumpOnExit() const { return dumpOnExit_; }
    uint64_t Frame() const { return frame_; }
    uint32_t Dropped() const { return dropped_; }

    double NowUs() {
        using clock = std::chrono::steady_clock;
        if (!haveEpoch_) {
            epoch_ = clock::now();
            haveEpoch_ = true;
        }
        return std::chrono::duration<double, std::micro>(clock::now() - epoch_).count();
    }

    void BeginFrame(uint64_t frame) {
        if (!enabled_) return;
        // The previous frame runs through the swap and the loop tail, so close it here.
        if (frameOpen_) EndFrame();
        frame_ = frame;
        frameStartUs_ = NowUs();
        depth_ = 0;
        frameOpen_ = true;
    }

    void EndFrame() {
        if (!enabled_ || !frameOpen_) return;
        const double now = NowUs();
        const double dur = now - frameStartUs_;
        Add("frame", frame_, frameStartUs_, static_cast<float>(dur), 0, false);

        auto median = timing_median_.getMedian();
        std::vector<double> deviations;
        deviations.reserve(timing_median_.size());
        timing_median_.forEach([&](double t) {
            deviations.push_back(std::abs(t - median));
        });
        std::sort(deviations.begin(), deviations.end());
        double mad = 0.0;
        if (!deviations.empty()) {
            size_t n = deviations.size();
            mad = n % 2
                ? deviations[n / 2]
                : (deviations[n / 2 - 1] + deviations[n / 2]) / 2.0;
        }
        double score = (dur - median) / (1.4826 * mad + 1e-6);
        bool stutter = score > 3.0;
        timing_median_.add(dur);

        if (stutter) KeepStutter(frame_, dur);
        frameOpen_ = false;
    }

    void Begin(const char* name) {
        if (!enabled_) return;
        if (depth_ >= kMaxDepth) { ++dropped_; return; }
        stack_[depth_] = Open{ name, NowUs(), static_cast<uint8_t>(depth_) };
        ++depth_;
    }

    void End() {
        if (!enabled_ || depth_ <= 0) return;
        const Open open = stack_[--depth_];
        const double now = NowUs();
        Add(open.name, frame_, open.startUs, static_cast<float>(now - open.startUs), open.depth, false);
    }

    // One value for this frame, drawn as a counter track in Perfetto.  Fixed buffer, no allocation.
    void Counter(const char* name, double value) {
        if (!enabled_ || !name) return;
        CounterSample& c = counters_[counterWrite_ % kMaxCounterFrames];
        c.frame = frame_;
        c.name = Intern(name);
        c.value = value;
        c.tsUs = NowUs();
        ++counterWrite_;
    }

    void Add(const char* name, uint64_t frame, double startUs, float durUs, uint8_t depth, bool gpu) {
        if (!enabled_ || !name) return;
        Sample s;
        s.frame = frame;
        s.name = Intern(name);
        s.startUs = startUs;
        s.durUs = durUs;
        s.depth = depth;
        s.gpu = gpu ? 1u : 0u;
        samples_[write_ % kMaxSamples] = s;
        ++write_;
        for (int i = 0; i < stutterN_; ++i) {
            Stutter& st = stutters_[i];
            if (st.frame == frame && st.n < kMaxScopesPerFrame)
                st.samples[st.n++] = s;
        }
    }

    // Longest CPU scopes of the frame that just ended.  No allocation.
    int LastFrame(const char** names, float* ms, int cap) const {
        if (cap <= 0 || write_ == 0) return 0;
        const uint32_t n = write_ < static_cast<uint32_t>(kMaxSamples) ? write_ : static_cast<uint32_t>(kMaxSamples);
        const uint32_t look = n < 160u ? n : 160u;
        int found = 0;
        for (uint32_t k = 0; k < look; ++k) {
            const Sample& s = samples_[(write_ - 1 - k) % kMaxSamples];
            if (s.frame != frame_ || s.gpu || s.name == nullptr) continue;
            if (std::strcmp(s.name, "frame") == 0) continue;
            int at = found;
            while (at > 0 && ms[at - 1] < s.durUs / 1000.0f) {
                if (at < cap) { ms[at] = ms[at - 1]; names[at] = names[at - 1]; }
                --at;
            }
            if (at < cap) {
                ms[at] = s.durUs / 1000.0f;
                names[at] = s.name;
                if (found < cap) ++found;
            }
        }
        return found;
    }

    bool Dump(const char* path) const {
        const char* file = (path && path[0]) ? path : path_;
        FILE* out = std::fopen(file, "wb");
        if (!out) return false;
        std::fprintf(out, "{\"traceEvents\":[\n");
        std::fprintf(out,
            "{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":1,\"args\":{\"name\":\"VoxelApp\"}},\n");
        std::fprintf(out,
            "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":1,\"args\":{\"name\":\"CPU\"}},\n");
        std::fprintf(out,
            "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":2,\"args\":{\"name\":\"GPU\"}},\n");
        bool first = true;
        const uint32_t n = write_ < static_cast<uint32_t>(kMaxSamples) ? write_ : static_cast<uint32_t>(kMaxSamples);
        const uint32_t begin = write_ - n;
        auto emit = [&](const Sample& s) {
            if (!s.name) return;
            if (!first) std::fprintf(out, ",\n");
            first = false;
            std::fprintf(out,
                "{\"name\":\"%s\",\"ph\":\"X\",\"ts\":%.3f,\"dur\":%.3f,\"pid\":1,\"tid\":%d,\"args\":{\"frame\":%llu}}",
                s.name, s.startUs, static_cast<double>(s.durUs), s.gpu ? 2 : 1,
                static_cast<unsigned long long>(s.frame));
        };
        uint64_t oldest = ~0ull;
        for (uint32_t i = 0; i < n; ++i) {
            const Sample& s = samples_[(begin + i) % kMaxSamples];
            if (s.frame < oldest) oldest = s.frame;
            emit(s);
        }
        for (int i = 0; i < stutterN_; ++i) {
            if (stutters_[i].frame >= oldest) continue;   // still inside the ring
            for (int k = 0; k < stutters_[i].n; ++k) emit(stutters_[i].samples[k]);
        }
        const uint32_t nc = counterWrite_ < static_cast<uint32_t>(kMaxCounterFrames) ? counterWrite_ : static_cast<uint32_t>(kMaxCounterFrames);
        const uint32_t cbegin = counterWrite_ - nc;
        for (uint32_t i = 0; i < nc; ++i) {
            const CounterSample& c = counters_[(cbegin + i) % kMaxCounterFrames];
            if (!c.name) continue;
            if (!first) std::fprintf(out, ",\n");
            first = false;
            std::fprintf(out, "{\"name\":\"%s\",\"ph\":\"C\",\"ts\":%.3f,\"pid\":1,\"args\":{\"%s\":%.4f}}",
                c.name, c.tsUs, c.name, c.value);
        }
        std::fprintf(out, "\n]}\n");
        std::fclose(out);
        return true;
    }

    void PrintSummary() const {
        struct Acc { const char* name; int n; double sumUs; float maxUs; int gpu; };
        Acc acc[kMaxNames] = {};
        int accN = 0;
        const uint32_t n = write_ < static_cast<uint32_t>(kMaxSamples) ? write_ : static_cast<uint32_t>(kMaxSamples);
        const uint32_t begin = write_ - n;
        for (uint32_t i = 0; i < n; ++i) {
            const Sample& s = samples_[(begin + i) % kMaxSamples];
            if (!s.name) continue;
            int a = 0;
            for (; a < accN; ++a) if (acc[a].name == s.name) break;
            if (a == accN && accN < kMaxNames) acc[accN++] = Acc{ s.name, 0, 0, 0, s.gpu };
            if (a >= accN) continue;
            ++acc[a].n;
            acc[a].sumUs += s.durUs;
            if (s.durUs > acc[a].maxUs) acc[a].maxUs = s.durUs;
        }
        for (int i = 1; i < accN; ++i) {
            Acc v = acc[i];
            int j = i;
            while (j > 0 && acc[j - 1].maxUs < v.maxUs) { acc[j] = acc[j - 1]; --j; }
            acc[j] = v;
        }
        std::printf("[Timeline] %u scopes, %u dropped, %d stutter frames\n",
            n, dropped_, stutterN_);
        std::printf("[Timeline] %-24s %7s %8s %8s\n", "scope", "n", "avg ms", "max ms");
        for (int i = 0; i < accN; ++i) {
            const double avg = acc[i].n ? acc[i].sumUs / acc[i].n / 1000.0 : 0;
            std::printf("[Timeline] %-24s %7d %8.3f %8.3f%s\n",
                acc[i].name, acc[i].n, avg, acc[i].maxUs / 1000.0, acc[i].gpu ? "  gpu" : "");
        }
        const int shown = stutterN_ < 8 ? stutterN_ : 8;
        for (int i = 0; i < shown; ++i) {
            const Stutter& st = stutters_[(stutterNext_ - 1 - i + kMaxStutters) % kMaxStutters];
            if (!st.frame && st.frameUs <= 0) continue;
            std::printf("[Timeline] stutter frame %llu  %.2f ms", static_cast<unsigned long long>(st.frame), st.frameUs / 1000.0);
            // Worst few scopes in that frame.
            int best[4];
            float bestUs[4] = {};
            int m = 0;
            for (int k = 0; k < st.n; ++k) {
                if (!st.samples[k].name || std::strcmp(st.samples[k].name, "frame") == 0) continue;
                const float d = st.samples[k].durUs;
                if (m == 4 && d <= bestUs[3]) continue;
                int at = m < 4 ? m : 3;
                if (m < 4) ++m;
                while (at > 0 && bestUs[at - 1] < d) {
                    bestUs[at] = bestUs[at - 1];
                    best[at] = best[at - 1];
                    --at;
                }
                bestUs[at] = d;
                best[at] = k;
            }
            for (int t = 0; t < m; ++t)
                std::printf("  %s=%.2f", st.samples[best[t]].name, bestUs[t] / 1000.0);
            std::printf("\n");
        }
    }

private:
    struct CounterSample { uint64_t frame = 0; const char* name = nullptr; double value = 0; double tsUs = 0; };
    struct Open { const char* name; double startUs; uint8_t depth; };
    struct Stutter {
        uint64_t frame = 0;
        double frameUs = 0;
        int n = 0;
        Sample samples[kMaxScopesPerFrame] = {};
    };

    const char* Intern(const char* name) {
        for (int i = 0; i < nameN_; ++i)
            if (std::strcmp(names_[i], name) == 0) return names_[i];
        if (nameN_ >= kMaxNames) return name;
        names_[nameN_++] = name;
        return name;
    }

    void KeepStutter(uint64_t frame, double frameUs) {
        Stutter& st = stutters_[stutterNext_ % kMaxStutters];
        st.frame = frame;
        st.frameUs = frameUs;
        st.n = 0;
        const uint32_t n = write_ < static_cast<uint32_t>(kMaxSamples) ? write_ : static_cast<uint32_t>(kMaxSamples);
        const uint32_t look = n < 160u ? n : 160u;
        for (uint32_t k = 0; k < look && st.n < kMaxScopesPerFrame; ++k) {
            const Sample& s = samples_[(write_ - 1 - k) % kMaxSamples];
            if (s.frame == frame) st.samples[st.n++] = s;
        }
        // Walk was newest-first.  Reverse so the trace stays in call order.
        for (int i = 0; i < st.n / 2; ++i) {
            Sample tmp = st.samples[i];
            st.samples[i] = st.samples[st.n - 1 - i];
            st.samples[st.n - 1 - i] = tmp;
        }
        stutterNext_ = (stutterNext_ + 1) % kMaxStutters;
        if (stutterN_ < kMaxStutters) ++stutterN_;
    }

    bool enabled_ = true;
    bool dumpOnExit_ = false;
    bool haveEpoch_ = false;
    std::chrono::steady_clock::time_point epoch_{};
    double frameStartUs_ = 0;
    uint64_t frame_ = 0;
    uint32_t dropped_ = 0;
    bool frameOpen_ = false;
    uint32_t write_ = 0;
    uint32_t counterWrite_ = 0;
    int depth_ = 0;
    int nameN_ = 0;
    int stutterN_ = 0;
    int stutterNext_ = 0;
    Open stack_[kMaxDepth] = {};
    const char* names_[kMaxNames] = {};
    Sample samples_[kMaxSamples] = {};
    CounterSample counters_[kMaxCounterFrames] = {};
    Stutter stutters_[kMaxStutters] = {};
    char path_[260] = "frame-timeline.json";
};

struct CpuScope {
    bool active;
    explicit CpuScope(const char* name) : active(name && FrameProfiler::Get().Enabled()) {
        if (active) FrameProfiler::Get().Begin(name);
    }
    ~CpuScope() { if (active) FrameProfiler::Get().End(); }
    CpuScope(const CpuScope&) = delete;
    CpuScope& operator=(const CpuScope&) = delete;
};

} // namespace GPUDDA
