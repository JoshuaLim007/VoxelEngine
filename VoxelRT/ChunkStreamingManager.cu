#include "ChunkStreamingManager.cuh"
#include "VirtualMap.h"
#include "Logger.h"
#include "FrameProfiler.h"
#include "GpuProfiler.h"
#undef min
#undef max

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <iostream>
#include <memory>
#include <thread>

namespace GPUDDA {

namespace {

constexpr int kHalfX = static_cast<int>(WORLD_SC_X / 2);
constexpr int kHalfY = static_cast<int>(WORLD_SC_Y / 2);
constexpr int kHalfZ = static_cast<int>(WORLD_SC_Z / 2);
constexpr int kWindow[3] = {static_cast<int>(WORLD_SC_X), static_cast<int>(WORLD_SC_Y), static_cast<int>(WORLD_SC_Z)};
constexpr int kHalf[3] = {kHalfX, kHalfY, kHalfZ};

constexpr std::chrono::milliseconds kDFCoalesce{150};

// A cascade is rescanned once the camera moved this fraction of its super-chunk size.
constexpr double kRescanFraction = 1.0 / 8.0;

// Run independent host jobs together. The calling thread takes the tail so a single job
// never starts a thread, and the workers join before return.
template <typename Fn>
void ParallelFor(size_t n, Fn&& fn) {
    if (n == 0) return;
    if (n == 1) { fn(0); return; }
    const unsigned hw = std::thread::hardware_concurrency();
    // A full core's worth of new threads costs more than one cascade scan. Four helpers is enough.
    const size_t helpers = std::min<size_t>(4, hw > 1 ? static_cast<size_t>(hw - 1) : 1);
    const size_t spawned = std::min(n - 1, helpers);
    std::vector<std::future<void>> jobs;
    jobs.reserve(spawned);
    for (size_t i = 0; i < spawned; ++i)
        jobs.push_back(std::async(std::launch::async, [&fn, i] { fn(i); }));
    for (size_t i = spawned; i < n; ++i) fn(i);
    for (auto& job : jobs) job.get();
}

} // namespace

// ============================================================
// ChunkStreamingManager
// ============================================================

ChunkStreamingManager::ChunkStreamingManager()
    : virtualMap({ static_cast<int>(WORLD_SC_X), static_cast<int>(WORLD_SC_Y), static_cast<int>(WORLD_SC_Z) }) {
}

ChunkStreamingManager::~ChunkStreamingManager() {
    // Shut down worker threads
    shutdown_.store(true, std::memory_order_relaxed);
    build_queue_cv_.notify_all();
    upload_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();

    // Shut down DF thread
    {
        std::lock_guard<std::mutex> lk(df_mutex_);
        df_shutdown_.store(true, std::memory_order_relaxed);
    }
    df_cv_.notify_all();
    if (df_thread_.joinable()) df_thread_.join();

    cudaDeviceSynchronize();
    if (copy_stream_) cudaStreamDestroy(copy_stream_);
    if (pinned_copies_done_) cudaEventDestroy(pinned_copies_done_);
    for (int i = 0; i < 2; ++i) {
        if (dma_done_[i]) cudaEventDestroy(dma_done_[i]);
        if (dma_staging_[i]) cudaFreeHost(dma_staging_[i]);
    }
    if (pin_staging_ && pin_staging_ != dma_staging_[0] && pin_staging_ != dma_staging_[1])
        cudaFreeHost(pin_staging_);
    if (d_pool_) { cudaFree(d_pool_); d_pool_ = nullptr; }
    for (Cascade& c : cascades_) FreeCascade(c);
}

void ChunkStreamingManager::FreeCascade(Cascade& c) {
    if (c.d_cell_index)  cudaFree(c.d_cell_index);
    if (c.d_sc_lod)      cudaFree(c.d_sc_lod);
    if (c.d_sc_dist)     cudaFree(c.d_sc_dist);
    if (c.d_dist_field)  cudaFree(c.d_dist_field);
    if (c.d_lowres_bits) cudaFree(c.d_lowres_bits);
    if (c.pin_cell_index) cudaFreeHost(c.pin_cell_index);
    if (c.pin_dist_field) cudaFreeHost(c.pin_dist_field);
    if (c.pin_dist_alt) cudaFreeHost(c.pin_dist_alt);
    c.pin_df[0] = nullptr;
    c.pin_df[1] = nullptr;
    if (c.pin_lr_bits)    cudaFreeHost(c.pin_lr_bits);
    if (c.pin_sc_lod)     cudaFreeHost(c.pin_sc_lod);
    if (c.pin_sc_dist)    cudaFreeHost(c.pin_sc_dist);
    if (c.d_col_top)      cudaFree(c.d_col_top);
    if (c.pin_col_top)    cudaFreeHost(c.pin_col_top);
    for (int i = 0; i < 2; ++i) {
        if (c.dma_cell_index[i]) cudaFreeHost(c.dma_cell_index[i]);
        if (c.dma_lr_bits[i])    cudaFreeHost(c.dma_lr_bits[i]);
        if (c.dma_sc_lod[i])     cudaFreeHost(c.dma_sc_lod[i]);
        if (c.dma_sc_dist[i])    cudaFreeHost(c.dma_sc_dist[i]);
        if (c.dma_col_top[i])    cudaFreeHost(c.dma_col_top[i]);
        c.dma_cell_index[i] = nullptr;
        c.dma_lr_bits[i] = nullptr;
        c.dma_sc_lod[i] = nullptr;
        c.dma_sc_dist[i] = nullptr;
        c.dma_col_top[i] = nullptr;
    }
    c.d_col_top = nullptr; c.pin_col_top = nullptr;
    c.d_cell_index = nullptr; c.d_sc_lod = nullptr; c.d_sc_dist = nullptr; c.d_dist_field = nullptr; c.d_lowres_bits = nullptr;
    c.pin_cell_index = nullptr; c.pin_dist_field = nullptr; c.pin_dist_alt = nullptr; c.pin_lr_bits = nullptr; c.pin_sc_lod = nullptr; c.pin_sc_dist = nullptr;
}

// Device + pinned buffers of one cascade, all empty.  Returns false (leaving nothing allocated)
// when the GPU or the host cannot provide them.
bool ChunkStreamingManager::AllocateCascade(Cascade& c) {
    const size_t indices_bytes = static_cast<size_t>(LR_TOTAL) * sizeof(uint32_t);
    const size_t df_bytes      = LR_TOTAL * sizeof(uint8_t);
    const size_t lr_bits_bytes = static_cast<size_t>((LR_TOTAL + 31u) / 32u) * sizeof(uint32_t);

    bool ok = true;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&c.d_cell_index),  indices_bytes) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&c.d_sc_lod),      SC_TOTAL) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&c.d_sc_dist),     SC_TOTAL) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&c.d_dist_field),  df_bytes) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&c.d_lowres_bits), lr_bits_bytes) == cudaSuccess;
    ok = ok && cudaMallocHost(reinterpret_cast<void**>(&c.pin_cell_index), indices_bytes) == cudaSuccess;
    ok = ok && cudaMallocHost(reinterpret_cast<void**>(&c.pin_dist_field), df_bytes) == cudaSuccess;
    ok = ok && cudaMallocHost(reinterpret_cast<void**>(&c.pin_dist_alt), df_bytes) == cudaSuccess;
    ok = ok && cudaMallocHost(reinterpret_cast<void**>(&c.pin_lr_bits),    lr_bits_bytes) == cudaSuccess;
    ok = ok && cudaMallocHost(reinterpret_cast<void**>(&c.pin_sc_lod),     SC_TOTAL) == cudaSuccess;
    ok = ok && cudaMallocHost(reinterpret_cast<void**>(&c.pin_sc_dist),    SC_TOTAL) == cudaSuccess;
    const size_t col_bytes = static_cast<size_t>(WORLD_SC_X) * WORLD_SC_Z * sizeof(int32_t);
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&c.d_col_top), col_bytes) == cudaSuccess;
    ok = ok && cudaMallocHost(reinterpret_cast<void**>(&c.pin_col_top), col_bytes) == cudaSuccess;
    for (int i = 0; i < 2 && ok; ++i) {
        ok = cudaMallocHost(reinterpret_cast<void**>(&c.dma_cell_index[i]), indices_bytes) == cudaSuccess;
        ok = ok && cudaMallocHost(reinterpret_cast<void**>(&c.dma_lr_bits[i]), lr_bits_bytes) == cudaSuccess;
        ok = ok && cudaMallocHost(reinterpret_cast<void**>(&c.dma_sc_lod[i]), SC_TOTAL) == cudaSuccess;
        ok = ok && cudaMallocHost(reinterpret_cast<void**>(&c.dma_sc_dist[i]), SC_TOTAL) == cudaSuccess;
        ok = ok && cudaMallocHost(reinterpret_cast<void**>(&c.dma_col_top[i]), col_bytes) == cudaSuccess;
    }
    if (!ok) {
        cudaGetLastError();
        FreeCascade(c);
        return false;
    }

    cudaMemset(c.d_cell_index, 0xFF, indices_bytes);    // BRICK_EMPTY everywhere
    cudaMemset(c.d_sc_lod, 0, SC_TOTAL);
    cudaMemset(c.d_sc_dist, SC_NOT_RESIDENT, SC_TOTAL);  // every super-chunk is unloaded
    cudaMemset(c.d_dist_field, 0x01, df_bytes);          // dist = 1: no skipping through unloaded space
    cudaMemset(c.d_lowres_bits, 0x00, lr_bits_bytes);    // all empty

    c.pin_df[0] = c.pin_dist_field;
    c.pin_df[1] = c.pin_dist_alt;
    std::memset(c.pin_cell_index, 0xFF, indices_bytes);
    std::memset(c.pin_dist_field, 0x01, df_bytes);
    std::memset(c.pin_dist_alt, 0x01, df_bytes);
    std::memset(c.pin_lr_bits,    0x00, lr_bits_bytes);
    std::memset(c.pin_sc_lod,     0x00, SC_TOTAL);
    std::memset(c.pin_sc_dist,    SC_NOT_RESIDENT, SC_TOTAL);
    // No column can be skipped until the tops are built (0x7F7F7F7F is above any content).
    cudaMemset(c.d_col_top, 0x7F, col_bytes);
    std::memset(c.pin_col_top, 0x7F, col_bytes);

    c.occupancy.assign(LR_TOTAL, 0u);
    c.sc_loaded.assign(SC_TOTAL, 0u);
    c.sc_nonempty.assign(SC_TOTAL, 0u);
    c.sc_top.assign(SC_TOTAL, INT32_MIN);
    c.sc_dirty.assign(SC_TOTAL, 0u);
    c.slots.assign(SC_TOTAL, Slot{});
    c.pending.reserve(SC_TOTAL);
    c.dirty_list.reserve(SC_TOTAL);
    c.df_result.reserve(LR_TOTAL);
    return true;
}

// Distance (in super-chunks, periodic on every axis like the tracer's grid) from each
// super-chunk to the nearest non-empty or unloaded one, with SC_NOT_RESIDENT set on the
// unloaded ones.  Cheap (8k nodes), so it is rebuilt on the main thread whenever a
// super-chunk's state changes and is therefore always consistent with the occupancy that was
// uploaded together with it.
void ChunkStreamingManager::BuildSuperChunkDistance(const Cascade& c, uint8_t* out) {
    constexpr uint8_t kCap = 63;
    std::memset(out, kCap, SC_TOTAL);
    // One queue per calling thread: several cascades rebuild at once.
    thread_local std::vector<uint16_t> queue;
    queue.clear();
    if (queue.capacity() < SC_TOTAL) queue.reserve(SC_TOTAL);
    const uint8_t* loaded = c.sc_loaded.data();
    const uint8_t* nonempty = c.sc_nonempty.data();
    for (uint32_t t = 0; t < SC_TOTAL; ++t) {
        if (!loaded[t] || nonempty[t]) {
            out[t] = 0;
            queue.push_back(static_cast<uint16_t>(t));
        }
    }
    // 26-connected Chebyshev distance on the toroidal window. X and Z are 32, Y is 8.
    static_assert(WORLD_SC_X == 32 && WORLD_SC_Z == 32 && WORLD_SC_Y == 8, "distance wrap uses power-of-two masks");
    for (uint32_t head = 0; head < queue.size(); ++head) {
        const uint32_t t = queue[head];
        const uint8_t next = static_cast<uint8_t>(out[t] + 1u);
        if (next >= kCap) continue;
        const int x = static_cast<int>(t & 31u);
        const int y = static_cast<int>((t >> 5) & 7u);
        const int z = static_cast<int>(t >> 8);
        for (int dz = -1; dz <= 1; ++dz) {
            const int nz = (z + dz + 32) & 31;
            const uint32_t zbase = static_cast<uint32_t>(nz) << 8;
            for (int dy = -1; dy <= 1; ++dy) {
                const int ny = (y + dy + 8) & 7;
                const uint32_t ybase = zbase + (static_cast<uint32_t>(ny) << 5);
                for (int dx = -1; dx <= 1; ++dx) {
                    if (!dx && !dy && !dz) continue;
                    const uint32_t nt = ybase + static_cast<uint32_t>((x + dx + 32) & 31);
                    if (out[nt] <= next) continue;
                    out[nt] = next;
                    queue.push_back(static_cast<uint16_t>(nt));
                }
            }
        }
    }
    for (uint32_t t = 0; t < SC_TOTAL; ++t)
        if (!loaded[t]) out[t] |= SC_NOT_RESIDENT;
}

// Column tops for the tracer's 2.5D skip, coarsest cascade first: a super-chunk without data inherits
// the bound of the coarser cascade at that place (a ray there falls back to it), the coarsest one
// uses the generator's content ceiling.  Only cascades whose chunks or window changed are rebuilt,
// plus the finer ones below them (they inherit from it).  A loaded slot always holds a chunk of the
// current window (others are evicted when the window moves), so sc_loaded / sc_top are enough.
void ChunkStreamingManager::RebuildColumnTops() {
    bool coarserChanged = false;
    for (int k = static_cast<int>(cascades_.size()) - 1; k >= 0; --k) {
        Cascade& c = cascades_[k];
        if (!c.col_tops_dirty && !coarserChanged) continue;
        c.col_tops_dirty = false;
        coarserChanged = true;
        const Cascade* coarse = k + 1 < static_cast<int>(cascades_.size()) ? &cascades_[k + 1] : nullptr;
        const double cellSize = static_cast<double>(STREAM_BRICK_DIM) * c.scale;
        const int32_t ceiling = static_cast<int32_t>(std::ceil(Terrain::ContentMaxY(c.index) / cellSize)) + 1;
        auto wrapAxis = [](int64_t v, int64_t n) { const int64_t r = v % n; return static_cast<uint32_t>(r < 0 ? r + n : r); };
        int32_t contentTop = INT32_MIN;
        for (int iz = 0; iz < kWindow[2]; ++iz) {
            const int64_t kz = c.floor_[2] + iz;
            const uint32_t pz = wrapAxis(kz, WORLD_SC_Z);
            for (int ix = 0; ix < kWindow[0]; ++ix) {
                const int64_t kx = c.floor_[0] + ix;
                const uint32_t px = wrapAxis(kx, WORLD_SC_X);
                // Bound of the coarser cascade where this column has no data (computed once).
                int32_t fallbackTop = ceiling;
                if (coarse && coarse->window_valid) {
                    const uint32_t cpx = wrapAxis(((kx - kHalfX) >> 1) + kHalfX, WORLD_SC_X);
                    const uint32_t cpz = wrapAxis(((kz - kHalfZ) >> 1) + kHalfZ, WORLD_SC_Z);
                    const int32_t ct = coarse->pin_col_top[cpx + cpz * WORLD_SC_X];
                    fallbackTop = ct == INT32_MIN ? INT32_MIN : (ct >= INT32_MAX / 2 ? ceiling : ct * 2);
                }
                int32_t top = INT32_MIN;
                for (int iy = 0; iy < kWindow[1]; ++iy) {
                    const uint32_t phys = px + wrapAxis(c.floor_[1] + iy, WORLD_SC_Y) * WORLD_SC_X + pz * WORLD_SC_X * WORLD_SC_Y;
                    top = std::max(top, c.sc_loaded[phys] ? c.sc_top[phys] : fallbackTop);
                }
                c.pin_col_top[px + pz * WORLD_SC_X] = top;
                contentTop = std::max(contentTop, top);
            }
        }
        c.content_top = contentTop;
        const int32_t* col_src = c.pin_col_top;
        if (dma_ready_) {
            std::memcpy(c.dma_col_top[dma_slot_], c.pin_col_top,
                        static_cast<size_t>(WORLD_SC_X) * WORLD_SC_Z * sizeof(int32_t));
            col_src = c.dma_col_top[dma_slot_];
        }
        cudaMemcpyAsync(c.d_col_top, col_src, static_cast<size_t>(WORLD_SC_X) * WORLD_SC_Z * sizeof(int32_t),
                        cudaMemcpyHostToDevice, copy_stream_);
        frame_profile_.upload_bytes += static_cast<uint64_t>(WORLD_SC_X) * WORLD_SC_Z * sizeof(int32_t);
    }
}
// ============================================================
void ChunkStreamingManager::Init(uint32_t cascade_count) {    cascade_count = std::max(1u, std::min(cascade_count, MAX_CASCADES));
    lr_words_ = (LR_TOTAL + 31u) / 32u;

    // Cascades first (they are required); a GPU that is short on memory gets fewer of them.
    cascades_.resize(cascade_count);
    uint32_t allocated = 0;
    for (uint32_t k = 0; k < cascade_count; ++k) {
        Cascade& c = cascades_[k];
        c.index = static_cast<int>(k);
        c.scale = static_cast<double>(1ull << k);
        c.sc_size = static_cast<double>(SC_VOXEL_DIM) * c.scale;
        if (!AllocateCascade(c)) break;
        ++allocated;
    }
    if (allocated == 0) {
        std::cerr << "[Streaming] Could not allocate the cascade grids\n";
        std::abort();
    }
    if (allocated < cascade_count) {
        std::cerr << "[Streaming] Warning: only " << allocated << " of " << cascade_count
                  << " cascades fit in memory\n";
        cascades_.resize(allocated);
    }

    // The pool is a budget; shrink it if the GPU cannot hold it.
    pool_words_ = POOL_WORDS;
    while (true) {
        const cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&d_pool_),
                                           static_cast<size_t>(pool_words_) * sizeof(uint32_t));
        if (err == cudaSuccess) break;
        cudaGetLastError();
        d_pool_ = nullptr;
        pool_words_ /= 2;
        if (pool_words_ < (16u * 1024u * 1024u)) {
            std::cerr << "[Streaming] Could not allocate a voxel pool\n";
            std::abort();
        }
    }
    free_ranges_.reserve(4096);
    free_ranges_.push_back({0u, pool_words_});
    upload_slots_.resize(MAX_QUEUED_CHUNKS + MAX_WORKER_THREADS + 8);
    ready_.reserve(upload_slots_.size() * 2);
    evict_list_.reserve(SC_TOTAL);
    queue_scratch_.reserve(MAX_QUEUED_CHUNKS + 8);
    cudaEventCreateWithFlags(&pinned_copies_done_, cudaEventDisableTiming);
    if (cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        copy_stream_ = nullptr;   // default stream: correct, but copies wait behind the previous kernel
    }
    freed_scratch_.reserve(static_cast<size_t>(SC_TOTAL) * 2);
    if (cudaMallocHost(reinterpret_cast<void**>(&pin_staging_), static_cast<size_t>(STAGING_WORDS) * sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        pin_staging_ = nullptr;   // fall back to synchronous pool copies
    }
    dma_ready_ = pin_staging_ != nullptr;
    for (int i = 0; i < 2 && dma_ready_; ++i) {
        if (cudaMallocHost(reinterpret_cast<void**>(&dma_staging_[i]), static_cast<size_t>(STAGING_WORDS) * sizeof(uint32_t)) != cudaSuccess ||
            cudaEventCreateWithFlags(&dma_done_[i], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            dma_ready_ = false;
        }
    }
    if (dma_ready_) {
        cudaFreeHost(pin_staging_);
        pin_staging_ = dma_staging_[dma_slot_];
    } else {
        for (int i = 0; i < 2; ++i) {
            if (dma_staging_[i]) { cudaFreeHost(dma_staging_[i]); dma_staging_[i] = nullptr; }
            if (dma_done_[i]) { cudaEventDestroy(dma_done_[i]); dma_done_[i] = nullptr; }
        }
    }
    cascade_count = allocated;

    // Worker threads: leave cores for render thread + DF thread
    const uint32_t hw = std::thread::hardware_concurrency();
    const uint32_t nw = std::max(1u, std::min(MAX_WORKER_THREADS, hw > 4u ? hw - 4u : 1u));
    workers_.reserve(nw);
    for (uint32_t i = 0; i < nw; ++i) {
        workers_.emplace_back(&ChunkStreamingManager::WorkerThread, this);
    }
    df_thread_ = std::thread(&ChunkStreamingManager::DFThread, this);

    std::cerr << "[Streaming] Initialized: " << nw << " workers, " << cascade_count << " cascades, window "
              << WORLD_SC_X << "x" << WORLD_SC_Y << "x" << WORLD_SC_Z << " SC ("
              << LR_DIM_X << "x" << LR_DIM_Y << "x" << LR_DIM_Z << " cells), pool "
              << (static_cast<uint64_t>(pool_words_) * 4 / (1024 * 1024)) << " MB, view distance "
              << (cascades_.back().sc_size * WORLD_SC_X / 2) << " units\n";
}

// ============================================================
// Window / key helpers
// ============================================================
bool ChunkStreamingManager::IsWithinStreamBounds(const ChunkKey& key) const {
    // Keys are world SC + half the window, so the window is [floor(cam / SC), +W).
    const Cascade& c = cascades_[key.c];
    const int64_t k[3] = {key.x, key.y, key.z};
    for (int a = 0; a < 3; ++a) {
        if (k[a] < c.floor_[a] || k[a] >= c.floor_[a] + kWindow[a]) return false;
    }
    return true;
}

uint32_t ChunkStreamingManager::PhysicalSuperChunkIndex(const ChunkKey& key) const {
    // Same order as the tiled Morton cell layout: tile = x + y * WX + z * WX * WY.
    const auto phys = virtualMap.GetPhysicalSlot({ key.x, key.y, key.z });
    return static_cast<uint32_t>(phys[0])
        + static_cast<uint32_t>(phys[1]) * WORLD_SC_X
        + static_cast<uint32_t>(phys[2]) * WORLD_SC_X * WORLD_SC_Y;
}

// ============================================================
// LOD
// ============================================================
float ChunkStreamingManager::ChunkDistance(const ChunkKey& key) const {
    const double sc = cascades_[key.c].sc_size;
    const int64_t k[3] = {key.x, key.y, key.z};
    double d2 = 0.0;
    for (int a = 0; a < 3; ++a) {
        const double lo = static_cast<double>(k[a] - kHalf[a]) * sc;
        const double hi = lo + sc;
        const double c = pred_pos_[a];
        const double d = c < lo ? lo - c : (c > hi ? c - hi : 0.0);
        d2 += d * d;
    }
    return static_cast<float>(std::sqrt(d2));
}

void ChunkStreamingManager::RefreshLodPixels() {
    // K = height / (2 tan(fov/2)). Cached once per frame; LodFloat stays in double so a
    // boundary decision matches the per-call formula.
    const double kPixels = lod_settings_.screen_height /
        (2.0 * std::tan(lod_settings_.fov_degrees * 0.5 * 3.14159265358979323846 / 180.0));
    lod_pixels_ = kPixels > 1e-9 ? kPixels : 1e-9;
}

float ChunkStreamingManager::LodFloat(float distance) const {
    // A voxel of edge s at distance d covers s * K / d pixels.
    const double d = std::max(static_cast<double>(distance), 1.0);
    const double lod = std::log2(lod_settings_.pixel_threshold * d / lod_pixels_) + lod_bias_;
    return static_cast<float>(std::min(std::max(lod, -4.0), 40.0));
}

int ChunkStreamingManager::ResolveLod(float lod_f, int cascade, bool covered, int current_lod) const {
    constexpr int kMax = Terrain::MAX_LOD;
    // Content under a finer cascade is only seen where the finer chunk is missing (the tracer
    // falls back to it) and by shadow rays, so it is kept at a cheap level, deterministically.
    if (covered) return COVERED_LOD;
    // Voxel size is 2^(lod + cascade): the total level splits into cascade + chunk LOD.
    const float rel = lod_f - static_cast<float>(cascade);
    if (current_lod >= 0) {
        const float h = lod_settings_.hysteresis;
        const float lo = current_lod <= 0 ? -1e9f : static_cast<float>(current_lod) - h;
        const float hi = current_lod >= kMax ? 1e9f : static_cast<float>(current_lod) + 1.0f + h;
        if (rel >= lo && rel < hi) return current_lod;
    }
    return std::min(std::max(static_cast<int>(std::floor(rel)), 0), kMax);
}

bool ChunkStreamingManager::LodAcceptable(float lod_f, int cascade, bool covered, int lod) const {
    return ResolveLod(lod_f, cascade, covered, lod) == lod;
}

// Decides what to build for a chunk.  Resident chunks are refined when their LOD is no longer
// acceptable (with hysteresis); a provisional stand-in is refined to the exact canonical LOD.
// Chunks that are not resident whose canonical LOD is expensive first get a cheap stand-in.
bool ChunkStreamingManager::PlanLod(const Slot* resident_slot, int cascade, bool covered, float lod_f,
                                    int& lod, bool& bootstrap) const {
    bootstrap = false;
    if (resident_slot) {
        if (resident_slot->provisional) {
            const int canonical = ResolveLod(lod_f, cascade, covered, -1);
            if (canonical == resident_slot->lod) return false;
            lod = canonical;
            return true;
        }
        if (LodAcceptable(lod_f, cascade, covered, resident_slot->lod)) return false;
        lod = ResolveLod(lod_f, cascade, covered, resident_slot->lod);
        return true;
    }
    const int canonical = ResolveLod(lod_f, cascade, covered, -1);
    if (!covered && canonical < BOOTSTRAP_LOD) {
        lod = BOOTSTRAP_LOD;
        bootstrap = true;
    } else {
        lod = canonical;
    }
    return true;
}

// True when the whole super-chunk lies inside the next finer cascade's resident window.
bool ChunkStreamingManager::IsCoveredByFinerCascade(const ChunkKey& key) const {
    if (key.c == 0) return false;
    const Cascade& f = cascades_[key.c - 1];
    if (!f.window_valid) return false;
    const int64_t k[3] = {key.x, key.y, key.z};
    for (int a = 0; a < 3; ++a) {
        // Super-chunk wsc of this cascade = sub-chunks 2*wsc and 2*wsc + 1 of the finer one.
        const int64_t lo = 2 * (k[a] - kHalf[a]) + kHalf[a];
        if (lo < f.floor_[a] || lo + 1 >= f.floor_[a] + kWindow[a]) return false;
    }
    return true;
}

bool ChunkStreamingManager::HasCoarserData(const ChunkKey& key) const {
    const int64_t w[3] = { static_cast<int64_t>(key.x) - kHalfX, static_cast<int64_t>(key.y) - kHalfY,
                           static_cast<int64_t>(key.z) - kHalfZ };   // world super-chunk of this cascade
    for (int c = key.c + 1; c < static_cast<int>(cascades_.size()); ++c) {
        const int shift = c - key.c;
        const ChunkKey k{ static_cast<ChunkKeyType>((w[0] >> shift) + kHalfX),
                          static_cast<ChunkKeyType>((w[1] >> shift) + kHalfY),
                          static_cast<ChunkKeyType>((w[2] >> shift) + kHalfZ),
                          static_cast<ChunkKeyType>(c) };
        if (!IsWithinStreamBounds(k)) continue;
        const Slot& s = cascades_[c].slots[PhysicalSuperChunkIndex(k)];
        if (s.loaded && s.key == k) return true;
    }
    return false;
}

// Memory-pressure feedback: when the pool is (nearly) full or chunks were refused,
// every chunk is asked for a coarser LOD (8x less memory per level); the bias
// relaxes again once there is headroom.
void ChunkStreamingManager::UpdatePoolPressure() {
    if (frame_ % 30 != 0) return;
    const double used = static_cast<double>(pool_used_words_) / static_cast<double>(pool_words_);
    if (pressure_events_ > 0 || used > 0.9) {
        lod_bias_ = std::min(lod_bias_ + 0.5f, static_cast<float>(Terrain::MAX_LOD));
    } else if (used < 0.6 && lod_bias_ > 0.0f) {
        lod_bias_ = std::max(lod_bias_ - 0.25f, 0.0f);
    }
    pressure_events_ = 0;
}

float ChunkStreamingManager::ChunkPriority(const ChunkKey& key, float distance, bool first_load) const {
    // View alignment: chunks ahead of the camera first, but never starve the rest.
    float align = 1.0f;
    if (distance > 1.0f) {
        const double sc = cascades_[key.c].sc_size;
        const double c[3] = {
            (static_cast<double>(key.x - kHalfX) + 0.5) * sc - pred_pos_[0],
            (static_cast<double>(key.y - kHalfY) + 0.5) * sc - pred_pos_[1],
            (static_cast<double>(key.z - kHalfZ) + 0.5) * sc - pred_pos_[2]};
        const double len = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
        if (len > 1e-6) {
            const double dot = (c[0] * cam_fwd_.x + c[1] * cam_fwd_.y + c[2] * cam_fwd_.z) / len;
            align = static_cast<float>(std::max(dot, 0.0));
        }
    }
    const float weight = 0.55f + 0.45f * align;
    if (first_load && !HasCoarserData(key)) {
        // A hole: nothing at all can be shown here, so these go before everything else.  They are
        // ranked by angular size (distance in units of the chunk's own size), which lets every
        // cascade's near part compete equally and fills the whole view from coarse to fine.
        const float angular = 1.0f / (1.0f + distance / static_cast<float>(cascades_[key.c].sc_size));
        return 16.0f * angular * weight;
    }
    // Absolute distance: near chunks of any cascade beat far ones.
    const float proximity = 1.0f / (1.0f + distance / static_cast<float>(SC_VOXEL_DIM));
    // Other first loads replace a coarser stand-in; refinements only improve quality.
    return (first_load ? 4.0f : 1.0f) * proximity * weight;
}

// ============================================================
void ChunkStreamingManager::NoteTraceFinished(cudaEvent_t done) {
    trace_done_ = done;
}

void ChunkStreamingManager::JoinCopiesTo(cudaStream_t renderStream) const {
    if (pinned_copy_pending_ && pinned_copies_done_)
        cudaStreamWaitEvent(renderStream, pinned_copies_done_, 0);
}

void ChunkStreamingManager::CommitDeferredPins() {
    if (!pending_pin_clears_.empty()) {
        std::lock_guard<std::mutex> occ_lk(occ_mutex_);
        for (const PendingPinClear& item : pending_pin_clears_) {
            Cascade& c = cascades_[item.cascade];
            const uint32_t tile = item.phys * BRICKS_PER_SC;
            for (uint32_t i = 0; i < BRICKS_PER_SC; ++i) {
                const uint32_t idx = tile + i;
                c.pin_cell_index[idx] = BRICK_EMPTY;
                c.pin_lr_bits[idx >> 5] &= ~(1u << (idx & 31u));
            }
        }
        pending_pin_clears_.clear();
    }
    for (Cascade& c : cascades_) {
        if (!c.defer_lod_clear) continue;
        if (c.pin_sc_lod) std::memset(c.pin_sc_lod, 0, SC_TOTAL);
        c.defer_lod_clear = false;
    }
}

void ChunkStreamingManager::ReleaseDmaSlot() {
    for (int i = 0; i < 2; ++i) {
        if (!dma_busy_[i]) continue;
        const cudaError_t q = cudaEventQuery(dma_done_[i]);
        if (q == cudaErrorNotReady) { cudaGetLastError(); continue; }
        dma_busy_[i] = false;
    }
    if (!dma_busy_[0] && !dma_busy_[1]) {
        pinned_copy_pending_ = false;
        std::lock_guard<std::mutex> lk(df_mutex_);
        for (Cascade& c : cascades_) c.df_inflight = -1;
    }
}

void ChunkStreamingManager::EnsureDmaSlotFree() {
    if (!dma_ready_) {
        WaitForPinnedCopies();
        return;
    }
    ReleaseDmaSlot();
    if (!dma_busy_[dma_slot_]) return;
    cudaEventSynchronize(dma_done_[dma_slot_]);
    dma_busy_[dma_slot_] = false;
    ReleaseDmaSlot();
}

void ChunkStreamingManager::WaitForPinnedCopies() {
    if (dma_ready_) {
        // DMA reads the staging slot, not the CPU working grids. Only stall if both slots
        // are still in flight, which means this frame would otherwise reuse a live buffer.
        EnsureDmaSlotFree();
        return;
    }
    if (!pinned_copy_pending_) return;
    // Only the copies out of the pinned buffers must be done before they are rewritten: waiting on
    // an event recorded right after them (not on the whole stream) lets the CPU work of the next frame
    // overlap the render kernel that follows the copies.
    cudaEventSynchronize(pinned_copies_done_);
    pinned_copy_pending_ = false;
    staging_used_ = 0;
    std::lock_guard<std::mutex> lk(df_mutex_);
    for (Cascade& c : cascades_) c.df_inflight = -1;
}

void ChunkStreamingManager::InvalidateDistanceField(Cascade& c) {
    // Stop the tracer from skipping until a rebuild that includes this change is
    // uploaded, and discard any rebuild that started before it.
    {
        std::lock_guard<std::mutex> lk(df_mutex_);
        ++c.df_epoch;
        c.df_rebuild_requested = true;
        c.df_result_ready = false;
        c.df_ready = -1;   // a field already sitting in a pinned buffer is stale
    }
    if (!c.df_all_ones) {
        // Device memset is ordered before this frame's kernel.  Filling the pinned copy on the
        // CPU here was a full-grid stall on every eviction burst (a teleport used to do it once
        // per cascade, on the render thread).
        cudaMemsetAsync(c.d_dist_field, 0x01, LR_TOTAL, copy_stream_);
        c.df_all_ones = true;
        c.df_gpu_dirty = false;
        frame_profile_.upload_bytes += LR_TOTAL;
    }
    df_cv_.notify_one();
}

void ChunkStreamingManager::RequestDistanceFieldRebuild(Cascade& c) {
    {
        std::lock_guard<std::mutex> lk(df_mutex_);
        c.df_rebuild_requested = true;
    }
    df_cv_.notify_one();
}

// ============================================================
// Walk one cascade's whole window: refresh distances, collect work.
// ============================================================
void ChunkStreamingManager::ScanCascade(Cascade& c, std::vector<BuildRequest>& out,
                                       const std::unordered_set<ChunkKey, ChunkKeyHash>* flying) {
    bool skipped_retry = false;
    for (int iz = 0; iz < kWindow[2]; ++iz) {
        for (int iy = 0; iy < kWindow[1]; ++iy) {
            for (int ix = 0; ix < kWindow[0]; ++ix) {
                const ChunkKey key{ static_cast<ChunkKeyType>(c.floor_[0] + ix),
                                    static_cast<ChunkKeyType>(c.floor_[1] + iy),
                                    static_cast<ChunkKeyType>(c.floor_[2] + iz),
                                    static_cast<ChunkKeyType>(c.index) };
                const uint32_t phys = PhysicalSuperChunkIndex(key);
                Slot& s = c.slots[phys];
                const bool resident = s.loaded && s.key == key;

                const float dist = ChunkDistance(key);
                if (resident) s.distance = dist;
                const float lod_f = LodFloat(dist);

                int want = 0;
                bool bootstrap = false;
                const bool covered = IsCoveredByFinerCascade(key);
                if (s.key == key && frame_ < s.retry_frame) { skipped_retry = true; continue; }
                if (!PlanLod(resident ? &s : nullptr, c.index, covered, lod_f, want, bootstrap)) {
                    s.provisional = false;   // a stand-in that already has its canonical LOD is final
                    continue;
                }
                if (flying) {
                    if (!flying->empty() && flying->count(key)) continue;
                } else if (!in_flight_.empty() && in_flight_.count(key)) continue;
                out.push_back({ key, want, ChunkPriority(key, dist, !resident), !resident, bootstrap });
            }
        }
    }
    // Chunks refused by the pool come back after their back-off; keep looking at this cascade.
    if (skipped_retry) c.backlog = true;
}

// ============================================================
void ChunkStreamingManager::UpdateCamera(double cam_x, double cam_y, double cam_z, float3 cam_fwd) {
    frame_profile_ = {};
    // Device stores (pool bricks, cell index, per-chunk LOD) are read by the trace that is still
    // in flight.  Queueing the new LOD's bytes over them made that frame draw a chunk with the new
    // level and the previous brick, which flashes for one frame when the camera is moving fast.
    // The wait is on the copy stream, so the CPU does not block; the following trace waits for the
    // copies via JoinCopiesTo.
    if (trace_done_) {
        cudaStreamWaitEvent(copy_stream_ ? copy_stream_ : nullptr, trace_done_, 0);
        trace_done_ = nullptr;
    }
    // Copies and memsets queued below are timed until FlushUploads records the end event.
    // The CPU wait for the previous DMA is deferred until after the scan, so planning overlaps it.
    copy_scope_open_ = GpuProfiler::Get().Begin("gpu.copies", copy_stream_);
    ++frame_;
    UpdatePoolPressure();
    RefreshLodPixels();

    cam_pos_[0] = cam_x; cam_pos_[1] = cam_y; cam_pos_[2] = cam_z;
    cam_fwd_ = cam_fwd;
    camera_valid_ = true;

    // Smoothed camera velocity -> look-ahead position.  LOD, priority and scanning use it, so
    // chunks refine before the camera gets there; windows and eviction stay on the real position.
    {
        CpuScope predictScope("stream.predict");
        const auto now = std::chrono::steady_clock::now();
        if (have_prev_cam_) {
            const double dt = std::chrono::duration<double>(now - last_camera_time_).count();
            double step2 = 0.0;
            for (int a = 0; a < 3; ++a) { const double d = cam_pos_[a] - prev_cam_[a]; step2 += d * d; }
            if (dt > 1e-4 && step2 < 4096.0 * 4096.0) {
                constexpr double kAlpha = 0.25;
                for (int a = 0; a < 3; ++a)
                    vel_[a] += ((cam_pos_[a] - prev_cam_[a]) / dt - vel_[a]) * kAlpha;
            } else if (dt > 1e-4) {
                // Teleport: the old velocity says nothing about the new place.
                for (int a = 0; a < 3; ++a) vel_[a] = 0.0;
            }
        }
        double speed2 = 0.0;
        for (int a = 0; a < 3; ++a) speed2 += vel_[a] * vel_[a];
        vel_zero_ = speed2 < 1.0;   // below 1 unit/s: stopped, predict exactly the real position
        if (vel_zero_) for (int a = 0; a < 3; ++a) vel_[a] = 0.0;
        double ahead2 = 0.0, ahead[3];
        for (int a = 0; a < 3; ++a) { ahead[a] = vel_[a] * PREDICT_SECONDS; ahead2 += ahead[a] * ahead[a]; }
        const double scale = ahead2 > PREDICT_MAX_DISTANCE * PREDICT_MAX_DISTANCE
                           ? PREDICT_MAX_DISTANCE / std::sqrt(ahead2) : 1.0;
        for (int a = 0; a < 3; ++a) {
            pred_pos_[a] = cam_pos_[a] + ahead[a] * scale;
            prev_cam_[a] = cam_pos_[a];
        }
        have_prev_cam_ = true;
        last_camera_time_ = now;
    }

    // Windows follow the camera; evict resident chunks that left theirs.
    const auto evict0 = std::chrono::steady_clock::now();
    {
    CpuScope evictScope("stream.evict");
    for (Cascade& c : cascades_) {
        int64_t f[3];
        for (int a = 0; a < 3; ++a)
            f[a] = static_cast<int64_t>(std::floor(cam_pos_[a] / c.sc_size));
        const bool changed = !c.window_valid || f[0] != c.floor_[0] || f[1] != c.floor_[1] || f[2] != c.floor_[2];
        if (!changed) continue;
        int64_t shift[3];
        for (int a = 0; a < 3; ++a) {
            const int64_t d = f[a] - c.floor_[a];
            shift[a] = d < 0 ? -d : d;
        }
        // A jump of a whole window shares no slots with the old one.  Per-slot eviction would
        // walk every brick of every chunk and take the occupancy lock thousands of times.
        const bool disjoint = c.window_valid &&
            (shift[0] >= kWindow[0] || shift[1] >= kWindow[1] || shift[2] >= kWindow[2]);
        for (int a = 0; a < 3; ++a) c.floor_[a] = f[a];
        c.window_valid = true;
        c.col_tops_dirty = true;
        col_tops_dirty_ = true;
        c.scanned = false;   // new chunks entered the window: look at them now
        if (disjoint) BulkResetCascade(c);
        else {
            evict_list_.clear();
            for (uint32_t phys = 0; phys < SC_TOTAL; ++phys)
                if (c.slots[phys].loaded && !IsWithinStreamBounds(c.slots[phys].key))
                    evict_list_.push_back(phys);
            EvictSlots(c, evict_list_.data(), static_cast<uint32_t>(evict_list_.size()));
        }
    }
    }
    frame_profile_.evict_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - evict0).count();

    // Stop builds that are no longer useful.
    {
        CpuScope cancelScope("stream.cancel");
        std::lock_guard<std::mutex> lk(build_state_mutex_);
        for (const auto& key : building_) {
            if (!IsWithinStreamBounds(key)) cancel_requested_.insert(key);
        }
    }

    // Scan cascades that may have new work: the camera moved noticeably, the LOD bias changed, or
    // there is something to look at again (a chunk to refine, a pool refusal to retry).  Every cascade
    // keeps its own candidate heap, so a finer cascade can never starve a coarser one.
    const auto scan0 = std::chrono::steady_clock::now();
    {
    CpuScope scanScope("stream.scan");
    std::vector<Cascade*> todo;
    todo.reserve(cascades_.size());
    for (Cascade& c : cascades_) {
        const double thr = c.sc_size * kRescanFraction;
        const double dx = std::fabs(pred_pos_[0] - c.scan_cam[0]);
        const double dy = std::fabs(pred_pos_[1] - c.scan_cam[1]);
        const double dz = std::fabs(pred_pos_[2] - c.scan_cam[2]);
        // Once the camera has stopped, rescan at its exact final position (the prediction has
        // decayed to it), however small the last step was.
        const bool moved = !c.scanned || dx > thr || dy > thr || dz > thr ||
                           (vel_zero_ && (dx > 0.0 || dy > 0.0 || dz > 0.0));
        const bool look_again = c.backlog && c.pending.empty() && frame_ >= c.next_backlog_scan;
        if (!(moved || look_again || c.scan_bias != lod_bias_)) continue;
        todo.push_back(&c);
    }
    frame_profile_.cascades_scanned += static_cast<uint32_t>(todo.size());
    if (!todo.empty()) {
    // Snapshot of keys already being built. Workers do not insert into this map during the scan.
    std::unordered_set<ChunkKey, ChunkKeyHash> flying;
    flying.reserve(in_flight_.size());
    for (const auto& kv : in_flight_) flying.insert(kv.first);
    const double scanCam[3] = { pred_pos_[0], pred_pos_[1], pred_pos_[2] };
    const float bias = lod_bias_;
    const uint64_t frameNow = frame_;
    ParallelFor(todo.size(), [&](size_t i) {
        Cascade& c = *todo[i];
        c.backlog = false;
        c.pending.clear();
        ScanCascade(c, c.pending, &flying);
        std::make_heap(c.pending.begin(), c.pending.end());
        c.scanned = true;
        for (int a = 0; a < 3; ++a) c.scan_cam[a] = scanCam[a];
        c.scan_bias = bias;
        c.next_backlog_scan = frameNow + 4;
    });
    }
    }
    frame_profile_.scan_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - scan0).count();

    // Re-score the queued (not yet building) requests with the new camera, drop the stale ones,
    // then let the best candidates of all cascades take the free places (and the places of
    // queued requests that rank lower).  A request's LOD follows the camera until a worker
    // picks it up.
    const auto queue0 = std::chrono::steady_clock::now();
    {
        CpuScope queueScope("stream.queue");
        std::lock_guard<std::mutex> lk(build_queue_mutex_);
        queue_scratch_.clear();
        while (!build_queue_.empty()) {
            BuildRequest req = build_queue_.top();
            build_queue_.pop();
            if (!IsWithinStreamBounds(req.key)) {
                in_flight_.erase(req.key);
                continue;
            }
            const Slot& s = cascades_[req.key.c].slots[PhysicalSuperChunkIndex(req.key)];
            const bool resident = s.loaded && s.key == req.key;
            const float dist = ChunkDistance(req.key);
            const float lod_f = LodFloat(dist);
            const bool covered = IsCoveredByFinerCascade(req.key);
            int want = 0;
            bool bootstrap = false;
            if (!PlanLod(resident ? &s : nullptr, req.key.c, covered, lod_f, want, bootstrap)) {
                in_flight_.erase(req.key);
                continue;
            }
            req.lod = want;
            req.bootstrap = bootstrap;
            req.first_load = !resident;
            req.priority = ChunkPriority(req.key, dist, req.first_load);
            auto it = in_flight_.find(req.key);
            if (it != in_flight_.end()) it->second.lod = req.lod;
            queue_scratch_.push_back(req);
        }

        // Places left for queued requests: the rest is building or waiting for integration.
        const size_t others = in_flight_.size() - queue_scratch_.size();
        const size_t limit = MAX_QUEUED_CHUNKS > others ? MAX_QUEUED_CHUNKS - others : 0;
        const auto weaker = [](const BuildRequest& a, const BuildRequest& b) { return a.priority < b.priority; };
        std::sort(queue_scratch_.begin(), queue_scratch_.end(), weaker);   // weakest first

        while (true) {
            Cascade* best = nullptr;
            for (Cascade& c : cascades_)
                if (!c.pending.empty() && (!best || c.pending.front().priority > best->pending.front().priority))
                    best = &c;
            if (!best) break;

            const bool full = queue_scratch_.size() >= limit;
            if (full && (queue_scratch_.empty() || best->pending.front().priority <= queue_scratch_.front().priority)) break;

            BuildRequest req = best->pending.front();
            std::pop_heap(best->pending.begin(), best->pending.end());
            best->pending.pop_back();

            // The candidate may be outdated: re-check it against the current state.
            if (!IsWithinStreamBounds(req.key) || in_flight_.count(req.key)) continue;
            const Slot& s = best->slots[PhysicalSuperChunkIndex(req.key)];
            const bool resident = s.loaded && s.key == req.key;
            if (s.key == req.key && frame_ < s.retry_frame) { best->backlog = true; continue; }
            const float dist = ChunkDistance(req.key);
            int want = 0;
            bool bootstrap = false;
            if (!PlanLod(resident ? &s : nullptr, req.key.c, IsCoveredByFinerCascade(req.key), LodFloat(dist),
                         want, bootstrap))
                continue;
            req.lod = want;
            req.bootstrap = bootstrap;
            req.first_load = !resident;
            req.priority = ChunkPriority(req.key, dist, req.first_load);

            if (full) {
                // Make room: the weakest queued request goes back to its cascade's candidates.
                Cascade& back = cascades_[queue_scratch_.front().key.c];
                in_flight_.erase(queue_scratch_.front().key);
                back.pending.push_back(queue_scratch_.front());
                std::push_heap(back.pending.begin(), back.pending.end());
                queue_scratch_.erase(queue_scratch_.begin());
            }
            queue_scratch_.insert(std::lower_bound(queue_scratch_.begin(), queue_scratch_.end(), req, weaker), req);
            in_flight_[req.key] = { req.lod };
        }

        for (const auto& req : queue_scratch_) build_queue_.push(req);
    }
    frame_profile_.queue_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - queue0).count();
    build_queue_cv_.notify_all();

    // Planning above does not touch pinned grids. With DMA slots the CPU working copy can be
    // updated immediately; the wait stays only for the single-buffer fallback.
    const auto wait0 = std::chrono::steady_clock::now();
    {
        CpuScope waitScope("stream.wait");
        if (!dma_ready_) WaitForPinnedCopies();
        else ReleaseDmaSlot();
    }
    frame_profile_.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wait0).count();
    bool pinWork = !pending_pin_clears_.empty();
    if (!pinWork) {
        for (const Cascade& c : cascades_)
            if (c.defer_lod_clear) { pinWork = true; break; }
    }
    if (pinWork) {
        CpuScope pinScope("stream.pin");
        CommitDeferredPins();
    }
}

// ============================================================
bool ChunkStreamingManager::FlushUploads() {
    const auto wait0 = std::chrono::steady_clock::now();
    {
        CpuScope waitScope("stream.wait");
        if (dma_ready_) EnsureDmaSlotFree();
        else WaitForPinnedCopies();
    }
    frame_profile_.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wait0).count();

    DrainUploads();

    uint32_t chunks = 0;
    uint64_t words = 0;
    const auto flush_start = std::chrono::steady_clock::now();
    {
    CpuScope integrateScope("stream.integrate");
    while (ready_begin_ < ready_.size() && chunks < MAX_INTEGRATE_CHUNKS_PER_FRAME &&
           (chunks == 0 || (words < MAX_INTEGRATE_WORDS_PER_FRAME &&
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - flush_start).count()
                                < INTEGRATE_BUDGET_MS))) {
        ChunkBuildResult& r = ready_[ready_begin_];
        const uint32_t word_count = static_cast<uint32_t>(r.data.words.size());
        // One chunk always fits in an empty staging buffer.  If this one does not fit beside what
        // is already queued, leave it for the next frame instead of falling back to a synchronous
        // copy (that copy waits until the in-flight render kernel finishes).
        if (pin_staging_ && word_count > 0 && word_count <= STAGING_WORDS &&
            staging_used_ + word_count > STAGING_WORDS) {
            ++frame_profile_.deferred;
            break;
        }

        ++ready_begin_;
        // The key stays owned until its result is consumed, so a stale result can
        // never race a newer request for the same chunk.
        in_flight_.erase(r.key);
        if (r.canceled || !camera_valid_ || !IsWithinStreamBounds(r.key)) {
            ReleaseWords(std::move(r.data.words));
            continue;
        }

        const Slot& s = cascades_[r.key.c].slots[PhysicalSuperChunkIndex(r.key)];
        const bool resident = s.loaded && s.key == r.key;
        if (resident) {
            if (r.lod == s.lod ||
                !LodAcceptable(LodFloat(ChunkDistance(r.key)), r.key.c, IsCoveredByFinerCascade(r.key), r.lod)) {
                ReleaseWords(std::move(r.data.words));
                continue;
            }
        }
        IntegrateResult(r);
        ReleaseWords(std::move(r.data.words));
        ++chunks;
        words += word_count;
    }
    }
    frame_profile_.integrate_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - flush_start).count();
    frame_profile_.integrated += chunks;
    frame_profile_.integrated_words += static_cast<uint32_t>(words);

    const auto upload0 = std::chrono::steady_clock::now();
    {
        CpuScope uploadScope("stream.upload");
        UploadGPUState();
    }
    frame_profile_.upload_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - upload0).count();
    if (copy_scope_open_) {
        GpuProfiler::Get().End(copy_stream_);
        copy_scope_open_ = false;
    }

    if (ready_begin_ == ready_.size()) {
        ready_.clear();
        ready_begin_ = 0;
    }
    return chunks > 0;
}

// ============================================================
void ChunkStreamingManager::WaitForInitialChunks(double cam_x, double cam_y, double cam_z,
                                                  int radius_sc, double timeout_seconds) {
    std::cerr << "[Streaming] Waiting for chunks within " << radius_sc << " SC of the camera...\n";
    const auto t0 = std::chrono::steady_clock::now();
    const Cascade& c0 = cascades_[0];
    while (true) {
        UpdateCamera(cam_x, cam_y, cam_z, {0.f, 0.f, 1.f});
        FlushUploads();

        bool ready = true;
        for (int dz = -radius_sc; dz <= radius_sc && ready; ++dz)
            for (int dy = -radius_sc; dy <= radius_sc && ready; ++dy)
                for (int dx = -radius_sc; dx <= radius_sc && ready; ++dx) {
                    const ChunkKey key{
                        static_cast<ChunkKeyType>(c0.floor_[0] + kHalfX + dx),
                        static_cast<ChunkKeyType>(c0.floor_[1] + kHalfY + dy),
                        static_cast<ChunkKeyType>(c0.floor_[2] + kHalfZ + dz), 0};
                    const Slot& s = c0.slots[PhysicalSuperChunkIndex(key)];
                    if (!(s.loaded && s.key == key)) ready = false;
                }
        if (ready) break;
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_seconds) {
            std::cerr << "[Streaming] Initial chunk wait timed out\n";
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }
    const StreamingStats st = GetStats();
    std::cerr << "[Streaming] " << st.loaded << " chunks loaded.\n";
}

// ============================================================
// Per-frame table for the tracer.
// ============================================================
CascadeTable ChunkStreamingManager::BuildCascadeTable(double cam_x, double cam_y, double cam_z) const {
    CascadeTable table{};
    table.pool = d_pool_;
    table.dims = make_int3(static_cast<int>(LR_DIM_X), static_cast<int>(LR_DIM_Y), static_cast<int>(LR_DIM_Z));
    table.brick_dim = STREAM_BRICK_DIM;
    table.count = static_cast<int>(cascades_.size());

    const double cam[3] = {cam_x, cam_y, cam_z};
    for (size_t k = 0; k < cascades_.size(); ++k) {
        const Cascade& c = cascades_[k];
        CascadeView& v = table.view[k];
        v.occupancy = c.d_lowres_bits;
        v.indices = c.d_cell_index;
        v.dist = c.d_dist_field;
        v.sc_dist = c.d_sc_dist;
        v.sc_lod = c.d_sc_lod;
        v.col_top = c.d_col_top;
        v.scale = static_cast<float>(c.scale);
        // Highest content of this cascade (column tops, which include what its fallbacks can reach).
        const double cellSize = static_cast<double>(STREAM_BRICK_DIM) * c.scale;
        const double top = c.content_top == INT32_MIN ? -1e30 : static_cast<double>(c.content_top) * cellSize;
        v.y_max_rel = static_cast<float>(std::min(Terrain::ContentMaxY(c.index), top) - cam_y);

        int offset[3];
        float origin[3];
        for (int a = 0; a < 3; ++a) {
            // Camera inside the window's centre super-chunk; its position there in grid units
            // (an SC is 256 grid units in every cascade) is computed in double.
            const int64_t f = static_cast<int64_t>(std::floor(cam[a] / c.sc_size));
            const double within = cam[a] - static_cast<double>(f) * c.sc_size;
            origin[a] = static_cast<float>(within / c.scale + kHalf[a] * static_cast<double>(SC_VOXEL_DIM));
            const int64_t w = kWindow[a];
            offset[a] = static_cast<int>(((f % w) + w) % w) * static_cast<int>(SC_BRICK_DIM);
            v.grid_base[a] = static_cast<long long>((f - kHalf[a]) * static_cast<int64_t>(SC_VOXEL_DIM));
        }
        v.cell_base_y = static_cast<int>(v.grid_base[1] / static_cast<long long>(STREAM_BRICK_DIM));
        v.cell_offset = make_int3(offset[0], offset[1], offset[2]);
        v.origin = make_float3(origin[0], origin[1], origin[2]);
    }
    return table;
}

void ChunkStreamingManager::NoteSlotLoaded(const Cascade& c, const Slot& s) {
    ++stat_loaded_;
    if (s.lod < 5) ++stat_lod_[s.lod];
    if (c.index >= 0 && static_cast<uint32_t>(c.index) < MAX_CASCADES) ++stat_cascade_[c.index];
    stat_data_bricks_ += s.data_bricks;
    stat_solid_bricks_ += s.solid_bricks;
}

void ChunkStreamingManager::NoteSlotUnloaded(const Cascade& c, const Slot& s) {
    if (stat_loaded_ > 0) --stat_loaded_;
    if (s.lod < 5 && stat_lod_[s.lod] > 0) --stat_lod_[s.lod];
    if (c.index >= 0 && static_cast<uint32_t>(c.index) < MAX_CASCADES && stat_cascade_[c.index] > 0)
        --stat_cascade_[c.index];
    stat_data_bricks_ -= std::min(stat_data_bricks_, s.data_bricks);
    stat_solid_bricks_ -= std::min(stat_solid_bricks_, s.solid_bricks);
}

void ChunkStreamingManager::NoteStarved(int cascade, uint32_t phys) {
    for (const StarvedSlot& e : starved_slots_)
        if (e.cascade == cascade && e.phys == phys) return;
    starved_slots_.push_back(StarvedSlot{ cascade, phys });
}

StreamingStats ChunkStreamingManager::GetStats() const {
    StreamingStats st;
    st.cascades = static_cast<uint32_t>(cascades_.size());
    st.total_chunks = st.cascades * SC_TOTAL;
    st.distance_field_valid = true;
    st.loaded = stat_loaded_;
    for (int i = 0; i < 5; ++i) st.loaded_per_lod[i] = stat_lod_[i];
    for (uint32_t i = 0; i < st.cascades && i < MAX_CASCADES; ++i) st.loaded_per_cascade[i] = stat_cascade_[i];
    st.data_bricks = stat_data_bricks_;
    st.solid_bricks = stat_solid_bricks_;
    for (const Cascade& c : cascades_) {
        if (c.df_all_ones) st.distance_field_valid = false;
    }
    // Starved slots are rare. Walk only the slots that were refused, and drop entries
    // whose back-off has expired, instead of scanning every cascade window.
    {
        size_t keep = 0;
        for (const StarvedSlot& e : starved_slots_) {
            if (e.cascade < 0 || static_cast<size_t>(e.cascade) >= cascades_.size()) continue;
            const Slot& s = cascades_[static_cast<size_t>(e.cascade)].slots[e.phys];
            if (!s.loaded && s.retry_frame > frame_) {
                starved_slots_[keep++] = e;
                ++st.starved;
            }
        }
        starved_slots_.resize(keep);
    }
    st.in_flight = static_cast<uint32_t>(in_flight_.size());
    {
        std::lock_guard<std::mutex> lk(build_queue_mutex_);
        st.queued = static_cast<uint32_t>(build_queue_.size());
    }
    for (const Cascade& c : cascades_) st.queued += static_cast<uint32_t>(c.pending.size());
    st.pool_used_words = pool_used_words_;
    st.pool_total_words = pool_words_;
    st.lod_bias = lod_bias_;
    return st;
}

// ============================================================
// Internal: worker thread
// ============================================================
void ChunkStreamingManager::WorkerThread() {
#ifdef _WIN32
    // Generation must never steal time slices from the render thread.
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
    while (!shutdown_.load(std::memory_order_relaxed)) {
        BuildRequest req;
        {
            std::unique_lock<std::mutex> lk(build_queue_mutex_);
            build_queue_cv_.wait(lk, [this] {
                return shutdown_.load(std::memory_order_relaxed)
                    || !build_queue_.empty();
            });
            if (shutdown_.load(std::memory_order_relaxed)) break;
            if (build_queue_.empty()) continue;
            req = build_queue_.top();
            build_queue_.pop();
            // Marked while still holding the queue lock so the main thread never
            // sees a request that is neither queued nor building.
            std::lock_guard<std::mutex> bk(build_state_mutex_);
            building_.insert(req.key);
            cancel_requested_.erase(req.key);
        }

        ChunkBuildResult result = BuildChunk(req.key, req.lod);
        result.bootstrap = req.bootstrap;

        {
            std::lock_guard<std::mutex> lk(build_state_mutex_);
            building_.erase(req.key);
            cancel_requested_.erase(req.key);
        }
        PushUpload(std::move(result));
    }
}

ChunkBuildResult ChunkStreamingManager::BuildChunk(const ChunkKey& key, int lod) {
    ChunkBuildResult result;
    result.key = key;
    result.lod = lod;
    result.data.words = AcquireWords();
    // Keys carry the window offset; the generator works in true super-chunk coordinates.
    Terrain::BuildSuperChunk(
        static_cast<int64_t>(key.x) - kHalfX,
        static_cast<int64_t>(key.y) - kHalfY,
        static_cast<int64_t>(key.z) - kHalfZ,
        key.c, lod, result.data,
        [this, &key]() { return IsBuildCancelled(key); });
    result.canceled = result.data.canceled;
    return result;
}

bool ChunkStreamingManager::IsBuildCancelled(const ChunkKey& key) {
    std::lock_guard<std::mutex> lk(build_state_mutex_);
    return cancel_requested_.count(key) != 0;
}

// ============================================================
// Pool allocation (words). Under pressure, chunks farther than the requester
// are evicted first; if nothing is farther the request fails.
// ============================================================
bool ChunkStreamingManager::EvictFarthestBeyond(float distance) {
    // Candidates are collected once per frame into a max-heap (farthest first), so a burst of
    // refused allocations costs one pass over the windows instead of one per eviction.
    if (victims_frame_ != frame_) {
        victims_.clear();
        for (Cascade& c : cascades_) {
            for (uint32_t i = 0; i < SC_TOTAL; ++i) {
                const Slot& s = c.slots[i];
                if (s.loaded && s.words > 0)
                    victims_.push_back({ s.distance, static_cast<uint32_t>(c.index), i });
            }
        }
        std::make_heap(victims_.begin(), victims_.end(),
                       [](const Victim& a, const Victim& b) { return a.distance < b.distance; });
        victims_frame_ = frame_;
    }
    auto farther = [](const Victim& a, const Victim& b) { return a.distance < b.distance; };
    while (!victims_.empty()) {
        std::pop_heap(victims_.begin(), victims_.end(), farther);
        const Victim v = victims_.back();
        victims_.pop_back();
        Cascade& c = cascades_[v.cascade];
        const Slot& s = c.slots[v.phys];
        if (!s.loaded || s.words == 0) continue;          // already gone
        if (v.distance <= distance) {                      // nothing is farther than the requester
            victims_.push_back(v);
            std::push_heap(victims_.begin(), victims_.end(), farther);
            return false;
        }
        EvictSlot(c, v.phys);
        return true;
    }
    return false;
}

uint32_t ChunkStreamingManager::AllocWords(uint32_t count, float requester_distance) {
    while (true) {
        const uint32_t base = AllocContig(count);
        if (base != UINT32_MAX) return base;
        if (!EvictFarthestBeyond(requester_distance)) return UINT32_MAX;
    }
}

void ChunkStreamingManager::FreeBlocks(Slot& s) {
    for (uint8_t i = 0; i < s.nblocks; ++i) FreeContig(s.blocks[i].start, s.blocks[i].length);
    pool_used_words_ -= s.words;
    s.nblocks = 0;
    s.words = 0;
}

std::vector<uint32_t> ChunkStreamingManager::AcquireWords() {
    std::lock_guard<std::mutex> lk(word_pool_mu_);
    if (word_pool_.empty()) return {};
    std::vector<uint32_t> v = std::move(word_pool_.back());
    word_pool_.pop_back();
    return v;
}

void ChunkStreamingManager::ReleaseWords(std::vector<uint32_t>&& words) {
    words.clear();
    if (words.capacity() < 256) return;
    std::lock_guard<std::mutex> lk(word_pool_mu_);
    if (word_pool_.size() < 64) word_pool_.push_back(std::move(words));
}

void ChunkStreamingManager::PushUpload(ChunkBuildResult&& result) {
    std::unique_lock<std::mutex> lk(upload_queue_mutex_);
    upload_cv_.wait(lk, [&] {
        return shutdown_.load(std::memory_order_relaxed) || upload_count_ < upload_slots_.size();
    });
    if (shutdown_.load(std::memory_order_relaxed) || upload_slots_.empty()) return;
    upload_slots_[upload_tail_] = std::move(result);
    upload_tail_ = (upload_tail_ + 1) % upload_slots_.size();
    ++upload_count_;
}

void ChunkStreamingManager::DrainUploads() {
    std::lock_guard<std::mutex> lk(upload_queue_mutex_);
    while (upload_count_ > 0) {
        ready_.push_back(std::move(upload_slots_[upload_head_]));
        upload_head_ = (upload_head_ + 1) % upload_slots_.size();
        --upload_count_;
    }
    upload_cv_.notify_all();
}

// ============================================================
// Internal: integrate a completed SC into CPU shadow state + GPU pool
// ============================================================
void ChunkStreamingManager::IntegrateResult(ChunkBuildResult& result) {
    const ChunkKey& key = result.key;
    Cascade& c = cascades_[key.c];
    const uint32_t phys = PhysicalSuperChunkIndex(key);
    Slot* s = &c.slots[phys];
    if (s->loaded && !(s->key == key)) EvictSlot(c, phys);

    const Terrain::SuperChunkData& d = result.data;
    const bool swap = s->loaded;   // same chunk, new LOD
    const uint32_t tile_base = phys * BRICKS_PER_SC;
    const uint32_t word_count = static_cast<uint32_t>(d.words.size());
    const float dist = ChunkDistance(key);

    // A swap that makes a previously empty cell occupied invalidates the distance field.
    bool unsafe = false;
    if (swap) {
        for (uint32_t lbz = 0; lbz < SC_BRICK_DIM && !unsafe; ++lbz)
            for (uint32_t lby = 0; lby < SC_BRICK_DIM && !unsafe; ++lby)
                for (uint32_t lbx = 0; lbx < SC_BRICK_DIM; ++lbx) {
                    const uint32_t li = lbx + lby * SC_BRICK_DIM + lbz * SC_BRICK_DIM * SC_BRICK_DIM;
                    if (d.cell[li] != Terrain::CELL_EMPTY &&
                        c.pin_cell_index[tile_base + Morton3D_8(lbx, lby, lbz)] == BRICK_EMPTY) {
                        unsafe = true;
                        break;
                    }
                }
    }

    // The chunk's bricks go to the pool in blocks of whole bricks (all bricks of a chunk have the
    // same record size), so any set of free ranges that fits them will do.
    const uint32_t record = 1u + Terrain::BrickDataWords(result.lod);
    const uint32_t bricks_total = word_count / record;
    const uint32_t bricks_per_block = std::max(1u, MAX_POOL_BLOCK_WORDS / record);
    FreeRange blocks[kMaxSlotBlocks];
    uint32_t nblocks = 0;
    auto allocateAll = [&]() {
        nblocks = 0;
        for (uint32_t b = 0; b < bricks_total; b += bricks_per_block) {
            const uint32_t n = std::min(bricks_per_block, bricks_total - b) * record;
            const uint32_t base = AllocWords(n, dist);
            if (base == UINT32_MAX || nblocks >= kMaxSlotBlocks) {
                for (uint32_t i = 0; i < nblocks; ++i) FreeContig(blocks[i].start, blocks[i].length);
                nblocks = 0;
                return false;
            }
            blocks[nblocks++] = FreeRange{ base, n };
        }
        return true;
    };

    if (word_count > 0) {
        bool ok = allocateAll();
        bool freed_old = false;
        if (!ok && swap && s->words > 0 && word_count <= s->words) {
            // The new data is not larger than the old: the old storage can host it.
            FreeBlocks(*s);
            freed_old = true;
            ok = allocateAll();
        }
        if (!ok) {
            s->fail_count = std::min(s->fail_count + 1u, 5u);
            s->retry_frame = frame_ + (30ull << s->fail_count);
            NoteStarved(c.index, phys);
            ++pressure_events_;
            // A refinement that does not fit leaves the existing (valid) data in place; anything
            // else is left unloaded and retried after an exponential back-off.
            if (swap && !freed_old) return;
            if (s->loaded) EvictSlot(c, phys);
            s->key = key;
            return;
        }
        // Async copies on the copy stream.  UpdateCamera has already made that stream wait until the
        // in-flight trace is done, and the next trace waits for these copies, so an LOD swap is never
        // visible half-applied.  A synchronous copy would block the CPU until that trace finished.
        const bool staged = pin_staging_ && staging_used_ + word_count <= STAGING_WORDS;
        const uint32_t* src = d.words.data();
        if (staged) {
            std::memcpy(pin_staging_ + staging_used_, d.words.data(), static_cast<size_t>(word_count) * sizeof(uint32_t));
            src = pin_staging_ + staging_used_;
            staging_used_ += word_count;
        } else {
            ++frame_profile_.sync_pool_copies;
        }
        for (uint32_t i = 0; i < nblocks; ++i) {
            const size_t bytes = static_cast<size_t>(blocks[i].length) * sizeof(uint32_t);
            const uint32_t* from = src + static_cast<size_t>(i) * bricks_per_block * record;
            if (staged) cudaMemcpyAsync(d_pool_ + blocks[i].start, from, bytes, cudaMemcpyHostToDevice, copy_stream_);
            else        cudaMemcpy(d_pool_ + blocks[i].start, from, bytes, cudaMemcpyHostToDevice);
        }
    }

    if (swap) FreeBlocks(*s);

    bool was_loaded = false;
    {
        std::lock_guard<std::mutex> occ_lk(occ_mutex_);
        was_loaded = c.sc_loaded[phys] != 0;
        for (uint32_t lbz = 0; lbz < SC_BRICK_DIM; ++lbz) {
            for (uint32_t lby = 0; lby < SC_BRICK_DIM; ++lby) {
                for (uint32_t lbx = 0; lbx < SC_BRICK_DIM; ++lbx) {
                    const uint32_t li = lbx + lby * SC_BRICK_DIM + lbz * SC_BRICK_DIM * SC_BRICK_DIM;
                    const uint32_t idx = tile_base + Morton3D_8(lbx, lby, lbz);
                    const uint32_t cell = d.cell[li];
                    uint32_t value;
                    if (cell == Terrain::CELL_EMPTY) {
                        value = BRICK_EMPTY;
                    } else if (cell == Terrain::CELL_SOLID) {
                        value = BRICK_SOLID;
                    } else {
                        const uint32_t block = (cell / record) / bricks_per_block;
                        value = blocks[block].start + (cell - block * bricks_per_block * record);
                    }
                    c.pin_cell_index[idx] = value;
                    const bool occupied = value != BRICK_EMPTY;
                    c.occupancy[idx] = occupied ? 1u : 0u;
                    if (occupied) c.pin_lr_bits[idx >> 5] |=  (1u << (idx & 31u));
                    else          c.pin_lr_bits[idx >> 5] &= ~(1u << (idx & 31u));
                }
            }
        }
        c.sc_loaded[phys] = 1u;
    }
    int32_t topCell = INT32_MIN;
    for (int lby = static_cast<int>(SC_BRICK_DIM) - 1; lby >= 0 && topCell == INT32_MIN; --lby)
        for (uint32_t i = 0; i < SC_BRICK_DIM * SC_BRICK_DIM; ++i)
            if (d.cell[(i % SC_BRICK_DIM) + lby * SC_BRICK_DIM + (i / SC_BRICK_DIM) * SC_BRICK_DIM * SC_BRICK_DIM] != Terrain::CELL_EMPTY) {
                topCell = static_cast<int32_t>((static_cast<int64_t>(key.y) - kHalfY) * SC_BRICK_DIM + lby + 1);
                break;
            }
    c.sc_top[phys] = topCell;
    c.col_tops_dirty = true;
    col_tops_dirty_ = true;
    const uint8_t nonempty = (d.data_bricks + d.solid_bricks) > 0 ? 1u : 0u;
    // The super-chunk distance only depends on which chunks are loaded / non-empty.
    if (!was_loaded || c.sc_nonempty[phys] != nonempty) c.sc_dist_dirty = true;
    c.sc_nonempty[phys] = nonempty;

    if (swap) NoteSlotUnloaded(c, *s);
    s->key = key;
    s->loaded = true;
    s->lod = result.lod;
    s->nblocks = static_cast<uint8_t>(nblocks);
    for (uint32_t i = 0; i < nblocks; ++i) s->blocks[i] = blocks[i];
    s->words = word_count;
    s->data_bricks = d.data_bricks;
    s->solid_bricks = d.solid_bricks;
    s->distance = dist;
    s->retry_frame = 0;
    NoteSlotLoaded(c, *s);
    s->fail_count = 0;
    s->provisional = result.bootstrap;
    // A stand-in must be refined: make sure its cascade is rescanned even if the camera is still.
    if (s->provisional) c.backlog = true;
    pool_used_words_ += word_count;
    c.pin_sc_lod[phys] = static_cast<uint8_t>(result.lod);

    if (!c.sc_dirty[phys]) { c.sc_dirty[phys] = 1; c.dirty_list.push_back(phys); }

    if (unsafe) InvalidateDistanceField(c);
    else        RequestDistanceFieldRebuild(c);
}

// ============================================================
// Internal: evict a super-chunk from CPU state
// ============================================================
void ChunkStreamingManager::EvictSlot(Cascade& c, uint32_t phys) {
    if (!c.slots[phys].loaded) return;
    EvictSlots(c, &phys, 1);
}

void ChunkStreamingManager::EvictSlots(Cascade& c, const uint32_t* phys, uint32_t count) {
    if (count == 0) return;
    uint32_t freed = 0;
    for (uint32_t n = 0; n < count; ++n) {
        Slot& s = c.slots[phys[n]];
        if (!s.loaded) continue;
        NoteSlotUnloaded(c, s);
        FreeBlocks(s);
        s.loaded = false;
        s.provisional = false;
        s.data_bricks = 0;
        s.solid_bricks = 0;
        c.sc_nonempty[phys[n]] = 0u;
        c.sc_top[phys[n]] = INT32_MIN;
        ++freed;
    }
    if (freed == 0) return;

    {
        std::lock_guard<std::mutex> occ_lk(occ_mutex_);
        for (uint32_t n = 0; n < count; ++n) {
            const uint32_t p = phys[n];
            const uint32_t tile = p * BRICKS_PER_SC;
            // Occupancy is host-only. The pinned grids are still being DMA'd, so their clears
            // wait until CommitDeferredPins.
            for (uint32_t i = 0; i < BRICKS_PER_SC; ++i)
                c.occupancy[tile + i] = 0u;
            c.sc_loaded[p] = 0u;
            pending_pin_clears_.push_back(PendingPinClear{ c.index, p });
        }
    }

    // Always mark evicted tiles dirty. UploadGPUState copies those tiles, or the whole
    // grid only when nearly every slot changed and the pinned image is current.
    for (uint32_t n = 0; n < count; ++n) {
        const uint32_t p = phys[n];
        if (!c.sc_dirty[p]) { c.sc_dirty[p] = 1; c.dirty_list.push_back(p); }
    }
    c.sc_dist_dirty = true;
    c.col_tops_dirty = true;
    col_tops_dirty_ = true;
    InvalidateDistanceField(c);
    frame_profile_.evicted += freed;
}

void ChunkStreamingManager::BulkResetCascade(Cascade& c) {
    uint32_t freed = 0;
    freed_scratch_.clear();
    for (Slot& s : c.slots) {
        if (!s.loaded) continue;
        NoteSlotUnloaded(c, s);
        for (uint8_t i = 0; i < s.nblocks; ++i) freed_scratch_.push_back(s.blocks[i]);
        pool_used_words_ -= s.words;
        s.nblocks = 0;
        s.words = 0;
        s.loaded = false;
        s.provisional = false;
        s.data_bricks = 0;
        s.solid_bricks = 0;
        ++freed;
    }
    FreeContigMany(freed_scratch_);
    {
        std::lock_guard<std::mutex> occ_lk(occ_mutex_);
        if (!c.occupancy.empty()) std::memset(c.occupancy.data(), 0, c.occupancy.size());
        if (!c.sc_loaded.empty()) std::memset(c.sc_loaded.data(), 0, c.sc_loaded.size());
    }
    // The device grids are cleared on the copy stream.  Wiping the 16 MB pinned cell index on the
    // CPU was most of a teleport hitch, and the following full upload copied those zeros back.
    // Pinned tiles that are not rewritten stay stale, so uploads must not merge across them.
    if (c.d_cell_index) cudaMemsetAsync(c.d_cell_index, 0xFF, static_cast<size_t>(LR_TOTAL) * sizeof(uint32_t), copy_stream_);
    if (c.d_lowres_bits) cudaMemsetAsync(c.d_lowres_bits, 0, static_cast<size_t>(lr_words_) * sizeof(uint32_t), copy_stream_);
    if (c.d_sc_lod) cudaMemsetAsync(c.d_sc_lod, 0, SC_TOTAL, copy_stream_);
    c.defer_lod_clear = true;
    c.host_grid_stale = true;
    frame_profile_.upload_bytes += static_cast<uint64_t>(LR_TOTAL) * sizeof(uint32_t)
        + static_cast<uint64_t>(lr_words_) * sizeof(uint32_t) + SC_TOTAL;
    if (!c.sc_nonempty.empty()) std::memset(c.sc_nonempty.data(), 0, c.sc_nonempty.size());
    std::fill(c.sc_top.begin(), c.sc_top.end(), INT32_MIN);
    c.gpu_full_dirty = false;
    c.dirty_list.clear();
    std::fill(c.sc_dirty.begin(), c.sc_dirty.end(), 0);
    c.sc_dist_dirty = true;
    c.col_tops_dirty = true;
    col_tops_dirty_ = true;
    InvalidateDistanceField(c);
    frame_profile_.evicted += freed;
    ++frame_profile_.bulk_resets;
}

// ============================================================
// Internal: push GPU state with async DMA from pinned memory.
// Only dirty super-chunk tiles are copied; the distance field is a whole-array
// copy but only when it changed.  Everything goes on the null stream, which the
// render kernel shares, so the tracer never sees a half-applied update.
// ============================================================
void ChunkStreamingManager::UploadGPUState() {
    bool any = staging_used_ > 0;   // pool copies out of the staging buffer were issued
    if (staging_used_ > 0) frame_profile_.upload_bytes += static_cast<uint64_t>(staging_used_) * sizeof(uint32_t);
    if (col_tops_dirty_) {
        CpuScope columnsScope("stream.upload.columns");
        RebuildColumnTops();
        col_tops_dirty_ = false;
        any = true;
    }
    // Every cascade whose super-chunk residency changed rebuilds its distance in parallel.
    // The DMA itself stays on this thread so the copy stream is ordered.
    std::vector<Cascade*> dist_jobs;
    for (Cascade& c : cascades_)
        if (c.sc_dist_dirty) dist_jobs.push_back(&c);
    if (!dist_jobs.empty()) {
        CpuScope distanceScope("stream.upload.distance");
        ParallelFor(dist_jobs.size(), [&](size_t i) {
            BuildSuperChunkDistance(*dist_jobs[i], dist_jobs[i]->pin_sc_dist);
        });
    }
    for (Cascade& c : cascades_) {
        uint8_t* df_src = nullptr;
        bool fieldWork = false;
        const double fieldStart = FrameProfiler::Get().NowUs();
        {
            const auto df0 = std::chrono::steady_clock::now();
            std::lock_guard<std::mutex> lk(df_mutex_);
            // Rare path: the DF thread had no free pinned buffer, so the bytes are still in df_result.
            if (c.df_result_ready && c.df_ready < 0 && c.df_write != c.df_inflight && c.df_result.size() == LR_TOTAL) {
                std::memcpy(c.pin_df[c.df_write], c.df_result.data(), LR_TOTAL);
                c.df_ready = c.df_write;
                c.df_write ^= 1;
                c.df_result_ready = false;
                fieldWork = true;
            }
            if (c.df_ready >= 0) {
                df_src = c.pin_df[c.df_ready];
                c.df_inflight = c.df_ready;
                c.df_ready = -1;
                c.df_all_ones = false;
                c.df_gpu_dirty = false;
                fieldWork = true;
            }
            frame_profile_.df_publish_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - df0).count();
        }
        if (df_src) {
            cudaMemcpyAsync(c.d_dist_field, df_src, LR_TOTAL * sizeof(uint8_t), cudaMemcpyHostToDevice, copy_stream_);
            frame_profile_.upload_bytes += LR_TOTAL;
            any = true;
            fieldWork = true;
        }
        if (fieldWork) {
            auto& fp = FrameProfiler::Get();
            fp.Add("stream.upload.field", fp.Frame(), fieldStart,
                   static_cast<float>(fp.NowUs() - fieldStart), 1, false);
        }

        if (!c.dirty_list.empty()) {
        CpuScope gridScope("stream.upload.grid");
        if (!c.host_grid_stale && c.dirty_list.size() * 8u >= SC_TOTAL * 7u) {
            // Almost every slot changed: one grid copy beats thousands of tile copies, and the
            // extra bytes are only the few tiles that stayed clean.
            const uint32_t* cell_src = c.pin_cell_index;
            const uint32_t* bits_src = c.pin_lr_bits;
            const uint8_t* lod_src = c.pin_sc_lod;
            if (dma_ready_) {
                std::memcpy(c.dma_cell_index[dma_slot_], c.pin_cell_index, static_cast<size_t>(LR_TOTAL) * sizeof(uint32_t));
                std::memcpy(c.dma_lr_bits[dma_slot_], c.pin_lr_bits, static_cast<size_t>(lr_words_) * sizeof(uint32_t));
                std::memcpy(c.dma_sc_lod[dma_slot_], c.pin_sc_lod, SC_TOTAL);
                cell_src = c.dma_cell_index[dma_slot_];
                bits_src = c.dma_lr_bits[dma_slot_];
                lod_src = c.dma_sc_lod[dma_slot_];
            }
            cudaMemcpyAsync(c.d_cell_index, cell_src, static_cast<size_t>(LR_TOTAL) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, copy_stream_);
            cudaMemcpyAsync(c.d_lowres_bits, bits_src, static_cast<size_t>(lr_words_) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, copy_stream_);
            cudaMemcpyAsync(c.d_sc_lod, lod_src, SC_TOTAL, cudaMemcpyHostToDevice, copy_stream_);
            frame_profile_.upload_bytes += static_cast<uint64_t>(LR_TOTAL) * sizeof(uint32_t)
                + static_cast<uint64_t>(lr_words_) * sizeof(uint32_t) + SC_TOTAL;
            std::fill(c.sc_dirty.begin(), c.sc_dirty.end(), 0);
            c.dirty_list.clear();
            c.gpu_full_dirty = false;
            any = true;
        } else if (!c.dirty_list.empty()) {
            std::sort(c.dirty_list.begin(), c.dirty_list.end());
            // Each copy call costs about as much as copying a few dozen idle tiles, so runs of dirty
            // tiles separated by small gaps go out as one copy (the gap tiles are already in sync).
            const uint32_t kMergeGap = c.host_grid_stale ? 0u : 48u;
            size_t i = 0;
            while (i < c.dirty_list.size()) {
                size_t j = i;
                while (j + 1 < c.dirty_list.size() && c.dirty_list[j + 1] - c.dirty_list[j] <= kMergeGap + 1) {
                    // An X-axis plane is one slot every 32 ids. A gap of 48 chains that plane into
                    // almost the whole 16 MB grid. Stop once the span is mostly tiles we did not touch.
                    const uint32_t spanIf = c.dirty_list[j + 1] - c.dirty_list[i];
                    const uint32_t dirtyIf = static_cast<uint32_t>(j + 2 - i);
                    if (spanIf > dirtyIf + 64u) break;
                    ++j;
                }
                const uint32_t first = c.dirty_list[i];
                const uint32_t count = c.dirty_list[j] - first + 1;
                const uint32_t* cell_src = c.pin_cell_index + static_cast<size_t>(first) * BRICKS_PER_SC;
                const uint32_t* bits_src = c.pin_lr_bits + static_cast<size_t>(first) * (BRICKS_PER_SC / 32);
                if (dma_ready_) {
                    uint32_t* cell_dst = c.dma_cell_index[dma_slot_] + static_cast<size_t>(first) * BRICKS_PER_SC;
                    uint32_t* bits_dst = c.dma_lr_bits[dma_slot_] + static_cast<size_t>(first) * (BRICKS_PER_SC / 32);
                    std::memcpy(cell_dst, cell_src, static_cast<size_t>(count) * BRICKS_PER_SC * sizeof(uint32_t));
                    std::memcpy(bits_dst, bits_src, static_cast<size_t>(count) * (BRICKS_PER_SC / 32) * sizeof(uint32_t));
                    cell_src = cell_dst;
                    bits_src = bits_dst;
                }
                cudaMemcpyAsync(c.d_cell_index + static_cast<size_t>(first) * BRICKS_PER_SC,
                                cell_src,
                                static_cast<size_t>(count) * BRICKS_PER_SC * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, copy_stream_);
                cudaMemcpyAsync(c.d_lowres_bits + static_cast<size_t>(first) * (BRICKS_PER_SC / 32),
                                bits_src,
                                static_cast<size_t>(count) * (BRICKS_PER_SC / 32) * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, copy_stream_);
                frame_profile_.upload_bytes += static_cast<uint64_t>(count) * BRICKS_PER_SC * sizeof(uint32_t)
                    + static_cast<uint64_t>(count) * (BRICKS_PER_SC / 32) * sizeof(uint32_t);
                i = j + 1;
            }
            const uint8_t* lod_src = c.pin_sc_lod;
            if (dma_ready_) {
                std::memcpy(c.dma_sc_lod[dma_slot_], c.pin_sc_lod, SC_TOTAL);
                lod_src = c.dma_sc_lod[dma_slot_];
            }
            cudaMemcpyAsync(c.d_sc_lod, lod_src, SC_TOTAL, cudaMemcpyHostToDevice, copy_stream_);
            frame_profile_.upload_bytes += SC_TOTAL;
            for (uint32_t phys : c.dirty_list) c.sc_dirty[phys] = 0;
            c.dirty_list.clear();
            any = true;
        }
        }
        if (c.sc_dist_dirty) {
            const uint8_t* dist_src = c.pin_sc_dist;
            if (dma_ready_) {
                std::memcpy(c.dma_sc_dist[dma_slot_], c.pin_sc_dist, SC_TOTAL);
                dist_src = c.dma_sc_dist[dma_slot_];
            }
            cudaMemcpyAsync(c.d_sc_dist, dist_src, SC_TOTAL, cudaMemcpyHostToDevice, copy_stream_);
            c.sc_dist_dirty = false;
            frame_profile_.upload_bytes += SC_TOTAL;
            any = true;
        }
    }
    if (any) {
        cudaEventRecord(pinned_copies_done_, copy_stream_);
        pinned_copy_pending_ = true;
        if (dma_ready_) {
            cudaEventRecord(dma_done_[dma_slot_], copy_stream_);
            dma_busy_[dma_slot_] = true;
            dma_slot_ ^= 1;
            pin_staging_ = dma_staging_[dma_slot_];
            staging_used_ = 0;
        }
    }
}

// ============================================================
// Internal: dedicated distance-field rebuild thread (all cascades, round robin).
// ============================================================
void ChunkStreamingManager::DFThread() {
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
    std::vector<uint8_t> occ_snap;
    std::vector<uint8_t> loaded_snap;
    std::vector<uint8_t> new_df;
    occ_snap.reserve(LR_TOTAL);
    loaded_snap.reserve(SC_TOTAL);
    new_df.reserve(LR_TOTAL);
    size_t next = 0;

    while (true) {
        Cascade* target = nullptr;
        uint64_t epoch = 0;
        {
            std::unique_lock<std::mutex> lk(df_mutex_);
            auto anyRequested = [this] {
                for (const Cascade& c : cascades_) if (c.df_rebuild_requested) return true;
                return false;
            };
            df_cv_.wait(lk, [&] { return df_shutdown_.load(std::memory_order_relaxed) || anyRequested(); });
            if (df_shutdown_.load(std::memory_order_relaxed)) break;
            // Batch bursts of changes (a whole slab of chunks arrives together).
            df_cv_.wait_for(lk, kDFCoalesce, [this] { return df_shutdown_.load(std::memory_order_relaxed); });
            if (df_shutdown_.load(std::memory_order_relaxed)) break;

            for (size_t n = 0; n < cascades_.size(); ++n) {
                Cascade& c = cascades_[(next + n) % cascades_.size()];
                if (c.df_rebuild_requested) { target = &c; break; }
            }
            if (!target) continue;
            next = static_cast<size_t>(target->index) + 1;
            target->df_rebuild_requested = false;
            epoch = target->df_epoch;
        }

        {
            // The render thread holds this lock while it integrates and evicts. Skip the
            // snapshot rather than stalling that work; the rebuild is requested again.
            if (!occ_mutex_.try_lock()) {
                std::lock_guard<std::mutex> lk(df_mutex_);
                target->df_rebuild_requested = true;
                continue;
            }
            occ_snap.assign(target->occupancy.begin(), target->occupancy.end());
            loaded_snap.assign(target->sc_loaded.begin(), target->sc_loaded.end());
            occ_mutex_.unlock();
        }

        // Write straight into the pinned DMA buffer when it is free, so the rebuilt field is
        // not copied a second time on the host.  The render thread only queues the DMA.
        int buf = -1;
        uint8_t* dst = nullptr;
        {
            std::lock_guard<std::mutex> lk(df_mutex_);
            if (df_shutdown_.load(std::memory_order_relaxed)) break;
            if (target->df_epoch != epoch) continue;
            buf = target->df_write;
            if (buf != target->df_inflight && target->pin_df[buf] != nullptr)
                dst = target->pin_df[buf];
            else
                buf = -1;
        }
        if (!dst) {
            if (new_df.size() != LR_TOTAL) new_df.resize(LR_TOTAL);
            dst = new_df.data();
        }
        BuildDF(occ_snap, loaded_snap, dst);

        std::lock_guard<std::mutex> lk(df_mutex_);
        if (df_shutdown_.load(std::memory_order_relaxed)) break;
        if (target->df_epoch != epoch) continue;
        if (buf >= 0 && target->pin_df[buf] == dst) {
            if (target->df_inflight != buf) {
                target->df_ready = buf;
                target->df_write = buf ^ 1;
                target->df_result_ready = false;
            } else {
                target->df_rebuild_requested = true;
                df_cv_.notify_one();
            }
        } else {
            target->df_result.swap(new_df);
            target->df_result_ready = true;
        }
    }
}

// ============================================================
// Internal: exact Chebyshev distance field from a snapshot.
// Same topology as the tracer: every axis wraps.  Seeds are occupied cells and
// cells of unloaded super-chunks (a ray must not skip over streaming holes);
// unloaded cells store 1.  Distances are capped at DF_MAX_SKIP.
// Only boundary seeds (a seed with a non-seed face neighbour) start the BFS:
// the nearest seed of any cell can be replaced by a boundary seed at the same
// Chebyshev distance, and interior seeds are most of the solid ground.
// ============================================================
void ChunkStreamingManager::BuildDF(
    const std::vector<uint8_t>& occ,
    const std::vector<uint8_t>& loaded,
    uint8_t*                    out)
{
    constexpr int LX = static_cast<int>(LR_DIM_X);
    constexpr int LY = static_cast<int>(LR_DIM_Y);
    constexpr int LZ = static_cast<int>(LR_DIM_Z);
    struct Lin {
        static uint32_t at(int x, int y, int z) { return static_cast<uint32_t>(x + LX * (y + LY * z)); }
    };
    auto lin = [](int x, int y, int z) { return Lin::at(x, y, z); };

    // Morton-in-tile -> local coordinates.
    struct Local { uint8_t x, y, z; };
    static const std::vector<Local> kLocal = [] {
        std::vector<Local> t(BRICKS_PER_SC);
        for (uint32_t z = 0; z < SC_BRICK_DIM; ++z)
            for (uint32_t y = 0; y < SC_BRICK_DIM; ++y)
                for (uint32_t x = 0; x < SC_BRICK_DIM; ++x)
                    t[Morton3D_8(x, y, z)] = {static_cast<uint8_t>(x), static_cast<uint8_t>(y), static_cast<uint8_t>(z)};
        return t;
    }();

    // One DF thread.  These stay allocated so a rebuild does not take the heap lock.
    static std::vector<uint8_t> seed;
    static std::vector<uint8_t> dist;
    static std::vector<uint32_t> queue;
    if (seed.size() != LR_TOTAL) seed.assign(LR_TOTAL, 0u);
    else std::fill(seed.begin(), seed.end(), 0u);
    if (dist.size() != LR_TOTAL) dist.assign(LR_TOTAL, static_cast<uint8_t>(DF_MAX_SKIP));
    else std::fill(dist.begin(), dist.end(), static_cast<uint8_t>(DF_MAX_SKIP));
    queue.clear();
    if (queue.capacity() < LR_TOTAL / 16) queue.reserve(LR_TOTAL / 16);

    for (uint32_t t = 0; t < SC_TOTAL; ++t) {
        const int sx = static_cast<int>(t % WORLD_SC_X) * static_cast<int>(SC_BRICK_DIM);
        const int sy = static_cast<int>((t / WORLD_SC_X) % WORLD_SC_Y) * static_cast<int>(SC_BRICK_DIM);
        const int sz = static_cast<int>(t / (WORLD_SC_X * WORLD_SC_Y)) * static_cast<int>(SC_BRICK_DIM);
        const bool is_loaded = loaded[t] != 0;
        for (uint32_t m = 0; m < BRICKS_PER_SC; ++m) {
            const Local& l = kLocal[m];
            seed[lin(sx + l.x, sy + l.y, sz + l.z)] = (!is_loaded || occ[t * BRICKS_PER_SC + m]) ? 1u : 0u;
        }
    }

    auto wrap = [](int v, int n) { return v < 0 ? v + n : (v >= n ? v - n : v); };
    for (int z = 0; z < LZ; ++z) {
        for (int y = 0; y < LY; ++y) {
            for (int x = 0; x < LX; ++x) {
                const uint32_t i = lin(x, y, z);
                if (!seed[i]) continue;
                dist[i] = 0u;
                const bool boundary =
                    !seed[lin(wrap(x - 1, LX), y, z)] || !seed[lin(wrap(x + 1, LX), y, z)] ||
                    !seed[lin(x, wrap(y - 1, LY), z)] || !seed[lin(x, wrap(y + 1, LY), z)] ||
                    !seed[lin(x, y, wrap(z - 1, LZ))] || !seed[lin(x, y, wrap(z + 1, LZ))];
                if (boundary) queue.push_back(i);
            }
        }
    }

    for (size_t head = 0; head < queue.size(); ++head) {
        const uint32_t i = queue[head];
        const uint8_t next = static_cast<uint8_t>(dist[i] + 1u);
        if (next >= DF_MAX_SKIP) continue;
        const int x = static_cast<int>(i % LX);
        const int y = static_cast<int>((i / LX) % LY);
        const int z = static_cast<int>(i / (LX * LY));
        for (int dz = -1; dz <= 1; ++dz) {
            const int nz = wrap(z + dz, LZ);
            for (int dy = -1; dy <= 1; ++dy) {
                const int ny = wrap(y + dy, LY);
                for (int dx = -1; dx <= 1; ++dx) {
                    if (!dx && !dy && !dz) continue;
                    const uint32_t ni = lin(wrap(x + dx, LX), ny, nz);
                    if (dist[ni] <= next) continue;
                    dist[ni] = next;
                    queue.push_back(ni);
                }
            }
        }
    }

    for (uint32_t t = 0; t < SC_TOTAL; ++t) {
        const int sx = static_cast<int>(t % WORLD_SC_X) * static_cast<int>(SC_BRICK_DIM);
        const int sy = static_cast<int>((t / WORLD_SC_X) % WORLD_SC_Y) * static_cast<int>(SC_BRICK_DIM);
        const int sz = static_cast<int>(t / (WORLD_SC_X * WORLD_SC_Y)) * static_cast<int>(SC_BRICK_DIM);
        const bool is_loaded = loaded[t] != 0;
        for (uint32_t m = 0; m < BRICKS_PER_SC; ++m) {
            const Local& l = kLocal[m];
            out[t * BRICKS_PER_SC + m] = is_loaded ? dist[lin(sx + l.x, sy + l.y, sz + l.z)] : 1u;
        }
    }
}

// ============================================================
// Internal: contiguous word allocator (first-fit, sorted free list)
// ============================================================
uint32_t ChunkStreamingManager::AllocContig(uint32_t count) {
    for (auto it = free_ranges_.begin(); it != free_ranges_.end(); ++it) {
        if (it->length >= count) {
            const uint32_t base = it->start;
            it->start  += count;
            it->length -= count;
            if (it->length == 0u) free_ranges_.erase(it);
            return base;
        }
    }
    return UINT32_MAX; // pool exhausted
}

void ChunkStreamingManager::FreeContigMany(std::vector<FreeRange>& extra) {
    if (extra.empty()) return;
    std::sort(extra.begin(), extra.end(), [](const FreeRange& a, const FreeRange& b) { return a.start < b.start; });
    size_t w = 0;
    for (size_t i = 0; i < extra.size(); ++i) {
        if (w > 0 && extra[w - 1].start + extra[w - 1].length == extra[i].start)
            extra[w - 1].length += extra[i].length;
        else
            extra[w++] = extra[i];
    }
    extra.resize(w);

    std::vector<FreeRange> merged;
    merged.reserve(free_ranges_.size() + extra.size());
    auto push = [&](FreeRange r) {
        if (!merged.empty() && merged.back().start + merged.back().length == r.start)
            merged.back().length += r.length;
        else
            merged.push_back(r);
    };
    size_t i = 0, j = 0;
    while (i < free_ranges_.size() && j < extra.size()) {
        if (free_ranges_[i].start <= extra[j].start) push(free_ranges_[i++]);
        else push(extra[j++]);
    }
    while (i < free_ranges_.size()) push(free_ranges_[i++]);
    while (j < extra.size()) push(extra[j++]);
    free_ranges_.swap(merged);
}

void ChunkStreamingManager::FreeContig(uint32_t base, uint32_t count) {
    FreeRange nr{base, count};
    auto it = free_ranges_.begin();
    while (it != free_ranges_.end() && it->start < base) ++it;
    auto ins = free_ranges_.insert(it, nr);
    auto nxt = std::next(ins);
    if (nxt != free_ranges_.end() && ins->start + ins->length == nxt->start) {
        ins->length += nxt->length;
        free_ranges_.erase(nxt);
    }
    if (ins != free_ranges_.begin()) {
        auto prv = std::prev(ins);
        if (prv->start + prv->length == ins->start) {
            prv->length += ins->length;
            free_ranges_.erase(ins);
        }
    }
}

} // namespace GPUDDA
