#pragma once
#ifndef CHUNK_STREAMING_MANAGER_CUH
#define CHUNK_STREAMING_MANAGER_CUH

// ============================================================
// ChunkStreamingManager
// Camera-driven, infinite, 3D voxel chunk streaming with
// screen-space level of detail and nested LOD cascades.
//
// Design overview
// ---------------
// The world is partitioned into SuperChunks (SCs).  Cascade k is a
// complete resident window of WORLD_SC_X x Y x Z SCs centred on the
// camera, at 2^k scale: an SC is 256 * 2^k world units wide, a cell
// (brick) 32 * 2^k.  Cascade 0 holds the finest detail around the camera;
// every further cascade doubles the reach (cascade 9 reaches ~2M units = 210 km at
// Terrain::WORLD_SCALE = 10 voxels per metre).
// Each cascade's fixed GPU grid is a torus: an SC with key k lives in
// physical slot (k mod window), so sliding a window never moves data.
//
// Every SC has its own LOD.  At LOD l a brick cell holds (32 >> l)^3
// voxels, so memory per brick drops 8x per level.  The voxel size that
// is wanted at a distance follows from the screen (distance, fov,
// resolution): a voxel should cover at most `pixel_threshold` pixels.  The
// total level splits into cascade + LOD: l = total - k clamped to [0, 4].  Chunks that lie under a
// finer cascade are never seen directly and use LOD 4.
// The tracer walks cascades finest first, so each distance is served by the
// cascade whose voxels are about one pixel.  Levels are re-evaluated every frame
// with hysteresis; a change is a background regeneration swapped in at once.
//
// Priority = proximity * view alignment; first loads beat refinements.
//
// GPU memory layout (per cascade, plus one pool shared by all)
// ---------------------------------------------------
//  d_pool_         : word-addressed brick pool (variable sized bricks)
//  d_cell_index    : per cell: BRICK_EMPTY / BRICK_SOLID / pool word offset
//  d_sc_lod        : per SC level of detail
//  d_dist_field    : Chebyshev distance for empty-space skipping
//  d_lowres_bits   : packed-bit occupancy of the cell grid
// Cells use tiled Morton order, so one SC is one contiguous 512 cell tile
// and only dirty SCs are uploaded.
//
// Thread safety
// -------------
// UpdateCamera() and FlushUploads() must be called from the main (render)
// thread.  Workers only read the build queue and push to upload_queue_.
// ============================================================

#include <atomic>
#include <chrono>
#include <cstdint>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <cuda_runtime.h>
#include "VolumeRaytracer.cuh"
#include "VirtualMap.h"
#include "TerrainGenerator.h"

namespace GPUDDA {

// ============================================================
// World / chunk dimension constants
// ============================================================
// brick_dim must match the factor used in the renderer (32)
constexpr uint32_t STREAM_BRICK_DIM      = Terrain::BRICK_DIM;
// Number of bricks per super-chunk axis
constexpr uint32_t SC_BRICK_DIM          = Terrain::SC_BRICK_DIM;
// World units per super-chunk axis in cascade 0
constexpr uint32_t SC_VOXEL_DIM          = Terrain::SC_VOXEL_DIM; // 256
constexpr uint32_t BRICKS_PER_SC         = Terrain::BRICKS_PER_SC; // 512

// Resident window of every cascade, in super-chunks.  The world itself is unbounded in
// X, Y and Z (keys are int32); only these windows around the camera are streamed.
constexpr uint32_t WORLD_SC_X            = 32;
constexpr uint32_t WORLD_SC_Y            = 8;
constexpr uint32_t WORLD_SC_Z            = 32;
constexpr uint32_t SC_TOTAL              = WORLD_SC_X * WORLD_SC_Y * WORLD_SC_Z;

// Low-res grid dimensions in cells (bricks); matches the tracer
constexpr uint32_t LR_DIM_X              = WORLD_SC_X * SC_BRICK_DIM;
constexpr uint32_t LR_DIM_Y              = WORLD_SC_Y * SC_BRICK_DIM;
constexpr uint32_t LR_DIM_Z              = WORLD_SC_Z * SC_BRICK_DIM;
constexpr uint32_t LR_TOTAL              = LR_DIM_X * LR_DIM_Y * LR_DIM_Z;

static_assert(Terrain::MAX_LOD + 1 == static_cast<int>(LOD_COUNT), "LOD_COUNT must match the generator");

// Voxel pool capacity in 32-bit words (512 MiB), shared by all cascades.  It is a budget, not
// a worst case: under pressure the farthest chunks are evicted and every LOD is coarsened.
constexpr uint32_t POOL_WORDS            = 128u * 1024u * 1024u;

// Upper bound of the distance-field value (cells).
constexpr uint32_t DF_MAX_SKIP           = 48;

// Maximum count of in-flight chunk build requests (queued + currently building).
constexpr uint32_t MAX_QUEUED_CHUNKS     = 384;

// Per-frame integration budget (keeps the render thread from hitching).  The time budget below
// is the real limit; these only bound the worst case.
constexpr uint32_t MAX_INTEGRATE_CHUNKS_PER_FRAME = 384;
constexpr uint32_t MAX_INTEGRATE_WORDS_PER_FRAME  = 2u * 1024u * 1024u; // 8 MiB

// Look-ahead of the streamer: LOD and priority are evaluated where the camera will be in this
// many seconds (capped), so chunks refine before the camera gets there.
constexpr double PREDICT_SECONDS         = 0.6;
constexpr double PREDICT_MAX_DISTANCE    = 1024.0;
// Chunks that are not resident yet are first built at this LOD (cheap) and then refined.
constexpr int    BOOTSTRAP_LOD           = 3;
// Chunks under a finer cascade are only seen where the finer chunk is missing (the tracer falls
// back to them), so they are kept at this fixed, cheap level.
constexpr int    COVERED_LOD             = 3;

// Background worker threads for chunk generation (they run below normal priority; the count is
// also limited to the hardware threads minus four, which are left to the render and DF threads).
constexpr uint32_t MAX_WORKER_THREADS    = 4;

// Wall-clock budget of chunk integration per frame (at least one chunk is always integrated).
constexpr double INTEGRATE_BUDGET_MS     = 3.0;

// ============================================================
// Structs
// ============================================================
using ChunkKeyType = int32_t;
struct ChunkKey {
    ChunkKeyType x, y, z;
    ChunkKeyType c;   // cascade
    bool operator==(const ChunkKey& o) const {
        return x == o.x && y == o.y && z == o.z && c == o.c;
    }
};

struct ChunkKeyHash {
    size_t operator()(const ChunkKey& k) const {
        size_t h = static_cast<size_t>(static_cast<uint32_t>(k.x));
        h = h * 2654435761u ^ static_cast<size_t>(static_cast<uint32_t>(k.y));
        h = h * 2654435761u ^ static_cast<size_t>(static_cast<uint32_t>(k.z));
        h = h * 2654435761u ^ static_cast<size_t>(static_cast<uint32_t>(k.c));
        return h;
    }
};

// A range of pool words (free-list entry or a chunk's storage block).
struct FreeRange { uint32_t start, length; };

// A chunk's bricks are stored in blocks of at most this many words.
constexpr uint32_t MAX_POOL_BLOCK_WORDS = 16384;
// Largest LOD-0 chunk is 512 bricks * 1025 words, which is 35 blocks.  Fixed so a slot never
// allocates its block list on the render thread.
constexpr uint32_t kMaxSlotBlocks = 40;

// A finished super-chunk build.
struct ChunkBuildResult {
    ChunkKey                key{};
    int                     lod = 0;
    bool                    bootstrap = false;
    Terrain::SuperChunkData data;
    bool                    canceled = false;
};

// How LOD is chosen: a voxel should cover at most `pixel_threshold` pixels at the distance
// of the chunk.
struct LodSettings {
    float fov_degrees      = 90.0f;   // vertical field of view
    float screen_height    = 720.0f;  // pixels
    float pixel_threshold  = 1.5f;    // max on-screen voxel size (pixels)
    float hysteresis       = 0.25f;   // LOD levels of slack before a chunk is rebuilt
};

struct StreamingStats {
    uint32_t loaded = 0;
    uint32_t loaded_per_lod[LOD_COUNT] = {};
    uint32_t loaded_per_cascade[MAX_CASCADES] = {};
    uint32_t in_flight = 0;
    uint32_t queued = 0;
    uint64_t pool_used_words = 0;
    uint64_t pool_total_words = POOL_WORDS;
    uint32_t data_bricks = 0;
    uint32_t solid_bricks = 0;
    uint32_t starved = 0;   // chunks that could not get pool memory recently
    bool     distance_field_valid = false;   // false while any field is reset to "no skipping"
    float    lod_bias = 0.0f;                // LOD levels added by memory pressure
    uint32_t cascades = 0;
    uint32_t total_chunks = 0;               // chunks in all resident windows
};

// What the render thread spent inside one UpdateCamera + FlushUploads.  Filled every frame
// from storage reserved at init, so reading it allocates nothing.
struct StreamFrameProfile {
    double wait_ms = 0;
    double evict_ms = 0;
    double scan_ms = 0;
    double queue_ms = 0;
    double integrate_ms = 0;
    double upload_ms = 0;
    double df_publish_ms = 0;
    uint32_t evicted = 0;
    uint32_t bulk_resets = 0;
    uint32_t cascades_scanned = 0;
    uint32_t integrated = 0;
    uint32_t integrated_words = 0;
    uint32_t deferred = 0;
    uint32_t sync_pool_copies = 0;
    uint64_t upload_bytes = 0;
};

// ============================================================
// ChunkStreamingManager
// ============================================================
class ChunkStreamingManager {
public:
    ChunkStreamingManager();
    ~ChunkStreamingManager();

    // Allocate the GPU pool and per-cascade grids and launch workers.
    void Init(uint32_t cascade_count = MAX_CASCADES);

    void SetLodSettings(const LodSettings& s) { lod_settings_ = s; }
    const LodSettings& GetLodSettings() const { return lod_settings_; }
    uint32_t CascadeCount() const { return static_cast<uint32_t>(cascades_.size()); }

    // Call once per frame: schedules loads / LOD changes / evictions from the camera.
    // Camera position is double so chunk selection stays exact after a long flight.
    void UpdateCamera(double cam_x, double cam_y, double cam_z, float3 cam_fwd);

    // Call once per frame: integrates completed chunks (within a budget) and
    // uploads changed GPU state.  Returns true if GPU data changed.
    bool FlushUploads();

    // Recorded just after the trace kernel (not owned).  The next UpdateCamera makes the copy
    // stream wait for it before replacing pool bricks, cell indices, or per-chunk LOD, so the
    // in-flight trace never sees one of those updated and the others still old.
    void NoteTraceFinished(cudaEvent_t done);

    // The render stream must wait for this frame's uploads before it traces.
    void JoinCopiesTo(cudaStream_t renderStream) const;

    // Blocking helper: pumps the streamer until every cascade-0 SC within `radius_sc`
    // (Chebyshev, in super-chunks) of the camera is resident, or the timeout hits.
    void WaitForInitialChunks(double cam_x, double cam_y, double cam_z,
                              int radius_sc, double timeout_seconds = 60.0);

    // Per-frame description of the cascades for the tracer: device pointers plus, for the
    // given camera, each cascade's cell offset and the camera position in its grid.
    CascadeTable BuildCascadeTable(double cam_x, double cam_y, double cam_z) const;

    StreamingStats GetStats() const;
    void NoteStarved(int cascade, uint32_t phys);

    // Breakdown of the UpdateCamera/FlushUploads that just ran.  Valid until the next UpdateCamera.
    const StreamFrameProfile& LastFrameProfile() const { return frame_profile_; }

private:
    VirtualMap<3> virtualMap;

    // ---- per-SC resident state (main thread only), indexed by physical slot ----
    struct Slot {
        ChunkKey key{};
        bool     loaded = false;
        int      lod = 0;
        // Pool storage: a chunk's bricks are split into blocks so that no allocation is larger
        // than MAX_POOL_BLOCK_WORDS (a fragmented pool can still hold a big chunk).
        FreeRange blocks[kMaxSlotBlocks]{};
        uint8_t  nblocks = 0;
        uint32_t words = 0;      // pool words held (sum over blocks)
        uint32_t data_bricks = 0;
        uint32_t solid_bricks = 0;
        float    distance = 0.f; // camera distance, refreshed whenever the cascade is scanned
        uint64_t retry_frame = 0; // do not rebuild before this frame (pool pressure)
        uint32_t fail_count = 0;  // consecutive pool refusals (exponential back-off)
        // Coarse stand-in built so that something is visible quickly; it is refined to its
        // canonical LOD (without hysteresis) as soon as possible.
        bool     provisional = false;
    };

    struct BuildRequest {
        ChunkKey key;
        int      lod;
        float    priority;
        bool     first_load;
        bool     bootstrap = false;   // coarse stand-in for a chunk that is not resident yet
        bool operator<(const BuildRequest& o) const { return priority < o.priority; }
    };

    // One resident window at 2^index scale.
    struct Cascade {
        int      index = 0;
        double   sc_size = 0.0;   // world units per super-chunk
        double   scale = 1.0;     // world units per grid unit (2^index)

        // GPU
        uint32_t* d_cell_index  = nullptr;  // LR_TOTAL uint32_ts
        uint8_t*  d_sc_lod      = nullptr;  // SC_TOTAL
        uint8_t*  d_sc_dist     = nullptr;  // SC_TOTAL: super-chunk distance to the nearest non-empty one
        uint8_t*  d_dist_field  = nullptr;  // LR_TOTAL
        uint32_t* d_lowres_bits = nullptr;  // (LR_TOTAL + 31)/32

        // Pinned (page-locked) host buffers.  Written only on the main thread, except the distance
        // field: the DF thread fills one of pin_df[] and the main thread DMAs the other.  The GPU
        // reads them through async DMA, so a buffer is not rewritten until that copy's event fires.
        uint32_t* pin_cell_index = nullptr;
        uint8_t*  pin_dist_field = nullptr;
        uint8_t*  pin_dist_alt   = nullptr;
        uint8_t*  pin_df[2] = {nullptr, nullptr};
        int       df_write = 0;       // pin_df index the DF thread may fill
        int       df_ready = -1;      // pin_df index waiting for DMA, -1 if none
        int       df_inflight = -1;   // pin_df index the GPU is currently reading
        uint32_t* pin_lr_bits    = nullptr;
        uint8_t*  pin_sc_lod     = nullptr;
        uint8_t*  pin_sc_dist    = nullptr;
        // DMA sources. The CPU keeps writing pin_*; UploadGPUState copies the bytes that
        // will be sent into the free DMA slot so the next frame does not wait for the copy.
        uint32_t* dma_cell_index[2] = {nullptr, nullptr};
        uint32_t* dma_lr_bits[2] = {nullptr, nullptr};
        uint8_t*  dma_sc_lod[2] = {nullptr, nullptr};
        uint8_t*  dma_sc_dist[2] = {nullptr, nullptr};
        int32_t*  dma_col_top[2] = {nullptr, nullptr};
        // Column tops (CascadeView::col_top), rebuilt by RebuildColumnTops whenever col_tops_dirty_.
        int32_t*  d_col_top      = nullptr;
        int32_t*  pin_col_top    = nullptr;
        int32_t   content_top    = INT32_MAX;   // max over the columns (world cell row)
        bool      col_tops_dirty = true;
        std::vector<int32_t> sc_top;      // SC_TOTAL: world cell row above the highest non-empty cell (INT32_MIN: empty)


        // Per-cell occupancy and per-SC load state; protected by occ_mutex_ for the brief
        // snapshot the DF thread takes.
        std::vector<uint8_t> occupancy;   // LR_TOTAL entries (0 or 1), tiled Morton
        std::vector<uint8_t> sc_loaded;   // SC_TOTAL entries
        std::vector<uint8_t> sc_nonempty; // SC_TOTAL entries (main thread): any occupied cell
        bool sc_dist_dirty = false;

        std::vector<Slot>     slots;      // SC_TOTAL, main thread only
        std::vector<uint8_t>  sc_dirty;
        std::vector<uint32_t> dirty_list;
        bool gpu_full_dirty = false;   // reserved; uploads stay on dirty tiles unless nearly the whole grid changed
        // After a bulk reset the device grid was cleared in place.  Untouched pinned tiles still
        // hold the old chunk, so a merged upload must not include them.
        bool host_grid_stale = false;
        bool defer_lod_clear = false;   // pin_sc_lod memset waits until the in-flight DMA finishes
        bool df_gpu_dirty = false;
        bool df_all_ones  = true;         // pinned DF holds the "no skipping" field

        // Distance-field rebuild state; guarded by df_mutex_.
        bool                 df_rebuild_requested = false;
        uint64_t             df_epoch = 0;
        std::vector<uint8_t> df_result;
        bool                 df_result_ready = false;

        // Window / scan state (main thread).
        int64_t  floor_[3] = {0, 0, 0};        // floor(cam / sc_size)
        bool     window_valid = false;
        bool     scanned = false;
        double   scan_cam[3] = {0, 0, 0};
        float    scan_bias = 0.0f;
        bool     backlog = false;              // something to look at again once `pending` is empty
        uint64_t next_backlog_scan = 0;        // earliest frame of a backlog-only rescan
        // Candidates found by the last scan (max-heap by priority); the best ones are moved into the
        // build queue as it has room, so no cascade is starved by a finer one.
        std::vector<BuildRequest> pending;
    };
    std::vector<Cascade> cascades_;

    struct InFlight { int lod; };
    // Main thread only: ownership of a key lasts until its result is consumed.
    std::unordered_map<ChunkKey, InFlight, ChunkKeyHash> in_flight_;

    // What a chunk should be built at, given its current state.  Returns false if nothing is needed.
    bool PlanLod(const Slot* resident_slot, int cascade, bool covered, float lod_f, int& lod, bool& bootstrap) const;

    // ---- Worker thread ----
    void WorkerThread();
    ChunkBuildResult BuildChunk(const ChunkKey& key, int lod);

    // ---- Per-frame state integration ----
    void IntegrateResult(ChunkBuildResult& result);
    void EvictSlot(Cascade& c, uint32_t phys);
    void EvictSlots(Cascade& c, const uint32_t* phys, uint32_t count);
    void NoteSlotLoaded(const Cascade& c, const Slot& s);
    void NoteSlotUnloaded(const Cascade& c, const Slot& s);
    void BulkResetCascade(Cascade& c);
    void UploadGPUState();
    void WaitForPinnedCopies();
    void CommitDeferredPins();
    void RefreshLodPixels();
    uint32_t PhysicalSuperChunkIndex(const ChunkKey& key) const;
    bool IsWithinStreamBounds(const ChunkKey& key) const;
    bool IsBuildCancelled(const ChunkKey& key);
    bool EvictFarthestBeyond(float distance);
    uint32_t AllocWords(uint32_t count, float requester_distance);
    struct Victim { float distance; uint32_t cascade; uint32_t phys; };
    std::vector<Victim> victims_;       // max-heap by distance, rebuilt lazily once per frame
    uint64_t victims_frame_ = ~0ull;
    void ScanCascade(Cascade& c, std::vector<BuildRequest>& out,
                     const std::unordered_set<ChunkKey, ChunkKeyHash>* flying);
    static bool AllocateCascade(Cascade& c);
    static void FreeCascade(Cascade& c);
    static void BuildSuperChunkDistance(const Cascade& c, uint8_t* out);
    void RebuildColumnTops();
    bool col_tops_dirty_ = true;

    // ---- LOD ----
    float ChunkDistance(const ChunkKey& key) const;        // camera -> nearest point of the SC
    float LodFloat(float distance) const;                  // continuous total LOD for a distance
    // Chunk LOD of a cascade with hysteresis; current_lod < 0: none.  `covered` chunks (inside
    // the next finer cascade's window) always use COVERED_LOD.
    int   ResolveLod(float lod_f, int cascade, bool covered, int current_lod) const;
    bool  LodAcceptable(float lod_f, int cascade, bool covered, int lod) const;
    bool  IsCoveredByFinerCascade(const ChunkKey& key) const;
    // True when a coarser cascade holds resident data at this chunk's position: the tracer falls
    // back to it while the chunk streams in.  Without it the chunk is a hole.
    bool  HasCoarserData(const ChunkKey& key) const;
    float ChunkPriority(const ChunkKey& key, float distance, bool first_load) const;
    void  UpdatePoolPressure();

    // ---- Distance field (rebuilt off the main thread) ----
    // Plain chunk loads never make the published field unsafe (unloaded cells are
    // seeds), so they only request a rebuild.  Evictions / LOD swaps that add
    // occupancy bump the cascade's df_epoch, which discards in-flight builds and resets the
    // field to "no skipping" until a fresh one is published.
    void DFThread();
    void BuildDF(const std::vector<uint8_t>& occ, const std::vector<uint8_t>& loaded,
                 uint8_t* out);
    void InvalidateDistanceField(Cascade& c);
    void RequestDistanceFieldRebuild(Cascade& c);

    std::thread              df_thread_;
    std::atomic<bool>        df_shutdown_{false};
    std::mutex               df_mutex_;     // guards the df_* fields of every cascade
    std::condition_variable  df_cv_;

    // ---- Brick pool: contiguous-range free list, in words, shared by all cascades ----
    uint32_t AllocContig(uint32_t count);   // returns base word or UINT32_MAX
    void     FreeContig (uint32_t base, uint32_t count);
    void     FreeContigMany(std::vector<FreeRange>& extra);   // sorted merge, for a burst of frees
    void     FreeBlocks(Slot& s);
    std::vector<uint32_t> AcquireWords();
    void ReleaseWords(std::vector<uint32_t>&& words);
    void PushUpload(ChunkBuildResult&& result);
    void DrainUploads();
    std::vector<FreeRange> free_ranges_;
    std::vector<FreeRange> freed_scratch_;
    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t  trace_done_ = nullptr;   // previous frame's trace, not owned
    uint64_t pool_used_words_ = 0;
    uint32_t pool_words_ = POOL_WORDS;   // actual allocation (may be smaller if the GPU is short on memory)
    uint32_t* d_pool_ = nullptr;

    uint32_t  lr_words_ = 0;   // (LR_TOTAL + 31) / 32
    mutable std::mutex occ_mutex_;

    bool pinned_copy_pending_ = false;
    cudaEvent_t pinned_copies_done_ = nullptr;   // recorded after the last batch of pinned-buffer copies
    cudaEvent_t dma_done_[2] = {nullptr, nullptr};
    bool dma_busy_[2] = {false, false};
    int  dma_slot_ = 0;
    bool dma_ready_ = false;   // false: fall back to uploading straight from pin_* and waiting
    // Pinned staging for pool uploads (async, fenced by pinned_copies_done_); one frame's integration
    // budget plus the largest possible chunk.
    static constexpr uint32_t STAGING_WORDS = MAX_INTEGRATE_WORDS_PER_FRAME + BRICKS_PER_SC * (1u + Terrain::BrickDataWords(0));
    uint32_t* pin_staging_ = nullptr;
    uint32_t* dma_staging_[2] = {nullptr, nullptr};
    uint32_t  staging_used_ = 0;
    void EnsureDmaSlotFree();
    void ReleaseDmaSlot();

    // ---- Active build tracking + cancellation (worker + main thread) ----
    std::unordered_set<ChunkKey, ChunkKeyHash> building_;
    std::unordered_set<ChunkKey, ChunkKeyHash> cancel_requested_;
    std::mutex                                  build_state_mutex_;

    // ---- Worker thread pool ----
    std::vector<std::thread> workers_;
    std::atomic<bool>        shutdown_{false};

    // ---- Build request priority queue (max-heap by priority) ----
    std::priority_queue<BuildRequest> build_queue_;
    mutable std::mutex                build_queue_mutex_;
    std::condition_variable           build_queue_cv_;

    // ---- Completed build results (workers -> main thread) ----
    // Fixed ring, so a finished chunk does not allocate a queue node on either thread.
    std::vector<ChunkBuildResult> upload_slots_;
    size_t upload_head_ = 0, upload_tail_ = 0, upload_count_ = 0;
    std::mutex                    upload_queue_mutex_;
    std::condition_variable       upload_cv_;
    std::vector<ChunkBuildResult> ready_;   // main thread, drained from the ring
    size_t ready_begin_ = 0;
    std::mutex word_pool_mu_;
    std::vector<std::vector<uint32_t>> word_pool_;
    std::vector<uint32_t> evict_list_;
    std::vector<BuildRequest> queue_scratch_;
    StreamFrameProfile frame_profile_{};

    // ---- Camera (main thread) ----
    double   cam_pos_[3] = {0.0, 0.0, 0.0};     // real position: windows, eviction, slot mapping
    double   pred_pos_[3] = {0.0, 0.0, 0.0};    // look-ahead position: LOD, priority, scan decisions
    double   prev_cam_[3] = {0.0, 0.0, 0.0};
    double   vel_[3] = {0.0, 0.0, 0.0};         // smoothed velocity, units per second
    bool     vel_zero_ = true;
    bool     have_prev_cam_ = false;
    std::chrono::steady_clock::time_point last_camera_time_{};
    float3   cam_fwd_ = {0.f, 0.f, 1.f};
    uint64_t frame_ = 0;
    LodSettings lod_settings_{};
    float    lod_bias_ = 0.0f;        // extra LOD levels while the pool is under pressure
    double   lod_pixels_ = 1.0;       // height / (2 tan(fov/2)), refreshed once per frame
    struct PendingPinClear { int cascade; uint32_t phys; };
    std::vector<PendingPinClear> pending_pin_clears_;
    bool     copy_scope_open_ = false;
    uint32_t pressure_events_ = 0;    // chunks refused by the pool since the last check
    uint32_t stat_loaded_ = 0;
    uint32_t stat_lod_[5] = {};
    uint32_t stat_cascade_[MAX_CASCADES] = {};
    uint32_t stat_data_bricks_ = 0;
    uint32_t stat_solid_bricks_ = 0;
    struct StarvedSlot { int cascade; uint32_t phys; };
    mutable std::vector<StarvedSlot> starved_slots_;
    bool     camera_valid_ = false;
};

} // namespace GPUDDA

#endif // CHUNK_STREAMING_MANAGER_CUH
