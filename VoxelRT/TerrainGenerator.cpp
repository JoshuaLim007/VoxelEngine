#include "TerrainGenerator.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace GPUDDA {
namespace Terrain {

namespace {

// ---------------------------------------------------------------------------
// World shape parameters.  Lengths are authored in metres and multiplied by kWorldScale
// (voxels per metre), so the voxels are 1/kWorldScale m (micro voxels).
// ---------------------------------------------------------------------------
constexpr double kWorldScale   = WORLD_SCALE;
constexpr double kHeightBase   = 200.0 * kWorldScale;   // mean ground height
constexpr double kHeightAmp    = 1050.0 * kWorldScale;   // fBm multiplier (peaks ~1-2 km)
constexpr double kHeightWave   = 2500.0 * kWorldScale;  // wavelength of the first fBm octave
constexpr int    kMaxOctaves   = 13;      // down to ~0.6 m wavelength (6 voxels) at 10 voxels per metre
// Octaves shorter than kSmoothWave lose amplitude faster than they lose wavelength, so the ground is
// smoother at the metre scale (gentle grassy slopes) while the large shapes keep their relief.
constexpr double kSmoothWave   = 600.0 * kWorldScale;
constexpr double kFineGain     = 0.42;
// Amplitude of the next fBm octave, given the current one and the next wavelength.
constexpr double NextOctaveAmp(double amp, double nextWave) {
    return amp * (nextWave >= kSmoothWave ? 0.5 : kFineGain);
}
// Large-scale octaves (wavelength 2x, 4x, ... the base one) give the far field relief that is
// still taller than its coarse voxels; their amplitude decays only slowly (kLowDecay per octave).
constexpr int    kLowOctaves   = 10;
constexpr double kLowDecay     = 0.7;
// Mountain ranges vs plains: a very low-frequency mask in [kMaskMin, 1] scales the fBm octaves
// and the first kMaskedLowOctaves large-scale octaves; the rest of those (>= 10 km) are not masked.
constexpr int    kMaskedLowOctaves = 1;
constexpr double kMaskWave     = 18000.0 * kWorldScale;
constexpr double kMaskMin      = 0.18;
// Every octave is clamped to [-1, 1] and the mask is <= 1, so |fBm| < the sum of all amplitudes
// (computed from the same amplitude schedule as the evaluators, not typed in).
constexpr double HeightSumBound() {
    double sum = 0.0, amp = 1.0;
    for (int j = 1; j <= kLowOctaves; ++j) { amp *= kLowDecay; sum += amp; }
    amp = 1.0;
    double wave = kHeightWave;
    for (int i = 0; i < kMaxOctaves; ++i) { sum += amp; wave *= 0.5; amp = NextOctaveAmp(amp, wave); }
    return sum;
}
constexpr double kGlobalMinH   = kHeightBase - HeightSumBound() * kHeightAmp;
constexpr double kGlobalMaxH   = kHeightBase + HeightSumBound() * kHeightAmp;

constexpr double kOverhangAmp  = 1.0 * kWorldScale;    // max vertical displacement of the surface (small ledges)
// Caves are a shallow band under the surface: they can only be seen where they open to it, and
// every carved brick costs generation time and pool memory (a 600 m band cost ~3/4 of both).
constexpr double kCaveMinDepth = 3.0 * kWorldScale;     // tunnels start this far below the surface
constexpr double kCaveMaxDepth = 40.0 * kWorldScale;    // below this everything is solid bedrock
constexpr double kTunnelWidth  = 0.07;    // |noise| threshold of a tunnel
constexpr double kCavernLevel  = 0.62;    // noise above this is a cavern

constexpr double kIslandMinY   = 840.0 * kWorldScale;   // floating island layer
constexpr double kIslandMaxY   = 1360.0 * kWorldScale;
constexpr double kIslandCenter = 1100.0 * kWorldScale;
constexpr double kIslandHalf   = 260.0 * kWorldScale;

// LODs coarser than this drop the corresponding 3D feature.
constexpr double kOverhangMaxVoxel = 4.5 * kWorldScale;
constexpr double kCaveMaxVoxel     = 2.0 * kWorldScale;
constexpr double kIslandMaxVoxel   = 64.0 * kWorldScale;

enum Seeds : uint32_t {
    kSeedHeight   = 0x1000u,
    kSeedOverhang = 0x2000u,
    kSeedTunnelA  = 0x3000u,
    kSeedTunnelB  = 0x4000u,
    kSeedCavern   = 0x5000u,
    kSeedIsland   = 0x6000u,
    kSeedMask     = 0x7000u,
};

// ---------------------------------------------------------------------------
// Integer-lattice gradient noise (double precision, no float32 position loss)
// ---------------------------------------------------------------------------
inline uint64_t Mix64(uint64_t h) {
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

inline uint32_t Hash3(int64_t x, int64_t y, int64_t z, uint32_t seed) {
    uint64_t h = Mix64(static_cast<uint64_t>(x) * 0x9E3779B97F4A7C15ULL + seed);
    h = Mix64(h ^ (static_cast<uint64_t>(y) * 0xC2B2AE3D27D4EB4FULL));
    h = Mix64(h ^ (static_cast<uint64_t>(z) * 0x165667B19E3779F9ULL));
    return static_cast<uint32_t>(h >> 32);
}

inline double Fade(double t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
inline double Lerp(double a, double b, double t) { return a + (b - a) * t; }
inline double Clamp1(double v) { return v < -1.0 ? -1.0 : (v > 1.0 ? 1.0 : v); }

const int8_t kGrad3[12][3] = {
    {1, 1, 0}, {-1, 1, 0}, {1, -1, 0}, {-1, -1, 0},
    {1, 0, 1}, {-1, 0, 1}, {1, 0, -1}, {-1, 0, -1},
    {0, 1, 1}, {0, -1, 1}, {0, 1, -1}, {0, -1, -1}};

// The 8 gradients at the corners of a lattice cell (index cx + 2 * cy + 4 * cz).  Hashing them
// dominates the cost of the noise, so grid evaluators reuse a cell for every sample inside it.
struct Cell3 {
    const int8_t* g[8];
};

inline void LoadCell3(Cell3& c, int64_t ix, int64_t iy, int64_t iz, uint32_t seed) {
    for (int k = 0; k < 8; ++k)
        c.g[k] = kGrad3[Hash3(ix + (k & 1), iy + ((k >> 1) & 1), iz + (k >> 2), seed) % 12u];
}

// Output in [-1, 1]; (dx, dy, dz) is the position inside the cell.
inline double EvalCell3(const Cell3& c, double dx, double dy, double dz) {
    const double u = Fade(dx), v = Fade(dy), w = Fade(dz);
    auto corner = [&](int cx, int cy, int cz) {
        const int8_t* g = c.g[cx + 2 * cy + 4 * cz];
        return g[0] * (dx - cx) + g[1] * (dy - cy) + g[2] * (dz - cz);
    };
    const double x00 = Lerp(corner(0, 0, 0), corner(1, 0, 0), u);
    const double x10 = Lerp(corner(0, 1, 0), corner(1, 1, 0), u);
    const double x01 = Lerp(corner(0, 0, 1), corner(1, 0, 1), u);
    const double x11 = Lerp(corner(0, 1, 1), corner(1, 1, 1), u);
    return Clamp1(Lerp(Lerp(x00, x10, v), Lerp(x01, x11, v), w));
}

// Noise on a regular grid of (n1)^3 nodes: node (i, j, k) is at (ox + i*spacing, oy + j*spacing,
// oz + k*spacing), scaled by 1/(wx, wy, wz).  Every axis is split into runs of nodes that share a
// lattice cell, so each cell's corner gradients are hashed exactly once.
struct AxisRuns {
    int64_t cell[33];     // lattice cell of each node
    double frac[33];      // position inside that cell
    int runStart[34];     // runs of equal cell: [runStart[r], runStart[r + 1])
    int runs = 0;
};

inline void BuildAxisRuns(AxisRuns& a, double origin, double spacing, int n1, double wave) {
    a.runs = 0;
    for (int i = 0; i < n1; ++i) {
        const double p = (origin + i * spacing) / wave;
        const double f = std::floor(p);
        a.cell[i] = static_cast<int64_t>(f);
        a.frac[i] = p - f;
        if (i == 0 || a.cell[i] != a.cell[i - 1]) a.runStart[a.runs++] = i;
    }
    a.runStart[a.runs] = n1;
}

void PerlinGrid3(double ox, double oy, double oz, double spacing, int n1,
                 double wx, double wy, double wz, uint32_t seed, double* out) {
    AxisRuns ax, ay, az;
    BuildAxisRuns(ax, ox, spacing, n1, wx);
    BuildAxisRuns(ay, oy, spacing, n1, wy);
    BuildAxisRuns(az, oz, spacing, n1, wz);
    Cell3 cell;
    for (int rz = 0; rz < az.runs; ++rz) {
        for (int ry = 0; ry < ay.runs; ++ry) {
            for (int rx = 0; rx < ax.runs; ++rx) {
                LoadCell3(cell, ax.cell[ax.runStart[rx]], ay.cell[ay.runStart[ry]], az.cell[az.runStart[rz]], seed);
                for (int k = az.runStart[rz]; k < az.runStart[rz + 1]; ++k)
                    for (int j = ay.runStart[ry]; j < ay.runStart[ry + 1]; ++j) {
                        double* row = out + (static_cast<size_t>(k) * n1 + j) * n1;
                        for (int i = ax.runStart[rx]; i < ax.runStart[rx + 1]; ++i)
                            row[i] = EvalCell3(cell, ax.frac[i], ay.frac[j], az.frac[k]);
                    }
            }
        }
    }
}

const double kGrad2[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1},
                             {0.70710678, 0.70710678}, {-0.70710678, 0.70710678},
                             {0.70710678, -0.70710678}, {-0.70710678, -0.70710678}};

struct Cell2 {
    const double* g[4];   // index cx + 2 * cz
};

inline void LoadCell2(Cell2& c, int64_t ix, int64_t iz, uint32_t seed) {
    for (int k = 0; k < 4; ++k)
        c.g[k] = kGrad2[Hash3(ix + (k & 1), 0, iz + (k >> 1), seed) & 7u];
}

// Output in [-1, 1].  A unit-gradient 2D lattice noise peaks at sqrt(2)/2; it is stretched to [-1, 1].
inline double EvalCell2(const Cell2& c, double dx, double dz) {
    const double u = Fade(dx), w = Fade(dz);
    auto corner = [&](int cx, int cz) {
        const double* g = c.g[cx + 2 * cz];
        return g[0] * (dx - cx) + g[1] * (dz - cz);
    };
    return Clamp1(1.41421356 * Lerp(Lerp(corner(0, 0), corner(1, 0), u),
                                    Lerp(corner(0, 1), corner(1, 1), u), w));
}

// Output in [-1, 1].
double Perlin2(double x, double z, uint32_t seed) {
    const double fx = std::floor(x), fz = std::floor(z);
    Cell2 cell;
    LoadCell2(cell, static_cast<int64_t>(fx), static_cast<int64_t>(fz), seed);
    return EvalCell2(cell, x - fx, z - fz);
}

// ---------------------------------------------------------------------------
// Fields
// ---------------------------------------------------------------------------
// In [kMaskMin, 1]: 1 in mountain ranges, kMaskMin in the plains between them.
inline double MaskFromNoise(double n) {
    double t = (n + 0.2) / 0.6;
    t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
    return kMaskMin + (1.0 - kMaskMin) * (t * t * (3.0 - 2.0 * t));
}

// The unmasked large-scale octaves are summed into `base`, the masked octaves into `detail`; the height
// is kHeightBase + kHeightAmp * (base + mask * detail).  HeightRow uses the same octaves, amplitudes
// and order, so both evaluators produce identical sums.
double HeightAt(double x, double z, double voxel) {
    double base = 0.0, detail = 0.0;
    // Large-scale octaves first (they are always wider than the voxels that need them).
    {
        double amp = 1.0, wave = kHeightWave;
        for (int j = 1; j <= kLowOctaves; ++j) {
            wave *= 2.0;
            amp *= kLowDecay;
            if (wave < 2.0 * voxel) continue;
            (j <= kMaskedLowOctaves ? detail : base) +=
                amp * Perlin2(x / wave, z / wave, kSeedHeight + 0x400u + static_cast<uint32_t>(j) * 977u);
        }
    }
    double amp = 1.0, wave = kHeightWave;
    for (int i = 0; i < kMaxOctaves; ++i) {
        // An octave narrower than two voxels would only alias.
        if (wave < 2.0 * voxel) break;
        detail += amp * Perlin2(x / wave, z / wave, kSeedHeight + static_cast<uint32_t>(i) * 977u);
        wave *= 0.5;
        amp = NextOctaveAmp(amp, wave);
    }
    const double mask = MaskFromNoise(Perlin2(x / kMaskWave, z / kMaskWave, kSeedMask));
    return kHeightBase + kHeightAmp * (base + mask * detail);
}

// Heights of one row of voxel-centre columns (x = ox + (i + 0.5) * voxel, i < count) at depth z.
// Same octaves in the same order as HeightAt (so the sums are identical), but octave-major so
// that every octave hashes its lattice cell only when the row enters a new one.
void HeightRow(double ox, double z, uint32_t count, double voxel, float* out) {
    static thread_local std::vector<double> base, detail, mask;
    base.assign(count, 0.0);
    detail.assign(count, 0.0);
    mask.assign(count, 0.0);

    auto addOctave = [&](std::vector<double>& acc, double amp, double wave, uint32_t seed) {
        const double zq = z / wave;
        const double fz = std::floor(zq);
        const int64_t iz = static_cast<int64_t>(fz);
        const double dz = zq - fz;
        Cell2 cell;
        int64_t cix = 0;
        bool have = false;
        for (uint32_t i = 0; i < count; ++i) {
            const double xq = (ox + (i + 0.5) * voxel) / wave;
            const double fx = std::floor(xq);
            const int64_t ix = static_cast<int64_t>(fx);
            if (!have || ix != cix) {
                LoadCell2(cell, ix, iz, seed);
                cix = ix;
                have = true;
            }
            acc[i] += amp * EvalCell2(cell, xq - fx, dz);
        }
    };

    {
        double amp = 1.0, wave = kHeightWave;
        for (int j = 1; j <= kLowOctaves; ++j) {
            wave *= 2.0;
            amp *= kLowDecay;
            if (wave < 2.0 * voxel) continue;
            addOctave(j <= kMaskedLowOctaves ? detail : base, amp, wave,
                      kSeedHeight + 0x400u + static_cast<uint32_t>(j) * 977u);
        }
    }
    double amp = 1.0, wave = kHeightWave;
    for (int i = 0; i < kMaxOctaves; ++i) {
        if (wave < 2.0 * voxel) break;
        addOctave(detail, amp, wave, kSeedHeight + static_cast<uint32_t>(i) * 977u);
        wave *= 0.5;
        amp = NextOctaveAmp(amp, wave);
    }
    addOctave(mask, 1.0, kMaskWave, kSeedMask);   // 0 + 1 * n == n exactly, as in HeightAt
    for (uint32_t i = 0; i < count; ++i)
        out[i] = static_cast<float>(kHeightBase + kHeightAmp * (base[i] + MaskFromNoise(mask[i]) * detail[i]));
}

inline double IslandFall(double y) {
    const double t = (y - kIslandCenter) / kIslandHalf;
    return t < 0.0 ? 1.4 * std::pow(-t, 1.2) : 2.6 * t * t;
}

// > 0 inside a floating island.
inline double IslandDensity(double field, double y) {
    return field - 0.15 - IslandFall(y);
}

// Smallest "fall" term of IslandDensity over y in [yLo, yHi] (an upper bound on how solid an island can be).
inline double MinIslandFall(double yLo, double yHi) {
    if (yLo <= kIslandCenter && yHi >= kIslandCenter) return 0.0;
    return std::min(IslandFall(yLo), IslandFall(yHi));
}

// ---------------------------------------------------------------------------
// Voxel layout inside a brick: tiled Morton, identical to GetSampleIndex in
// VolumeRaytracer.cuh (the GPU reads bricks with that function).
// ---------------------------------------------------------------------------
inline uint32_t Part1By2(uint32_t x) {
    x &= 0x7;
    x = (x | (x << 8)) & 0x00000F00Fu;
    x = (x | (x << 4)) & 0x000C30C3u;
    x = (x | (x << 2)) & 0x00249249u;
    return x;
}

// Per-axis parts of the brick voxel index: index(x, y, z) = x[x] | y[y] | z[z].  The tile index
// (x>>3) + (y>>3)*tiles + (z>>3)*tiles^2 puts every axis in its own bit field (tiles is a power
// of two), so adding and OR-ing give the same result.
struct MortonTables {
    uint32_t x[32], y[32], z[32];
};

MortonTables MakeMortonTables(uint32_t dim) {
    MortonTables t{};
    const uint32_t tiles = dim >> 3;
    for (uint32_t i = 0; i < dim; ++i) {
        const uint32_t spread = Part1By2(i & 7u);
        t.x[i] = (i >> 3) * 512u + spread;
        t.y[i] = (i >> 3) * tiles * 512u + (spread << 1);
        t.z[i] = (i >> 3) * tiles * tiles * 512u + (spread << 2);
    }
    return t;
}

// Trilinear lattice of one noise field covering a brick.
struct Lattice {
    int n = 0;                    // cells per axis
    std::vector<float> v;         // (n+1)^3 samples
    float lo = 0.f, hi = 0.f;     // range of the samples; every interpolated value lies inside it

    void Set(int cells, const double* values) {
        n = cells;
        const size_t count = static_cast<size_t>(n + 1) * (n + 1) * (n + 1);
        v.resize(count);
        lo = hi = static_cast<float>(values[0]);
        for (size_t i = 0; i < count; ++i) {
            v[i] = static_cast<float>(values[i]);
            lo = std::min(lo, v[i]);
            hi = std::max(hi, v[i]);
        }
    }
    // The interpolated value for every voxel of one row (fixed y and z, all x): interpolate in y and z
    // once per lattice cell, then only linearly along x.
    void Row(int cy, int cz, float fy, float fz, int stride, const float* fracX, float* out) const {
        const int n1 = n + 1;
        const size_t sy = n1, sz = static_cast<size_t>(n1) * n1;
        for (int cx = 0; cx < n; ++cx) {
            const float* p = v.data() + (static_cast<size_t>(cz) * n1 + cy) * n1 + cx;
            const float a0 = p[0] + (p[sy] - p[0]) * fy;
            const float b0 = p[sz] + (p[sz + sy] - p[sz]) * fy;
            const float p0 = a0 + (b0 - a0) * fz;
            const float a1 = p[1] + (p[sy + 1] - p[1]) * fy;
            const float b1 = p[sz + 1] + (p[sz + sy + 1] - p[sz + 1]) * fy;
            const float p1 = a1 + (b1 - a1) * fz;
            const float d = p1 - p0;
            for (int k = 0; k < stride; ++k) {
                const int vx = cx * stride + k;
                out[vx] = p0 + d * fracX[vx];
            }
        }
    }
};

// The 3D fields, sampled on a brick's node lattice.  Each fills `lat` with exactly the values the
// per-point field functions would produce (see PerlinGrid3).
struct FieldScratch {
    std::vector<double> a, b;
};

void FillTwoOctaveLattice(Lattice& lat, FieldScratch& s, double ox, double oy, double oz, double spacing, int cells,
                          double wa, double ha, uint32_t seedA, double ka,
                          double wb, double hb, uint32_t seedB, double kb) {
    const int n1 = cells + 1;
    const size_t count = static_cast<size_t>(n1) * n1 * n1;
    s.a.resize(count);
    s.b.resize(count);
    PerlinGrid3(ox, oy, oz, spacing, n1, wa, ha, wa, seedA, s.a.data());
    PerlinGrid3(ox, oy, oz, spacing, n1, wb, hb, wb, seedB, s.b.data());
    for (size_t i = 0; i < count; ++i) s.a[i] = Clamp1(ka * s.a[i] + kb * s.b[i]);
    lat.Set(cells, s.a.data());
}

void FillOneOctaveLattice(Lattice& lat, FieldScratch& s, double ox, double oy, double oz, double spacing, int cells,
                          double wx, double wy, uint32_t seed) {
    const int n1 = cells + 1;
    s.a.resize(static_cast<size_t>(n1) * n1 * n1);
    PerlinGrid3(ox, oy, oz, spacing, n1, wx, wy, wx, seed, s.a.data());
    lat.Set(cells, s.a.data());
}

struct LodParams {
    int      lod;
    double   voxel;         // world units per voxel
    uint32_t bd;            // brick dim in voxels
    uint32_t res;           // voxels per SC axis
    int      stride;        // lattice stride in voxels
    double   overhang;      // effective surface displacement amplitude
    double   caveDepth;     // 0 when caves are disabled
    bool     islands;       // floating islands present at this voxel size
};

LodParams MakeLodParams(int lod, int cascade) {
    LodParams p{};
    p.lod = lod;
    p.voxel = static_cast<double>(1ull << lod) * static_cast<double>(1ull << cascade);
    p.bd = BrickDimAtLod(lod);
    p.res = SC_VOXEL_DIM >> lod;
    p.stride = p.bd >= 16 ? 4 : (p.bd >= 8 ? 2 : 1);
    p.overhang = p.voxel <= kOverhangMaxVoxel ? kOverhangAmp : 0.0;
    p.caveDepth = p.voxel <= kCaveMaxVoxel ? kCaveMaxDepth : 0.0;
    p.islands = false;  // floating islands are compiled in but currently disabled
    return p;
}

// ---------------------------------------------------------------------------
// Height-map cache.  The vertically stacked super-chunks of a column (same cascade and LOD) share
// one height map, which is otherwise the largest fixed cost of a chunk.  Maps are built privately
// and published only when complete; they are immutable and held by shared_ptr for the whole build,
// so eviction never invalidates a map that is in use.  Concurrent misses may compute a map twice.
// ---------------------------------------------------------------------------
struct HeightMap {
    std::vector<float> h;   // res * res voxel-centre heights, row-major (z, x)
    float lo = 0.f, hi = 0.f;
};

struct HeightKey {
    int64_t sx, sz;
    int cascade, lod;
    bool operator==(const HeightKey& o) const {
        return sx == o.sx && sz == o.sz && cascade == o.cascade && lod == o.lod;
    }
};

struct HeightKeyHash {
    size_t operator()(const HeightKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.sx) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(k.sz) * 0xC2B2AE3D27D4EB4FULL + (h >> 29);
        h ^= static_cast<uint64_t>(k.cascade * 8 + k.lod) * 0x165667B19E3779F9ULL + (h >> 31);
        return static_cast<size_t>(Mix64(h));
    }
};

class HeightMapCache {
public:
    static constexpr size_t kBudgetBytes = 128ull * 1024 * 1024;

    std::shared_ptr<const HeightMap> Find(const HeightKey& key) {
        std::lock_guard<std::mutex> lk(mutex_);
        auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        lru_.splice(lru_.begin(), lru_, it->second.pos);
        return it->second.map;
    }

    void Insert(const HeightKey& key, std::shared_ptr<const HeightMap> m) {
        const size_t bytes = m->h.size() * sizeof(float);
        std::lock_guard<std::mutex> lk(mutex_);
        if (map_.count(key)) return;   // another worker published it first (same content)
        lru_.push_front(key);
        map_.emplace(key, Entry{std::move(m), lru_.begin(), bytes});
        bytes_ += bytes;
        while (bytes_ > kBudgetBytes && lru_.size() > 1) {
            auto victim = map_.find(lru_.back());
            bytes_ -= victim->second.bytes;
            map_.erase(victim);
            lru_.pop_back();
        }
    }

private:
    struct Entry {
        std::shared_ptr<const HeightMap> map;
        std::list<HeightKey>::iterator pos;
        size_t bytes;
    };
    std::mutex mutex_;
    std::list<HeightKey> lru_;   // most recently used first
    std::unordered_map<HeightKey, Entry, HeightKeyHash> map_;
    size_t bytes_ = 0;
};

HeightMapCache g_heightCache;

// The height map of super-chunk column (sx, sz); nullptr when the build was cancelled.
std::shared_ptr<const HeightMap> GetHeightMap(int64_t sx, int64_t sz, int cascade, const LodParams& P,
                                              double ox, double oz, const std::function<bool()>& cancelled) {
    const HeightKey key{sx, sz, cascade, P.lod};
    if (auto m = g_heightCache.Find(key)) return m;

    auto m = std::make_shared<HeightMap>();
    m->h.resize(static_cast<size_t>(P.res) * P.res);
    for (uint32_t j = 0; j < P.res; ++j) {
        if (cancelled && (j & 15u) == 0 && cancelled()) return nullptr;
        HeightRow(ox, oz + (j + 0.5) * P.voxel, P.res, P.voxel, m->h.data() + static_cast<size_t>(j) * P.res);
    }
    const auto [lo, hi] = std::minmax_element(m->h.begin(), m->h.end());
    m->lo = *lo;
    m->hi = *hi;
    g_heightCache.Insert(key, m);
    return m;
}

} // namespace

double SurfaceHeight(double x, double z, double voxel) {
    return HeightAt(x, z, voxel);
}

double ContentMaxY(int cascade) {
    cascade = std::max(0, std::min(cascade, MAX_CASCADE_SHIFT));
    const double voxelMax = static_cast<double>(1ull << MAX_LOD) * static_cast<double>(1ull << cascade);
    const double cell = static_cast<double>(BRICK_DIM) * static_cast<double>(1ull << cascade);
    // A solid voxel's centre is below the surface (or island), its top is at most half a voxel higher.
    return std::max(kGlobalMaxH + kOverhangAmp, kIslandMaxY) + 0.5 * voxelMax + cell;
}

void BuildSuperChunk(int64_t sx, int64_t sy, int64_t sz, int cascade, int lod, SuperChunkData& out,
                     const std::function<bool()>& cancelled, bool shortcuts) {
    lod = std::max(0, std::min(lod, MAX_LOD));
    cascade = std::max(0, std::min(cascade, MAX_CASCADE_SHIFT));
    const LodParams P = MakeLodParams(lod, cascade);

    out.words.clear();
    out.data_bricks = 0;
    out.solid_bricks = 0;
    out.canceled = false;
    std::fill(out.cell, out.cell + BRICKS_PER_SC, CELL_EMPTY);

    // World size of a super-chunk / brick cell at this cascade.
    const int64_t scSize64 = static_cast<int64_t>(SC_VOXEL_DIM) << cascade;
    const double brickSize = static_cast<double>(static_cast<int64_t>(BRICK_DIM) << cascade);
    const double ox = static_cast<double>(sx * scSize64);
    const double oy = static_cast<double>(sy * scSize64);
    const double oz = static_cast<double>(sz * scSize64);
    const double scTop = oy + static_cast<double>(scSize64);

    auto overlapsIslands = [&P](double yLo, double yHi) {
        return P.islands && yHi >= kIslandMinY && yLo <= kIslandMaxY;
    };

    // Whole-chunk shortcuts from the global height bounds: skips the height map.
    if (shortcuts) {
        if (oy > kGlobalMaxH + P.overhang && !overlapsIslands(oy, scTop)) return;  // all empty
        if (scTop < kGlobalMinH - P.overhang - P.caveDepth) {                       // all solid
            std::fill(out.cell, out.cell + BRICKS_PER_SC, CELL_SOLID);
            out.solid_bricks = BRICKS_PER_SC;
            return;
        }
    }

    // Height map at voxel-centre columns of this chunk (shared with the rest of its column).
    const std::shared_ptr<const HeightMap> heightMap = GetHeightMap(sx, sz, cascade, P, ox, oz, cancelled);
    if (!heightMap) { out.canceled = true; return; }
    const float* heights = heightMap->h.data();

    // Whole-chunk shortcuts from this column's height range: the same conservative tests as above.
    if (shortcuts) {
        if (oy > heightMap->hi + P.overhang && !overlapsIslands(oy, scTop)) return;      // all empty
        if (scTop < heightMap->lo - P.overhang - P.caveDepth) {                         // all solid
            std::fill(out.cell, out.cell + BRICKS_PER_SC, CELL_SOLID);
            out.solid_bricks = BRICKS_PER_SC;
            return;
        }
    }

    const uint32_t bd = P.bd;
    const uint32_t brickWords = BrickDataWords(lod);
    const int cells = static_cast<int>(bd) / P.stride;
    const double spacing = P.stride * P.voxel;

    // Per-axis lattice cell + fraction of every voxel centre.  Thread-local so a chunk build
    // does not allocate them (workers and the render thread share one heap lock).
    static thread_local std::vector<int> latCell;
    static thread_local std::vector<float> latFrac;
    if (latCell.size() < bd) {
        latCell.resize(bd);
        latFrac.resize(bd);
    }
    for (uint32_t i = 0; i < bd; ++i) {
        latCell[i] = static_cast<int>(i) / P.stride;
        latFrac[i] = (static_cast<float>(static_cast<int>(i) % P.stride) + 0.5f) / static_cast<float>(P.stride);
    }

    static thread_local std::vector<uint32_t> brick;
    static thread_local FieldScratch scratch;
    const MortonTables morton = MakeMortonTables(bd);
    Lattice latOverhang, latTunnelA, latTunnelB, latCavern, latIsland;

    for (uint32_t lbz = 0; lbz < SC_BRICK_DIM; ++lbz) {
        if (cancelled && cancelled()) { out.canceled = true; return; }
        for (uint32_t lbx = 0; lbx < SC_BRICK_DIM; ++lbx) {
            // Column footprint of this brick.
            double hMin = 1e30, hMax = -1e30;
            for (uint32_t dz = 0; dz < bd; ++dz) {
                const float* row = heights + static_cast<size_t>(lbz * bd + dz) * P.res + lbx * bd;
                for (uint32_t dx = 0; dx < bd; ++dx) {
                    hMin = std::min(hMin, static_cast<double>(row[dx]));
                    hMax = std::max(hMax, static_cast<double>(row[dx]));
                }
            }

            for (uint32_t lby = 0; lby < SC_BRICK_DIM; ++lby) {
                const uint32_t li = lbx + lby * SC_BRICK_DIM + lbz * SC_BRICK_DIM * SC_BRICK_DIM;
                const double by0 = oy + static_cast<double>(lby) * brickSize;      // brick world y
                const double yBot = by0 + 0.5 * P.voxel;                            // lowest voxel centre
                const double yTop = by0 + (bd - 0.5) * P.voxel;                     // highest voxel centre
                const double bx0 = ox + static_cast<double>(lbx) * brickSize;
                const double bz0 = oz + static_cast<double>(lbz) * brickSize;

                const bool islands = overlapsIslands(yBot, yTop);
                // Which depth range (H - y) can this brick see?
                const double depthLo = hMin - yTop, depthHi = hMax - yBot;
                const bool mayCave = P.caveDepth > 0.0 && depthLo < P.caveDepth && depthHi > kCaveMinDepth;
                const bool band = P.overhang > 0.0 && depthHi > -P.overhang && depthLo < P.overhang;

                if (shortcuts) {
                    if (yBot > hMax + P.overhang && !islands) continue;                    // empty
                    if (yTop < hMin - P.overhang && !mayCave) {                            // solid
                        out.cell[li] = CELL_SOLID;
                        ++out.solid_bricks;
                        continue;
                    }
                }

                // ---- Per-voxel evaluation ----
                const bool needOverhang = P.overhang > 0.0;
                const bool needCave = P.caveDepth > 0.0;
                const bool useOverhang = needOverhang && (band || !shortcuts);
                bool useCave = needCave && (mayCave || !shortcuts);
                bool useIsland = P.islands && (islands || !shortcuts);

                if (useOverhang)
                    FillTwoOctaveLattice(latOverhang, scratch, bx0, by0, bz0, spacing, cells,
                                         24.0 * kWorldScale, 24.0 * kWorldScale, kSeedOverhang, 0.75, 9.0 * kWorldScale, 9.0 * kWorldScale, kSeedOverhang + 1u, 0.35);
                if (useCave) {
                    FillOneOctaveLattice(latTunnelA, scratch, bx0, by0, bz0, spacing, cells, 150.0 * kWorldScale, 110.0 * kWorldScale, kSeedTunnelA);
                    FillOneOctaveLattice(latTunnelB, scratch, bx0, by0, bz0, spacing, cells, 150.0 * kWorldScale, 110.0 * kWorldScale, kSeedTunnelB);
                    FillOneOctaveLattice(latCavern, scratch, bx0, by0, bz0, spacing, cells, 260.0 * kWorldScale, 160.0 * kWorldScale, kSeedCavern);
                    if (shortcuts) {
                        // Interpolated values stay inside the node range: when no value can reach a tunnel
                        // (both fields near zero) or a cavern, no voxel of this brick is carved.
                        constexpr float kEps = 1e-4f;
                        const float w = static_cast<float>(kTunnelWidth);
                        const bool tunnelA = latTunnelA.hi > -w - kEps && latTunnelA.lo < w + kEps;
                        const bool tunnelB = latTunnelB.hi > -w - kEps && latTunnelB.lo < w + kEps;
                        const bool cavern = latCavern.hi > static_cast<float>(kCavernLevel) - kEps;
                        if (!((tunnelA && tunnelB) || cavern)) useCave = false;
                    }
                }
                if (useIsland) {
                    FillTwoOctaveLattice(latIsland, scratch, bx0, by0, bz0, spacing, cells,
                                         240.0 * kWorldScale, 90.0 * kWorldScale, kSeedIsland, 0.8, 80.0 * kWorldScale, 40.0 * kWorldScale, kSeedIsland + 1u, 0.3);
                    // Island density = field - 0.15 - fall(y): when even the best case is not solid, skip it.
                    if (shortcuts && static_cast<double>(latIsland.hi) - 0.15 - MinIslandFall(yBot, yTop) < -1e-4)
                        useIsland = false;
                }

                brick.assign(brickWords, 0u);
                uint32_t count = 0;
                uint32_t maskX = 0, maskY = 0, maskZ = 0;   // which voxel coordinates hold a solid voxel

                float rowS3[32], rowA[32], rowB[32], rowC[32], rowI[32];
                for (uint32_t vz = 0; vz < bd; ++vz) {
                    const float* hrow = heights + static_cast<size_t>(lbz * bd + vz) * P.res + lbx * bd;
                    float hmin = hrow[0], hmax = hrow[0];
                    for (uint32_t vx = 1; vx < bd; ++vx) {
                        hmin = std::min(hmin, hrow[vx]);
                        hmax = std::max(hmax, hrow[vx]);
                    }
                    const int cz = latCell[vz];
                    const float fz = latFrac[vz];
                    for (uint32_t vy = 0; vy < bd; ++vy) {
                        const double yc = by0 + (vy + 0.5) * P.voxel;
                        const int cy = latCell[vy];
                        const float fy = latFrac[vy];
                        const uint32_t yzBits = morton.y[vy] | morton.z[vz];

                        // Which 3D fields can matter for this row?  Only those rows get interpolated.
                        const double dMin = hmin - yc, dMax = hmax - yc;
                        const bool rowOverhang = useOverhang && dMax > -P.overhang && dMin < P.overhang;
                        const bool rowCave = useCave && dMax > kCaveMinDepth && dMin < P.caveDepth;
                        const bool rowIsland = useIsland && yc >= kIslandMinY && yc <= kIslandMaxY;
                        if (rowOverhang) latOverhang.Row(cy, cz, fy, fz, P.stride, latFrac.data(), rowS3);
                        if (rowCave) {
                            latTunnelA.Row(cy, cz, fy, fz, P.stride, latFrac.data(), rowA);
                            latTunnelB.Row(cy, cz, fy, fz, P.stride, latFrac.data(), rowB);
                            latCavern.Row(cy, cz, fy, fz, P.stride, latFrac.data(), rowC);
                        }
                        if (rowIsland) latIsland.Row(cy, cz, fy, fz, P.stride, latFrac.data(), rowI);

                        for (uint32_t vx = 0; vx < bd; ++vx) {
                            const double h = hrow[vx];
                            const double depth = h - yc;

                            bool solid;
                            if (P.overhang > 0.0 && depth > -P.overhang && depth < P.overhang) {
                                const double s3 = rowOverhang ? rowS3[vx] : 0.0;
                                solid = depth > -P.overhang * s3;
                            } else {
                                solid = depth > 0.0;
                            }

                            if (solid && rowCave && depth > kCaveMinDepth && depth < P.caveDepth) {
                                if ((std::fabs(rowA[vx]) < kTunnelWidth && std::fabs(rowB[vx]) < kTunnelWidth) ||
                                    rowC[vx] > kCavernLevel)
                                    solid = false;
                            }

                            if (!solid && rowIsland)
                                solid = IslandDensity(rowI[vx], yc) > 0.0;
                            if (solid) {
                                const uint32_t bit = morton.x[vx] | yzBits;
                                brick[bit >> 5] |= 1u << (bit & 31u);
                                ++count;
                                maskX |= 1u << vx;
                                maskY |= 1u << vy;
                                maskZ |= 1u << vz;
                            }
                        }
                    }
                }

                if (count == 0) continue;
                if (count == bd * bd * bd) {
                    out.cell[li] = CELL_SOLID;
                    ++out.solid_bricks;
                    continue;
                }
                out.cell[li] = static_cast<uint32_t>(out.words.size());
                out.words.push_back(PackBrickBounds(
                    std::countr_zero(maskX), std::countr_zero(maskY), std::countr_zero(maskZ),
                    31u - std::countl_zero(maskX), 31u - std::countl_zero(maskY), 31u - std::countl_zero(maskZ)));
                out.words.insert(out.words.end(), brick.begin(), brick.end());
                ++out.data_bricks;
            }
        }
    }
}

namespace {

inline int64_t FloorDiv32(int64_t v) {
    return v >= 0 ? (v >> 5) : -(((-v) + 31) >> 5);
}

inline int LocalVoxel(int64_t v) {
    const int64_t m = v & 31;
    return static_cast<int>(m);
}

float SampleLattice(const Lattice& lat, int vx, int vy, int vz, int stride) {
    const int cells = lat.n;
    const int cx = vx / stride, cy = vy / stride, cz = vz / stride;
    const float fx = (static_cast<float>(vx % stride) + 0.5f) / static_cast<float>(stride);
    const float fy = (static_cast<float>(vy % stride) + 0.5f) / static_cast<float>(stride);
    const float fz = (static_cast<float>(vz % stride) + 0.5f) / static_cast<float>(stride);
    const int n1 = cells + 1;
    const float* p = lat.v.data() + (static_cast<size_t>(cz) * n1 + cy) * n1 + cx;
    const size_t sy = static_cast<size_t>(n1), sz = static_cast<size_t>(n1) * n1;
    const float a0 = p[0] + (p[sy] - p[0]) * fy;
    const float b0 = p[sz] + (p[sz + sy] - p[sz]) * fy;
    const float p0 = a0 + (b0 - a0) * fz;
    const float a1 = p[1] + (p[sy + 1] - p[1]) * fy;
    const float b1 = p[sz + 1] + (p[sz + sy + 1] - p[sz + 1]) * fy;
    const float p1 = a1 + (b1 - a1) * fz;
    return p0 + (p1 - p0) * fx;
}

void VoxelizeLod0BrickUncached(int64_t bx, int64_t by, int64_t bz, uint32_t bits[1024]) {
    std::fill(bits, bits + 1024, 0u);
    const LodParams P = MakeLodParams(0, 0);
    const double bx0 = static_cast<double>(bx) * BRICK_DIM;
    const double by0 = static_cast<double>(by) * BRICK_DIM;
    const double bz0 = static_cast<double>(bz) * BRICK_DIM;
    const int cells = static_cast<int>(P.bd) / P.stride;
    const double spacing = P.stride * P.voxel;

    float heights[32 * 32];
    double hMin = 1e30, hMax = -1e30;
    for (int vz = 0; vz < 32; ++vz)
        for (int vx = 0; vx < 32; ++vx) {
            const float h = static_cast<float>(HeightAt(bx0 + vx + 0.5, bz0 + vz + 0.5, P.voxel));
            heights[vx + 32 * vz] = h;
            hMin = std::min(hMin, static_cast<double>(h));
            hMax = std::max(hMax, static_cast<double>(h));
        }

    const double yBot = by0 + 0.5 * P.voxel;
    const double yTop = by0 + (P.bd - 0.5) * P.voxel;
    const double depthLo = hMin - yTop, depthHi = hMax - yBot;
    if (yBot > hMax + P.overhang) return;
    if (yTop < hMin - P.overhang && !(P.caveDepth > 0.0 && depthLo < P.caveDepth && depthHi > kCaveMinDepth)) {
        std::fill(bits, bits + 1024, 0xFFFFFFFFu);
        return;
    }

    const bool useOverhang = P.overhang > 0.0 && depthHi > -P.overhang && depthLo < P.overhang;
    const bool useCave = P.caveDepth > 0.0 && depthLo < P.caveDepth && depthHi > kCaveMinDepth;
    static thread_local FieldScratch scratch;
    static thread_local Lattice latOverhang, latA, latB, latC;
    if (useOverhang)
        FillTwoOctaveLattice(latOverhang, scratch, bx0, by0, bz0, spacing, cells,
                             24.0 * kWorldScale, 24.0 * kWorldScale, kSeedOverhang, 0.75,
                             9.0 * kWorldScale, 9.0 * kWorldScale, kSeedOverhang + 1u, 0.35);
    if (useCave) {
        FillOneOctaveLattice(latA, scratch, bx0, by0, bz0, spacing, cells, 150.0 * kWorldScale, 110.0 * kWorldScale, kSeedTunnelA);
        FillOneOctaveLattice(latB, scratch, bx0, by0, bz0, spacing, cells, 150.0 * kWorldScale, 110.0 * kWorldScale, kSeedTunnelB);
        FillOneOctaveLattice(latC, scratch, bx0, by0, bz0, spacing, cells, 260.0 * kWorldScale, 160.0 * kWorldScale, kSeedCavern);
    }

    for (int vz = 0; vz < 32; ++vz)
        for (int vy = 0; vy < 32; ++vy)
            for (int vx = 0; vx < 32; ++vx) {
                const double h = heights[vx + 32 * vz];
                const double yc = by0 + vy + 0.5;
                const double depth = h - yc;
                bool solid;
                if (useOverhang && depth > -P.overhang && depth < P.overhang)
                    solid = depth > -P.overhang * SampleLattice(latOverhang, vx, vy, vz, P.stride);
                else
                    solid = depth > 0.0;
                if (solid && useCave && depth > kCaveMinDepth && depth < P.caveDepth) {
                    if ((std::fabs(SampleLattice(latA, vx, vy, vz, P.stride)) < kTunnelWidth &&
                         std::fabs(SampleLattice(latB, vx, vy, vz, P.stride)) < kTunnelWidth) ||
                        SampleLattice(latC, vx, vy, vz, P.stride) > kCavernLevel)
                        solid = false;
                }
                if (solid) {
                    const uint32_t i = static_cast<uint32_t>(vx + 32 * (vy + 32 * vz));
                    bits[i >> 5] |= 1u << (i & 31u);
                }
            }
}

struct BrickCacheEntry {
    int64_t bx = 0, by = 0, bz = 0;
    bool valid = false;
    uint32_t bits[1024]{};
};

constexpr int kBrickCacheSize = 64;

BrickCacheEntry& BrickCacheSlot(int64_t bx, int64_t by, int64_t bz) {
    static thread_local BrickCacheEntry cache[kBrickCacheSize];
    static thread_local uint32_t clock = 0;
    for (BrickCacheEntry& e : cache)
        if (e.valid && e.bx == bx && e.by == by && e.bz == bz) return e;
    BrickCacheEntry& e = cache[clock++ % kBrickCacheSize];
    e.bx = bx; e.by = by; e.bz = bz; e.valid = true;
    VoxelizeLod0BrickUncached(bx, by, bz, e.bits);
    return e;
}

bool SolidAtLod0(int64_t ix, int64_t iy, int64_t iz) {
    const int64_t bx = FloorDiv32(ix);
    const int64_t by = FloorDiv32(iy);
    const int64_t bz = FloorDiv32(iz);
    const BrickCacheEntry& e = BrickCacheSlot(bx, by, bz);
    const uint32_t i = static_cast<uint32_t>(LocalVoxel(ix) + 32 * (LocalVoxel(iy) + 32 * LocalVoxel(iz)));
    return (e.bits[i >> 5] & (1u << (i & 31u))) != 0;
}

} // namespace

bool SolidAt(int64_t ix, int64_t iy, int64_t iz) {
    return SolidAtLod0(ix, iy, iz);
}

void VoxelizeLod0Brick(int64_t bx, int64_t by, int64_t bz, uint32_t bits[1024]) {
    VoxelizeLod0BrickUncached(bx, by, bz, bits);
}

bool TestSolidAtMatchesChunk() {
    const double ground = SurfaceHeight(16.5, 16.5);
    const int64_t sy = static_cast<int64_t>(std::floor(ground / static_cast<double>(SC_VOXEL_DIM)));
    SuperChunkData chunk;
    BuildSuperChunk(0, sy, 0, 0, 0, chunk);
    if (chunk.canceled) return false;

    int checked = 0, mismatches = 0;
    for (int lz = 0; lz < 8; ++lz)
        for (int ly = 0; ly < 8; ++ly)
            for (int lx = 0; lx < 8; ++lx) {
                const uint32_t cell = chunk.cell[lx + ly * 8 + lz * 64];
                const int64_t bx = lx, by = sy * 8 + ly, bz = lz;
                for (int s = 0; s < 8; ++s) {
                    const int vx = (s * 7) & 31, vy = (s * 11) & 31, vz = (s * 13) & 31;
                    const int64_t ix = bx * 32 + vx, iy = by * 32 + vy, iz = bz * 32 + vz;
                    bool expect = false;
                    if (cell == CELL_SOLID) expect = true;
                    else if (cell != CELL_EMPTY) {
                        const uint32_t words = BrickDataWords(0);
                        const uint32_t* brick = chunk.words.data() + cell;
                        const uint32_t morton = [&]() {
                            auto part = [](uint32_t x) {
                                x &= 0x7;
                                x = (x | (x << 8)) & 0x00000F00Fu;
                                x = (x | (x << 4)) & 0x000C30C3u;
                                x = (x | (x << 2)) & 0x00249249u;
                                return x;
                            };
                            const uint32_t tiles = 4;
                            return ((vx >> 3) * 512u + part(vx)) |
                                   (((vy >> 3) * tiles * 512u + (part(vy) << 1))) |
                                   (((vz >> 3) * tiles * tiles * 512u + (part(vz) << 2)));
                        }();
                        expect = (brick[1 + (morton >> 5)] & (1u << (morton & 31u))) != 0;
                        (void)words;
                    }
                    const bool got = SolidAt(ix, iy, iz);
                    ++checked;
                    if (got != expect) ++mismatches;
                }
            }
    return checked > 0 && mismatches == 0;
}

} // namespace Terrain
} // namespace GPUDDA
