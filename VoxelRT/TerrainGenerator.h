#pragma once
#ifndef TERRAIN_GENERATOR_H
#define TERRAIN_GENERATOR_H

// ============================================================
// TerrainGenerator
// Procedural, infinite, fully 3D voxel terrain (CPU, thread safe).
//
// The world is a function density(x, y, z) of int64 voxel coordinates:
//   * 2D fBm height field (the base landscape)
//   * 3D overhang noise displacing the surface
//   * 3D tunnels + caverns in a shallow band below the surface
//   * a layer of floating islands high above the ground
//   * everything below the cave band (kCaveMaxDepth) under the surface is uniform bedrock
//
// A super-chunk (SC) is generated at a level of detail (LOD): every 32-unit
// brick cell holds (32 >> lod)^3 voxels, so a voxel is 2^lod world units wide
// and a coarser LOD takes 8x less memory per level.  Voxels are point samples
// at their centre; fBm octaves smaller than two voxels are dropped (the
// generator's own anti-aliasing).
//
// All math that depends on the world position uses double / int64, so the
// result stays exact arbitrarily far from the origin.
// ============================================================

#include <cstdint>
#include <functional>
#include <vector>

namespace GPUDDA {
namespace Terrain {

constexpr uint32_t BRICK_DIM      = 32;   // voxels per brick axis at LOD 0
constexpr uint32_t SC_BRICK_DIM   = 8;    // bricks per super-chunk axis
constexpr uint32_t SC_VOXEL_DIM   = BRICK_DIM * SC_BRICK_DIM;       // world units per SC axis
constexpr uint32_t BRICKS_PER_SC  = SC_BRICK_DIM * SC_BRICK_DIM * SC_BRICK_DIM;
constexpr int      MAX_LOD        = 6;    // brick dim 32 >> lod; lod 5 is 1 voxel, lod 6 is 0
// Cascades scale the whole grid by 2^cascade (cell = 32 * 2^cascade world units).
constexpr int      MAX_CASCADE_SHIFT = 20;
// World units are voxels. 1 voxel = 10 cm, so 10 voxels = 1 metre.
constexpr double   VOXEL_SIZE_METRES = 0.1;
constexpr double   VOXELS_PER_METRE  = 10.0;
constexpr double   METRES_PER_VOXEL  = VOXEL_SIZE_METRES;
// Landscape size in voxels per authoring unit (all generator lengths are multiplied by it).
constexpr double   WORLD_SCALE = VOXELS_PER_METRE;

inline constexpr double UnitsToMetres(double units) { return units * METRES_PER_VOXEL; }
inline constexpr double MetresToUnits(double metres) { return metres * VOXELS_PER_METRE; }
inline constexpr double UnitsToCentimetres(double units) { return units * (VOXEL_SIZE_METRES * 100.0); }

// Per-cell state stored in the GPU cell index array.
constexpr uint32_t CELL_EMPTY = 0xFFFFFFFFu;  // no voxels
constexpr uint32_t CELL_SOLID = 0xFFFFFFFEu;  // every voxel solid, no data stored

inline constexpr uint32_t BrickDimAtLod(int lod) { return BRICK_DIM >> lod; }
// Words of voxel data per brick (excluding the header word).
inline constexpr uint32_t BrickDataWords(int lod) {
    const uint32_t d = BrickDimAtLod(lod);
    const uint32_t bits = d * d * d;
    return bits < 32u ? 1u : bits / 32u;
}

// Brick header word: tight bounds of the occupied voxels, 5 bits per component.
inline constexpr uint32_t PackBrickBounds(uint32_t minx, uint32_t miny, uint32_t minz,
                                          uint32_t maxx, uint32_t maxy, uint32_t maxz) {
    return minx | (miny << 5) | (minz << 10) | (maxx << 15) | (maxy << 20) | (maxz << 25);
}

struct SuperChunkData {
    // Header + voxel words of every data brick, back to back.
    std::vector<uint32_t> words;
    // Indexed lbx + lby * 8 + lbz * 64: CELL_EMPTY, CELL_SOLID or a word offset into `words`.
    uint32_t cell[BRICKS_PER_SC];
    uint32_t data_bricks  = 0;
    uint32_t solid_bricks = 0;
    bool     canceled     = false;
};

// Builds super-chunk (sx, sy, sz) of cascade `cascade` at `lod`.  Coordinates are in
// super-chunks of that cascade: a super-chunk is 256 * 2^cascade world units wide and a
// voxel is 2^(lod + cascade) units.  `cancelled` is polled between bricks; when it returns
// true the build stops and out.canceled is set.  `shortcuts=false` disables the
// conservative empty/solid classification (used to prove it matches brute force).
void BuildSuperChunk(int64_t sx, int64_t sy, int64_t sz, int cascade, int lod, SuperChunkData& out,
                     const std::function<bool()>& cancelled = {}, bool shortcuts = true);

// Ground height of the base landscape at a world position (before overhangs/caves), as seen
// by voxels of the given edge length (octaves narrower than two voxels are dropped).
double SurfaceHeight(double x, double z, double voxel = 1.0);

// LOD-0 occupancy of the generated world at integer voxel (ix, iy, iz). Matches the voxels
// written by BuildSuperChunk(..., cascade=0, lod=0), including overhangs and caves.
bool SolidAt(int64_t ix, int64_t iy, int64_t iz);

// Fills 32^3 occupancy bits for one LOD-0 brick. Index = vx + 32 * (vy + 32 * vz).
void VoxelizeLod0Brick(int64_t bx, int64_t by, int64_t bz, uint32_t bits[1024]);

// True when SolidAt agrees with a freshly built LOD-0 super-chunk.
bool TestSolidAtMatchesChunk();

// Highest world y that any solid voxel (or uniform solid cell) of `cascade` can reach, whatever
// its LOD: nothing above it is ever generated, so rays above it only see sky.
double ContentMaxY(int cascade);

} // namespace Terrain
} // namespace GPUDDA

#endif // TERRAIN_GENERATOR_H
