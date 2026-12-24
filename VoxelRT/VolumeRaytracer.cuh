#pragma once
#ifndef VOLUME_RAYTRACER_CUH
#define VOLUME_RAYTRACER_CUH

#include <limits>
#include <math.h>
#include <vector_types.h>
#include <vector_functions.h>
#include <vector>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <memory>
#include <tuple>
#include <thread>
#include <mutex>
#include <algorithm>
#include "VariableRegistry.h"

//#define SAMPLE_MODE_TILED_LINEAR
#define SAMPLE_MODE_MORTON

constexpr auto FLT_EPS_DDA = 1e-6;
constexpr auto FLT_INF = std::numeric_limits<float>::infinity();
constexpr auto FLT_EPS = std::numeric_limits<float>::epsilon();

#define wrap(x, n) ((x % n) + n) % n

inline float wrapf(float value, float min, float max)
{
	const float range = max - min;
	return min + std::fmod(std::fmod(value - min, range) + range, range);
}


namespace GPUDDA {
	__device__ __host__ inline uint32_t Part1By2(uint32_t x)
	{
		x &= 0x7;                 // 3 bits
		x = (x | (x << 8)) & 0x00000F00F;
		x = (x | (x << 4)) & 0x000C30C3;
		x = (x | (x << 2)) & 0x00249249;
		return x;
	}

	__device__ __host__ inline uint32_t Morton3D_8(uint32_t x, uint32_t y, uint32_t z)
	{
		return (Part1By2(x) << 0) |
			(Part1By2(y) << 1) |
			(Part1By2(z) << 2);
	}

	__device__ __host__ inline uint32_t TiledMortonIndex3D(
		uint32_t x, uint32_t y, uint32_t z,
		uint32_t width, uint32_t height)
	{
		// --- Tile coordinates ---
		uint32_t tileX = x >> 3;  // /8
		uint32_t tileY = y >> 3;
		uint32_t tileZ = z >> 3;

		// --- Local coordinates inside tile ---
		uint32_t localX = x & 7;  // %8
		uint32_t localY = y & 7;
		uint32_t localZ = z & 7;

		// --- Morton index inside tile (0..511) ---
		uint32_t morton = Morton3D_8(localX, localY, localZ);

		// --- Number of tiles in each dimension ---
		uint32_t tilesX = width >> 3;
		uint32_t tilesY = height >> 3;

		// --- Linear tile index ---
		uint32_t tileIndex = tileX +
			tileY * tilesX +
			tileZ * tilesX * tilesY;

		// --- Final index ---
		return tileIndex * 512 + morton; // 512 = 8^3
	}
	__device__ __host__ inline void TiledMortonIndex3D_Inverse(
		uint32_t index,
		uint32_t width, uint32_t height,
		uint32_t& x, uint32_t& y, uint32_t& z)
	{
		// --- Extract tile + morton ---
		uint32_t tileIndex = index >> 9;  // /512
		uint32_t morton = index & 511; // %512

		// --- Tile grid size ---
		uint32_t tilesX = width >> 3;
		uint32_t tilesY = height >> 3;

		// --- Recover tile coords ---
		uint32_t tileX = tileIndex % tilesX;
		uint32_t tileY = (tileIndex / tilesX) % tilesY;
		uint32_t tileZ = tileIndex / (tilesX * tilesY);

		// --- Decode morton ---
		auto Compact1By2 = [](uint32_t x)
			{
				x &= 0x00249249;
				x = (x ^ (x >> 2)) & 0x000C30C3;
				x = (x ^ (x >> 4)) & 0x00000F00F;
				x = (x ^ (x >> 8)) & 0x0000000FF;
				return x;
			};

		uint32_t localX = Compact1By2(morton >> 0);
		uint32_t localY = Compact1By2(morton >> 1);
		uint32_t localZ = Compact1By2(morton >> 2);

		// --- Reconstruct global coords ---
		x = (tileX << 3) | localX;
		y = (tileY << 3) | localY;
		z = (tileZ << 3) | localZ;
	}
	__device__ __host__ inline uint32_t GetSampleIndex(
		uint32_t x, uint32_t y, uint32_t z,
		uint32_t width, uint32_t height)
	{
#ifdef SAMPLE_MODE_TILED_LINEAR
		constexpr int tileSize = 8;

		int tW = width / tileSize;
		int tH = height / tileSize;

		int xC = x / tileSize;
		int yC = y / tileSize;
		int zC = z / tileSize;

		int xCx = x % tileSize;
		int yCy = y % tileSize;
		int zCz = z % tileSize;

		int chunkIndex = xC + yC * tW + zC * tW * tH;
		constexpr int chunkSize = tileSize * tileSize * tileSize;

		int fineIndex = xCx + yCy * tileSize + zCz * tileSize * tileSize;
		int index = chunkIndex * chunkSize + fineIndex;

		return index;
#elif defined(SAMPLE_MODE_MORTON)
		return TiledMortonIndex3D(x, y, z, width, height);
#else
		return x + y * width + z * width * height;
#endif
	}
	__device__ __host__ inline void GetPositionFromSampleIndex(
		uint32_t index,
		uint32_t width, uint32_t height,
		uint32_t& x, uint32_t& y, uint32_t& z)
	{
#ifdef SAMPLE_MODE_TILED_LINEAR
		constexpr int tileSize = 8;
		constexpr int chunkSize = tileSize * tileSize * tileSize; // 512

		uint32_t tW = width / tileSize;
		uint32_t tH = height / tileSize;

		uint32_t chunkIndex = index / chunkSize;
		uint32_t fineIndex = index % chunkSize;

		uint32_t xC = chunkIndex % tW;
		uint32_t yC = (chunkIndex / tW) % tH;
		uint32_t zC = chunkIndex / (tW * tH);

		uint32_t xCx = fineIndex % tileSize;
		uint32_t yCy = (fineIndex / tileSize) % tileSize;
		uint32_t zCz = fineIndex / (tileSize * tileSize);

		x = xC * tileSize + xCx;
		y = yC * tileSize + yCy;
		z = zC * tileSize + zCz;
#elif defined(SAMPLE_MODE_MORTON)
		return TiledMortonIndex3D_Inverse(index, width, height, x, y, z);
#else
		x = index % width;
		y = (index / width) % height;
		z = index / (width * height);
#endif
	}

	template<class T>
	struct Bounds {
		T min; // minimum bounds
		T max; // maximum bounds
	};

	template <typename T>
	class RayTraceResults {
	public:
		std::shared_ptr<bool[]> valid{};  // Indicates if the ray hit a voxel
		std::shared_ptr<T[]> hitPoint{};  // Hit point in world space
		std::shared_ptr<T[]> normal{};    // Normal at the hit point
		std::shared_ptr<float[]> distance{};  // Distance from ray origin to hit point
		std::shared_ptr<int[]> voxelIndex{};  // Index of the voxel that was hit
		std::shared_ptr<int[]> steps{};       // Number of steps taken to find the hit point

		// Constructor
		RayTraceResults(size_t count) {
			if (count == 0) {
				return; // No need to allocate if count is zero
			}
			valid = std::shared_ptr<bool[]>(new bool[count]());
			hitPoint = std::shared_ptr<T[]>(new T[count]());
			normal = std::shared_ptr<T[]>(new T[count]());
			distance = std::shared_ptr<float[]>(new float[count]());
			voxelIndex = std::shared_ptr<int[]>(new int[count]());
			steps = std::shared_ptr<int[]>(new int[count]());
		}

	};

	struct BitRef {
		uint32_t* byte = nullptr;
		size_t index = 0;
		__device__ __host__ operator bool() const;
		__device__ __host__ BitRef& operator=(bool value);
	};
	struct BitArray {
	private:
		size_t size = 0;
		uint32_t* data = nullptr;
	public:
		__host__ BitArray();
		__host__ BitArray(const BitArray& other, bool isGPU);
		__host__ BitArray(size_t num_bits, bool isGPU);
		// Device-side: construct a non-owning view into an already-allocated raw pointer
		__device__ BitArray(uint32_t* rawPtr, size_t num_bits) : size(num_bits), data(rawPtr) {}
		// Host-side: non-owning view wrapping an existing GPU pointer (used by streaming)
		__host__ BitArray(uint32_t* rawPtr, size_t num_bits, bool /*non_owning*/) : size(num_bits), data(rawPtr) {}
		__device__ __host__ bool operator[](size_t index) const;
		__device__ __host__ BitRef operator[](size_t index);
		__device__ __host__ uint32_t* Raw();
		__device__ __host__ size_t BitSize() const;
		__device__ __host__ size_t ByteSize() const;
	};

	std::ostream& operator<<(std::ostream& os, const BitArray& bits);

	template<size_t D>
	struct VoxelBuffer {
		BitArray grid{};
		uint16_t dimensions[D]{};
	};
	typedef VoxelBuffer<3> VoxelBuffer3D;
	typedef Bounds<float3> Bounds3Df;

	struct BrickBounds {
		uint8_t min_x, min_y, min_z;
		uint8_t max_x, max_y, max_z;
	};

	// -----------------------------------------------------------------------
	// Cell storage (see ChunkStreamingManager): a low-res cell is one brick of
	// 32 * 2^cascade world units; its state is in indices[]:
	//   BRICK_EMPTY (UINT32_MAX)   no voxels
	//   BRICK_SOLID (UINT32_MAX-1) every voxel solid, nothing stored
	//   otherwise                  word offset into the shared pool:
	//        pool[o]       header: tight voxel bounds, 5 bits per component
	//        pool[o+1...]  packed voxel bits (tiled Morton order)
	// The voxel resolution of a brick depends on its super-chunk's LOD:
	// brick_dim >> sc_lod[cell / 512] voxels per axis.  Cells are stored in tiled
	// Morton order, so one super-chunk (8^3 cells) is one contiguous 512 tile.
	// -----------------------------------------------------------------------
	constexpr uint32_t BRICK_EMPTY = 0xFFFFFFFFu;
	constexpr uint32_t BRICK_SOLID = 0xFFFFFFFEu;
	constexpr uint32_t CELLS_PER_SC_TILE = 512;
	// sc_dist[sc] = distance (low 7 bits) | SC_NOT_RESIDENT when the super-chunk has no data yet:
	// the tracer then looks for the position in the next coarser cascades instead of seeing air.
	constexpr uint8_t  SC_NOT_RESIDENT = 0x80;

	// Number of nested cascades (each one doubles the scale of the previous one).
	constexpr uint32_t MAX_CASCADES = 10;

	// One cascade as seen by the tracer.  The camera sits at `origin` (grid units, 1 cell =
	// brick_dim units) inside the cascade's resident window; `cell_offset` maps a window
	// cell to its slot in the toroidal arrays and is already reduced modulo the grid size.
	// (Plain data on purpose: the table lives in a __device__ variable.)
	struct CascadeView {
		const uint32_t* occupancy;  // per-cell occupancy bits
		const uint32_t* indices;    // per-cell state / word offset
		const uint8_t*  dist;       // empty-space distance field (per cell, rebuilt off-thread)
		const uint8_t*  sc_dist;    // per super-chunk distance (in super-chunks) to the nearest non-empty one, | SC_NOT_RESIDENT
		const uint8_t*  sc_lod;     // per super-chunk LOD
		int3   cell_offset;
		float3 origin;
		float  scale;               // world units per grid unit (2^cascade)
		float  y_max_rel;           // highest world y with content in this cascade, relative to the camera
		// Absolute world position of grid unit (0,0,0), in grid units (exact integers): grid point g is
		// world (grid_base + g) * scale.  Gives voxels a stable integer identity as the window slides.
		long long grid_base[3];
		// Column tops for the tracer's 2.5D skip: per physical super-chunk column (WORLD_SC_X x WORLD_SC_Z,
		// x fastest) the world cell row just above the highest content a ray can meet there (occupied
		// cells, or for super-chunks without data whatever the coarser cascades hold), INT_MIN if none.
		const int* col_top;
		int cell_base_y;            // world cell row of window cell row 0
	};

	struct CascadeTable {
		const uint32_t* pool;       // brick pool shared by all cascades
		int3  dims;                 // grid size in cells (identical for all cascades)
		uint32_t brick_dim;         // voxels per brick axis at LOD 0
		int   count;
		CascadeView view[MAX_CASCADES];
	};

	// Number of LOD levels a super-chunk can be generated at (brick dim 32 >> lod).
	constexpr uint32_t LOD_COUNT = 7;
	constexpr size_t MAX_STEPS = 2048;

	template<typename T, size_t N>
	struct DDARayParams {
		VoxelBuffer<N> VoxelBuffer;
		T start;
		T direction;
		Bounds<T>* bounds;
		int max_steps;
		Bounds<T>* per_voxel_bounds;
		int per_voxel_bounds_scale;
		bool takeInitialStep;

		__device__ __host__ static DDARayParams Default(
			const GPUDDA::VoxelBuffer<N>& buffer,
			const T& start,
			const T& direction) {

			DDARayParams Params;
			Params.VoxelBuffer = buffer;
			Params.start = start;
			Params.direction = direction;
			Params.bounds = nullptr;
			Params.max_steps = MAX_STEPS;
			Params.per_voxel_bounds = nullptr;
			Params.per_voxel_bounds_scale = 0;
			Params.takeInitialStep = false;
			return Params;
		}
	};

	template<typename T>
	struct DDARayResults {
		bool hit;
		bool isOutOfBounds;
		T HitCell;
		T HitIntersectedPoint;
		T NextCell;
		T HitNormal;
		int stepsTaken;
	};

	__device__ bool RayIntersectsAABB(
		const float3& start,
		const float3& direction,
		const float3& bmin,
		const float3& bmax, float3* out_intersect, float3* out_normal);

	__device__ void DDARayTraversal(
		const DDARayParams<float3, 3>& Params,
		DDARayResults<float3>& Results
	);

	[[deprecated("Use RaytraceWorld instead")]]
	__device__ bool Raytrace(int maxSteps, float3 origin, float3 ray, VoxelBuffer3D chunks, VoxelBuffer3D* chunksData, Bounds3Df* chunkBoundingBoxes, int factor,
		int& out_steps, float3& out_normal, float3& out_hit);

	// Camera-relative trace through all cascades (finest first); positions are in world units.
	// Where a cascade has no data yet (streaming), coarser cascades are used instead of air;
	// out_cascade is the cascade that was actually hit.  solidHandOverIsHit (camera rays): a ray handed to
	// the next cascade inside its solid ground hits the LOD step there instead of passing through.
	__device__ bool RaytraceWorld(const CascadeTable& table, int startCascade, float3 originRel, float3 dir,
		int maxStepsPerCascade, int& out_steps, float3& out_normal, float3& out_posRel,
		int* out_lod = nullptr, int* out_cascade = nullptr, bool solidHandOverIsHit = false);

	// Whether the voxel containing `u` (cascade grid units, 1 unit = LOD0 voxel of that cascade) is solid.
	// Anything outside the resident window or in a super-chunk without data counts as empty.
	__device__ bool VoxelSolidAt(const CascadeTable& table, int cascade, float3 u);

	// Per-voxel surface data of a hit; every point on any face of the voxel yields the same values.
	// VoxelCentre: the voxel centre relative to the camera (world units) and in the cascade's grid
	// units, and its edge length (world units).  `faceNormal` is the outward geometric face normal of
	// the hit; `lod` the hit's chunk LOD.
	__device__ void VoxelCentre(const CascadeTable& table, int cascade, int lod, float3 hitRel,
		float3 faceNormal, float3& centerRel, float3& gridCentre, float& voxelSize);

	// Smoothed occupancy gradient around a voxel (5x5x5 neighbourhood, point-symmetric pairs).
	// A sample that falls in another chunk LOD, or outside this cascade's window, reads that
	// neighbour's real voxels (the next coarser cascade when the point is outside the window).
	// Nothing is invented: a flat-ground stand-in pulls every seam toward +Y and shows up as a
	// band of wrong light.  On a face that touches a coarser LOD the gradient is taken at that
	// coarser spacing, so both sides of the boundary share one slope.
	// Low bits: 0 degenerate (caller uses the hit face), 1 final and cacheable, 2 valid for this
	// frame but not cacheable (a chunk in the neighbourhood was not resident yet, or a sample
	// had no data in any cascade).  Bit 4: the voxel sits on a LOD or cascade boundary.
	// Bits 8..11: how many voxel-size doublings the coarser neighbour is (0 if none).
	__device__ int VoxelNormal(const CascadeTable& table, int cascade, int lod, float3 gridCentre, float3& normal, int* work = nullptr);

	// Host check of the occupancy-gradient weights.  Returns false if a ramp is flattened the way
	// the old border guess flattened it.
	bool TestOccupancyNormal();

	// Opt-in trace counters (Graphics::SetTraceStats).  Counts only: while enabled the atomics slow the
	// kernel down, so frame times of a stats run are not representative.
	enum TraceStat {
		STAT_PRIMARY_RAYS, STAT_PRIMARY_STEPS,          // camera rays and all their steps (incl. fallback)
		STAT_OUTER_STEPS, STAT_INNER_STEPS,             // cell steps / voxel steps inside bricks (all rays)
		STAT_DF_SKIPPED,                                // cells skipped by the distance fields (all rays)
		STAT_COLUMN_SKIPS,                              // 2.5D column-top skips (all rays)
		STAT_FALLBACK_TRACES, STAT_FALLBACK_STEPS,      // segments traced through a coarser cascade
		STAT_SHADOW_RAYS, STAT_SHADOW_STEPS,
		STAT_CACHE_MISSES,                              // voxels whose normal + shadow were computed
		STAT_COUNT
	};
	constexpr int TRACE_STAT_STRIPES = 64;
	extern __device__ unsigned long long g_traceStats[TRACE_STAT_STRIPES * STAT_COUNT];
	extern __device__ int g_traceStatsOn;
	__device__ __forceinline__ void TraceStatAdd(int stat, long long v)
	{
		if (!g_traceStatsOn || v == 0) return;
		const int stripe = (int)((blockIdx.x * 7u + blockIdx.y * 13u + threadIdx.y) % TRACE_STAT_STRIPES);
		atomicAdd(&g_traceStats[stripe * STAT_COUNT + stat], (unsigned long long)v);
	}

	class VoxelRaytracer3D {
	private:
		VoxelRaytracer3D(const VoxelRaytracer3D&) = delete;
		VoxelRaytracer3D& operator=(const VoxelRaytracer3D&) = delete;
		VoxelRaytracer3D(VoxelRaytracer3D&&) = delete;
		VoxelRaytracer3D& operator=(VoxelRaytracer3D&&) = delete;
		VoxelRaytracer3D() = default;

	protected:
		// CPU resources
		RayTraceResults<float3> resultsCPU = RayTraceResults<float3>(0);

		// GPU resources
		float3* d_results = nullptr;
		float3* d_results_normal = nullptr;
		int* d_results_steps = nullptr;
		float3* d_origins = nullptr;
		float3* d_rays = nullptr;
		int factor = 1;

		// GPU resources
		GPUDDA::VoxelBuffer3D* gpu_VoxelBuffer = nullptr;
		GPUDDA::VoxelBuffer3D* gpu_VoxelBufferDatas = nullptr;
		Bounds3Df* gpu_VoxelBufferDataBounds = nullptr;
		uint32_t* gpu_VoxelBufferGridData = nullptr;
		std::vector<uint32_t*> gpu_VoxelBufferDataGridPointers{};
		float3 dimensions{};
	public:
		VoxelRaytracer3D(size_t count) {
			resultsCPU = RayTraceResults<float3>(count);

			d_results = nullptr;
			cudaMalloc((void**)&d_results, sizeof(float3) * count);
			d_results_normal = nullptr;
			cudaMalloc((void**)&d_results_normal, sizeof(float3) * count);
			d_results_steps = nullptr;
			cudaMalloc((void**)&d_results_steps, sizeof(int) * count);
			d_origins = nullptr;
			d_rays = nullptr;
			cudaMalloc((void**)&d_origins, sizeof(float3) * count);
			cudaMalloc((void**)&d_rays, sizeof(float3) * count);
		}
		~VoxelRaytracer3D() {
			Free();
		}

		GPUDDA::VoxelBuffer3D* GetVoxelBuffer() {
			return gpu_VoxelBuffer;
		}
		GPUDDA::VoxelBuffer3D* GetVoxelBufferDatas() {
			return gpu_VoxelBufferDatas;
		}
		Bounds3Df* GetVoxelBufferDataBounds() {
			return gpu_VoxelBufferDataBounds;
		}

		int GetFactor() const {
			return factor;
		}
		void SetFactor(int f) {
			factor = f;
		}
		void Free() {
			if (gpu_VoxelBufferGridData != nullptr) {
				cudaFree(gpu_VoxelBufferGridData);
				gpu_VoxelBufferGridData = nullptr;
			}
			if (gpu_VoxelBuffer != nullptr) {
				cudaFree(gpu_VoxelBuffer);
				gpu_VoxelBuffer = nullptr;
			}

			for (auto* ptr : gpu_VoxelBufferDataGridPointers) {
				if (ptr != nullptr) {
					cudaFree(ptr);
				}
			}
			gpu_VoxelBufferDataGridPointers.clear();

			if (gpu_VoxelBufferDatas != nullptr) {
				cudaFree(gpu_VoxelBufferDatas);
				gpu_VoxelBufferDatas = nullptr;
			}
			if (gpu_VoxelBufferDataBounds != nullptr) {
				cudaFree(gpu_VoxelBufferDataBounds);
				gpu_VoxelBufferDataBounds = nullptr;
			}

			if (d_results != nullptr) {
				cudaFree(d_results);
				d_results = nullptr;
			}
			if (d_results_normal != nullptr) {
				cudaFree(d_results_normal);
				d_results_normal = nullptr;
			}
			if (d_results_steps != nullptr) {
				cudaFree(d_results_steps);
				d_results_steps = nullptr;
			}
			if (d_origins != nullptr) {
				cudaFree(d_origins);
				d_origins = nullptr;
			}
			if (d_rays != nullptr) {
				cudaFree(d_rays);
				d_rays = nullptr;
			}

			resultsCPU = RayTraceResults<float3>(0); // Reset CPU results
		}
		void UploadVoxelBuffer(const GPUDDA::VoxelBuffer3D& buff);
		void UploadVoxelBufferDatas(GPUDDA::VoxelBuffer3D* buff, size_t count);
		void UploadVoxelBufferDataBounds(Bounds3Df* bounds, size_t count);
		RayTraceResults<float3> Raytrace(std::vector<float3> origin, std::vector<float3> ray);
	};

	static std::tuple<VoxelBuffer3D, VoxelBuffer3D*, Bounds3Df*> GenerateLowresVoxelBuffer(const VoxelBuffer3D& originalData, int factor = 4) {

		struct ThreadParams {
			size_t threadId = 0;
			size_t maxCount = 0;
			size_t countPerThread = 0;

			size_t rows = 0;
			size_t cols = 0;
			size_t slices = 0;
			size_t factor = 0;

			VoxelBuffer3D* low_res_grid_data = nullptr;
			Bounds3Df* low_res_per_chunk_bounds = nullptr;
			const VoxelBuffer3D* high_res_buffer = nullptr;
			bool* low_res_grid_contains_voxels = nullptr;
		};

		auto HandleThread = [](ThreadParams params) {
			static std::mutex mutex;
			auto low_res_grid_data = params.low_res_grid_data;
			auto low_res_per_chunk_bounds = params.low_res_per_chunk_bounds;
			auto high_res_buffer = params.high_res_buffer;
			size_t factor = params.factor;
			size_t low_res_rows = params.rows;
			size_t low_res_cols = params.cols;
			size_t low_res_slices = params.slices;

			size_t index = params.threadId * params.countPerThread;
			for (size_t i = 0; i < params.countPerThread; i++) {
				size_t tI = index + i;
				uint32_t x{};// = tI % params.cols;
				uint32_t y{};// = (tI / params.cols) % params.rows;
				uint32_t z{};// = tI / (params.cols * params.rows);
				if (tI >= params.maxCount) {
					break;
				}

				GetPositionFromSampleIndex(tI, params.cols, params.rows, x, y, z);
				auto idx = GetSampleIndex(x, y, z, low_res_cols, low_res_rows);

				bool any = false;
				auto temp = &low_res_grid_data[idx];
				temp->grid = BitArray(factor * factor * factor, false);
				temp->dimensions[2] = factor;
				temp->dimensions[1] = factor;
				temp->dimensions[0] = factor;

				int min_x = std::numeric_limits<int>::max();
				int min_y = std::numeric_limits<int>::max();
				int min_z = std::numeric_limits<int>::max();
				int max_x = std::numeric_limits<int>::min();
				int max_y = std::numeric_limits<int>::min();
				int max_z = std::numeric_limits<int>::min();

				for (int dz = 0; dz < factor; ++dz) {
					for (int dy = 0; dy < factor; ++dy) {
						for (int dx = 0; dx < factor; ++dx) {
							// Copy the data from the high-res buffer to the low-res buffer
							auto lowIdx = GetSampleIndex(dx, dy, dz, factor, factor);
							auto highIdx = GetSampleIndex(dx + factor * x, dy + factor * y, dz + factor * z, high_res_buffer->dimensions[0], high_res_buffer->dimensions[1]);
							temp->grid[lowIdx] = high_res_buffer->grid[highIdx];
							if (high_res_buffer->grid[highIdx] != 0) {
								any = true;
								min_x = std::min(min_x, dx);
								min_y = std::min(min_y, dy);
								min_z = std::min(min_z, dz);
								max_x = std::max(max_x, dx);
								max_y = std::max(max_y, dy);
								max_z = std::max(max_z, dz);
							}
						}
					}
				}

				if (any == false) {
					min_x = 0;
					min_y = 0;
					min_z = 0;
					max_x = -1;
					max_y = -1;
					max_z = -1;
					temp->dimensions[0] = 0;
					temp->dimensions[1] = 0;
					temp->dimensions[2] = 0;
					delete[] temp->grid.Raw();
				}
				low_res_per_chunk_bounds[idx].max = make_float3(max_x, max_y, max_z);
				low_res_per_chunk_bounds[idx].min = make_float3(min_x, min_y, min_z);
				params.low_res_grid_contains_voxels[idx] = any ? 1 : 0;
			}
		};

		size_t low_res_cols = originalData.dimensions[0] / (size_t)factor;
		size_t low_res_rows = originalData.dimensions[1] / (size_t)factor;
		size_t low_res_slices = originalData.dimensions[2] / (size_t)factor;
		VoxelBuffer3D* low_res_grid_data = new VoxelBuffer3D[low_res_rows * low_res_cols * low_res_slices] {};
		Bounds3Df* low_res_per_chunk_bounds = new Bounds3Df[low_res_rows * low_res_cols * low_res_slices] {};

		size_t max_count = low_res_cols * low_res_rows * low_res_slices;
		size_t threads_count = std::thread::hardware_concurrency();
		if (threads_count == 0)
			threads_count = 1;
		size_t count_per_thread = (max_count + threads_count - 1) / threads_count;
		std::vector<std::thread> threads;
		bool* temp = new bool[max_count] {};
		for (int i = 0; i < threads_count; i++) {

			ThreadParams params{};
			params.threadId = i;
			params.maxCount = max_count;
			params.countPerThread = count_per_thread;
			params.rows = low_res_rows;
			params.cols = low_res_cols;
			params.slices = low_res_slices;
			params.factor = factor;
			params.low_res_grid_data = low_res_grid_data;
			params.low_res_per_chunk_bounds = low_res_per_chunk_bounds;
			params.low_res_grid_contains_voxels = temp;
			params.high_res_buffer = &originalData;
			threads.push_back(std::thread(HandleThread, params));
		}

		for (auto& thread : threads) {
			thread.join();
		}

		BitArray low_res_grid = BitArray(low_res_rows * low_res_cols * low_res_slices, false);
		for (size_t i = 0; i < max_count; i++) {
			low_res_grid[i] = temp[i];
		}
		delete[] temp;

		VoxelBuffer3D low_res_buffer;
		low_res_buffer.grid = low_res_grid;
		low_res_buffer.dimensions[2] = low_res_slices;
		low_res_buffer.dimensions[1] = low_res_rows;
		low_res_buffer.dimensions[0] = low_res_cols;
		return std::make_tuple(low_res_buffer, low_res_grid_data, low_res_per_chunk_bounds);
	}

}; // namespace GPUDDA

#endif