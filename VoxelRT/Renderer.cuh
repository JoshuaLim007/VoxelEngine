#ifndef __GPUDDA_RAYTRACER_CUH__
#define __GPUDDA_RAYTRACER_CUH__

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <vector>
#include <chrono>
#include <iostream>
#include "helper_math.h"
#include "VolumeRaytracer.cuh"
#include "VariableRegistry.h"

//#define DEBUG_VIEW
//#define ORTHO

#define CUDA_SAFE_CALL(x) { \
	cudaError_t err = x; \
	if (err != cudaSuccess) { \
		std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl; \
		std::cerr << "Error in file: " << __FILE__ << std::endl; \
		std::cerr << "Error in line: " << __LINE__ << std::endl; \
		exit(EXIT_FAILURE); \
	} \
}
namespace GPUDDA
{
	namespace Graphics
	{
		struct BGRA16u {
			uint16_t b, g, r, a;
			__device__ __host__ float3 to_float3() const {
				return float3{
					(float)r * (HDR_MAX / 65535.0f),
					(float)g * (HDR_MAX / 65535.0f),
					(float)b * (HDR_MAX / 65535.0f)
				};
			}
			static constexpr int CHANNEL_COUNT = 4;
			static constexpr int HDR_BITS = 8;
			static constexpr float HDR_MAX = 1 << HDR_BITS;
			static constexpr int SDR_LEVELS = (1 << (sizeof(uint16_t) * 8)) / HDR_MAX;

			__device__ __host__ static float to_float(uint16_t v) {
				return (float)v * (HDR_MAX / 65535.0f);
			}
			__device__ __host__ static uint16_t from_float(float v) {
				v = fminf(fmaxf(v, 0.0f), HDR_MAX);
				return (uint16_t)roundf(v * (65535.0f / HDR_MAX));
			}
		};

		struct Environment {
			float3 LightDirection;
			float3 LightColor;
			float3 AmbientColor;
		};

		__host__ __device__ void GetDirections(float3 eularAngles, float3* forwad, float3* up, float3* right);

		void SetEnvironment(const Environment& env);

		void SetFOV(float fov);

		void SetOrthoWindowSize(float2 windowSize);

		// 0 = shaded terrain, 1 = tint every voxel by its total LOD (cascade + chunk LOD),
		// 2 = heatmap of primary-ray steps, 3 = heatmap of shading work (shadow steps + neighbourhood
		// samples of shading-cache misses), 4 = per-voxel normals.
		void SetDebugView(int mode);
		constexpr int DEBUG_VIEW_COUNT = 5;

		// Trace counters (TraceStat in VolumeRaytracer.cuh); enabling them slows rendering down.
		void SetTraceStats(bool enabled);
		void ResetTraceStats();
		void ReadTraceStats(unsigned long long out[STAT_COUNT]);

		void RenderScreen(
			VoxelRaytracer3D* rt,
			uint32_t screen_width,
			uint32_t screen_height,
			void* d_screen_texture,
			float3 origin,
			float3 camera_fwd,
			float3 camera_up,
			float3 camera_right);

		// Streamed world: camera-relative rays through the nested cascades described by
		// `table` (built by ChunkStreamingManager for the same camera position).
		// camera_world is only used for the per-voxel colouring (absolute voxel cell, height).
		void RenderScreenCascades(
			const CascadeTable& table,
			uint32_t screen_width,
			uint32_t screen_height,
			void* d_screen_texture,
			double3 camera_world,
			float3 camera_fwd,
			float3 camera_up,
			float3 camera_right,
			cudaStream_t stream = 0);
	}
}
#endif