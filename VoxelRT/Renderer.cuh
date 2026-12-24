#ifndef __GPUDDA_RAYTRACER_CUH__
#define __GPUDDA_RAYTRACER_CUH__

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cstdint>
#include <cstring>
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
		// Intermediate frame pixels are IEEE 754 binary16, stored in the same 8-byte BGRA layout.
		// The present and readback paths convert this linear HDR image to RGBA8 at the end.
		struct BGRA16u {
			uint16_t b, g, r, a;
			__device__ __host__ float3 to_float3() const {
				return float3{ to_float(r), to_float(g), to_float(b) };
			}
			static constexpr int CHANNEL_COUNT = 4;

			__device__ __host__ static float to_float(uint16_t h) {
				const uint32_t sign = (uint32_t)(h >> 15) << 31;
				const uint32_t exp = (h >> 10) & 31u;
				const uint32_t mant = h & 1023u;
				uint32_t bits;
				if (exp == 0) {
					if (mant == 0) bits = sign;
					else {
						uint32_t m = mant;
						uint32_t e = 127 - 15 + 1;
						while ((m & 1024u) == 0) { m <<= 1; --e; }
						bits = sign | (e << 23) | ((m & 1023u) << 13);
					}
				} else if (exp == 31) {
					bits = sign | 0x7f800000u | (mant << 13);
				} else {
					bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
				}
				float out;
				memcpy(&out, &bits, sizeof(out));
				return out;
			}
			__device__ __host__ static uint16_t from_float(float v) {
				uint32_t bits;
				memcpy(&bits, &v, sizeof(bits));
				const uint32_t sign = (bits >> 16) & 0x8000u;
				int32_t exp = (int32_t)((bits >> 23) & 255u) - 127 + 15;
				uint32_t mant = bits & 0x7fffffu;
				if (((bits >> 23) & 255u) == 255u)
					return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
				if (exp <= 0) {
					if (exp < -10) return (uint16_t)sign;
					mant |= 0x800000u;
					const uint32_t shift = (uint32_t)(14 - exp);
					uint32_t halfMant = mant >> shift;
					if ((mant >> (shift - 1)) & 1u) ++halfMant;
					return (uint16_t)(sign | halfMant);
				}
				if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
				uint16_t half = (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
				if (mant & 0x1000u) ++half;
				return half;
			}
		};

		struct Environment {
			float3 LightDirection;
			float3 LightColor;
			float3 AmbientColor;
			float3 SunDirection;
			float3 MoonDirection;
			float NightAmount;
			float TimeHours;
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