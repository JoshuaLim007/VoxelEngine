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
		struct BGRA8888 {
			uint8_t b, g, r, a;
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

		void EnableFloatingOrigin(bool enable, float3 minFloatingOriginBounds, float3 maxFloatingOriginBounds);

		void RenderScreen(
			VoxelRaytracer3D* rt,
			uint32_t screen_width,
			uint32_t screen_height,
			void* d_screen_texture,
			float3 origin,
			float3 camera_fwd,
			float3 camera_up,
			float3 camera_right);

		// Optimised path: uses BrickPool + distance-field skipping
		// origin_* is the absolute camera position. Floating-origin wrapping is applied
		// in double precision so the value passed into the kernel stays small.
		void RenderScreenFast(
			VoxelRaytracer3D* rt,
			uint32_t screen_width,
			uint32_t screen_height,
			void* d_screen_texture,
			double origin_x,
			double origin_y,
			double origin_z,
			float3 camera_fwd,
			float3 camera_up,
			float3 camera_right);
	}
}
#endif