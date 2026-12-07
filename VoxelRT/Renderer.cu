#include "Renderer.cuh"
#include "cuda_noise.cuh"
#include "helper_math.h"
#include <cmath>

using namespace GPUDDA;
//#define DEBUG_VIEW
constexpr bool ENABLE_CHECKERBOARD_RENDER = true;

struct RenderParams
{
	uint2 Resolution;
	uint32_t FrameNumber;
	float Fov;
	float2 OrthoSize;
	__device__ __host__ RenderParams(uint2 r, uint32_t n, float fov, float2 size)
	{
		Resolution = r;
		FrameNumber = n;
		Fov = fov;
		OrthoSize = size;
	}
	__device__ __host__ RenderParams()
	{
	}
};

RenderParams hFrameInfo = RenderParams(make_uint2(0, 0), 0, 90, make_float2(10, 10));

DEVICE_VARIABLE(RenderParams, dFrameInfo)
DEVICE_VARIABLE(GPUDDA::Graphics::Environment, g_env)

bool floatingOriginEnabled = false;
float3 minFloatingOriginBounds = make_float3(0, 0, 0);
float3 maxFloatingOriginBounds = make_float3(0, 0, 0);

// Wrapped coordinate is in [min, max). Offset is an integer multiple of the period
// and is computed with the same floor the streaming manager uses, so the two
// cannot disagree at a chunk boundary the way fmod and floor can.
void splitFloatingOrigin(double value, double minBound, double maxBound, double& wrapped, long long& voxelOffset) {
	const double period = maxBound - minBound;
	if (!(period > 0.0)) {
		wrapped = value;
		voxelOffset = 0;
		return;
	}
	const double tiles = std::floor((value - minBound) / period);
	const double offset = tiles * period;
	wrapped = value - offset;
	if (wrapped < minBound || wrapped >= maxBound)
		wrapped = minBound;
	voxelOffset = static_cast<long long>(std::llround(offset));
}

void Graphics::EnableFloatingOrigin(bool enable, float3  _minFloatingOriginBounds, float3 _maxFloatingOriginBounds) {
	floatingOriginEnabled = enable;
	minFloatingOriginBounds = _minFloatingOriginBounds;
	maxFloatingOriginBounds = _maxFloatingOriginBounds;
}

__host__ __device__ void Graphics::GetDirections(float3 eularAngles, float3* forwad, float3* up, float3* right)
{
	float3 fwd = make_float3(0, 0, 0);
	float3 upVec = make_float3(0, 0, 0);
	float3 rgt = make_float3(0, 0, 0);
	fwd.x = cos(eularAngles.x) * sin(eularAngles.y);
	fwd.y = -sin(eularAngles.x);
	fwd.z = cos(eularAngles.x) * cos(eularAngles.y);
	rgt.x = cos(eularAngles.y);
	rgt.y = 0;
	rgt.z = -sin(eularAngles.y);
	upVec = cross(fwd, rgt);
	*forwad = fwd * -1;
	*up = upVec * -1;
	*right = rgt;
}

__device__ float3 getRayDirection(float3 fwd, float3 up, float3 right, uint2 screen_dim, float3 uv, float FOV)
{
	float aspectRatio = (float)screen_dim.x / (float)screen_dim.y;
	uv.x = uv.x * 2 - 1;
	uv.y = uv.y * 2 - 1;
	uv.z = 1;
	float fov = FOV * 3.1415 / 180.0;
	float scale_x = tanf(fov / 2.0f) * aspectRatio;
	float scale_y = tanf(fov / 2.0f);
	float3 ray_dir{};
	ray_dir.x = fwd.x + uv.x * scale_x * right.x + uv.y * scale_y * up.x;
	ray_dir.y = fwd.y + uv.x * scale_x * right.y + uv.y * scale_y * up.y;
	ray_dir.z = fwd.z + uv.x * scale_x * right.z + uv.y * scale_y * up.z;
	ray_dir = normalize(ray_dir);
	return ray_dir;
}

__device__ void getRayDirectionOrtho(float3 fwd, float3 up, float3 right, float2 uv, float2 screen_size, float3 origin,
	float3& out_rayDir, float3& out_rayOrigin)
{

	float ratio = static_cast<float>(dFrameInfo.Resolution.x) / dFrameInfo.Resolution.y;
	out_rayDir = fwd;
	out_rayOrigin = origin;
	out_rayOrigin += right * (uv.x * 2 - 1) * screen_size.x * ratio;
	out_rayOrigin += up * (uv.y * 2 - 1) * screen_size.y;
}

__device__ void setPixelColor(void* screen_texture, uint32_t screen_width, uint32_t screen_height, int x, int y,
	float3 color)
{
	GPUDDA::Graphics::BGRA8888* pixels = (GPUDDA::Graphics::BGRA8888*)screen_texture;
	if (x >= screen_width || y >= screen_height) return;

	GPUDDA::Graphics::BGRA8888* pixel = &pixels[y * screen_width + x];
	color.x = fminf(fmaxf(color.x, 0), 1);
	color.y = fminf(fmaxf(color.y, 0), 1);
	color.z = fminf(fmaxf(color.z, 0), 1);

	pixel->r = color.x * 255;
	pixel->g = color.y * 255;
	pixel->b = color.z * 255;
	pixel->a = 255;
}

__device__ float3 calculateColor(float3 camPos, float3 normal, float3 position, VoxelBuffer3D* chunks,
	VoxelBuffer3D* chunksData, Bounds3Df* chunkBoundingBoxes, int factor,
	int& out_steps)
{
	out_steps = 0;

	// Shadow rays travel toward the light. Bias along the outward normal so the
	// trace does not immediately re-hit the voxel we just shaded.
	float3 shadowRay = normalize(g_env.LightDirection);
	const float ndotl = fmaxf(dot(normal, g_env.LightDirection), 0.0f);
	bool inShadow = false;
	if (ndotl > 0.0f && chunks != nullptr && chunksData != nullptr && chunkBoundingBoxes != nullptr)
	{
		float3 shadowPos = position + normal * 0.02f;
		float3 shadowNormal;
		int steps = 0;
		inShadow = Raytrace(MAX_STEPS, shadowPos, shadowRay, chunks[0], chunksData, chunkBoundingBoxes, factor, steps, shadowNormal, shadowPos);
		out_steps += steps;
	}
	float lDot = ndotl * (inShadow ? 0.0f : 1.0f);
	float3 diffuse = lDot * g_env.LightColor;
	float3 ambient = g_env.AmbientColor * lerp(0.25, 1.0, dot(normal, make_float3(0, 1, 0)) * 0.5 + 0.5);
	float3 color = diffuse + ambient;

	// specular
	if (!inShadow)
	{
		float3 viewDir = normalize(camPos - position);          // surface → camera
		float3 reflectDir = reflect(-g_env.LightDirection, normal); // incident = light→surface
		float spec = powf(fmaxf(dot(viewDir, reflectDir), 0), 32) * 8;
		color.x += spec * g_env.LightColor.x;
		color.y += spec * g_env.LightColor.y;
		color.z += spec * g_env.LightColor.z;
	}

	// Ambient Occlusion
	if (lDot == 0)
	{
		constexpr int samples = 0;
		int x = blockIdx.x * blockDim.x + threadIdx.x;
		int y = blockIdx.y * blockDim.y + threadIdx.y;
		int seed = y * dFrameInfo.Resolution.x + x;
		float occlusion = 0.0f;
		for (int i = 0; i < samples; i++)
		{
			int si = seed + i * 1000 + (dFrameInfo.FrameNumber + 1) * 1000;
			float3 sampleDir = make_float3(cudaNoise::randomFloat(si) * 2 - 1, cudaNoise::randomFloat(si * 10) * 2 - 1,
				cudaNoise::randomFloat(si * 100) * 2 - 1);
			sampleDir = normalize(sampleDir);
			if (dot(sampleDir, normal) < 0)
			{
				sampleDir = reflect(sampleDir, normal);
			}

			float3 samplePos = position + normal * 0.01f;
			float3 sampleNormal;
			int steps = 0;
			bool hit = Raytrace(8, samplePos, sampleDir, chunks[0], chunksData, chunkBoundingBoxes, factor, steps,
				sampleNormal, samplePos);
			if (hit)
			{
				float dist = length(samplePos - position);
				float sampleOcclusion = 1.0f - fminf(1.0f / (dist * 10.0f), 1.0f);
				occlusion += sampleOcclusion;
			}
			else
			{
				occlusion += 1.0f;
			}
		}

		if (samples > 0)
		{
			occlusion /= samples;
		}
		else
		{
			occlusion = 1.0f;
		}

		color *= occlusion;
	}

	return color;
}

__device__ int checkerboardRow(int x, int threadY)
{
	if (!ENABLE_CHECKERBOARD_RENDER)
		return threadY;
	// XOR flips which field is drawn this frame without shifting the whole
	// image down a row (that dropped row 0 and wrote past the last row).
	return threadY * 2 + ((x ^ static_cast<int>(dFrameInfo.FrameNumber)) & 1);
}

__device__ float3 skyColor(float3 rayDir)
{
	// Ray components are signed. Writing them raw clamps every negative
	// channel to black, so half of the sky is missing.
	return rayDir * 0.5f + make_float3(0.5f, 0.5f, 0.5f);
}

__device__ float3 shadeFast(float3 camPos, float3 normal, float3 position,
	VoxelBuffer3D chunks, BrickPool bricks, const uint8_t* distField, int factor)
{
	float3 lightDir = g_env.LightDirection;
	const float ndotl = fmaxf(dot(normal, lightDir), 0.0f);
	bool inShadow = false;
	if (ndotl > 0.0f)
	{
		float3 shadowOrigin = position + normal * 0.02f;
		float3 shadowNormal, shadowHit;
		int steps = 0;
		inShadow = RaytraceFast(MAX_STEPS, shadowOrigin, lightDir, chunks, bricks, distField, factor, steps, shadowNormal, shadowHit);
	}

	float3 color = ndotl * (inShadow ? 0.0f : 1.0f) * g_env.LightColor;
	color += g_env.AmbientColor * lerp(0.25f, 1.0f, dot(normal, make_float3(0.0f, 1.0f, 0.0f)) * 0.5f + 0.5f);

	if (!inShadow)
	{
		float3 toCam = camPos - position;
		const float dist2 = dot(toCam, toCam);
		if (dist2 > 1e-8f)
		{
			float3 viewDir = toCam * rsqrtf(dist2);
			float3 reflectDir = reflect(-lightDir, normal);
			float spec = powf(fmaxf(dot(viewDir, reflectDir), 0.0f), 32.0f) * 8.0f;
			color += spec * g_env.LightColor;
		}
	}
	return color;
}

__device__ float3 Tonemap(float3 color)
{
	float3 tonemappedColor = color / (color + make_float3(1.0f));
	tonemappedColor.x = fminf(fmaxf(tonemappedColor.x, 0), 1);
	tonemappedColor.y = fminf(fmaxf(tonemappedColor.y, 0), 1);
	tonemappedColor.z = fminf(fmaxf(tonemappedColor.z, 0), 1);
	return tonemappedColor;
}

DEVICE_VARIABLE(float3, constantOriginOffset)

__global__ void screenDispatch(float3 origin, float3 camera_fwd, float3 camera_up, float3 camera_right,
	void* screen_texture, VoxelBuffer3D* chunks, VoxelBuffer3D* chunksData, Bounds3Df* chunkBoundingBoxes, int factor)
{

	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

	y = checkerboardRow(x, y);

	if (x >= dFrameInfo.Resolution.x || y >= dFrameInfo.Resolution.y) return;

	int screen_width = dFrameInfo.Resolution.x;
	int screen_height = dFrameInfo.Resolution.y;

	float2 uv = make_float2((x + 0.5f) / (float)screen_width, (y + 0.5f) / (float)screen_height);
#ifdef ORTHO
	float3 ray_dir;
	getRayDirectionOrtho(camera_fwd, camera_up, camera_right, uv, dFrameInfo.OrthoSize, origin, ray_dir, origin);
#else
	auto ray_dir = getRayDirection(camera_fwd, camera_up, camera_right, make_uint2(screen_width, screen_height), make_float3(uv.x, uv.y, 0), dFrameInfo.Fov);
#endif
	int steps;
	float3 normal;
	float3 hitPos;
	bool hit = Raytrace(MAX_STEPS, origin, ray_dir, chunks[0], chunksData, chunkBoundingBoxes, factor, steps, normal, hitPos);
	normal = -normal;
	if (hit)
	{
#ifdef DEBUG_VIEW
		float dist = length(hitPos - origin);
		hitPos.x = (hitPos.x) / 128.0f;
		hitPos.y = (hitPos.y) / 128.0f;
		hitPos.z = (hitPos.z) / 128.0f;
		hitPos.x = fmodf(hitPos.x, 1.0f + FLT_EPS_DDA);
		hitPos.y = fmodf(hitPos.y, 1.0f + FLT_EPS_DDA);
		hitPos.z = fmodf(hitPos.z, 1.0f + FLT_EPS_DDA);

		//top left
		if (x < screen_width >> 1 && y < screen_height >> 1) {
			setPixelColor(screen_texture, screen_width, screen_height, x, y, make_float3(normal.x, normal.y, normal.z));
		}
		//top right
		else if (x >= screen_width >> 1 && y < screen_height >> 1) {
			setPixelColor(screen_texture, screen_width, screen_height, x, y, make_float3(hitPos.x, hitPos.y, hitPos.z));
		}
		//bottom left
		else if (x < screen_width >> 1) {
			//nothing
		}
		//bottom right
		else {
			setPixelColor(screen_texture, screen_width, screen_height, x, y, make_float3(dist * 0.01f, 0, 0));
		}

		//setPixelColor(screen_texture, screen_width, screen_height, x, y,
		//make_float3(fmodf(dist, 1.0f),0,0));

#else
		int color_steps = 0;
		float3 color =
			calculateColor(origin, normal, hitPos, chunks, chunksData, chunkBoundingBoxes, factor, color_steps);
		color = Tonemap(color);
		steps += color_steps;
		setPixelColor(screen_texture, screen_width, screen_height, x, y,
			make_float3(color.x, color.y, color.z));
#endif
	}
	else
	{
		setPixelColor(screen_texture, screen_width, screen_height, x, y, skyColor(ray_dir));
	}

#ifdef DEBUG_VIEW
	//bottom left
	if (x < screen_width >> 1 && y > screen_height >> 1) {
		setPixelColor(screen_texture, screen_width, screen_height, x, y, make_float3(steps / 256.0f, 0, 0));
	}
#endif
}

// ---------------------------------------------------------------------------
// Fast kernel: BrickPool (no pointer-chasing) + distance-field empty-skip
// ---------------------------------------------------------------------------
__global__ void screenDispatchFast(float3 origin, float3 camera_fwd, float3 camera_up, float3 camera_right,
	void* screen_texture, VoxelBuffer3D* chunks, BrickPool bricks, const uint8_t* distField, int factor)
{
	origin += constantOriginOffset;

	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

	y = checkerboardRow(x, y);

	if (x >= dFrameInfo.Resolution.x || y >= dFrameInfo.Resolution.y) return;

	const int screen_width  = dFrameInfo.Resolution.x;
	const int screen_height = dFrameInfo.Resolution.y;
	float2 uv = make_float2((x + 0.5f) / (float)screen_width, (y + 0.5f) / (float)screen_height);

#ifdef ORTHO
	float3 ray_dir;
	getRayDirectionOrtho(camera_fwd, camera_up, camera_right, uv, dFrameInfo.OrthoSize, origin, ray_dir, origin);
#else
	auto ray_dir = getRayDirection(camera_fwd, camera_up, camera_right,
		make_uint2(screen_width, screen_height), make_float3(uv.x, uv.y, 0), dFrameInfo.Fov);
#endif

	int    steps;
	float3 normal, hitPos;
	bool hit = RaytraceFast(MAX_STEPS, origin, ray_dir, chunks[0], bricks, distField,
		factor, steps, normal, hitPos);
	normal = -normal;

	if (hit)
	{
#ifdef DEBUG_VIEW
		//float dist = length(hitPos - origin);
		//float3 hp = hitPos;
		//hp.x = fmodf(hp.x / 128.0f, 1.0f + FLT_EPS_DDA);
		//hp.y = fmodf(hp.y / 128.0f, 1.0f + FLT_EPS_DDA);
		//hp.z = fmodf(hp.z / 128.0f, 1.0f + FLT_EPS_DDA);
		//if      (x < screen_width>>1 && y < screen_height>>1)
		//	setPixelColor(screen_texture, screen_width, screen_height, x, y, make_float3(normal.x, normal.y, normal.z));
		//else if (x >= screen_width>>1 && y < screen_height>>1)
		//	setPixelColor(screen_texture, screen_width, screen_height, x, y, make_float3(hp.x, hp.y, hp.z));
		//else if (x >= screen_width>>1)
		//	setPixelColor(screen_texture, screen_width, screen_height, x, y, make_float3(dist * 0.01f, 0, 0));
		setPixelColor(screen_texture, screen_width, screen_height, x, y, make_float3(normal.x, normal.y, normal.z));
#else
		float3 color = shadeFast(origin, normal, hitPos, chunks[0], bricks, distField, factor);
		color = Tonemap(color);
		setPixelColor(screen_texture, screen_width, screen_height, x, y, make_float3(color.x, color.y, color.z));
#endif
	}
	else
	{
		setPixelColor(screen_texture, screen_width, screen_height, x, y, skyColor(ray_dir));
	}

#ifdef DEBUG_VIEW
	//if (x < screen_width>>1 && y > screen_height>>1)
	//setPixelColor(screen_texture, screen_width, screen_height, x, y, make_float3(steps / 256.0f, 0, 0));
	//setPixelColor(screen_texture, screen_width, screen_height, x, y, make_float3(normal.x, normal.y, normal.z));
#endif
}

#include "Logger.h"
void Graphics::RenderScreenFast(VoxelRaytracer3D* rt, uint32_t screen_width, uint32_t screen_height,
	void* d_screen_texture, double origin_x, double origin_y, double origin_z,
	float3 camera_fwd, float3 camera_up, float3 camera_right)
{
	hFrameInfo.Resolution = make_uint2(screen_width, screen_height);

	float3 origin;
	if (floatingOriginEnabled) {
		double wrappedX, wrappedY, wrappedZ;
		long long offX, offY, offZ;
		splitFloatingOrigin(origin_x, minFloatingOriginBounds.x, maxFloatingOriginBounds.x, wrappedX, offX);
		splitFloatingOrigin(origin_y, minFloatingOriginBounds.y, maxFloatingOriginBounds.y, wrappedY, offY);
		splitFloatingOrigin(origin_z, minFloatingOriginBounds.z, maxFloatingOriginBounds.z, wrappedZ, offZ);
		const int3 offset = make_int3(static_cast<int>(offX), static_cast<int>(offY), static_cast<int>(offZ));
		GetGlobalRegistry().set("brickVoxelIndexOffset", offset);
		origin = make_float3(static_cast<float>(wrappedX), static_cast<float>(wrappedY), static_cast<float>(wrappedZ));
		Logger::getInstance().write("Camera Position", std::to_string(origin_x) + ", " + std::to_string(origin_y) + ", " + std::to_string(origin_z));
		Logger::getInstance().write("World offset", std::to_string(offset.x) + ", " + std::to_string(offset.y) + ", " + std::to_string(offset.z));
	}
	else {
		origin = make_float3(static_cast<float>(origin_x), static_cast<float>(origin_y), static_cast<float>(origin_z));
		GetGlobalRegistry().set("brickVoxelIndexOffset", make_int3(0, 0, 0));
	}

	GetGlobalRegistry()
		.set("dFrameInfo", hFrameInfo);

	uint32_t dispatch_h = screen_height;
	if (ENABLE_CHECKERBOARD_RENDER) dispatch_h = (screen_height + 1u) >> 1;

	dim3 blockSize(16, 16, 1);
	dim3 numBlocks((screen_width  + blockSize.x - 1) / blockSize.x,
	               (dispatch_h   + blockSize.y - 1) / blockSize.y, 1);

	auto buffer     = rt->GetVoxelBuffer();
	auto brickPool  = rt->GetBrickPool();
	auto distField  = rt->GetDistanceField();
	int  factor     = rt->GetFactor();
	hFrameInfo.FrameNumber++;

	screenDispatchFast<<<numBlocks, blockSize>>>(
		origin, camera_fwd, camera_up, camera_right,
		d_screen_texture, buffer, brickPool, distField, factor);
}

void Graphics::SetEnvironment(const Environment& env_v)
{
	GetGlobalRegistry().set("g_env", env_v);
}

void Graphics::SetFOV(float fov)
{
	hFrameInfo.Fov = fov;
}

void Graphics::SetOrthoWindowSize(float2 size)
{
	hFrameInfo.OrthoSize = size;
}

void Graphics::RenderScreen(VoxelRaytracer3D* rt, uint32_t screen_width, uint32_t screen_height,
	void* d_screen_texture, float3 origin, float3 camera_fwd, float3 camera_up,
	float3 camera_right)
{
	hFrameInfo.Resolution = make_uint2(screen_width, screen_height);
	GetGlobalRegistry()
		.set("dFrameInfo", hFrameInfo);

	if (ENABLE_CHECKERBOARD_RENDER) {
		screen_height = (screen_height + 1u) >> 1;
	}

	dim3 blockSize(16, 16, 1);
	dim3 numBlocks((screen_width + blockSize.x - 1) / blockSize.x, (screen_height + blockSize.y - 1) / blockSize.y, 1);

	auto buffer = rt->GetVoxelBuffer();
	auto bufferDataBounds = rt->GetVoxelBufferDataBounds();
	auto bufferData = rt->GetVoxelBufferDatas();
	auto factor = rt->GetFactor();
	hFrameInfo.FrameNumber++;

	screenDispatch << <numBlocks, blockSize >> > (origin, camera_fwd, camera_up, camera_right,
		d_screen_texture, buffer, bufferData, bufferDataBounds, factor);
}
