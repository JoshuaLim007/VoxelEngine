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
DEVICE_VARIABLE(GPUDDA::CascadeTable, g_cascades)

// Steps allowed per cascade for camera rays / shadow rays.
constexpr int kPrimarySteps = 640;
constexpr int kShadowSteps = 256;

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
	// Vertical gradient (horizon -> zenith) with a soft glow around the sun.
	const float h = fminf(fmaxf(rayDir.y, 0.0f), 1.0f);
	const float3 horizon = make_float3(0.72f, 0.82f, 0.95f);
	const float3 zenith = make_float3(0.22f, 0.42f, 0.82f);
	float3 c = lerp(horizon, zenith, powf(h, 0.6f));
	if (rayDir.y < 0.0f)
		c = lerp(horizon, make_float3(0.35f, 0.38f, 0.42f), fminf(-rayDir.y * 3.0f, 1.0f));
	const float sun = fmaxf(dot(rayDir, normalize(g_env.LightDirection)), 0.0f);
	c += make_float3(1.0f, 0.85f, 0.6f) * (powf(sun, 256.0f) * 1.5f + powf(sun, 8.0f) * 0.15f);
	return c;
}

// Shading of a hit found in `cascade`; posRel / the returned shadow ray are relative to the
// camera in world units.  Shadow rays start in the hit's own cascade and only go outward.
__device__ float3 shadeWorld(float3 normal, float3 posRel, int cascade)
{
	float3 lightDir = g_env.LightDirection;
	const float ndotl = fmaxf(dot(normal, lightDir), 0.0f);
	bool inShadow = false;
	if (ndotl > 0.0f)
	{
		// The bias grows with the cascade (voxels are 2^cascade bigger); it must stay
		// well above the float spacing at the hit distance, which scales the same way.
		const float bias = 0.02f * g_cascades.view[cascade].scale;
		const float3 shadowOrigin = posRel + normal * bias;
		float3 shadowNormal, shadowHit;
		int steps = 0;
		inShadow = RaytraceWorld(g_cascades, cascade, shadowOrigin, lightDir, kShadowSteps, steps, shadowNormal, shadowHit);
	}

	float3 color = ndotl * (inShadow ? 0.0f : 1.0f) * g_env.LightColor;
	color += g_env.AmbientColor * lerp(0.45f, 1.0f, dot(normal, make_float3(0.0f, 1.0f, 0.0f)) * 0.5f + 0.5f);

	if (!inShadow)
	{
		const float dist2 = dot(posRel, posRel);
		if (dist2 > 1e-8f)
		{
			float3 viewDir = posRel * (-rsqrtf(dist2));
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

DEVICE_VARIABLE(int, g_debugView)

// Exponential distance fog (aerial perspective): ~5% at 4k units, ~70% at 100k, opaque by 300k.
constexpr float kFogDensity = 1.2e-5f;

// Tint by total LOD (cascade + chunk LOD) for the debug view: one hue per voxel-size doubling.
__device__ float3 lodTint(int totalLod)
{
	const float h = fmodf((float)totalLod * 0.11f, 1.0f) * 6.0f;
	const float3 c = make_float3(
		fminf(fmaxf(fabsf(h - 3.0f) - 1.0f, 0.0f), 1.0f),
		fminf(fmaxf(2.0f - fabsf(h - 2.0f), 0.0f), 1.0f),
		fminf(fmaxf(2.0f - fabsf(h - 4.0f), 0.0f), 1.0f));
	return lerp(make_float3(1.0f, 1.0f, 1.0f), c, 0.7f);
}

// Procedural albedo from world height and slope (no stored materials yet).
__device__ float3 terrainAlbedo(float worldY, float3 normal)
{
	const float up = fmaxf(normal.y, 0.0f);
	float3 rock = make_float3(0.46f, 0.42f, 0.38f);
	float3 grass = make_float3(0.24f, 0.46f, 0.16f);
	float3 snow = make_float3(0.92f, 0.94f, 0.98f);
	float t = fminf(fmaxf((up - 0.55f) / 0.25f, 0.0f), 1.0f);
	float3 c = lerp(rock, grass, t);
	const float s = fminf(fmaxf((worldY - 380.0f) / 90.0f, 0.0f), 1.0f) * fminf(fmaxf((up - 0.4f) / 0.3f, 0.0f), 1.0f);
	return lerp(c, snow, s);
}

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
// Cascade kernel: camera-relative rays through the nested cascades (finest first)
// ---------------------------------------------------------------------------
__global__ void screenDispatchCascades(float3 camera_fwd, float3 camera_up, float3 camera_right,
	void* screen_texture, float camWorldY)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

	y = checkerboardRow(x, y);

	if (x >= dFrameInfo.Resolution.x || y >= dFrameInfo.Resolution.y) return;

	const int screen_width  = dFrameInfo.Resolution.x;
	const int screen_height = dFrameInfo.Resolution.y;
	float2 uv = make_float2((x + 0.5f) / (float)screen_width, (y + 0.5f) / (float)screen_height);

	const float3 ray_dir = getRayDirection(camera_fwd, camera_up, camera_right,
		make_uint2(screen_width, screen_height), make_float3(uv.x, uv.y, 0), dFrameInfo.Fov);

	int    steps;
	float3 normal, hitRel;
	int    hitLod = 0, hitCascade = 0;
	const bool hit = RaytraceWorld(g_cascades, 0, make_float3(0.0f, 0.0f, 0.0f), ray_dir, kPrimarySteps,
		steps, normal, hitRel, &hitLod, &hitCascade);
	normal = -normal;

	if (hit)
	{
		const float dist = length(hitRel);
		const float worldY = camWorldY + hitRel.y;
		float3 albedo = terrainAlbedo(worldY, normal);
		if (g_debugView == 1)
			albedo = lodTint(hitLod + hitCascade);
		float3 color = shadeWorld(normal, hitRel, hitCascade) * albedo * 1.4f;
		color = Tonemap(color);
		const float fog = 1.0f - expf(-dist * kFogDensity);
		color = lerp(color, skyColor(ray_dir), fog);
		setPixelColor(screen_texture, screen_width, screen_height, x, y, make_float3(color.x, color.y, color.z));
	}
	else
	{
		setPixelColor(screen_texture, screen_width, screen_height, x, y, skyColor(ray_dir));
	}
}

void Graphics::RenderScreenCascades(const CascadeTable& table, uint32_t screen_width, uint32_t screen_height,
	void* d_screen_texture, double camera_world_y,
	float3 camera_fwd, float3 camera_up, float3 camera_right)
{
	hFrameInfo.Resolution = make_uint2(screen_width, screen_height);
	GetGlobalRegistry().set("g_cascades", table);
	GetGlobalRegistry().set("dFrameInfo", hFrameInfo);

	uint32_t dispatch_h = screen_height;
	if (ENABLE_CHECKERBOARD_RENDER) dispatch_h = (screen_height + 1u) >> 1;

	dim3 blockSize(16, 16, 1);
	dim3 numBlocks((screen_width  + blockSize.x - 1) / blockSize.x,
	               (dispatch_h   + blockSize.y - 1) / blockSize.y, 1);
	hFrameInfo.FrameNumber++;

	screenDispatchCascades<<<numBlocks, blockSize>>>(
		camera_fwd, camera_up, camera_right, d_screen_texture, static_cast<float>(camera_world_y));
}

void Graphics::SetDebugView(int mode)
{
	GetGlobalRegistry().set("g_debugView", mode);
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
