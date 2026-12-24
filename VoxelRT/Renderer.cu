#include "Renderer.cuh"
#include "cuda_noise.cuh"
#include "helper_math.h"
#include "TerrainGenerator.h"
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
DEVICE_VARIABLE(int, g_debugView)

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

__device__ float3 getRayDirectionScaled(float3 fwd, float3 up, float3 right, float3 uv, float scale_x, float scale_y)
{
	uv.x = uv.x * 2 - 1;
	uv.y = uv.y * 2 - 1;
	float3 ray_dir{};
	ray_dir.x = fwd.x + uv.x * scale_x * right.x + uv.y * scale_y * up.x;
	ray_dir.y = fwd.y + uv.x * scale_x * right.y + uv.y * scale_y * up.y;
	ray_dir.z = fwd.z + uv.x * scale_x * right.z + uv.y * scale_y * up.z;
	return normalize(ray_dir);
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
	GPUDDA::Graphics::BGRA16u* pixels = (GPUDDA::Graphics::BGRA16u*)screen_texture;
	if (x >= screen_width || y >= screen_height) return;

	GPUDDA::Graphics::BGRA16u* pixel = &pixels[y * screen_width + x];

	uint16_t r = GPUDDA::Graphics::BGRA16u::from_float(color.x);// static_cast<uint16_t>(fminf(fmaxf(color.x * 255.0f, 0.0f), 65535.0f));
	uint16_t g = GPUDDA::Graphics::BGRA16u::from_float(color.y);// static_cast<uint16_t>(fminf(fmaxf(color.y * 255.0f, 0.0f), 65535.0f));
	uint16_t b = GPUDDA::Graphics::BGRA16u::from_float(color.z);// static_cast<uint16_t>(fminf(fmaxf(color.z * 255.0f, 0.0f), 65535.0f));

	// One 8-byte store. The previous four uint16 stores split each pixel across
	// two sectors and cost extra memory traffic on every traced pixel.
	uint2 packed;
	packed.x = static_cast<uint32_t>(b) | (static_cast<uint32_t>(g) << 16);
	packed.y = static_cast<uint32_t>(r) | (static_cast<uint32_t>(GPUDDA::Graphics::BGRA16u::from_float(1.0f)) << 16);
	reinterpret_cast<uint2*>(pixel)[0] = packed;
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

constexpr float kRayleighScaleHeight = 4000.0f;
constexpr float kMieScaleHeight = 4000.0f;

constexpr float3 kBetaRayleigh = {
	5.8e-6f,
	13.5e-6f,
	43.1e-6f
};

constexpr float kBetaMie = 2.0e-5f;
constexpr float kMieG = 0.75f;

__device__ float rayleighPhase(float mu)
{
	constexpr float inv = 3.0f / (16.0f * 3.14159265f);
	return inv * (1.0f + mu * mu);
}

__device__ float miePhase(float mu)
{
	const float g = kMieG;
	const float g2 = g * g;

	const float denom =
		powf(fmaxf(1.0f + g2 - 2.0f * g * mu, 1e-4f), 1.5f);

	return (1.0f - g2) /
		(4.0f * 3.14159265f * denom);
}

__device__ float3 skyColorPrepared(float3 rayDir, float3 sunDir, float rayleighDensity, float mieDensity)
{
	constexpr float PI = 3.14159265f;

	rayDir = normalize(rayDir);

	// ------------------------------------------------
	// 1. Atmospheric path length
	// ------------------------------------------------

	const float elevation = fmaxf(rayDir.y, 0.015f);

	const float zenithAngle =
		acosf(fminf(elevation, 1.0f));

	const float zenithDegrees =
		zenithAngle * 57.2957795f;

	float airMass =
		1.0f / (
			elevation +
			0.15f * powf(
				fmaxf(93.885f - zenithDegrees, 0.01f),
				-1.253f
			)
			);

	// ------------------------------------------------
	// 2. Atmospheric density
	// ------------------------------------------------

	const float rayleighPath =
		kRayleighScaleHeight * airMass * rayleighDensity;

	const float miePath =
		kMieScaleHeight * airMass * mieDensity;

	// ------------------------------------------------
	// 3. Optical depth
	// ------------------------------------------------

	const float3 tauR =
		kBetaRayleigh * rayleighPath;

	const float tauM =
		kBetaMie * miePath;

	const float3 tau =
		tauR + make_float3(tauM);

	const float3 transmittance = make_float3(
		expf(-tau.x),
		expf(-tau.y),
		expf(-tau.z)
	);

	// Total fraction of light removed from the ray.
	const float3 totalScattering =
		make_float3(1.0f) - transmittance;

	// ------------------------------------------------
	// 4. Preserve wavelength-dependent scattering
	// ------------------------------------------------

	// Partition scattering by the contribution of each
	// scattering mechanism to the total optical depth.

	const float3 rayleighScatter =
		make_float3(
			totalScattering.x *
			tauR.x / fmaxf(tau.x, 1e-6f),

			totalScattering.y *
			tauR.y / fmaxf(tau.y, 1e-6f),

			totalScattering.z *
			tauR.z / fmaxf(tau.z, 1e-6f)
		);

	const float3 mieScatter =
		make_float3(
			totalScattering.x *
			tauM / fmaxf(tau.x, 1e-6f),

			totalScattering.y *
			tauM / fmaxf(tau.y, 1e-6f),

			totalScattering.z *
			tauM / fmaxf(tau.z, 1e-6f)
		);

	// ------------------------------------------------
	// 5. Scattering phase
	// ------------------------------------------------

	const float mu = dot(rayDir, sunDir);

	const float phaseR = rayleighPhase(mu);
	const float phaseM = miePhase(mu);

	// ------------------------------------------------
	// 6. Sun attenuation
	// ------------------------------------------------

	const float sunElevation =
		fmaxf(sunDir.y, 0.02f);
	const float dayAmount = 1.0f - g_env.NightAmount;

	const float sunAirMass =
		fminf(1.0f / sunElevation, 20.0f);

	const float3 sunTau =
		kBetaRayleigh *
		(kRayleighScaleHeight * sunAirMass) +
		make_float3(
			kBetaMie *
			kMieScaleHeight * sunAirMass
		);

	const float3 sunTransmittance = make_float3(
		expf(-sunTau.x),
		expf(-sunTau.y),
		expf(-sunTau.z)
	);

	// ------------------------------------------------
	// 7. Final sky radiance
	// ------------------------------------------------

	const float3 rayleigh =
		rayleighScatter * phaseR * 180.0f;

	const float3 mie =
		mieScatter * phaseM * 12.0f;

	float3 sky = (rayleigh + mie) * sunTransmittance * dayAmount;
	const float sunsetGlow = fminf(fmaxf(1.0f - sunDir.y / 0.42f, 0.0f), 1.0f) * dayAmount;
	const float sunFacing = fmaxf(mu, 0.0f);
	sky *= lerp(make_float3(1.0f), make_float3(1.15f, 0.38f, 0.08f), sunsetGlow * sunFacing * sunFacing);

	// Night sky: deep blue with a faint horizon and hashed stars.
	const float3 nightZenith = make_float3(0.004f, 0.007f, 0.020f);
	const float3 nightHorizon = make_float3(0.020f, 0.028f, 0.055f);
	float3 nightSky = lerp(nightHorizon, nightZenith, fmaxf(rayDir.y, 0.0f));
	const float starCell = 220.0f;
	const float3 starP = rayDir * starCell;
	const float3 starF = starP - make_float3(floorf(starP.x), floorf(starP.y), floorf(starP.z));
	const float3 starD = starF - make_float3(0.5f, 0.5f, 0.5f);
	const int sx = (int)floorf(starP.x), sy = (int)floorf(starP.y), sz = (int)floorf(starP.z);
	uint32_t starHash = (uint32_t)(sx * 73856093) ^ (uint32_t)(sy * 19349663) ^ (uint32_t)(sz * 83492791);
	starHash ^= starHash >> 16;
	if ((starHash & 255u) > 242u && rayDir.y > 0.02f && dot(starD, starD) < 0.035f)
	{
		const float mag = 0.45f + 0.55f * ((starHash >> 8) & 255u) * (1.0f / 255.0f);
		nightSky += make_float3(mag, mag, mag * 1.05f);
	}
	const float sunset = fminf(fmaxf(1.0f - sunDir.y / 0.32f, 0.0f), 1.0f) * dayAmount;
	const float horizon = 1.0f - fmaxf(rayDir.y, 0.0f);
	const float3 duskSky = make_float3(0.22f, 0.10f, 0.05f) + make_float3(0.35f, 0.16f, 0.06f) * horizon;
	sky = lerp(sky, duskSky, sunset * (0.35f + 0.65f * horizon));
	return lerp(sky, nightSky, g_env.NightAmount);
}

__device__ float3 skyColor(float3 rayDir)
{
	const float cameraAltitude = 50.0f;
	return skyColorPrepared(
		rayDir,
		normalize(g_env.LightDirection),
		expf(-cameraAltitude / kRayleighScaleHeight),
		expf(-cameraAltitude / kMieScaleHeight));
}

__device__ float smooth01(float a, float b, float v);

__device__ float3 diskGlow(float3 rayDir, float3 dir, float3 color, float intensityScale, float sizeScale)
{
	rayDir = normalize(rayDir);
	dir = normalize(dir);
	const float mu = fminf(fmaxf(dot(rayDir, dir), -1.0f), 1.0f);
	const float angle = acosf(mu);

	const float scale = 0.125f * sizeScale;
	const float solarRadius = 0.012f * scale;
	const float coreU = angle / solarRadius;
	const float core = expf(-2.5f * coreU * coreU);
	const float innerSigma = 0.035f * scale;
	const float innerGlow = expf(-0.5f * (angle / innerSigma) * (angle / innerSigma));
	const float outerSigma = 0.10f * scale;
	const float outerGlow = expf(-0.5f * (angle / outerSigma) * (angle / outerSigma));
	const float intensity = core * 12.0f + innerGlow * 0.85f + outerGlow * 0.22f;
	return color * intensity * intensityScale;
}

__device__ float3 sunDisk(float3 rayDir, float3 sunDir)
{
	const float sunset = fminf(fmaxf((0.48f - g_env.SunDirection.y) / 0.48f, 0.0f), 1.0f) * (1.0f - g_env.NightAmount);
	const float3 noonColor = make_float3(1.0f, 0.92f, 0.78f);
	const float3 sunsetColor = make_float3(1.0f, 0.10f, 0.015f);
	const float3 solarColor = lerp(noonColor, sunsetColor, sunset);
	// Bloom starts near HDR 9. A saturated sunset disk around this brightness blooms orange
	// without AgX washing the core to white. Noon stays much brighter.
	const float dusk = fminf(sunset * 1.6f, 1.0f);
	const float diskIntensity = lerp(255.0f, 3.2f, dusk) * (1.0f - g_env.NightAmount);
	const float diskSize = lerp(1.0f, 3.2f, dusk);
	float3 disk = make_float3(0.0f);
	if (g_env.SunDirection.y > -0.04f)
		disk += diskGlow(rayDir, g_env.SunDirection, solarColor, diskIntensity, diskSize);
	if (g_env.MoonDirection.y > -0.02f)
		disk += diskGlow(rayDir, g_env.MoonDirection, make_float3(0.75f, 0.82f, 1.0f), 40.0f * g_env.NightAmount, 1.0f);
	return disk;
}

__device__ float3 atmosphereColor(float3 rayDir)
{
	rayDir.y = fmaxf(rayDir.y, 0.0f);
	rayDir = normalize(rayDir);

	const float3 atmosphereDir = normalize(
		rayDir + make_float3(0.0f, 0.35f, 0.0f)
	);

	float3 color = skyColor(atmosphereDir);

	return color;
}

// Shadow of one voxel found in `cascade`, derived only from the voxel (centre, normal, size), never
// from where a pixel's ray hit it.  Positions are relative to the camera in world units.  Shadow rays
// start in the hit's own cascade and only go outward.
__device__ bool traceVoxelShadow(float3 normal, float3 centerRel, int cascade, float voxelSize, int& steps)
{
	steps = 0;
	const float3 lightDir = g_env.LightDirection;
	if (dot(normal, lightDir) <= 0.0f) return false;   // facing away: no direct light either way
	// The shadow ray leaves from the first empty point above the voxel along its smooth normal
	// (one voxel up clears the voxel itself; the stair-steps of a slope may need a little more).
	// No empty point nearby means the voxel sits in a crevice: it is in shadow.
	const CascadeView& view = g_cascades.view[cascade];
	const float inv = 1.0f / view.scale;
	for (int i = 0; i < 4; ++i)
	{
		const float3 p = centerRel + normal * (voxelSize * (1.0f + 0.5f * (float)i));
		const float3 u = make_float3(view.origin.x + p.x * inv, view.origin.y + p.y * inv, view.origin.z + p.z * inv);
		if (VoxelSolidAt(g_cascades, cascade, u)) continue;
		float3 shadowNormal, shadowHit;
		TraceStatAdd(STAT_SHADOW_RAYS, 1);
		return RaytraceWorld(g_cascades, cascade, p, lightDir, kShadowSteps, steps, shadowNormal, shadowHit);
	}
	return true;
}

// Lighting of one voxel (its normal, centre and shadow); only the specular term depends on the view.
__device__ float3 shadeWorld(float3 normal, float3 centerRel, bool inShadow)
{
	float3 lightDir = g_env.LightDirection;
	const float ndotl = fmaxf(dot(normal, lightDir), 0.0f);
	float3 color = ndotl * (inShadow ? 0.0f : 1.0f) * g_env.LightColor;
	const float hemi = lerp(0.45f, 1.0f, dot(normal, make_float3(0.0f, 1.0f, 0.0f)) * 0.5f + 0.5f);
	color += atmosphereColor(normal) * 0.65f * hemi;
	const float night = g_env.NightAmount;
	color += g_env.AmbientColor * lerp(1.15f, 0.55f, night) * hemi;
	color += make_float3(0.07f, 0.08f, 0.055f) * lerp(1.0f, 0.28f, night) * hemi;
	// Keep sunset shadows readable, then drop that fill once night takes over.
	const float lowSun = 1.0f - fminf(fmaxf(g_env.SunDirection.y * 3.0f, 0.0f), 1.0f);
	color += make_float3(1.35f, 1.45f, 0.95f) * lowSun * (1.0f - night) * hemi;

	if (!inShadow)
	{
		const float dist2 = dot(centerRel, centerRel);
		if (dist2 > 1e-8f)
		{
			float3 viewDir = centerRel * (-rsqrtf(dist2));
			float3 reflectDir = reflect(-lightDir, normal);
			float spec = powf(fmaxf(dot(viewDir, reflectDir), 0.0f), 32.0f) * 0.4f;   // terrain is matte
			color += spec * g_env.LightColor;
		}
	}
	return color;
}

// ---------------------------------------------------------------------------
// Per-voxel shading cache.  The smoothed normal and the shadow of a voxel do not depend on the view,
// so they are computed once per voxel instead of once per pixel per frame.  One 64-bit word per
// entry (single-copy atomic load/store, so a reader never sees half of another thread's entry):
//   tag (32) | octahedral normal (2 x 12) | shadow (1) | stamp (7, frame number mod 128)
// Entries expire after 49-112 frames, so normals and shadows pick up chunks that streamed in or changed
// LOD since.  The lifetime depends on the voxel's 16^3 region: refreshes then come in screen-space patches
// (a warp pays for the slow path only if one of its pixels misses, so scattered misses would make almost
// every warp slow) and are spread evenly over the frames instead of coming in waves.  Lookups probe the 4 entries of one aligned group.
// ---------------------------------------------------------------------------
constexpr uint32_t kShadeCacheLog2 = 24;                     // 16M entries, 128 MB
constexpr uint32_t kShadeCacheMask = (1u << kShadeCacheLog2) - 1u;
uint64_t* hShadeCache = nullptr;
DEVICE_VARIABLE(uint64_t*, g_shadeCache)

__device__ __forceinline__ uint64_t mix64(uint64_t h)
{
	h ^= h >> 33; h *= 0xff51afd7ed558ccdull;
	h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ull;
	h ^= h >> 33;
	return h;
}

__device__ __forceinline__ uint64_t shadeKey(int64_t ix, int64_t iy, int64_t iz, int cascade, int lod)
{
	uint64_t h = mix64((uint64_t)ix * 0x9E3779B97F4A7C15ull + (uint64_t)(cascade * 8 + lod));
	h = mix64(h ^ ((uint64_t)iy * 0xC2B2AE3D27D4EB4Full));
	return mix64(h ^ ((uint64_t)iz * 0x165667B19E3779F9ull));
}

__device__ __forceinline__ uint32_t octEncode(float3 n)
{
	const float s = 1.0f / (fabsf(n.x) + fabsf(n.y) + fabsf(n.z));
	float u = n.x * s, v = n.z * s;
	if (n.y < 0.0f)
	{
		const float uu = (1.0f - fabsf(v)) * (u >= 0.0f ? 1.0f : -1.0f);
		v = (1.0f - fabsf(u)) * (v >= 0.0f ? 1.0f : -1.0f);
		u = uu;
	}
	const uint32_t qu = (uint32_t)__float2int_rn((u * 0.5f + 0.5f) * 4095.0f);
	const uint32_t qv = (uint32_t)__float2int_rn((v * 0.5f + 0.5f) * 4095.0f);
	return (qu << 12) | qv;
}

__device__ __forceinline__ float3 octDecode(uint32_t e)
{
	float u = (float)(e >> 12) * (2.0f / 4095.0f) - 1.0f;
	float v = (float)(e & 4095u) * (2.0f / 4095.0f) - 1.0f;
	const float y = 1.0f - fabsf(u) - fabsf(v);
	if (y < 0.0f)
	{
		const float uu = (1.0f - fabsf(v)) * (u >= 0.0f ? 1.0f : -1.0f);
		v = (1.0f - fabsf(u)) * (v >= 0.0f ? 1.0f : -1.0f);
		u = uu;
	}
	return normalize(make_float3(u, y, v));
}

// Looks the voxel up; on a hit returns true with its normal and shadow.  `slot` receives the entry
// a miss should overwrite (same tag, empty, expired, else the oldest of the group).
__device__ bool shadeCacheFind(uint64_t key, uint32_t stamp, float3& normal, bool& inShadow, uint64_t*& slot)
{
	uint64_t* group = g_shadeCache + ((uint32_t)key & kShadeCacheMask & ~3u);
	const uint32_t tag = (uint32_t)(key >> 32) | 1u;
	constexpr uint32_t maxAge = 112u;                         // frames
	uint32_t worstAge = 0;
	slot = group;
	for (int i = 0; i < 4; ++i)
	{
		const uint64_t e = group[i];
		const uint32_t age = (stamp - (uint32_t)(e & 127u)) & 127u;
		if ((uint32_t)(e >> 32) == tag)
		{
			slot = group + i;
			if (age >= maxAge) return false;
			normal = octDecode((uint32_t)(e >> 8) & 0xFFFFFFu);
			inShadow = (e & 128u) != 0;
			return true;
		}
		const uint32_t score = e == 0 ? 1000u : age;           // empty entries first, then the oldest
		if (score > worstAge) { worstAge = score; slot = group + i; }
	}
	return false;
}

__device__ __forceinline__ void shadeCacheStore(uint64_t* slot, uint64_t key, uint32_t stamp, uint32_t jitter, float3 normal, bool inShadow)
{
	const uint32_t tag = (uint32_t)(key >> 32) | 1u;
	// Stored as if jitter (0-63) frames old.
	*slot = ((uint64_t)tag << 32) | ((uint64_t)octEncode(normal) << 8) | (inShadow ? 128u : 0u) | ((stamp - jitter) & 127u);
}

__device__ float3 Tonemap(float3 color)
{
	float3 tonemappedColor = color / (color + make_float3(1.0f));
	tonemappedColor.x = fminf(fmaxf(tonemappedColor.x, 0), 1);
	tonemappedColor.y = fminf(fmaxf(tonemappedColor.y, 0), 1);
	tonemappedColor.z = fminf(fmaxf(tonemappedColor.z, 0), 1);
	return tonemappedColor;
}


constexpr float kFogDensityPerMetre = 3.0e-6f;
constexpr float kFogScaleHeightMetres = 80000.0f;
constexpr float kFogScatteringIntensity = 2.5f;
constexpr float kRayleighStrength = 2.0f;
constexpr float kMieStrength = 0.85f;

__device__ float heightFog(
	double camY,
	float surfaceY,
	float dist,
	float density)
{
	const float worldScale = Terrain::WORLD_SCALE;

	// Convert world coordinates to metres.
	const float deltaHeight = (surfaceY - (float)camY) * worldScale;
	const float distance = dist * worldScale;

	const float H = kFogScaleHeightMetres;

	// Average density along the ray, accounting for
	// exponential atmospheric density variation.
	const float x = deltaHeight / H;

	float heightIntegral;

	if (fabsf(x) < 1e-3f)
	{
		// Numerically stable approximation near horizontal rays.
		heightIntegral = 1.0f - x * 0.5f + x * x / 6.0f;
	}
	else
	{
		heightIntegral = -expm1f(-x) / x;
	}

	const float opticalDepth =
		density * distance * heightIntegral;

	return 1.0f - expf(-opticalDepth);
}

__device__ float3 heightFogTransmittance(
	double camY,
	float surfaceY,
	float dist,
	float density)
{
	const float worldScale = Terrain::WORLD_SCALE;

	const float deltaHeight =
		(surfaceY - (float)camY) * worldScale;

	const float distance =
		fmaxf(dist * worldScale, 0.0f);

	if (distance <= 1e-6f)
		return make_float3(1.0f);

	const float H = kFogScaleHeightMetres;

	const float x = deltaHeight / H;

	float heightIntegral;

	if (fabsf(x) < 1e-3f)
	{
		heightIntegral =
			1.0f - x * 0.5f + x * x / 6.0f;
	}
	else
	{
		heightIntegral =
			-expm1f(-x) / x;
	}

	const float opticalDepth =
		density * distance * heightIntegral;

	const float T = expf(-opticalDepth);

	return make_float3(T);
}

__device__ float3 atmosphericInScattering(
	float3 rayDir,
	double camY,
	float surfaceY,
	float dist,
	float3 sunDir,
	float sunAirMass)
{
	constexpr int SAMPLE_COUNT = 24;

	rayDir = normalize(rayDir);

	const float worldScale = Terrain::WORLD_SCALE;

	const float cameraHeight =
		(float)camY * worldScale;

	const float deltaHeight =
		(surfaceY - (float)camY) * worldScale;

	const float distance =
		fmaxf(dist * worldScale, 0.0f);

	if (distance <= 1e-6f)
		return make_float3(0.0f);

	const float H = kFogScaleHeightMetres;

	const float stepLength =
		distance / SAMPLE_COUNT;

	const float betaReference =
		kBetaRayleigh.y + kBetaMie;

	const float3 betaR =
		kBetaRayleigh / betaReference;

	const float betaM =
		kBetaMie / betaReference;

	const float mu =
		dot(rayDir, sunDir);

	const float phaseR =
		rayleighPhase(mu);

	const float phaseM =
		miePhase(mu);

	const float3 rayleighSource =
		betaR * (phaseR * kRayleighStrength);

	const float3 mieSource =
		make_float3(betaM * phaseM * kMieStrength);

	const float3 scatteringSource =
		rayleighSource + mieSource;

	float opticalDepth = 0.0f;

	float3 inscattering =
		make_float3(0.0f);

	// Density is exponential in altitude. While the ray stays above sea level, each
	// midpoint density is the previous one times a constant step, which matches the
	// per-sample exponential. A ray that crosses sea level keeps the clamped exponential.
	const bool densityRamp = cameraHeight >= 0.0f && (cameraHeight + deltaHeight) >= 0.0f;
	float densityCursor = 0.0f;
	float densityStep = 1.0f;
	if (densityRamp)
	{
		densityCursor = expf(-(cameraHeight + deltaHeight * (0.5f / SAMPLE_COUNT)) / H);
		densityStep = expf(-(deltaHeight / SAMPLE_COUNT) / H);
	}

	#pragma unroll
	for (int i = 0; i < SAMPLE_COUNT; ++i)
	{
		const float t =
			(i + 0.5f) / SAMPLE_COUNT;

		const float altitude =
			cameraHeight + deltaHeight * t;

		const float density = densityRamp
			? densityCursor
			: expf(-fmaxf(altitude, 0.0f) / H);
		if (densityRamp)
			densityCursor *= densityStep;

		const float localExtinction =
			kFogDensityPerMetre * density;

		const float segmentTau =
			localExtinction * stepLength;

		// View transmittance at sample midpoint.
		const float viewT =
			expf(-(opticalDepth + segmentTau * 0.5f));

		// Approximate sunlight attenuation.
		const float sunOpticalDepth =
			localExtinction * H * sunAirMass;

		const float sunT =
			expf(-sunOpticalDepth);

		const float3 source =
			scatteringSource *
			g_env.LightColor *
			sunT;

		inscattering +=
			source *
			(viewT * segmentTau);

		opticalDepth += segmentTau;
	}

	return inscattering * kFogScatteringIntensity;
}

// Debug views (SetDebugView): shaded, LOD tint, step heatmaps, normals.
enum DebugViewMode { DEBUG_OFF = 0, DEBUG_LOD = 1, DEBUG_HEAT_PRIMARY = 2, DEBUG_HEAT_SHADING = 3, DEBUG_NORMALS = 4 };

// Heatmap of a step count on a log scale: black (0) - blue (8) - green (32) - yellow (128) - red (512+).
__device__ float3 heatColor(int steps)
{
	const float t = fminf(log2f(1.0f + (float)steps) / 9.0f, 1.0f);
	const float3 k[5] = { make_float3(0.0f, 0.0f, 0.0f), make_float3(0.1f, 0.2f, 0.9f), make_float3(0.1f, 0.8f, 0.3f),
	                      make_float3(0.95f, 0.9f, 0.1f), make_float3(0.95f, 0.1f, 0.05f) };
	const float s = t * 4.0f;
	const int i = min((int)s, 3);
	return lerp(k[i], k[i + 1], s - (float)i);
}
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

__device__ uint32_t hashVoxel(int64_t x, int64_t y, int64_t z)
{
	uint64_t h = (uint64_t)x * 0x9E3779B97F4A7C15ull;
	h ^= (uint64_t)y * 0xC2B2AE3D27D4EB4Full + (h >> 29);
	h ^= (uint64_t)z * 0x165667B19E3779F9ull + (h >> 31);
	h *= 0xff51afd7ed558ccdull;
	h ^= h >> 33;
	return (uint32_t)h;
}

__device__ float smooth01(float a, float b, float v)
{
	const float t = fminf(fmaxf((v - a) / (b - a), 0.0f), 1.0f);
	return t * t * (3.0f - 2.0f * t);
}

// Smooth value noise in [0, 1] on a 2D lattice with `cell` metres per cell (absolute world position).
__device__ float valueNoise2(double xm, double zm, double cell, int64_t seed)
{
	const double fx = floor(xm / cell), fz = floor(zm / cell);
	const float tx = (float)(xm / cell - fx), tz = (float)(zm / cell - fz);
	const float u = tx * tx * (3.0f - 2.0f * tx), v = tz * tz * (3.0f - 2.0f * tz);
	const int64_t ix = (int64_t)fx, iz = (int64_t)fz;
	auto h = [&](int64_t dx, int64_t dz) { return (float)(hashVoxel(ix + dx, seed, iz + dz) & 0xFFFFu) * (1.0f / 65535.0f); };
	return lerp(lerp(h(0, 0), h(1, 0), u), lerp(h(0, 1), h(1, 1), u), v);
}

// Terrain material from altitude (metres), slope (normal.y) and two patch noises (metres-scale and
// tens-of-metres-scale, both in [0, 1]).  Lush lowland grass dries out with height, rock takes over
// steep slopes and above the tree line, snow settles on gentle slopes high up.
__device__ float3 terrainAlbedo(float altM, float3 normal, float patchSmall, float patchLarge)
{
	const float up = fmaxf(normal.y, 0.0f);
	const float3 lush = make_float3(0.17f, 0.36f, 0.10f);
	const float3 dry = make_float3(0.40f, 0.42f, 0.18f);
	const float3 rockLight = make_float3(0.44f, 0.41f, 0.37f);
	const float3 rockDark = make_float3(0.28f, 0.26f, 0.25f);
	const float3 snow = make_float3(0.90f, 0.92f, 0.96f);

	const float3 grass = lerp(lush, dry, fminf(fmaxf(smooth01(150.0f, 750.0f, altM) * 0.8f + (patchLarge - 0.5f) * 0.6f, 0.0f), 1.0f));
	const float3 rock = lerp(rockLight, rockDark, patchSmall);
	const float treeLine = 800.0f + (patchLarge - 0.5f) * 250.0f;
	const float grassW = smooth01(0.62f, 0.82f, up) * (1.0f - smooth01(treeLine, treeLine + 250.0f, altM));
	const float3 c = lerp(rock, grass, grassW);

	const float snowLine = 1150.0f + (patchLarge - 0.5f) * 200.0f;
	const float snowW = smooth01(snowLine, snowLine + 150.0f, altM) * smooth01(0.45f, 0.7f, up);
	return lerp(c, snow, snowW);
}

// Colour of the hit voxel: depends only on the voxel (absolute grid cell, its smoothed normal), never
// on where inside it or on which face the ray hit.  The random per-voxel tint fades out once a voxel
// is smaller than a pixel.
// Colour of a voxel: depends only on the voxel (absolute grid cell (ix, iy, iz) of edge vs, smoothed
// normal), never on where inside it or on which face the ray hit.  The random per-voxel tint fades
// out once a voxel is smaller than a pixel.
__device__ float3 voxelAlbedo(int64_t ix, int64_t iy, int64_t iz, double vs, float3 voxelNormal, float dist, float focal)
{
	const double invScale = 1.0 / Terrain::WORLD_SCALE;   // world units -> metres
	const double xm = (ix + 0.5) * vs * invScale, zm = (iz + 0.5) * vs * invScale;
	const float altM = (float)((iy + 0.5) * vs * invScale);
	const float patchSmall = 0.6f * valueNoise2(xm, zm, 3.0, 11) + 0.4f * valueNoise2(xm, zm, 1.2, 12);
	const float patchLarge = 0.65f * valueNoise2(xm, zm, 40.0, 13) + 0.35f * valueNoise2(xm, zm, 12.0, 14);
	float3 albedo = terrainAlbedo(altM, voxelNormal, patchSmall, patchLarge);

	const uint32_t h = hashVoxel(ix, iy, iz);
	const float j0 = (float)(h & 0xFFu) * (1.0f / 255.0f) - 0.5f;
	const float j1 = (float)((h >> 8) & 0xFFu) * (1.0f / 255.0f) - 0.5f;
	const float j2 = (float)((h >> 16) & 0xFFu) * (1.0f / 255.0f) - 0.5f;
	const float pixels = (float)vs * focal / fmaxf(dist, 1e-3f);
	const float amp = fminf(pixels, 1.0f);
	return albedo * make_float3(1.0f + amp * (0.22f * j0 + 0.06f * j1),
	                            1.0f + amp * (0.22f * j0 + 0.06f * j2),
	                            1.0f + amp * (0.22f * j0 - 0.06f * j1));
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
	void* screen_texture, double3 camWorld)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

	y = checkerboardRow(x, y);

	// Same tanf as getRayDirection, evaluated once per block instead of once per pixel.
	__shared__ float sScaleX;
	__shared__ float sScaleY;
	__shared__ float sFocal;
	__shared__ float3 sSunDir;
	__shared__ float sRayleighDensity;
	__shared__ float sMieDensity;
	__shared__ float sFogDensity;
	__shared__ float sFogDensityT;
	__shared__ float sSunAirMass;
	if (threadIdx.x == 0 && threadIdx.y == 0)
	{
		const float aspectRatio = (float)dFrameInfo.Resolution.x / (float)dFrameInfo.Resolution.y;
		const float fov = dFrameInfo.Fov * 3.1415f / 180.0f;
		sScaleX = tanf(fov / 2.0f) * aspectRatio;
		sScaleY = tanf(fov / 2.0f);
		sFocal = (float)dFrameInfo.Resolution.y * 0.5f / tanf(dFrameInfo.Fov * (0.5f * 3.14159265f / 180.0f));
		sSunDir = normalize(g_env.SunDirection.x == 0.0f && g_env.SunDirection.y == 0.0f && g_env.SunDirection.z == 0.0f
			? g_env.LightDirection : g_env.SunDirection);
		sRayleighDensity = expf(-50.0f / kRayleighScaleHeight);
		sMieDensity = expf(-50.0f / kMieScaleHeight);
		const float camHeight = (float)camWorld.y * (float)Terrain::WORLD_SCALE;
		sFogDensity = kFogDensityPerMetre * expf(-camHeight / kFogScaleHeightMetres);
		sFogDensityT = kFogDensityPerMetre * expf(-fmaxf(camHeight, 0.0f) / kFogScaleHeightMetres);
		sSunAirMass = fminf(1.0f / fmaxf(sSunDir.y, 0.05f), 20.0f);
		if (g_env.NightAmount > 0.85f) sSunAirMass = 20.0f;
	}
	__syncthreads();

	if (x >= dFrameInfo.Resolution.x || y >= dFrameInfo.Resolution.y) return;

	const int screen_width  = dFrameInfo.Resolution.x;
	const int screen_height = dFrameInfo.Resolution.y;
	float2 uv = make_float2((x + 0.5f) / (float)screen_width, (y + 0.5f) / (float)screen_height);

	const float3 ray_dir = getRayDirectionScaled(camera_fwd, camera_up, camera_right,
		make_float3(uv.x, uv.y, 0), sScaleX, sScaleY);

	int    steps;
	float3 normal, hitRel;
	int    hitLod = 0, hitCascade = 0;
	const bool hit = RaytraceWorld(g_cascades, 0, make_float3(0.0f, 0.0f, 0.0f), ray_dir, kPrimarySteps,
		steps, normal, hitRel, &hitLod, &hitCascade, /*solidHandOverIsHit=*/true);
	const float3 faceNormal = -normal;
	TraceStatAdd(STAT_PRIMARY_RAYS, 1);
	TraceStatAdd(STAT_PRIMARY_STEPS, steps);
	if (g_debugView == 9) { setPixelColor(screen_texture, screen_width, screen_height, x, y, hit ? make_float3(0.5f, 0.5f, 0.5f) : skyColorPrepared(ray_dir, sSunDir, sRayleighDensity, sMieDensity)); return; } // TMPEXP
	if (!hit && g_debugView == DEBUG_HEAT_PRIMARY)
	{
		setPixelColor(screen_texture, screen_width, screen_height, x, y, heatColor(steps));
		return;
	}

	if (hit)
	{
		// Every pixel of a voxel gets the same normal, colour, lighting, shadow and fog: all of them
		// come from the voxel (its centre, smoothed normal and size), not from the pixel's hit point.
		// The view-independent part (normal, shadow) is cached per voxel across frames.
		float3 voxelCenter, gridCentre;
		float voxelSize;
		VoxelCentre(g_cascades, hitCascade, hitLod, hitRel, faceNormal, voxelCenter, gridCentre, voxelSize);
		// Absolute voxel index at this voxel size (exact integers, stable as the cascade window slides).
		const double vs = (double)voxelSize;
		const CascadeView& hitView = g_cascades.view[hitCascade];
		const float invVsU = 1.0f / (float)(1 << hitLod);
		const int64_t ix = (hitView.grid_base[0] >> hitLod) + (int64_t)floorf(gridCentre.x * invVsU);
		const int64_t iy = (hitView.grid_base[1] >> hitLod) + (int64_t)floorf(gridCentre.y * invVsU);
		const int64_t iz = (hitView.grid_base[2] >> hitLod) + (int64_t)floorf(gridCentre.z * invVsU);

		float3 voxelNormal;
		bool inShadow;
		uint64_t* slot;
		const uint64_t key = shadeKey(ix, iy, iz, hitCascade, hitLod);
		const uint32_t stamp = dFrameInfo.FrameNumber & 127u;
		int shadeWork = 0;   // occupancy probes + shadow steps of a cache miss (heatmap / stats)
		const float dist = length(voxelCenter);
		const bool cacheHit = shadeCacheFind(key, stamp, voxelNormal, inShadow, slot);
		if (!cacheHit)
		{
			// A neighbourhood that reached chunks without data yet will change once they stream in, and a
			// face-normal fallback depends on the pixel's hit face: neither is cached.
			const int normalState = VoxelNormal(g_cascades, hitCascade, hitLod, gridCentre, voxelNormal, &shadeWork);
			const int normalKind = normalState & 3;
			// Bits 8..11: voxel-size doublings to the coarser neighbour.  A real cliff is taller
			// than one of those voxels; a LOD step is not, and takes the slope of the surface above it.
			const int seamSpan = 1 << ((normalState >> 8) & 15);
			float3 shadeCentre = voxelCenter;
			bool cacheable = normalKind == 1;
			const float vsU = (float)(1 << hitLod);
			const bool seamWall = (normalKind == 0 || (normalState & 4)) &&
				(++shadeWork, VoxelSolidAt(g_cascades, hitCascade, make_float3(gridCentre.x, gridCentre.y + vsU, gridCentre.z)));
			if (seamWall)
			{
				const int limit = min(16, 1 + seamSpan);
				bool found = false;
				int topKind = 0;
				for (int i = 2; i <= limit; ++i)
				{
					const float3 above = make_float3(gridCentre.x, gridCentre.y + (float)i * vsU, gridCentre.z);
					++shadeWork;
					if (VoxelSolidAt(g_cascades, hitCascade, above)) continue;
					const float3 top = make_float3(gridCentre.x, above.y - vsU, gridCentre.z);
					float3 topNormal;
					topKind = VoxelNormal(g_cascades, hitCascade, hitLod, top, topNormal, &shadeWork) & 3;
					if (topKind != 0)
					{
						voxelNormal = topNormal;
						shadeCentre = voxelCenter + make_float3(0.0f, (float)(i - 1) * voxelSize, 0.0f);
						found = true;
					}
					break;
				}
				if (found) cacheable = topKind == 1;
				else if (normalKind == 0)
				{
					voxelNormal = faceNormal;
					cacheable = false;
				}
			}
			else if (normalKind == 0)
			{
				voxelNormal = faceNormal;
				cacheable = false;
			}
			int shadowSteps = 0;
			inShadow = traceVoxelShadow(voxelNormal, shadeCentre, hitCascade, voxelSize, shadowSteps);
			shadeWork += shadowSteps;
			TraceStatAdd(STAT_CACHE_MISSES, 1);
			TraceStatAdd(STAT_SHADOW_STEPS, shadowSteps);
			const uint32_t jitter = (uint32_t)(shadeKey(ix >> 4, iy >> 4, iz >> 4, hitCascade, hitLod) >> 58);
			if (cacheable) shadeCacheStore(slot, key, stamp, jitter, voxelNormal, inShadow);
		}
		if (g_debugView >= DEBUG_HEAT_PRIMARY)
		{
			const float3 c = g_debugView == DEBUG_NORMALS ? voxelNormal * 0.5f + make_float3(0.5f, 0.5f, 0.5f)
			               : (g_debugView == DEBUG_HEAT_SHADING && cacheHit) ? make_float3(0.07f, 0.09f, 0.12f)
			               : heatColor(g_debugView == DEBUG_HEAT_PRIMARY ? steps : shadeWork);
			setPixelColor(screen_texture, screen_width, screen_height, x, y, c);
			return;
		}
		float3 albedo = voxelAlbedo(ix, iy, iz, vs, voxelNormal, dist, sFocal);
		if (g_debugView == DEBUG_LOD)
			albedo = lodTint(hitLod + hitCascade);
		float3 color = shadeWorld(voxelNormal, voxelCenter, inShadow) * albedo;
#if __CUDA_ARCH__ >= 700
		// Neighboring pixels often share a voxel. The lit voxel color does not depend on the pixel.
		{
			const unsigned active = __activemask();
			const unsigned hitPeers = __ballot_sync(active, cacheHit);
			const unsigned match = __match_any_sync(active, static_cast<unsigned>(key))
				& __match_any_sync(active, static_cast<unsigned>(key >> 32))
				& hitPeers;
			if (cacheHit)
			{
				const int leader = __ffs(static_cast<int>(match)) - 1;
				color.x = __shfl_sync(match, color.x, leader);
				color.y = __shfl_sync(match, color.y, leader);
				color.z = __shfl_sync(match, color.z, leader);
			}
		}
#endif
		float3 voxelPos = voxelCenter;
		voxelPos.x += camWorld.x;
		voxelPos.y += camWorld.y;
		voxelPos.z += camWorld.z;


		const float3 transmittance =
			heightFogTransmittance(
				camWorld.y,
				voxelPos.y,
				dist,
				sFogDensityT
			);

		const float3 inScattering =
			atmosphericInScattering(
				ray_dir,
				camWorld.y,
				voxelPos.y,
				dist,
				sSunDir,
				sSunAirMass
			);


		float3 t;

		float3 finalColor = color * transmittance + inScattering;

		float3 sky = skyColorPrepared(ray_dir, sSunDir, sRayleighDensity, sMieDensity) + sunDisk(ray_dir, sSunDir);

		float mix = heightFog(camWorld.y, voxelPos.y, dist * 0.5f, sFogDensity);
		mix = powf(mix, 5.0f);

		t.x = lerp(finalColor.x, sky.x, mix);
		t.y = lerp(finalColor.y, sky.y, mix);
		t.z = lerp(finalColor.z, sky.z, mix);

		finalColor = t;

		setPixelColor(screen_texture, screen_width, screen_height, x, y, finalColor);
	}
	else
	{
		float3 color = skyColorPrepared(ray_dir, sSunDir, sRayleighDensity, sMieDensity) + sunDisk(ray_dir, sSunDir);
		setPixelColor(screen_texture, screen_width, screen_height, x, y, color);
	}
}

// Per-frame device constants.  cudaMemcpyToSymbol is synchronous and waits for the previous
// kernel; the async copy reads these pinned snapshots, so the CPU can queue the frame without
// stalling, and the snapshot is not overwritten until that copy's event has completed.
struct PinnedFrameSnap {
	CascadeTable table;
	RenderParams frame;
};
static PinnedFrameSnap* g_frameSnap = nullptr;
static cudaEvent_t g_frameSnapEvent[3] = {};
static int g_frameSnapSlot = 0;
static int g_frameSnapUsed = 0;

static void PublishFrameConstants(const CascadeTable& table, cudaStream_t stream)
{
	if (!g_frameSnap)
	{
		CUDA_SAFE_CALL(cudaMallocHost(reinterpret_cast<void**>(&g_frameSnap), sizeof(PinnedFrameSnap) * 3));
		for (int i = 0; i < 3; ++i)
			CUDA_SAFE_CALL(cudaEventCreateWithFlags(&g_frameSnapEvent[i], cudaEventDisableTiming));
	}
	const int slot = g_frameSnapSlot;
	if ((g_frameSnapUsed & (1 << slot)) != 0)
		CUDA_SAFE_CALL(cudaEventSynchronize(g_frameSnapEvent[slot]));
	g_frameSnap[slot].table = table;
	g_frameSnap[slot].frame = hFrameInfo;
	CUDA_SAFE_CALL(cudaMemcpyToSymbolAsync(g_cascades, &g_frameSnap[slot].table, sizeof(CascadeTable), 0, cudaMemcpyHostToDevice, stream));
	CUDA_SAFE_CALL(cudaMemcpyToSymbolAsync(dFrameInfo, &g_frameSnap[slot].frame, sizeof(RenderParams), 0, cudaMemcpyHostToDevice, stream));
	CUDA_SAFE_CALL(cudaEventRecord(g_frameSnapEvent[slot], stream));
	g_frameSnapUsed |= 1 << slot;
	g_frameSnapSlot = (slot + 1) % 3;
}

void Graphics::RenderScreenCascades(const CascadeTable& table, uint32_t screen_width, uint32_t screen_height,
	void* d_screen_texture, double3 camera_world,
	float3 camera_fwd, float3 camera_up, float3 camera_right, cudaStream_t stream)
{
	hFrameInfo.Resolution = make_uint2(screen_width, screen_height);
	if (!hShadeCache)
	{
		CUDA_SAFE_CALL(cudaMalloc(&hShadeCache, sizeof(uint64_t) << kShadeCacheLog2));
		CUDA_SAFE_CALL(cudaMemset(hShadeCache, 0, sizeof(uint64_t) << kShadeCacheLog2));
		GetGlobalRegistry().set("g_shadeCache", hShadeCache);
	}
	hFrameInfo.FrameNumber++;
	PublishFrameConstants(table, stream);

	uint32_t dispatch_h = screen_height;
	if (ENABLE_CHECKERBOARD_RENDER) dispatch_h = (screen_height + 1u) >> 1;

	dim3 blockSize(16, 16, 1);
	dim3 numBlocks((screen_width  + blockSize.x - 1) / blockSize.x,
	               (dispatch_h   + blockSize.y - 1) / blockSize.y, 1);

	screenDispatchCascades<<<numBlocks, blockSize, 0, stream>>>(
		camera_fwd, camera_up, camera_right, d_screen_texture, camera_world);
}

void Graphics::SetDebugView(int mode)
{
	GetGlobalRegistry().set("g_debugView", mode);
}

void Graphics::SetTraceStats(bool enabled)
{
	GetGlobalRegistry().set("g_traceStatsOn", enabled ? 1 : 0);
}

void Graphics::ResetTraceStats()
{
	static const unsigned long long zero[TRACE_STAT_STRIPES * STAT_COUNT] = {};
	CUDA_SAFE_CALL(cudaMemcpyToSymbol(g_traceStats, zero, sizeof(zero)));
}

void Graphics::ReadTraceStats(unsigned long long out[STAT_COUNT])
{
	static unsigned long long all[TRACE_STAT_STRIPES * STAT_COUNT];
	CUDA_SAFE_CALL(cudaMemcpyFromSymbol(all, g_traceStats, sizeof(all)));
	for (int s = 0; s < STAT_COUNT; ++s) out[s] = 0;
	for (int i = 0; i < TRACE_STAT_STRIPES * STAT_COUNT; ++i) out[i % STAT_COUNT] += all[i];
}

void Graphics::SetEnvironment(const Environment& env_v)
{
	static Environment previous{};
	static bool havePrevious = false;
	const float dirDot = previous.LightDirection.x * env_v.LightDirection.x
		+ previous.LightDirection.y * env_v.LightDirection.y
		+ previous.LightDirection.z * env_v.LightDirection.z;
	const bool lightMoved = !havePrevious || dirDot < 0.9996f;
	GetGlobalRegistry().set("g_env", env_v);
	previous = env_v;
	havePrevious = true;
	// Cached shadows belong to the old light. Skip the 128 MB clear when the sun barely moved.
	if (lightMoved && hShadeCache) CUDA_SAFE_CALL(cudaMemset(hShadeCache, 0, sizeof(uint64_t) << kShadeCacheLog2));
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

// Same translation unit as the cascade kernel so the tracer can be inlined into it.
// VolumeRaytracer.cu is not compiled on its own.
#include "VolumeRaytracer.cu"
