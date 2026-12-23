#include "PostProcess.cuh"
#include "Renderer.cuh"
#include "helper_math.h"
#include <cstring>

using namespace GPUDDA;
using namespace GPUDDA::Graphics;

namespace
{
	constexpr float kEdgeThreshold    = 0.125f;   // minimum local contrast to treat a pixel as an edge
	constexpr float kEdgeThresholdMin = 0.0312f;  // ignore edges in very dark areas
	constexpr float kSubpixelQuality  = 0.75f;
	constexpr int   kSearchSteps      = 12;

	// BGRA16u is 8 bytes. Loading it as four uint16s strides 8 bytes per thread and
	// delivers 8 useful bytes per 32-byte sector. A uint2 load/store is fully coalesced.
	__device__ __forceinline__ uint2 packPixel(BGRA16u c)
	{
		uint2 v;
		v.x = static_cast<uint32_t>(c.b) | (static_cast<uint32_t>(c.g) << 16);
		v.y = static_cast<uint32_t>(c.r) | (static_cast<uint32_t>(c.a) << 16);
		return v;
	}

	__device__ __forceinline__ BGRA16u unpackPixel(uint2 v)
	{
		BGRA16u c;
		c.b = static_cast<uint16_t>(v.x);
		c.g = static_cast<uint16_t>(v.x >> 16);
		c.r = static_cast<uint16_t>(v.y);
		c.a = static_cast<uint16_t>(v.y >> 16);
		return c;
	}

	__device__ __forceinline__ uint2 loadPacked(const BGRA16u* p, int i)
	{
		return __ldg(reinterpret_cast<const uint2*>(p) + i);
	}

	__device__ __forceinline__ void storePacked(BGRA16u* p, int i, BGRA16u c)
	{
		reinterpret_cast<uint2*>(p)[i] = packPixel(c);
	}

	__device__ __forceinline__ float3 packedRGB(uint2 v)
	{
		return make_float3(
			BGRA16u::to_float(static_cast<uint16_t>(v.y)),
			BGRA16u::to_float(static_cast<uint16_t>(v.x >> 16)),
			BGRA16u::to_float(static_cast<uint16_t>(v.x)));
	}

	__device__ __forceinline__ float3 loadRGB(const BGRA16u* p, int w, int h, int x, int y)
	{
		x = min(max(x, 0), w - 1);
		y = min(max(y, 0), h - 1);
		return packedRGB(loadPacked(p, y * w + x));
	}

	__device__ __forceinline__ float luma(float3 c)
	{
		return sqrtf(fmaxf(dot(c, make_float3(0.299f, 0.587f, 0.114f)), 0.0f));
	}

	__device__ __forceinline__ float lumaAt(const BGRA16u* p, int w, int h, int x, int y)
	{
		return luma(loadRGB(p, w, h, x, y));
	}

	__device__ __forceinline__ float3 sampleBilinear(const BGRA16u* p, int w, int h, float fx, float fy)
	{
		fx -= 0.5f; fy -= 0.5f;
		const int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
		const float tx = fx - x0, ty = fy - y0;
		const float3 a = lerp(loadRGB(p, w, h, x0, y0),     loadRGB(p, w, h, x0 + 1, y0),     tx);
		const float3 b = lerp(loadRGB(p, w, h, x0, y0 + 1), loadRGB(p, w, h, x0 + 1, y0 + 1), tx);
		return lerp(a, b, ty);
	}

	constexpr int kFxaaBlock = 16;
	constexpr int kFxaaTile = kFxaaBlock + 2;

	__global__ void fxaaKernel(const BGRA16u* __restrict__ src, BGRA16u* __restrict__ dst, int w, int h)
	{
		const int x = blockIdx.x * blockDim.x + threadIdx.x;
		const int y = blockIdx.y * blockDim.y + threadIdx.y;

		__shared__ uint2 tile[kFxaaTile][kFxaaTile];
		const int lx = static_cast<int>(threadIdx.x);
		const int ly = static_cast<int>(threadIdx.y);
		for (int i = ly * kFxaaBlock + lx; i < kFxaaTile * kFxaaTile; i += kFxaaBlock * kFxaaBlock)
		{
			const int tx = i % kFxaaTile;
			const int ty = i / kFxaaTile;
			int gx = blockIdx.x * kFxaaBlock + tx - 1;
			int gy = blockIdx.y * kFxaaBlock + ty - 1;
			gx = min(max(gx, 0), w - 1);
			gy = min(max(gy, 0), h - 1);
			tile[ty][tx] = loadPacked(src, gy * w + gx);
		}
		__syncthreads();

		if (x >= w || y >= h) return;

		const int cx = lx + 1;
		const int cy = ly + 1;
		const uint2 packedM = tile[cy][cx];
		const float lM = luma(packedRGB(packedM));
		const float lN = luma(packedRGB(tile[cy - 1][cx]));
		const float lS = luma(packedRGB(tile[cy + 1][cx]));
		const float lW = luma(packedRGB(tile[cy][cx - 1]));
		const float lE = luma(packedRGB(tile[cy][cx + 1]));

		const float lMax = fmaxf(lM, fmaxf(fmaxf(lN, lS), fmaxf(lW, lE)));
		const float lMin = fminf(lM, fminf(fminf(lN, lS), fminf(lW, lE)));
		const float range = lMax - lMin;

		if (range < fmaxf(kEdgeThresholdMin, lMax * kEdgeThreshold))
		{
			storePacked(dst, y * w + x, unpackPixel(packedM));
			return;
		}

		const float lNW = luma(packedRGB(tile[cy - 1][cx - 1]));
		const float lNE = luma(packedRGB(tile[cy - 1][cx + 1]));
		const float lSW = luma(packedRGB(tile[cy + 1][cx - 1]));
		const float lSE = luma(packedRGB(tile[cy + 1][cx + 1]));

		// Sub-pixel aliasing: how much the centre differs from its neighbourhood average.
		const float lAvg = (2.0f * (lN + lS + lW + lE) + lNW + lNE + lSW + lSE) * (1.0f / 12.0f);
		float subpix = clamp(fabsf(lAvg - lM) / range, 0.0f, 1.0f);
		subpix = (-2.0f * subpix + 3.0f) * subpix * subpix;
		subpix = subpix * subpix * kSubpixelQuality;

		// Edge orientation.
		const float edgeH = fabsf(lNW - 2.0f * lN + lNE) + 2.0f * fabsf(lW - 2.0f * lM + lE) + fabsf(lSW - 2.0f * lS + lSE);
		const float edgeV = fabsf(lNW - 2.0f * lW + lSW) + 2.0f * fabsf(lN - 2.0f * lM + lS) + fabsf(lNE - 2.0f * lE + lSE);
		const bool horizontal = edgeH >= edgeV;

		// Pick the side of the edge with the steeper gradient.
		const float l1 = horizontal ? lN : lW;
		const float l2 = horizontal ? lS : lE;
		const float g1 = l1 - lM, g2 = l2 - lM;
		const bool firstSteeper = fabsf(g1) >= fabsf(g2);
		const float gradScaled = 0.25f * fmaxf(fabsf(g1), fabsf(g2));
		const float stepSign = firstSteeper ? -1.0f : 1.0f;
		const float lOpposite = firstSteeper ? l1 : l2;
		const float lLocalAvg = 0.5f * (lOpposite + lM);

		// Work in pixel units; the edge lies half a pixel towards the steeper side.
		float px = x + 0.5f, py = y + 0.5f;
		if (horizontal) py += 0.5f * stepSign; else px += 0.5f * stepSign;
		const float2 along = horizontal ? make_float2(1.0f, 0.0f) : make_float2(0.0f, 1.0f);

		float endP = 0.0f, endN = 0.0f;
		bool doneP = false, doneN = false;
		float dP = 0.0f, dN = 0.0f;
		for (int i = 1; i <= kSearchSteps && !(doneP && doneN); ++i)
		{
			if (!doneP)
			{
				dP = (float)i;
				endP = luma(sampleBilinear(src, w, h, px + along.x * dP, py + along.y * dP)) - lLocalAvg;
				doneP = fabsf(endP) >= gradScaled;
			}
			if (!doneN)
			{
				dN = (float)i;
				endN = luma(sampleBilinear(src, w, h, px - along.x * dN, py - along.y * dN)) - lLocalAvg;
				doneN = fabsf(endN) >= gradScaled;
			}
		}

		const bool centreSmaller = (lM - lLocalAvg) < 0.0f;
		const bool goodP = ((endP < 0.0f) != centreSmaller);
		const bool goodN = ((endN < 0.0f) != centreSmaller);
		const bool closerP = dP < dN;
		const float dist = closerP ? dP : dN;
		const bool good = closerP ? goodP : goodN;
		const float edgeLen = dP + dN;
		float pixelOffset = good ? (-dist / edgeLen + 0.5f) : 0.0f;

		const float finalOffset = fmaxf(pixelOffset, subpix);
		float sx = x + 0.5f, sy = y + 0.5f;
		if (horizontal) sy += finalOffset * stepSign; else sx += finalOffset * stepSign;

		const float3 c = sampleBilinear(src, w, h, sx, sy);
		BGRA16u o;
		o.r = BGRA16u::from_float(c.x);
		o.g = BGRA16u::from_float(c.y);
		o.b = BGRA16u::from_float(c.z);
		o.a = unpackPixel(packedM).a;
		storePacked(dst, y * w + x, o);
	}

	__device__ float3 linearToSRGB(float3 color);

	__device__ uchar4 toPresentRgba8(const BGRA16u* src, int w, int x, int y)
	{
		float3 c = packedRGB(loadPacked(src, y * w + x));
		c.x = clamp(c.x, 0.0f, 1.0f);
		c.y = clamp(c.y, 0.0f, 1.0f);
		c.z = clamp(c.z, 0.0f, 1.0f);
		c = linearToSRGB(c);
		return make_uchar4(
			static_cast<unsigned char>(c.x * 255.0f),
			static_cast<unsigned char>(c.y * 255.0f),
			static_cast<unsigned char>(c.z * 255.0f),
			255);
	}

	__global__ void presentKernel(const BGRA16u* __restrict__ src, cudaSurfaceObject_t dst, int w, int h)
	{
		const int x = blockIdx.x * blockDim.x + threadIdx.x;
		const int y = blockIdx.y * blockDim.y + threadIdx.y;
		if (x >= w || y >= h) return;
		// Write to the surface as uchar4 (RGBA8, matching the GL_RGBA8 present texture).
		surf2Dwrite(toPresentRgba8(src, w, x, y), dst, x * (int)sizeof(uchar4), y);
	}

	__global__ void convertRgba8Kernel(const BGRA16u* __restrict__ src, uchar4* __restrict__ dst, int w, int h)
	{
		const int x = blockIdx.x * blockDim.x + threadIdx.x;
		const int y = blockIdx.y * blockDim.y + threadIdx.y;
		if (x >= w || y >= h) return;
		dst[y * w + x] = toPresentRgba8(src, w, x, y);
	}
}

void GPUDDA::Graphics::PresentToSurface(const void* bgra, cudaSurfaceObject_t surface, uint32_t width, uint32_t height,
	cudaStream_t stream)
{
	const dim3 block(32, 8, 1);
	const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y, 1);
	presentKernel<<<grid, block, 0, stream>>>(static_cast<const BGRA16u*>(bgra), surface, (int)width, (int)height);
}

void GPUDDA::Graphics::ConvertToRgba8(const void* bgra, void* rgba8, uint32_t width, uint32_t height,
	cudaStream_t stream)
{
	const dim3 block(32, 8, 1);
	const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y, 1);
	convertRgba8Kernel<<<grid, block, 0, stream>>>(
		static_cast<const BGRA16u*>(bgra), static_cast<uchar4*>(rgba8), (int)width, (int)height);
}


namespace {

	__device__ float3 linearToSRGB(float3 color)
	{
		const float3 low = color * 12.92f;

		const float3 high =
			1.055f * make_float3(
				powf(fmaxf(color.x, 0.0f), 1.0f / 2.4f),
				powf(fmaxf(color.y, 0.0f), 1.0f / 2.4f),
				powf(fmaxf(color.z, 0.0f), 1.0f / 2.4f)
			) - make_float3(0.055f);

		return make_float3(
			color.x <= 0.0031308f ? low.x : high.x,
			color.y <= 0.0031308f ? low.y : high.y,
			color.z <= 0.0031308f ? low.z : high.z
		);
	}

	__device__ __forceinline__ float3 ACESRRTAndODTFit(float3 v)
	{
		const float3 a = make_float3(
			v.x * (v.x + 0.0245786f) - 0.000090537f,
			v.y * (v.y + 0.0245786f) - 0.000090537f,
			v.z * (v.z + 0.0245786f) - 0.000090537f
		);

		const float3 b = make_float3(
			v.x * (0.983729f * v.x + 0.4329510f) + 0.238081f,
			v.y * (0.983729f * v.y + 0.4329510f) + 0.238081f,
			v.z * (0.983729f * v.z + 0.4329510f) + 0.238081f
		);

		return make_float3(
			a.x / b.x,
			a.y / b.y,
			a.z / b.z
		);
	}

	__device__ __forceinline__ float3 ACESFitted(float3 color)
	{
		// Input: Linear sRGB / Rec.709.

		// ---------------------------------------------------------
		// 1. sRGB -> XYZ -> D65 to D60 -> AP1 -> RRT saturation
		// ---------------------------------------------------------

		color = make_float3(
			0.59719f * color.x + 0.35458f * color.y + 0.04823f * color.z,
			0.07600f * color.x + 0.90834f * color.y + 0.01566f * color.z,
			0.02840f * color.x + 0.13383f * color.y + 0.83777f * color.z
		);

		// ---------------------------------------------------------
		// 2. Approximate ACES RRT + ODT tone scale
		// ---------------------------------------------------------

		color = ACESRRTAndODTFit(color);

		// ---------------------------------------------------------
		// 3. ODT saturation -> XYZ -> D60 to D65 -> sRGB
		// ---------------------------------------------------------

		color = make_float3(
			1.60475f * color.x - 0.53108f * color.y - 0.07367f * color.z,
			-0.10208f * color.x + 1.10813f * color.y - 0.00605f * color.z,
			-0.00327f * color.x - 0.07276f * color.y + 1.07602f * color.z
		);

		// ---------------------------------------------------------
		// 4. Display gamut clipping
		// ---------------------------------------------------------

		return make_float3(
			fminf(fmaxf(color.x, 0.0f), 1.0f),
			fminf(fmaxf(color.y, 0.0f), 1.0f),
			fminf(fmaxf(color.z, 0.0f), 1.0f)
		);
	}

	__device__ float3 agxInset(float3 c)
	{
		return make_float3(
			0.8566271533f * c.x +
			0.0951212405f * c.y +
			0.0482516061f * c.z,

			0.1373189729f * c.x +
			0.7612419906f * c.y +
			0.1014390365f * c.z,

			0.1118982130f * c.x +
			0.0767994186f * c.y +
			0.8113023684f * c.z
		);
	}

	__device__ float3 agxOutset(float3 c)
	{
		return make_float3(
			1.1271005818f * c.x
			- 0.1106066431f * c.y
			- 0.0164939387f * c.z,

			-0.1413297635f * c.x
			+ 1.1578237022f * c.y
			- 0.0164939387f * c.z,

			-0.1413297635f * c.x
			- 0.1106066431f * c.y
			+ 1.2519364066f * c.z
		);
	}

	__device__ float agxSigmoid(float x)
	{
		const float x2 = x * x;
		const float x3 = x2 * x;
		const float x4 = x2 * x2;
		const float x5 = x4 * x;
		const float x6 = x3 * x3;

		return
			15.5f * x6
			- 40.14f * x5
			+ 31.96f * x4
			- 6.868f * x3
			+ 0.4298f * x2
			+ 0.1191f * x
			- 0.00232f;
	}

	__device__ float3 agxPunchy(float3 color)
	{
		// Luminance before grading.
		const float luma =
			0.2126f * color.x +
			0.7152f * color.y +
			0.0722f * color.z;

		// Contrast adjustment.
		const float3 graded = make_float3(
			powf(fmaxf(color.x, 0.0f), 1.35f),
			powf(fmaxf(color.y, 0.0f), 1.35f),
			powf(fmaxf(color.z, 0.0f), 1.35f)
		);

		// Saturation adjustment.
		constexpr float saturation = 1.4f;

		return make_float3(
			luma + saturation * (graded.x - luma),
			luma + saturation * (graded.y - luma),
			luma + saturation * (graded.z - luma)
		);
	}

	__device__ float3 AgX(float3 color)
	{
		// Linear sRGB -> Linear Rec.2020
		color = make_float3(
			0.627404f * color.x + 0.329283f * color.y + 0.043313f * color.z,
			0.069097f * color.x + 0.919540f * color.y + 0.011362f * color.z,
			0.016391f * color.x + 0.088013f * color.y + 0.895595f * color.z
		);

		// AgX input transform.
		color = agxInset(color);

		// Logarithmic encoding.
		constexpr float minEV = -12.47393f;
		constexpr float maxEV = 4.026069f;
		constexpr float invRange = 1.0f / (maxEV - minEV);

		color.x = log2f(fmaxf(color.x, 1e-10f));
		color.y = log2f(fmaxf(color.y, 1e-10f));
		color.z = log2f(fmaxf(color.z, 1e-10f));

		color.x = clamp((color.x - minEV) * invRange, 0.0f, 1.0f);
		color.y = clamp((color.y - minEV) * invRange, 0.0f, 1.0f);
		color.z = clamp((color.z - minEV) * invRange, 0.0f, 1.0f);

		// AgX contrast sigmoid.
		color = make_float3(
			agxSigmoid(color.x),
			agxSigmoid(color.y),
			agxSigmoid(color.z)
		);

		// AgX Punchy look.
		color = agxPunchy(color);

		// AgX output transform.
		color = agxOutset(color);

		// Linearize AgX's intermediate 2.2-gamma encoding.
		color.x = powf(fmaxf(color.x, 0.0f), 2.2f);
		color.y = powf(fmaxf(color.y, 0.0f), 2.2f);
		color.z = powf(fmaxf(color.z, 0.0f), 2.2f);

		// Linear Rec.2020 -> Linear sRGB.
		color = make_float3(
			1.660491f * color.x - 0.587641f * color.y - 0.072850f * color.z,
			-0.124550f * color.x + 1.132900f * color.y - 0.008349f * color.z,
			-0.018151f * color.x - 0.100579f * color.y + 1.118730f * color.z
		);

		// Display gamut clipping.
		return make_float3(
			clamp(color.x, 0.0f, 1.0f),
			clamp(color.y, 0.0f, 1.0f),
			clamp(color.z, 0.0f, 1.0f)
		);
	}

	__device__ float test_ramp(float y) {
		return lerp(0, 100.0f, y);
	}

	__global__ void toneMappingKernel(
		const BGRA16u* __restrict__ src,
		BGRA16u* __restrict__ dst,
		int w,
		int h)
	{
		const int x = blockIdx.x * blockDim.x + threadIdx.x;
		const int y = blockIdx.y * blockDim.y + threadIdx.y;

		if (x >= w || y >= h)
			return;

		const BGRA16u c = unpackPixel(loadPacked(src, y * w + x));

		// Linear HDR input.
		float3 color = c.to_float3();

#ifdef DEBUG_TONEMAP

		// Filmic tonemapping.
		float3 mapped = color;
		if (x < 0.33f * w) {
			float xw = 0.33f * w;
			float tx = (float)x / xw;
			float v = test_ramp((float)y / h);
			if (tx < 0.33f) {
				color = make_float3(v, 0, 0);
			}
			else if(tx < 0.66f) {
				color = make_float3(0, v, 0);
			}
			else {
				color = make_float3(0, 0, v);
			}
			color = color / (color + make_float3(1.0f));
			//color *= exp2f(-1.0f);
			mapped = color;
		}
		else if(x < 0.66f * w) {
			float xw = 0.33f * w;
			float tx = (float)(x - 0.33f * w) / xw;
			float v = test_ramp((float)y / h);
			if (tx < 0.33f) {
				color = make_float3(v, 0, 0);
			}
			else if (tx < 0.66f) {
				color = make_float3(0, v, 0);
			}
			else {
				color = make_float3(0, 0, v);
			}
			//color *= exp2f(-1.0f);
			mapped = AgX(color);
		}
		else{
			float xw = 0.33f * w;
			float tx = (float)(x - 0.66f * w) / xw;
			float v = test_ramp((float)y / h);
			if (tx < 0.33f) {
				color = make_float3(v, 0, 0);
			}
			else if (tx < 0.66f) {
				color = make_float3(0, v, 0);
			}
			else {
				color = make_float3(0, 0, v);
			}
			//color *= exp2f(-1.0f);
			mapped = ACESFitted(color);
		}

#else
		color *= exp2f(-1.5f);
		float3 mapped = AgX(color);
#endif

		BGRA16u o;
		o.r = BGRA16u::from_float(mapped.x);
		o.g = BGRA16u::from_float(mapped.y);
		o.b = BGRA16u::from_float(mapped.z);
		o.a = c.a;

		storePacked(dst, y * w + x, o);
	}

}

__device__ float3 GPUDDA::Graphics::TonemapAgX(float3 hdr)
{
	hdr *= exp2f(-1.5f);
	return AgX(hdr);
}

void FXAAPass::Apply(const void* src, void* dst, uint32_t width, uint32_t height, cudaStream_t stream)
{
	const dim3 block(16, 16, 1);
	const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y, 1);
	fxaaKernel<<<grid, block, 0, stream>>>(
		static_cast<const BGRA16u*>(src), static_cast<BGRA16u*>(dst), (int)width, (int)height);
}

void ToneMappingPass::Apply(const void* src, void* dst, uint32_t width, uint32_t height, cudaStream_t stream)
{
	const dim3 block(32, 8, 1);
	const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y, 1);
	toneMappingKernel<<<grid, block, 0, stream>>>(
		static_cast<const BGRA16u*>(src), static_cast<BGRA16u*>(dst), (int)width, (int)height);
}

PostProcessor::~PostProcessor()
{
	for (void* b : m_buffers) if (b) cudaFree(b);
}

PostProcessPass* PostProcessor::AddPass(std::unique_ptr<PostProcessPass> pass)
{
	m_passes.push_back(std::move(pass));
	auto ret_pass = m_passes.back().get();
	//sort passes by priority so that lower priority passes run first
	std::sort(m_passes.begin(), m_passes.end(), [](const auto& a, const auto& b) {
		return a->get_priority() < b->get_priority();
	});
	return ret_pass;
}

PostProcessPass* PostProcessor::FindPass(const std::string& name)
{
	for (auto& p : m_passes) if (name == p->Name()) return p.get();
	return nullptr;
}

void PostProcessor::Resize(uint32_t width, uint32_t height)
{
	const size_t bytes = (size_t)width * height * sizeof(BGRA16u);
	if (bytes == m_bytes) return;
	for (void*& b : m_buffers)
	{
		if (b) cudaFree(b);
		b = nullptr;
		CUDA_SAFE_CALL(cudaMalloc(&b, bytes));
	}
	m_bytes = bytes;
}

const void* PostProcessor::Run(const void* input, uint32_t width, uint32_t height, cudaStream_t stream,
	void* output)
{
	bool bloomOn = false;
	bool tonemapOn = false;
	for (auto& p : m_passes)
	{
		if (!p->enabled) continue;
		if (p->CanFuseTonemap()) bloomOn = true;
		if (std::strcmp(p->Name(), "ToneMapping") == 0) tonemapOn = true;
	}
	const bool fuseTonemap = bloomOn && tonemapOn;

	int enabledCount = 0;
	for (auto& p : m_passes)
	{
		if (!p->enabled) continue;
		if (fuseTonemap && std::strcmp(p->Name(), "ToneMapping") == 0) continue;
		++enabledCount;
	}
	if (enabledCount == 0)
	{
		if (output && output != input)
		{
			CUDA_SAFE_CALL(cudaMemcpyAsync(output, input, (size_t)width * height * sizeof(BGRA16u),
				cudaMemcpyDeviceToDevice, stream));
			return output;
		}
		return input;
	}

	Resize(width, height);
	const void* cur = input;
	int remaining = enabledCount;
	int next = 0;
	for (auto& p : m_passes)
	{
		if (!p->enabled) continue;
		if (fuseTonemap && std::strcmp(p->Name(), "ToneMapping") == 0) continue;
		if (std::strcmp(p->Name(), "Bloom") == 0) p->SetFusedTonemap(fuseTonemap);
		--remaining;
		void* dst = (remaining == 0 && output) ? output : m_buffers[next];
		p->Apply(cur, dst, width, height, stream);
		cur = dst;
		if (dst != output) next ^= 1;
	}
	return cur;
}
