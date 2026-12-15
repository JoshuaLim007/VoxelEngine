#include "PostProcess.cuh"
#include "Renderer.cuh"
#include "helper_math.h"

using namespace GPUDDA;
using namespace GPUDDA::Graphics;

namespace
{
	constexpr float kEdgeThreshold    = 0.125f;   // minimum local contrast to treat a pixel as an edge
	constexpr float kEdgeThresholdMin = 0.0312f;  // ignore edges in very dark areas
	constexpr float kSubpixelQuality  = 0.75f;
	constexpr int   kSearchSteps      = 12;

	__device__ __forceinline__ float3 loadRGB(const BGRA8888* p, int w, int h, int x, int y)
	{
		x = min(max(x, 0), w - 1);
		y = min(max(y, 0), h - 1);
		const BGRA8888 c = p[y * w + x];
		return make_float3(c.r, c.g, c.b) * (1.0f / 255.0f);
	}

	__device__ __forceinline__ float luma(float3 c)
	{
		return sqrtf(fmaxf(dot(c, make_float3(0.299f, 0.587f, 0.114f)), 0.0f));
	}

	__device__ __forceinline__ float lumaAt(const BGRA8888* p, int w, int h, int x, int y)
	{
		return luma(loadRGB(p, w, h, x, y));
	}

	__device__ __forceinline__ float3 sampleBilinear(const BGRA8888* p, int w, int h, float fx, float fy)
	{
		fx -= 0.5f; fy -= 0.5f;
		const int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
		const float tx = fx - x0, ty = fy - y0;
		const float3 a = lerp(loadRGB(p, w, h, x0, y0),     loadRGB(p, w, h, x0 + 1, y0),     tx);
		const float3 b = lerp(loadRGB(p, w, h, x0, y0 + 1), loadRGB(p, w, h, x0 + 1, y0 + 1), tx);
		return lerp(a, b, ty);
	}

	__global__ void fxaaKernel(const BGRA8888* src, BGRA8888* dst, int w, int h)
	{
		const int x = blockIdx.x * blockDim.x + threadIdx.x;
		const int y = blockIdx.y * blockDim.y + threadIdx.y;
		if (x >= w || y >= h) return;

		const float lM = lumaAt(src, w, h, x, y);
		const float lN = lumaAt(src, w, h, x, y - 1);
		const float lS = lumaAt(src, w, h, x, y + 1);
		const float lW = lumaAt(src, w, h, x - 1, y);
		const float lE = lumaAt(src, w, h, x + 1, y);

		const float lMax = fmaxf(lM, fmaxf(fmaxf(lN, lS), fmaxf(lW, lE)));
		const float lMin = fminf(lM, fminf(fminf(lN, lS), fminf(lW, lE)));
		const float range = lMax - lMin;

		if (range < fmaxf(kEdgeThresholdMin, lMax * kEdgeThreshold))
		{
			dst[y * w + x] = src[y * w + x];
			return;
		}

		const float lNW = lumaAt(src, w, h, x - 1, y - 1);
		const float lNE = lumaAt(src, w, h, x + 1, y - 1);
		const float lSW = lumaAt(src, w, h, x - 1, y + 1);
		const float lSE = lumaAt(src, w, h, x + 1, y + 1);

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
		BGRA8888 o;
		o.r = (uint8_t)(clamp(c.x, 0.0f, 1.0f) * 255.0f + 0.5f);
		o.g = (uint8_t)(clamp(c.y, 0.0f, 1.0f) * 255.0f + 0.5f);
		o.b = (uint8_t)(clamp(c.z, 0.0f, 1.0f) * 255.0f + 0.5f);
		o.a = src[y * w + x].a;
		dst[y * w + x] = o;
	}

	__global__ void presentKernel(const BGRA8888* src, cudaSurfaceObject_t dst, int w, int h)
	{
		const int x = blockIdx.x * blockDim.x + threadIdx.x;
		const int y = blockIdx.y * blockDim.y + threadIdx.y;
		if (x >= w || y >= h) return;
		const BGRA8888 c = src[y * w + x];
		surf2Dwrite(make_uchar4(c.r, c.g, c.b, 255), dst, x * (int)sizeof(uchar4), y);
	}
}

void GPUDDA::Graphics::PresentToSurface(const void* bgra, cudaSurfaceObject_t surface, uint32_t width, uint32_t height,
	cudaStream_t stream)
{
	const dim3 block(32, 8, 1);
	const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y, 1);
	presentKernel<<<grid, block, 0, stream>>>(static_cast<const BGRA8888*>(bgra), surface, (int)width, (int)height);
}

void FXAAPass::Apply(const void* src, void* dst, uint32_t width, uint32_t height, cudaStream_t stream)
{
	const dim3 block(16, 16, 1);
	const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y, 1);
	fxaaKernel<<<grid, block, 0, stream>>>(
		static_cast<const BGRA8888*>(src), static_cast<BGRA8888*>(dst), (int)width, (int)height);
}

PostProcessor::~PostProcessor()
{
	for (void* b : m_buffers) if (b) cudaFree(b);
}

PostProcessPass* PostProcessor::AddPass(std::unique_ptr<PostProcessPass> pass)
{
	m_passes.push_back(std::move(pass));
	return m_passes.back().get();
}

PostProcessPass* PostProcessor::FindPass(const std::string& name)
{
	for (auto& p : m_passes) if (name == p->Name()) return p.get();
	return nullptr;
}

void PostProcessor::Resize(uint32_t width, uint32_t height)
{
	const size_t bytes = (size_t)width * height * sizeof(BGRA8888);
	if (bytes == m_bytes) return;
	for (void*& b : m_buffers)
	{
		if (b) cudaFree(b);
		b = nullptr;
		CUDA_SAFE_CALL(cudaMalloc(&b, bytes));
	}
	m_bytes = bytes;
}

const void* PostProcessor::Run(const void* input, uint32_t width, uint32_t height, cudaStream_t stream)
{
	bool any = false;
	for (auto& p : m_passes) any = any || p->enabled;
	if (!any) return input;

	Resize(width, height);
	const void* cur = input;
	int next = 0;
	for (auto& p : m_passes)
	{
		if (!p->enabled) continue;
		p->Apply(cur, m_buffers[next], width, height, stream);
		cur = m_buffers[next];
		next ^= 1;
	}
	return cur;
}
