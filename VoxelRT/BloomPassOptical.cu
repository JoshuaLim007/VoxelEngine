#include "BloomPassOptical.cuh"
#include "Renderer.cuh"
#include "helper_math.h"

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

using namespace GPUDDA;
using namespace GPUDDA::Graphics;

namespace
{
    constexpr int kBlurRadiusLimit = 1024.0f;

    void CheckCuda(cudaError_t result, const char* operation)
    {
        if (result != cudaSuccess)
            throw std::runtime_error(
                std::string(operation) + ": " + cudaGetErrorString(result));
    }

    void CheckCufft(cufftResult result, const char* operation)
    {
        if (result != CUFFT_SUCCESS)
            throw std::runtime_error(
                std::string(operation) + ": cuFFT error " +
                std::to_string(static_cast<int>(result)));
    }

#define CUDA_CHECK(expr) CheckCuda((expr), #expr)
#define CUFFT_CHECK(expr) CheckCufft((expr), #expr)

    template<typename T>
    T ClampValue(T value, T lo, T hi)
    {
        return value < lo ? lo : (value > hi ? hi : value);
    }

    int CeilDiv(int x, int d)
    {
        return (x + d - 1) / d;
    }

    int NextFastSize(int value)
    {
        for (int n = value; n < INT_MAX; ++n)
        {
            int r = n;
            const int factors[] = { 2, 3, 5, 7 };

            for (int f : factors)
                while ((r % f) == 0)
                    r /= f;

            if (r == 1)
                return n;
        }

        throw std::runtime_error("Bloom FFT dimensions overflowed.");
    }

    __device__ __forceinline__ float Luminance(float3 c)
    {
        return c.x * 0.2126f +
            c.y * 0.7152f +
            c.z * 0.0722f;
    }

    __device__ __forceinline__ uint2 loadPacked(const BGRA16u* p, size_t i)
    {
        return __ldg(reinterpret_cast<const uint2*>(p) + i);
    }

    __device__ __forceinline__ float3 packedToFloat3(uint2 v)
    {
        BGRA16u c;
        c.b = static_cast<uint16_t>(v.x);
        c.g = static_cast<uint16_t>(v.x >> 16);
        c.r = static_cast<uint16_t>(v.y);
        c.a = static_cast<uint16_t>(v.y >> 16);
        return c.to_float3();
    }

    __device__ __forceinline__ uint16_t packedAlpha(uint2 v)
    {
        return static_cast<uint16_t>(v.y >> 16);
    }

    __device__ __forceinline__ void storePacked(BGRA16u* p, size_t i, BGRA16u c)
    {
        uint2 v;
        v.x = static_cast<uint32_t>(c.b) | (static_cast<uint32_t>(c.g) << 16);
        v.y = static_cast<uint32_t>(c.r) | (static_cast<uint32_t>(c.a) << 16);
        reinterpret_cast<uint2*>(p)[i] = v;
    }

    __device__ __forceinline__ float3 rgb4(float4 v)
    {
        return make_float3(v.x, v.y, v.z);
    }

    __device__ __forceinline__ float4 rgba4(float3 c)
    {
        return make_float4(c.x, c.y, c.z, 0.0f);
    }

    // ------------------------------------------------------------
    // HIGHLIGHT PREFILTER
    // ------------------------------------------------------------

    __device__ __forceinline__ float3 Prefilter(
        float3 color,
        float threshold,
        float knee,
        float boostMin,
        float boostMax,
        float boostMultiplier)
    {
        if (threshold < 0.0f)
            return color;

        const float brightness =
            fmaxf(Luminance(color), 0.0f);

        float contribution = 0.0f;

        if (knee > 1.0e-5f)
        {
            float soft = brightness - threshold + knee;

            soft = fminf(
                fmaxf(soft, 0.0f),
                2.0f * knee);

            soft = (soft * soft) / (4.0f * knee);

            contribution = fmaxf(
                brightness - threshold,
                soft) / fmaxf(brightness, 1.0e-6f);
        }
        else
        {
            contribution = fmaxf(
                brightness - threshold, 0.0f) /
                fmaxf(brightness, 1.0e-6f);
        }

        if (boostMax > boostMin && boostMultiplier > 0.0f)
        {
            const float t = fminf(fmaxf(
                (brightness - boostMin) /
                (boostMax - boostMin), 0.0f), 1.0f);

            contribution *=
                1.0f + t * (boostMultiplier - 1.0f);
        }

        return make_float3(
            color.x * contribution,
            color.y * contribution,
            color.z * contribution);
    }

    // ------------------------------------------------------------
    // FLOAT IMAGE SAMPLING
    // ------------------------------------------------------------

    __device__ __forceinline__ float3 LoadFloat3Clamp(
        const float4* p,
        int w,
        int h,
        int x,
        int y)
    {
        x = min(max(x, 0), w - 1);
        y = min(max(y, 0), h - 1);

        return rgb4(__ldg(p + static_cast<size_t>(y) * w + x));
    }

    __device__ __forceinline__ float3 LoadDirtClamp(
        const float3* p,
        int w,
        int h,
        int x,
        int y)
    {
        x = min(max(x, 0), w - 1);
        y = min(max(y, 0), h - 1);

        return p[static_cast<size_t>(y) * w + x];
    }

    __device__ __forceinline__ float3 SampleFloat3BilinearClamp(
        const float4* p,
        int w,
        int h,
        float pixelCenterX,
        float pixelCenterY)
    {
        const float fx = pixelCenterX - 0.5f;
        const float fy = pixelCenterY - 0.5f;

        const int x0 = static_cast<int>(floorf(fx));
        const int y0 = static_cast<int>(floorf(fy));

        const float tx = fx - x0;
        const float ty = fy - y0;

        const float3 a = LoadFloat3Clamp(
            p, w, h, x0, y0);

        const float3 b = LoadFloat3Clamp(
            p, w, h, x0 + 1, y0);

        const float3 c = LoadFloat3Clamp(
            p, w, h, x0, y0 + 1);

        const float3 d = LoadFloat3Clamp(
            p, w, h, x0 + 1, y0 + 1);

        const float3 top = make_float3(
            a.x + (b.x - a.x) * tx,
            a.y + (b.y - a.y) * tx,
            a.z + (b.z - a.z) * tx);

        const float3 bottom = make_float3(
            c.x + (d.x - c.x) * tx,
            c.y + (d.y - c.y) * tx,
            c.z + (d.z - c.z) * tx);

        return make_float3(
            top.x + (bottom.x - top.x) * ty,
            top.y + (bottom.y - top.y) * ty,
            top.z + (bottom.z - top.z) * ty);
    }

    __device__ __forceinline__ float3 SampleDirtBilinearClamp(
        const float3* p,
        int w,
        int h,
        float pixelCenterX,
        float pixelCenterY)
    {
        const float fx = pixelCenterX - 0.5f;
        const float fy = pixelCenterY - 0.5f;

        const int x0 = static_cast<int>(floorf(fx));
        const int y0 = static_cast<int>(floorf(fy));

        const float tx = fx - x0;
        const float ty = fy - y0;

        const float3 a = LoadDirtClamp(p, w, h, x0, y0);
        const float3 b = LoadDirtClamp(p, w, h, x0 + 1, y0);
        const float3 c = LoadDirtClamp(p, w, h, x0, y0 + 1);
        const float3 d = LoadDirtClamp(p, w, h, x0 + 1, y0 + 1);

        const float3 top = make_float3(
            a.x + (b.x - a.x) * tx,
            a.y + (b.y - a.y) * tx,
            a.z + (b.z - a.z) * tx);

        const float3 bottom = make_float3(
            c.x + (d.x - c.x) * tx,
            c.y + (d.y - c.y) * tx,
            c.z + (d.z - c.z) * tx);

        return make_float3(
            top.x + (bottom.x - top.x) * ty,
            top.y + (bottom.y - top.y) * ty,
            top.z + (bottom.z - top.z) * ty);
    }

    // Zero-border bilinear sampler for convolution output.
    __device__ __forceinline__ float SamplePlaneZero(
        const float* p,
        int w,
        int h,
        float pixelCenterX,
        float pixelCenterY)
    {
        const float fx = pixelCenterX - 0.5f;
        const float fy = pixelCenterY - 0.5f;

        const int x0 = static_cast<int>(floorf(fx));
        const int y0 = static_cast<int>(floorf(fy));

        const float tx = fx - x0;
        const float ty = fy - y0;

        const int x1 = x0 + 1;
        const int y1 = y0 + 1;

        const float a =
            (x0 >= 0 && x0 < w && y0 >= 0 && y0 < h)
            ? p[static_cast<size_t>(y0) * w + x0] : 0.0f;

        const float b =
            (x1 >= 0 && x1 < w && y0 >= 0 && y0 < h)
            ? p[static_cast<size_t>(y0) * w + x1] : 0.0f;

        const float c =
            (x0 >= 0 && x0 < w && y1 >= 0 && y1 < h)
            ? p[static_cast<size_t>(y1) * w + x0] : 0.0f;

        const float d =
            (x1 >= 0 && x1 < w && y1 >= 0 && y1 < h)
            ? p[static_cast<size_t>(y1) * w + x1] : 0.0f;

        const float top = a + (b - a) * tx;
        const float bottom = c + (d - c) * tx;

        return top + (bottom - top) * ty;
    }

    __device__ __forceinline__ BGRA16u EncodePixel(
        float3 c,
        uint16_t alpha)
    {
        BGRA16u out;

        out.r = BGRA16u::from_float(c.x);
        out.g = BGRA16u::from_float(c.y);
        out.b = BGRA16u::from_float(c.z);
        out.a = alpha;

        return out;
    }

    // ============================================================
    // STANDARD BLOOM
    // ============================================================

    // Initial threshold extraction and half-resolution downsample.
    //
    // Karis weighting prevents isolated extremely bright pixels
    // from dominating the lower-resolution pyramid.
    __global__ void PrefilterDownsample2Kernel(
        const BGRA16u* src,
        float4* dst,
        int srcW,
        int srcH,
        int dstW,
        int dstH,
        float threshold,
        float knee)
    {
        const int x =
            blockIdx.x * blockDim.x + threadIdx.x;

        const int y =
            blockIdx.y * blockDim.y + threadIdx.y;

        if (x >= dstW || y >= dstH)
            return;

        float3 sum = make_float3(0, 0, 0);
        float weightSum = 0.0f;

        for (int oy = 0; oy < 2; ++oy)
        {
            for (int ox = 0; ox < 2; ++ox)
            {
                const int sx = x * 2 + ox;
                const int sy = y * 2 + oy;

                if (sx >= srcW || sy >= srcH)
                    continue;

                const float3 color = Prefilter(
                    packedToFloat3(loadPacked(src, static_cast<size_t>(sy) * srcW + sx)),
                    threshold,
                    knee,
                    0.0f,
                    -1.0f,
                    1.0f);

                const float karis =
                    1.0f / (1.0f + fmaxf(Luminance(color), 0.0f));

                sum.x += color.x * karis;
                sum.y += color.y * karis;
                sum.z += color.z * karis;

                weightSum += karis;
            }
        }

        dst[static_cast<size_t>(y) * dstW + x] =
            weightSum > 0.0f
            ? rgba4(make_float3(
                sum.x / weightSum,
                sum.y / weightSum,
                sum.z / weightSum))
            : make_float4(0, 0, 0, 0);
    }

    // Subsequent pyramid downsampling.
    __global__ void Downsample2Kernel(
        const float4* src,
        float4* dst,
        int srcW,
        int srcH,
        int dstW,
        int dstH)
    {
        const int x =
            blockIdx.x * blockDim.x + threadIdx.x;

        const int y =
            blockIdx.y * blockDim.y + threadIdx.y;

        if (x >= dstW || y >= dstH)
            return;

        float3 sum = make_float3(0, 0, 0);
        int count = 0;

        for (int oy = 0; oy < 2; ++oy)
        {
            for (int ox = 0; ox < 2; ++ox)
            {
                const int sx = x * 2 + ox;
                const int sy = y * 2 + oy;

                if (sx >= srcW || sy >= srcH)
                    continue;

                const float3 c =
                    rgb4(__ldg(src + static_cast<size_t>(sy) * srcW + sx));

                sum.x += c.x;
                sum.y += c.y;
                sum.z += c.z;

                ++count;
            }
        }

        const float inv = count ? 1.0f / count : 0.0f;

        dst[static_cast<size_t>(y) * dstW + x] =
            rgba4(make_float3(
                sum.x * inv,
                sum.y * inv,
                sum.z * inv));
    }

    // Separable Gaussian blur. Weights are the same expf taps the previous kernel
    // evaluated per pixel; they are uploaded once per mip and reused.
    __global__ void GaussianBlurKernel(
        const float4* src,
        float4* dst,
        int width,
        int height,
        int radius,
        bool horizontal,
        const float* weights,
        float invTotal)
    {
        const int x =
            blockIdx.x * blockDim.x + threadIdx.x;

        const int y =
            blockIdx.y * blockDim.y + threadIdx.y;

        if (x >= width || y >= height)
            return;

        float3 sum = make_float3(0, 0, 0);

        for (int k = -radius; k <= radius; ++k)
        {
            const int sx = horizontal ? x + k : x;
            const int sy = horizontal ? y : y + k;

            const float weight = weights[k + radius];

            const float3 c = LoadFloat3Clamp(
                src, width, height, sx, sy);

            sum.x += c.x * weight;
            sum.y += c.y * weight;
            sum.z += c.z * weight;
        }

        dst[static_cast<size_t>(y) * width + x] =
            rgba4(make_float3(
                sum.x * invTotal,
                sum.y * invTotal,
                sum.z * invTotal));
    }

    struct BloomLevelViews
    {
        const float4* levels[kBloomMipCount];
        int widths[kBloomMipCount];
        int heights[kBloomMipCount];
        float weights[kBloomMipCount];
        float3 tints[kBloomMipCount];
    };

    // Upsample and combine all five standard bloom levels.
    __global__ void CompositeStandardKernel(
        const BGRA16u* src,
        BGRA16u* dst,
        BloomLevelViews views,
        const float3* dirtMask,
        int dirtW,
        int dirtH,
        int width,
        int height,
        float intensity,
        float3 globalTint,
        float dirtIntensity,
        float3 dirtTint,
        bool tonemapOutput)
    {
        const int x =
            blockIdx.x * blockDim.x + threadIdx.x;

        const int y =
            blockIdx.y * blockDim.y + threadIdx.y;

        if (x >= width || y >= height)
            return;

        const size_t index =
            static_cast<size_t>(y) * width + x;

        const uint2 packed = loadPacked(src, index);
        const float3 original = packedToFloat3(packed);

        const float u = (static_cast<float>(x) + 0.5f) / width;
        const float v = (static_cast<float>(y) + 0.5f) / height;

        float3 bloom = make_float3(0, 0, 0);

#pragma unroll
        for (int i = 0; i < kBloomMipCount; ++i)
        {
            const float sx = u * views.widths[i];
            const float sy = v * views.heights[i];

            const float3 sample = SampleFloat3BilinearClamp(
                views.levels[i],
                views.widths[i],
                views.heights[i],
                sx,
                sy);

            bloom.x += sample.x * views.weights[i] * views.tints[i].x;
            bloom.y += sample.y * views.weights[i] * views.tints[i].y;
            bloom.z += sample.z * views.weights[i] * views.tints[i].z;
        }

        bloom.x *= globalTint.x;
        bloom.y *= globalTint.y;
        bloom.z *= globalTint.z;

        if (dirtMask && dirtIntensity > 0.0f && dirtW > 0 && dirtH > 0)
        {
            const float3 dirt = SampleDirtBilinearClamp(
                dirtMask, dirtW, dirtH,
                u * dirtW, v * dirtH);

            bloom.x *= 1.0f + dirt.x * dirtTint.x * dirtIntensity;
            bloom.y *= 1.0f + dirt.y * dirtTint.y * dirtIntensity;
            bloom.z *= 1.0f + dirt.z * dirtTint.z * dirtIntensity;
        }

        const float3 outColor = make_float3(
            original.x + bloom.x * intensity,
            original.y + bloom.y * intensity,
            original.z + bloom.z * intensity);

        // Match the separate tone-map pass: quantize the bloom result first, then apply AgX.
        if (tonemapOutput)
        {
            const BGRA16u hdr = EncodePixel(outColor, packedAlpha(packed));
            const float3 mapped = TonemapAgX(hdr.to_float3());
            storePacked(dst, index, EncodePixel(mapped, hdr.a));
            return;
        }

        storePacked(dst, index, EncodePixel(outColor, packedAlpha(packed)));
    }

    // ============================================================
    // CONVOLUTION BLOOM
    // ============================================================

    __global__ void ExtractConvolutionInputKernel(
        const BGRA16u* src,
        float* signalReal,
        int srcW,
        int srcH,
        int workW,
        int workH,
        int fftW,
        size_t fftPixels,
        int downsample,
        int padX,
        int padY,
        float threshold,
        float knee,
        float boostMin,
        float boostMax,
        float boostMultiplier)
    {
        const int x =
            blockIdx.x * blockDim.x + threadIdx.x;

        const int y =
            blockIdx.y * blockDim.y + threadIdx.y;

        if (x >= workW || y >= workH)
            return;

        float3 sum = make_float3(0, 0, 0);
        int count = 0;

        for (int oy = 0; oy < downsample; ++oy)
        {
            const int sy = y * downsample + oy;
            if (sy >= srcH)
                continue;

            for (int ox = 0; ox < downsample; ++ox)
            {
                const int sx = x * downsample + ox;
                if (sx >= srcW)
                    continue;

                const float3 c = Prefilter(
                    packedToFloat3(loadPacked(src, static_cast<size_t>(sy) * srcW + sx)),
                    threshold,
                    knee,
                    boostMin,
                    boostMax,
                    boostMultiplier);

                sum.x += c.x;
                sum.y += c.y;
                sum.z += c.z;

                ++count;
            }
        }

        const float inv = count ? 1.0f / count : 0.0f;

        sum.x *= inv;
        sum.y *= inv;
        sum.z *= inv;

        const size_t index =
            static_cast<size_t>(y + padY) * fftW + (x + padX);

        signalReal[index] = sum.x;
        signalReal[fftPixels + index] = sum.y;
        signalReal[2 * fftPixels + index] = sum.z;
    }

    __global__ void PadKernelImageKernel(
        const float3* kernel,
        float* kernelReal,
        int kernelW,
        int kernelH,
        int fftW,
        size_t fftPixels)
    {
        const int x =
            blockIdx.x * blockDim.x + threadIdx.x;

        const int y =
            blockIdx.y * blockDim.y + threadIdx.y;

        if (x >= kernelW || y >= kernelH)
            return;

        const float3 c =
            kernel[static_cast<size_t>(y) * kernelW + x];

        const size_t i =
            static_cast<size_t>(y) * fftW + x;

        kernelReal[i] = c.x;
        kernelReal[fftPixels + i] = c.y;
        kernelReal[2 * fftPixels + i] = c.z;
    }

    __global__ void MultiplySpectraKernel(
        cufftComplex* signal,
        const cufftComplex* kernel,
        size_t frequencyPixels)
    {
        const size_t i =
            static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

        if (i >= frequencyPixels)
            return;

#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            cufftComplex& a =
                signal[static_cast<size_t>(c) * frequencyPixels + i];

            const cufftComplex b =
                kernel[static_cast<size_t>(c) * frequencyPixels + i];

            const float re = a.x * b.x - a.y * b.y;
            const float im = a.x * b.y + a.y * b.x;

            a.x = re;
            a.y = im;
        }
    }

    __global__ void CompositeConvolutionKernel(
        const BGRA16u* src,
        BGRA16u* dst,
        const float* resultReal,
        const float3* dirtMask,
        int dirtW,
        int dirtH,
        int width,
        int height,
        int fftW,
        int fftH,
        size_t fftPixels,
        int downsample,
        int padX,
        int padY,
        float centerX,
        float centerY,
        float intensity,
        float3 tint,
        float dirtIntensity,
        float3 dirtTint)
    {
        const int x =
            blockIdx.x * blockDim.x + threadIdx.x;

        const int y =
            blockIdx.y * blockDim.y + threadIdx.y;

        if (x >= width || y >= height)
            return;

        const size_t pixel =
            static_cast<size_t>(y) * width + x;

        const uint2 packed = loadPacked(src, pixel);
        const float3 original = packedToFloat3(packed);

        const float workX =
            (static_cast<float>(x) + 0.5f) / downsample;

        const float workY =
            (static_cast<float>(y) + 0.5f) / downsample;

        const float sx = workX + padX + centerX;
        const float sy = workY + padY + centerY;

        float3 bloom = make_float3(
            SamplePlaneZero(resultReal, fftW, fftH, sx, sy),
            SamplePlaneZero(resultReal + fftPixels, fftW, fftH, sx, sy),
            SamplePlaneZero(resultReal + 2 * fftPixels, fftW, fftH, sx, sy));

        bloom.x *= tint.x;
        bloom.y *= tint.y;
        bloom.z *= tint.z;

        if (dirtMask && dirtIntensity > 0.0f && dirtW > 0 && dirtH > 0)
        {
            const float u = (x + 0.5f) / width;
            const float v = (y + 0.5f) / height;

            const float3 dirt = SampleDirtBilinearClamp(
                dirtMask, dirtW, dirtH,
                u * dirtW, v * dirtH);

            bloom.x *= 1.0f + dirt.x * dirtTint.x * dirtIntensity;
            bloom.y *= 1.0f + dirt.y * dirtTint.y * dirtIntensity;
            bloom.z *= 1.0f + dirt.z * dirtTint.z * dirtIntensity;
        }

        const float3 outColor = make_float3(
            original.x + bloom.x * intensity,
            original.y + bloom.y * intensity,
            original.z + bloom.z * intensity);

        storePacked(dst, pixel, EncodePixel(outColor, packedAlpha(packed)));
    }
}

// ============================================================
// LIFETIME / SETTINGS / ASSETS
// ============================================================

BloomPass::~BloomPass()
{
    ReleaseResources();
}

void BloomPass::SetSettings(const BloomSettings& settings)
{
    const bool methodChanged =
        settings.method != m_settings.method;

    const bool convolutionLayoutChanged =
        settings.convolutionScale != m_settings.convolutionScale ||
        settings.convolutionDownsample != m_settings.convolutionDownsample ||
        settings.convolutionBuffer != m_settings.convolutionBuffer;

    const bool kernelContentChanged =
        convolutionLayoutChanged ||
        settings.convolutionScatterDispersion !=
        m_settings.convolutionScatterDispersion ||
        settings.convolutionCenterU != m_settings.convolutionCenterU ||
        settings.convolutionCenterV != m_settings.convolutionCenterV;

    if (methodChanged || convolutionLayoutChanged)
        m_resourcesValid = false;

    if (kernelContentChanged)
        m_kernelDirty = true;

    m_settings = settings;
    m_blurWeightsDirty = true;
}

void BloomPass::SetKernel(
    const float3* hostPixels,
    int width,
    int height)
{
    if (!hostPixels || width < 2 || height < 2)
        throw std::invalid_argument("Bloom kernel must be at least 2x2.");

    const size_t count =
        static_cast<size_t>(width) * height;

    if (count > static_cast<size_t>(INT_MAX))
        throw std::invalid_argument("Bloom kernel is too large.");

    m_kernelHost.assign(hostPixels, hostPixels + count);

    m_kernelSourceWidth = width;
    m_kernelSourceHeight = height;

    m_kernelDirty = true;

    if (m_settings.method == BloomMethod::Convolution)
        m_resourcesValid = false;
}

void BloomPass::ResetKernel()
{
    m_kernelHost.clear();

    m_kernelSourceWidth = 0;
    m_kernelSourceHeight = 0;

    m_kernelDirty = true;

    if (m_settings.method == BloomMethod::Convolution)
        m_resourcesValid = false;
}

void BloomPass::SetDirtMask(
    const float3* hostPixels,
    int width,
    int height)
{
    if (!hostPixels || width < 1 || height < 1)
        throw std::invalid_argument("Dirt mask must have valid dimensions.");

    const size_t count =
        static_cast<size_t>(width) * height;

    if (count > static_cast<size_t>(INT_MAX))
        throw std::invalid_argument("Dirt mask is too large.");

    if (m_dirtMaskDevice)
    {
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(m_dirtMaskDevice));
        m_dirtMaskDevice = nullptr;
    }

    m_dirtMaskHost.assign(hostPixels, hostPixels + count);

    m_dirtMaskWidth = width;
    m_dirtMaskHeight = height;
    m_dirtMaskDirty = true;
}

void BloomPass::ClearDirtMask()
{
    if (m_dirtMaskDevice)
    {
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(m_dirtMaskDevice));
        m_dirtMaskDevice = nullptr;
    }

    m_dirtMaskHost.clear();

    m_dirtMaskWidth = 0;
    m_dirtMaskHeight = 0;
    m_dirtMaskDirty = false;
}

// ============================================================
// RESOURCE MANAGEMENT
// ============================================================

void BloomPass::ReleaseResources() noexcept
{
    const bool any =
        m_resourcesValid ||
        m_dirtMaskDevice ||
        m_forwardPlan ||
        m_inversePlan ||
        m_kernelReadyEvent;

    if (any)
        cudaDeviceSynchronize();

    for (int i = 0; i < kBloomMipCount; ++i)
    {
        if (m_standard[i])
            cudaFree(m_standard[i]);

        if (m_standardScratch[i])
            cudaFree(m_standardScratch[i]);

        m_standard[i] = nullptr;
        m_standardScratch[i] = nullptr;

        m_levelWidth[i] = 0;
        m_levelHeight[i] = 0;

        if (m_blurWeights[i])
            cudaFree(m_blurWeights[i]);
        m_blurWeights[i] = nullptr;
        m_blurRadius[i] = 0;
        m_blurInvTotal[i] = 0.0f;
    }
    m_blurWeightsDirty = true;

    if (m_dirtMaskDevice)
        cudaFree(m_dirtMaskDevice);

    if (m_signalReal)
        cudaFree(m_signalReal);

    if (m_signalSpectrum)
        cudaFree(m_signalSpectrum);

    if (m_kernelReal)
        cudaFree(m_kernelReal);

    if (m_kernelSpectrum)
        cudaFree(m_kernelSpectrum);

    if (m_forwardPlan)
        cufftDestroy(m_forwardPlan);

    if (m_inversePlan)
        cufftDestroy(m_inversePlan);

    if (m_kernelReadyEvent)
        cudaEventDestroy(m_kernelReadyEvent);

    m_dirtMaskDevice = nullptr;

    m_signalReal = nullptr;
    m_signalSpectrum = nullptr;

    m_kernelReal = nullptr;
    m_kernelSpectrum = nullptr;

    m_forwardPlan = 0;
    m_inversePlan = 0;
    m_kernelReadyEvent = nullptr;

    m_inputWidth = 0;
    m_inputHeight = 0;

    m_workWidth = 0;
    m_workHeight = 0;

    m_downsample = 0;

    m_kernelWidth = 0;
    m_kernelHeight = 0;

    m_padX = 0;
    m_padY = 0;

    m_fftWidth = 0;
    m_fftHeight = 0;

    m_fftPixels = 0;
    m_frequencyPixels = 0;

    m_resourcesValid = false;
    m_kernelDirty = true;
    m_dirtMaskDirty = !m_dirtMaskHost.empty();
}

void BloomPass::EnsureResources(
    uint32_t width,
    uint32_t height,
    cudaStream_t stream)
{
    if (m_resourcesValid &&
        (m_inputWidth != width ||
            m_inputHeight != height ||
            m_allocatedMethod != m_settings.method))
    {
        ReleaseResources();
    }
    else if (!m_resourcesValid &&
        (m_signalReal || m_standard[0] || m_forwardPlan))
    {
        ReleaseResources();
    }

    if (!m_resourcesValid)
    {
        m_inputWidth = width;
        m_inputHeight = height;

        m_allocatedMethod = m_settings.method;

        if (m_settings.method == BloomMethod::Standard)
            EnsureStandardResources(width, height);
        else
            EnsureConvolutionResources(width, height);

        m_resourcesValid = true;
    }

    EnsureDirtMask(stream);
}

void BloomPass::EnsureStandardResources(
    uint32_t width,
    uint32_t height)
{
    for (int level = 0; level < kBloomMipCount; ++level)
    {
        const int scale = 1 << (level + 1);

        const int w = CeilDiv(static_cast<int>(width), scale);
        const int h = CeilDiv(static_cast<int>(height), scale);

        m_levelWidth[level] = w;
        m_levelHeight[level] = h;

        const size_t bytes =
            static_cast<size_t>(w) * h * sizeof(float4);

        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&m_standard[level]), bytes));

        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&m_standardScratch[level]), bytes));
    }
}

void BloomPass::EnsureConvolutionResources(
    uint32_t width,
    uint32_t height)
{
    if (m_kernelHost.empty())
    {
        throw std::runtime_error(
            "Convolution bloom requires a PSF. "
            "Call BloomPass::SetKernel() with a linear-RGB kernel image.");
    }

    const int downsample =
        ClampValue(m_settings.convolutionDownsample, 1, 8);

    const float scale =
        ClampValue(m_settings.convolutionScale, 0.05f, 8.0f);

    const int minorAxis =
        static_cast<int>(std::min(width, height));

    const double sourceAspect =
        static_cast<double>(m_kernelSourceWidth) /
        static_cast<double>(m_kernelSourceHeight);

    const double targetShortFullDouble =
        std::max(2.0, static_cast<double>(minorAxis) *
            static_cast<double>(scale));

    const double targetLongFullDouble =
        targetShortFullDouble *
        std::max(sourceAspect, 1.0 / sourceAspect);

    if (targetLongFullDouble >
        static_cast<double>(INT_MAX / 2))
    {
        throw std::runtime_error(
            "Convolution kernel dimensions are too large.");
    }

    const float targetShortFull =
        static_cast<float>(targetShortFullDouble);

    int kernelFullW;
    int kernelFullH;

    if (sourceAspect >= 1.0f)
    {
        kernelFullH =
            static_cast<int>(ceilf(targetShortFull));

        kernelFullW =
            static_cast<int>(ceilf(
                targetShortFull * static_cast<float>(sourceAspect)));
    }
    else
    {
        kernelFullW =
            static_cast<int>(ceilf(targetShortFull));

        kernelFullH =
            static_cast<int>(ceilf(
                targetShortFull / static_cast<float>(sourceAspect)));
    }

    const int kernelW =
        std::max(2, CeilDiv(kernelFullW, downsample));

    const int kernelH =
        std::max(2, CeilDiv(kernelFullH, downsample));

    const int workW =
        CeilDiv(static_cast<int>(width), downsample);

    const int workH =
        CeilDiv(static_cast<int>(height), downsample);

    const int pad = static_cast<int>(ceilf(
        ClampValue(m_settings.convolutionBuffer, 0.0f, 0.5f) *
        minorAxis / downsample));

    const long long requiredW =
        static_cast<long long>(workW) +
        2LL * pad + kernelW - 1;

    const long long requiredH =
        static_cast<long long>(workH) +
        2LL * pad + kernelH - 1;

    if (requiredW > INT_MAX || requiredH > INT_MAX)
    {
        throw std::runtime_error(
            "Convolution bloom FFT dimensions are too large.");
    }

    m_downsample = downsample;

    m_workWidth = workW;
    m_workHeight = workH;

    m_kernelWidth = kernelW;
    m_kernelHeight = kernelH;

    m_padX = pad;
    m_padY = pad;

    m_fftWidth =
        NextFastSize(static_cast<int>(requiredW));

    m_fftHeight =
        NextFastSize(static_cast<int>(requiredH));

    m_fftPixels =
        static_cast<size_t>(m_fftWidth) * m_fftHeight;

    m_frequencyPixels =
        static_cast<size_t>(m_fftHeight) *
        (m_fftWidth / 2 + 1);

    if (m_fftPixels > static_cast<size_t>(INT_MAX) ||
        m_frequencyPixels > static_cast<size_t>(INT_MAX))
    {
        throw std::runtime_error(
            "Convolution bloom exceeds cuFFT batch-distance limits.");
    }

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&m_signalReal),
        3 * m_fftPixels * sizeof(float)));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&m_signalSpectrum),
        3 * m_frequencyPixels * sizeof(cufftComplex)));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&m_kernelReal),
        3 * m_fftPixels * sizeof(float)));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&m_kernelSpectrum),
        3 * m_frequencyPixels * sizeof(cufftComplex)));

    int dims[2] =
    {
        m_fftHeight,
        m_fftWidth
    };

    int realEmbed[2] =
    {
        m_fftHeight,
        m_fftWidth
    };

    int complexEmbed[2] =
    {
        m_fftHeight,
        m_fftWidth / 2 + 1
    };

    // Three batched R2C transforms.
    CUFFT_CHECK(cufftPlanMany(
        &m_forwardPlan,
        2,
        dims,
        realEmbed,
        1,
        static_cast<int>(m_fftPixels),
        complexEmbed,
        1,
        static_cast<int>(m_frequencyPixels),
        CUFFT_R2C,
        3));

    // Three batched C2R transforms.
    CUFFT_CHECK(cufftPlanMany(
        &m_inversePlan,
        2,
        dims,
        complexEmbed,
        1,
        static_cast<int>(m_frequencyPixels),
        realEmbed,
        1,
        static_cast<int>(m_fftPixels),
        CUFFT_C2R,
        3));

    CUDA_CHECK(cudaEventCreateWithFlags(
        &m_kernelReadyEvent,
        cudaEventDisableTiming));

    m_kernelDirty = true;
}

void BloomPass::EnsureDirtMask(cudaStream_t stream)
{
    (void)stream;

    if (m_dirtMaskHost.empty())
        return;

    const size_t bytes =
        m_dirtMaskHost.size() * sizeof(float3);

    if (!m_dirtMaskDevice)
    {
        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&m_dirtMaskDevice), bytes));
    }

    if (m_dirtMaskDirty)
    {
        CUDA_CHECK(cudaMemcpy(
            m_dirtMaskDevice,
            m_dirtMaskHost.data(),
            bytes,
            cudaMemcpyHostToDevice));

        m_dirtMaskDirty = false;
    }
}

// ============================================================
// CONVOLUTION KERNEL PREPROCESSING
// ============================================================

void BloomPass::RebuildKernel(cudaStream_t stream)
{
    if (m_kernelHost.empty())
        throw std::runtime_error("No convolution PSF supplied. Call SetKernel().");

    const float scatter =
        ClampValue(m_settings.convolutionScatterDispersion, 0.0f, 20.0f);

    std::vector<float3> resized(
        static_cast<size_t>(m_kernelWidth) * m_kernelHeight);

    const float centerU =
        ClampValue(m_settings.convolutionCenterU, 0.0f, 1.0f);

    const float centerV =
        ClampValue(m_settings.convolutionCenterV, 0.0f, 1.0f);

    const float cx = centerU * (m_kernelWidth - 1);
    const float cy = centerV * (m_kernelHeight - 1);

    const float scatterRadius =
        0.18f * std::min(m_kernelWidth, m_kernelHeight);

    for (int y = 0; y < m_kernelHeight; ++y)
    {
        for (int x = 0; x < m_kernelWidth; ++x)
        {
            const float sx =
                static_cast<float>(x) *
                (m_kernelSourceWidth - 1) /
                (m_kernelWidth - 1);

            const float sy =
                static_cast<float>(y) *
                (m_kernelSourceHeight - 1) /
                (m_kernelHeight - 1);

            const int x0 = static_cast<int>(floorf(sx));
            const int y0 = static_cast<int>(floorf(sy));

            const int x1 =
                std::min(x0 + 1, m_kernelSourceWidth - 1);

            const int y1 =
                std::min(y0 + 1, m_kernelSourceHeight - 1);

            const float tx = sx - x0;
            const float ty = sy - y0;

            const float3 a = make_float3(
                m_kernelHost[
                    static_cast<size_t>(y0) *
                        m_kernelSourceWidth + x0].x * (1 - tx) +
                        m_kernelHost[
                            static_cast<size_t>(y0) *
                                m_kernelSourceWidth + x1].x * tx,

                        m_kernelHost[
                            static_cast<size_t>(y0) *
                                m_kernelSourceWidth + x0].y * (1 - tx) +
                                m_kernelHost[
                                    static_cast<size_t>(y0) *
                                        m_kernelSourceWidth + x1].y * tx,

                                m_kernelHost[
                                    static_cast<size_t>(y0) *
                                        m_kernelSourceWidth + x0].z * (1 - tx) +
                                        m_kernelHost[
                                            static_cast<size_t>(y0) *
                                                m_kernelSourceWidth + x1].z * tx);

            const float3 b = make_float3(
                m_kernelHost[
                    static_cast<size_t>(y1) *
                        m_kernelSourceWidth + x0].x * (1 - tx) +
                        m_kernelHost[
                            static_cast<size_t>(y1) *
                                m_kernelSourceWidth + x1].x * tx,

                        m_kernelHost[
                            static_cast<size_t>(y1) *
                                m_kernelSourceWidth + x0].y * (1 - tx) +
                                m_kernelHost[
                                    static_cast<size_t>(y1) *
                                        m_kernelSourceWidth + x1].y * tx,

                                m_kernelHost[
                                    static_cast<size_t>(y1) *
                                        m_kernelSourceWidth + x0].z * (1 - tx) +
                                        m_kernelHost[
                                            static_cast<size_t>(y1) *
                                                m_kernelSourceWidth + x1].z * tx);

            float3 value = make_float3(
                a.x * (1 - ty) + b.x * ty,
                a.y * (1 - ty) + b.y * ty,
                a.z * (1 - ty) + b.z * ty);

            value.x = fmaxf(value.x, 0.0f);
            value.y = fmaxf(value.y, 0.0f);
            value.z = fmaxf(value.z, 0.0f);

            // Peripheral PSF energy control.
            const float dx = x - cx;
            const float dy = y - cy;

            const float r = sqrtf(dx * dx + dy * dy);

            const float t = ClampValue(
                r / fmaxf(scatterRadius, 1.0f),
                0.0f,
                1.0f);

            const float peripheral =
                t * t * (3.0f - 2.0f * t);

            const float scatterGain =
                1.0f + (scatter - 1.0f) * peripheral;

            value.x *= scatterGain;
            value.y *= scatterGain;
            value.z *= scatterGain;

            resized[
                static_cast<size_t>(y) * m_kernelWidth + x
            ] = value;
        }
    }

    // Normalize per channel.
    double sum[3] = { 0.0, 0.0, 0.0 };

    for (const float3& v : resized)
    {
        sum[0] += v.x;
        sum[1] += v.y;
        sum[2] += v.z;
    }

    if (sum[0] <= 1.0e-20 &&
        sum[1] <= 1.0e-20 &&
        sum[2] <= 1.0e-20)
    {
        throw std::runtime_error(
            "Convolution PSF contains no positive energy.");
    }

    const float inv[3] =
    {
        sum[0] > 1.0e-20 ? static_cast<float>(1.0 / sum[0]) : 0.0f,
        sum[1] > 1.0e-20 ? static_cast<float>(1.0 / sum[1]) : 0.0f,
        sum[2] > 1.0e-20 ? static_cast<float>(1.0 / sum[2]) : 0.0f
    };

    for (float3& v : resized)
    {
        v.x *= inv[0];
        v.y *= inv[1];
        v.z *= inv[2];
    }

    // Padded planar RGB kernel.
    std::vector<float> padded(
        3 * m_fftPixels, 0.0f);

    for (int y = 0; y < m_kernelHeight; ++y)
    {
        for (int x = 0; x < m_kernelWidth; ++x)
        {
            const size_t src =
                static_cast<size_t>(y) * m_kernelWidth + x;

            const size_t dst =
                static_cast<size_t>(y) * m_fftWidth + x;

            padded[dst] = resized[src].x;
            padded[m_fftPixels + dst] = resized[src].y;
            padded[2 * m_fftPixels + dst] = resized[src].z;
        }
    }

    CUDA_CHECK(cudaMemcpy(
        m_kernelReal,
        padded.data(),
        padded.size() * sizeof(float),
        cudaMemcpyHostToDevice));

    CUFFT_CHECK(cufftSetStream(m_forwardPlan, stream));

    CUFFT_CHECK(cufftExecR2C(
        m_forwardPlan,
        reinterpret_cast<cufftReal*>(m_kernelReal),
        m_kernelSpectrum));

    m_kernelCenterX = cx;
    m_kernelCenterY = cy;

    CUDA_CHECK(cudaEventRecord(m_kernelReadyEvent, stream));

    m_kernelDirty = false;
}

void BloomPass::RebuildBlurWeights(cudaStream_t stream)
{
    (void)stream;
    if (!m_blurWeightsDirty && m_blurWeights[0])
        return;

    for (int i = 0; i < kBloomMipCount; ++i)
    {
        const float sigma = max(
            m_settings.mips[i].sigma * m_settings.sizeScale,
            0.15f);
        const int radius = max(
            static_cast<int>(ceilf(3.0f * sigma)),
            1);
        const int count = radius * 2 + 1;

        if (!m_blurWeights[i] || m_blurRadius[i] != radius)
        {
            if (m_blurWeights[i])
                CUDA_CHECK(cudaFree(m_blurWeights[i]));
            CUDA_CHECK(cudaMalloc(
                reinterpret_cast<void**>(&m_blurWeights[i]),
                static_cast<size_t>(count) * sizeof(float)));
        }

        std::vector<float> host(static_cast<size_t>(count));
        const float invTwoSigma2 =
            0.5f / fmaxf(sigma * sigma, 1.0e-5f);
        float total = 0.0f;
        for (int k = -radius; k <= radius; ++k)
        {
            const float fk = static_cast<float>(k);
            const float weight = expf(-(fk * fk) * invTwoSigma2);
            host[static_cast<size_t>(k + radius)] = weight;
            total += weight;
        }

        m_blurRadius[i] = radius;
        m_blurInvTotal[i] = 1.0f / fmaxf(total, 1.0e-6f);
        // Tiny and rare: finish the copy before the host buffer leaves scope.
        CUDA_CHECK(cudaMemcpy(
            m_blurWeights[i],
            host.data(),
            static_cast<size_t>(count) * sizeof(float),
            cudaMemcpyHostToDevice));
    }

    m_blurWeightsDirty = false;
}

// ============================================================
// STANDARD METHOD
// ============================================================

void BloomPass::ApplyStandard(
    const BGRA16u* source,
    BGRA16u* destination,
    int width,
    int height,
    cudaStream_t stream)
{
    const dim3 block(32, 8, 1);

    // 1. Highlight extraction and initial downsample.
    {
        const int w = m_levelWidth[0];
        const int h = m_levelHeight[0];

        const dim3 grid(
            CeilDiv(w, block.x),
            CeilDiv(h, block.y),
            1);

        PrefilterDownsample2Kernel << <grid, block, 0, stream >> > (
            source,
            m_standard[0],
            width,
            height,
            w,
            h,
            m_settings.threshold,
            fmaxf(m_settings.softKnee, 0.0f));

        CUDA_CHECK(cudaPeekAtLastError());
    }

    // 2. Construct the remaining four mip levels.
    for (int i = 1; i < kBloomMipCount; ++i)
    {
        const int w = m_levelWidth[i];
        const int h = m_levelHeight[i];

        const dim3 grid(
            CeilDiv(w, block.x),
            CeilDiv(h, block.y),
            1);

        Downsample2Kernel << <grid, block, 0, stream >> > (
            m_standard[i - 1],
            m_standard[i],
            m_levelWidth[i - 1],
            m_levelHeight[i - 1],
            w,
            h);

        CUDA_CHECK(cudaPeekAtLastError());
    }

    // 3. Independently blur every level.
    for (int i = 0; i < kBloomMipCount; ++i)
    {
        const int w = m_levelWidth[i];
        const int h = m_levelHeight[i];

        const int radius = m_blurRadius[i];

        const dim3 grid(
            CeilDiv(w, block.x),
            CeilDiv(h, block.y),
            1);

        GaussianBlurKernel << <grid, block, 0, stream >> > (
            m_standard[i],
            m_standardScratch[i],
            w,
            h,
            radius,
            true,
            m_blurWeights[i],
            m_blurInvTotal[i]);

        CUDA_CHECK(cudaPeekAtLastError());

        GaussianBlurKernel << <grid, block, 0, stream >> > (
            m_standardScratch[i],
            m_standard[i],
            w,
            h,
            radius,
            false,
            m_blurWeights[i],
            m_blurInvTotal[i]);

        CUDA_CHECK(cudaPeekAtLastError());
    }

    // 4. Prepare level descriptors for composite.
    BloomLevelViews views{};

    for (int i = 0; i < kBloomMipCount; ++i)
    {
        views.levels[i] = m_standard[i];
        views.widths[i] = m_levelWidth[i];
        views.heights[i] = m_levelHeight[i];

        views.weights[i] =
            fmaxf(m_settings.mips[i].weight, 0.0f);

        views.tints[i] = make_float3(
            fmaxf(m_settings.mips[i].tintR, 0.0f),
            fmaxf(m_settings.mips[i].tintG, 0.0f),
            fmaxf(m_settings.mips[i].tintB, 0.0f));
    }

    const dim3 compositeGrid(
        CeilDiv(width, block.x),
        CeilDiv(height, block.y),
        1);

    const float3 globalTint = make_float3(
        fmaxf(m_settings.tintR, 0.0f),
        fmaxf(m_settings.tintG, 0.0f),
        fmaxf(m_settings.tintB, 0.0f));

    const float3 dirtTint = make_float3(
        fmaxf(m_settings.dirtTintR, 0.0f),
        fmaxf(m_settings.dirtTintG, 0.0f),
        fmaxf(m_settings.dirtTintB, 0.0f));

    CompositeStandardKernel << <compositeGrid, block, 0, stream >> > (
        source,
        destination,
        views,
        m_dirtMaskDevice,
        m_dirtMaskWidth,
        m_dirtMaskHeight,
        width,
        height,
        fmaxf(m_settings.intensity, 0.0f),
        globalTint,
        fmaxf(m_settings.dirtMaskIntensity, 0.0f),
        dirtTint,
        m_tonemapOutput);

    CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================
// CONVOLUTION METHOD
// ============================================================

void BloomPass::ApplyConvolution(
    const BGRA16u* source,
    BGRA16u* destination,
    int width,
    int height,
    cudaStream_t stream)
{
    if (m_kernelDirty)
        RebuildKernel(stream);

    CUDA_CHECK(cudaStreamWaitEvent(
        stream, m_kernelReadyEvent, 0));

    // Clear padded source.
    CUDA_CHECK(cudaMemsetAsync(
        m_signalReal,
        0,
        3 * m_fftPixels * sizeof(float),
        stream));

    const dim3 block(32, 8, 1);

    const dim3 extractGrid(
        CeilDiv(m_workWidth, block.x),
        CeilDiv(m_workHeight, block.y),
        1);

    // 1. Extract HDR highlights.
    ExtractConvolutionInputKernel << <extractGrid, block, 0, stream >> > (
        source,
        m_signalReal,
        width,
        height,
        m_workWidth,
        m_workHeight,
        m_fftWidth,
        m_fftPixels,
        m_downsample,
        m_padX,
        m_padY,
        m_settings.threshold,
        fmaxf(m_settings.softKnee, 0.0f),
        m_settings.preFilterMin,
        m_settings.preFilterMax,
        m_settings.preFilterMultiplier);

    CUDA_CHECK(cudaPeekAtLastError());

    // 2. Forward transform.
    CUFFT_CHECK(cufftSetStream(m_forwardPlan, stream));

    CUFFT_CHECK(cufftExecR2C(
        m_forwardPlan,
        reinterpret_cast<cufftReal*>(m_signalReal),
        m_signalSpectrum));

    // 3. Frequency-domain multiplication.
    constexpr int threads = 256;

    const int blocks = static_cast<int>(
        CeilDiv(static_cast<int>(m_frequencyPixels), threads));

    MultiplySpectraKernel << <blocks, threads, 0, stream >> > (
        m_signalSpectrum,
        m_kernelSpectrum,
        m_frequencyPixels);

    CUDA_CHECK(cudaPeekAtLastError());

    // 4. Inverse transform.
    CUFFT_CHECK(cufftSetStream(m_inversePlan, stream));

    CUFFT_CHECK(cufftExecC2R(
        m_inversePlan,
        m_signalSpectrum,
        reinterpret_cast<cufftReal*>(m_signalReal)));

    // 5. Composite.
    const dim3 compositeGrid(
        CeilDiv(width, block.x),
        CeilDiv(height, block.y),
        1);

    const float3 tint = make_float3(
        fmaxf(m_settings.tintR, 0.0f),
        fmaxf(m_settings.tintG, 0.0f),
        fmaxf(m_settings.tintB, 0.0f));

    const float3 dirtTint = make_float3(
        fmaxf(m_settings.dirtTintR, 0.0f),
        fmaxf(m_settings.dirtTintG, 0.0f),
        fmaxf(m_settings.dirtTintB, 0.0f));

    CompositeConvolutionKernel << <compositeGrid, block, 0, stream >> > (
        source,
        destination,
        m_signalReal,
        m_dirtMaskDevice,
        m_dirtMaskWidth,
        m_dirtMaskHeight,
        width,
        height,
        m_fftWidth,
        m_fftHeight,
        m_fftPixels,
        m_downsample,
        m_padX,
        m_padY,
        m_kernelCenterX,
        m_kernelCenterY,
        fmaxf(m_settings.intensity, 0.0f),
        tint,
        fmaxf(m_settings.dirtMaskIntensity, 0.0f),
        dirtTint);

    CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================
// APPLY
// ============================================================

void BloomPass::Apply(
    const void* src,
    void* dst,
    uint32_t width,
    uint32_t height,
    cudaStream_t stream)
{
    if (!src || !dst || width == 0 || height == 0)
        return;

    if (width > static_cast<uint32_t>(INT_MAX) ||
        height > static_cast<uint32_t>(INT_MAX))
    {
        throw std::runtime_error(
            "Bloom dimensions exceed supported integer range.");
    }

    EnsureResources(width, height, stream);
    if (m_settings.method == BloomMethod::Standard)
        RebuildBlurWeights(stream);

    const auto* source =
        static_cast<const BGRA16u*>(src);

    auto* destination =
        static_cast<BGRA16u*>(dst);

    if (m_settings.method == BloomMethod::Standard)
    {
        ApplyStandard(
            source, destination,
            static_cast<int>(width),
            static_cast<int>(height),
            stream);
    }
    else
    {
        ApplyConvolution(
            source, destination,
            static_cast<int>(width),
            static_cast<int>(height),
            stream);
    }
}