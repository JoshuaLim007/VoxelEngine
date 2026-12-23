#pragma once

#include "PostProcess.cuh"
#include "Renderer.cuh"

#include <cuda_runtime.h>
#include <cufft.h>
#include <cstdint>
#include <vector>

namespace GPUDDA
{
    namespace Graphics
    {
        enum class BloomMethod : uint8_t
        {
            Standard = 0,
            Convolution = 1
        };

        static constexpr int kBloomMipCount = 5;

        struct BloomMipSettings
        {
            // Gaussian sigma in this mip's pixel units.
            float sigma = 1.0f;
            float weight = 0.2f;

            float tintR = 1.0f;
            float tintG = 1.0f;
            float tintB = 1.0f;
        };

        struct BloomSettings
        {
            BloomMethod method = BloomMethod::Standard;

            // Shared controls.
            // Threshold < 0 disables highlight thresholding.
            float intensity = 10.0f;
            float threshold = 9.0f;
            float softKnee = 1.0f;
            float sizeScale = 1.0f;

            float tintR = 1.0f;
            float tintG = 1.0f;
            float tintB = 1.0f;

            // Five-level standard bloom.
            BloomMipSettings mips[kBloomMipCount] =
            {
                { 0.80f * 16.0f * 0.60f, 0.45f, 1.0f, 1.0f, 1.0f },
                { 0.90f * 16.0f * 0.70f, 0.35f, 1.0f, 1.0f, 1.0f },
                { 1.00f * 16.0f * 0.80f, 0.25f, 1.0f, 1.0f, 1.0f },
                { 1.10f * 16.0f * 0.90f, 0.18f, 1.0f, 1.0f, 1.0f },
                { 1.20f * 16.0f * 0.10f, 0.12f, 1.0f, 1.0f, 1.0f }
            };

            // Optional lens dirt.
            float dirtMaskIntensity = 0.0f;
            float dirtTintR = 1.0f;
            float dirtTintG = 1.0f;
            float dirtTintB = 1.0f;

            // Convolution mode.
            int convolutionDownsample = 4;

            // Relative to viewport minor axis.
            float convolutionScale = 1.0f;

            float convolutionCenterU = 0.5f;
            float convolutionCenterV = 0.5f;

            // Additional convolution-domain padding.
            float convolutionBuffer = 0.133f;

            // Peripheral PSF scattering.
            float convolutionScatterDispersion = 1.0f;

            // Optional convolution pre-filter boost.
            float preFilterMin = 7.0f;
            float preFilterMax = 15000.0f;
            float preFilterMultiplier = 1.0f;
        };

        class BloomPass : public PostProcessPass
        {
        public:
            BloomPass() = default;
            ~BloomPass() override;

            BloomPass(const BloomPass&) = delete;
            BloomPass& operator=(const BloomPass&) = delete;

            BloomPass(BloomPass&&) = delete;
            BloomPass& operator=(BloomPass&&) = delete;

            int get_priority() const override { return 100; }

            const char* Name() const override
            {
                return "Bloom";
            }

            void SetSettings(const BloomSettings& settings);

            const BloomSettings& GetSettings() const
            {
                return m_settings;
            }

            // Host-side linear RGB point-spread kernel.
            // Required when using Convolution mode.
            void SetKernel(
                const float3* hostPixels,
                int width,
                int height);

            void ResetKernel();

            // Optional host-side linear RGB dirt mask.
            void SetDirtMask(
                const float3* hostPixels,
                int width,
                int height);

            void ClearDirtMask();

            void Apply(
                const void* src,
                void* dst,
                uint32_t width,
                uint32_t height,
                cudaStream_t stream) override;

            void SetFusedTonemap(bool enabled) override { m_tonemapOutput = enabled; }
            bool CanFuseTonemap() const override { return m_settings.method == BloomMethod::Standard; }

        private:
            void EnsureResources(
                uint32_t width,
                uint32_t height,
                cudaStream_t stream);

            void EnsureStandardResources(
                uint32_t width,
                uint32_t height);

            void EnsureConvolutionResources(
                uint32_t width,
                uint32_t height);

            void EnsureDirtMask(cudaStream_t stream);

            void RebuildKernel(cudaStream_t stream);

            void RebuildBlurWeights(cudaStream_t stream);

            void ReleaseResources() noexcept;

            void ApplyStandard(
                const BGRA16u* source,
                BGRA16u* destination,
                int width,
                int height,
                cudaStream_t stream);

            void ApplyConvolution(
                const BGRA16u* source,
                BGRA16u* destination,
                int width,
                int height,
                cudaStream_t stream);

            BloomSettings m_settings{};

            BloomMethod m_allocatedMethod =
                BloomMethod::Standard;

            uint32_t m_inputWidth = 0;
            uint32_t m_inputHeight = 0;

            bool m_resourcesValid = false;
            bool m_tonemapOutput = false;

            // ----------------------------------------------------
            // Standard bloom pyramid
            // ----------------------------------------------------

            float4* m_standard[kBloomMipCount]{};
            float4* m_standardScratch[kBloomMipCount]{};

            int m_levelWidth[kBloomMipCount]{};
            int m_levelHeight[kBloomMipCount]{};

            // Unnormalized Gaussian taps, one array per mip. Rebuilt when sigma changes.
            float* m_blurWeights[kBloomMipCount]{};
            int m_blurRadius[kBloomMipCount]{};
            float m_blurInvTotal[kBloomMipCount]{};
            bool m_blurWeightsDirty = true;

            // ----------------------------------------------------
            // Lens dirt
            // ----------------------------------------------------

            std::vector<float3> m_dirtMaskHost;

            int m_dirtMaskWidth = 0;
            int m_dirtMaskHeight = 0;

            float3* m_dirtMaskDevice = nullptr;

            bool m_dirtMaskDirty = false;

            // ----------------------------------------------------
            // Convolution kernel
            // ----------------------------------------------------

            std::vector<float3> m_kernelHost;

            int m_kernelSourceWidth = 0;
            int m_kernelSourceHeight = 0;

            bool m_kernelDirty = true;

            int m_workWidth = 0;
            int m_workHeight = 0;

            int m_downsample = 0;

            int m_kernelWidth = 0;
            int m_kernelHeight = 0;

            int m_padX = 0;
            int m_padY = 0;

            int m_fftWidth = 0;
            int m_fftHeight = 0;

            size_t m_fftPixels = 0;
            size_t m_frequencyPixels = 0;

            float m_kernelCenterX = 0.0f;
            float m_kernelCenterY = 0.0f;

            // ----------------------------------------------------
            // cuFFT resources
            // ----------------------------------------------------

            float* m_signalReal = nullptr;

            cufftComplex* m_signalSpectrum = nullptr;

            float* m_kernelReal = nullptr;

            cufftComplex* m_kernelSpectrum = nullptr;

            cufftHandle m_forwardPlan = 0;
            cufftHandle m_inversePlan = 0;

            cudaEvent_t m_kernelReadyEvent = nullptr;
        };
    }
}