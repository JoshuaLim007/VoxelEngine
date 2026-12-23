#ifndef __GPUDDA_POSTPROCESS_CUH__
#define __GPUDDA_POSTPROCESS_CUH__

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "cufft.h"

namespace GPUDDA
{
	namespace Graphics
	{
		// One full-screen pass over BGRA16u pixels. Reads `src`, writes `dst` (never the same buffer).
		class PostProcessPass
		{
			friend class PostProcessor;
			virtual int get_priority() const { return 0; } // Lower priority runs first.
		public:
			virtual ~PostProcessPass() = default;
			virtual const char* Name() const = 0;
			virtual void Apply(const void* src, void* dst, uint32_t width, uint32_t height, cudaStream_t stream) = 0;
			bool enabled = true;
			// Bloom can write the tone-mapped image directly, which removes one full-frame rewrite.
			virtual void SetFusedTonemap(bool) {}
			virtual bool CanFuseTonemap() const { return false; }
		};

		// Same AgX curve as ToneMappingPass, including the exposure scale applied before it.
		__device__ float3 TonemapAgX(float3 hdr);

		// Screen-space FXAA (luma edge detection + sub-pixel blend + edge-direction search).
		class FXAAPass : public PostProcessPass
		{
			//run after tone mapping, so that FXAA can operate on the final color values instead of the HDR values
			int get_priority() const override { return 100001; }
		public:
			const char* Name() const override { return "FXAA"; }
			void Apply(const void* src, void* dst, uint32_t width, uint32_t height, cudaStream_t stream) override;
		};

		class ToneMappingPass : public PostProcessPass
		{
			int get_priority() const override { return 100000; }
		public:
			const char* Name() const override { return "ToneMapping"; }
			void Apply(const void* src, void* dst, uint32_t width, uint32_t height, cudaStream_t stream) override;
		};

		// Ordered chain of passes executed after the ray tracer. Ping-pongs between two internal
		// buffers, so the input image is never modified.
		class PostProcessor
		{
		public:
			~PostProcessor();

			PostProcessPass* AddPass(std::unique_ptr<PostProcessPass> pass);
			PostProcessPass* FindPass(const std::string& name);

			// Runs all enabled passes. Returns a device pointer to the final image: `input` when no
			// pass is enabled and `output` is null, otherwise `output` (if given) or an internal
			// buffer valid until the next Run/Resize. When `output` is set the last enabled pass
			// writes it directly, so the caller does not need a follow-up device copy.
			const void* Run(const void* input, uint32_t width, uint32_t height, cudaStream_t stream = 0,
				void* output = nullptr);

		private:
			void Resize(uint32_t width, uint32_t height);

			std::vector<std::unique_ptr<PostProcessPass>> m_passes;
			void* m_buffers[2] = { nullptr, nullptr };
			size_t m_bytes = 0;
		};

		// Writes a BGRA16u image into an RGBA8 surface (e.g. a CUDA-mapped OpenGL texture).
		void PresentToSurface(const void* bgra, cudaSurfaceObject_t surface, uint32_t width, uint32_t height,
			cudaStream_t stream = 0);

		// Same clamp + linear-to-sRGB conversion as PresentToSurface, written to a linear
		// RGBA8 device buffer (width * height * 4 bytes) that the host can read back.
		void ConvertToRgba8(const void* bgra, void* rgba8, uint32_t width, uint32_t height,
			cudaStream_t stream = 0);
	}
}
#endif
