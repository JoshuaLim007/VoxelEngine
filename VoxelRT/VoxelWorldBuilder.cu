#include "VoxelWorldBuilder.cuh"
#include "cuda_noise.cuh"

__device__ float PerlinNoise(float x, float y, float z)
{
    float noise = cudaNoise::repeaterPerlin(make_float3(x, y, z), 1.0f, 0x71889283, 32, 2.0f, 0.5f);
    return noise;
}

__global__ void PopulateVoxels(BitArray voxels, uint3 size)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= size.x || y >= size.y || z >= size.z)
    {
        return;
    }

    float scale = 0.001;

    float fx = x * scale;
    float fz = z * scale;
    float t = (PerlinNoise(fx, 0, fz) * 0.5 + 0.5) * 512;
    t = fmaxf(t, 0);
    auto newIdx = GetSampleIndex(x, y, z, size.x, size.y);
    voxels[newIdx] = (y > t) ? 0 : 1;
}

VoxelBuffer3D CreateVoxels(uint3 size)
{
    VoxelBuffer3D voxels;
    voxels.dimensions[0] = size.x;
    voxels.dimensions[1] = size.y;
    voxels.dimensions[2] = size.z;
    size_t buffer_size = static_cast<size_t>(size.x) * size.y * size.z;
    voxels.grid = BitArray(buffer_size, false);

    BitArray temp = BitArray(buffer_size, true);
    auto threads = dim3(8, 8, 8);
    auto scaled_size = make_uint3(size.x, size.y, size.z);
    auto dim = dim3((scaled_size.x + threads.x - 1) / threads.x, (scaled_size.y + threads.y - 1) / threads.y, (scaled_size.z + threads.z - 1) / threads.z);

    PopulateVoxels << <dim, threads >> > (temp, scaled_size);
    cudaDeviceSynchronize();
    cudaMemcpy(voxels.grid.Raw(), temp.Raw(), temp.ByteSize(), cudaMemcpyDeviceToHost);
    cudaFree(temp.Raw());

    return voxels;
}
