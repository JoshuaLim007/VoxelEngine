#pragma once
#include "VolumeRaytracer.cuh"

using namespace GPUDDA;

// Legacy GPU heightfield fill. VoxelApp generates terrain on the CPU via TerrainGenerator.
__global__ void PopulateVoxels(BitArray voxels, uint3 size);

// Builds a host-side VoxelBuffer3D. BitArray has no destructor, so the returned grid
// is owned by the caller and must be released with delete[] on grid.Raw().
VoxelBuffer3D CreateVoxels(uint3 size);

