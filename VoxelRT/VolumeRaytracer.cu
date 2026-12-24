#include "VolumeRaytracer.cuh"
#include "VariableRegistry.h"

#include "helper_math.h"
#include <chrono>
#include <cmath>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <device_atomic_functions.h>
#include <device_launch_parameters.h>
#include <iostream>
#include <vector>

namespace GPUDDA
{

// World grids are read-only for the duration of a trace: uploads wait for the
// previous kernel, and the next upload waits for this one. The read-only cache
// path avoids polluting L1 with data that neighbouring rays rarely share.
__device__ __forceinline__ uint32_t LoadU32(const uint32_t* p) { return __ldg(p); }
__device__ __forceinline__ uint8_t  LoadU8(const uint8_t* p) { return __ldg(p); }
__device__ __forceinline__ int      LoadI32(const int* p) { return __ldg(p); }

__device__ __host__ BitRef::operator bool() const
{
    return (*byte >> index) & 1;
}
__host__ __device__ BitRef& BitRef::operator=(bool value)
{
#if defined(__CUDA_ARCH__)
    uint32_t mask = 1u << (index & 31);
    if (value)
        atomicOr(byte, mask);
    else
        atomicAnd(byte, ~mask);
#else
    uint32_t mask = 1u << (index & 31);
    std::atomic<uint32_t>* ref = reinterpret_cast<std::atomic<uint32_t>*>(byte);
    if (value)
        ref->fetch_or(mask, std::memory_order_relaxed);
    else
        ref->fetch_and(~mask, std::memory_order_relaxed);
#endif
    return *this;
}
__host__ BitArray::BitArray() : size(0), data(nullptr)
{
}
__host__ BitArray::BitArray(const BitArray &other, bool isGPU) : size(other.size)
{
    if (isGPU)
    {
        cudaMalloc((void **)&data, (size + 31) / 32 * sizeof(uint32_t));
        cudaMemcpy(data, other.data, (size + 31) / 32 * sizeof(uint32_t), cudaMemcpyHostToDevice);
        return;
    }
    data = new uint32_t[(size + 31) / 32];
    std::copy(other.data, other.data + (size + 31) / 32, data);
}
__host__ BitArray::BitArray(size_t num_bits, bool isGPU) : size(num_bits)
{
    const size_t words = (size + 31) / 32;
    if (isGPU)
    {
        cudaMalloc((void **)&data, words * sizeof(uint32_t));
        if (data != nullptr)
            cudaMemset(data, 0, words * sizeof(uint32_t));
        return;
    }
    data = new uint32_t[words]();
}

__device__ __host__ bool BitArray::operator[](size_t index) const
{
    if (index >= size)
    {
        return false; // Out of bounds
    }
    return (data[index / 32] >> (index % 32)) & 1;
}

__device__ __host__ BitRef BitArray::operator[](size_t index)
{
    return BitRef{&data[index / 32], static_cast<size_t>(index % 32)};
}
__device__ __host__ uint32_t *BitArray::Raw()
{
    return data;
}
__device__ __host__ size_t BitArray::BitSize() const
{
    return size;
}
__device__ __host__ size_t BitArray::ByteSize() const
{
    return ((size + 31) / 32) * sizeof(uint32_t);
}
std::ostream &operator<<(std::ostream &os, const BitArray &bits)
{
    for (size_t i = 0; i < bits.BitSize(); ++i)
    {
        os << bits[i]; // Print each bit
    }
    return os;
}

__global__ void dispatch(const float3 *__restrict__ origins, const float3 *__restrict__ rays,
                         VoxelBuffer3D *__restrict__ chunks, VoxelBuffer3D *__restrict__ chunksData,
                         Bounds3Df *__restrict__ chunkBoundingBoxes, int factor,
                         float3 *__restrict__ results_point, float3 *__restrict__ results_normal,
                         int *__restrict__ results_steps, int count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count)
    {
        int steps;
        float3 normal;
        float3 pos;
        const float3 rayDir = normalize(rays[idx]);
        if (Raytrace(MAX_STEPS, origins[idx], rayDir, chunks[0], chunksData, chunkBoundingBoxes, factor, steps,
                     normal, pos))
        {
            results_point[idx] = pos;
        }
        else
        {
            results_point[idx] = make_float3(FLT_INF, FLT_INF, FLT_INF);
        }
        results_steps[idx] = steps;
        results_normal[idx] = normal;
    }
}

__device__ bool aabb_contains(const float3 &pos, const float3 &min, const float3 &max)
{
    return pos.x >= min.x && pos.x <= max.x && pos.y >= min.y && pos.y <= max.y && pos.z >= min.z && pos.z <= max.z;
}

// pos is in grid units. unitsPerT is how many of those units the ray moves per t
// (negative when traveling toward -axis). A ray that starts exactly on a cell
// boundary while traveling negative is already in the cell on the negative side;
// truncating toward zero would keep it in the cell it is leaving.
__device__ void SetupGridCell(float pos, float unitsPerT, int &cell, float &tMax)
{
    cell = static_cast<int>(floorf(pos));
    if (unitsPerT < 0.0f && pos == static_cast<float>(cell))
        --cell;
    if (unitsPerT != 0.0f)
    {
        const int step = unitsPerT > 0.0f ? 1 : -1;
        const float boundary = static_cast<float>(cell + (step > 0));
        tMax = (boundary - pos) / unitsPerT;
    }
    else
    {
        tMax = FLT_INF;
    }
}

// tMax - tDelta is NaN when an axis is parallel (both inf). Ignore that axis.
__device__ float AxisEntryTime(float tMax, float tDelta, float dir)
{
    return (dir != 0.0f) ? (tMax - tDelta) : -FLT_INF;
}

__device__ float AxisExitTime(float tMax, float dir)
{
    return (dir != 0.0f) ? tMax : FLT_INF;
}

__device__ bool RayIntersectsAABB(const float3 &start, const float3 &direction, const float3 &bmin, const float3 &bmax,
                                  float3 *out_intersect, float3 *out_normal)
{
    // Slab test. Parallel axes are rejected when the origin is outside the slab
    // instead of substituting a tiny direction (that both misses and false-hits).
    // The reported normal points along the ray (into the box), matching DDA.
    // A ray that starts inside reports a zero normal and the origin itself.
    const float origin[3] = {start.x, start.y, start.z};
    const float dir[3] = {direction.x, direction.y, direction.z};
    const float boxMin[3] = {bmin.x, bmin.y, bmin.z};
    const float boxMax[3] = {bmax.x, bmax.y, bmax.z};

    float tEnter = -FLT_INF;
    float tExit = FLT_INF;
    int enterAxis = -1;
    float enterSign = 1.0f;

    for (int axis = 0; axis < 3; ++axis)
    {
        if (fabsf(dir[axis]) <= FLT_EPS_DDA)
        {
            if (origin[axis] < boxMin[axis] || origin[axis] > boxMax[axis])
                return false;
            continue;
        }
        const float inv = 1.0f / dir[axis];
        float t1 = (boxMin[axis] - origin[axis]) * inv;
        float t2 = (boxMax[axis] - origin[axis]) * inv;
        if (t1 > t2)
        {
            const float swap = t1;
            t1 = t2;
            t2 = swap;
        }
        if (t1 > tEnter)
        {
            tEnter = t1;
            enterAxis = axis;
            enterSign = dir[axis] > 0.0f ? 1.0f : -1.0f;
        }
        if (t2 < tExit)
            tExit = t2;
        if (tExit < tEnter)
            return false;
    }

    if (tExit < 0.0f)
        return false;

    const bool startedInside = !(tEnter > 0.0f);
    const float tHit = startedInside ? 0.0f : tEnter;
    if (out_intersect)
    {
        *out_intersect = make_float3(start.x + tHit * direction.x, start.y + tHit * direction.y,
                                     start.z + tHit * direction.z);
    }
    if (out_normal)
    {
        if (!startedInside && enterAxis >= 0)
        {
            *out_normal = make_float3(enterAxis == 0 ? enterSign : 0.0f, enterAxis == 1 ? enterSign : 0.0f,
                                      enterAxis == 2 ? enterSign : 0.0f);
        }
        else
        {
            *out_normal = make_float3(0.0f, 0.0f, 0.0f);
        }
    }
    return true;
}

__device__ void DDARayTraversal(const DDARayParams<float3, 3> &Params, DDARayResults<float3> &Results)
{
    float x = Params.start.x;
    float y = Params.start.y;
    float z = Params.start.z;

    float dx = Params.direction.x;
    float dy = Params.direction.y;
    float dz = Params.direction.z;

    // start tracing
    int depth = Params.VoxelBuffer.dimensions[2];
    int rows = Params.VoxelBuffer.dimensions[1];
    int cols = Params.VoxelBuffer.dimensions[0];

    int step_x = (dx > 0) ? 1 : -1;
    int step_y = (dy > 0) ? 1 : -1;
    int step_z = (dz > 0) ? 1 : -1;

    float tDelta_x = (dx != 0) ? fabs(1.0f / dx) : FLT_INF;
    float tDelta_y = (dy != 0) ? fabs(1.0f / dy) : FLT_INF;
    float tDelta_z = (dz != 0) ? fabs(1.0f / dz) : FLT_INF;

    int cell_x, cell_y, cell_z;
    float tMax_x, tMax_y, tMax_z;
    SetupGridCell(x, dx, cell_x, tMax_x);
    SetupGridCell(y, dy, cell_y, tMax_y);
    SetupGridCell(z, dz, cell_z, tMax_z);

    DDARayResults<float3> returnResults;
    returnResults.HitIntersectedPoint = make_float3(x, y, z);
    returnResults.HitNormal = make_float3(0.0f, 0.0f, 0.0f);
    returnResults.hit = false;
    returnResults.isOutOfBounds = false;
    returnResults.stepsTaken = 0;

    auto grid = Params.VoxelBuffer.grid;
    uint32_t* gridRaw = grid.Raw();
    bool exit = false;
    const bool hasPerVoxelBounds = (Params.per_voxel_bounds != nullptr);
    const bool hasTraversalBounds = (Params.bounds != nullptr);
    const float invPerVoxelBoundsScale = hasPerVoxelBounds ? (1.0f / Params.per_voxel_bounds_scale) : 0.0f;

    int bounds_min_x = 0;
    int bounds_min_y = 0;
    int bounds_min_z = 0;
    int bounds_max_x = 0;
    int bounds_max_y = 0;
    int bounds_max_z = 0;
    if (hasTraversalBounds)
    {
        bounds_min_x = Params.bounds->min.x;
        bounds_min_y = Params.bounds->min.y;
        bounds_min_z = Params.bounds->min.z;
        bounds_max_x = Params.bounds->max.x;
        bounds_max_y = Params.bounds->max.y;
        bounds_max_z = Params.bounds->max.z;
    }

    bool IsOnEdge = cell_x == cols || cell_y == rows || cell_z == depth;
    int edgePadding_x = 0;
    int edgePadding_y = 0;
    int edgePadding_z = 0;
    if (IsOnEdge)
    {
        if (dx < 0)
        {
            edgePadding_x = 1;
        }
        if (dy < 0)
        {
            edgePadding_y = 1;
        }
        if (dz < 0)
        {
            edgePadding_z = 1;
        }
    }

    for (int step = 0; step < Params.max_steps; ++step)
    {
        bool skipCheck = Params.takeInitialStep && step == 0;

        if (!skipCheck)
        {
            if ((unsigned)cell_x < (unsigned)(cols + edgePadding_x) &&
                (unsigned)cell_y < (unsigned)(rows + edgePadding_y) &&
                (unsigned)cell_z < (unsigned)(depth + edgePadding_z))
            {
                int clamped_x = (cell_x < 0) ? 0 : ((cell_x >= cols) ? (cols - 1) : cell_x);
                int clamped_y = (cell_y < 0) ? 0 : ((cell_y >= rows) ? (rows - 1) : cell_y);
                int clamped_z = (cell_z < 0) ? 0 : ((cell_z >= depth) ? (depth - 1) : cell_z);
                returnResults.HitCell = make_float3(clamped_x, clamped_y, clamped_z);

                int idx = GetSampleIndex(clamped_x, clamped_y, clamped_z, cols, rows);
                bool occupied = ((gridRaw[idx >> 5] >> (idx & 31)) & 1u) != 0;

                if (hasPerVoxelBounds)
                {
                    if (occupied)
                    {
                        const auto& voxelBound = Params.per_voxel_bounds[idx];
                        float bmin_x = voxelBound.min.x * invPerVoxelBoundsScale + clamped_x;
                        float bmin_y = voxelBound.min.y * invPerVoxelBoundsScale + clamped_y;
                        float bmin_z = voxelBound.min.z * invPerVoxelBoundsScale + clamped_z;
                        float bmax_x = (voxelBound.max.x + 1.0f) * invPerVoxelBoundsScale + clamped_x;
                        float bmax_y = (voxelBound.max.y + 1.0f) * invPerVoxelBoundsScale + clamped_y;
                        float bmax_z = (voxelBound.max.z + 1.0f) * invPerVoxelBoundsScale + clamped_z;
                        if (bmin_x <= bmax_x)
                        {
                            float3 aabb_normal = make_float3(0, 0, 0);
                            float3 aabb_pos = make_float3(0, 0, 0);
                            if (RayIntersectsAABB(Params.start, Params.direction,
                                                  make_float3(bmin_x, bmin_y, bmin_z), make_float3(bmax_x, bmax_y, bmax_z),
                                                  &aabb_pos, &aabb_normal))
                            {
                                returnResults.hit = true;
                                // A zero normal means the ray started inside the tight bounds,
                                // so keep the face normal from the step that entered this cell.
                                if (aabb_normal.x != 0.0f || aabb_normal.y != 0.0f || aabb_normal.z != 0.0f)
                                    returnResults.HitNormal = aabb_normal;
                                returnResults.HitIntersectedPoint = aabb_pos;
                                exit = true;
                            }
                        }
                    }
                }
                else
                {
                    if (occupied)
                    {
                        returnResults.hit = true;
                        exit = true;
                    }
                }
            }
            else
            {
                returnResults.isOutOfBounds = true;
                exit = true;
            }
        }

        float intersect_x = 0;
        float intersect_y = 0;
        float intersect_z = 0;
        if (tMax_x < tMax_y && tMax_x < tMax_z)
        {
            intersect_x = cell_x + (step_x > 0);
            intersect_y = y + (tMax_x * dy);
            intersect_z = z + (tMax_x * dz);
            cell_x += step_x;
            tMax_x += tDelta_x;
            if (!exit)
                returnResults.HitNormal = make_float3(step_x, 0, 0);
        }
        else if (tMax_y <= tMax_x && tMax_y < tMax_z)
        {
            intersect_x = x + (tMax_y * dx);
            intersect_y = cell_y + (step_y > 0);
            intersect_z = z + (tMax_y * dz);
            cell_y += step_y;
            tMax_y += tDelta_y;
            if (!exit)
                returnResults.HitNormal = make_float3(0, step_y, 0);
        }
        else
        {
            intersect_x = x + (tMax_z * dx);
            intersect_y = y + (tMax_z * dy);
            intersect_z = cell_z + (step_z > 0);
            cell_z += step_z;
            tMax_z += tDelta_z;
            if (!exit)
                returnResults.HitNormal = make_float3(0, 0, step_z);
        }
        if (!exit)
        {
            if (hasTraversalBounds)
            {
                // Check if the intersection point is within the bounds
                bool isOutOfBounds = (intersect_x < bounds_min_x || intersect_x > bounds_max_x ||
                                      intersect_y < bounds_min_y || intersect_y > bounds_max_y ||
                                      intersect_z < bounds_min_z || intersect_z > bounds_max_z);
                if (isOutOfBounds)
                {
                    returnResults.isOutOfBounds = true;
                    returnResults.stepsTaken += 1;
                    break;
                }
            }
            returnResults.stepsTaken += 1;
            returnResults.HitIntersectedPoint = make_float3(intersect_x, intersect_y, intersect_z);
        }
        else
        {
            returnResults.stepsTaken += 1;
            returnResults.NextCell = make_float3(cell_x, cell_y, cell_z);
            break;
        }
    }
    Results = returnResults;
}

__device__ bool Raytrace(int maxSteps, float3 origin, float3 ray, VoxelBuffer3D chunks, VoxelBuffer3D *chunksData,
                         Bounds3Df *chunkBoundingBoxes, int factor, int &out_steps, float3 &out_normal,
                         float3 &out_pos)
{

    int3 previous_cell = make_int3(-1, -1, -1);
    int total_steps = 0;

    float3 start = origin;
    const float invFactor = 1.0f / factor;
    start.x *= invFactor;
    start.y *= invFactor;
    start.z *= invFactor;

    float3 direction = ray;
    float3 start_normal = make_float3(0, 0, 0);
    if (!(start.x >= 0 && start.y >= 0 && start.z >= 0 && start.x < chunks.dimensions[0] &&
          start.y < chunks.dimensions[1] && start.z < chunks.dimensions[2]))
    {
        float3 intersect;
        if (RayIntersectsAABB(make_float3(start.x, start.y, start.z), direction,
                              make_float3(FLT_EPS_DDA, FLT_EPS_DDA, FLT_EPS_DDA),
                              make_float3(chunks.dimensions[0] - FLT_EPS_DDA, chunks.dimensions[1] - FLT_EPS_DDA,
                                          chunks.dimensions[2] - FLT_EPS_DDA),
                              &intersect, &start_normal))
        {
            // Clamp the entry point so that large t_min multiplications (camera far
            // outside) cannot push it fractionally outside the valid grid range.
            intersect.x = fmaxf(intersect.x, (float)FLT_EPS_DDA);
            intersect.y = fmaxf(intersect.y, (float)FLT_EPS_DDA);
            intersect.z = fmaxf(intersect.z, (float)FLT_EPS_DDA);
            intersect.x = fminf(intersect.x, chunks.dimensions[0] - (float)FLT_EPS_DDA);
            intersect.y = fminf(intersect.y, chunks.dimensions[1] - (float)FLT_EPS_DDA);
            intersect.z = fminf(intersect.z, chunks.dimensions[2] - (float)FLT_EPS_DDA);
            start = intersect;
        }
        else
        {
            // Ray entirely misses the voxel grid — no hit possible.
            out_normal = make_float3(0, 0, 0);
            out_steps  = 0;
            return false;
        }
    }
    out_normal = make_float3(0, 0, 0);
    float3 hitPosition = make_float3(0, 0, 0);
    bool hit = false;
    Bounds3Df chunkBounds{};
    chunkBounds.min = make_float3(0, 0, 0);
    chunkBounds.max = make_float3(factor, factor, factor);
    DDARayParams<float3, 3> params = DDARayParams<float3, 3>::Default(chunks, start, direction);
    params.per_voxel_bounds = chunkBoundingBoxes;
    params.per_voxel_bounds_scale = factor;

    while (total_steps < maxSteps)
    {
        float3 start_high_res;
        params.start = start;
        DDARayResults<float3> results;
        DDARayTraversal(params, results);

        total_steps += results.stepsTaken;
        start_high_res = make_float3(results.HitIntersectedPoint.x * factor, results.HitIntersectedPoint.y * factor,
                                     results.HitIntersectedPoint.z * factor);
        hitPosition = start_high_res;
        if (results.hit && !results.isOutOfBounds)
        {
            int hitCellX = static_cast<int>(results.HitCell.x);
            int hitCellY = static_cast<int>(results.HitCell.y);
            int hitCellZ = static_cast<int>(results.HitCell.z);

            if (previous_cell.x == hitCellX &&
                previous_cell.y == hitCellY &&
                previous_cell.z == hitCellZ)
            {
                break;
            }
            previous_cell = make_int3(hitCellX, hitCellY, hitCellZ);

            start_high_res.x -= hitCellX * factor;
            start_high_res.y -= hitCellY * factor;
            start_high_res.z -= hitCellZ * factor;

            int index = GetSampleIndex(hitCellX, hitCellY, hitCellZ, chunks.dimensions[0], chunks.dimensions[1]);
            VoxelBuffer3D chunkData = chunksData[index];
            DDARayParams<float3, 3> params_hr = DDARayParams<float3, 3>::Default(chunkData, start_high_res, direction);
            params_hr.bounds = &chunkBounds;
            DDARayResults<float3> results_hr;
            DDARayTraversal(params_hr, results_hr);

            total_steps += results_hr.stepsTaken;
            hitPosition = make_float3(results_hr.HitIntersectedPoint.x + hitCellX * factor,
                                      results_hr.HitIntersectedPoint.y + hitCellY * factor,
                                      results_hr.HitIntersectedPoint.z + hitCellZ * factor);

            if (!results_hr.hit)
            {
                start = hitPosition;
                start.x *= invFactor;
                start.y *= invFactor;
                start.z *= invFactor;

                if (results_hr.isOutOfBounds)
                {
                    // projected cell
                    int cx = static_cast<int>(start.x);
                    int cy = static_cast<int>(start.y);
                    int cz = static_cast<int>(start.z);
                    bool projectedCellIsSame = hitCellX == cx && hitCellY == cy && hitCellZ == cz;

                    // apply the smallest diff to start
                    if (projectedCellIsSame)
                    {
                        // first apply eps to see if it crosses chunk border
                        if (hitCellX == cx)
                        {
                            start.x = direction.x < 0 ? nextafterf(start.x, -FLT_INF) : nextafterf(start.x, FLT_INF);
                        }
                        if (hitCellY == cy)
                        {
                            start.y = direction.y < 0 ? nextafterf(start.y, -FLT_INF) : nextafterf(start.y, FLT_INF);
                        }
                        if (hitCellZ == cz)
                        {
                            start.z = direction.z < 0 ? nextafterf(start.z, -FLT_INF) : nextafterf(start.z, FLT_INF);
                        }

                        // projected cell
                        int cx = static_cast<int>(start.x);
                        int cy = static_cast<int>(start.y);
                        int cz = static_cast<int>(start.z);
                        projectedCellIsSame = hitCellX == cx && hitCellY == cy && hitCellZ == cz;

                        // if projected cell is still the same, apply the smallest diff
                        if (projectedCellIsSame)
                        {
                            // find the smallest diff to the next cell
                            float3 diff = make_float3(results.NextCell.x - start.x, results.NextCell.y - start.y, results.NextCell.z - start.z);
                            float3 absDiff = make_float3(fabsf(diff.x), fabsf(diff.y), fabsf(diff.z));
                            if (absDiff.x < absDiff.y && absDiff.x < absDiff.z)
                            {
                                start.x += diff.x;
                            }
                            else if (absDiff.y < absDiff.x && absDiff.y < absDiff.z)
                            {
                                start.y += diff.y;
                            }
                            else
                            {
                                start.z += diff.z;
                            }
                        }
                    }
                }

                continue;
            }
            else
            {
                // steps taken was 0, use chunk's normal
                if (results_hr.stepsTaken == 0)
                {
                    out_normal = results.HitNormal;
                }
                else
                {
                    out_normal = results_hr.HitNormal;
                }
                hit = true;
                break;
            }
        }
        else
        {
            break;
        }
    }

    out_steps = total_steps;
    if (hit)
    {
        out_pos = hitPosition;
        if (total_steps == 0)
        {
            out_pos = start * factor;
            out_normal = start_normal;
        }
    }
    return hit;
}

void VoxelRaytracer3D::UploadVoxelBuffer(const GPUDDA::VoxelBuffer3D &buff)
{

    if (gpu_VoxelBuffer != nullptr)
    {
        if (gpu_VoxelBufferGridData != nullptr)
        {
            cudaFree(gpu_VoxelBufferGridData);
            gpu_VoxelBufferGridData = nullptr;
        }
        cudaFree(gpu_VoxelBuffer);
        gpu_VoxelBuffer = nullptr;
    }

    dimensions.x = buff.dimensions[0];
    dimensions.y = buff.dimensions[1];
    dimensions.z = buff.dimensions[2];

    VoxelBuffer3D temp;
    temp.grid = BitArray(buff.grid, true);
    gpu_VoxelBufferGridData = temp.grid.Raw();
    temp.dimensions[0] = buff.dimensions[0];
    temp.dimensions[1] = buff.dimensions[1];
    temp.dimensions[2] = buff.dimensions[2];

    cudaMalloc((void **)&gpu_VoxelBuffer, sizeof(GPUDDA::VoxelBuffer3D));
    cudaMemcpy(gpu_VoxelBuffer, &temp, sizeof(GPUDDA::VoxelBuffer3D), cudaMemcpyHostToDevice);
}

void VoxelRaytracer3D::UploadVoxelBufferDatas(GPUDDA::VoxelBuffer3D *buff, size_t count)
{
    if (gpu_VoxelBufferDatas != nullptr)
    {
        for (auto *ptr : gpu_VoxelBufferDataGridPointers)
        {
            if (ptr != nullptr)
            {
                cudaFree(ptr);
            }
        }
        gpu_VoxelBufferDataGridPointers.clear();
        cudaFree(gpu_VoxelBufferDatas);
        gpu_VoxelBufferDatas = nullptr;
    }

    GPUDDA::VoxelBuffer3D *temp = new GPUDDA::VoxelBuffer3D[count];
    gpu_VoxelBufferDataGridPointers.reserve(count);
    for (size_t i = 0; i < count; i++)
    {
        temp[i].dimensions[0] = buff[i].dimensions[0];
        temp[i].dimensions[1] = buff[i].dimensions[1];
        temp[i].dimensions[2] = buff[i].dimensions[2];
        temp[i].grid = BitArray(buff[i].grid, true);
        gpu_VoxelBufferDataGridPointers.push_back(temp[i].grid.Raw());
    }
    auto memSize = sizeof(GPUDDA::VoxelBuffer3D) * count;
    cudaMalloc((void **)&gpu_VoxelBufferDatas, memSize);
    cudaMemcpy(gpu_VoxelBufferDatas, temp, memSize, cudaMemcpyHostToDevice);
    delete[] temp;
}

void VoxelRaytracer3D::UploadVoxelBufferDataBounds(Bounds3Df *bounds, size_t count)
{
    if (gpu_VoxelBufferDataBounds != nullptr)
    {
        cudaFree(gpu_VoxelBufferDataBounds);
        gpu_VoxelBufferDataBounds = nullptr;
    }
    auto memSize = sizeof(Bounds3Df) * count;
    cudaMalloc((void **)&gpu_VoxelBufferDataBounds, memSize);
    cudaMemcpy(gpu_VoxelBufferDataBounds, bounds, memSize, cudaMemcpyHostToDevice);
}

// ---------------------------------------------------------------------------
// RaytraceCascade: two-level DDA with brick-pool lookup + distance-field skipping
// through ONE cascade.  origin / out_pos are in that cascade's grid units
// (1 cell = factor units).  ignoreInsideHit is set when the ray was handed over
// from a finer cascade: a coarse voxel that already contains the hand-over point
// must not report a zero-normal ("started inside") hit.
//
// tLimit bounds the walk (in cells along the ray from `origin`); entryNormal is the face the
// ray entered through when `origin` is not the ray's start (hand-over points).
// A super-chunk that has no data yet (SC_NOT_RESIDENT) is not treated as air: when out_handover is
// given the trace stops at its entry and reports the ray parameter there (cells), and the caller
// continues the ray in the next coarser cascade from that point (it covers the same space).  Without
// out_handover (coarsest cascade) such a super-chunk is skipped as air.
// ---------------------------------------------------------------------------


__device__ unsigned long long g_traceStats[TRACE_STAT_STRIPES * STAT_COUNT];
DEVICE_VARIABLE(int, g_traceStatsOn)


// One axis of ReenterGrid. tMax is absolute (time from the ray origin), matching the outer DDA.
// SetupGridCell's value is relative to the point at `t`; adding `t` makes it absolute.
// A point that lands exactly on a plane while traveling negative belongs to the cell it is
// entering. floor() alone keeps the cell being left, whose min face then has a zero crossing
// time, and the brick walk starts outside that brick (voxel -1) and drops it. Rays that stay
// on a chunk plane — the camera is sitting on that plane — then never hit the column.
__device__ __forceinline__ void ReenterAxis(float origin, float dir, float t, int& cell, float& tMax)
{
    SetupGridCell(origin + t * dir, dir, cell, tMax);
    if (dir != 0.0f)
    {
        tMax += t;
        // Rounding can put the crossing slightly behind t, which steps out of the cell immediately.
        if (!(tMax > t))
            tMax = nextafterf(t, FLT_INF);
    }
}

// Puts the outer DDA at ray parameter t: the cell containing the point and its next boundary crossings.
__device__ __forceinline__ void ReenterGrid(float t, float ox, float oy, float oz, float dx, float dy, float dz,
    int& cx, int& cy, int& cz, float& tmx, float& tmy, float& tmz)
{
    ReenterAxis(ox, dx, t, cx, tmx);
    ReenterAxis(oy, dy, t, cy, tmy);
    ReenterAxis(oz, dz, t, cz, tmz);
}

// Voxel index of a brick-local coordinate that has already been clamped into [0, bd).
// SetupGridCell steps off the min face when the coordinate is 0 and the axis travels negative,
// which is outside the brick, so the walk exits before testing anything. The face belongs to
// voxel 0 (or the last voxel on the max face). tMax is one voxel of travel: the entry time
// (tMax - tDelta) stays 0, and a ray grazing the chunk plane reaches the ground along the
// other axes before this one steps off the face.
__device__ __forceinline__ void SetupBrickAxis(float localPos, float dir, int bd, int& voxel, float& tMax)
{
    SetupGridCell(localPos, dir, voxel, tMax);
    if ((unsigned)voxel < (unsigned)bd)
        return;
    voxel = voxel < 0 ? 0 : bd - 1;
    tMax = dir != 0.0f ? fabsf(1.0f / dir) : FLT_INF;
}

__device__ bool RaytraceCascadeImpl(int maxSteps, float3 origin, float3 ray,
    const CascadeView& view, const uint32_t* pool, int3 dims, int factor, bool ignoreInsideHit,
    float tLimit, float3 entryNormal,
    int& out_steps, float3& out_normal, float3& out_pos, int* out_lod, float* out_handover)
{
    float3 start = origin;
    const float invFactor = 1.0f / (float)factor;
    start.x *= invFactor;
    start.y *= invFactor;
    start.z *= invFactor;

    const int lW = dims.x;
    const int lH = dims.y;
    const int lD = dims.z;
    const int tilesX = lW >> 3;
    const int tilesY = lH >> 3;

    // ---- Clip start to the low-res grid AABB ----
    float3 start_normal = entryNormal;
    if (!(start.x >= 0 && start.y >= 0 && start.z >= 0 &&
          start.x < lW && start.y < lH && start.z < lD))
    {
        float3 intersect;
        if (!RayIntersectsAABB(start, ray,
            make_float3((float)FLT_EPS_DDA, (float)FLT_EPS_DDA, (float)FLT_EPS_DDA),
            make_float3(lW - (float)FLT_EPS_DDA, lH - (float)FLT_EPS_DDA, lD - (float)FLT_EPS_DDA),
            &intersect, &start_normal))
        {
            return false;
        }
        // Clamp the entry point so that large t_min multiplications (camera far
        // outside) cannot push it fractionally outside the valid grid range.
        intersect.x = fmaxf(intersect.x, (float)FLT_EPS_DDA);
        intersect.y = fmaxf(intersect.y, (float)FLT_EPS_DDA);
        intersect.z = fmaxf(intersect.z, (float)FLT_EPS_DDA);
        intersect.x = fminf(intersect.x, lW - (float)FLT_EPS_DDA);
        intersect.y = fminf(intersect.y, lH - (float)FLT_EPS_DDA);
        intersect.z = fminf(intersect.z, lD - (float)FLT_EPS_DDA);
        start = intersect;
    }

    // ---- Outer DDA setup (low-res-cell coordinate space) ----
    //   t-parameter: pos_lowres = start + t * ray  (ray is world-space normalised,
    //   so t=1 moves 1 world unit = 1/factor low-res units).
    //   Cell boundary crossings in low-res space are handled correctly because
    //   `start` is in low-res coords and `ray` has a consistent t-unit.
    const float ox = start.x, oy = start.y, oz = start.z;
    const float dx = ray.x,  dy = ray.y,   dz = ray.z;

    const int sx = (dx > 0.0f) ? 1 : -1;
    const int sy = (dy > 0.0f) ? 1 : -1;
    const int sz = (dz > 0.0f) ? 1 : -1;

    const float tdx = (dx != 0.0f) ? fabsf(1.0f / dx) : FLT_INF;
    const float tdy = (dy != 0.0f) ? fabsf(1.0f / dy) : FLT_INF;
    const float tdz = (dz != 0.0f) ? fabsf(1.0f / dz) : FLT_INF;
    const float invDx = (dx != 0.0f) ? 1.0f / dx : 0.0f;
    const float invDz = (dz != 0.0f) ? 1.0f / dz : 0.0f;

    int cx, cy, cz;
    float tmx, tmy, tmz;
    SetupGridCell(ox, dx, cx, tmx);
    SetupGridCell(oy, dy, cy, tmy);
    SetupGridCell(oz, dz, cz, tmz);

    float3 hitNormal = start_normal;
    float3 hitPos    = make_float3(0.0f, 0.0f, 0.0f);
    bool   hit       = false;
    int    total     = 0;
    // True while the ray is still inside the solid region it was handed over in (see ignoreInsideHit).
    bool   insideRun = false;

    const uint32_t* gridRaw = view.occupancy;
    const uint8_t*  distField = view.dist;
    const int   baseBrickDim = factor;
    int   hitLod = 0;
    int   innerSteps = 0, handovers = 0, dfSkipped = 0;   // trace stats
    constexpr int kMaxSolidRunCells = 2;
    int   failedCol = -1;      // column whose top skip did not apply (not retried while inside it)
    int   columnSkips = 0;
    int   solidRunCells = 0;

    // Helper lambda (expressed as a macro to avoid CUDA lambda pitfalls):
    // Advances outer DDA one step, updating cx/cy/cz, tmx/tmy/tmz, hitNormal.
#define DDA_OUTER_STEP()                                      \
    {                                                         \
        ++total;                                              \
        if (tmx < tmy && tmx < tmz) {                         \
            cx += sx; tmx += tdx;                             \
            hitNormal = make_float3((float)sx, 0.0f, 0.0f);   \
        } else if (tmy <= tmx && tmy < tmz) {                 \
            cy += sy; tmy += tdy;                             \
            hitNormal = make_float3(0.0f, (float)sy, 0.0f);   \
        } else {                                              \
            cz += sz; tmz += tdz;                             \
            hitNormal = make_float3(0.0f, 0.0f, (float)sz);   \
        }                                                     \
    }

    for (int step = 0; step < maxSteps; ++step)
    {
        // ---- Out-of-bounds: ray left the grid ----
        if ((unsigned)cx >= (unsigned)lW ||
            (unsigned)cy >= (unsigned)lH ||
            (unsigned)cz >= (unsigned)lD)
            break;

        // Virtual cell -> physical slot of the toroidal grid.  The offset is already reduced
        // modulo the grid size on the host and the cell is inside the grid (checked above), so
        // one conditional subtraction wraps it (an integer modulo by a runtime value is slow).
        int tcx = cx + view.cell_offset.x;
        int tcy = cy + view.cell_offset.y;
        int tcz = cz + view.cell_offset.z;
        if (tcx >= lW) tcx -= lW;
        if (tcy >= lH) tcy -= lH;
        if (tcz >= lD) tcz -= lD;

        const uint32_t chunkIdx = ((static_cast<uint32_t>(tcx) >> 3)
            + (static_cast<uint32_t>(tcy) >> 3) * static_cast<uint32_t>(tilesX)
            + (static_cast<uint32_t>(tcz) >> 3) * static_cast<uint32_t>(tilesX) * static_cast<uint32_t>(tilesY)) * 512u
            + Morton3D_8(static_cast<uint32_t>(tcx) & 7u, static_cast<uint32_t>(tcy) & 7u, static_cast<uint32_t>(tcz) & 7u);
        const bool occupied = ((LoadU32(gridRaw + (chunkIdx >> 5)) >> (chunkIdx & 31)) & 1u) != 0;

        // Bounded walk (fallback segment): stop at the first cell entered after the limit.
        if (tLimit < FLT_INF)
        {
            const float tCell = fmaxf(AxisEntryTime(tmx, tdx, dx),
                                fmaxf(AxisEntryTime(tmy, tdy, dy), AxisEntryTime(tmz, tdz, dz)));
            if (tCell > tLimit) break;
        }

        if (!occupied)
        {
            insideRun = false;
            // ---- 2.5D column skip ----
            // Each super-chunk column (8 x 8 cells) knows the row above the highest content a ray can
            // meet in it (including coarser-cascade fallback content where it has no data).  A ray that
            // stays above it while crossing the column leaves it in one step; a descending ray that is
            // above it drops straight to it.  Unlike the distance fields this works right after chunks
            // stream in, and it handles rays skimming over the terrain and sky rays.
            {
                const int col = (tcx >> 3) + (tcz >> 3) * (lW >> 3);
                if (col != failedCol)
                {
                    const int topW = LoadI32(view.col_top + col);
                    const float top = topW == INT_MIN ? -1e9f : (float)(topW - view.cell_base_y);
                    const float tA = fmaxf(0.0f, fmaxf(AxisEntryTime(tmx, tdx, dx),
                                             fmaxf(AxisEntryTime(tmy, tdy, dy), AxisEntryTime(tmz, tdz, dz))));
                    const int rx0 = cx & ~7, rz0 = cz & ~7;
                    const float tBx = dx > 0.0f ? ((float)(rx0 + 8) - ox) * invDx : (dx < 0.0f ? ((float)rx0 - ox) * invDx : FLT_INF);
                    const float tBz = dz > 0.0f ? ((float)(rz0 + 8) - oz) * invDz : (dz < 0.0f ? ((float)rz0 - oz) * invDz : FLT_INF);
                    const float tB = fminf(tBx, tBz);
                    const float yA = oy + tA * dy;
                    float tSkip = -1.0f;
                    if (fminf(yA, oy + tB * dy) >= top) tSkip = tB;                  // above it all the way
                    else if (dy < 0.0f && yA > top + 1e-3f) tSkip = (top - oy) / dy;  // drop to the top
                    if (tSkip > tA + 1e-4f)
                    {
                        if (!(tSkip < tLimit)) break;    // bounded walk (fallback segment) ends in the gap
                        float3 skipNormal = tSkip == tB ? (tBx <= tBz ? make_float3((float)sx, 0.0f, 0.0f) : make_float3(0.0f, 0.0f, (float)sz))
                                                        : make_float3(0.0f, (float)sy, 0.0f);
                        // A ray that clears this column can clear the next ones too. Keep jumping
                        // while the ray stays above each column top for the whole crossing.
                        if (tSkip == tB)
                        {
                            int walkedCol = col;
                            int hx = cx, hz = cz;
                            bool exitX = tBx <= tBz;
                            for (int hop = 0; hop < 64; ++hop)
                            {
                                // Step into the neighbouring column across the face just crossed.
                                // The cell walk is recovered once, after the chain ends.
                                if (exitX)
                                {
                                    if (dx == 0.0f) break;
                                    hx = dx > 0.0f ? (hx & ~7) + 8 : (hx & ~7) - 1;
                                }
                                else
                                {
                                    if (dz == 0.0f) break;
                                    hz = dz > 0.0f ? (hz & ~7) + 8 : (hz & ~7) - 1;
                                }
                                const float yEnter = oy + (tSkip + 1e-4f) * dy;
                                int hy = static_cast<int>(floorf(yEnter));
                                if (dy < 0.0f && yEnter == static_cast<float>(hy))
                                    --hy;
                                if ((unsigned)hx >= (unsigned)lW || (unsigned)hy >= (unsigned)lH || (unsigned)hz >= (unsigned)lD)
                                    break;
                                int htx = hx + view.cell_offset.x;
                                int htz = hz + view.cell_offset.z;
                                if (htx >= lW) htx -= lW;
                                if (htz >= lD) htz -= lD;
                                const int nextCol = (htx >> 3) + (htz >> 3) * (lW >> 3);
                                if (nextCol == walkedCol) break;
                                const int topW2 = LoadI32(view.col_top + nextCol);
                                const float top2 = topW2 == INT_MIN ? -1e9f : (float)(topW2 - view.cell_base_y);
                                const int nx0 = hx & ~7, nz0 = hz & ~7;
                                const float nBx = dx > 0.0f ? ((float)(nx0 + 8) - ox) * invDx : (dx < 0.0f ? ((float)nx0 - ox) * invDx : FLT_INF);
                                const float nBz = dz > 0.0f ? ((float)(nz0 + 8) - oz) * invDz : (dz < 0.0f ? ((float)nz0 - oz) * invDz : FLT_INF);
                                const float nB = fminf(nBx, nBz);
                                if (!(nB > tSkip + 1e-4f) || fminf(yEnter, oy + nB * dy) < top2)
                                    break;
                                if (!(nB < tLimit)) { tSkip = nB; break; }
                                tSkip = nB;
                                exitX = nBx <= nBz;
                                skipNormal = exitX ? make_float3((float)sx, 0.0f, 0.0f) : make_float3(0.0f, 0.0f, (float)sz);
                                walkedCol = nextCol;
                                ++columnSkips;
                            }
                        }
                        ReenterGrid(tSkip + 1e-4f, ox, oy, oz, dx, dy, dz, cx, cy, cz, tmx, tmy, tmz);
                        hitNormal = skipNormal;
                        ++total;
                        ++columnSkips;
                        continue;
                    }
                    failedCol = col;
                }
            }
            const uint32_t scd = LoadU8(view.sc_dist + (chunkIdx >> 9));
            if (scd & SC_NOT_RESIDENT)
            {
                // This super-chunk has no data yet.
                const float tA = fmaxf(0.0f, fmaxf(AxisEntryTime(tmx, tdx, dx),
                                        fmaxf(AxisEntryTime(tmy, tdy, dy), AxisEntryTime(tmz, tdz, dz))));
                if (out_handover)
                {
                    // The next coarser cascade continues the ray from here.  (Tracing just this
                    // super-chunk through it and coming back cost a call per super-chunk without data,
                    // with all the cascade setup: that made the first seconds of streaming and fast
                    // flights crawl.  Behind a missing chunk the ray now sees the coarser version.)
                    *out_handover = tA;
                    ++handovers;
                    goto done;
                }
                // Coarsest cascade: nothing to fall back to, jump straight out of the super-chunk.
                const int lox = cx & ~7, loy = cy & ~7, loz = cz & ~7;
                const float tBx = dx > 0.0f ? ((float)(lox + 8) - ox) / dx : (dx < 0.0f ? ((float)lox - ox) / dx : FLT_INF);
                const float tBy = dy > 0.0f ? ((float)(loy + 8) - oy) / dy : (dy < 0.0f ? ((float)loy - oy) / dy : FLT_INF);
                const float tBz = dz > 0.0f ? ((float)(loz + 8) - oz) / dz : (dz < 0.0f ? ((float)loz - oz) / dz : FLT_INF);
                const float tB = fminf(tBx, fminf(tBy, tBz));
                if (!(tB < tLimit)) break;
                ReenterGrid(tB + 1e-4f, ox, oy, oz, dx, dy, dz, cx, cy, cz, tmx, tmy, tmz);
                hitNormal = tB == tBx ? make_float3((float)sx, 0.0f, 0.0f)
                          : (tB == tBy ? make_float3(0.0f, (float)sy, 0.0f) : make_float3(0.0f, 0.0f, (float)sz));
                ++total;
                continue;
            }            // ---- Empty-space skip ----
            // Two conservative lower bounds on the Chebyshev distance (in cells) to the nearest
            // occupied cell; value d means cells [0..d-1] from the current one are empty.
            //  * distField: exact per-cell distance, rebuilt off-thread (all ones while stale);
            //  * super-chunk distance: always consistent with the uploaded occupancy, computed
            //    from the distance dSC (in 8-cell super-chunks) to the nearest non-empty or
            //    unloaded super-chunk: at least 8*(dSC-1) + 1 + the distance to the nearest face.
            // We skip d-1 EXTRA cells by actually stepping the DDA d-1 more times (so no
            // cell-coordinate desync); the standard step at the bottom advances 1 more cell.
            const int dSC = (int)(scd & 0x7Fu);
            int d = 1;
            if (dSC > 0)
            {
                // chunkIdx is a tiled Morton code of (tcx, tcy, tcz), so the local
                // coordinates are just the low 3 bits of the physical cell.
                const int lx = tcx & 7;
                const int ly = tcy & 7;
                const int lz = tcz & 7;
                const int face = min(min(min(lx, 7 - lx), min(ly, 7 - ly)), min(lz, 7 - lz));
                d = 8 * (dSC - 1) + 1 + face;
            }
            // The distance field is capped, so a super-chunk bound that already reaches the cap
            // cannot be improved by the per-cell load.
            if (distField && d < 48)
                d = max(d, (int)LoadU8(distField + chunkIdx));
            // ---- Distance-field skip ----
            // Skipped cells are cheap and bounded by the grid, so they do not use up the step budget.
            dfSkipped += d - 1;
            for (int k = 1; k < d; ++k)
            {
                if (tmx < tmy && tmx < tmz) {
                    cx += sx; tmx += tdx;
                    hitNormal = make_float3((float)sx, 0.0f, 0.0f);
                } else if (tmy <= tmx && tmy < tmz) {
                    cy += sy; tmy += tdy;
                    hitNormal = make_float3(0.0f, (float)sy, 0.0f);
                } else {
                    cz += sz; tmz += tdz;
                    hitNormal = make_float3(0.0f, 0.0f, (float)sz);
                }
                if ((unsigned)cx >= (unsigned)lW ||
                    (unsigned)cy >= (unsigned)lH ||
                    (unsigned)cz >= (unsigned)lD)
                    goto done;
            }
        }
        else
        {
            const uint32_t brickSlot = LoadU32(view.indices + chunkIdx);
            if (brickSlot == BRICK_SOLID)
            {
                // Uniform solid cell: nothing is stored, the ray hits where it enters.
                // hitNormal already holds the entry face (zero if the ray starts inside).
                const bool startedInside = hitNormal.x == 0.0f && hitNormal.y == 0.0f && hitNormal.z == 0.0f;
                if ((insideRun || (ignoreInsideHit && startedInside)) && solidRunCells < kMaxSolidRunCells)
                {
                    // Walk out of the solid region the ray was handed over in: neither its far
                    // side cells nor their faces are real surfaces.  Only a short way: a ray that is
                    // still in solid ground after that is buried (it would otherwise walk through the
                    // earth to the edge of the cascade).
                    insideRun = true;
                    ++solidRunCells;
                    DDA_OUTER_STEP();
                    continue;
                }
                const float tEntry = fmaxf(0.0f, fmaxf(AxisEntryTime(tmx, tdx, dx),
                                        fmaxf(AxisEntryTime(tmy, tdy, dy), AxisEntryTime(tmz, tdz, dz))));
                hitPos.x = (ox + tEntry * dx) * (float)factor;
                hitPos.y = (oy + tEntry * dy) * (float)factor;
                hitPos.z = (oz + tEntry * dz) * (float)factor;
                hitLod = (int)LoadU8(view.sc_lod + (chunkIdx / CELLS_PER_SC_TILE));
                hit = true;
                goto done;
            }
            if (brickSlot != BRICK_EMPTY)
            {
                // A brick's voxel resolution is set by its super-chunk's LOD.
                const int brickLod = (int)LoadU8(view.sc_lod + (chunkIdx / CELLS_PER_SC_TILE));
                const int   bd     = baseBrickDim >> brickLod;
                const float fbd    = (float)bd;
                const float inv_bd = 1.0f / fbd;

                const uint32_t header = LoadU32(pool + brickSlot);
                const uint32_t* brickData = pool + (size_t)brickSlot + 1;

                const float invBrickDim = inv_bd;
                const float3 boundsMin = make_float3(
                    (float)cx + (float)(header & 31u) * invBrickDim,
                    (float)cy + (float)((header >> 5) & 31u) * invBrickDim,
                    (float)cz + (float)((header >> 10) & 31u) * invBrickDim);
                const float3 boundsMax = make_float3(
                    (float)cx + (float)(((header >> 15) & 31u) + 1u) * invBrickDim,
                    (float)cy + (float)(((header >> 20) & 31u) + 1u) * invBrickDim,
                    (float)cz + (float)(((header >> 25) & 31u) + 1u) * invBrickDim);
                float3 boundsEntry;
                float3 boundsNormal;
                if (!RayIntersectsAABB(make_float3(ox, oy, oz), ray,
                    boundsMin, boundsMax, &boundsEntry, &boundsNormal))
                {
                    insideRun = false;   // the ray crosses this brick without touching its voxels
                    DDA_OUTER_STEP();
                    continue;
                }
                // Non-zero only when the ray actually enters the tight bounds.
                // A zero normal means we started inside them; keep the cell-entry normal.
                if (boundsNormal.x != 0.0f || boundsNormal.y != 0.0f || boundsNormal.z != 0.0f)
                    hitNormal = boundsNormal;

                // tmx/tmy/tmz are the next boundary crossings. Subtracting tDelta
                // recovers the time this cell was entered. Parallel axes are inf-inf
                // and must be ignored or the entry time becomes NaN.
                float tEntry = fmaxf(0.0f, fmaxf(AxisEntryTime(tmx, tdx, dx),
                                        fmaxf(AxisEntryTime(tmy, tdy, dy), AxisEntryTime(tmz, tdz, dz))));
                const float tExit = fminf(fminf(AxisExitTime(tmx, dx),
                                    fminf(AxisExitTime(tmy, dy), AxisExitTime(tmz, dz))), tLimit);

                float boundsEntryT = 0.0f;
                const float adx = fabsf(dx), ady = fabsf(dy), adz = fabsf(dz);
                if (adx >= ady && adx >= adz && dx != 0.0f)
                    boundsEntryT = (boundsEntry.x - ox) / dx;
                else if (ady >= adz && dy != 0.0f)
                    boundsEntryT = (boundsEntry.y - oy) / dy;
                else if (dz != 0.0f)
                    boundsEntryT = (boundsEntry.z - oz) / dz;
                // A near-zero dominant component turns a tiny intersection error into a t that
                // is past this cell, and the brick is then skipped entirely. Keep the advance
                // inside the cell the outer DDA is visiting.
                if (boundsEntryT > tEntry && boundsEntryT <= tExit)
                    tEntry = boundsEntryT;

                // ---- Brick-local ray start in [0, bd) ----
                float blx = (ox + tEntry * dx - (float)cx) * fbd;
                float bly = (oy + tEntry * dy - (float)cy) * fbd;
                float blz = (oz + tEntry * dz - (float)cz) * fbd;
                blx = fmaxf(0.0f, fminf(blx, fbd - 1e-4f));
                bly = fmaxf(0.0f, fminf(bly, fbd - 1e-4f));
                blz = fmaxf(0.0f, fminf(blz, fbd - 1e-4f));

                int bx, by, bz;
                float itmx, itmy, itmz;
                SetupBrickAxis(blx, dx * fbd, bd, bx, itmx);
                SetupBrickAxis(bly, dy * fbd, bd, by, itmy);
                SetupBrickAxis(blz, dz * fbd, bd, bz, itmz);

                // Inner tDelta: one brick cell = 1/bd outer cell = tdx/bd of t.
                const float itdx = tdx * inv_bd;
                const float itdy = tdy * inv_bd;
                const float itdz = tdz * inv_bd;

                // Initialise to the outer-cell entry face normal so that if
                // the very first inner cell is occupied (is==0), we return the
                // correct boundary normal rather than (0,0,0).
                float3 innerNormal = hitNormal;
                bool innerHit = false;
                // Still inside the solid region the ray was handed over in: skip solid voxels until the
                // first empty one (a face between two solid voxels is not a surface).
                bool skipRun = insideRun;
                constexpr int maxInnerSteps = 512; // sanity limit to avoid infinite loops
                int is = 0;
                uint32_t cachedWord = 0;
                int cachedWordIndex = -1;
                for (; is < maxInnerSteps; ++is)
                {
                    if ((unsigned)bx >= (unsigned)bd ||
                        (unsigned)by >= (unsigned)bd ||
                        (unsigned)bz >= (unsigned)bd)
                        break;

                    const float it = fmaxf(0.0f, fmaxf(AxisEntryTime(itmx, itdx, dx),
                                             fmaxf(AxisEntryTime(itmy, itdy, dy), AxisEntryTime(itmz, itdz, dz))));
                    // Don't walk voxels that belong to the next low-res cell.
                    if (tEntry + it > tExit + 1e-4f)
                        break;

                    const uint32_t vi = GetSampleIndex(bx, by, bz, bd, bd);
                    const int wordIndex = (int)(vi >> 5);
                    if (wordIndex != cachedWordIndex) {
                        cachedWord = LoadU32(brickData + wordIndex);
                        cachedWordIndex = wordIndex;
                    }
                    const bool solidVoxel = ((cachedWord >> (vi & 31)) & 1u) != 0;
                    const bool zeroNormal = innerNormal.x == 0.0f && innerNormal.y == 0.0f && innerNormal.z == 0.0f;
                    if (solidVoxel && !skipRun && !(ignoreInsideHit && zeroNormal))
                    {
                        const float globalT = tEntry + it;
                        // World-space hit: start_world = origin, move globalT in
                        // low-res units * factor = world units.
                        hitPos.x = (ox + globalT * dx) * (float)factor;
                        hitPos.y = (oy + globalT * dy) * (float)factor;
                        hitPos.z = (oz + globalT * dz) * (float)factor;
                        hitNormal = innerNormal;
                        innerHit = true;
                        hitLod = brickLod;
                        break;
                    }
                    if (solidVoxel)
                        skipRun = true;      // handed over inside a solid voxel: keep walking until it ends
                    else
                        skipRun = false;
                    // Step inner DDA
                    if (itmx < itmy && itmx < itmz) {
                        bx += sx; itmx += itdx;
                        innerNormal = make_float3((float)sx, 0.0f, 0.0f);
                    } else if (itmy <= itmx && itmy < itmz) {
                        by += sy; itmy += itdy;
                        innerNormal = make_float3(0.0f, (float)sy, 0.0f);
                    } else {
                        bz += sz; itmz += itdz;
                        innerNormal = make_float3(0.0f, 0.0f, (float)sz);
                    }
                }

                total += is;
                innerSteps += is;
                insideRun = skipRun;
                if (innerHit) { hit = true; goto done; }
            }
            // BRICK_EMPTY with the occupancy bit set cannot happen (both are written together).
        }

        // ---- Advance outer DDA one cell ----
        DDA_OUTER_STEP();
    }

done:
#undef DDA_OUTER_STEP
    TraceStatAdd(STAT_INNER_STEPS, innerSteps);
    TraceStatAdd(STAT_OUTER_STEPS, total - innerSteps);
    TraceStatAdd(STAT_FALLBACK_TRACES, handovers);
    TraceStatAdd(STAT_DF_SKIPPED, dfSkipped);
    TraceStatAdd(STAT_COLUMN_SKIPS, columnSkips);

    out_steps  = total;
    out_normal = hitNormal;
    if (hit) out_pos = hitPos;
    if (out_lod) *out_lod = hitLod;
    return hit;
}

// A window cell (in [0, n)) plus the cascade's cell offset (in [0, n)) -> toroidal slot in [0, n).
// One conditional subtraction: an integer modulo by a runtime value is slow on the GPU.
__device__ __forceinline__ int WrapCell(int v, int n) { return v >= n ? v - n : v; }

// ---------------------------------------------------------------------------
// RaytraceWorld: trace a ray through the nested cascades, finest first.
// originRel is relative to the camera (world units); the camera sits at the centre
// of every cascade, whose boxes are strictly nested.  The ray is handed from a
// cascade to the next one at the exit of its box, so ownership of each ray segment
// is monotone.  startCascade > 0 (shadow rays) skips the finer cascades.
// out_pos is relative to the camera (world units).
// ---------------------------------------------------------------------------
__device__ bool RaytraceWorld(const CascadeTable& table, int startCascade, float3 originRel, float3 dir,
    int maxStepsPerCascade, int& out_steps, float3& out_normal, float3& out_posRel, int* out_lod, int* out_cascade,
    bool solidHandOverIsHit)
{
    float3 handOverNormal = make_float3(0.0f, 0.0f, 0.0f);   // face through which the ray entered this cascade
    const int factor = (int)table.brick_dim;
    const float3 dimsUnits = make_float3(
        (float)(table.dims.x * factor), (float)(table.dims.y * factor), (float)(table.dims.z * factor));

    float tWorld = 0.0f;   // distance already covered by finer cascades
    int total = 0;
    float3 lastNormal = make_float3(0.0f, 0.0f, 0.0f);

    // Nothing is generated above the content slab of the last (highest) cascade: a ray that is
    // above it and not descending can only see sky.
    if (dir.y >= 0.0f && originRel.y > table.view[table.count - 1].y_max_rel)
    {
        out_steps = 0;
        out_normal = lastNormal;
        return false;
    }

    for (int k = startCascade; k < table.count; ++k)
    {
        const CascadeView& view = table.view[k];
        const float inv = 1.0f / view.scale;
        const float3 o = make_float3(
            view.origin.x + (originRel.x + dir.x * tWorld) * inv,
            view.origin.y + (originRel.y + dir.y * tWorld) * inv,
            view.origin.z + (originRel.z + dir.z * tWorld) * inv);

        // Exit of this cascade's box along the ray (grid units), and the face it leaves through.
        const float sx = dir.x > 0.0f ? (dimsUnits.x - o.x) / dir.x : (dir.x < 0.0f ? (0.0f - o.x) / dir.x : FLT_INF);
        const float sy = dir.y > 0.0f ? (dimsUnits.y - o.y) / dir.y : (dir.y < 0.0f ? (0.0f - o.y) / dir.y : FLT_INF);
        const float sz = dir.z > 0.0f ? (dimsUnits.z - o.z) / dir.z : (dir.z < 0.0f ? (0.0f - o.z) / dir.z : FLT_INF);
        const float sExit = fminf(sx, fminf(sy, sz));
        const float3 exitNormal = sExit == sx ? make_float3(dir.x > 0.0f ? 1.0f : -1.0f, 0.0f, 0.0f)
                                : (sExit == sy ? make_float3(0.0f, dir.y > 0.0f ? 1.0f : -1.0f, 0.0f)
                                               : make_float3(0.0f, 0.0f, dir.z > 0.0f ? 1.0f : -1.0f));
        const float tExit = tWorld + fmaxf(sExit, 0.0f) * view.scale;

        // Content slab of this cascade: above y_max_rel there is nothing to hit.  A ray that is
        // above it and descending starts at the slab entry; otherwise the cascade is skipped.
        float tTrace = tWorld;
        bool trace = true;
        if (originRel.y + dir.y * tWorld > view.y_max_rel)
        {
            if (dir.y >= 0.0f)
                trace = false;
            else
            {
                tTrace = (view.y_max_rel - originRel.y) / dir.y;
                if (tTrace >= tExit) trace = false;
            }
        }

        if (trace)
        {
            float3 oTrace = o;
            if (tTrace > tWorld)
            {
                oTrace = make_float3(
                    view.origin.x + (originRel.x + dir.x * tTrace) * inv,
                    view.origin.y + (originRel.y + dir.y * tTrace) * inv,
                    view.origin.z + (originRel.z + dir.z * tTrace) * inv);
            }
            int steps = 0;
            float3 normal, pos;
            int lod = 0;
            float handover = -1.0f;   // ray parameter (cells) where the ray reached a super-chunk without data
            // Handed over inside solid ground (the coarser cascade's surface is a little higher at the
            // border): for camera rays that is a hit on the LOD step at the hand-over face.  Ignoring it
            // (needed for shadow rays, which would otherwise shadow themselves) lets the ray walk through
            // the ground and shows a crack along the cascade border.
            const float3 entryNormal = (solidHandOverIsHit && k > startCascade && tTrace == tWorld) ? handOverNormal
                                                                                                  : make_float3(0.0f, 0.0f, 0.0f);
            if (RaytraceCascadeImpl(maxStepsPerCascade, oTrace, dir, view, table.pool, table.dims, factor,
                                /*ignoreInsideHit=*/k > startCascade, FLT_INF, entryNormal,
                                steps, normal, pos, &lod, k + 1 < table.count ? &handover : nullptr))
            {
                out_steps = total + steps;
                out_normal = normal;
                out_posRel = make_float3((pos.x - view.origin.x) * view.scale,
                                         (pos.y - view.origin.y) * view.scale,
                                         (pos.z - view.origin.z) * view.scale);
                if (out_lod) *out_lod = lod;
                if (out_cascade) *out_cascade = k;
                return true;
            }
            total += steps;
            lastNormal = normal;
            if (handover >= 0.0f)
            {
                // Continue in the next coarser cascade at the super-chunk that has no data.
                tWorld = tTrace + handover * (float)factor * view.scale;
                handOverNormal = normal;
                continue;
            }
        }

        // Hand over to the next cascade at the exit of this box.
        if (!(sExit < FLT_INF)) break;
        tWorld = tExit;
        handOverNormal = exitNormal;
    }

    out_steps = total;
    out_normal = lastNormal;
    return false;
}

__device__ bool VoxelSolidAt(const CascadeTable& table, int cascade, float3 u)
{
    const CascadeView& view = table.view[cascade];
    const int factor = (int)table.brick_dim;
    const float invCell = 1.0f / (float)factor;
    const int cx = (int)floorf(u.x * invCell);
    const int cy = (int)floorf(u.y * invCell);
    const int cz = (int)floorf(u.z * invCell);
    const int3 dims = table.dims;
    if ((unsigned)cx >= (unsigned)dims.x || (unsigned)cy >= (unsigned)dims.y || (unsigned)cz >= (unsigned)dims.z)
        return false;
    const int tx = WrapCell(cx + view.cell_offset.x, dims.x);
    const int ty = WrapCell(cy + view.cell_offset.y, dims.y);
    const int tz = WrapCell(cz + view.cell_offset.z, dims.z);
    const uint32_t idx = GetSampleIndex(tx, ty, tz, dims.x, dims.y);
    if (((LoadU32(view.occupancy + (idx >> 5)) >> (idx & 31)) & 1u) == 0u)
        return false;
    const uint32_t slot = LoadU32(view.indices + idx);
    if (slot == BRICK_SOLID) return true;
    if (slot == BRICK_EMPTY) return false;

    const int lod = (int)LoadU8(view.sc_lod + (idx / CELLS_PER_SC_TILE));
    const int bd = factor >> lod;
    const float inv = 1.0f / (float)(1 << lod);
    const int vx = min(max((int)floorf((u.x - (float)(cx * factor)) * inv), 0), bd - 1);
    const int vy = min(max((int)floorf((u.y - (float)(cy * factor)) * inv), 0), bd - 1);
    const int vz = min(max((int)floorf((u.z - (float)(cz * factor)) * inv), 0), bd - 1);
    const uint32_t vi = GetSampleIndex(vx, vy, vz, bd, bd);
    return ((LoadU32(table.pool + (size_t)slot + 1 + (vi >> 5)) >> (vi & 31)) & 1u) != 0u;
}

__device__ void VoxelCentre(const CascadeTable& table, int cascade, int lod, float3 hitRel,
    float3 faceNormal, float3& centerRel, float3& gridCentre, float& voxelSize)
{
    const CascadeView& view = table.view[cascade];
    const float inv = 1.0f / view.scale;
    const float vsU = (float)(1 << lod);              // voxel edge in grid units
    voxelSize = vsU * view.scale;

    // A point just inside the hit voxel, in grid units, snapped to the voxel centre.
    const float3 inside = hitRel - faceNormal * (0.25f * voxelSize);
    const float3 u = make_float3(view.origin.x + inside.x * inv,
                                 view.origin.y + inside.y * inv,
                                 view.origin.z + inside.z * inv);
    gridCentre = make_float3((floorf(u.x / vsU) + 0.5f) * vsU,
                             (floorf(u.y / vsU) + 0.5f) * vsU,
                             (floorf(u.z / vsU) + 0.5f) * vsU);
    centerRel = make_float3((gridCentre.x - view.origin.x) * view.scale,
                            (gridCentre.y - view.origin.y) * view.scale,
                            (gridCentre.z - view.origin.z) * view.scale);
}

// One symmetric pair of the occupancy gradient.  `a` is the sample at +(x,y,z), `b` at the opposite
// point; both are 0 (empty) or 1 (solid).  The weight is shared with TestOccupancyNormal.
__host__ __device__ void AccumulateOccupancyPair(float3& g, int x, int y, int z, int a, int b)
{
    const float w = expf(-0.3f * (float)(x * x + y * y + z * z)) * (float)(a - b);
    g.x -= (float)x * w;
    g.y -= (float)y * w;
    g.z -= (float)z * w;
}

// Occupancy of whatever chunk actually lives at `u` in this cascade, at that chunk's own LOD.
// 0 empty, 1 solid, -1 outside the resident window, -2 the super-chunk has no data yet.
// On 0/1, *outLod receives the chunk LOD when outLod is not null.
__device__ int SampleResidentOccupancy(const CascadeTable& table, int cascade, float3 u, int* outLod)
{
    const CascadeView& view = table.view[cascade];
    const int factor = (int)table.brick_dim;
    const float invCell = 1.0f / (float)factor;
    const int cx = (int)floorf(u.x * invCell);
    const int cy = (int)floorf(u.y * invCell);
    const int cz = (int)floorf(u.z * invCell);
    const int3 dims = table.dims;
    if ((unsigned)cx >= (unsigned)dims.x || (unsigned)cy >= (unsigned)dims.y || (unsigned)cz >= (unsigned)dims.z)
        return -1;
    const int tx = WrapCell(cx + view.cell_offset.x, dims.x);
    const int ty = WrapCell(cy + view.cell_offset.y, dims.y);
    const int tz = WrapCell(cz + view.cell_offset.z, dims.z);
    const uint32_t idx = GetSampleIndex(tx, ty, tz, dims.x, dims.y);
    const uint32_t sc = idx / CELLS_PER_SC_TILE;
    if (LoadU8(view.sc_dist + sc) & SC_NOT_RESIDENT) return -2;
    const int lod = (int)LoadU8(view.sc_lod + sc);
    if (outLod) *outLod = lod;
    if (((LoadU32(view.occupancy + (idx >> 5)) >> (idx & 31)) & 1u) == 0u) return 0;
    const uint32_t slot = LoadU32(view.indices + idx);
    if (slot == BRICK_SOLID) return 1;
    if (slot == BRICK_EMPTY) return 0;

    const int bd = factor >> lod;
    const float inv = 1.0f / (float)(1 << lod);
    const int vx = min(max((int)floorf((u.x - (float)(cx * factor)) * inv), 0), bd - 1);
    const int vy = min(max((int)floorf((u.y - (float)(cy * factor)) * inv), 0), bd - 1);
    const int vz = min(max((int)floorf((u.z - (float)(cz * factor)) * inv), 0), bd - 1);
    const uint32_t vi = GetSampleIndex(vx, vy, vz, bd, bd);
    return (int)((LoadU32(table.pool + (size_t)slot + 1 + (vi >> 5)) >> (vi & 31)) & 1u);
}

// Point `u` of `cascade` expressed in `dst`'s grid.  Both origins are the camera, so the scale
// ratio is exact and does not depend on where the camera sits in the world.
__device__ float3 MapCascadeGrid(const CascadeTable& table, int cascade, float3 u, int dst)
{
    const CascadeView& src = table.view[cascade];
    const CascadeView& to = table.view[dst];
    const float s = src.scale / to.scale;
    return make_float3(to.origin.x + (u.x - src.origin.x) * s,
                       to.origin.y + (u.y - src.origin.y) * s,
                       to.origin.z + (u.z - src.origin.z) * s);
}

// 0/1 from this cascade, or from the next coarser one that actually has the point.
// `transient` is set when a not-yet-resident chunk was skipped: the answer changes once it arrives.
__device__ int SampleOccupancy(const CascadeTable& table, int cascade, float3 u, bool& transient, int* work = nullptr)
{
    if (work) ++*work;
    const int s = SampleResidentOccupancy(table, cascade, u, nullptr);
    if (s >= 0) return s;
    if (s == -2) transient = true;
    for (int c = cascade + 1; c < table.count; ++c)
    {
        if (work) ++*work;
        const int sc = SampleResidentOccupancy(table, c, MapCascadeGrid(table, cascade, u, c), nullptr);
        if (sc >= 0) return sc;
        if (sc == -2) transient = true;
    }
    return -1;
}

// lod+cascade of the chunk that owns `u`, walking outward past windows and streaming holes.
// -1 when no cascade has the point.  A hole along the way marks `transient`.
__device__ int ResidentShift(const CascadeTable& table, int cascade, float3 u, bool& transient, int* work = nullptr)
{
    for (int c = cascade; c < table.count; ++c)
    {
        if (work) ++*work;
        const float3 uc = c == cascade ? u : MapCascadeGrid(table, cascade, u, c);
        int lod = 0;
        const int s = SampleResidentOccupancy(table, c, uc, &lod);
        if (s == -2) { transient = true; continue; }
        if (s < 0) continue;
        return lod + c;
    }
    return -1;
}

__device__ float3 GatherOccupancyGradient(const CascadeTable& table, int cascade, float3 gridCentre, float step,
                                          bool& incomplete, bool& transient, int* work = nullptr)
{
    float3 g = make_float3(0.0f, 0.0f, 0.0f);
    for (int z = -2; z <= 2; ++z)
        for (int y = -2; y <= 2; ++y)
            for (int x = -2; x <= 2; ++x)
            {
                if (z < 0 || (z == 0 && (y < 0 || (y == 0 && x <= 0)))) continue;
                const float3 d = make_float3((float)x * step, (float)y * step, (float)z * step);
                bool ta = false, tb = false;
                const int a = SampleOccupancy(table, cascade, gridCentre + d, ta, work);
                const int b = SampleOccupancy(table, cascade, gridCentre - d, tb, work);
                if (a < 0 || b < 0) { incomplete = true; continue; }
                if (ta || tb) transient = true;
                AccumulateOccupancyPair(g, x, y, z, a, b);
            }
    return g;
}

__device__ __noinline__ int VoxelNormal(const CascadeTable& table, int cascade, int lod, float3 gridCentre, float3& normal, int* work)
{
    const float vsU = (float)(1 << lod);
    const int selfShift = lod + cascade;
    int maxDelta = 0;
    bool seam = false, transient = false;
    const float3 axis[3] = {
        make_float3(vsU, 0.0f, 0.0f), make_float3(0.0f, vsU, 0.0f), make_float3(0.0f, 0.0f, vsU) };
    for (int a = 0; a < 3; ++a)
        for (int s = -1; s <= 1; s += 2)
        {
            bool t = false;
            const int shift = ResidentShift(table, cascade, gridCentre + axis[a] * (float)s, t, work);
            if (t) transient = true;
            if (shift < 0 || shift != selfShift) seam = true;
            if (shift > selfShift) maxDelta = max(maxDelta, shift - selfShift);
        }
    // A 16x coarser neighbour is already a different surface; past that the wide kernel stops
    // describing this voxel and only adds noise (and work).
    if (maxDelta > 4) maxDelta = 4;

    bool incomplete = false;
    float3 g = GatherOccupancyGradient(table, cascade, gridCentre, vsU, incomplete, transient, work);
    // Face of a coarser chunk: sample at the coarser voxel size.  That is the kernel the other
    // side evaluates natively, so the two slopes meet instead of one of them snapping to a
    // staircase face or to a made-up horizontal.
    if (seam && maxDelta > 0)
    {
        bool coarseIncomplete = false;
        const float3 gCoarse = GatherOccupancyGradient(table, cascade, gridCentre, vsU * (float)(1 << maxDelta),
                                                      coarseIncomplete, transient, work);
        if (dot(gCoarse, gCoarse) > 1e-6f) g = gCoarse;
        incomplete = incomplete || coarseIncomplete;
    }

    const int flags = (seam ? 4 : 0) | (maxDelta << 8);
    const float len2 = dot(g, g);
    if (len2 <= 1e-6f) return flags;
    normal = g * rsqrtf(len2);
    return ((incomplete || transient) ? 2 : 1) | flags;
}

bool TestOccupancyNormal()
{
    auto gather = [](auto sample, int step, float3& n) {
        float3 g = make_float3(0.0f, 0.0f, 0.0f);
        for (int z = -2; z <= 2; ++z)
            for (int y = -2; y <= 2; ++y)
                for (int x = -2; x <= 2; ++x)
                {
                    if (z < 0 || (z == 0 && (y < 0 || (y == 0 && x <= 0)))) continue;
                    const int a = sample(x * step, y * step, z * step);
                    const int b = sample(-x * step, -y * step, -z * step);
                    if (a < 0 || b < 0) continue;
                    AccumulateOccupancyPair(g, x, y, z, a, b);
                }
        const float len2 = g.x * g.x + g.y * g.y + g.z * g.z;
        if (len2 <= 1e-6f) return false;
        const float inv = 1.0f / std::sqrt(len2);
        n = make_float3(g.x * inv, g.y * inv, g.z * inv);
        return true;
    };
    // The old border rule: a sample past the chunk edge becomes flat ground (solid below, empty above).
    auto gatherPrior = [](auto sample, float3& n) {
        float3 g = make_float3(0.0f, 0.0f, 0.0f);
        for (int z = -2; z <= 2; ++z)
            for (int y = -2; y <= 2; ++y)
                for (int x = -2; x <= 2; ++x)
                {
                    if (z < 0 || (z == 0 && (y < 0 || (y == 0 && x <= 0)))) continue;
                    int a = sample(x, y, z), b = sample(-x, -y, -z);
                    if (a > 1 || b > 1)
                    {
                        const int pa = y < 0 ? 1 : 0, pb = y > 0 ? 1 : 0;
                        if (a > 1 && b > 1) { a = pa; b = pb; }
                        else if (a > 1) a = y == 0 ? b : pa;
                        else b = y == 0 ? a : pb;
                    }
                    AccumulateOccupancyPair(g, x, y, z, a, b);
                }
        const float len2 = g.x * g.x + g.y * g.y + g.z * g.z;
        if (len2 <= 1e-6f) return false;
        const float inv = 1.0f / std::sqrt(len2);
        n = make_float3(g.x * inv, g.y * inv, g.z * inv);
        return true;
    };

    float3 n{};
    const auto flat = [](int, int y, int) { return y <= 0 ? 1 : 0; };
    const auto ramp = [](int x, int y, int) { return y <= x ? 1 : 0; };
    if (!gather(flat, 1, n) || n.y < 0.95f || fabsf(n.x) > 0.05f || fabsf(n.z) > 0.05f) return false;
    if (!gather(ramp, 1, n) || n.x > -0.6f || n.y < 0.6f || fabsf(n.z) > 0.05f) return false;
    float3 wide{};
    if (!gather(ramp, 2, wide) || fabsf(wide.x - n.x) > 0.02f || fabsf(wide.y - n.y) > 0.02f) return false;

    // The +X half belongs to the next chunk, but it is the same ramp.  Reading it keeps the slope;
    // pretending it is flat ground stands the normal almost straight up.
    const auto border = [](int x, int y, int) { return x >= 1 ? 2 : (y <= x ? 1 : 0); };
    float3 prior{};
    if (!gatherPrior(border, prior) || prior.y < 0.95f) return false;
    const auto borderReal = [](int x, int y, int) { return y <= x ? 1 : 0; };
    float3 real{};
    if (!gather(borderReal, 1, real) || fabsf(real.x - n.x) > 0.02f || real.y > prior.y - 0.15f) return false;
    return true;
}

RayTraceResults<float3> VoxelRaytracer3D::Raytrace(std::vector<float3> origin, std::vector<float3> ray)
{
    auto& result = resultsCPU;
    int count = origin.size();

    cudaMemcpy(d_origins, origin.data(), sizeof(float3) * count, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rays, ray.data(), sizeof(float3) * count, cudaMemcpyHostToDevice);

    dim3 blockSize(128, 1, 1);
    dim3 numBlocks((count + blockSize.x - 1) / blockSize.x, 1, 1);

    cudaDeviceSynchronize();

    auto t0 = std::chrono::high_resolution_clock::now();
    dispatch<<<numBlocks, blockSize>>>(d_origins, d_rays, gpu_VoxelBuffer, gpu_VoxelBufferDatas,
                                       gpu_VoxelBufferDataBounds, factor, d_results, d_results_normal, d_results_steps,
                                       count);

    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    auto dt = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    std::cout << "Raytracing time: " << dt / 1000.0f << " ms" << std::endl;

    cudaMemcpy(result.hitPoint.get(), d_results, sizeof(float3) * count, cudaMemcpyDeviceToHost);
    cudaMemcpy(result.normal.get(), d_results_normal, sizeof(float3) * count, cudaMemcpyDeviceToHost);
    cudaMemcpy(result.steps.get(), d_results_steps, sizeof(int) * count, cudaMemcpyDeviceToHost);

    for (size_t i = 0; i < count; i++)
    {
        result.valid[i] =
            (result.hitPoint[i].x != FLT_INF && result.hitPoint[i].y != FLT_INF && result.hitPoint[i].z != FLT_INF);
        if (result.valid[i])
        {
            float dtx = origin[i].x - result.hitPoint[i].x;
            float dty = origin[i].y - result.hitPoint[i].y;
            float dtz = origin[i].z - result.hitPoint[i].z;
            result.distance[i] = sqrt(dtx * dtx + dty * dty + dtz * dtz);
            result.voxelIndex[i] = (int)(result.hitPoint[i].z * dimensions.x * dimensions.y +
                                         result.hitPoint[i].y * dimensions.x + result.hitPoint[i].x);
        }
    }

    cudaDeviceSynchronize();
    return result;
}

} // namespace GPUDDA
