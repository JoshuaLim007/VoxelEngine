#include "PhysicsWorld.h"
#include "TerrainGenerator.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace Physics {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

int Sign(double v) { return v > 0.0 ? 1 : (v < 0.0 ? -1 : 0); }

int64_t FloorToVoxel(double v) {
    return static_cast<int64_t>(std::floor(v));
}

double NextBoundaryT(double origin, double dir, int64_t voxel, int step) {
    if (step == 0) return kInf;
    const double boundary = step > 0 ? static_cast<double>(voxel + 1) : static_cast<double>(voxel);
    return (boundary - origin) / dir;
}

} // namespace

RayHit Raycast(Vec3 origin, Vec3 direction, double maxDistance) {
    RayHit hit;
    const double len = std::sqrt(direction.x * direction.x + direction.y * direction.y + direction.z * direction.z);
    if (!(len > 0.0) || !(maxDistance > 0.0)) return hit;
    const Vec3 dir{direction.x / len, direction.y / len, direction.z / len};

    int64_t vx = FloorToVoxel(origin.x);
    int64_t vy = FloorToVoxel(origin.y);
    int64_t vz = FloorToVoxel(origin.z);
    if (GPUDDA::Terrain::SolidAt(vx, vy, vz)) {
        hit.hit = true;
        hit.distance = 0.0;
        hit.point = origin;
        hit.voxel[0] = vx; hit.voxel[1] = vy; hit.voxel[2] = vz;
        hit.normal = {0, 1, 0};
        return hit;
    }

    const int stepX = Sign(dir.x), stepY = Sign(dir.y), stepZ = Sign(dir.z);
    double tMaxX = NextBoundaryT(origin.x, dir.x, vx, stepX);
    double tMaxY = NextBoundaryT(origin.y, dir.y, vy, stepY);
    double tMaxZ = NextBoundaryT(origin.z, dir.z, vz, stepZ);
    const double tDeltaX = stepX != 0 ? std::abs(1.0 / dir.x) : kInf;
    const double tDeltaY = stepY != 0 ? std::abs(1.0 / dir.y) : kInf;
    const double tDeltaZ = stepZ != 0 ? std::abs(1.0 / dir.z) : kInf;

    double t = 0.0;
    Vec3 normal{0, 0, 0};
    const int maxSteps = static_cast<int>(std::ceil(maxDistance)) * 3 + 8;
    for (int i = 0; i < maxSteps && t <= maxDistance; ++i) {
        if (tMaxX < tMaxY) {
            if (tMaxX < tMaxZ) { t = tMaxX; tMaxX += tDeltaX; vx += stepX; normal = {-static_cast<double>(stepX), 0, 0}; }
            else               { t = tMaxZ; tMaxZ += tDeltaZ; vz += stepZ; normal = {0, 0, -static_cast<double>(stepZ)}; }
        } else {
            if (tMaxY < tMaxZ) { t = tMaxY; tMaxY += tDeltaY; vy += stepY; normal = {0, -static_cast<double>(stepY), 0}; }
            else               { t = tMaxZ; tMaxZ += tDeltaZ; vz += stepZ; normal = {0, 0, -static_cast<double>(stepZ)}; }
        }
        if (t > maxDistance) break;
        if (!GPUDDA::Terrain::SolidAt(vx, vy, vz)) continue;
        hit.hit = true;
        hit.distance = t;
        hit.point = {origin.x + dir.x * t, origin.y + dir.y * t, origin.z + dir.z * t};
        hit.normal = normal;
        hit.voxel[0] = vx; hit.voxel[1] = vy; hit.voxel[2] = vz;
        return hit;
    }
    return hit;
}

bool RaycastGround(Vec3 origin, double maxDrop, RayHit& hit) {
    hit = Raycast(origin, {0, -1, 0}, maxDrop);
    return hit.hit;
}

bool OverlapSphere(Vec3 centre, double radius) {
    const int64_t x0 = FloorToVoxel(centre.x - radius);
    const int64_t y0 = FloorToVoxel(centre.y - radius);
    const int64_t z0 = FloorToVoxel(centre.z - radius);
    const int64_t x1 = FloorToVoxel(centre.x + radius);
    const int64_t y1 = FloorToVoxel(centre.y + radius);
    const int64_t z1 = FloorToVoxel(centre.z + radius);
    const double r2 = radius * radius;
    for (int64_t z = z0; z <= z1; ++z)
        for (int64_t y = y0; y <= y1; ++y)
            for (int64_t x = x0; x <= x1; ++x) {
                if (!GPUDDA::Terrain::SolidAt(x, y, z)) continue;
                const double cx = std::min(std::max(centre.x, static_cast<double>(x)), static_cast<double>(x + 1));
                const double cy = std::min(std::max(centre.y, static_cast<double>(y)), static_cast<double>(y + 1));
                const double cz = std::min(std::max(centre.z, static_cast<double>(z)), static_cast<double>(z + 1));
                const double dx = centre.x - cx, dy = centre.y - cy, dz = centre.z - cz;
                if (dx * dx + dy * dy + dz * dz <= r2) return true;
            }
    return false;
}

bool TestRaycast() {
    const double x = 0.5, z = 0.5;
    const double ground = GPUDDA::Terrain::SurfaceHeight(x, z);
    const Vec3 origin{x, ground + GPUDDA::Terrain::MetresToUnits(4.0), z};
    RayHit hit;
    if (!RaycastGround(origin, GPUDDA::Terrain::MetresToUnits(12.0), hit)) return false;
    if (!hit.hit || hit.normal.y < 0.5) return false;
    const double expected = origin.y - (std::floor(ground) + 1.0);
    if (std::fabs(hit.distance - expected) > 3.0) return false;
    const RayHit miss = Raycast(origin, {0, 1, 0}, GPUDDA::Terrain::MetresToUnits(8.0));
    return !miss.hit;
}

} // namespace Physics
