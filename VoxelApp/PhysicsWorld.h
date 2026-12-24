#pragma once

#include <cstdint>

// Basic voxel physics. World units are voxels: 1 voxel = 10 cm, 10 voxels = 1 m.
namespace Physics {

struct Vec3 {
    double x = 0, y = 0, z = 0;
};

struct RayHit {
    bool hit = false;
    double distance = 0;          // world units along the ray
    Vec3 point{};
    Vec3 normal{};                // outward face normal of the entered voxel
    int64_t voxel[3] = {0, 0, 0};
};

// Amanatides & Woo voxel DDA against Terrain::SolidAt. Direction need not be unit length;
// maxDistance is in world units. A ray that starts inside solid returns a hit at distance 0.
RayHit Raycast(Vec3 origin, Vec3 direction, double maxDistance);

// Downward probe. Returns true when ground is found within maxDrop world units.
bool RaycastGround(Vec3 origin, double maxDrop, RayHit& hit);

bool OverlapSphere(Vec3 centre, double radius);

bool TestRaycast();

} // namespace Physics
