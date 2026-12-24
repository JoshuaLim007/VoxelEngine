#include "GameWorld.h"
#include "TerrainGenerator.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

using GPUDDA::Terrain::MetresToUnits;
using GPUDDA::Terrain::UnitsToMetres;

void Entity::Update(GameWorld& world, const InputState& input, float dt) {
    for (auto& component : components_) component->Update(world, input, dt);
}

Entity& GameWorld::CreateEntity() {
    entities_.push_back(std::make_unique<Entity>());
    return *entities_.back();
}

void GameWorld::Update(const InputState& input, float dt) {
    for (auto& entity : entities_) entity->Update(*this, input, dt);
}

void PlayerController::SpawnOnGround(double x, double z) {
    Physics::RayHit hit;
    const double probeY = GPUDDA::Terrain::SurfaceHeight(x, z) + MetresToUnits(6.0);
    const double skin = MetresToUnits(0.04);
    if (Physics::RaycastGround({x, probeY, z}, MetresToUnits(16.0), hit))
        owner->position = {x, hit.point.y + skin, z};
    else
        owner->position = {x, probeY, z};
    cameraY_ = owner->position.y + MetresToUnits(eyeHeightMetres);
    cameraPos_ = {owner->position.x, cameraY_, owner->position.z};
    groundY_ = owner->position.y;
    haveGround_ = true;
    velocity_ = {};
    grounded_ = true;
}

Physics::Vec3 PlayerController::EyePosition() const {
    return cameraPos_;
}

namespace {
double SampleGroundY(double x, double z, double fromY, double maxDrop, bool& hit) {
    Physics::RayHit ray;
    hit = Physics::RaycastGround({x, fromY, z}, maxDrop, ray);
    return hit ? ray.point.y : fromY - maxDrop;
}

// Average nearby voxel tops so a 10 cm stair does not pop the body every step.
double SmoothGroundY(double x, double z, double fromY, double maxDrop, bool& hit) {
    constexpr double kRadius = 0.45; // metres, converted by caller through world units
    const double r = GPUDDA::Terrain::MetresToUnits(kRadius);
    const double offsets[5][2] = {{0, 0}, {r, 0}, {-r, 0}, {0, r}, {0, -r}};
    double sum = 0.0;
    int count = 0;
    hit = false;
    for (const auto& o : offsets) {
        bool sampleHit = false;
        const double y = SampleGroundY(x + o[0], z + o[1], fromY, maxDrop, sampleHit);
        if (!sampleHit) continue;
        sum += y;
        ++count;
        hit = true;
    }
    return count > 0 ? sum / count : fromY - maxDrop;
}
} // namespace

void PlayerController::Update(GameWorld&, const InputState& input, float dt) {
    if (!owner || dt <= 0.0f) return;
    dt = std::min(dt, 1.0f / 20.0f);

    owner->yaw += input.lookYawDelta;
    owner->pitch += input.lookPitchDelta;
    constexpr float kPitchLimit = 1.55334306f;
    owner->pitch = std::min(kPitchLimit, std::max(-kPitchLimit, owner->pitch));

    // Matches Graphics::GetDirections at pitch 0: forward is (-sin yaw, 0, -cos yaw).
    const double yaw = owner->yaw;
    const Physics::Vec3 forward{-std::sin(yaw), 0.0, -std::cos(yaw)};
    const Physics::Vec3 right{std::cos(yaw), 0.0, -std::sin(yaw)};
    Physics::Vec3 wish{};
    if (input.forward) { wish.x += forward.x; wish.z += forward.z; }
    if (input.back)    { wish.x -= forward.x; wish.z -= forward.z; }
    if (input.right)   { wish.x += right.x; wish.z += right.z; }
    if (input.left)    { wish.x -= right.x; wish.z -= right.z; }
    const double wishLen = std::sqrt(wish.x * wish.x + wish.z * wish.z);
    const double speed = MetresToUnits(input.sprint ? sprintSpeedMetres : walkSpeedMetres);
    if (wishLen > 1e-6) {
        wish.x = wish.x / wishLen * speed;
        wish.z = wish.z / wishLen * speed;
    }

    const double accel = grounded_ ? 18.0 : 6.0;
    const double blend = 1.0 - std::exp(-accel * dt);
    velocity_.x += (wish.x - velocity_.x) * blend;
    velocity_.z += (wish.z - velocity_.z) * blend;

    const double gravity = MetresToUnits(9.81);
    if (grounded_ && input.jump) {
        velocity_.y = MetresToUnits(jumpSpeedMetres);
        grounded_ = false;
    }
    if (!grounded_) velocity_.y -= gravity * dt;

    const double radius = MetresToUnits(radiusMetres);
    const double step = MetresToUnits(stepHeightMetres);
    Physics::Vec3 next = owner->position;
    next.x += velocity_.x * dt;
    next.z += velocity_.z * dt;
    next.y += velocity_.y * dt;

    const double skin = MetresToUnits(0.04);
    auto blocked = [&](const Physics::Vec3& p) {
        // Keep the feet sphere above the ground plane so standing contact is not a wall hit.
        return Physics::OverlapSphere({p.x, p.y + radius + skin, p.z}, radius) ||
               Physics::OverlapSphere({p.x, p.y + MetresToUnits(eyeHeightMetres) - radius, p.z}, radius);
    };

    if (blocked(next)) {
        bool stepHit = false;
        const double aheadGround = SmoothGroundY(next.x, next.z,
            owner->position.y + step + MetresToUnits(0.4),
            step + MetresToUnits(1.0), stepHit);
        const bool walkableStep = grounded_ && stepHit &&
            (aheadGround + skin - owner->position.y) <= step + skin;
        if (walkableStep) {
            // Keep the horizontal move. Height catches up smoothly below.
            next.y = owner->position.y;
        } else {
            Physics::Vec3 slideX = owner->position;
            slideX.x = next.x;
            Physics::Vec3 slideZ = owner->position;
            slideZ.z = next.z;
            if (!blocked(slideX)) next = slideX;
            else if (!blocked(slideZ)) next = slideZ;
            else {
                next.x = owner->position.x;
                next.z = owner->position.z;
                velocity_.x = 0.0;
                velocity_.z = 0.0;
            }
            next.y = owner->position.y + velocity_.y * dt;
        }
    }

    bool foundGround = false;
    const double probeFrom = next.y + MetresToUnits(stepHeightMetres + 0.35);
    const double probeDrop = MetresToUnits(stepHeightMetres + 1.2) + std::max(0.0, -velocity_.y * dt);
    const double sampledGround = SmoothGroundY(next.x, next.z, probeFrom, probeDrop, foundGround);
    if (foundGround) {
        const double targetY = sampledGround + skin;
        const double rise = targetY - next.y;
        if (velocity_.y <= 0.0 && rise <= step + skin && next.y <= targetY + MetresToUnits(0.25)) {
            // Ease onto the filtered surface instead of snapping to each voxel top.
            const double follow = 1.0 - std::exp(-18.0 * dt);
            next.y += (targetY - next.y) * follow;
            if (std::fabs(targetY - next.y) < MetresToUnits(0.02)) next.y = targetY;
            velocity_.y = 0.0;
            grounded_ = true;
            groundY_ = targetY;
            haveGround_ = true;
        } else if (next.y < targetY && rise > step + skin) {
            next.x = owner->position.x;
            next.z = owner->position.z;
            velocity_.x = 0.0;
            velocity_.z = 0.0;
        } else {
            grounded_ = false;
        }
    } else {
        grounded_ = false;
        if (next.y < owner->position.y - MetresToUnits(40.0))
            next.y = owner->position.y;
    }

    owner->position = next;
    const Physics::Vec3 targetEye{owner->position.x, owner->position.y + MetresToUnits(eyeHeightMetres), owner->position.z};
    const double follow = 1.0 - std::exp(-22.0 * dt);
    cameraPos_.x += (targetEye.x - cameraPos_.x) * follow;
    cameraPos_.y += (targetEye.y - cameraPos_.y) * follow;
    cameraPos_.z += (targetEye.z - cameraPos_.z) * follow;
    cameraY_ = cameraPos_.y;
}

bool TestPlayerWalk() {
    GameWorld world;
    Entity& entity = world.CreateEntity();
    PlayerController* player = entity.AddComponent<PlayerController>();
    player->SpawnOnGround(0.5, 0.5);
    const Physics::Vec3 start = entity.position;
    InputState input;
    input.forward = true;
    double maxEyeStep = 0.0;
    Physics::Vec3 prevEye = player->EyePosition();
    for (int i = 0; i < 90; ++i) {
        world.Update(input, 1.0f / 60.0f);
        const Physics::Vec3 eye = player->EyePosition();
        maxEyeStep = std::max(maxEyeStep, std::fabs(eye.y - prevEye.y));
        prevEye = eye;
    }
    const Physics::Vec3 end = entity.position;
    const double moved = std::sqrt((end.x - start.x) * (end.x - start.x) + (end.z - start.z) * (end.z - start.z));
    Physics::RayHit hit;
    const bool grounded = Physics::RaycastGround({end.x, end.y + MetresToUnits(0.4), end.z}, MetresToUnits(1.0), hit);
    const bool smooth = maxEyeStep < MetresToUnits(0.06);
    if (!(moved > MetresToUnits(4.0) && grounded && std::fabs(end.y - hit.point.y) < MetresToUnits(0.35) && smooth)) {
        std::fprintf(stderr, "walk test: moved=%.3f m grounded=%d dy=%.3f eyeStep=%.3f startY=%.3f endY=%.3f\n",
                     UnitsToMetres(moved), grounded ? 1 : 0, UnitsToMetres(end.y - hit.point.y),
                     UnitsToMetres(maxEyeStep), start.y, end.y);
        return false;
    }
    return true;
}
