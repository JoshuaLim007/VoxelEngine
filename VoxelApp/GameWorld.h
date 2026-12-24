#pragma once

#include "PhysicsWorld.h"

#include <memory>
#include <vector>

struct InputState {
    bool forward = false, back = false, left = false, right = false;
    bool jump = false, sprint = false;
    float lookYawDelta = 0.0f;
    float lookPitchDelta = 0.0f;
};

class Component;
class GameWorld;

class Entity {
public:
    Physics::Vec3 position{};
    float yaw = 0.0f;
    float pitch = 0.0f;

    template <typename T, typename... Args>
    T* AddComponent(Args&&... args) {
        auto component = std::make_unique<T>(std::forward<Args>(args)...);
        T* raw = component.get();
        raw->owner = this;
        components_.push_back(std::move(component));
        return raw;
    }

    void Update(GameWorld& world, const InputState& input, float dt);

private:
    std::vector<std::unique_ptr<Component>> components_;
};

class Component {
public:
    virtual ~Component() = default;
    virtual void Update(GameWorld& world, const InputState& input, float dt) = 0;
    Entity* owner = nullptr;
};

class GameWorld {
public:
    Entity& CreateEntity();
    void Update(const InputState& input, float dt);
    const std::vector<std::unique_ptr<Entity>>& Entities() const { return entities_; }

private:
    std::vector<std::unique_ptr<Entity>> entities_;
};

// First-person walker. Uses Physics::Raycast for ground, steps and walls.
class PlayerController : public Component {
public:
    void SpawnOnGround(double x, double z);
    void Update(GameWorld& world, const InputState& input, float dt) override;

    Physics::Vec3 EyePosition() const;
    bool Grounded() const { return grounded_; }
    Physics::Vec3 Velocity() const { return velocity_; }

    double eyeHeightMetres = 1.70;
    double radiusMetres = 0.30;
    double walkSpeedMetres = 4.60;
    double sprintSpeedMetres = 7.90;
    double jumpSpeedMetres = 5.10;
    double stepHeightMetres = 0.55;

    // Smoothed eye position used by the camera. Simulation stays on the collision body.
    Physics::Vec3 CameraPosition() const { return cameraPos_; }

private:
    Physics::Vec3 velocity_{};
    bool grounded_ = false;
    double cameraY_ = 0.0;
    Physics::Vec3 cameraPos_{};
    double groundY_ = 0.0;
    bool haveGround_ = false;
};

bool TestPlayerWalk();
