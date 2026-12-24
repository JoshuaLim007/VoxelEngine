#include "DayNight.h"

#include <algorithm>
#include <cmath>

namespace {
void Normalize3(float v[3]) {
    const float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (len > 1e-8f) { v[0] /= len; v[1] /= len; v[2] /= len; }
}
float Lerp(float a, float b, float t) { return a + (b - a) * t; }
}

namespace {
constexpr double kPi = 3.14159265358979323846;

double WrapHours(double hours) {
    hours = std::fmod(hours, 24.0);
    if (hours < 0.0) hours += 24.0;
    return hours;
}

float Smooth01(float a, float b, float v) {
    const float t = std::min(1.0f, std::max(0.0f, (v - a) / (b - a)));
    return t * t * (3.0f - 2.0f * t);
}
} // namespace

void DayNightCycle::SetHours(double hours) {
    hours_ = WrapHours(hours);
    const float sunY = static_cast<float>(std::sin((hours_ - 6.0) * kPi / 12.0));
    nightAmount_ = 1.0f - Smooth01(-0.20f, 0.16f, sunY);
}

void DayNightCycle::SetDayLengthSeconds(double seconds) {
    dayLengthSeconds_ = std::max(0.0, seconds);
}

void DayNightCycle::SetPaused(bool paused) { paused_ = paused; }
void DayNightCycle::TogglePaused() { paused_ = !paused_; }

void DayNightCycle::Advance(double dtSeconds) {
    if (paused_ || dayLengthSeconds_ <= 0.0 || dtSeconds <= 0.0) return;
    SetHours(hours_ + dtSeconds * (24.0 / dayLengthSeconds_));
}

DayNightLighting DayNightCycle::MakeLighting() const {
    const double angle = (hours_ - 6.0) * kPi / 12.0;
    const float sunY = static_cast<float>(std::sin(angle));
    const float sunX = static_cast<float>(std::cos(angle));
    const float sunZ = 0.35f;
    DayNightLighting out{};
    out.sunDir[0] = sunX; out.sunDir[1] = sunY; out.sunDir[2] = sunZ;
    Normalize3(out.sunDir);
    out.moonDir[0] = -sunX; out.moonDir[1] = -sunY; out.moonDir[2] = -sunZ;
    Normalize3(out.moonDir);

    const float day = 1.0f - nightAmount_;
    const float sunset = Smooth01(0.0f, 0.28f, 0.28f - std::fabs(sunY)) * day;
    float sunColor[3] = {
        Lerp(1.0f, 1.0f, sunset),
        Lerp(0.97f, 0.38f, sunset),
        Lerp(0.92f, 0.08f, sunset)
    };
    const float sunPower = 10.0f * Smooth01(-0.02f, 0.18f, sunY);
    const float moonPower = 1.25f * Smooth01(-0.02f, 0.16f, out.moonDir[1]) * nightAmount_;

    if (sunY >= out.moonDir[1]) {
        out.lightDir[0] = out.sunDir[0]; out.lightDir[1] = out.sunDir[1]; out.lightDir[2] = out.sunDir[2];
        out.lightColor[0] = sunColor[0] * sunPower;
        out.lightColor[1] = sunColor[1] * sunPower;
        out.lightColor[2] = sunColor[2] * sunPower;
    } else {
        out.lightDir[0] = out.moonDir[0]; out.lightDir[1] = out.moonDir[1]; out.lightDir[2] = out.moonDir[2];
        out.lightColor[0] = 0.55f * moonPower;
        out.lightColor[1] = 0.65f * moonPower;
        out.lightColor[2] = 0.95f * moonPower;
    }
    out.ambient[0] = Lerp(0.040f, 0.25f, day);
    out.ambient[1] = Lerp(0.048f, 0.32f, day);
    out.ambient[2] = Lerp(0.075f, 0.45f, day);
    out.nightAmount = nightAmount_;
    out.timeHours = static_cast<float>(hours_);
    return out;
}
