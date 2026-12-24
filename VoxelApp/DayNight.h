#pragma once

// Day/night cycle. Hours are in [0, 24). 6 = sunrise, 12 = noon, 18 = sunset.
struct DayNightLighting {
    float lightDir[3]{};
    float lightColor[3]{};
    float ambient[3]{};
    float sunDir[3]{};
    float moonDir[3]{};
    float nightAmount = 0.0f;
    float timeHours = 10.0f;
};

class DayNightCycle {
public:
    void SetHours(double hours);
    void SetDayLengthSeconds(double seconds);
    void SetPaused(bool paused);
    void TogglePaused();
    void Advance(double dtSeconds);

    double Hours() const { return hours_; }
    double DayLengthSeconds() const { return dayLengthSeconds_; }
    bool Paused() const { return paused_; }
    float NightAmount() const { return nightAmount_; }

    DayNightLighting MakeLighting() const;

private:
    double hours_ = 10.0;
    double dayLengthSeconds_ = 360.0;
    bool paused_ = false;
    float nightAmount_ = 0.0f;
};
