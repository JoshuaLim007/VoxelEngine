#pragma once

#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct AgentCommand
{
    int id = 0;
    std::string op;
    std::string error;

    bool hasPos = false;
    double x = 0, y = 0, z = 0;
    bool hasYaw = false;
    float yawDeg = 0;
    bool hasPitch = false;
    float pitchDeg = 0;

    bool hasLook = false;
    double lookX = 0, lookY = 0, lookZ = 0;

    bool hasMove = false;
    double forward = 0, right = 0, up = 0;

    int frames = 1;
    int maxFrames = 12000;

    bool hasDebugView = false;
    int debugView = 0;
    bool hasFxaa = false;
    bool fxaa = true;
    bool hasBloom = false;
    bool bloom = true;
    bool hasLodThreshold = false;
    float lodThreshold = 1.5f;
    bool hasStats = false;
    bool stats = false;

    std::string views = "default";
    bool timeline = false;
};

class AgentSession
{
public:
    ~AgentSession();

    bool Start(const std::string& observeDir);
    void Stop();
    bool Running() const { return running_; }
    const std::string& ObserveDir() const { return observeDir_; }

    // Non-blocking. Returns false when the queue is empty.
    bool Poll(AgentCommand& cmd);
    bool StdinClosed() const { return stdinClosed_; }

    void ReplyRaw(const std::string& jsonLine);
    void ReplyError(int id, const std::string& error);

private:
    void ReaderMain();

    std::string observeDir_;
    std::thread reader_;
    mutable std::mutex mu_;
    std::vector<std::string> lines_;
    bool running_ = false;
    bool stop_ = false;
    bool stdinClosed_ = false;
};
