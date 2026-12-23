#include "AgentSession.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>

namespace {

struct Parser
{
    const std::string& s;
    size_t i = 0;
    std::string error;

    explicit Parser(const std::string& in) : s(in) {}

    void Skip()
    {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    }

    bool Eat(char c)
    {
        Skip();
        if (i < s.size() && s[i] == c) { ++i; return true; }
        return false;
    }

    bool ParseString(std::string& out)
    {
        Skip();
        if (i >= s.size() || s[i] != '"') { error = "expected string"; return false; }
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                const char e = s[i++];
                if (e == 'n') out.push_back('\n');
                else out.push_back(e);
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i >= s.size() || s[i] != '"') { error = "unterminated string"; return false; }
        ++i;
        return true;
    }

    bool ParseNumber(double& out)
    {
        Skip();
        const char* start = s.c_str() + i;
        char* end = nullptr;
        out = std::strtod(start, &end);
        if (end == start) { error = "expected number"; return false; }
        i = static_cast<size_t>(end - s.c_str());
        return true;
    }

    bool ParseBool(bool& out)
    {
        Skip();
        if (s.compare(i, 4, "true") == 0) { i += 4; out = true; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; out = false; return true; }
        error = "expected bool";
        return false;
    }

    bool SkipValue()
    {
        Skip();
        if (i >= s.size()) { error = "unexpected end"; return false; }
        if (s[i] == '"') { std::string tmp; return ParseString(tmp); }
        if (s[i] == '{') {
            ++i;
            Skip();
            if (Eat('}')) return true;
            while (true) {
                std::string key;
                if (!ParseString(key) || !Eat(':') || !SkipValue()) return false;
                if (Eat('}')) return true;
                if (!Eat(',')) { error = "expected comma"; return false; }
            }
        }
        if (s[i] == '[') {
            ++i;
            Skip();
            if (Eat(']')) return true;
            while (true) {
                if (!SkipValue()) return false;
                if (Eat(']')) return true;
                if (!Eat(',')) { error = "expected comma"; return false; }
            }
        }
        if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; return true; }
        if (s.compare(i, 4, "null") == 0) { i += 4; return true; }
        double n = 0;
        return ParseNumber(n);
    }
};

bool ParseViews(Parser& p, std::string& views)
{
    p.Skip();
    if (p.i < p.s.size() && p.s[p.i] == '"')
        return p.ParseString(views);
    if (!p.Eat('[')) { p.error = "views must be a string or array"; return false; }
    views.clear();
    p.Skip();
    if (p.Eat(']')) return true;
    while (true) {
        std::string item;
        if (!p.ParseString(item)) return false;
        if (!views.empty()) views.push_back(',');
        views += item;
        if (p.Eat(']')) return true;
        if (!p.Eat(',')) { p.error = "expected comma in views"; return false; }
    }
}

AgentCommand ParseCommand(const std::string& line)
{
    AgentCommand cmd;
    Parser p(line);
    if (!p.Eat('{')) { cmd.error = "expected object"; return cmd; }
    p.Skip();
    if (p.Eat('}')) { cmd.error = "empty command"; return cmd; }
    while (true) {
        std::string key;
        if (!p.ParseString(key) || !p.Eat(':')) { cmd.error = p.error.empty() ? "bad object" : p.error; return cmd; }
        if (key == "id") {
            double n = 0;
            if (!p.ParseNumber(n)) { cmd.error = p.error; return cmd; }
            cmd.id = static_cast<int>(n);
        } else if (key == "op") {
            if (!p.ParseString(cmd.op)) { cmd.error = p.error; return cmd; }
        } else if (key == "x") {
            if (!p.ParseNumber(cmd.x)) { cmd.error = p.error; return cmd; }
            cmd.hasPos = true;
        } else if (key == "y") {
            if (!p.ParseNumber(cmd.y)) { cmd.error = p.error; return cmd; }
            cmd.hasPos = true;
        } else if (key == "z") {
            if (!p.ParseNumber(cmd.z)) { cmd.error = p.error; return cmd; }
            cmd.hasPos = true;
        } else if (key == "yaw") {
            double n = 0;
            if (!p.ParseNumber(n)) { cmd.error = p.error; return cmd; }
            cmd.yawDeg = static_cast<float>(n);
            cmd.hasYaw = true;
        } else if (key == "pitch") {
            double n = 0;
            if (!p.ParseNumber(n)) { cmd.error = p.error; return cmd; }
            cmd.pitchDeg = static_cast<float>(n);
            cmd.hasPitch = true;
        } else if (key == "look_x" || key == "tx") {
            if (!p.ParseNumber(cmd.lookX)) { cmd.error = p.error; return cmd; }
            cmd.hasLook = true;
        } else if (key == "look_y" || key == "ty") {
            if (!p.ParseNumber(cmd.lookY)) { cmd.error = p.error; return cmd; }
            cmd.hasLook = true;
        } else if (key == "look_z" || key == "tz") {
            if (!p.ParseNumber(cmd.lookZ)) { cmd.error = p.error; return cmd; }
            cmd.hasLook = true;
        } else if (key == "forward") {
            if (!p.ParseNumber(cmd.forward)) { cmd.error = p.error; return cmd; }
            cmd.hasMove = true;
        } else if (key == "right") {
            if (!p.ParseNumber(cmd.right)) { cmd.error = p.error; return cmd; }
            cmd.hasMove = true;
        } else if (key == "up") {
            if (!p.ParseNumber(cmd.up)) { cmd.error = p.error; return cmd; }
            cmd.hasMove = true;
        } else if (key == "frames") {
            double n = 0;
            if (!p.ParseNumber(n)) { cmd.error = p.error; return cmd; }
            cmd.frames = std::max(1, static_cast<int>(n));
        } else if (key == "max_frames") {
            double n = 0;
            if (!p.ParseNumber(n)) { cmd.error = p.error; return cmd; }
            cmd.maxFrames = std::max(1, static_cast<int>(n));
        } else if (key == "debug_view") {
            double n = 0;
            if (!p.ParseNumber(n)) { cmd.error = p.error; return cmd; }
            cmd.debugView = static_cast<int>(n);
            cmd.hasDebugView = true;
        } else if (key == "fxaa") {
            if (!p.ParseBool(cmd.fxaa)) { cmd.error = p.error; return cmd; }
            cmd.hasFxaa = true;
        } else if (key == "bloom") {
            if (!p.ParseBool(cmd.bloom)) { cmd.error = p.error; return cmd; }
            cmd.hasBloom = true;
        } else if (key == "lod_threshold") {
            double n = 0;
            if (!p.ParseNumber(n)) { cmd.error = p.error; return cmd; }
            cmd.lodThreshold = static_cast<float>(n);
            cmd.hasLodThreshold = true;
        } else if (key == "stats") {
            if (!p.ParseBool(cmd.stats)) { cmd.error = p.error; return cmd; }
            cmd.hasStats = true;
        } else if (key == "views") {
            if (!ParseViews(p, cmd.views)) { cmd.error = p.error; return cmd; }
        } else if (key == "timeline") {
            if (!p.ParseBool(cmd.timeline)) { cmd.error = p.error; return cmd; }
        } else {
            if (!p.SkipValue()) { cmd.error = p.error; return cmd; }
        }
        if (p.Eat('}')) break;
        if (!p.Eat(',')) { cmd.error = "expected comma"; return cmd; }
    }
    if (cmd.op.empty()) cmd.error = "missing op";
    return cmd;
}

} // namespace

AgentSession::~AgentSession()
{
    Stop();
}

bool AgentSession::Start(const std::string& observeDir)
{
    observeDir_ = observeDir;
    stop_ = false;
    stdinClosed_ = false;
    running_ = true;
    reader_ = std::thread([this] { ReaderMain(); });
    return true;
}

void AgentSession::Stop()
{
    stop_ = true;
    running_ = false;
    if (reader_.joinable()) {
        // The reader is blocked on stdin. Detach so process exit is not stuck
        // if the parent never closes the pipe; quit still ends the render loop.
        reader_.detach();
    }
}

bool AgentSession::Poll(AgentCommand& cmd)
{
    std::string line;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (lines_.empty()) return false;
        line = std::move(lines_.front());
        lines_.erase(lines_.begin());
    }
    cmd = ParseCommand(line);
    return true;
}

void AgentSession::ReplyRaw(const std::string& jsonLine)
{
    std::cout << jsonLine << std::endl;
}

void AgentSession::ReplyError(int id, const std::string& error)
{
    std::string escaped;
    for (char c : error) {
        if (c == '\\' || c == '"') escaped.push_back('\\');
        escaped.push_back(c);
    }
    std::cout << "{\"id\":" << id << ",\"ok\":false,\"error\":\"" << escaped << "\"}" << std::endl;
}

void AgentSession::ReaderMain()
{
    std::string line;
    while (!stop_ && std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::lock_guard<std::mutex> lock(mu_);
        lines_.push_back(std::move(line));
    }
    stdinClosed_ = true;
}
