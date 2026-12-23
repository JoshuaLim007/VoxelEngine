#pragma once
#include <SDL.h>
#include <functional>
#include <string>
#include <vector>
#undef main

struct PixelData
{
    uint16_t b, g, r, a;
	static constexpr int CHANNEL_COUNT = 4;
    static constexpr float HDR_MAX = 16.0f;
    static float to_float(uint16_t v) {
        return (float)v * (HDR_MAX / 65535.0f);
    }
    static uint16_t from_float(float v) {
        v = fminf(fmaxf(v, 0.0f), HDR_MAX);
        return (uint16_t)roundf(v * (65535.0f / HDR_MAX));
    }
};
class Renderer;
struct CallbackData
{
    Renderer *renderer;
    // OpenGL texture (GL_RGBA8, width x height, row 0 = top) shown after the callbacks return.
    // The callback fills it on the GPU (e.g. through CUDA-OpenGL interop).
    unsigned int texture = 0;
    int width = 0, height = 0;
    double deltaTime;
};
// Presents a GPU texture in an SDL window through OpenGL (no CPU copy of the frame).
class Renderer
{
    bool closing = false;
    std::string title{};
    SDL_Window *window = nullptr;
    SDL_GLContext context = nullptr;
    unsigned int texture = 0;
    int texWidth = 0, texHeight = 0;
    std::vector<std::function<void(const CallbackData &)>> callbacks;
    int w = 0, h = 0;
	double lastFrameTime = 0.0;

  public:
    inline SDL_Window *GetWindow()
    {
        return window;
    }
    inline unsigned int GetTexture() const
    {
        return texture;
    }
    Renderer(std::string);
    void AddRenderEventCallback(std::function<void(const CallbackData &)>);
    ~Renderer();
    bool Init(int width, int height, float scale, bool hidden = false);
    void Close();
    bool Render(double& frameTime);
    // Called with the milliseconds spent drawing the quad and swapping the window.
    // Invoked after the swap returns, so the callback itself is not on the frame that stalled.
    void SetSwapTiming(void (*fn)(double ms)) { swapTiming_ = fn; }

private:
    void (*swapTiming_)(double) = nullptr;
};

#include <array>
class Keyboard
{
public:
    void update()
    {
        previous = current;

        const Uint8* state = SDL_GetKeyboardState(nullptr);

        std::copy(
            state,
            state + SDL_NUM_SCANCODES,
            current.begin()
        );
    }

    // Key was pressed this frame
    bool down(SDL_Scancode key) const
    {
        return current[key] && !previous[key];
    }

    // Key was released this frame
    bool up(SDL_Scancode key) const
    {
        return !current[key] && previous[key];
    }

    // Key is currently being held
    bool held(SDL_Scancode key) const
    {
        return current[key];
    }

private:
    std::array<Uint8, SDL_NUM_SCANCODES> current{};
    std::array<Uint8, SDL_NUM_SCANCODES> previous{};
};
