// SDLRenderer.cpp : Defines the functions for the static library.
//

#include "SDLRenderer.h"
#include <SDL.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#include <SDL_opengl.h>
#include <functional>
#include <chrono>

#ifdef _MSC_VER
#pragma comment(lib, "opengl32.lib")
#endif

#undef main

Renderer::Renderer(std::string title) : title(title)
{
}
bool Renderer::Init(int width, int height, float scale, bool hidden)
{
    w = width / scale;
    h = height / scale;
    // Use raw pixels: opt out of Windows DPI virtualization (otherwise a 1080p window is scaled up
    // by the display scale and can cover a 1440p screen). Must run before any window is created.
#ifdef _WIN32
    SetProcessDPIAware();
#endif
    SDL_SetHint("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2");
    if (SDL_Init(SDL_INIT_VIDEO) != 0)
        return false;

    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    const Uint32 flags = SDL_WINDOW_OPENGL | (hidden ? SDL_WINDOW_HIDDEN : SDL_WINDOW_SHOWN);
    window = SDL_CreateWindow(title.c_str(), SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, w, h, flags);
    if (!window)
        return false;
    context = SDL_GL_CreateContext(window);
    if (!context || SDL_GL_MakeCurrent(window, context) != 0)
        return false;
    SDL_GL_SetSwapInterval(0);   // no vsync: present as fast as frames are produced
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 0);

    // The frame texture, filled on the GPU by the callbacks and drawn as one screen-filling quad.
    texWidth = width;
    texHeight = height;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glEnable(GL_TEXTURE_2D);
    glViewport(0, 0, w, h);
    return glGetError() == GL_NO_ERROR;
}
void Renderer::AddRenderEventCallback(std::function<void(const CallbackData &)> callback)
{
    callbacks.push_back(callback);
}
Renderer::~Renderer()
{
    if (texture) glDeleteTextures(1, &texture);
    if (context) SDL_GL_DeleteContext(context);
    if (window) SDL_DestroyWindow(window);
    SDL_Quit();
}
void Renderer::Close()
{
    closing = true;
}
bool Renderer::Render(double& frameTime)
{
    auto t0 = std::chrono::high_resolution_clock::now();

    CallbackData data{};
    data.deltaTime = lastFrameTime;
    data.renderer = this;
    data.texture = texture;
    data.width = texWidth;
    data.height = texHeight;
    for (auto &callback : callbacks)
    {
        callback(data);
    }

    // Texture row 0 is the top of the image; GL texture coordinates start at the bottom.
    const auto swap0 = std::chrono::high_resolution_clock::now();
    glBindTexture(GL_TEXTURE_2D, texture);
    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 1.0f); glVertex2f(-1.0f, -1.0f);
    glTexCoord2f(1.0f, 1.0f); glVertex2f( 1.0f, -1.0f);
    glTexCoord2f(1.0f, 0.0f); glVertex2f( 1.0f,  1.0f);
    glTexCoord2f(0.0f, 0.0f); glVertex2f(-1.0f,  1.0f);
    glEnd();
    SDL_GL_SwapWindow(window);
    if (swapTiming_) {
        const double swapMs = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - swap0).count();
        swapTiming_(swapMs);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    auto td = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / (1000.0 * 1000.0);
    lastFrameTime = td;
    frameTime = lastFrameTime;

    return !closing;
}