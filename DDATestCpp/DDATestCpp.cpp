
#include "DDA.cuh"
#include <SDL.h>
#include <fstream>
#include <iostream>
using namespace GPUDDA;

#undef main
#include <cmath>
#include <string>
#include <tuple>
#include <vector>

#define RAYS 1000000

// Function to initialize SDL and create a window
bool initSDL(SDL_Window **window, SDL_Renderer **renderer, int width, int height)
{
    if (SDL_Init(SDL_INIT_VIDEO) < 0)
    {
        std::cerr << "SDL could not initialize! SDL_Error: " << SDL_GetError() << std::endl;
        return false;
    }

    *window = SDL_CreateWindow("SDL Window", SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED, width, height,
                               SDL_WINDOW_SHOWN);
    if (*window == nullptr)
    {
        std::cerr << "Window could not be created! SDL_Error: " << SDL_GetError() << std::endl;
        return false;
    }

    *renderer = SDL_CreateRenderer(*window, -1, SDL_RENDERER_ACCELERATED);
    if (*renderer == nullptr)
    {
        std::cerr << "Renderer could not be created! SDL_Error: " << SDL_GetError() << std::endl;
        return false;
    }

    return true;
}

// Function to close SDL and destroy the window
void closeSDL(SDL_Window *window, SDL_Renderer *renderer)
{
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
}

int main()
{
    int rows = 4024, cols = 4024;
    std::vector<char> grid(rows * cols);

    std::ifstream infile("C:\\Users\\joshu\\source\\repos\\PythonTest\\DDATest\\voxel_buffer.txt");
    if (!infile)
    {
        std::cerr << "Unable to open file voxel_buffer.txt";
        return 1;
    }
    for (int i = 0; i < rows * cols; ++i)
    {
        int temp;
        infile >> temp;
        grid[i] = (temp != 0);
    }
    infile.close();

    VoxelBuffer<2> *voxelBuffer = new VoxelBuffer<2>();
    voxelBuffer->grid = BitArray(grid.size());
    for (size_t i = 0; i < grid.size(); ++i)
    {
        voxelBuffer->grid[i] = grid[i];
    }
    voxelBuffer->dimensions[1] = rows;
    voxelBuffer->dimensions[0] = cols;
    int factor = 8;
    auto datas = createBuffersFromVoxels(*voxelBuffer, factor);

    delete[] voxelBuffer->grid.Raw();
    delete voxelBuffer;
    grid.clear();

    auto low_res_buffer = std::get<0>(datas);
    auto low_res_grid_data = std::get<1>(datas);
    auto low_res_chunk_bounds = std::get<2>(datas);

    SDL_Window *window = nullptr;
    SDL_Renderer *renderer = nullptr;

    if (!initSDL(&window, &renderer, 1920, 1080))
    {
        return 1;
    }

    bool quit = false;
    SDL_Event e;

    SDL_SetRenderDrawColor(renderer, 0xFF, 0xFF, 0xFF, 0xFF);
    SDL_RenderClear(renderer);

    VoxelRaytracer2D raytracer(RAYS);
    raytracer.UploadVoxelBuffer(low_res_buffer);
    raytracer.UploadVoxelBufferDataBounds(reinterpret_cast<Bounds<float2> *>(low_res_chunk_bounds),
                                          low_res_buffer.dimensions[0] * low_res_buffer.dimensions[1]);
    raytracer.UploadVoxelBufferDatas(low_res_grid_data, low_res_buffer.dimensions[0] * low_res_buffer.dimensions[1]);
    raytracer.SetFactor(factor);

    int offsetX = 0, offsetY = 0;
    bool dragging = false;
    int lastMouseX = 0, lastMouseY = 0;
    float2 origin = make_float2(0, 0);
    float2 ray = make_float2(1, 1);

    bool setPosition = false;
    bool setRayDirection = false;
    auto scale = 8;

    int rays = RAYS;
    std::vector<float2> rayDirections(rays);
    std::vector<float2> origins(rays);

    while (!quit)
    {
        while (SDL_PollEvent(&e) != 0)
        {
            if (e.type == SDL_QUIT)
            {
                quit = true;
            }
            else if (e.type == SDL_MOUSEBUTTONDOWN && e.button.button == SDL_BUTTON_LEFT)
            {
                dragging = true;
                lastMouseX = e.button.x;
                lastMouseY = e.button.y;
            }
            else if (e.type == SDL_MOUSEBUTTONUP && e.button.button == SDL_BUTTON_LEFT)
            {
                dragging = false;
            }
            else if (e.type == SDL_MOUSEMOTION && dragging)
            {
                int deltaX = e.motion.x - lastMouseX;
                int deltaY = e.motion.y - lastMouseY;
                offsetX += deltaX;
                offsetY += deltaY;
                lastMouseX = e.motion.x;
                lastMouseY = e.motion.y;
            }

            else if (e.type == SDL_KEYDOWN)
            {
                if (e.key.keysym.sym == SDLK_t)
                {
                    setPosition = true;
                }
                else if (e.key.keysym.sym == SDLK_f)
                {
                    setRayDirection = true;
                }
            }
            else if (e.type == SDL_KEYUP)
            {
                if (e.key.keysym.sym == SDLK_t)
                {
                    setPosition = false;
                }
                else if (e.key.keysym.sym == SDLK_f)
                {
                    setRayDirection = false;
                }
            }

            if (setPosition)
            {
                int mouseX, mouseY;
                SDL_GetMouseState(&mouseX, &mouseY);
                origin = make_float2((float)(mouseX - offsetX) / scale, (float)(mouseY - offsetY) / scale);
            }
            if (setRayDirection)
            {
                int mouseX, mouseY;
                SDL_GetMouseState(&mouseX, &mouseY);
                auto dir = make_float2((float)(mouseX - offsetX) / scale - origin.x,
                                       (float)(mouseY - offsetY) / scale - origin.y);
                ray = dir;
            }
        }

        for (int i = 0; i < rays; ++i)
        {
            origins[i] = origin;
            float angle = (2.0f * M_PI / rays) * i;
            rayDirections[i] = make_float2(cos(angle), sin(angle));
        }

        auto gpuHitPos = raytracer.Raytrace(origins, rayDirections);

        SDL_SetRenderDrawColor(renderer, 0xFF, 0xFF, 0xFF, 0xFF);
        SDL_RenderClear(renderer);

        int window_width, window_height;
        SDL_GetWindowSize(window, &window_width, &window_height);

        // Draw each voxel in the low res buffer as a rectangle
        for (int y = 0; y < low_res_buffer.dimensions[1]; ++y)
        {
            for (int x = 0; x < low_res_buffer.dimensions[0]; ++x)
            {
                SDL_Rect rect;
                rect.x = static_cast<int>(x * factor * scale) + offsetX;
                rect.y = static_cast<int>(y * factor * scale) + offsetY;
                rect.w = static_cast<int>(factor * scale + 1);
                rect.h = static_cast<int>(factor * scale + 1);

                if (rect.x + rect.w < 0 || rect.x > window_width || rect.y + rect.h < 0 || rect.y > window_height)
                {
                    continue; // Skip rendering if the rectangle is outside the window
                }

                if (low_res_buffer.grid[y * low_res_buffer.dimensions[0] + x] != 1)
                {
                    SDL_SetRenderDrawColor(renderer, 0xAF, 0xD8, 0xE6, 0xFF); // Light pastel blue color
                    SDL_RenderFillRect(renderer, &rect);
                }

                // Draw the smaller voxels within each chunk
                VoxelBuffer<2> chunkData = low_res_grid_data[y * low_res_buffer.dimensions[0] + x];
                for (int dy = 0; dy < chunkData.dimensions[1]; ++dy)
                {
                    for (int dx = 0; dx < chunkData.dimensions[0]; ++dx)
                    {
                        SDL_Rect smallRect;
                        smallRect.x = rect.x + dx * scale;
                        smallRect.y = rect.y + dy * scale;
                        smallRect.w = scale + 1;
                        smallRect.h = scale + 1;

                        // draw voxels
                        if (chunkData.grid[dy * chunkData.dimensions[0] + dx] == 1)
                        {
                            SDL_SetRenderDrawColor(renderer, 0xFF, 0xC0, 0xCB, 0xFF); // Light pastel red color
                            SDL_RenderFillRect(renderer, &smallRect);
                            SDL_SetRenderDrawColor(renderer, 0x77, 0x77, 0x77, 0x22); // Lighter black color
                            SDL_RenderDrawRect(renderer, &smallRect);
                        }
                        else
                        {
                            SDL_SetRenderDrawColor(renderer, 0xFF, 0xFF, 0xE0, 0xFF); // Light pastel yellow color
                            SDL_RenderFillRect(renderer, &smallRect);
                            SDL_SetRenderDrawColor(renderer, 0x77, 0x77, 0x77, 0x22); // Lighter black color
                            SDL_RenderDrawRect(renderer, &smallRect);
                        }
                    }
                }
            }
        }

        for (int y = 0; y < low_res_buffer.dimensions[1]; ++y)
        {
            for (int x = 0; x < low_res_buffer.dimensions[0]; ++x)
            {

                SDL_Rect rect;
                rect.x = static_cast<int>(x * factor * scale) + offsetX;
                rect.y = static_cast<int>(y * factor * scale) + offsetY;
                rect.w = static_cast<int>(factor * scale + 1);
                rect.h = static_cast<int>(factor * scale + 1);

                if (rect.x + rect.w < 0 || rect.x > window_width || rect.y + rect.h < 0 || rect.y > window_height)
                {
                    continue; // Skip rendering if the rectangle is outside the window
                }

                SDL_Rect boundsRect;
                float4 bounds = low_res_chunk_bounds[y * low_res_buffer.dimensions[0] + x];

                // draw borders around chunks
                if (low_res_buffer.grid[y * low_res_buffer.dimensions[0] + x] != 1)
                {
                    SDL_SetRenderDrawColor(renderer, 0x00, 0x00, 0x00, 0xFF); // Black color
                    SDL_RenderDrawRect(renderer, &rect);
                }

                // Draw the bounding box of the chunk
                boundsRect.x = static_cast<int>(x * factor * scale + bounds.x * scale) + offsetX;
                boundsRect.y = static_cast<int>(y * factor * scale + bounds.y * scale) + offsetY;
                boundsRect.w = static_cast<int>((bounds.z - bounds.x + 1) * scale + 1);
                boundsRect.h = static_cast<int>((bounds.w - bounds.y + 1) * scale + 1);
                SDL_SetRenderDrawColor(renderer, 0x80, 0x00, 0x80, 0xFF); // Purple color
                SDL_RenderDrawRect(renderer, &boundsRect);

                boundsRect.x -= 1;
                boundsRect.y -= 1;
                boundsRect.w += 2;
                boundsRect.h += 2;
                SDL_RenderDrawRect(renderer, &boundsRect);
            }
        }

        // Draw a ray for each ray in rayDirections buffer
        int is = 10000;
        for (int i = 0; i < rays; i += is)
        {
            if (!gpuHitPos.valid[i])
                continue;                                             // Skip if no hit
            SDL_SetRenderDrawColor(renderer, 0x00, 0x00, 0xFF, 0xFF); // Blue color
            SDL_RenderDrawLine(renderer, origins[i].x * scale + offsetX, origins[i].y * scale + offsetY,
                               origins[i].x * scale + offsetX + rayDirections[i].x * scale * gpuHitPos.distance[i],
                               origins[i].y * scale + offsetY + rayDirections[i].y * scale * gpuHitPos.distance[i]);
            float2 hit = gpuHitPos.hitPoint[i];
            float2 normal = gpuHitPos.normal[i];
            SDL_SetRenderDrawColor(renderer, 0x00, 0xFF, 0x00, 0xFF); // Green color
            SDL_RenderDrawLine(renderer, hit.x * scale + offsetX, hit.y * scale + offsetY,
                               hit.x * scale + offsetX - normal.x * scale * 10,
                               hit.y * scale + offsetY - normal.y * scale * 10);
        }

        int radius = 5;

        for (size_t i = 0; i < rays; i += is)
        {
            SDL_SetRenderDrawColor(renderer, 0xFF, 0x00, 0x00, 0xFF); // Red color
            for (int w = 0; w < radius * 2; w++)
            {
                for (int h = 0; h < radius * 2; h++)
                {
                    int dx = radius - w; // horizontal offset
                    int dy = radius - h; // vertical offset
                    if ((dx * dx + dy * dy) <= (radius * radius))
                    {
                        SDL_RenderDrawPoint(renderer, gpuHitPos.hitPoint[i].x * scale + dx + offsetX,
                                            gpuHitPos.hitPoint[i].y * scale + dy + offsetY);
                    }
                }
            }
        }

        int avg_steps = 0;
        for (int i = 0; i < rays; ++i)
        {
            avg_steps += gpuHitPos.steps[i];
        }
        avg_steps /= rays;
        std::string text = "Avg Steps: " + std::to_string(avg_steps);
        std::cout << text << std::endl;

        SDL_RenderPresent(renderer);
    }

    closeSDL(window, renderer);

    delete[] low_res_buffer.grid.Raw();
    delete[] low_res_grid_data;
    delete[] low_res_chunk_bounds;

    return 0;
}
