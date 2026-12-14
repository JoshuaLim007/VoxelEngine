# VoxelEngine
Realtime Voxel Raytracing Engine

Created using SDL2, CUDA, C++

Uses Brickmap structure based on this paper:
https://studenttheses.uu.nl/handle/20.500.12932/20460

This is in the early stages of development

Currently the basic raytracing algorithm is implemented: a brickmap acceleration structure for voxel raytracing. Memory is optimized to use bits instead of bytes (bit arrays). However the current project is missing key features listed below.


### Streaming, LOD and 3D world generation
The world is infinite in X, Y and Z. Voxel detail follows the screen: a voxel should cover at most ~1.5 pixels wherever it is, from 1-unit micro voxels next to the camera to 4096-unit voxels at the horizon (view distance about 2 million units).

* **Cascades (geometric clipmap).** Cascade `k` is a resident window of 32 x 8 x 32 super-chunks centred on the camera at `2^k` scale (cell = `32 * 2^k` units, super-chunk = `256 * 2^k`), so each cascade doubles the reach: 10 cascades reach `4096 * 2^9`. Every window is a fixed GPU torus (`key mod window`), sliding it never moves data. The tracer walks the cascades finest first and hands a ray to the next cascade where it leaves the box of the previous one (boxes are strictly nested). Rays are camera-relative floats, so precision is relative to distance. Shadow rays start in the cascade of their hit and only go outward; a hand-over ignores "started inside a coarse voxel" hits to avoid seams.
* **LOD per chunk, from screen space.** The wanted voxel size at a chunk's distance (real fov and screen height, `pixel_threshold`) is split into cascade + chunk LOD: a chunk is generated at LOD 0-4 and every brick cell holds `(32 >> lod)^3` voxels, i.e. 8x less memory per level. Chunks lying under a finer cascade are only seen where the finer chunk is missing (see below) and are kept at the fixed, cheap `COVERED_LOD` 3. Hysteresis avoids flip-flopping; a level change regenerates the chunk on a worker thread and swaps it in atomically.
* **Cheap memory.** A cell is `EMPTY`, uniform `SOLID` (nothing stored, so solid ground costs no voxel data) or a pool brick (1 header word with tight bounds + packed voxel bits). One pool is shared by all cascades (chunks are stored in 64 KB blocks to survive fragmentation). Under pressure the farthest chunks are evicted and a global LOD bias coarsens everything; the default budget is 512 MB (about 45 MB are used in practice).
* **3D terrain.** `TerrainGenerator` (CPU, double precision, integer-lattice noise) combines a height field with large-scale octaves, 3D overhangs, tunnels/caverns below the surface, and floating islands. Brick classification uses analytic bounds so empty/solid bricks are never voxelised; fBm octaves smaller than two voxels are dropped and 3D features fade out by voxel size (overhang <= 16, caves <= 8, islands <= 64 units), which makes far cascades cheap.
* **Uploads and empty-space skipping.** Cells use tiled Morton order, so a super-chunk is one contiguous tile and only dirty tiles are uploaded (nearby dirty tiles are merged into one copy, because a copy call costs more than a few idle tiles). Rays skip empty space with two bounds: an exact per-cell distance field rebuilt off-thread, and a per-super-chunk distance that is rebuilt on the main thread whenever a chunk's loaded / non-empty state changes (so it is never stale).
* **Content-slab ray clipping.** The generator knows the vertical extent of all content (`ContentMaxY`, from the height-sum bound, overhang amplitude and island ceiling). Rays that point up from above it return the sky immediately, and other rays enter each cascade at the slab instead of walking the empty space above it, so sky views cost no more than ground views. When a ray is handed to the next cascade while inside a solid region, the whole solid run (cells and voxels) is skipped so no false internal surface appears at the hand-over.
* **Progressive, predictive streaming.** A chunk that is not resident and would be expensive (LOD < `BOOTSTRAP_LOD`) is first built at a cheap stand-in LOD (about 1/25 of the generation cost), at 4x priority, and is marked `provisional`. It is refined to its exact LOD afterwards, so the horizon and the area around a fast-moving or teleported camera fill in with coarse geometry instead of holes. If a refinement does not fit into the pool, the existing data is kept. The camera velocity (smoothed from real frame deltas) gives a look-ahead position (0.6 s, at most 1024 units) that drives LOD, priority and re-scanning, so chunks refine before the camera arrives; windows, eviction and slot mapping always use the real camera, and once the camera stops everything is re-evaluated at its exact position (which keeps results independent of how the camera got there).
* **No holes while streaming.** A super-chunk that has no data yet is flagged in the per-super-chunk distance array (`SC_NOT_RESIDENT`). When a ray enters one, the tracer does not see air: it traces the part of the ray inside that super-chunk through the next coarser cascade that has data at that place (the stand-ins under the finer cascades exist for exactly this), then continues in the fine cascade. So flying fast, teleporting or being refused by a full pool shows coarse terrain instead of empty space, and the real chunks replace it as they arrive. The scheduler supports this: every cascade keeps its own candidate heap (a fine cascade cannot starve a coarse one) and the best candidates of all cascades take the free places in the build queue, replacing weaker queued requests; a chunk without any coarser data is a "hole" and goes first, ranked by angular size so every cascade's near part competes equally (coarse stand-ins everywhere first, then refinement).
* **Fast generation.** The generator is 3.9x faster than the milestone-2 one and bit-identical to it: gradient cells hashed once per lattice cell, per-axis cell runs, row-wise lattice interpolation, Morton lookup tables, range pre-checks for caves/islands, and `countr_zero`-based brick bounds. Chunk workers leave four hardware threads to the main thread, and the in-flight / integration limits are sized so that workers never starve (the world around the start position settles in about 8 s instead of 77 s, with no frame over 50 ms while flying through it).

Tunables: `WORLD_SC_*`, `MAX_CASCADES`, `POOL_WORDS`, `DF_MAX_SKIP`, `BOOTSTRAP_LOD`, `COVERED_LOD`, `PREDICT_SECONDS`, `MAX_QUEUED_CHUNKS`, `INTEGRATE_BUDGET_MS` (`ChunkStreamingManager.cuh`, `VolumeRaytracer.cuh`), `LodSettings` (`pixel_threshold`, `hysteresis`), fog density and step budgets in `Renderer.cu`, world shape constants at the top of `TerrainGenerator.cpp`.

Supported range: chunk keys are `int32` (about +-5e11 units from the origin); the camera is `double`.

Known limits: the streaming window is real-camera centred, so prediction only helps LOD and priority (it cannot load chunks outside the window); stand-ins are coarse (and features thinner than their voxels, such as floating islands, are missing in them until the real chunks arrive); only the coarsest cascade has no fallback, so a teleport shows nothing at all for the first few frames; LOD changes are a hard swap (no cross-fade or geomorphing, since that would need both versions resident); far-field terrain relief is only visible while it is taller than the coarse voxels (the ground becomes a plane near the horizon), and floating islands fade out beyond ~32k units.

### Controls / command line
WASD + QE move (Shift = x128, mouse wheel = speed x2 / x0.5, from walking pace to crossing a continent), hold left mouse to look, `F1` tints voxels by total LOD (cascade + chunk LOD).

`VoxelApp.exe --capture out.bmp [--capture-seconds s] [--pos x y z] [--yaw d] [--pitch d] [--fly-to x y z --fly-frames n [--fly-after-settle] [--capture-at-fly-end]] [--lod-debug] [--no-fxaa] [--lod-threshold px] [--lod-hysteresis l] [--cascades n]` renders until streaming settles (or for `s` seconds; `--fly-after-settle` starts the flight only once the start position has loaded, `--capture-at-fly-end` saves while streaming is still busy), saves a screenshot and exits (also reports chunk counts, time to 50 % / 90 % loaded, pool use, idle kernel time and frame-time breakdown).

### ToDo list:
- Fully modifiable terrain / chunk persistence
- PBR lighting
- LOD cross-fade / geomorphing (needs two resident versions of a chunk)
- GPU terrain generation
- Proper Indirect lighting (denoise, temporal accumulation, etc...)
- Texture mapping and materials (colour is currently procedural from height and slope)
- Post process stack (Bloom, SSR, etc...)


### Screenshots:
![Demo Screenshot](demo/voxelrender0.PNG)
8k x 512 x 8k world size (no denoise)
![Demo Screenshot](demo/voxelrender1.PNG)
8k x 512 x 8k world size (no denoise)
