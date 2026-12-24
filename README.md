# VoxelEngine
Realtime Voxel Raytracing Engine

Created using SDL2, CUDA, C++

Uses Brickmap structure based on this paper:
https://studenttheses.uu.nl/handle/20.500.12932/20460

This is in the early stages of development

Currently the basic raytracing algorithm is implemented: a brickmap acceleration structure for voxel raytracing. Memory is optimized to use bits instead of bytes (bit arrays). However the current project is missing key features listed below.


### Streaming, LOD and 3D world generation
The world is infinite in X, Y and Z and uses micro voxels: 1 voxel = 10 cm, so 10 voxels = 1 metre (`Terrain::WORLD_SCALE` = 10). Voxel detail follows the screen: a voxel should cover at most ~1.5 pixels wherever it is, from 10 cm voxels next to the camera to 410 m voxels at the horizon (view distance about 2 million units = 210 km).

* **Cascades (geometric clipmap).** Cascade `k` is a resident window of 32 x 8 x 32 super-chunks centred on the camera at `2^k` scale (cell = `32 * 2^k` units, super-chunk = `256 * 2^k`), so each cascade doubles the reach: 10 cascades reach `4096 * 2^9`. Every window is a fixed GPU torus (`key mod window`), sliding it never moves data. The tracer walks the cascades finest first and hands a ray to the next cascade where it leaves the box of the previous one (boxes are strictly nested). Rays are camera-relative floats, so precision is relative to distance. Shadow rays start in the cascade of their hit and only go outward; a hand-over ignores "started inside a coarse voxel" hits to avoid seams.
* **LOD per chunk, from screen space.** The wanted voxel size at a chunk's distance (real fov and screen height, `pixel_threshold`) is split into cascade + chunk LOD: a chunk is generated at LOD 0-4 and every brick cell holds `(32 >> lod)^3` voxels, i.e. 8x less memory per level. Chunks lying under a finer cascade are only seen where the finer chunk is missing (see below) and are kept at the fixed, cheap `COVERED_LOD` 3. Hysteresis avoids flip-flopping; a level change regenerates the chunk on a worker thread and swaps it in atomically. Shading normals are an occupancy gradient. A sample that crosses a chunk LOD or a cascade window reads that neighbour's real voxels (the next coarser cascade outside the window), and a face against a coarser neighbour is filtered at that coarser spacing so both sides share a slope. A step only as tall as that coarser voxel is lit like the surface above it; a taller face keeps its own normal.
* **Cheap memory.** A cell is `EMPTY`, uniform `SOLID` (nothing stored, so solid ground costs no voxel data) or a pool brick (1 header word with tight bounds + packed voxel bits). One pool is shared by all cascades (chunks are stored in 64 KB blocks to survive fragmentation). Under pressure the farthest chunks are evicted and a global LOD bias coarsens everything; the default budget is 512 MB (about 45 MB are used in practice).
* **3D terrain.** `TerrainGenerator` (CPU, double precision, integer-lattice noise) combines a height field with large-scale octaves, 3D overhangs, tunnels/caverns below the surface, and floating islands. Shapes are authored in metres and scaled by `WORLD_SCALE`: peaks around 1.5 km, a low-frequency mask separating mountain ranges from plains, and octaves shorter than 300 m losing amplitude faster than wavelength (smooth at the metre scale, finest detail 0.6 m). Caves are a shallow band (3-40 m below the surface), since only their openings can be seen and every carved brick costs time and memory. Brick classification uses analytic bounds so empty/solid bricks are never voxelised; fBm octaves smaller than two voxels are dropped and 3D features fade out by voxel size (overhang <= 4.5 m, caves <= 2 m, islands <= 64 m), which makes far cascades cheap.
* **Uploads and empty-space skipping.** Cells use tiled Morton order, so a super-chunk is one contiguous tile and only dirty tiles are uploaded (nearby dirty tiles are merged into one copy, because a copy call costs more than a few idle tiles). Rays skip empty space with two bounds: an exact per-cell distance field rebuilt off-thread, and a per-super-chunk distance that is rebuilt on the main thread whenever a chunk's loaded / non-empty state changes (so it is never stale).
* **Content-slab ray clipping.** The generator knows the vertical extent of all content (`ContentMaxY`, from the height-sum bound, overhang amplitude and island ceiling). Rays that point up from above it return the sky immediately, and other rays enter each cascade at the slab instead of walking the empty space above it, so sky views cost no more than ground views. When a ray is handed to the next cascade while inside a solid region, the whole solid run (cells and voxels) is skipped so no false internal surface appears at the hand-over.
* **Progressive, predictive streaming.** A chunk that is not resident and would be expensive (LOD < `BOOTSTRAP_LOD`) is first built at a cheap stand-in LOD (about 1/25 of the generation cost), at 4x priority, and is marked `provisional`. It is refined to its exact LOD afterwards, so the horizon and the area around a fast-moving or teleported camera fill in with coarse geometry instead of holes. If a refinement does not fit into the pool, the existing data is kept. The camera velocity (smoothed from real frame deltas) gives a look-ahead position (0.6 s, at most 1024 units) that drives LOD, priority and re-scanning, so chunks refine before the camera arrives; windows, eviction and slot mapping always use the real camera, and once the camera stops everything is re-evaluated at its exact position (which keeps results independent of how the camera got there).
* **No holes while streaming.** A super-chunk that has no data yet is flagged in the per-super-chunk distance array (`SC_NOT_RESIDENT`). When a ray enters one, the tracer does not see air: it traces the part of the ray inside that super-chunk through the next coarser cascade that has data at that place (the stand-ins under the finer cascades exist for exactly this), then continues in the fine cascade. So flying fast, teleporting or being refused by a full pool shows coarse terrain instead of empty space, and the real chunks replace it as they arrive. The scheduler supports this: every cascade keeps its own candidate heap (a fine cascade cannot starve a coarse one) and the best candidates of all cascades take the free places in the build queue, replacing weaker queued requests; a chunk without any coarser data is a "hole" and goes first, ranked by angular size so every cascade's near part competes equally (coarse stand-ins everywhere first, then refinement).
* **Fast generation.** Gradient cells are hashed once per lattice cell, with per-axis cell runs, row-wise lattice interpolation, Morton lookup tables, range pre-checks for caves/islands, and `countr_zero`-based brick bounds. The vertically stacked super-chunks of a column share one height map (an LRU cache of immutable maps), whose min/max also classifies whole super-chunks as empty or solid. Chunk workers (up to 12, below normal priority) leave four hardware threads to the main thread. A full settle of all 10 cascades at 1080p takes about 56 CPU-seconds of generation (about 17 s wall-clock, now bounded by the per-frame integration budget), with no frame over 50 ms.

Tunables: `WORLD_SC_*`, `MAX_CASCADES`, `POOL_WORDS`, `DF_MAX_SKIP`, `BOOTSTRAP_LOD`, `COVERED_LOD`, `PREDICT_SECONDS`, `MAX_QUEUED_CHUNKS`, `INTEGRATE_BUDGET_MS` (`ChunkStreamingManager.cuh`, `VolumeRaytracer.cuh`), `LodSettings` (`pixel_threshold`, `hysteresis`), height fog (per metre, with a scale height) and step budgets in `Renderer.cu`, world shape constants at the top of `TerrainGenerator.cpp`.

Supported range: chunk keys are `int32` (about +-5e11 units from the origin); the camera is `double`.

Known limits: the streaming window is real-camera centred, so prediction only helps LOD and priority (it cannot load chunks outside the window); stand-ins are coarse (and features thinner than their voxels, such as floating islands, are missing in them until the real chunks arrive); only the coarsest cascade has no fallback, so a teleport shows nothing at all for the first few frames; LOD changes are a hard swap (no cross-fade or geomorphing, since that would need both versions resident); far-field terrain relief is only visible while it is taller than the coarse voxels (the ground becomes a plane near the horizon), and floating islands fade out beyond ~32k units.

### Controls / command line
Interactive play starts in walk mode: WASD walks, Shift sprints, Space jumps, mouse looks. `Tab` toggles free-fly (WASD + QE, Shift = x128, mouse wheel = speed). `P` pauses the day/night cycle, `[` / `]` change its speed. `F1` tints voxels by total LOD (cascade + chunk LOD). A full day lasts 6 minutes by default. `F4` writes `frame-timeline.json` (Chrome trace / Perfetto). The `frame` bar is wall time from one frame to the next, including the GL swap and the frame-time log. CPU scopes cover input, keys, camera, streaming (wait, predict, evict, scan, per-cascade `stream.scan.cN`, cancel, queue, integrate, upload, and upload columns/field/grid/distance), the cascade table, trace submit, the copy/kernel join, post, present, the kernel query, stats, capture, and the HUD. GPU scopes cover uploads, the trace, post and present. Counter tracks record loaded chunks, in-flight, queued, integrated, upload KB and camera speed. Recording does not wait on the GPU; GPU scopes finish a few frames later. Frames over 12 ms are kept even after the ring overwrites them. `--timeline file.json` writes the same file on exit.

`VoxelApp.exe --capture out.bmp [--capture-seconds s] [--pos x y z] [--yaw d] [--pitch d] [--time hours] [--fly-to x y z --fly-frames n [--fly-after-settle] [--capture-at-fly-end]] [--lod-debug] [--no-fxaa] [--lod-threshold px] [--lod-hysteresis l] [--cascades n]` renders until streaming settles (or for `s` seconds; `--fly-after-settle` starts the flight only once the start position has loaded, `--capture-at-fly-end` saves while streaming is still busy), saves a screenshot and exits (also reports chunk counts, time to 50 % / 90 % loaded, pool use, idle kernel time and frame-time breakdown).

`VoxelApp.exe --monte-carlo N [--mc-seed S] [--mc-radius metres] [--mc-dwell frames] [--mc-stutter-ms X] [--profile out.csv]` teleports to N random poses (uniform disc, default radius 30 km, most of them just above the ground and a quarter of them 200 m–2 km up, random yaw and pitch) and stays `--mc-dwell` frames at each (default 48). Every frame records update, eviction, scan, queue rebuild, integrate, upload, submit, present and the GPU kernel. A frame whose wall time exceeds `--mc-stutter-ms` (default 16.7) is a stutter; the slowest frames are printed with the stage that dominated. `--profile` writes the table once at the end.

### Agent control
Coding agents should drive the app through files and JSON, not by clicking the window. `--hidden` keeps a GL context without showing the window.

`VoxelApp.exe --observe agent-out [--pos x y z] [--yaw d] [--pitch d] [--settle-frames n] [--hidden]` waits until streaming settles, then writes an observation bundle and exits: `0001_shaded.png`, `0001_overlay.png` (HUD burned in), `0001_contact.png` (shaded | LOD | normals | steps), the debug-view PNGs, `0001_state.json` and `0001_profile.json`.

`VoxelApp.exe --agent [--observe-dir agent-out] [--hidden]` keeps the process alive. Send one JSON object per line on stdin; each command replies with one JSON line on stdout. Camera units are world units (`WORLD_SCALE` = 10 per metre); yaw/pitch are degrees.

```
{"id":1,"op":"hello"}
{"id":2,"op":"set_pose","x":0,"y":120,"z":0,"yaw":45,"pitch":-10}
{"id":3,"op":"look_at","x":100,"y":40,"z":200}
{"id":4,"op":"move","forward":20,"right":0,"up":0}
{"id":5,"op":"settle"}
{"id":6,"op":"observe"}
{"id":7,"op":"observe","views":"all"}
{"id":8,"op":"state"}
{"id":9,"op":"set","debug_view":4,"fxaa":true,"bloom":true}
{"id":10,"op":"profile_dump"}
{"id":11,"op":"quit"}
```

A typical agent loop is: start `--agent`, `set_pose`, `settle`, `observe`, open `contact.png` and `state.json`, then `profile_dump` if frames hitch. `wait` takes `"frames": n`. `profile_dump` accepts `"timeline": true` to also write a Chrome trace.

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
