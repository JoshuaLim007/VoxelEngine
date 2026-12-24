# Landscape performance pass

## Benchmark
Camera at (0, 2800, 0), pitch -12. Also sky pitch 45, far pitch -2, near pitch -35, close view, and flight to (800, 2120, 0).

## Start of this follow-up
- Landscape: average 4.05 ms, kernel 2.45 ms
- Far: average 4.04 ms, kernel 2.48 ms, p99 6.50 ms
- Sky pitch 45: average 3.45 ms, kernel 1.81 ms
- Near: average 4.13 ms, kernel 2.29 ms
- Flight: average 4.90 ms, kernel 2.77 ms, update 0.74 ms, flush 1.17 ms

## Current
- Landscape: average 3.89 ms, p50 4.31 ms, kernel 2.56 ms
- Far: average 4.31 ms, p50 4.13 ms, p99 10.29 ms, kernel 2.65 ms
- Sky pitch 45: average 3.24 ms, kernel 1.75 ms
- Near: average 4.11 ms, kernel 2.41 ms
- Close: average 3.05 ms, kernel 1.40 ms
- Flight: average 4.64 ms, kernel 2.79 ms, update 0.75 ms, flush 1.01 ms

Landscape and far captures differ from the pre-change images by at most 6 and 3.

## Change
The 24-sample fog integral still evaluates every midpoint. While the ray stays above sea level, midpoint density is advanced by a constant exponential step instead of a fresh `expf` per sample. Rays that cross sea level keep the clamped exponential.

## Frame split
On the landscape view, present CPU time is about 0.09 ms. GL swap averages about 2.5 ms and overlaps the GPU frame. Trace plus post is the GPU work behind that wait. Post is about 0.85 ms.

## Far long traces
Pitch -2, settled: about 22.5 steps per primary ray, 10.6 outer steps, 12.2 inner steps, 20.3 column skips. Trace-only kernel is about 1.80 ms of a 2.22 ms shaded kernel. The step heatmap shows the expensive pixels in the horizon band, where rays skim the terrain.

A 4x4 super-chunk max-height skip did not cool that horizon band. Per-cell column tops did: primary steps fell from 22.5 to 17.2 and outer steps from 10.6 to 6.2. The one-cell hop loop cost more than the walk it replaced, the far kernel slowed to about 2.7-2.9 ms, and a few terrain pixels changed by up to 17. That path was removed.

## Shadow cutoff and memory
The 960-unit (96 m) shadow-distance cutoff was removed. Shadow rays run at every hit distance again.
The per-cell distance-field load is skipped when the super-chunk bound already reaches the 48-cell cap.

After restoring shadows: far average 4.31 ms, kernel 2.65 ms, shadow rays 0.0103 per primary ray. Landscape average 3.89 ms, kernel 2.56 ms, shadow rays 0.0114 per primary ray. Close capture is identical to the earlier close image.
Far trace DRAM bytes about 441 MB versus 473 MB before, global loads 414 MB versus 435 MB. L2 sector hit rate stays high. Local spill loads remain about 667 MB.

## Not reached
Landscape, far, near, sky pitch 45, and flight are still above 3 ms. Far p99 is still above 6 ms. Flight also pays about 1.8 ms of streaming update and upload while the camera moves.
