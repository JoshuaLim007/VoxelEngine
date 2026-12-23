# Performance pass

## Objective
Reduce frame time toward 3 ms while keeping the current image quality.

## Latest change
Bloom composite now applies the same AgX tone map that used to be a separate full-frame pass. The tone-map kernel is skipped while standard bloom and tone mapping are both enabled.

## Measurements
Fusion-only run: close 2.75 ms, far 4.33 ms, near 4.04 ms, flight 5.00 ms.
Close-up capture is bit-identical to the previous image. Far capture differs by at most 4.

## Remaining
Far, near, and flight are still above 3 ms. Bloom still writes a scratch buffer for every separable blur. Present still converts the BGRA16 frame into the OpenGL RGBA8 texture. Streaming still snapshots dirty grids into pinned DMA buffers before the upload.
