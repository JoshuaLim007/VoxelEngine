# Performance pass

## Objective
Reduce frame time toward 3 ms while keeping the current image quality.

## What changed
- `VoxelRT/Renderer.cu` includes `VolumeRaytracer.cu`, and `VoxelRT.vcxproj` excludes the separate compile, so the cascade tracer can be inlined into `screenDispatchCascades`.
- The outer DDA loop builds the tiled Morton index from hoisted tile counts.
- Super-chunk face distance uses the physical cell's low 3 bits instead of decoding the Morton code.

## Measurements
Baseline at the start of this pass: close 3.58 ms, far 4.82 ms, near 4.98 ms, flight 5.92 ms.
After the change: close 2.75 ms, far 4.26-4.45 ms, near 4.02 ms, flight 5.23-5.56 ms.
Close-up capture is bit-identical to the baseline. Far and near differ by at most 3.

## Remaining
Far, near, and flight are still above 3 ms. The far trace kernel is issue-bound at about 2.8 ms, and post-processing is about 1.1 ms, mostly the ten Gaussian blur passes. Cascade DMA mirrors still keep two full pinned copies of each grid.
