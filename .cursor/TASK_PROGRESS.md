# Sunset colour, night ambient, and half-float frame buffer

## Objective
Make the sunset sun and its bloom more orange, darken night ambient light, and store the intermediate frame as 16-bit floats, converting to 8-bit only at present/readback.

## Changes
- `BGRA16u` channels are IEEE 754 binary16. Trace, bloom, tonemap, and FXAA keep that format. `PresentToSurface` and `ConvertToRgba8` still write RGBA8 at the end.
- Sunset sun disk and sun-facing sky are pushed toward orange, and the disk is dimmed so AgX does not wash it fully white. Night ambient, moon light, and the old low-sun fill are reduced.

## Verification
Release x64 build succeeded. Sunset, night, and noon sky captures were inspected. Night terrain is dark and still readable. The sunset bloom is orange; the hottest sun pixel remains pale because AgX desaturates bright highlights. The final image is still 8-bit, so shallow sky gradients can still step.

# Day/night, scale, physics, and player controller

## Objective
Add a day/night cycle, lock world scale at 1 voxel = 10 cm, and add a raycast physics library plus a component-based player controller that walks the landscape.

## Scale
World units are voxels. `VOXEL_SIZE_METRES = 0.1`, `VOXELS_PER_METRE = 10`. Fog and camera height now convert with metres-per-voxel instead of multiplying by `WORLD_SCALE`.

## Day/night
`DayNightCycle` drives sun and moon direction, light colour, ambient, sky, and stars. Default start is 10:00. A full day lasts 360 seconds. `P` pauses, `[` / `]` change speed. `--time` and `--day-length` set the clock. Capture and observe freeze the clock.

## Physics and player
`Physics::Raycast` walks the generated LOD-0 voxels with a DDA. `PlayerController` uses that raycast for ground, steps, and walls. Interactive play starts in walk mode. `Tab` toggles free-fly. Capture, agent, observe, and monte-carlo keep the scripted camera.

## Fog and walking follow-up
Fog density is 1.6e-3 per metre so distant haze returned after the metre conversion. Scattering follows sun colour by day, warm light at sunset, and a cool moon/ambient haze at night. The walker averages nearby ground heights, eases vertical motion, steps at 60 Hz, walks at 5.4 m/s and sprints at 9.2 m/s.

## Verification
Release x64 build succeeded. Startup self-tests passed: scale, SolidAt vs a generated chunk, downward raycast, and a 1.5 s walk that stayed on the ground. Noon, sunset, and night captures were inspected. Sunset and night keep the ground readable; noon lighting is unchanged. Interactive walking was checked by the startup walk test, not by a live play session.
