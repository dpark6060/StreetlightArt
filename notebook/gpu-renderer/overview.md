---
type: Component Overview
title: GPU renderer
description: The wgpu (Metal) city renderer behind studio and render --gpu, plus the LightTable that re-evaluates every light from config.
tags: [gpu, rendering, wgpu]
timestamp: 2026-10-21T00:00:00Z
---

## What it is

A real-time port of the CPU export pipeline to wgpu on Metal. It renders the
whole placed city (ground, roads, buildings with procedural windows, ground
light pools, light sprites, atmosphere, grade) in one frame. It powers the
[Studio](../studio-and-tune/overview.md) live view and `render --gpu`
(an 8K Rochester frame in about 11 s including scene load). The CPU passes stay
as the reference and fallback ([CPU renderer](../cpu-renderer/overview.md)).

## How it works

| Piece | File | Role |
| --- | --- | --- |
| Static geometry | `gpu/city_buffers.py` | Scene + `Terrain` to GPU arrays once: zone triangles for the zone color map, road segments and their cell grid, walls with per-wall records and roofs standing on the ground |
| Light table | `gpu/light_table.py` | Every placed light as arrays plus its stored random draws; `evaluate()` turns the current config into pool decals and sprites in numpy (about 40 ms for 260k lights) |
| Window table | `gpu/window_buffers.py` | Packs the `WindowTable` (`rendering/window_table.py`) into per-building and per-floor storage buffers |
| Frame uniforms | `gpu/city_frame.py` | Camera, atmosphere, knee, glow, grade, window globals (extinction, max distance, glow); star positions identical to the CPU |
| Renderer | `gpu/city_renderer.py` | Surfaces (with procedural windows), deferred pool decals, sprites, window blur, composite |
| Glue | `gpu/city_view.py` | Scene + LightTable + WindowTable + renderer; window draw and offscreen `render_image`; `refresh_windows()` re-evaluates the window table (about 50 ms for 142k buildings) |
| Shaders | `gpu/shaders/city_*.wgsl`, `pool_falloff.wgsl` | Ground, buildings, decals, post; pool falloff shared with `tune` |

Frame order: opaque surfaces into an HDR target with depth (the terrain first,
then roofs and walls), pools as deferred ground decals, light sprites (center
depth-tested, glow drawn over everything), window glow blur, then the composite
pass: soft knee on pools, airlight, horizon glow, vignette, exposure, ACES or
clip, sRGB encode.

The ground is one terrain surface (`city_terrain.wgsl`): a height grid
(`models/terrain.Terrain`, flat 2x2 when `[terrain]` is off) drawn as triangle
strips and painted per pixel from a top-down zone color map plus the road
segments listed in the pixel's cell, so roads are never separate geometry.
Albedo alpha 1 marks ground; pool decals are boxes around each pool that light
only ground pixels. Buildings stand on the lowest ground under their footprint,
and the light table adds the ground height under each light. Terrain heights
come from `scene_loader.load_terrain` ([data](../data/overview.md)).

Windows are generated in the wall fragment shader. Everything shared by a
building or a floor (style, picked window size and pitch, color slice, each
floor's Kelvin and lit probability) comes from the window table buffers; the
shader lays out columns per wall and makes the per-window draws from a PCG hash
of building seed, wall, row and column. Generating the ~10.6M lit windows in
Python took about 200 s, which is why the per-window part stays on the GPU. The
CPU pass uses the same table and a numpy port of the same hash, so both
renderers light the same windows with the same colors
(`tests/test_window_buffers.py`).

The light math (pool falloff, glow core and wings, knee, tone map) is a
line-for-line WGSL port of the CPU functions. `tests/test_gpu_parity.py` renders
on the GPU and compares against numpy (skipped without a wgpu adapter).

## Related

- [Decisions](decisions.md), [future work](future-work.md), [log](log.md)
- [Lighting model](../lighting-model/overview.md) for the pool and glow math
- Plans: `investigation/plan-05-gpu-tuning-scene.md`, `investigation/plan-06-gpu-studio.md`
