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
| Bridge heights | `scene/bridge_decks.py` | `build_bridge_decks`: a height profile for every road that leaves the ground (0.3 to 0.4 s per city) |
| Deck geometry | `gpu/deck_buffers.py` | Those profiles to deck triangles, plus the parts of the roads still painted on the ground |
| Light table | `gpu/light_table.py` | Every placed light as arrays plus its stored random draws; `evaluate()` turns the current config into pool decals and sprites in numpy, in parallel runs of 40,000 (16 ms for 311k lights) |
| Window table | `gpu/window_buffers.py` | Packs the `WindowTable` (`rendering/window_table.py`) into per-building and per-floor storage buffers |
| Window glow | `gpu/window_glow.py`, `city_window_glow.wgsl` | Light windows cast on their wall, one packed color per window cell, worked out once per window setup ([decisions](decisions.md)) |
| Frame uniforms | `gpu/city_frame.py` | Camera, atmosphere, knee, glow, grade, window globals (extinction, max distance, glow); star positions identical to the CPU |
| Shimmer | `gpu/haze_buffers.py`, `city_haze.wgsl` | `[heat_haze]` noise tiles and uniforms; shifts each light sprite while `CityView.draw` gets a `shimmer_time` |
| Composite | `city_composite.wgsl`, `city_plain.wgsl` | The last step, written once; a look plugs in before the sum and after the tone map ([decisions](decisions.md)) |
| Night sky | `gpu/night_sky.py`, `city_night_moon.wgsl`, `city_moon_face.wgsl`, `city_sky_stars.wgsl` | The normal look's moon (`[moon]`) and its stars fixed in the sky (`[stars] real_sky`) ([decisions](decisions.md)); neither runs in a vibe |
| Relief | `config/relief_schema.py`, `city_composite.wgsl` | Building outlines and side shading, in every look |
| Uniform blocks | `gpu/uniform_block.py` | Pack and read a shader's uniform struct by member name |
| Vibes | `gpu/vibe_uniforms.py`, `city_neon.wgsl` | The composite's other look: brightness and warmth pick a neon color, plus sky, sun or moon, and haze, all from `[vibes.<name>]`; runs while `vibe` is given |
| Weather | `gpu/weather_renderer.py`, `gpu/weather_frame.py`, `gpu/precipitation.py`, `gpu/clouds.py`, `gpu/bolts.py`, `gpu/sky_glow.py`, `city_weather.wgsl` and others | Rain, snow, clouds and lightning from `[weather]`, under or over the look ([decisions](decisions.md)); nothing of it runs while all are off |
| Water | `gpu/water_renderer.py`, `gpu/water_mirrors.py` (full, fast or flipped buildings), `gpu/water_passes.py`, `gpu/water_frame.py`, `gpu/water_waves.py`, `gpu/water_lamps.py`, `city_water.wgsl` and others | Ripples and reflections from `[water]` ([decisions](decisions.md)); nothing of it runs while it is off |
| Building meshes | `gpu/mesh_buffers.py` | Real building shapes: upright triangles in one plane become one wall for the window shader, the rest are roof |
| Moving cars | `gpu/car_buffers.py`, `gpu/car_renderer.py`, `city_cars.wgsl` | Compute pass that places every car, keeps those in view, and writes them as sprites and pools; runs while `CityView.draw` gets a `car_travel` |
| Lights on the GPU | `gpu/fixed_lights.py`, `gpu/indirect_lights.py`, `city_fixed_lights.wgsl`, `city_light_records.wgsl` | Compute pass that does the camera's part of `evaluate()` for all lights but cars'; runs while `CityView.draw` gets `lights_on_gpu` ([decisions](decisions.md)) |
| Renderer | `gpu/city_renderer.py` | Surfaces (with procedural windows), deferred pool decals, sprites, window blur, composite |
| Glue | `gpu/city_view.py` | Scene + LightTable + WindowTable + renderer; window draw and offscreen `render_image`; `refresh_windows()` re-evaluates the window table (about 50 ms for 142k buildings) |
| Shaders | `gpu/shaders/city_*.wgsl`, `pool_falloff.wgsl` | Ground, decks, buildings, decals, post; pool falloff shared with `tune` |

Frame order: opaque surfaces into an HDR target with depth (the terrain first,
then decks, roofs and walls), pools as deferred decals on ground, decks and
buildings, light sprites (center depth-tested, glow drawn over everything), window glow blur, then the composite
pass: soft knee on pools, airlight, horizon glow, vignette, exposure, ACES or
clip, sRGB encode.

Depth is reversed: 1 at the near plane, 0 at the far plane, cleared to 0,
nearer wins with `greater` (`city_frame.get_reversed_view_projection`). `tune`
keeps standard depth; the shared `sprites.wgsl` compares through `is_behind`,
defined in each renderer's common WGSL file. See [decisions](decisions.md).

The ground is one terrain surface (`city_terrain.wgsl`): a height grid
(`models/terrain.Terrain`, flat 2x2 when `[terrain]` is off) drawn as triangle
strips and painted per pixel from a top-down zone color map plus the road
segments listed in the pixel's cell, so roads on it are never separate geometry.
Albedo alpha 1 marks ground; pool decals are boxes around each pool that light
only ground pixels. A box is as tall as the pool's reach times the steepest slope
within 250 m of the light, and the depth test drops its pixels whose surface lies
outside it; tall boxes are what makes frames slow. Buildings stand on the lowest ground under their footprint,
and the light table adds the ground height under each light. Terrain heights
come from `scene_loader.load_terrain` ([data](../data/overview.md)).

With `[terrain]` on, bridges and the roads climbing to them are decks
(`city_decks.wgsl`): a strip at the profile's height, sides 1 m deep on a bridge
and down into the ground on an approach. A road stops being painted once it is
0.3 m up. Lights and cars on a raised road stand on it (`LightTable.ground_z`,
`lift`). A deck's top writes albedo alpha 1 plus its raised share, 0 at 1.5 m up
to 1 at 3.5 m, and each pool carries its light's own share. A raised light
doesn't reach the ground, and a raised surface takes only light from its own
height. Sides write alpha -1 minus the distance below the top, and catch a small
share of the pools in front of them and on the road above. See
[decisions](decisions.md).

With `[buildings] reflectance` above 0, buildings catch pools too
([model](../lighting-model/overview.md#light-on-buildings)). Roofs write albedo
alpha 3 and walls 8 plus the angle they face, and the decals run through their
own pipeline (`vs_decal_buildings`, `fs_decal_buildings`), with boxes tall enough
for the walls and roofs around a light. At 0 buildings write alpha 0 and the
pipelines without them run.

Windows are generated in the wall fragment shader. Everything shared by a
building or a floor (style, picked window size and pitch, color slice, each
floor's Kelvin and lit probability) comes from the window table buffers; the
shader lays out columns per wall and makes the per-window draws from a PCG hash
of building seed, wall, row and column. Generating the ~10.6M lit windows in
Python took about 200 s, which is why the per-window part stays on the GPU. The
CPU pass uses the same table and a numpy port of the same hash, so both
renderers light the same windows with the same colors
(`tests/test_window_buffers.py`).

Sprite sizes have pixel floors (a 1 px core, no glow under 2 px), so the light
they add depends on the frame's size. `evaluate`, `CityView.draw` and
`pack_city_frame` take an optional `reference_width`: sprites are then sized as
a frame that wide draws them and redrawn for this frame with the same share of
its light, and the horizon glow band keeps its share of the frame height. Only
Studio's "Match export brightness" sets it; `render_image` (Export,
`render --gpu`) never does. See [decisions](decisions.md).

Pools, sprites and stars stay on the GPU (`CityRenderer.set_lights`) and upload
again only when the camera, size, reference width or a light setting changes.

The light math (pool falloff, glow core and wings, knee, tone map) is a
line-for-line WGSL port of the CPU functions. `tests/test_gpu_parity.py` renders
on the GPU and compares against numpy (skipped without a wgpu adapter).

## Related

- [Decisions](decisions.md), [future work](future-work.md), [log](log.md)
- [Lighting model](../lighting-model/overview.md) for the pool and glow math
- Plans: `investigation/plan-05-gpu-tuning-scene.md`, `investigation/plan-06-gpu-studio.md`
