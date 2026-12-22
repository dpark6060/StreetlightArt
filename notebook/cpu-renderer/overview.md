---
type: Component Overview
title: CPU renderer
description: The numpy/Pillow pass pipeline behind render (without --gpu), preview and devmode; the reference the GPU renderer is checked against.
tags: [rendering, cpu]
timestamp: 2026-10-21T00:00:00Z
---

## What it is

`render` without `--gpu` runs a list of passes over a `PillowBackend`: an sRGB
substrate for opaque surfaces plus a float32 linear light buffer
(`PillowBackend._light`). Light passes add into the linear buffer through
`add_linear`; only the compositor tone-maps. Passes are
`Callable[[Scene, Camera, RenderBackend], Any]`, listed in
`rendering/render_pipeline.py`.

## Export passes

| Pass | File | Does |
| --- | --- | --- |
| ground | `ground_pass.py` | sky/ground fill, tiled zone colors (`scene/ground_tiles.py` cache) |
| roads | `road_pass.py` | perspective-projected road lines, frustum-culled |
| buildings | `building_pass.py` | extruded walls and roofs into sRGB (painter sort, backface cull, moon-azimuth shading); lit windows into the linear buffer |
| illumination | `illumination_pass.py` | top-down light-pool map over the visible ground, raycast-sampled per pixel, soft knee |
| lights | `light_pass.py` | cores and glow sprites |
| atmosphere | `atmosphere_pass.py` | horizon glow and the airlight veil |
| compositor | `compositor.py` | stars, vignette, exposure, ACES, sRGB encode |

`--no-lights` drops illumination and lights. The ground-ray G-buffer
(`raycast.build_ground_gbuffer`) is computed once per frame and shared.

The interactive `preview` uses `PygameBackend` and a different path: a flat
top-down road map warped through the camera per pixel (`warp_preview.py`).

## Related

- [Decisions](decisions.md), [future work](future-work.md), [log](log.md)
- [Lighting model](../lighting-model/overview.md), [GPU renderer](../gpu-renderer/overview.md)
- User docs: `docs/commands/render.md`
