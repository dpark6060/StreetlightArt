---
type: Decision Record
title: GPU renderer decisions
description: Choices made in the wgpu city renderer, why, and the ones still open.
tags: [gpu, rendering, decisions]
timestamp: 2026-10-21T00:00:00Z
---

## Terrain: one painted ground surface (2026-11-29, uncommitted)

The user asked for hills, with streets and buildings on the ground, and chose
"paint the roads onto the terrain in the shader" over cutting road outlines into
the mesh (heavy CDT surgery, fragile at intersections, rebuild on every width
change) and over draping road strips with a lift or depth bias (flicker at range
with our standard depth buffer: about 0.5 m resolution at 30 km).

- **One surface.** The terrain is the only ground geometry. Each pixel takes its
  zone color from a top-down map and paints every road segment its cell lists,
  in scene order, with one-pixel anti-aliased edges and the old half-pixel
  minimum width. Nothing is coplanar, so nothing can flicker.
- **Zones as a texture, roads as vectors.** Zones are coarse and dark, so a
  texture (5.6 m texels for San Bernardino) is fine; roads are thin and need
  to stay crisp at 8K, so they are segments. Rejected: zones as vector
  triangles in the cell grid (long CDT slivers land in many cells).
- **Heights in meters above sea level**, the camera's scale (user's call over a
  datum at the scene center). Saved cameras now sit closer to the ground; San
  Bernardino's is 4 m under the mountainside.
- **Grid over camera ± far, 2048 points a side** (about 59 m). One grid for
  drawing and for placing: `Terrain.get_heights` interpolates on the GPU's own
  triangles, so buildings and lights sit on the drawn surface.
- **The Scene stays flat.** Placement is unchanged (heights above ground); the
  GPU adds the ground (`ground_z`, building bases), so terrain isn't in the
  scene cache key and toggling it is a geometry rebuild, not a re-place.
- **Ground is flagged in albedo alpha** for the pool decals, instead of the old
  `|z| < 0.3 m` test, which failed with depth precision far away and lit the
  bottom 0.3 m of walls.
- **Decals are boxes** (front faces only, so each pixel is lit once) reaching
  `1 m + reach * steepest slope` above and below the ground at the light.
- **Terrain off still draws through the terrain path** (a 2x2 flat grid), so
  there is one way to draw ground and roads.
- **CPU renderer stays flat**; `render` without `--gpu` refuses terrain.

Source: user request 2026-11-29; terrain estimate and option discussion in the
same session.

## Open: sub-pixel light cores (pin prick vs. resolution-independent)

Status: open, no code change yet. Raised 2026-10-21.

### What happens now

`light_table.evaluate` sizes each lamp core as
`core_px = max(1.0, size / distance * focal * effective)` and draws it at the
lamp's full effective brightness (`sprites.wgsl`, `fs_sprite`). Most lamps in the
city view are far enough away that their true core is well under a pixel, so
nearly every core is the 1 px floor. The glow has the same kind of floors:
`sigma >= 0.5 px` and `knee >= 1 px` in `fs_sprite`, and glows under
`MIN_GLOW_RADIUS_PX` are dropped.

A 1 px floor is a fixed share of the *screen*, not of the scene. At lower
resolution each pixel covers more of the frame, so every distant lamp adds more
total light to the picture. Studio's live window (about 3200 px wide on a
Retina screen) has pixels 2.4x wider than an 8K export, about 5.8x more area per
core.

Measured 2026-10-21, same camera and `looks/night_v2.toml`, each render box-
downsampled to 1600x900 (ground region):

| Render | Ground mean | p90 | p99 |
| --- | --- | --- | --- |
| 3200x1800 (live size) | 0.057 | 0.124 | 0.428 |
| 7680x4320 (export) | 0.044 | 0.076 | 0.250 |

Window quality (Low point test vs High area integration) made no difference
(0.0574 vs 0.0576). The gap is all light sprites.

### Why the floor exists

The intent is that a distant lamp still reads as a single sharp, bright pin
prick, not a dim smudge. That matches how a far streetlight looks to the eye or
a camera at these scales: it gets a little dimmer with distance, but it stays a
point at near-full brightness. A physically energy-conserving core would shrink
its brightness with its area and make the far city fade into a dim haze.

### The trade-off

- Keep the floor (current): far lamps stay crisp pin pricks, but the image's
  overall brightness depends on output resolution. A look tuned at 8K reads
  brighter in Studio, and an 8K export of a look tuned in Studio reads dimmer.
- Energy-conserving core: when the core is clamped to 1 px, scale its brightness
  by `(true_px)^2`. Total light is then the same at any resolution, but far
  lamps turn into dim points, which is the look the floor was there to avoid.

### Options to consider later

1. A partial compensation: scale clamped cores by `(true_px)^k` with `0 < k < 2`,
   or clamp to a minimum brightness, so far lamps stay visible points but
   resolution matters less.
2. Make the floor in *reference* pixels, not output pixels: size the core as if
   rendering at a fixed reference width (for example 7680) and scale brightness
   by `(output_width / reference_width)^2` only below that. Studio would then
   preview what the 8K export will show.
3. Leave it as is and treat the 8K export as the source of truth. Tune in
   Studio with exposure pulled down about 0.4 stops, or add a "preview at
   export brightness" toggle.

Option 2 is the one that matches the stated goal (pin prick at print size,
Studio shows the print) most directly.

### Related

- Look tuning that exposed this: [config decisions](../config/decisions.md)
- Code: `src/streets_at_night/gpu/light_table.py` (`evaluate`),
  `src/streets_at_night/gpu/shaders/sprites.wgsl` (`fs_sprite`)
- The CPU light pass has the same 1 px core floor (`rendering/light_pass.py`).

## Procedural windows in the shader (2026-10-18)

Windows are hashed per building, wall, row and column in the wall fragment
shader instead of being generated as instances in Python. Python generation of
the ~10.6M lit windows took about 200 s. Cost: GPU windows are not
pixel-identical to the CPU's, only statistically alike. Source: plan-06 §1, §3.

## Pools as deferred, depth-tested ground decals (2026-10-18)

Ground pools are drawn as decals on the depth buffer instead of the CPU's
2 m/px top-down illumination map. Pools no longer paint over walls, and they are
sharp at any zoom. Roads became world-width ribbons instead of pixel-width
lines. Source: plan-06 §3.

## Ground zones triangulated once (2026-10-18)

Zone polygons are triangulated with `shapely.constrained_delaunay_triangles` at
upload, which removes the need for the CPU ground tile cache. Source: plan-06 §3.

## LightTable instead of re-placement on every edit (2026-10-18)

Re-placing all lights takes about 3 s, too slow for a slider drag. The table
stores each light's random draws and re-evaluates attributes from config in
numpy (about 40 ms). Only spacing, weights, palettes and density edits re-place.
It lives in `gpu/`, not `placement/` as plan-06 §4 proposed. Source: plan-06 §1,
§4; `light_table.py` docstring.

## CPU renderer kept as reference (2026-10-18)

The CPU pass pipeline stays as the reference and fallback, and parity tests
compare against it. Source: plan-06 §2.

## Stack (2026-10-18)

wgpu 0.32, rendercanvas 2.7.2 (glfw), imgui-bundle 1.92 (capped below 1.92.900,
which broke the wgpu imgui backend), Metal on an M4 Pro. Chosen after a spike.
Source: plan-05 header, `pyproject.toml`.

## Glow culling by glow square, not center (2026-10-18, uncommitted)

A light now draws when its glow square overlaps the frame, not only when its
center is on screen. Lights near the frame edge were popping in and out. Same
change in the CPU `light_pass`.
