---
type: Component Overview
title: Lighting model
description: How a light is described (color, brightness, core, glow, ground pool) and how light turns into pixels, shared by the CPU and GPU renderers.
tags: [lighting, physics]
timestamp: 2026-10-21T00:00:00Z
---

## What it is

The physics shared by both renderers. Every emitter is a `LightSource`
(`models/light_source.py`) with a position, linear color, brightness, glow
radius, an optional ground-pool model, and a `LightTag` saying which config it
came from (used by the GPU `LightTable`).

## Pipeline

All light is accumulated **unclamped in linear radiance**. Only the final
composite applies exposure (`[grade].exposure`, stops), a tone map (ACES or
clip) and sRGB encoding. Intermediate passes never clamp.

## Pieces

| Piece | Model | Where |
| --- | --- | --- |
| Color | Streetlights authored as `color_temp_k` + `saturation` (blackbody, `utils/colors.kelvin_to_rgb`); a city-wide `color_temp_shift_k`. Cars, signs, storefronts, parking use weighted hex palettes | `models/streetlight.py`, `utils/colors.py` |
| Extinction | `brightness * exp(-d / falloff_distance)`; lamps under `min_brightness_threshold` aren't drawn | `rendering/render_utils.py` |
| Airlight | the same `falloff_distance` drives a depth-based haze veil: `haze_color * haze_alpha * (1 - exp(-d / k))`; sky uses an elevation fade | `rendering/atmosphere_pass.py`, `city_post.wgsl` |
| Core | a disc, at least 1 px, at the lamp's effective brightness | `light_pass.py`, `sprites.wgsl` |
| Glow | gaussian core plus a power-law wing `1 / (1 + (d / knee)^wing_exponent)`, mixed by `glow_tail_strength`, cut at `glow_cutoff_mult` | same |
| Ground pool | typed (`models/illumination.py`): **Beam** (physical) for streetlights and parking, **Cone** (authored radius) for signs, storefronts, taillights, **directional cone** for headlights | `illumination_pass.py`, `pool_falloff.wgsl` |
| Knee | stacked pools compress above `knee_start` toward `knee_max` (C1 rational curve, pools only) | `[lights.illumination]` |

## Physical pools

Radius = `pole_height * tan(beam_angle / 2)`. Inside `bulb_fraction` of the
radius the bulb lights the ground directly (`1 / (1 + (r / h)^2)^1.5`); beyond
it a reflector band fades with `reflector_falloff`. Peak is scaled by
`(13.5 m / h)^2`, so total light doesn't change when pole height does.
Target radius is about 1.2-1.9x pole height (IES type II/III half-max throw);
see `docs/streetlight_tuning.md`.

A streetlight's pool is centered on the road, up to 4 m from the pole, and
`road_stretch` makes it that many times longer along the road and narrower
across it, at equal total light. Poles at intersections stay round. Parking
pools are always round.

## Light on buildings

`[buildings] reflectance` (0 to 1, default 0.4) scales the light walls and roofs
catch from pools. Only beam and headlight pools count.

- **Wall:** the pool's value at the wall's foot, times how directly the wall faces
  the light, faded out over 6 m above the light's ground (`WALL_RISE_M`, plus
  0.15 m per meter of distance). For pole lights also times
  `POLE_WALL_GAIN * max(1, distance / pole height)`.
- **Roof:** only under a light. Each point gets what the ground gets where the
  ray from the lamp through that point lands.

The CPU does this in `rendering/building_light.py`, the GPU in `building_match`
(`city_decals.wgsl`); `tests/test_city_gpu.py` checks that they agree. The knee
applies to the result, as on the ground.

## Windows

Lit windows are emissive rectangles on walls, not `LightSource`s. Each
building gets a window style from `[windows.styles]` by its `zone_class` and
height (four shipped: residential, residential_highrise, commercial,
commercial_highrise). The style is ranges; `rendering/window_table.py` turns
the config into a `WindowTable`: per building its picked floor height, window
size, pitch, margins and a slice of the style's Kelvin range; per floor a Kelvin
and a lit probability. A style's `pitch_fill` makes windows at least that share
of the picked pitch wide (0 = off, 1 = a continuous band). Commercial styles group floors into runs of irregular
length that share a color and can go dark or lit as a block
(`floor_lit_correlation`); residential windows each pick their own color and
light one at a time. Per window: lit if a hash draw is under the floor's
probability, Kelvin = floor Kelvin + jitter, brightness from the style range.
Distance extinction and glow are global (`[windows]`). Reference photos:
`reference_photos/san-francisco_ferry_*.jpg`.

## Related

- [Decisions](decisions.md), [future work](future-work.md), [log](log.md)
- [CPU renderer](../cpu-renderer/overview.md), [GPU renderer](../gpu-renderer/overview.md)
- `investigation/physics-lighting-review.md`, `investigation/plan-03-streetlight-pool-size.md`,
  `investigation/plan-07-window-styles.md`
