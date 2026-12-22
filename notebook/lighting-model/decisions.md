---
type: Decision Record
title: Lighting model decisions
description: Why light is modeled the way it is - linear HDR, one extinction coefficient, Kelvin, physical pools, the knee.
tags: [lighting, physics, decisions]
timestamp: 2026-10-21T00:00:00Z
---

## Linear HDR with one tone map at the end (2026-06-14)

The 8-bit pipeline added light in gamma space and clipped at 255, which gave
muddy overlaps and flat white highlights. Light is now float32 linear radiance,
added unclamped, with exposure and ACES applied once in the compositor. This was
the biggest realism lever in the physics review. Rejected: raising per-fixture
brightness as the "make it brighter" knob; exposure does that now. Source:
`investigation/physics-lighting-review.md`.

## One extinction coefficient for dimming and airlight (2026-06-15)

`falloff_distance` both dims lights with distance and drives the airlight veil,
replacing a per-light haze color shift and the separate `max_distance`. Lights
keep their own color and just fade. Source: physics review item 2.

## Kelvin for streetlights (2026-06-15)

Streetlights are authored as color temperature plus saturation, with weighted
pools for the sodium/LED mix and one city-wide Kelvin shift. Non-thermal lights
(cars, signs) stay hex. Source: physics review item 5.

## Physical pools for poles (2026-06-15, refined 2026-10-18)

Pool radius comes from pole height and beam angle instead of an authored
radius. On 2026-10-18 a bulb zone and reflector fade were added, and the peak
scaled by `(13.5 / h)^2` so pole height doesn't change total light. The
2026-07-10 pool-size blowout (collector beam 179 deg, about 900 m radius, from a
slider widened past its cap) led to the researched per-class values in
plan-03. Advice from that research: raise the global
`illumination_brightness` instead of per-fixture intensity, to keep relative
pool sizes. Source: plan-03, `ff2d267`.

## Typed illumination models (2026-07-07)

`LightSource.illumination` is `ConeIllumination | BeamIllumination | None`
instead of four overlapping fields with an implicit "physical if beam set and
z > 0" rule. Source: `481e508`.

## Headlight beam as a separate light (2026-10-18)

Each car gets one directional ground cone carried by a third, illumination-only
`LightSource`. It can't hang off either point light because `resolve_facing`
swaps point lights to taillight values, and the pool must be world-space, not
camera-dependent. Source: plan-01.

## Soft knee for stacked pools (2026-07-10)

Overlapping pools compress above `knee_start` toward `knee_max` with a C1
rational curve, pools only. A hard clamp was rejected because stacked lights
must still read brighter than single ones. Source: window-haze-illum-knee spec.

## Houses lit by windows, not point lights (2026-07-09)

The house point lights and their yard pools were deleted; houses get lit
windows. Yards go dark by choice. Source: house-windows spec, `9f15a2f`.

## Window styles from a window table (2026-11-29, uncommitted)

One global window grid with independent per-window color made every building
look stamped from the same mold and gave offices no floor structure. The SF
reference photos show window size and shape varying building to building,
office floors lit in runs of one color temperature, and homes with smaller,
sparser, warmer windows.

- Styles are config tables (`[windows.styles.<name>]`) chosen by base class and
  `min_height_m`, so styles and height sub-styles are added without code.
  Rejected: a building class hierarchy with per-subclass post-processing hooks.
  The GPU decides windows per pixel in WGSL, where Python hooks can't run;
  a fixed pipeline whose steps a style can switch off covers the same ground.
- Everything per building and per floor is evaluated once in numpy into a
  `WindowTable` (about 50 ms for 142k buildings) that both renderers read.
  Rejected: fixed run lengths computed in the shader (regular chunks) and
  irregular runs found by looping floors per pixel (up to ~60 iterations).
- Grouped floors: runs of irregular length share a Kelvin;
  `p = lit * (1 - c) + c * [run on]` keeps the expected lit share at `lit` for
  any correlation `c`. Ungrouped (residential) windows each pick a color from
  the building's slice; no unit clustering, one window at a time.
- CPU switched from `random.Random` to a numpy port of the WGSL PCG hash, so the
  CPU and GPU light the same windows (verified exactly on the GPU; colors within
  the CPU's 8-bit sRGB rounding).
- `[windows]` moved out of `[buildings]` so window look edits stop
  invalidating the scene cache.

Source: `investigation/plan-07-window-styles.md`, `reference_photos/PHOTOS.md`.

## Window glow fades with on-screen window size (2026-11-29, uncommitted)

`glow_m` is meters on the wall, so it scaled with the window and never went
away: from 140 m a 0.8 m glow blurred 1 m windows into ~12 px blobs, and on
near-black walls they looked like they were floating. Glow stands in for bloom
around windows too small to resolve, so it now fades out linearly as a
window's on-screen height grows across `glow_fade_px` (4-12 px). Height, not
width, because width foreshortens on walls turned away from the camera, which
were the worst offenders. The glow radius is scaled, then dropped under 2 px as
before. The low-quality print view renders pixel-identical. Rejected for now:
lighting walls with nearby pools (the other half of the floating look; still in
GPU future work).
