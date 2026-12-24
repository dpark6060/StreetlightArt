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
lighting walls with nearby pools (the other half of the floating look; done
since, see the next section).

## Buildings catch light from pools (2026-12-22, uncommitted)

Buildings beside lit streets were black holes. Walls and roofs now catch a share
of the pools around them, `[buildings] reflectance`, in both renderers.

- **The bridge walls' model**, minus the spill from a road on top. An
  approximation, not bounced light, and nothing casts a shadow.
- **Walls gain with distance over pole height.** The pool holds the shallow angle
  at which light meets the ground. The physical ratio of wall to ground light is
  `distance / pole height * cosine`. Without it most walls were barely lighter
  even at reflectance 1. The ratio is held at 1 within one pole height, so walls
  beside a pole keep their light.
- **`POLE_WALL_GAIN` = 2 is a look setting** on top of that ratio, not physics.
  Headlights get neither: their pool has no height.
- **A roof reads the pool where the lamp's ray through it lands.** So the beam
  narrows toward the lamp, and the light fades out as a roof nears lamp height
  instead of switching off. A roof lower than the ground at the pole (terrain)
  reads the pool straight down; following the ray there would push the pool past
  its decal box and cut it off in a line.
- **Deck lights follow the ground's rule on roofs**: a roof far below a raised
  road gets none of its light (`surface_match`). Walls already faded out there.
- **Signs, storefronts and taillights are left out.** The scope was streetlights,
  parking lights and headlights. Signs and storefronts sit on the walls they
  would light.
- **Default 0.4** (user's choice). It changes existing looks that don't
  set the key.
- **It is a light value**, so it is left out of the scene cache key.
- **0 means the old image exactly**, in both renderers.

## Wide windows through a least share of the pitch (2026-12-22, uncommitted)

Width and pitch were picked independently, so even wide `width_m` settings left
most buildings with punched windows. `pitch_fill` is a range each building picks
from: `width = min(max(width_m pick, pitch_fill pick * pitch), pitch)`. 0 is off
and leaves the old width untouched, bit for bit; 1 makes windows touch.

- When both are set the wider one wins. A floor under the width needs no mode
  switch, and dragging the slider up from 0 does nothing until the share passes
  `width_m`, then widens the windows from there. Rejected:
  the share replacing `width_m` whenever it is above 0 (windows would jump to
  slivers at 0.01), and a unit switch on `width_m` (one field with two meanings).
- It has its own hash salt, so turning it on changes no other pick and no
  window's lit state, color or brightness.
- The WGSL is unchanged: it already reads the finished width from the table.
- The CPU pass draws a building's windows by exact pixel coverage of the
  projected quad (`_accumulate_band_window`) where `pitch_fill` made them wider
  than `width_m` (`WindowTable.is_widened`), at every size and distance. Its
  normal window fill rounds the window's bounding box outward, which overlaps
  touching windows and brightens oblique walls, and past 2 km it draws points,
  which turns a band into dots. Other buildings keep the old fill so existing
  renders don't change.
- Because the old fill overdraws, the CPU's window light steps down where a
  building's share passes its `width_m` and the fill switches. For 1.4 m windows
  widened to 1.44 m (3840x2160): to 77% head-on at 400 m, 57% at 45 degrees to
  the side and 30 degrees up at 400 m, 31% at 1,900 m. The lower value is the
  right one. The width itself has no step, and neither does the GPU.
- Windows that touch because `width_m` alone reaches the pitch still get the old
  CPU fill, joints and all. Keep `width_m` small for bands.

Settings that come closest to the Financial District photo, tried on downtown
Rochester's towers:

```toml
[windows.styles.commercial_highrise]
pitch_m = [1.5, 6.0]
width_m = [1.0, 1.0]
pitch_fill = [0.85, 1.0]
height_m = [1.8, 2.4]
side_margin_m = [0.3, 1.0]
lit_fraction = 0.55
floor_lit_correlation = 0.65
floor_run_floors = [1.0, 4.0]
color_temp_k = [2900.0, 5000.0]
window_color_jitter_k = 250.0
```

What the photo has and this doesn't: blinds and rooms visible inside a pane,
heavy piers every few windows, and lit walls that show the frame.

## Pools stretched along the road (2026-12-23, uncommitted)

In the Detroit plane photos street light runs along the road and falls off near
the curb. The round pool is squeezed across the road and stretched along it by
one number, `road_stretch`, which keeps the peak and the total light. Rejected:
cutting the pool off at the curb, since the photos show faint spill on lawns.

The center moves from the pole to the road for every streetlight, also at
`road_stretch` 1, so looks that don't set the new keys change slightly. A squeezed
pool centered on the curb would have lit half the road and half the lawn.
