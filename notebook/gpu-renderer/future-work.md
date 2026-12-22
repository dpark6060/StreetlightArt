---
type: Future Work
title: GPU renderer future work
description: Known gaps, limitations, and ideas for the GPU city renderer.
tags: [gpu, rendering, todo]
timestamp: 2026-10-21T00:00:00Z
---

## Sub-pixel light cores make brightness depend on resolution

Studio's live view is about 30% brighter than the 8K export. See the open item in
[decisions](decisions.md#open-sub-pixel-light-cores-pin-prick-vs-resolution-independent).

## Gaps against the May CPU look

Found 2026-10-21 while tuning `looks/night_v2.toml` to match
`output/still_high.png` (rendered 2026-05-03 at commit `fff6f6a`). None of these
can be fixed with config alone.

1. **No bloom.** Each light's halo is its own sprite, so 30 parking lights give 30
   halos, not one soft cloud. Needs a screen-space bloom/blur pass on the HDR
   target.
2. **Pool size is capped by pole height.** Physical pools have radius
   `h * tan(beam / 2)`. The May pools had any authored radius and merged into
   continuous bands. See [lighting model](../lighting-model/overview.md).
3. **Windows go sub-pixel.** The May look had one point light per house. Windows
   at distance are smaller than a pixel and area-integrate to a faint shimmer.
   Possible fix: a minimum on-screen window size, or treat far buildings as
   point emitters.
4. **Pools don't light roofs or walls.** Buildings inside lit areas read as dark
   holes. Needs pools applied to roof (and wall) fragments.
5. **ACES vs. sRGB clip.** May wrote straight to sRGB. ACES rolls off and
   hue-shifts bright sodium toward red-orange. `grade.tonemap = "clip"` exists
   but wasn't tried.
6. **Sky haze is tied to ground haze.** Airlight on the sky falls off with view
   elevation, so any warm haze strong enough to veil the far city also tints the
   whole sky. May used a screen-space band from the horizon. Needs separate sky
   and ground haze strengths.

## Terrain follow-ups

- **Bridges and overpass heights** (pinned by the user). Bare-earth elevation
  puts bridges on the ground under them; needs OSM `bridge`/`layer` tags (not in
  the roads gpkg yet) and decks drawn as their own geometry. Tunnels are painted
  on the surface.
- **Low far lights flicker with a small near plane.** With near = 1 m, depth
  can't separate a light 1 m up from the ground behind it at a few km; the
  sprite occlusion test flips. Reversed-Z depth would fix it (and is what a
  lifted-geometry approach would have needed).
- **Orbit pivot ignores terrain.** It stays at the config target's height, so
  panning or zooming in can put the camera inside a hill.
- **Zone map resolution** is about 5.6 m per texel for San Bernardino (8192 cap)
  with no mipmaps; fine for the dark look, soft for brighter zone colors close up.
- **Lake bottoms outside the US**: the tiles carry bathymetry where 3DEP doesn't
  cover water (about 0.5% of Rochester's grid, the far north edge, down to
  -154 m).

## Other limitations

- Car head/tail facing and the ground disc are baked for the config camera, so
  far-orbited views in Studio can look off.
- Camera moves re-run the light evaluation (about 40 ms), about 20 fps while
  dragging.
- Lights only illuminate the ground; walls, cars and people in `tune` are unlit
  by pools (plan-05 §7). Window glow is a bloom approximation.
- No heat haze or animation on the GPU path (plan-06 §1).
- Plan-06 §3 targeted 30+ fps at 1600x900 for Rochester; actual fps hasn't been
  recorded.
