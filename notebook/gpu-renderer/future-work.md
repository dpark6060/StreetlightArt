---
type: Future Work
title: GPU renderer future work
description: Known gaps, limitations, and ideas for the GPU city renderer.
tags: [gpu, rendering, todo]
timestamp: 2026-10-21T00:00:00Z
---

## Sub-pixel light cores make brightness depend on resolution

Open decision. Studio's live view is brighter than the 8K export: the finished
image is about 20% brighter at 3200x1800 and about 80% at 1600x900. Studio's
View > Match export brightness shows the export's light level live; which look
the export itself should have is still to be decided. See the open item in
[decisions](decisions.md#open-sub-pixel-light-cores-pin-prick-vs-resolution-independent).

Found while measuring it (2026-12-22):

- **Occlusion test hides low lamps at coarse pixels.** A sprite is hidden when
  the one depth sample at its pixel is nearer than the lamp. A big pixel's
  center can land on the ground in front of a low lamp (car lights,
  storefronts), so the 1600x900 view loses about 6% of its core light against
  8K. Not caused by the brightness match, and present with the toggle off.
- **Glows under 2 px are dropped** in the default live view and in small
  exports (`MIN_GLOW_RADIUS_PX`), so a `--quality low` export has less glow
  light than a `high` one, as well as relatively bigger cores.
- **Other pixel-sized settings** make a look depend on output size the same
  way: `horizon_glow_width_px`, star radius and count, the half-pixel minimum
  road width.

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
4. **ACES vs. sRGB clip.** May wrote straight to sRGB. ACES rolls off and
   hue-shifts bright sodium toward red-orange. `grade.tonemap = "clip"` exists
   but wasn't tried.
5. **Sky haze is tied to ground haze.** Airlight on the sky falls off with view
   elevation, so any warm haze strong enough to veil the far city also tints the
   whole sky. May used a screen-space band from the horizon. Needs separate sky
   and ground haze strengths.

## Terrain follow-ups

- **Tunnels are painted on the surface.**
- **Bridges have no piers or railings**, and approaches are solid walls down to
  the ground.
- **Decks that overlap where roads fork** (ramps leaving a bridge) can show a
  dotted seam close up, where two surfaces at almost the same height meet.
- **Lights where a road crosses over itself can land on the wrong level.**
  `RoadProfile.get_surface` picks the nearest piece of the road in plan view, and
  both levels are the same road. Two San Bernardino lights are near both levels;
  neither is confirmed wrong. A fix would store each light's distance along its
  road.
- **Nothing casts a shadow on walls**, of bridges or buildings. A light in front
  of a wall reaches it even with another raised road or a building in between.
- **A roof 1.5 to 2.5 m off a deck's height gets a dark smudge under the deck's
  lamp**: `surface_match` is strictest right at the light. One roof in the two
  cities is that close to a lamp, San Bernardino (-15375, -3873).
- **Commercial signs and parking lights always stand on the ground**, even
  beside a raised road.
- **The heat-haze depth and Studio's pivot ignore decks**; they trace the ground.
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
- Lights in `tune` only illuminate the ground; its walls, cars and people are unlit
  by pools (plan-05 §7). Window glow is a bloom approximation.
- No heat haze or animation on the GPU path (plan-06 §1).
- Plan-06 §3 targeted 30+ fps at 1600x900 for Rochester; actual fps hasn't been
  recorded.
