---
type: Decision Record
title: Placement decisions
description: Why lights and buildings are placed the way they are.
tags: [placement, decisions]
timestamp: 2026-10-21T00:00:00Z
---

## Buildings classed residential or commercial at build (2026-11-29, uncommitted)

Window styles need to know what a building is, but 60% of the 122k buildings
in the San Bernardino cache are tagged only `building=yes` and 23% have a
height tag. So `zone_class` comes from a specific OSM kind when there is one,
else from whether the centroid is inside a residential zone (STRtree), and
house lots are residential. Only the base class is stored; the height
sub-style is picked at render time so its threshold is a live slider. Scene
cache v8. Supersedes "Window lit fraction by kind". Source: plan-07 §4.

## Fixture picks per road, not per segment (2026-10-18, uncommitted)

The two carriageways of one highway showed very different lamp sizes and
brightness, because every segment picked its own pool and brightness (highway
brightness range was 0.85-4.95). Segments now share one pick per
`(road_type, road_key)`. `ref` beats `name` so concurrent routes match. Cost:
whole highways are all-sodium or all-LED, and the RNG stream changed, so the
city's light layout reshuffled. Unnamed segments (about 96% of ramps) still pick
individually.

## Ramp pole-sharing dedupe reverted (2026-10-18)

A 20 m dedupe to make ramps share poles with their highway was added, then
reverted at the user's request because it didn't help.

## One-way highways light the outer edge only (2026-10-18, uncommitted)

Lighting both edges of each carriageway of a divided highway doubled the median
rows. One-way highway and ramp ways now light only the right-hand edge.

## Streetlight dedupe at 0.6x road width (2026-10-18, uncommitted)

Overlapping ways, merging ramps and way breaks stacked poles on top of each
other. The fraction stays below 1.0 so the two edges of one road never dedupe
each other. Highways are kept first (enum order).

## Cars obey one-way and drive on the right (2026-10-18, uncommitted)

Replaces highway-specific lane logic. Car bearing uses math convention (0 =
east, counter-clockwise), matching `CarLightPair` (fixed in `bc88726`).

## Building heights: measured first, jitter only on defaults (2026-07-05)

Height tag (with unit parsing), then levels x floor height, then a per-kind
default. Jitter applies only to the default so real heights stay real.
Source: `8dcc915`.

## Window lit fraction by kind (2026-07-09, superseded 2026-11-29)

Superseded by per-style lit fractions (see "Buildings classed residential or
commercial at build" and the lighting-model window styles decision).
House, detached and residential buildings light 40% of windows, others 12%.
One-story buildings get a single window row instead of none. Source: house-windows
spec, `01623bc`, `3038b4e`.
