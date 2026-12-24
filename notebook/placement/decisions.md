---
type: Decision Record
title: Placement decisions
description: Why lights and buildings are placed the way they are.
tags: [placement, decisions]
timestamp: 2026-10-21T00:00:00Z
---

## Landmarks from OSM building parts (2026-12-24, uncommitted)

The Space Needle was a 184 m slab: Seattle's model leaves it out, and lidar only
sees its top, so it would become a saucer-wide cylinder. OSM has it in 17 pieces.
Parts go before lidar because they know what is under an overhang, and after the
models because most are plain blocks. Rejected: models from 3D sites (paid,
editorial-only, or no stated license, and one file per building).

## Only tall buildings get real shapes (2026-12-24, uncommitted)

The user wanted just the major towers. The limit is 30 m, about 10 stories, by
the height of the model or the lidar shape. OSM's height can't decide it: within
4 km of downtown Seattle lidar found 52 buildings of 30 m or more, and OSM had 41
of them lower, one of 161 m as 7 m. So every big building is still measured, and
the load takes as long as before. Models come in parts, so a low part mostly on
the box of a tall building is kept with it.

## Real buildings replace boxes after placement (2026-12-23, uncommitted)

`Skyline` works on the finished scene, so lights, parking and the scene cache
don't depend on a download. The cost is that signs and wall lights follow the
OSM footprint, which can sit a little off the model's wall.

A box goes when models cover 30% of it, a house at the first touch, because many
houses are made up. Model buildings with no box are added, which is what fills
in Rochester. A box over 1.5 times the surveyed height plus 20 m is newer than
the survey: the model is dropped, and lidar shapes it if the scan is newer (the
Wilshire Grand), else it stays a box.

Models stack parts on one outline, so each part is drawn in by 0.2% of its
height. Without that their walls share a plane and flicker.

## Parking lots per building, not per zone (2026-12-23, uncommitted)

One pole grid covered all open ground of a commercial zone, up to 70 ha of the
same light. The user's rule: some parking next to commercial buildings, but
empty ground is neither automatically a lot nor automatically dark. So ground
goes to its nearest building within a block, most buildings get a lot sized to
their footprint, and the rest is picked by weight: dark, scattered yard poles,
or a lit driveway.

- **Splitting is done at scene build, picking at placement**, so Studio can
  change every weight without rebuilding zones.
- **Rejected: OSM's mapped lots** (`amenity=parking`). They cover 16% of
  commercial land near Rochester's center and 3% near San Bernardino's. Mapped
  aisles are used, but only to choose which side of a building the lot is on.
- **Rejected: cutting by roads alone.** The largest piece was still 63 ha.
- **Touching buildings share a property**: strip-mall units each had their own
  small lot.
- **Leftover ground is picked for in parts of up to 3 ha**, so one pick can't
  fill a 60 ha block.
- Off by default, which keeps the old grid.

Spacing 24-42 m is estimated from the shopping-center photo: about 25 m in the
yellow-green lot, 35 to 40 m in the white ones.

## Poles at intersections, blocks divided evenly (2026-12-23, uncommitted)

The user asked for the coverage pattern in the Detroit plane photos: pools
brightest at intersections, then even gaps between. Spacing used to restart at
every OSM piece, and pieces shorter than half the spacing stayed dark. Profiles
with `at_intersections` now join pieces into whole roads (`build_car_roads`),
light each intersection once, and divide each block evenly. An intersection is
three or more road ends meeting, service roads left out so driveways don't
count. The first lit road to reach a crossing supplies its lamp.

Residential spacing is 50-70 m instead of 80-120 m. That is an estimate: pools
in residential-arterial are 3 to 4 house lots apart, taking a lot as 15 to 18 m.
Off by default, and only residential uses it; other classes keep their spacing.

## Wall lights on low commercial buildings (2026-12-23, uncommitted)

The user's plane photos show low commercial buildings ringed by evenly spaced
lamps, and asked for that on short buildings, not office towers. Every building
of `zone_class` commercial, up to 12 m tall and at least 300 m2, can have them;
80% do. The area floor is there because most untagged buildings outside
residential zones class as commercial, sheds and houses included. Rejected:
only footprints in OSM commercial zones (4,284 of 44,399 commercial-class
buildings, so most of the city's shops and warehouses would stay dark).

Color, brightness, height and spacing are per building, since one owner buys
one fixture. Lamps on a wall shared with another building are dropped; they
showed through the roof. Height is not live in the light table because it is
capped by the building's roof, so it re-places lights.

## Cars on whole roads with Cowan M3 gaps (2026-12-23, uncommitted)

Cars used to start one full gap into every OSM piece, so short pieces lost cars
(residential streets about two thirds of them). Pieces are now joined into whole
roads where exactly two ends of the same class, `road_key` and one-way flag
meet, and each class's lanes are filled as one line, so density holds however
short the blocks are. San Bernardino: 44,269 pieces to 18,652 roads, 43,137 to
59,768 cars. The user accepted the extra cars and asked for a density slider
per road type, so density is one number in cars per km instead of a spacing range.

Gaps follow Cowan's M3: a platoon share at the minimum gap, the rest minimum
plus exponential. Rejected: uniform (what we had) and Gaussian, neither of which
gives bunches and long empty stretches. The minimum gaps, platoon shares and
speeds are guesses to tune by eye.

Unnamed pieces are never joined, and forks end a road: cars don't turn.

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
