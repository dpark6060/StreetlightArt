---
type: Decision Record
title: Data decisions
description: Why OSM data, coordinates and caches are handled the way they are.
tags: [data, cache, decisions]
timestamp: 2026-10-21T00:00:00Z
---

## Bad elevation: a median, only where it is bad (2026-12-24, uncommitted)

The user suggested a low-pass filter. An average spreads a 10 km hole over its
neighbors and softens every real hill, so the repair finds the bad pixels first
and gives only those the median of the 9 x 9 around them. Two kinds exist: holes,
single or in clumps, and streaks one row thin. A streak is told from a ridge by
its width: it stands out over less than three pixels, by more than a 63 degree
slope on both sides, or by more than four times the relief around it. The second
test catches a 114 m spike on flat ground that the first allows. No mountain in
Los Angeles or San Bernardino changes. Cliffs of the sea floor data stay; they
are under water.

## Real buildings: published models first, lidar second (2026-12-23, uncommitted)

The user wanted full skylines, from 3D models where a city has them and lidar
only as the backup. Models come from public I3S scene layers, read straight from
their servers: no key, small pieces, and only what is near the view. Sources,
dates and licenses are in `docs/skyline_sources.md`.

The NGA layers behind about 100 cities state no license. The user should know
that before selling prints.

Rejected: Google's 3D tiles (billed key, no caching or offline use, daylight
baked in), Overture (Rochester's downtown heights are wrong), and downloading
whole-city model files (gigabytes, in a different format per city).

Lidar is read only down to 3 m between a node's points, and the coarse nodes
that tiles share stay in memory. Rochester's 3 km went from 414 s to 84 s with
the same towers.

## Synthetic houses follow the roads (2026-12-23, uncommitted)

The house generator laid a north-south grid over a whole zone and never looked
at roads: 36,454 of San Bernardino's 208,567 generated houses stood on one. Now
houses line the roads, and there are 86,871 with none on a road. Half as many
because the ground behind the rows stays empty, as backyards do, and because
overlapping zone polygons no longer both build on the ground they share.
Rejected: keeping the grid and dropping houses on roads, which leaves them
facing north beside a curving street. Only residential, collector and minor
roads have houses facing them; bigger ones have back fences.

## Bridges come from the unmerged network, in their own file (2026-12-22, uncommitted)

Bridge heights need to know which part of a road is a bridge and on what layer.

- **Unmerged pieces, not the merged edge's tag.** osmnx merges the ways between
  two intersections and records only the tag values it finds, so a long edge
  with one short bridge reads as all bridge. `load_bridges` asks for the same
  network with `simplify=False` and keeps the bridge pieces; `add_bridge_spans`
  finds each piece in a road by its two points, which are the same OSM nodes.
  1673 of San Bernardino's 1732 pieces and 1385 of Rochester's 1396 are found
  in the roads files; the rest match no road there and were not looked into.
- **The roads gpkg is not rebuilt.** osmnx picks merged tags through a `set`, so
  a rebuild from the same response can choose another `highway`, `name` or
  `ref` and reshuffle the city's lights. The roads cache key and schema stay
  as they were.
- **No download.** The responses saved with the roads already hold both tags.
  If the response is gone and the download fails in any way, the scene loads
  without bridges. osmnx's rate limit is off for this one query, because
  offline it sleeps 60 s before failing.
- **Loaded with terrain off too**, though only terrain uses it. Studio turns
  terrain on live from the roads it already has, so skipping bridges would mean
  re-reading and re-matching the roads there and telling bridgeless cached
  scenes apart. Cost: with no response and no connection, no load is cached.
- **Missing or unreadable `layer` is 1.** `bridge=no` and `low_water_crossing`
  don't raise the road.
- Scene cache v9 (spans on segments, road index on lights and cars).

Rejected: adding `bridge`/`layer` columns to the roads file (whole-edge values,
and a forced rebuild of every existing file).

## Cache keys must cover everything the content depends on (2026-07-03)

Under-keyed caches were the biggest bug source in the July audit. Every cache
key is versioned and bumped when its content changes, so stale caches are
bypassed, not trusted. Camera altitude, FOV, quality, atmosphere, grade, stars
and haze are deliberately left out of the scene key so they can be tuned
without a rebuild. Source: `5f22400`, `bc88726`, `scene_cache.py` docstring.

## Scene disk cache (2026-07-08)

A full scene build takes about 20-35 s; unpickling takes about 5 s. Source:
`171e882`. Version history in code comments: v3 dropped reverse edges and added
`oneway`, v4 ramps, v5 ramp dedupe removed, v6 `LightTag`, v7 `road_key`.

## UTM zone from the origin (2026-10-18)

The zone was hard-coded to 11N; projecting another city through a far-away zone
rotates and stretches it. The zone now comes from the origin, so any city
works. Source: `ff2d267`.

## One edge per two-way street (2026-10-18, uncommitted)

osmnx graphs are directed, so every two-way street appeared twice and got lit
and populated twice. `_drop_reverse_duplicates` keeps one edge per
`(min(u, v), max(u, v), key)`. One-way edges are kept.

## Keep OSM `ref` (2026-10-18, uncommitted)

Route numbers group a road's segments for per-road fixture picks. The gpkg
schema went to v4.

## Ramps are their own road type (2026-10-18, uncommitted)

`motorway_link` and `trunk_link` were lit like highways. `HIGHWAY_RAMP` gets its
own streetlight pool and car density.
