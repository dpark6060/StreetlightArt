---
type: Decision Record
title: Data decisions
description: Why OSM data, coordinates and caches are handled the way they are.
tags: [data, cache, decisions]
timestamp: 2026-10-21T00:00:00Z
---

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
