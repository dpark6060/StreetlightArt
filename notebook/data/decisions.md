---
type: Decision Record
title: Data decisions
description: Why OSM data, coordinates and caches are handled the way they are.
tags: [data, cache, decisions]
timestamp: 2026-10-21T00:00:00Z
---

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
