---
type: Component Overview
title: Data
description: OSM download and caching, road classification, zones, coordinates, and the built-scene disk cache.
tags: [data, osm, cache]
timestamp: 2026-10-21T00:00:00Z
---

## What it is

Everything between OpenStreetMap and a placed scene.

| Piece | File | Role |
| --- | --- | --- |
| OSM loader | `data/osm_loader.py` | `load_roads/land_use/buildings` via osmnx for the `[bounds]` box; cached as `.gpkg` under `cache/[<region>/]osm/`, keyed by bbox, params and `_CACHE_SCHEMA_VERSION` (4: keeps `ref`) |
| Bridges | `osm_loader.load_bridges`, `data/bridge_spans.py` | Unmerged two-point bridge pieces with `bridge` and `layer`, in their own `bridges_<key>.gpkg`, rebuilt from the osmnx response already saved for the roads. `add_bridge_spans` matches them to each road's point pairs: `RoadSegment.bridge_spans`, one `BridgeSpan(start, end, layer)` per unbroken stretch. `load_bridges` returns None when there is no saved response and the download fails; the scene then loads without bridges and isn't cached |
| Service roads | `osm_loader.load_service_roads` | `highway=service` lines with their `service` tag (driveway, parking aisle), in their own `service_roads_<key>.gpkg`. Used to place commercial lights, never drawn. Like bridges: None when the download fails, and the scene then isn't cached |
| Elevation loader | `data/elevation_loader.py` | `load_elevation_grid`: heights (m above sea level) on an ENU grid from the public Terrarium tiles (`s3.amazonaws.com/elevation-tiles-prod/terrarium`, no key, USGS 3DEP in the US), zoom picked to match the grid spacing; tiles cached under `<cache>/terrain/terrarium/z/x/y.png`, each resampled grid as `<cache>/terrain/grid_<hash>.npy`. `scene_loader.load_terrain` wraps it into a `Terrain` (2048² over camera ± far, × vertical exaggeration; flat when `[terrain]` is off) |
| Water | `osm_loader.load_water`, `data/water_shapes.py`, `models/water.py` | OSM water areas and coastline, in their own `water_<key>.gpkg`, to a `Water` of sea, lakes and rivers. `level_terrain` puts the sea at 0 m and each lake at one height; rivers keep the ground's slope. Loaded only with `[water]` on; None when the download fails |
| 3D city models | `data/scene_layers.py`, `data/skyline_models.json` | Finds the published I3S layer for a point and reads the full-detail buildings near it; cached under `<cache>/skyline/` |
| Lidar | `data/lidar_loader.py` | Heights above ground per zoom 16 web map tile from the newest USGS survey, cached as arrays |
| Road classifier | `data/road_classifier.py` | OSM `highway` tag to 7 `RoadType`s; drops footways, cycleways, paths and similar; drops osmnx's reverse copy of each two-way edge; normalizes `oneway` to bool |
| Zones | `data/zone_builder.py` | residential, commercial and dark zones from land use and building footprints |
| Synthetic houses | `data/house_lots.py` | In residential zones with under 50 buildings per km², houses along both sides of the local roads, turned to face them; none within 5 m of a road's edge or 2 m of each other. Zones no local road reaches get a grid |
| Properties | `data/properties.py` | Commercial zones cut by roads into blocks, and blocks divided by nearest building (Voronoi cells of points along the outlines). Touching buildings, and small ones within 15 m, share a property |
| Road lines | `data/road_lines.py` | Indexed centerlines with widths, shared by the two above |
| Coordinates | `camera/coordinates.py` | WGS84 to the origin's UTM zone (`get_utm_epsg`) to ENU meters around the camera/target midpoint |
| Scene cache | `scene/scene_cache.py` | pickles the built scene; key covers seed, region, bounds, origin, `[lights]`, `[zones]`, `[buildings]`, and gpkg size+mtime |
| Verify plot | `data/verify_plot.py` | matplotlib top-down plot for `verify` |

Road types: highway, highway ramp (`motorway_link`, `trunk_link`), major road,
collector, residential, service, minor.

## Related

- [Decisions](decisions.md), [future work](future-work.md), [log](log.md)
- [Placement](../placement/overview.md) consumes the classified roads
- User docs: `docs/commands/verify.md`
