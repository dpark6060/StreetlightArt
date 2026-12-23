# Data Log

## 2026-12-22

* **Fix** (uncommitted): A failed bridge download (timeout, server error, offline) no longer crashes the load or waits 60 s, and osmnx's settings are put back after the query. Every OSM gpkg is now written in a temporary folder and moved into place, so an interrupted write leaves no broken file.
* **Creation** (uncommitted): `osm_loader.load_bridges` and `data/bridge_spans.py`: OSM `bridge`/`layer` as spans on each `RoadSegment`, read from the saved osmnx responses with no download and no change to the roads files. San Bernardino has 888 spans on 734 roads, Rochester 628 on 553. Scene cache v9. Tests: `test_bridge_spans.py`, `test_osm_loader.py`, `test_scene_loader.py`.

## 2026-11-29

* **Creation** (uncommitted): `data/elevation_loader.py` (Terrarium elevation tiles from AWS Open Data, cached per place under `<cache>/terrain/`, resampled to an ENU grid and cached as `.npy`), `models/terrain.py` (`Terrain`), `scene_loader.load_terrain`, `CoordinateTransformer.enu_to_wgs84_batch`.

## 2026-10-18

* **Update** (uncommitted): OSM `ref` kept (gpkg schema v4); reverse-duplicate edges dropped; `oneway` normalized; `HIGHWAY_RAMP`; scene cache up to v7.
* **Update** (`ff2d267`): UTM zone derived from the origin.

## 2026-07-08

* **Creation** (`171e882`): Scene disk cache; vectorized zone lots.

## 2026-07-05

* **Update** (`4616377`): `CoordinateTransformer` methods; `config/paths.py` breaks the devmode/main import cycle.

## 2026-07-03

* **Update** (`bc88726`): GPKG cache round-trip fixed (list tags scalarized, versioned key).
* **Update** (`5f22400`): Flat-map, ground-tile and real-tiles cache keys widened.

## 2026-03-24

* **Creation** (`b5e6caa`): OSM loader, classifier, verify plot, zone builder, coordinates.
