# Data Log

## 2026-12-24

* **Creation** (uncommitted): `osm_loader.load_water`, `data/water_shapes.py` and `models/water.py`: outlines of the sea, lakes and rivers, and the ground leveled under the sea and lakes. OSM has no sea polygon, so the sea is the map pieces on the water side of the coastline. At the user's request only large water counts: connected stretches of 0.25 km² and up, which keeps city reservoirs and drops ponds. Pieces are joined before measuring, because OSM cuts rivers into many. `scene_loader.load_ground` returns the terrain and the water together. Tests: `test_water_shapes.py`, `test_water.py`, `test_osm_loader.py`, `test_scene_loader.py`.
* **Creation** (uncommitted): `osm_loader.load_building_parts`: OSM `building:part` outlines with height and roof tags, one download per place. Seattle has 2,111. Tests: `test_osm_loader.py`.
* **Fix** (uncommitted): `elevation_loader.repair` fixes bad pixels in the Terrarium tiles ([decisions](decisions.md)) and the loader logs how many, plus ground that still looks wrong. Pixels changed: Seattle 1,255 (down to -14,493 m, up to 414 m by the water), Los Angeles 969, San Bernardino 49, Rochester 32. Grid version 3: cached grids are resampled from the cached tiles. Tests: `test_elevation_loader.py`.

## 2026-12-23

* **Creation** (uncommitted): `scene_layers.py`, `skyline_models.json` (116 layers, 109 places) and `lidar_loader.py`: real 3D buildings and measured roof heights ([decisions](decisions.md)). Place files for Los Angeles, Chicago and Seattle. Tests: `test_scene_layers.py`, `test_lidar_loader.py`.
* **Creation** (uncommitted): `load_service_roads`, `properties.py`, `road_lines.py`, `house_lots.py`; synthetic houses follow the roads ([decisions](decisions.md)). Scene cache v13. San Bernardino builds in 33 s, Rochester in 17 s. Tests: `test_properties.py`, `test_house_lots.py`, `test_osm_loader.py`.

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
