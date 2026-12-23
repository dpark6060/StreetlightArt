# Placement Log

## 2026-12-22

* **Update** (uncommitted): Streetlights and cars carry their road's index; `RoadSegment.bridge_spans`. Positions and random draws are unchanged: terrain-off exports are pixel-identical. Scene cache v9.

## 2026-11-29

* **Update** (uncommitted): `Building.zone_class` set in `building_builder` (OSM kind, else residential-zone membership; house lots residential). Scene cache v8.

## 2026-10-18

* **Update** (uncommitted): Per-road fixture picks via `RoadSegment.road_key`; one-way outer-edge lighting; streetlight dedupe; cars obey one-way and drive on the right; `HIGHWAY_RAMP` pool and car density; `LightTag` on commercial lights.
* **Update** (uncommitted): Ramp pole-sharing dedupe added and then reverted.
* **Update** (`ff2d267`): One headlight cone per car; physical parking beams.

## 2026-07-09

* **Deprecation** (`9f15a2f`): House-light placer removed.
* **Update** (`01623bc`, `3038b4e`): Window lit fraction by kind; one-row fallback.

## 2026-07-05

* **Creation** (`8dcc915`): `building_builder.py` and `models/building.py`.

## 2026-07-03

* **Update** (`af34d24`): Color pools built once per placer; commercial grid vectorized.
* **Update** (`bc88726`): Car bearing convention and `resolve_facing` fixes.
