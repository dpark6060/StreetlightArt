# Placement Log

## 2026-12-24

* **Creation** (uncommitted): `building_parts.py` and `Skyline.add_parts`: landmarks from OSM building parts, between the models and lidar ([decisions](decisions.md)). Tests: `test_building_parts.py`, `test_skyline.py`.
* **Update** (uncommitted): `Skyline.get_buildings(min_height_m=...)` swaps in only tall buildings ([decisions](decisions.md)); `take_snapshot` hands the loader's thread a copy to read. Seattle, 4 km: 838 real shapes instead of 52,873. Tests: `test_skyline.py`.

## 2026-12-23

* **Creation** (uncommitted): `skyline.py` and `roof_tiers.py` swap OSM boxes for real buildings ([decisions](decisions.md)). Rochester, 3 km: 94,902 to 132,441 buildings, 46,009 with real shapes. Tests: `test_skyline.py`, `test_roof_tiers.py`.
* **Creation** (uncommitted): `parking_placer.py`: lots per building ([decisions](decisions.md)). Parking poles: San Bernardino 20,804 to 11,123 (3,193 properties), Rochester 15,786 to 7,878 (1,487). Tests: `test_parking_placer.py`, `test_commercial_placer.py`.
* **Creation** (uncommitted): `at_intersections` and `intersection_boost` on fixture profiles ([decisions](decisions.md)). Streetlights store their road's direction and the offset to their pool. Scene cache v12. San Bernardino with the new look: 138,831 to 163,236 streetlights. Tests: `test_streetlight_placer.py`.
* **Creation** (uncommitted): Wall lights around low commercial buildings (`place_wall_lights`, `LightTag("wall")`, `wall_light_*` in `[lights.commercial]`, Studio Commercial > Wall lights) ([decisions](decisions.md)). A parking lot has one lamp color. Scene cache v11. San Bernardino: about 122,000 wall lights, 2.3 s to place. Tests: `test_commercial_placer.py`, `test_light_table.py`.
* **Update** (uncommitted): Cars placed on joined roads (`scene/car_roads.py`) with Cowan M3 gaps; `place_cars` also returns `Traffic` ([decisions](decisions.md)). Scene cache v10. San Bernardino has 59,768 cars, 43,137 before. Tests: `test_car_roads.py`, `test_traffic.py`, `test_car_placer.py`.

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
