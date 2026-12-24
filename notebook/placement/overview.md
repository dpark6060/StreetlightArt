---
type: Component Overview
title: Placement
description: How streetlights, cars, commercial lights and buildings are placed onto the road network and zones to build a Scene.
tags: [placement, scene]
timestamp: 2026-10-21T00:00:00Z
---

## What it is

`placement/scene_builder.py` turns classified roads, zones and building
footprints into a `Scene`: road geometry in ENU meters, zones, buildings, and
every light. All randomness comes from one `random.Random(config.seed)`, so a
config always places the same city. The built scene is disk-cached
([data](../data/overview.md)).

## Placers

| Placer | File | Behavior |
| --- | --- | --- |
| Streetlights | `streetlight_placer.py` | Each road class has weighted fixture pools (plus an unlit share). One pick is shared by all segments with the same `(road_type, road_key)`, so a named road or route is lit consistently; unkeyed segments pick on their own. Poles are spaced by the pool's spacing range on the pool's sides (both, one, alternating). With `at_intersections` (residential, in `looks/night_v2.toml`) pieces are joined into whole roads, every intersection gets one pole, and each block is divided evenly. One-way highways and ramps light only their right (outer) edge. A final dedupe drops poles within 0.6x the wider road width of an already-kept pole, highways first. |
| Cars | `car_placer.py` | Placed on whole roads (`scene/car_roads.py`), two lanes each, at the class's cars per km with Cowan M3 gaps. One-way roads send every car along the way's direction; two-way roads drive on the right. Also returned as `Traffic` arrays that can drive (`scene/traffic.py`). Each car is a `CarLightPair` (headlights, taillights, one headlight ground cone); facing is resolved for the camera at render time. |
| Commercial | `commercial_placer.py` | Signs and storefronts along commercial building faces; parking lots; evenly spaced wall lights around low commercial buildings. |
| Parking | `parking_placer.py` | With `parking_by_property`: a lot beside most commercial buildings, sized to the building, toward the road or its mapped aisles, one kind of pole each, in a grid or around the edge. The rest of the ground, in parts of up to 3 ha, is dark, a yard with scattered poles, or has a lit driveway. Off: one grid over the whole zone (`place_parking_grid`). |
| Buildings | `building_builder.py` | OSM footprints plus the synthetic houses of residential zones ([data](../data/overview.md); deduped against OSM with an STRtree). Height from the `height` tag, else levels x floor height, else a per-kind default with jitter. `zone_class` residential or commercial: from a specific OSM kind, else from whether the centroid is in a residential zone; house lots are residential. |
| Skyline | `skyline.py`, `roof_tiers.py` | After placement, GPU only: swaps boxes near a point for real 3D buildings, or for tiers measured by lidar |

`road_key` is the first route in OSM `ref` (split on `;`), else `name`, else
None (`scene_builder._road_keys`).

Streetlights and cars record the index of the road they were placed on
(`LightTag.road`, `CarLightPair.road`; -1 for anything else), so the
[GPU renderer](../gpu-renderer/overview.md) can stand them on a bridge deck.
Placed heights stay above the road's surface, whatever that is.

## Related

- [Decisions](decisions.md), [future work](future-work.md), [log](log.md)
- [Lighting model](../lighting-model/overview.md) for what a placed light means
- `docs/streetlight_tuning.md`, `object_model.md`
