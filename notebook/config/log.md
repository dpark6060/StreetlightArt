# Config Log

## 2026-12-25

* **Update** (uncommitted): `[weather.rain]` and `[weather.snow]` gained `direction`, and `fall_speed` is now `speed`. No file in the repo had it, so there is no migration.
* **Creation** (uncommitted): `[moon]` (`config/moon_schema.py`) and `stars.real_sky`, both in the look and off by default.

## 2026-12-24

* **Update** (uncommitted): `[water]` gained `patch_speed` (3 m/s), and `ripple_m`'s slider goes to 200 m instead of 40.
* **Update** (uncommitted): `[water]` lost `is_fast`; Studio's View menu has it now, and no saved file had one.
* **Update** (uncommitted): `[water]` gained `is_fast`, default false, so files without it look the same.
* **Creation** (uncommitted): `[water]` (`config/water_schema.py`), in the look, off by default. The wind that turns the ripples stays in `[weather]`, and the water's color in `[zones.colors]`.
* **Creation** (uncommitted): `[weather]` (`config/weather_schema.py`), a place key, all off by default: wind, rain, snow, clouds, lightning. A place key because weather is about where and when, and the look is shared by every city.
* **Update** (uncommitted): Vibes no longer have a `relief` table; `[relief]` applies to them too, and `lights.outline` is the vibe's outline color. No saved file had one, so there is no migration.
* **Update** (uncommitted): New `[relief]` in the look, and `relief` in each vibe. Vibes' haze starts at 4 km instead of 14 or 16, with new colors.
* **Update** (uncommitted): `[windows]` gained `wall_glow` (0.4) and `wall_glow_reach_m` (25), and vibes' haze `disc_share` (0.4). Files without them take those values, so every look changes a little.
* **Creation** (uncommitted): `scene_config_NewYork.toml`: up Manhattan from over the harbor. Real buildings within 4.2 km of the target (the Battery to Central Park South), boxes in the rest of its 20 x 19 km.
* **Update** (uncommitted): `[vaporwave]` and `[cyberpunk]` are now `[vibes.vaporwave]` and `[vibes.cyberpunk]`, with `is_night`, `day` and `night`. No saved file had the old tables, so there is no migration.
* **Update** (uncommitted): `[skyline]` gained `min_height_m`, default 30, so places with the skyline on now shape only tall buildings.

## 2026-12-23

* **Creation** (uncommitted): `[skyline]` (a place key) and `[cyberpunk]` (in the look, `config/vibe_schema.py`; since split into `[vaporwave]` and `[cyberpunk]`). Rochester has the skyline on; the San Bernardino files don't.
* **Update** (uncommitted): `[lights.commercial]` gained `parking_by_property`, `parking_share`, `parking_lot_size_*`, `parking_ring_share`, `parking_leftover_*`, `parking_yard_spacing_*`. `looks/night_v2.toml` turns it on and widens the pole spacing from 30-36 m to 24-42 m. `[zones.house] setback` is now used.
* **Update** (uncommitted): `looks/night_v2.toml`: `road_stretch` 1.3 (highway, ramp), 1.5 (major road, collector), 1.6 (residential); residential poles at intersections with a 1.6 boost, spacing 50-70 m, beam 155 deg.
* **Update** (uncommitted): `looks/night_v2.toml` re-tuned against the December plane photos in `reference_photos/`: taillights 0.76-0.77 to 0.15-0.25; headlight beams 22 m x 43 deg to 30 m x 18 deg, intensity 0.6 to 1.0; highway poles 12-15 m to 18-20 m, spacing 40-60 to 40-48 m; major road poles 8-10 to 10-12 m, spacing 35-50 to 32-42 m; residential poles to 7-9 m with softer, stronger pools and smaller lamp glow; lot poles 8-12 to 11-14 m, grid 40-45 to 30-36 m, intensity 1.8 to 1.1; colored signs from 65% to about 18%. Highway pole height is above real poles on purpose: the pool model has no wide-throw lens, so height is what evens out the road.
* **Update** (uncommitted): `scene_config_NewDevmode_Rochester.toml` uses `looks/night_v2.toml`, at the user's request, so both cities share every light setting. No shipped place file uses `looks/night.toml` now.
* **Update** (uncommitted): `[lights.cars]` has `density_`, `min_gap_`, `platoon_` and `speed_<class>`; the old `density_<class>_min`/`_max` spacings convert to cars per km in `layers.read_toml`, per file, so a place's new value beats its look's old one. `[heat_haze]` gained `start_distance_m` and `speed`. Tests: `test_config_layers.py`.

## 2026-12-22

* **Creation** (uncommitted): `[buildings] reflectance`, 0 to 1, default 0.4, so configs without the key change look. Left out of the scene cache key; existing cached scenes still load.
* **Creation** (uncommitted): `scene_config_SanBernardino_Terrain.toml`: San Bernardino with `[terrain]` on and the camera at 7,483 ft. `scene_config.toml` is unchanged.
* **Creation** (uncommitted): `pitch_fill` range on `[windows.styles.<name>]`, default `[0.0, 0.0]` in both `DEFAULTS` and the dataclass, so styles written without it still load. Studio saves now write the key. No shipped config sets it.
* **Fix** (uncommitted): `split_for_save` no longer writes a place override into the shared look when the look has no value for that key; a table only the place has (its own window style) stays whole in the place file ([decisions](decisions.md)).

## 2026-11-29

* **Creation** (uncommitted): `[terrain]` (`enabled`, `vertical_exaggeration`; `TerrainConfig` with `ui(...)` metadata, GEOMETRY work), a place key in `layers.PLACE_KEYS`. Off by default; no shipped config turns it on.

* **Update** (uncommitted): `[windows]` section with `[windows.styles.<name>]`; `window_*` removed from `[buildings]` (load error if present); `FloatRange`/`KelvinRange` as `[lo, hi]`; `config/ui_meta.py` editor metadata on window fields. Migrated `looks/night.toml`, `looks/night_v2.toml`, `scene_config_NewDevmode.toml`.

## 2026-10-21

* **Creation**: `looks/night_v2.toml`, tuned on the GPU to match `output/still_high.png`; `scene_config.toml` now uses it.

## 2026-10-18

* **Update** (uncommitted): `highway_ramp` streetlight pool and `density_ramp_min/max`; `window_glow_px` replaced by `window_glow_m`.
* **Creation** (`ff2d267`): Place/look layering (`layers.py`), `looks/night.toml`; `scene_config.toml` cut down to a place file.

## 2026-07-10

* **Update** (`62508df`, `0a9fe13`): `[lights.illumination]` knee; window extinction strength.

## 2026-07-09

* **Deprecation** (`9f15a2f`, `1f10034`): House-light config removed; houses are lit by windows.

## 2026-07-07

* **Update** (`ba724ce`): Config load/save derived from the dataclasses (`serde.py`).
* **Update** (`a6c58bd`): Dead heat-haze `r0` knob removed (old TOMLs still load).

## 2026-07-03

* **Update** (`5f22400`): Devmode Save made a true round-trip; cache keys widened.

## 2026-06-15

* **Update** (`d170146`): `[grade]` added; `max_distance` retired; Kelvin streetlight profiles.
