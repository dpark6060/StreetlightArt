# Config Log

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
