---
type: Component Overview
title: Config
description: How scene configuration is defined, layered from place and look files, loaded, and saved back.
tags: [config, toml]
timestamp: 2026-10-21T00:00:00Z
---

## What it is

All tunable values live in one dataclass tree, `SceneConfig`
(`config/schema.py`), with defaults in `config/defaults.py`. TOML files override
the defaults. Field-by-field reference: `docs/config.md`.

## Place and look files

Configs are split in two (`config/layers.py`):

- **Place file** (`scene_config.toml`, `scene_config_NewDevmode_Rochester.toml`,
  and `scene_config_SanBernardino_Terrain.toml`, San Bernardino on its hills):
  region name, seed, camera, bounds, devmode. It names a look with
  `look = "looks/night_v2.toml"` (path relative to the place file).
- **Look file** (`looks/night.toml`, `looks/night_v2.toml`): lights, zones,
  buildings, windows, atmosphere, grade, stars, heat haze. Shared across cities.

Load merges `DEFAULTS <- look <- place`. On save, `split_for_save` sends
place-owned sections to the place file and everything else to the look, except
values the place file already overrides, which stay in the place file. With no
`look` key the merge is just `DEFAULTS <- place`.

## Load and save

`config/serde.py` walks the dataclasses by reflection (`dataclass_from_dict`,
`dataclass_to_dict`), so `loader.py` and `devmode/config_writer.py` are thin.
Special cases are registered explicitly: color-pool tuples, the
`FixtureProfileConfig` Kelvin/beam-angle migration guard, `haze_color` hex to
tuple, the `quality`/`quality_presets` rename, `FloatRange`/`KelvinRange` as
TOML `[lo, hi]`, a guard that refuses `window_*` keys left in `[buildings]`,
and `WindowConfig` checks (known `base`, one height-0 style per base). Other
unknown keys in old TOMLs are ignored.

## Editor metadata

Fields can carry a `UiMeta` (`config/ui_meta.py`, via `field(metadata=ui(...))`):
label, tooltip, slider range, unit, and the work an edit costs (render, lights,
windows, placement, geometry). Studio's inspector reads it by reflection; the
field's type picks the control. `[windows]` is the first section annotated.

## Current look

`scene_config.toml` points at `looks/night_v2.toml` (2026-10-21), tuned on the
GPU to match the May CPU render. `looks/night.toml` is unchanged and still used
by the Rochester config. See [decisions](decisions.md).

## Related

- [Decisions](decisions.md), [future work](future-work.md), [log](log.md)
- `docs/config.md` (field reference)
