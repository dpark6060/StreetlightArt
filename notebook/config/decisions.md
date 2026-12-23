---
type: Decision Record
title: Config decisions
description: Why the config is layered and reflected, and how the current look was tuned.
tags: [config, look, decisions]
timestamp: 2026-10-21T00:00:00Z
---

## San Bernardino with terrain is its own place file (2026-12-22, uncommitted)

`scene_config_SanBernardino_Terrain.toml` is `scene_config.toml` with
`[terrain]` on and the camera raised from 5,186 to 7,483 ft (700 m), which puts
it 695 m above the mountainside instead of 4.7 m inside it. Same look, bounds
and aim. Rejected: changing `scene_config.toml`, whose flat framing is in use.
Cost: a change to the shared place settings has to be made in both files.

## `[terrain]` belongs to the place file (2026-11-29, uncommitted)

Terrain heights are meters above sea level, the same scale as the camera
altitude, so whether terrain is on decides how a city's camera is framed. It is
saved with the camera in the place file, not in the shared look. Off by
default, and the shipped configs were left alone, since turning it on moves the
ground under every saved camera (San Bernardino's camera ends up 4 m under the
mountainside). Source: terrain work, 2026-11-29.

## The night_v2 look (2026-10-21)

The 2026-10-18 look rendered cartoony on the GPU: deep 2000K orange at
saturation 1.3, large high-contrast pools, a brown sky. The user picked the May
CPU render `output/still_high.png` (commit `fff6f6a`) as the target. Rather than
edit the shared `looks/night.toml`, a new `looks/night_v2.toml` was created and
`scene_config.toml` pointed at it, so the old look stays available and Rochester
is unaffected.

Tuned over 11 `render --gpu` rounds at 8K, compared side by side and by ground
luminance stats (final ground mean 0.047 vs target 0.045). The user accepted it.

| Area | Change |
| --- | --- |
| Lamp color | sodium 2000K at sat 1.3 to 2500K at 0.7; LED 5000K to 4200K; highway LED pool 2800K; ramp 3600K |
| Lamp vs pool | lamp brightness down about 40% (arterials, collectors) and 30% (residential); pools up |
| Highway | beam 150 deg, bulb_fraction 0.5, pool strength 1.6 |
| Residential | pool strength 0.5, glow 1.8 m |
| Parking | tan palette (`#FFE2B8`, `#FFD49A`, `#F2ECE2`), glow 2.5 m, pool 1.8, beam 165 deg |
| Atmosphere | exposure +0.65; falloff_distance 8 km to 14 km; min_brightness_threshold 0.05 to 0.015; haze `#36302A` at 28; horizon glow `#3A2A18`, peak 70, 160 px |
| Windows | max distance 6 km to 30 km; brightness 0.3-1.8; glow 0.8 m |

Lessons:

- Windows were culled at 6 km, which emptied the residential foreground (most of
  the city is 6+ km from the camera).
- A dark blue haze color does nothing in linear light; the GPU haze also tints
  the sky, so it can't be strongly warm. See
  [GPU renderer future work](../gpu-renderer/future-work.md).
- Tune against the 8K export, not Studio's live view (it runs about 30% bright).

## Place and look split (2026-10-18)

Several cities share one tuned look. A place file holds only what is specific
to the city; the look holds the rendering style. Saves route each value back to
the file it came from, and a place-file override never leaks into the shared
look. Source: `layers.py` docstring, `ff2d267`.

## Load/save by reflection (2026-07-07)

The hand-written loader and writer kept drifting from the schema (the devmode
save bug class: car brightness, grade, stars and `region_name` were dropped on
save). Reflection over the dataclasses makes `schema.py` the single source of
truth. Verified with byte-identical `SceneConfig` snapshots on every repo TOML,
round-trip tests, and a pixel-identical low render. `loader.py` went from 744 to
96 lines. Source: `ba724ce`.

## `[windows]` section, ranges as types, UI metadata on the schema (2026-11-29, uncommitted)

Window settings moved out of `[buildings]` into `[windows]`, because the scene
cache key hashes all of `[buildings]` and every window tweak forced a rebuild.
A `[buildings]` table that still holds `window_*` keys fails to load with a
message; silent dropping (serde ignores unknown keys) would have lost tuning.
The three repo TOMLs were migrated by hand (globals only; styles come from the
defaults until saved from Studio).

Min/max pairs are `FloatRange`/`KelvinRange` (TOML `[lo, hi]`) instead of two
floats, so an editor picks a range control from the type alone. Presentation
(label, tooltip, range, unit, work tag) lives on the schema field as `UiMeta`
instead of a separate hand-written spec. Rejected: pure type reflection (no
ranges, tooltips, or edit cost) and name-based guessing (`devmode/field_meta.py`).
Source: plan-07 §3, §6.

## A new style key needs two defaults (2026-12-22, uncommitted)

`pitch_fill` has its default in `DEFAULTS` for the four shipped styles and on the
`WindowStyle` dataclass. The dataclass default covers styles a user added, which
have nothing in `DEFAULTS` to merge from and would otherwise fail to load. The
`DEFAULTS` entry is what `split_for_save` restores in the look file when only the
place file overrides the key. The field is keyword-only so it can have a default
and still sit next to `width_m` in the inspector.

## A place override the look lacks stays out of the look (2026-12-22, uncommitted)

When the place file sets a key that neither the look nor `DEFAULTS` has,
`split_for_save` has nothing to restore, and it used to leave the place's value
in the look, where every other city picked it up. It now drops the key from the
look. If the look lacks the whole table (a window style only this city defines),
the table goes to the place file whole, including fields the loader filled in:
a style with only some of its keys left in the look would fail to load for every
other city.
