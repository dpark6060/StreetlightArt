# Lighting Model Log

## 2026-12-23

* **Creation** (uncommitted): Streetlight pools stretch along the road and are centered on it, in both renderers ([decisions](decisions.md)). Tests: `test_illumination_pass.py`, `test_gpu_parity.py`, `test_city_gpu.py`, `test_light_table.py`.

## 2026-12-22

* **Creation** (uncommitted): Streetlight, parking and headlight pools light walls and roofs in both renderers ([decisions](decisions.md)).
* **Update** (uncommitted): Walls catch pole lights by distance over pole height, times `POLE_WALL_GAIN` = 2. Mean level of lit wall pixels downtown at reflectance 0 / 0.4 / 1.0, GPU: San Bernardino 22 / 60 / 96, Rochester 21 / 52 / 83. The CPU is within 2 levels of that at 0.4 and 1.0. At 0, 24 views are still pixel-identical to before the feature. Tests: `test_building_light.py`, `test_city_gpu.py`.
* **Creation** (uncommitted): `pitch_fill` on window styles: windows at least that share of the picked pitch wide, up to a continuous band ([decisions](decisions.md), example settings included). Off by default. With the four configs that ship, every existing `WindowTable` value, the 3840x2160 GPU export and close-up tower views (GPU low and high quality, CPU window light) are identical to before.
* **Fix** (uncommitted): `WindowTable.pitch_fill` replaced by `is_widened`: the CPU's band fill applies only where `pitch_fill` made the windows wider than `width_m`. A share too small to matter no longer dims a building (it lost 16 to 51% of its window light). Shipped configs still render identically.

## 2026-11-29

* **Fix** (uncommitted): Window glow fades out by on-screen window height (`[windows] glow_fade_px`, default 4-12 px), in `building_pass` and `city_buildings.wgsl`. Close-up windows were blurred into soft blobs that read as floating; the print view is unchanged.
* **Update** (uncommitted): Window styles: four `[windows.styles]` (residential, residential_highrise, commercial, commercial_highrise) picked by `zone_class` and height; per-building window size/pitch/margins and color slice; commercial floor runs with shared color and `floor_lit_correlation`; `WindowTable` (`rendering/window_table.py`) read by both renderers; shared PCG hash (`rendering/window_hash.py`). Plan 07.

## 2026-10-18

* **Update** (uncommitted): `LightTag` provenance on every light; named core-size constants; `REFERENCE_POLE_HEIGHT_M` public; ramp pool.
* **Update** (`ff2d267`): Bulb zone + reflector fade on physical pools; `(13.5 / h)^2` peak scaling; physical parking beams; one directional headlight cone per car; shared CPU/GPU helpers.

## 2026-07-10

* **Creation** (`62508df`): Soft knee for stacked ground pools.
* **Update** (`0a9fe13`, `757db44`): Window distance extinction (3D distance); window glow default.
* **Update** (`f45dddb`): Devmode Grade section with exposure.

## 2026-07-09

* **Deprecation** (`9f15a2f`): House point lights removed; houses lit by windows.

## 2026-07-07

* **Update** (`481e508`): Typed illumination models on `LightSource`.

## 2026-07-03

* **Update** (`bc88726`): `FixturePool.pick()` samples ranges per segment again (per-street variety).

## 2026-07-02

* **Update** (`5a92f6e`): Kelvin color utilities and Kelvin streetlight profiles land.

## 2026-06-15

* **Update** (`d170146`): Linear-HDR pipeline, ACES, exposure; airlight/extinction; physical pools; power-law glow wings.

## 2026-06-14

* **Creation**: `investigation/physics-lighting-review.md`, the review that set the order of the lighting work.
