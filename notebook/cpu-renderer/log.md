# CPU Renderer Log

## 2026-12-23

* **Fix** (uncommitted): The horizon glow band drew a quarter of the way down the image whenever the horizon was out of view: `compute_horizon_y` had a `height // 4` fallback. It now returns the real row, off the image if need be, and stars are drawn only when there is sky. Tests: `test_render_utils.py`, `test_city_buffers.py`. Shared with the GPU renderer.

## 2026-12-22

* **Creation** (uncommitted): `building_light.py`: walls and roofs catch light from nearby pools, `[buildings] reflectance`; above 0, ground pools no longer show through buildings ([decisions](decisions.md)). At 0, six views of both cities are pixel-identical to before. San Bernardino at 7680x4320: 138 s at 0.4 against 131 s before (two alternating runs each), peak memory unchanged at about 14.5 GB. Tests: `test_building_light.py`.
* **Update** (uncommitted): `building_pass` draws windows widened by `pitch_fill` by exact pixel coverage of their projected quad (`_accumulate_band_window`), so touching windows have no bright joints. Other buildings keep `_accumulate_window_rect` ([why](../lighting-model/decisions.md)).
* **Fix** (uncommitted): Two faults in the first version of that fill. Past 2 km a band was drawn as points (60 m wall, 4 m pitch, 7680x4320, 2,200 m: 15 of 171 columns lit, peak 73; now 182 of 182, peak 1.0). Oblique walls filled each window's bounding box (light over projected area 1.96 at 45 degrees side and 30 up, 2.90 at 60 and 45, 1.64 at 10 up from 1,900 m, peaks up to 3; now 1.000 and 1.0). Costs about 0.08 to 0.15 ms per window, against 0.05 ms.

## 2026-11-29

* **Update** (uncommitted): Stays flat when `[terrain]` is on; `render` without `--gpu` exits with an error instead of drawing flat ground (user's scope for the terrain work).

* **Update** (uncommitted): `building_pass` builds a `WindowTable` over visible buildings and draws windows from it with the GPU's hash instead of `random.Random`; the CPU window pattern changed and now matches the GPU's.

## 2026-10-18

* **Update** (uncommitted): Glow culling by glow-square overlap; window glow in meters with per-building blur; sub-pixel windows area-weighted.
* **Update** (`ff2d267`): Shared per-light helpers for CPU/GPU parity; illumination crash fix for lights with no pool.

## 2026-07-10

* **Update** (`80b51d9`): Illumination map pixel budget 64 to 256 Mpx.
* **Update** (`0a9fe13`, `62508df`, `757db44`): Window extinction, pool knee.

## 2026-07-09

* **Update** (`3038b4e`, `01623bc`): One-row window fallback for one-story houses; residential lit fraction 0.4.

## 2026-07-07

* **Creation** (`2e01547`): Lit windows.

## 2026-07-05

* **Creation** (`8dcc915`): Building mass pass (export passes now 7).

## 2026-07-04

* **Update** (`494abf6`): Shared ground G-buffer; preview performance.

## 2026-07-03

* **Update** (`af34d24`): Illumination map sized to visible ground; vectorized ground tiles and light pass.
* **Update** (`bc88726`): Projection edge fixes at frame borders.

## 2026-06-15

* **Update** (`d170146`): Linear-HDR backend and compositor.

## 2026-06-14

* **Creation**: `investigation/code-health-review.md`.
