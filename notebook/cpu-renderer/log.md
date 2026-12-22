# CPU Renderer Log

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
