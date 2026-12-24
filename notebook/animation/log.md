# Animation Log

## 2026-12-23

* **Update** (uncommitted): The GPU city renderer shimmers lights live with these settings ([GPU renderer](../gpu-renderer/decisions.md)). `kolmogorov_screen_fft` and the 1920 px reference width moved to `rendering/phase_screen.py`, so Studio doesn't load torch.

## 2026-12-22

* **Fix** (uncommitted): The haze depth map follows the terrain when `[terrain]` is on (`rendering/terrain_raycast.py`, `compute_depth_map(terrain=...)`), in the CLI and the Animate tab; `animate --cache-dir`. Against the GPU's own depth buffer at 1920x1080 it is within 0.2% for 99% of ground pixels (Rochester's config view, San Bernardino's Studio opening view). Rochester's depth moves by over 1 km on 8.7% of pixels, San Bernardino's on 55%. Terrain off is byte-identical. Tests: `test_terrain_raycast.py`, `test_heat_haze.py`, `test_animate_service.py`, `test_ui_animate_tab.py`, `test_main.py`.

## 2026-07-07

* **Update** (`a6c58bd`): Dead `r0` removed; loop period made resolution-invariant.
* **Update** (`06a22e3`): Helpers moved to `animate_service.py`; Animate tab.

## 2026-07-04

* **Update** (`494abf6`): Shared ground raycast for base frame and haze depth; float32 rays.

## 2026-06-15

* **Creation** (`d170146`): Kolmogorov `heat_haze.py`.

## 2026-05-03

* **Creation** (`fff6f6a`): `docs/animation_design.md` (sine-wave haze, superseded).
