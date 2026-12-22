---
type: Future Work
title: Animation future work
description: Open bugs and ideas for heat-haze animation.
tags: [animation, todo]
timestamp: 2026-10-21T00:00:00Z
---

## Open

- **Heat-haze depth ignores terrain.** `compute_depth_map` raycasts flat z = 0,
  so over a terrain render near hills shimmer like far valley floor. Needs a
  terrain-aware depth map (a one-time heightfield march at video size, or depth
  saved by the GPU export).

- **`--duration` help text is wrong.** It says "2 cycles of the slowest haze
  layer"; the code uses one loop period, minimum 4 s (`main.py`,
  `animate_service.default_video_duration`).
- **Sky masking.** Sky pixels get distortion, so stars shimmer. Masking them for
  stable stars is an unresolved art choice (FINDINGS.md).
- **No GPU path.** Heat haze runs only on CPU-rendered stills; the GPU city
  renderer has no animation (plan-06 §1).

## Ideas

- Moving cars (Feature 2 in `docs/animation_design.md`), never built.
- Keep phase screens on the device to drop the per-frame host-to-device copies.
- Check whether `aotools`, `numba` and `llvmlite` from the investigation are
  still installed (FINDINGS.md says uninstall).
