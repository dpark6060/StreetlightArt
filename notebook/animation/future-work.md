---
type: Future Work
title: Animation future work
description: Open bugs and ideas for heat-haze animation.
tags: [animation, todo]
timestamp: 2026-10-21T00:00:00Z
---

## Open

- **Haze depth inside a hill.** When the config camera is underground (San
  Bernardino's, by 4.7 m), the GPU render shows the inside of the hillside and
  the depth map disagrees with it by over 5% on 19% of the frame (32% of ground
  pixels; median 124 m traced, 212 m drawn). 99.85% of those pixels are
  near-black (level 10 of 255 or less), so little of the wrong shimmer can show.
  Raising the camera above the ground avoids it.
- **Haze depth has no buildings.** Terrain or flat, a building's pixels get the
  distance of the ground behind them.
- **`--duration` help text is wrong.** It says "2 cycles of the slowest haze
  layer"; the code uses one loop period, minimum 4 s (`main.py`,
  `animate_service.default_video_duration`).
- **Sky masking.** Sky pixels get distortion, so stars shimmer. Masking them for
  stable stars is an unresolved art choice (FINDINGS.md).
- **No GPU video.** Studio shimmers lights live, but `animate` still warps a
  finished still and nothing records the GPU view.
- **`--seamless` relies on its crossfade.** `HazeField.loop_period_s` returns
  682.67 s for the default layers; the real period is 4096 s.

## Ideas

- Moving cars in recorded video. They drive live in Studio only.
- Keep phase screens on the device to drop the per-frame host-to-device copies.
- Check whether `aotools`, `numba` and `llvmlite` from the investigation are
  still installed (FINDINGS.md says uninstall).
