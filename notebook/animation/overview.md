---
type: Component Overview
title: Animation
description: Kolmogorov heat-haze shimmer animated over a finished still, live or recorded to MP4.
tags: [animation, heat-haze]
timestamp: 2026-10-21T00:00:00Z
---

## What it is

`animate` warps a previously rendered still (default `output/render.png`) with
multi-layer heat haze. It either opens a pygame window or, with `--record`,
writes an MP4 through imageio/ffmpeg, optionally looping seamlessly with a
crossfade tail. Requires `[heat_haze] enabled = true`.

## How it works

- **Phase screens** (`rendering/heat_haze.py`): pure-numpy FFT noise with a Von
  Karman spectrum (k^-11/3), one screen per layer, each renormalized to
  std = layer weight.
- **Frozen flow**: each layer slides across its wide screen at its own wind
  speed (Taylor hypothesis). Three layers at different eddy sizes by default.
- **Depth scaling**: displacement grows with ground distance,
  `(clip(depth) / max_distance_m)^distance_exponent`. The depth map is rebuilt
  from the config camera at the output size, against the terrain when
  `[terrain]` is on (`rendering/terrain_raycast.py`) and flat ground when it is
  off. The sky gets `sky_distance_factor`.
- **Warp**: `torch.nn.functional.grid_sample` bilinear on MPS, falling back to
  any torch device (`select_torch_device`). The base frame stays on the device.
- **Looping**: screens scale with `width / 1920`; `loop_period_s()` comes from
  the effective screens and winds, and the default record duration is one loop
  period (at least 4 s).

Helpers shared by the CLI and the Animate tab live in
`rendering/animate_service.py`.

## Related

- [Decisions](decisions.md), [future work](future-work.md), [log](log.md)
- `docs/commands/animate.md` (tuning recipes), `docs/heat_haze.html`, `investigation/FINDINGS.md`
