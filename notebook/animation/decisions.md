---
type: Decision Record
title: Animation decisions
description: Why heat haze is built as frozen-flow FFT phase screens warped on the GPU.
tags: [animation, heat-haze, decisions]
timestamp: 2026-10-21T00:00:00Z
---

## Terrain depth by horizon scan (2026-12-22, uncommitted)

With `[terrain]` on, the haze depth map traces the terrain the GPU render stands
on, so near hills stop shimmering like the valley floor behind them.

- **One scan per compass direction, not one march per pixel.** Along a
  direction, a ray hits where the steepest ground slope so far reaches its own.
  That maximum only grows, so each pixel is a binary search: about 0.5 s at
  1080p, 2 s at 4K in numpy. Rejected: marching every ray (estimated at tens of
  seconds) and saving depth from the GPU export (`animate` takes any still, and
  the depth would have to travel with it).
- **It sees what the renderer draws**: ground inside the near plane, past the
  far plane or off the grid is skipped, and those pixels are sky.
- **Off is untouched**: no terrain is loaded and the z = 0 code runs as before
  (depth map and warped frame byte-identical).
- `animate` got `--cache-dir`, like the other commands, to find the tiles.

## Pure-numpy FFT phase screens, not aotools

aotools' Cholesky screens took 4.5 s at 1024^2 and 23 s at 2048^2. The FFT
version makes a 4096x720 screen in about 119 ms with the right k^-11/3
spectrum. Source: `investigation/FINDINGS.md`.

## Frozen flow with three layers

A sliding window over a wide screen per layer gives motion without regenerating
noise. Three layers at different scales and winds read better; the
investigation rated it medium confidence and said one layer is acceptable.
Source: FINDINGS.md.

## torch grid_sample on MPS for the warp

Per frame: numpy 17 ms with visible stepping, torch CPU 8.5 ms, MPS 6.7 ms full
pipeline, 1.2 ms with the image preloaded. Cost: torch adds about 250 MB.
An FFT phase-shift warp was a dead end (it only translates globally). Source:
FINDINGS.md.

## Eddies smaller than the frame

If the eddy size exceeds the image, the whole frame bulges instead of
shimmering. Target 3-50 px; over width/4 reads as warping. Layers are explicit
in the TOML. Source: FINDINGS.md.

## Post-process on a finished still

The camera doesn't move during animation, so the base frame is rendered once and
only the cheap warp runs per frame. Source: `docs/animation_design.md`.

## Dead `r0` removed; loop period resolution-invariant (2026-07-07)

Renormalizing each screen to std = weight cancelled `r0`, so it did nothing;
old TOMLs still load. Screens now scale with output width, so `--seamless` loops
at any resolution. Source: `a6c58bd`.
