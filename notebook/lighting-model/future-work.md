---
type: Future Work
title: Lighting model future work
description: Known physics gaps and ideas for the lighting model.
tags: [lighting, todo]
timestamp: 2026-10-21T00:00:00Z
---

## Open

- **Sub-pixel cores.** The 1 px core floor makes total light depend on output
  resolution, by design for the pin-prick look. Open decision in
  [GPU renderer decisions](../gpu-renderer/decisions.md).
- **No occlusion of light by buildings** in the CPU path (the GPU depth-tests
  light centers). The user chose to leave the CPU as is.
- **Signs and storefronts don't light the walls they hang on**, and buildings
  cast no shadows on each other.
- **Windows have no ground spill** (house-windows spec, out of scope).
- **Window style defaults are untuned starting values** (plan-07 §3). Tune in
  Studio against `reference_photos/san-francisco_ferry_*.jpg`.
- **Residential windows light one at a time.** Homes lighting 2-4 windows
  together per unit (Telegraph Hill photo) was deferred by the user.
- **No style inheritance.** A height sub-style copies its parent's whole table.
- **No inverse-square on cores**; only exponential extinction.
- **`glow_falloff_steepness` docstring is inverted** (higher is wider).
- **Heat haze is physically marginal at night**; kept as an art choice
  (physics review).

## Ideas

- Bloom on the HDR buffer to merge dense light fields (parking lots,
  downtown) into soft clouds like the May CPU look.
- Minimum on-screen size or point-emitter fallback for distant windows.
- Separate sky and ground haze strengths.
