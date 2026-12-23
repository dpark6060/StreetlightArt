---
type: Future Work
title: CPU renderer future work
description: Known limitations and cleanup for the CPU pass pipeline.
tags: [rendering, cpu, todo]
timestamp: 2026-10-21T00:00:00Z
---

## Open

- **No terrain.** Every pass raycasts to flat z = 0 and roads have no depth
  test, so hills would need a heightfield ray-march (slow at 8K in numpy) and
  road occlusion. Left flat by choice; `render` refuses terrain without `--gpu`.
- **Lights behind buildings still draw** (by choice, see
  [decisions](decisions.md)).
- **At reflectance 0, ground pools still show through buildings**, kept so that 0
  gives the old image ([why](decisions.md)).
- **Devmode doesn't light buildings.** Its pass list
  (`devmode/render_helpers.build_render_passes`) is separate from the export's.
- **Three copies of the ray-ground intersection**: `heat_haze.compute_depth_map`,
  `warp_preview`, `illumination_pass` (code-health review #8).
- **Illumination map resolution** is capped by the 256 Mpx budget and coarsens
  past it.
- **Same 1 px core floor as the GPU**, so CPU brightness also depends on output
  resolution. See [GPU renderer decisions](../gpu-renderer/decisions.md).
- **Code-health review items** (2026-06-14): `_compute_origin` duplication,
  `cmd_preview` god-function, `t.Any` annotations. Not re-checked since.
