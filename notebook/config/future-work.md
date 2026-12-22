---
type: Future Work
title: Config future work
description: Stale fields, doc bugs, and follow-ups for the config.
tags: [config, todo]
timestamp: 2026-10-21T00:00:00Z
---

## Open

- **Unused fields still in the schema**: `atmosphere.illumination_min_radius`,
  `zones.house.setback`, `quality.ground_tile_resolution`. Nothing reads them
  (`STALE_OR_SCENE_FIELDS` in `gpu/studio_spec.py`). Candidates for removal.
- **`glow_falloff_steepness` docstring is inverted.** It says higher gives a
  sharper core; the code makes sigma `radius / 2 * steepness`, so higher is
  wider (`rendering/light_pass.py`, `_accumulate_glow`).
- **Rochester still uses the old look.** Decide whether it should move to
  `night_v2` or whether `night_v2` should replace `night`.
- **Ramp road style.** `RoadStyleConfig` has no `highway_ramp` entry, so ramps
  reuse the highway road style.
- **Spacing re-tightening.** Colors felt dim after the road dedupe halved
  two-way street lights; residential and collector spacing likely need tightening
  (session handoff 2026-10-18).
