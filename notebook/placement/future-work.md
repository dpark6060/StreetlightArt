---
type: Future Work
title: Placement future work
description: Open issues and ideas for light and building placement.
tags: [placement, todo]
timestamp: 2026-10-21T00:00:00Z
---

## Open

- **Unnamed roads still vary mid-road.** About 96% of ramps have no `ref` or
  `name`, so they pick fixtures per segment. Could key ramps by their connected
  highway.
- **Dim after dedupe.** Dropping reverse-duplicate edges halved two-way street
  lights; residential and collector spacing likely need re-tightening.
- **Building coverage is uneven.** Footprints exist only where OSM has them or
  where the house-lot generator fills residential zones, so some neighborhoods
  are dense dark blocks and others empty.
- **`RoadType.MINOR` uses the residential fixture pool** (no pool of its own).
- **Buildings don't block light**, and windows don't spill onto the ground.
