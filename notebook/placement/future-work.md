---
type: Future Work
title: Placement future work
description: Open issues and ideas for light and building placement.
tags: [placement, todo]
timestamp: 2026-10-21T00:00:00Z
---

## Open

- **Landmarks aren't floodlit.** The Space Needle has its shape but is black but for
  a few office windows on its core; the real one is lit white. Nothing in the
  config or shaders lights a building's walls from below.
- **Signs and wall lights ignore the skyline.** They stand on the OSM footprint,
  so some float just off a real building's wall or sit inside it.
- **Some model roofs are domes and slopes with no windows below them.** Slanted
  walls count as roof, so a leaning facade stays dark.
- **A mall's outer parking is dark or a yard.** A loop road cuts it off from the
  building, and a block without a building never gets a lot, even where OSM has
  parking aisles in it.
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
