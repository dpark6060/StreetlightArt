---
type: Decision Record
title: CPU renderer decisions
description: Structural choices in the CPU pass pipeline.
tags: [rendering, cpu, decisions]
timestamp: 2026-10-21T00:00:00Z
---

## Passes never clamp; one compositor encodes (2026-06-15)

Light passes accumulate unclamped linear light; only the compositor applies
exposure, tone map and sRGB. See
[lighting model decisions](../lighting-model/decisions.md).

## Opaque surfaces in sRGB, light in linear (2026-07-05)

Buildings draw into the sRGB substrate; windows and all other emitters go into
the linear buffer. Source: `8dcc915`, `2e01547`.

## One shared ground G-buffer per frame (2026-07-04)

Illumination, atmosphere and the preview haze depth all need the per-pixel ray
to the ground; it's computed once and shared. Source: `494abf6`.

## Illumination map sized to visible ground (2026-07-03)

The map used to cover the whole road bounding box (about a 6 GB allocation at
8K) and one oversized light padded it by about 1 km. It now covers the visible
ground with a pixel budget (raised from 64 to 256 Mpx on 2026-07-10) that
coarsens when exceeded. Source: `af34d24`, `80b51d9`, plan-03.

## Sub-pixel windows conserve light (2026-10-18, uncommitted)

Windows smaller than a pixel add `brightness * projected area`, and window glow
is in meters, blurred per building over its screen box instead of the whole
frame. Source: `building_pass.py` diff.

## Building light from an id image; ground pools masked (2026-12-22, uncommitted)

- **An id image, not a depth buffer.** Buildings are drawn far to near without
  depth. Drawing the same polygons again as face numbers gives exactly the
  occlusion of the picture.
- **Ground pools stop showing through buildings, only above 0.** This pass always
  painted pools on whatever building stood in front, and light on the walls would
  have added to that. At 0 the old image had to stay exact, so the leak is still
  there. The picture jumps between 0 and just above it.
- **Pixels and lights are paired through a 15 m grid**, in chunks of 2 million
  pairs, which bounds the memory.

## CPU path doesn't occlude lights behind buildings

The user chose to leave this to the GPU renderer, which depth-tests light
centers. Source: session handoff 2026-10-18.
