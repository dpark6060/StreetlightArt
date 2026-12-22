---
type: Future Work
title: UI and devmode future work
description: Known bugs and gaps in the tabbed UI, preview and devmode.
tags: [ui, devmode, todo]
timestamp: 2026-10-21T00:00:00Z
---

## Open

- **`preview --no-lights` does nothing.** `cmd_preview` never reads it, and the
  warp preview never draws lights anyway; P always runs the full lit export.
- **Preview HUD "Segments" is always 0** (`render_hud(..., 0, ...)` hard-coded).
- **No ramp row in the synthetic scene**, so ramp pool edits only show with real
  tiles on (or in `tune`/Studio).
- **Pool add/remove is TOML-only** in the devmode panel.
- **Plans 02 and 04 are stale** on row counts (they predate the parking cluster
  rows).
- **Devmode Save rewrites the shared look file**, so edits affect every city on
  that look.
