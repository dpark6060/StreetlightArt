---
type: Future Work
title: Studio and tune future work
description: Open feedback, bugs, and ideas for the GPU tuning windows.
tags: [gpu, studio, tune, todo]
timestamp: 2026-10-21T00:00:00Z
---

## Open

- **Live view is brighter than the export.** Studio's window has bigger pixels
  than an 8K export, and 1 px light-core floors make low resolution brighter.
  Tune against Export, not the live view, until this is decided. See
  [GPU renderer decisions](../gpu-renderer/decisions.md).
- **Panel only partly clicked through.** Expect more UI feedback.
- **Undo, Revert and Save As not yet used on screen.** Tested headlessly
  (Revert, Undo of the Revert and of the edit, Save As with the dialog mocked);
  the real macOS dialog has not been opened from Studio (2026-11-29).
- **Save As into another folder copies the look.** The look path resolves
  relative to the new place file, so `<folder>/looks/<look>.toml` is written
  and the original look stays as it was.
- **Panel contents still mostly hand-written.** Every setting is in the menus,
  but only window panels come from `ui(...)` schema metadata. Moving the rest
  needs the light config's min/max pairs as `FloatRange` first.
- **No keyboard shortcuts** (Cmd+S save, Cmd+E export).
- **Panel layout file.** The wgpu ImGui renderer leaves ImGui's default
  `imgui.ini` on, so panel positions and docking should persist in the working
  directory (not verified). It isn't in `.gitignore`.
- **"Lamp brightness" tooltip is wrong.** It says each road *segment* picks a
  value; picks are per road (`road_key`) now (`studio_spec.py`,
  `_LAMP_BRIGHTNESS_TIP`).
- **Ramp colors.** The user wants to adjust the highway-ramp pool in Studio.
- **Baked-for-config-camera items.** Car head/tail facing and the ground disc
  don't follow the orbit camera.
- **Drag frame rate.** Camera moves re-run the light evaluation, about 20 fps.

## Ideas

- "Preview at export brightness" toggle, or reference-pixel core sizing, so the
  live view matches the 8K export.
- Optional save-view-to-TOML and reset key (not requested yet).
- Add/remove pools and palette colors from the panel.
