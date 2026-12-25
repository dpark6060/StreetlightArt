---
type: Component Overview
title: Studio and tune
description: The two GPU tuning windows - Studio for the whole city, tune for a single human-scale street.
tags: [gpu, studio, tune, ui]
timestamp: 2026-10-21T00:00:00Z
---

## What they are

Both are wgpu windows (rendercanvas + glfw) with a Dear ImGui panel. They edit
the in-memory config and write it only on Save, through `write_config`, which
splits values back into the place and look files
([config](../config/overview.md)). Neither is a tab of the pygame `ui`.

- **`studio`** (`gpu/studio_app.py`): the whole city on the
  [GPU renderer](../gpu-renderer/overview.md), starting at the config camera.
  Drag orbits, shift+drag pans, scroll zooms (limits 2x near to far/2). Over
  terrain the pivot is on the ground and the eye stays above it
  (`OrbitCamera.set_terrain`, called on open and after each geometry rebuild).
  Export
  renders the current orbit view at the `--quality` preset to
  `output/<region>_studio_<timestamp>.png`.
- **`tune`** (`gpu/tune_app.py`): a human-scale scene, an E-W road, an 8x6 m
  shop with lit windows, sign and storefronts, a 4.7 m car, a 1.75 m person,
  and 4 poles at the selected fixture's sampled spacing
  (`gpu/tuning_scene.py`). Picking a streetlight pool or parking mounts it on the
  poles. R resets the view.

## Studio menus and settings panels

All of Studio's settings are in an Adobe-style main menu bar: File (Save,
Save As, Export, Export Video), Edit (Undo), Streetlights, Commercial, Cars, Buildings,
Ground, Scene, View (view quality, Match export brightness), Window (close all
panels), plus a status bar along the bottom (status, fps, view quality, camera
hint). There is no side panel.

The File and Edit items have shortcuts, shown beside them: Cmd+S Save,
Cmd+Shift+S Save As, Cmd+E Export, Cmd+Shift+E Export Video, Cmd+Z Undo (Ctrl off macOS). Each item is a
`MenuAction` (`gpu/ui/shortcuts.py`): label, keys, enabled flag and function.
`StudioApp` builds them every frame, `draw_action_menu` draws them, and
`get_shortcut_actions` reports the ones whose keys were pressed, skipping
disabled ones. Picked actions run after the frame's panels are drawn. A chord
an active text field uses (Cmd+Z) stays with the field.

View > Match export brightness (off by default) draws the live view with the
light level of an export at the `--quality` size, by passing that width to
`CityView.draw` ([GPU renderer](../gpu-renderer/overview.md)). It is session
state like view quality: not saved, not an undo step, and Export is unchanged.

View > Shimmer (off by default, session state too) passes a running clock to
`CityView.draw` as `shimmer_time`. Its settings are the Scene > Shimmer panels,
which edit `[heat_haze]`, so they also change `animate`.

View > Moving cars (off by default, session state too) adds up the distance each
traffic class has driven and passes it as `car_travel`; None parks the cars where
they were placed. Its settings are the Cars > Traffic panels.

View > Moving weather (on by default, session state too) runs `LiveWeather`: how
far wind, rain, snow and clouds have moved, when lightning strikes, and its
thunder. Off, the weather holds still and shows the flash an export would. Its
settings are the Weather menu's panels, which edit `[weather]` in the place file.

View > Moving water (off by default, session state too) passes a running clock to
`CityView.draw` as `water_time`, and Export takes the same moment. Its settings are
the Ground > Water panel, which edits `[water]` in the look.

`_draw_city` lists everything the picture depends on and draws only when that changed;
`LivePicture` keeps the last picture and copies it to the window under the panels.
Edits and finished jobs count through `_revision`. View > Faster while moving (off by
default, session state too) draws a lighter picture until 0.25 s after the last change.

File > Export Video opens `VideoPanel` (`gpu/video_panel.py`): length in wave periods
(seconds without waves), cars and clouds moving or still, their fades, size, frame rate.
`VideoLoop` (`gpu/video_loop.py`) plans every frame as one to four `CityMoment`s and
their shares; `VideoRecorder` (`gpu/video_recorder.py`) renders one frame per window
frame through `CityView.render_moment`, mixes them and writes the MP4, or a lossless FFV1 `.mkv`. Meanwhile
`_draw_frame` and `_draw_ui` do nothing else ([decisions](decisions.md)).

Undo (`gpu/ui/history.py`) keeps the last 10 changes, each a full config copy
from before a press-to-release gesture plus its work tags; undo restores the
copy's fields onto the live config and re-routes those work tags. Each panel's
Revert button copies that panel's fields back from a config copy taken when it
opened (`PanelEntry.revert`), as one undoable change. Save As
(`gpu/ui/save_dialog.py`) shows a native dialog polled each frame; the picked
path becomes the Save target.

Each settings item is a `PanelEntry` (`gpu/ui/registry.py`): a menu path, a
label, and a function that draws the panel for a config and returns its edits'
work tags. `gpu/studio_menus.py` is Studio's catalog: one entry per
`studio_spec` section (menu path `category > group`, e.g.
`Streetlights > Highway`, label `All pools` / `Unlit share` / `Pool N`), plus
inspector entries for `Ground > Terrain` and `Buildings > Windows` (globals
and one per `[windows.styles]` key). Entries are rebuilt every frame from the live config.
`PopoutManager` (`gpu/ui/popouts.py`) draws the entries' menus inside the menu
bar Studio opens, toggles panels, and draws each open panel as a floating
window; several can be open, and ImGui docking is on so they tab together.
Inspector panels use `draw_inspector` (`gpu/ui/inspector.py`), which reads each
field's `UiMeta` (`config/ui_meta.py`); section panels use
`studio_controls.draw_field`. Widgets live once in `gpu/ui/widgets.py`.
Nothing in `gpu/ui` imports Studio; `tune`'s Building tab uses the same
inspector.

## Studio settings sections

`gpu/studio_spec.py` is a hand-written list of sections and fields. Every field
has a control kind, a drag range, a tooltip, and a **work tag** saying what an
edit has to redo (tags defined once in `config/ui_meta.py`):

| Work | Cost | Examples |
| --- | --- | --- |
| MOTION | none, only the live clock or sound | cloud time lapse, lightning frequency, thunder volume |
| RENDER | next frame | grade, knee, haze, window glow/fade, glow shape, building reflectance |
| LIGHTS | LightTable re-eval, about 40 ms | lamp color/brightness, pool strength, beam angle |
| WINDOWS | WindowTable re-eval and upload, about 50 ms for 328k buildings | every window style field |
| PLACEMENT | background re-place, about 3 s | spacing, sides, pool weights, palettes, car density |
| GEOMETRY | background rebuild, about 4 s | wall/roof/ground/road colors |

Placement and geometry jobs are debounced 0.35 s and run one at a time; the last
frame stays up meanwhile. Streetlight classes with several pools get an
"All pools" section: an edit writes only that field to every pool. Fields the GPU
ignores or that are baked at scene build are listed in `STALE_OR_SCENE_FIELDS`
and left out.

`tune` otherwise reuses the devmode catalog and slider ranges
(`devmode/light_catalog.py`, `devmode/field_meta.py`) via `gpu/field_editor.py`.

## Related

- [Decisions](decisions.md), [future work](future-work.md), [log](log.md)
- User docs: `docs/commands/studio.md`, `docs/commands/tune.md`
- Plans: `investigation/plan-05-gpu-tuning-scene.md`, `investigation/plan-06-gpu-studio.md`,
  `investigation/plan-07-window-styles.md` (§6-7: inspector, and the menu-bar program it leads to)
