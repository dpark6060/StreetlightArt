---
type: Decision Record
title: Studio and tune decisions
description: Why the GPU tuning windows are built the way they are.
tags: [gpu, studio, tune, decisions]
timestamp: 2026-10-21T00:00:00Z
---

## Undo by whole-config snapshots, Revert per panel, non-blocking Save As (2026-11-29, uncommitted)

The user asked for Undo with about 10 changes of history, a Revert button on
every panel that restores the values from when that window opened (the user
confirmed: the settings panel, not Studio launch), and a way to pick the saved
config's name and location.

- **Undo** keeps a full config copy from before each change (about 0.5 ms,
  once per change) plus the change's work tags, and on undo sets the copy's
  fields onto the live `SceneConfig` so the app, `CityView` and the scene keep
  their reference. A change ends on the first frame with edits behind it and no
  ImGui item active, so a slider drag is one change. Rejected: per-field
  old/new diffs (every panel kind would need its own recorder) and replacing
  the config object (three holders to re-point). Undo runs after the frame's
  panels because it replaces the nested objects those entries point at. No
  redo, no keyboard shortcut (not asked).
- **Revert** copies only the panel's own fields from a config copy taken when
  the panel opened, so reverting Pool 0 leaves Pool 1 alone. Each `PanelEntry`
  carries `revert(config, saved)`; section panels find their section in the
  saved config by category/group/title, inspector panels walk the same rows
  the inspector draws. Revert returns work only for values that differed, and
  goes through the same edit path, so it is one undoable change.
- **Save As** uses imgui-bundle's portable-file-dialogs (no new dependency),
  polled with `ready(0)` each frame; a blocking wait would freeze the window
  and draw the macOS beachball. Writing still goes through `write_config`, so
  a layered config splits into place and look files as before. Saving into
  another folder writes a copy of the look there (look paths resolve relative
  to the place file); left as is, same as every other Save As in the app.

## Every Studio setting in menus with floating panels (2026-11-29, uncommitted)

The user asked for an Adobe-style layout: standard dropdown menus, pick a thing
and its settings window pops up. Every former side-panel section is now a menu
item opening a floating panel, with File / View / Window menus and a status
bar, and ImGui docking on so panels can tab together. The hand-written sections
were kept as panel content (their curated ranges, tooltips, range pairs and
"All pools" master semantics) instead of re-annotating every schema field with
`ui(...)`: most of them edit min/max float pairs that the inspector only
understands as `FloatRange`, and converting every light config to ranges is a
large migration. So a `PanelEntry` carries its own draw function: section
panels and inspector panels sit side by side in one menu tree. Rejected:
keeping the side panel alongside the menus (two ways to reach every setting).
No keyboard shortcuts yet. Source: user request 2026-11-29; plan-07 §7.

## Inspector popouts from schema metadata, for new panels (2026-11-29, uncommitted)

New panels (starting with windows) are drawn by a generic inspector that
reflects the dataclass and reads `UiMeta` on each schema field, opened as
popouts from a menu bar. This keeps what the hand-written panel was chosen for
(fitting control, range, tooltip, edit cost) without a second list to keep in
sync. The menu, registry and popouts are the skeleton of the planned program
(menus per object kind, pick a type, its config pops out, several at once);
the old left panel stays until its sections move over. Windows left the old
panel and the pygame devmode. Rejected: pure type reflection (the reason the
panel below was hand-written). Source: plan-07 §6-7.

## Hand-written Studio panel, not reflected from the schema (2026-10-18)

Each field gets a control that fits it (Kelvin slider with swatch, min/max range
slider, color-pool editor), a sensible drag range, and a tooltip that says what
it does to the picture. Reflection (the devmode approach) gives every float the
same slider and no explanation. Cost: new config fields must be added to
`studio_spec.py` by hand. Source: plan-06 §5, `studio_spec.py` docstring.

## Master sections write only the edited field (2026-10-18)

A "(master)" edit copies just that one field to every pool of the class. The
other fields keep their per-pool values, so an authored sodium/LED mix survives
a master brightness change. Mixed values show as "mixed". Source: plan-06 §5,
`studio_controls.py`.

## Work tags route edits to the cheapest redo (2026-10-18)

Re-placing lights takes about 3 s and rebuilding geometry about 4 s. Tagging
each field lets most edits (render uniforms, light re-eval) stay interactive,
and debounces the slow ones. Source: `studio_spec.py` docstring.

## Orbit camera, but no reset key and no save-view (2026-10-18)

Plan-06 started Studio as static-camera. Orbit was added on request, starting
from the config camera (`OrbitCamera.from_camera`). The user asked only for pan,
rotate and zoom, so there is no reset key and the view is never written to TOML.
Export renders the orbit view, not the config camera. Source: session handoff
2026-10-18.

## `tune` kept as the close-up view (2026-10-18)

Studio shows the city; `tune` shows one fixture at human scale with a car and a
person for scale. Lights are built with the real factory functions, so 2D,
`tune` and Studio read the same config fields. Source: plan-05 §2, §5.
