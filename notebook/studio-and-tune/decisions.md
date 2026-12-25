---
type: Decision Record
title: Studio and tune decisions
description: Why the GPU tuning windows are built the way they are.
tags: [gpu, studio, tune, decisions]
timestamp: 2026-10-21T00:00:00Z
---

## A video loops with the waves (2026-12-25, uncommitted)

The user asked for a video that loops perfectly, as long as a chosen number of wave
periods (`gpu/video_loop.VideoLoop`).

- **Rain and snow restart one by one.** The user asked for them to repeat with the
  waves. Each particle goes back by what one loop moved it, at its own moment, faded
  out for 0.4 s either side. Rejected: rounding speeds to whole boxes per loop. Snow
  falls 22 m in 20 s through a 30 m box, so slow flakes would have hung in the air.
- **Cars and clouds fade, by the user's design.** The last frames fade into where they
  would have been before the start (time below 0), and the last frame is wholly that,
  one frame before the first. The user expected cars to need less time than clouds, so
  each has its own length. The water's calm patches come around after 8 km, so they
  fade with the clouds. Rejected: laying out traffic that repeats once per loop, which
  puts cars elsewhere than the stills have them.
- **A fade mixes finished pictures, as light.** Whatever is the same in all of them stays
  the same to the bit, no shader had to change, and 1, 2 or 4 renders cover any overlap
  of the two fades.
- **Shimmer winds and gusts are rounded** to whole noise tiles and whole waves per loop.
- **Lightning is drawn ahead** (`scene/storm.StormLoop`), so no flash crosses the seam,
  and one that is on flashes at least once.
- **One frame per window frame, everything else locked.** The window stays alive for
  Cancel, and no edit, background job or skyline can change the city mid-video.

No sound in the file: the user approved leaving it out.

**Lossless instead of uncompressed.** The user asked for uncompressed video. FFV1 in an
`.mkv` keeps every pixel too, at 0.67 GB instead of 3.7 GB for 20 rainy seconds at
1920x1080, and writing it takes about as long as the MP4. It stores RGB (`bgr0`), because
YUV would round colors. Rejected: ProRes 4444, which QuickTime opens, but it was bigger
(about 0.87 GB) and not exact (45 dB).

## A vibe is data in one list (2026-12-24, uncommitted)

The user plans many vibes and asked for a clearly defined class. `Vibe`
(`config/vibes.py`) is a frozen dataclass: name, description, song, starting
settings. The menu, panels, song, defaults and export loop over `VIBES`.
Rejected: a base class with a subclass per vibe, because vibes differ only in
values; and a `SceneConfig` field per vibe, because each new one then touches the
schema. A vibe that needs its own shader would get a field naming it.

Day and night are two configs (`DayConfig`, `NightConfig`), so tuning one sky
can't change the other. The light filter, windows and picture settings are
shared by both. `is_night` is saved with the look; the On switch still isn't.

## A vibe's settings are saved, its switch is not (2026-12-23, uncommitted)

The user asked for a Vibe menu that opens Cyberpunk as a panel with settings.
The settings are config (`[vibes.<name>]`, in the look), so the inspector, Undo,
Revert and Save work on them as on any other panel. The On switch stays session
only, like Shimmer and Moving cars, so a saved look never opens in neon.

## The orbit stands on the terrain (2026-12-22, uncommitted)

The pivot used to stay at the config target's height, so a pan or zoom could
put the camera inside a hill.

- **The pivot is the ground at the center of the view.** On open, the line of
  sight is traced to the terrain and the pivot moves there. The eye and the
  direction don't change, so the opening view is still the config camera. The
  config target itself is no good as a pivot: Rochester's is 655 m under the
  ground, San Bernardino's 20 m. If the center is sky, or the ground there is
  outside the zoom limits, the target stays the pivot.
- **Pans add the change in ground height** under the pivot.
- **The eye stays 6 ft above the ground** (since 2026-12-24; before, one
  near-plane distance, 50 to 100 m, because the near plane cuts away the ground
  below a lower eye). Now `to_camera` moves the near plane in to half the height
  above the ground. The eye is raised only while over the hill; the orbit's own angles are kept.
  A config camera above ground but lower than that opens where it is; its
  clearance then grows with the height it reaches, up to those 6 ft, and never shrinks, so the first drag doesn't jump. (First version
  kept the low clearance all session, found in review.)
- **An underground config camera is lifted** by the same rule, still aimed at
  its target. San Bernardino's is 4.7 m under, so Studio opens 6.5 m higher than
  `render --gpu` draws.
- **Tilt is free in Studio** (`can_look_up`), over flat ground too. The old 2
  degree limit kept a camera 10 km from what it looks at 350 m up. An orbit can't
  look above the horizon, because the camera would swing under the ground, so
  past level a drag turns the camera where it stands and the pivot becomes a
  point in the air. The Tilt slider always turns in place; it used to swing the
  camera, which changed its altitude. `tune` keeps the 2 degrees and no height
  limit.
- **After a geometry rebuild** (terrain toggled or exaggerated) the same rule
  runs again from the current view. Turning terrain off also keeps the displayed
  view, including any height a hill was adding.

## Shortcuts are the menu items, not a second path (2026-12-22, uncommitted)

Cmd+S, Cmd+Shift+S, Cmd+E and Cmd+Z run Save, Save As, Export and Undo.

- **One definition per item.** A `MenuAction` (`gpu/ui/shortcuts.py`) holds the
  label, the keys, the enabled flag and the function. The menu draws it and the
  key check reads it, so the keys can't do what a greyed-out item wouldn't
  (Save with no config file, Save As while its dialog is up, Undo with nothing
  to undo). No item is disabled by a running background job today; if one
  becomes so, its keys follow. Rejected: a key handler beside the menu code
  (two copies of every enabled rule).
- **Picked actions run after the panels**, where Undo already ran, because
  Undo replaces the objects the frame's panels point at. Save and Export moved
  there with it and now see the frame's edits.
- **Cmd is ImGui's Ctrl on macOS.** rendercanvas reports Cmd as "Meta", the
  wgpu ImGui backend sends that as the Super key, and Dear ImGui swaps Super
  and Ctrl when `io.config_mac_osx_behaviors` is on (its default on macOS).
  So the chord is `Key.mod_ctrl | key` on every platform: Cmd on a Mac, Ctrl
  elsewhere, and Ctrl+S on a Mac does nothing. Checked against the installed
  libraries with key events in a headless ImGui context, not on screen.
- **Typing keeps its own keys.** Shortcuts go through `imgui.shortcut` with a
  global route, which loses to an active item that uses the same chord. Cmd+Z
  in an active text field undoes the typing and Studio's Undo doesn't run.
  Cmd+S and Cmd+E still work while typing (a text field has no use for them),
  as they do in other Mac apps. Rejected: turning every shortcut off while a
  text field is active (Cmd+S would do nothing with no sign why), and reading
  the keys directly (fires Studio's Undo on top of the field's).
- A route has to be claimed the frame before the keys go down, so every
  action is asked about every frame, enabled or not.
- No redo, and no shortcuts for panels or the View menu (not asked).

## "Match export brightness" is view state (2026-12-22, uncommitted)

The live view is brighter than the export, and which look is right is still the
user's open call ([GPU renderer decisions](../gpu-renderer/decisions.md)). The
toggle doesn't settle it: off (the default) the live view is what it was; on,
it takes the export's light level so a look can be judged without exporting.
It is a field on `StudioApp`, never in the config: Save doesn't write it and
Undo doesn't see it. Export and `render --gpu` are the same pixels either way.
How the match is done is in the GPU renderer decisions.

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
  redo. (Cmd+Z came on 2026-12-22, above.)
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
Source: user request 2026-11-29; plan-07 §7.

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
