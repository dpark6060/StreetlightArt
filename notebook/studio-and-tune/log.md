# Studio and Tune Log

## 2026-12-25

* **Update** (uncommitted): Scene > Moon, Scene > Grade and sky > Real sky, and Speed and Direction for rain and snow ([decisions](../gpu-renderer/decisions.md)). Tests: `test_studio_menus.py`, `test_look_settings.py`.
* **Update** (uncommitted): Export Video has a Lossless format: FFV1 in an `.mkv`, every pixel as rendered ([decisions](decisions.md)). Tests: `test_video_gpu.py`, `test_video_panel.py`, `test_studio_app.py`.
* **Creation** (uncommitted): File > Export Video (Cmd+Shift+E): an MP4 of the view that loops with the waves, with fades for cars and clouds ([decisions](decisions.md)). `city_fall.wgsl` can restart particles; stills with rain, snow and clouds are pixel-identical to before. Tests: `test_video_loop.py`, `test_video_gpu.py`, `test_video_panel.py`, `test_studio_app.py`, `test_storm.py`, `test_weather_motion.py`.

## 2026-12-24

* **Update** (uncommitted): View > While moving > Sharpness, 1 by default, session only: sharpens the enlarged picture ([decisions](../gpu-renderer/decisions.md)). Tests: `test_live_picture.py`, `test_studio_app.py`.
* **Update** (uncommitted): View > While moving > Flipped brightness, 0.7 by default, session only ([decisions](../gpu-renderer/decisions.md)). Tests: `test_studio_app.py`, `test_live_picture.py`, `test_water_frame.py`.
* **Update** (uncommitted): View > Faster while moving and View > While moving (session only, off by default; `gpu/live_picture.py`, [decisions](../gpu-renderer/decisions.md)) replace the Fast buildings checkbox. Studio keeps the last picture while nothing changes. Tests: `test_studio_app.py`, `test_live_picture.py`.
* **Update** (uncommitted): Ground > Water has a Fast buildings checkbox.
* **Creation** (uncommitted): Ground > Water and View > Moving water (off by default, session only). The status bar says when the water's outlines couldn't be downloaded. Tests: `test_studio_app.py`, `test_studio_menus.py`.
* **Creation** (uncommitted): Weather menu and View > Moving weather (on by default, session only). `gpu/live_weather.LiveWeather` runs the clock, the storm and the thunder (`gpu/thunder_player.py`; sounds synthesized by `tools/write_thunder.py`). New work tag MOTION, for settings that only act on movement or sound. Tests: `test_studio_app.py`, `test_live_weather.py`, `test_thunder_player.py`.
* **Update** (uncommitted): Settings a vibe replaces are grayed out while one is on, and their tooltips say where the vibe's own are (`vibe_note` in `UiMeta` and `Field`). A vibe's panel lost Building outlines; the outline color is in its Light filter. Tests: `test_studio_menus.py`, `test_look_settings.py`.
* **Update** (uncommitted): Every vibe is a `Vibe` in `config/vibes.py` ([decisions](decisions.md)) and has a Night switch. `SongPlayer` moved to `gpu/song_player.py`. Tests: `test_vibes.py`, `test_song_player.py`, `test_studio_app.py`.
* **Update** (uncommitted): Studio's camera comes down to 6 ft and tilts freely, up to the sky too ([decisions](decisions.md)); the Camera panel shows meters from the ground beside the altitude. Tests: `test_orbit_camera.py`, `test_camera_panel.py`.
* **Update** (uncommitted): Progress bars in the status bar for background work (`draw_progress` in `gpu/ui/widgets.py`). `Skyline.load_models` and `load_lidar` take an `on_progress` callback; `SkylineLoader.progress` holds the current step and `error` a failure (they replace `status`). Not covered: Export and startup, which block the window. Tests: `test_skyline.py`, `test_studio_app.py`, `test_ui_widgets.py`.
* **Update** (uncommitted): Buildings > Skyline has Only taller than. Changing it rebuilds from what is already loaded.

## 2026-12-23

* **Creation** (uncommitted): View > Vibe has two looks, one at a time. The first is renamed Vaporwave (`[vaporwave]`); the new Cyberpunk has its own song, Night Grid, synthesized by `tools/write_night_grid.py`.
* **Creation** (uncommitted): View > Camera (`gpu/camera_panel.py`): live coordinates, altitude, heading, tilt and field of view, editable. `OrbitCamera` gained the moves behind them. Tests: `test_camera_panel.py`, `test_orbit_camera.py`.
* **Creation** (uncommitted): View > Vibe > Cyberpunk is a panel: an On switch and the look's settings, with Undo, Revert and Save ([decisions](decisions.md)). Buildings > Skyline, loaded in the background as the view moves (`gpu/skyline_loader.py`). Tests: `test_studio_app.py`, `test_studio_menus.py`, `test_skyline.py`.
* **Creation** (uncommitted): View > Cyberpunk (off by default, session only) with a looping song (`gpu/cyberpunk.SongPlayer`, pygame's mixer). Export follows it. Tests: `test_studio_app.py`, `test_cyberpunk.py`.
* **Creation** (uncommitted): Commercial > Parking lots has Lots per building, Buildings with parking, Lot size, Poles around the edge, the three Rest weights and Yard light spacing.
* **Creation** (uncommitted): Streetlight panels have Stretch along road, Intersection boost and Poles at intersections. `tune` aims its street poles at the road too.
* **Creation** (uncommitted): View > Moving cars (off by default, session only) and Cars > Traffic > Density, Speed, Gaps, one control per road class. Shimmer gained Speed, Start distance and per-layer Swirl size; Amount goes to 10 px. Tests: `test_studio_app.py`, `test_studio_spec.py`.
* **Creation** (uncommitted): View > Shimmer (off by default, session only) and Scene > Shimmer panels (All layers, then one per layer) over `[heat_haze]`. Tests: `test_studio_app.py`.

## 2026-12-22

* **Creation** (uncommitted): Buildings > Surface panel with one Reflectance slider; edits only re-render. Tests: `test_studio_menus.py`.
* **Fix** (uncommitted): Studio's orbit follows the terrain (`OrbitCamera.set_terrain`): pivot on the ground, pans follow it, eye kept above it. 3,000 random pans, orbits and zooms: San Bernardino's eye was underground after 1,187 of them before and 0 now, Rochester's 1,338 and 0. Flat scenes and `tune` are unchanged. Tests: `test_orbit_camera.py`, `test_studio_app.py`.
* **Fix** (uncommitted): Two review findings in the terrain orbit. A low opening camera no longer turns the near-plane clearance off for the session (San Bernardino raised 6 m, 3,000 random moves: 288 ended closer than near before, 0 now), and turning terrain off no longer drops an eye a hill was holding up (1,500 random states: 193 would jump over 1 m, up to 414 m, without the fix; none do now).
* **Investigation**: `tune` crashes on its first frame; see [future work](future-work.md).
* **Creation** (uncommitted): Studio keyboard shortcuts for the File and Edit items: Cmd+S Save, Cmd+Shift+S Save As, Cmd+E Export, Cmd+Z Undo, shown beside each item. New `gpu/ui/shortcuts.py` (`Shortcut`, `MenuAction`, `draw_action_menu`, `get_shortcut_actions`); `StudioApp` builds its File and Edit items as `MenuAction`s each frame, so the keys share the item's enabled state. Tests: `test_ui_shortcuts.py`, `test_studio_app.py` (real headless ImGui frames).
* **Creation** (uncommitted): View > Match export brightness (off by default, session only): the live view takes the light level of an export at the `--quality` size. `StudioApp` passes the export width to `CityView.draw` as `reference_width`. The status bar shows "export brightness" while it is on.

## 2026-11-29

* **Creation** (uncommitted): Ground > Terrain panel (inspector over `[terrain]`); terrain edits rebuild geometry in the background with `scene_loader.load_terrain` (cached after the first download). `run_studio` takes the cache dir.
* **Creation** (uncommitted): Studio Edit > Undo (last 10 changes; `gpu/ui/history.py` `EditHistory`), a Revert button on every settings panel (back to the values when that panel opened; `PanelEntry.revert`, `revert_inspector`, `revert_section`), and File > Save As... (native macOS dialog polled each frame; `gpu/ui/save_dialog.py`). Save As target becomes the Save target.
* **Update** (uncommitted): All Studio settings moved to the menu bar: File, Streetlights (submenu per road class: All pools / Unlit share / Pool N), Commercial, Cars, Buildings, Ground, Scene, View, Window; each item opens a floating, dockable settings panel. Side panel removed; status bar along the bottom. New `gpu/studio_menus.py`; `PanelEntry` now carries a draw function; `PopoutManager` split into `draw_menus` / `draw_windows` / `close_all`; `Section.group`. "(master)" sections renamed "All pools"; a class with one pool and an unlit share no longer gets an empty master.

* **Creation** (uncommitted): `gpu/ui/` (widgets, inspector, registry, popouts); Studio menu bar `Buildings > Windows` with popouts per window style; `WINDOWS` work tier (`CityView.refresh_windows()`); work tags moved to `config/ui_meta.py`.
* **Update** (uncommitted): `tune` Building tab edits window globals and the shop's resolved style with the inspector; window sliders removed from the devmode catalog and their `field_meta` rules.
* **Fix** (uncommitted): Dragging a master slider showing "(mixed)" dropped after one frame because its ImGui ID contained the label; widgets now use a fixed `###<control>` ID. Tooltips cover the whole row. Side panel opens below the menu bar (height 860).

## 2026-10-21

* **Update**: Look tuning (`looks/night_v2.toml`) done against `render --gpu` exports; found the live view runs brighter than export.

## 2026-10-18

* **Creation** (uncommitted): `studio` subcommand: `studio_app.py`, `studio_spec.py`, `studio_controls.py`, work tags, master sections, background jobs, Save and Export.
* **Update** (uncommitted): Orbit camera in Studio (`OrbitCamera.from_camera`, per-instance zoom limits); Export renders the orbit view.
* **Creation** (`ff2d267`): `tune` subcommand: `tune_app.py`, `tuning_scene.py`, `tuning_view.py`, `field_editor.py`, `orbit_camera.py`, with tests.
