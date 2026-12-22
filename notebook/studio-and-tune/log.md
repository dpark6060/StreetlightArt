# Studio and Tune Log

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
