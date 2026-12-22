# `preview` — Interactive camera placement

```bash
uv run streets-at-night preview
uv run streets-at-night preview --quality medium
uv run streets-at-night --config scene_config_NewDevmode_Rochester.toml preview
```

Opens a 1280×720 pygame window with live camera navigation. **This is how you frame a shot.** Move around the scene with WASD/QE/arrows, then press `C` to write the current camera position back to the config file, then run [`render`](render.md) to produce a final image at full quality.

The preview uses a **flat-map warp** rather than per-segment 3D projection: a top-down rasterized road map is generated once (and cached on disk), then each frame raycasts every screen pixel through the camera and samples that flat map. This holds 60 fps even on the full San Bernardino dataset because the per-segment cost has been eliminated. The window shows roads only: no lights, buildings, or atmosphere. Use `P` (or [`render`](render.md)) to see the lit image.

If `[heat_haze].enabled = true`, the live preview applies the same Kolmogorov heat shimmer used by [`animate`](animate.md) on top of every frame.

> **In the UI:** the **Preview** tab of [`ui`](ui.md) shows the same warp preview
> but adds explicit controls on top of WASD/mouse — move-by-increment buttons
> (N/S/E/W/Up/Down), rotate-by-increment buttons with a rotation reset, live
> editable camera/target coordinate fields, and a Render button that applies
> typed coordinates and saves `[camera]` on every click.

## Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--quality` | `low` | Resolution preset used **only** when saving screenshots with `P`. The preview window itself is always 1280×720. |
| `--cache-dir` | `cache` | Base directory for the OSM, scene, and flat-map caches. If the config sets `region_name`, the effective directory is `<cache-dir>/<region_name>` |
| `--no-lights` | `false` | Accepted but currently does nothing: the warp preview never draws lights, and the `P` screenshot always runs the full lit export pipeline |

The global `--config` flag (before the subcommand) picks the config file; `C` writes back to that same file.

## Controls

| Key / input | Action |
| --- | --- |
| W / S | Move forward / backward |
| A / D | Strafe left / right |
| Q / E | Raise / lower altitude |
| Left Shift (held) | 3× movement speed |
| ↑ / ↓ | Tilt camera up / down |
| ← / → | Pan camera left / right |
| `+` / `-` | Zoom (adjust FOV) |
| Scroll wheel | Adjust altitude |
| Right-click drag | Rotate view |
| `R` | Reset camera to default position |
| `P` | Save screenshot (full export render at the `--quality` preset, written to `output/screenshot_<timestamp>.png`) |
| `C` | Write current camera position to `[camera]` in the `--config` file |
| `ESC` | Quit |

The HUD overlay shows FPS, a segment count, current altitude, and FOV. The segment count always reads 0 in the warp preview; nothing feeds it.

## How it works

1. Build the Scene: OSM data, road classification, zones, buildings, and lights. A built scene is pickled to `<cache-dir>/scene_cache/` keyed on everything that determines its content (seed, bounds, ENU origin, the `[lights]`/`[zones]`/`[buildings]` sections, and the OSM cache files), so a repeat launch with the same inputs unpickles in a few seconds instead of rebuilding. Camera altitude, FOV, atmosphere, and grade are not part of the key.
2. Generate (or load from cache) a top-down PNG of the entire road network — the **flat map**. This is the slow step on first run; it's cached as `<cache-dir>/flat_map/flat_map_<hash>.png` and is invalidated when the road set, its bounds, or the flat-map road styles change. A copy is also written to `output/flat_map_<region_name>.png` on every launch.
3. Pygame loop:
   - If the camera moved since last frame, re-raycast every screen pixel through the camera onto the flat map → that frame's "base frame".
   - If heat haze is enabled, apply [the Kolmogorov haze pipeline](animate.md) on top of the base frame.
   - Blit, present, repeat.

A camera move triggers a full base-frame regeneration plus a depth-map recompute (if heat haze is on). On a stationary camera it's just the per-frame haze warp — typically <10 ms.

## Saving camera positions

Press `C` at any time to dump the current camera position, target, and FOV back to `[camera]` in the `--config` file. The other sections of the file are preserved. With a layered config (a place file with `look = "looks/night.toml"`), `[camera]` belongs to the place file, so the shared look file is never touched. This is the supported workflow for finding a good shot interactively and then rendering it at print quality:

```bash
uv run streets-at-night preview               # frame the shot, press C
uv run streets-at-night render --quality high # render at the saved camera
```

## Related config

- [`[camera]`](../config.md#camera) — initial position and orientation
- [`[bounds]`](../config.md#bounds) — area of OSM data
- [`[heat_haze]`](../config.md#heat_haze) — see [`animate.md`](animate.md) for full tuning guidance

The flat-map road colors and widths are constants in `rendering/flat_map.py`, not config. `[roads.preview.*]` styles the per-segment preview passes, which this window does not use.
