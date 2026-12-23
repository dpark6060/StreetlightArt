# `render` — Static perspective render

```bash
uv run streets-at-night render
uv run streets-at-night render --quality medium --output output/myrender.png
uv run streets-at-night render --quality high --no-lights
uv run streets-at-night render --width 4096 --height 2160 --format tiff
uv run streets-at-night render --quality high --gpu
```

Renders a single perspective image of the city scene from the config camera to disk. This is the **export path** for print-quality stills. By default it runs the CPU pass pipeline on the Pillow backend; `--gpu` uses the wgpu city renderer instead (see [below](#gpu-renderer---gpu)). For interactive camera placement use [`preview`](preview.md). For live look tuning with an export button use [`studio`](studio.md). For animation use [`animate`](animate.md).

> **In the UI:** the **Render** tab of [`ui`](ui.md) offers an output picker, a
> quality dropdown, and a per-pass progress bar, then displays the finished
> image. The CLI is still the way to do scripted, headless, or `--width`/
> `--height`/`--no-lights` renders — those flags are CLI-only.

## What it produces

The CPU pass list (in order). Light passes accumulate unclamped into a float32 linear buffer; only the compositor tone-maps and encodes.

1. **ground**: sky/ground fill and tiled zone colors (commercial, residential, parks, water)
2. **roads**: perspective-projected lines using the `[roads.export]` palette (very dark; only visible where lit)
3. **buildings**: extruded walls and roofs (opaque) plus lit windows (additive linear)
4. **illumination**: world-space ground light pools, raycast-sampled, with the soft knee for stacked pools, plus the light walls and roofs catch (`[buildings] reflectance`)
5. **lights**: bright cores and glow halos around each light
6. **atmosphere**: horizon glow and the depth-based airlight veil
7. **compositor**: stars, vignette, exposure, ACES tone map, sRGB encode

`--no-lights` drops passes 4 and 5. The result is a single PNG (or TIFF) at the configured quality preset's resolution.

## Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--quality` | `low` | Resolution preset: `low`, `medium`, `high` |
| `--output` | `output/render.png` | Output file path |
| `--cache-dir` | `cache` | Directory for cached OSM data and ground tiles |
| `--no-lights` | `false` | Skip illumination and light passes (much faster, no glow / pools / cars) |
| `--width` | _(preset)_ | Override output width (independent of preset) |
| `--height` | _(preset)_ | Override output height (independent of preset) |
| `--format` | _(auto)_ | Force output format: `png` or `tiff`. Auto-detected from extension otherwise. |
| `--no-scene-cache` | `false` | Rebuild the scene from OSM data instead of reusing the built-scene cache |
| `--gpu` | `false` | Render with the GPU city renderer. Not combinable with `--no-lights`. |

## GPU renderer (`--gpu`)

`--gpu` renders the same scene with the wgpu (Metal) city renderer that [`studio`](studio.md) uses: surfaces with procedural windows, ground-pool decals, light sprites, window blur, and a composite pass. An 8K Rochester frame takes about 11 s including scene load, against minutes on the CPU path. Windows are area-integrated (Studio's High view quality). It needs a wgpu adapter. The GPU light math is a port of the CPU passes, checked by `tests/test_gpu_parity.py`, so the two paths should match closely but not pixel for pixel.

`--width`, `--height`, `--format`, `--output`, and `--no-scene-cache` all apply. `--no-lights` exits with an error.

Only the GPU renderer draws terrain ([`[terrain]`](../config.md#terrain)). With terrain on, `render` without `--gpu` exits with an error instead of rendering flat ground.

## Quality presets

| Preset | Resolution | Use case |
| --- | --- | --- |
| `low` | 1920×1080 | Quick iteration |
| `medium` | 3840×2160 | High-DPI screens, social-media stills |
| `high` | 7680×4320 | Print (the artistic target) |

Presets also control internal resolutions for the illumination buffer and the ground tile pixel-density. See [`[quality]`](../config.md#qualitylow--qualitymedium--qualityhigh).

## Cache behavior

- **OSM data** — downloaded once, persisted as `.gpkg` files. See [`verify`](verify.md).
- **Built scene** — the placed scene (roads, zones, buildings, lights) is cached under the cache dir. The key hashes the seed, region, bounds, origin, `[lights]`, `[zones]`, `[buildings]` (except `reflectance`), and the OSM files, so it rebuilds on its own when any of them change. `--no-scene-cache` forces a rebuild.
- **Ground tiles** — generated from `[zones]` config and persisted under `cache/ground_tiles_<hash>/`. Tiles regenerate when zone colors change.
- **Flat map** — not used by `render` (only by `preview` and `animate`).

A clean render of the default scene at `--quality high` takes 2–4 minutes the first time; subsequent renders with the same zone config are mostly limited by the perspective passes (~30–60 s).

## Output format

| Extension | Format | Notes |
| --- | --- | --- |
| `.png` | PNG (8-bit RGB) | Default. Lossless, smaller files. |
| `.tiff` / `.tif` | TIFF (16-bit RGB) | Better for print pipelines that want 16-bit color depth. |

You can also force the format with `--format png` or `--format tiff` regardless of the output filename extension.

## Related config

- [`[camera]`](../config.md#camera) — viewpoint and look-at
- [`[bounds]`](../config.md#bounds) — area of OSM data to download
- [`[quality.*]`](../config.md#qualitylow--qualitymedium--qualityhigh) — resolution presets
- [`[roads.export.*]`](../config.md#roadsexportroad_type) — road colors and widths
- [`[zones]`](../config.md#zonescolors) — ground tile colors and house placement
- [`[buildings]`](../config.md#buildings) — building geometry
- [`[windows]`](../config.md#windows) — lit window styles
- [`[grade]`](../config.md#grade) — exposure and tone map
- [`[lights.*]`](../config.md#lightsstreetlights) — streetlights, cars, commercial lights
- [`[atmosphere]`](../config.md#atmosphere) — haze, scatter, horizon glow, vignette
- [`[stars]`](../config.md#stars) — optional star field
