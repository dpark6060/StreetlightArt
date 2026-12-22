# Streets at Night

Generates aerial perspective images of city streets at night using OpenStreetMap data. The configured target is San Bernardino, CA. Any city works without code changes: the UTM zone is derived from the camera origin (Rochester and Phoenix configs ship alongside the default).

The pipeline produces:

- **Static prints** — high-resolution PNG/TIFF up to 7680×4320 with road network, zoned ground texture, streetlights/car/commercial lights, extruded buildings with lit windows, atmospheric haze, horizon glow, stars, and corner vignette. Two renderers: the CPU pass pipeline, and a GPU (wgpu/Metal) city renderer (`render --gpu`, an 8K frame in seconds) that can also draw real terrain (hills from public elevation data; `[terrain]` in the config).
- **Live tuning** — the GPU Studio renders the whole city live with a tuning panel; `tune` shows a human-scale street scene for dialing in single fixtures.
- **Live preview** — interactive 1280×720 pygame window for camera placement, with optional Kolmogorov heat shimmer.
- **Animation** — multi-layer Kolmogorov heat haze applied to a static render, with depth-aware distortion and Apple-MPS-accelerated bilinear warping.

## Setup

```bash
uv sync
```

Tested on macOS / Apple Silicon. The MPS backend on PyTorch is required for real-time animation; CPU-only works but is slower. `studio`, `tune`, and `render --gpu` need a wgpu adapter (Metal on macOS).

## UI

The tabbed UI wraps the CPU commands (Verify, Preview, Render, Animate, Devmode) in one window with a shared config bar:

```bash
uv run streets-at-night ui
# jump straight to a tab
uv run streets-at-night ui --tab Render
```

Each command also still runs standalone from the CLI (see below). The GPU tools (`studio`, `tune`) open their own windows and are not tabs.

## Quick start

```bash
# 1. Confirm your OSM bounding box
uv run streets-at-night verify

# 2. Frame a shot interactively (WASD/arrows/etc; press C to save the camera, ESC to quit)
uv run streets-at-night preview

# 3. Tune the look on the live GPU city (drag/shift+drag/scroll to move, Save writes the TOML)
uv run streets-at-night studio

# 4. Render a final image (CPU passes, or --gpu for the GPU renderer)
uv run streets-at-night render --quality high
uv run streets-at-night render --quality high --gpu

# 5. Animate heat shimmer over the rendered image
uv run streets-at-night animate --image output/render.png

# Dial in single fixtures on a human-scale street (road, shop, car, person, poles)
uv run streets-at-night tune

# Older 2D slider tuning on a synthetic scene
uv run streets-at-night devmode   # opens the UI on the Devmode tab
```

## Commands

Each subcommand has its own reference page:

| Command | Purpose | Docs |
| --- | --- | --- |
| `ui` | Tabbed window wrapping all commands | [`docs/commands/ui.md`](docs/commands/ui.md) |
| `verify` | Sanity-check OSM data with a top-down plot | [`docs/commands/verify.md`](docs/commands/verify.md) |
| `render` | Static perspective render to PNG/TIFF (CPU, or `--gpu`) | [`docs/commands/render.md`](docs/commands/render.md) |
| `preview` | Interactive pygame camera placement | [`docs/commands/preview.md`](docs/commands/preview.md) |
| `animate` | Heat shimmer over a static render | [`docs/commands/animate.md`](docs/commands/animate.md) |
| `studio` | Live GPU render of the whole city; settings menus open floating, dockable settings panels with Revert; Undo; Save, Save As and Export | [`docs/commands/studio.md`](docs/commands/studio.md) |
| `tune` | GPU human-scale street scene for tuning individual light kinds | [`docs/commands/tune.md`](docs/commands/tune.md) |
| `devmode` | Opens the UI on the Devmode tab (2D slider tuning) | [`docs/commands/devmode.md`](docs/commands/devmode.md) |

All commands accept a global `--config` flag to point at an alternate TOML file (default: `scene_config.toml`). It goes before the subcommand: `uv run streets-at-night --config scene_config_NewDevmode_Rochester.toml studio`.

## Configuration

`scene_config.toml` controls every scene parameter. Configs are layered: a place file (camera, bounds, region) names a shared look with `look = "looks/night.toml"`, and values merge as defaults ← look ← place. The full reference (every section, every field, defaults, and examples) is at:

➡️ **[`docs/config.md`](docs/config.md)**

Heat-haze tuning has its own dedicated section in [`docs/commands/animate.md`](docs/commands/animate.md#tuning-the-look-heat_haze-config-section) — eddy size, wind vectors, layer balance, recipes.

## How it works

For curious readers there are two long-form explainers:

- **[`docs/heat_haze.html`](docs/heat_haze.html)** — physics deep-dive on the heat shimmer pipeline: Kolmogorov turbulence, Von Karman PSD, FFT-filtered noise, frozen-flow advection, MPS warp benchmarks. Diagrams, equations, the works.
- **[`docs/animation_design.md`](docs/animation_design.md)** — original architecture sketch (predates the Kolmogorov rewrite; kept for historical context).
- **[`investigation/FINDINGS.md`](investigation/FINDINGS.md)** — the prototype investigation that drove the current heat haze design.

## Road types

Roads are classified into seven types from OSM `highway` tags. Both the export and preview render paths have separate per-type color/width palettes (see [`config.md`](docs/config.md#roadsexportroad_type)); ramps reuse the highway palette but have their own streetlight pool and traffic density.

| Type | Description |
| --- | --- |
| Highway | Motorways and trunk roads |
| Highway Ramp | `motorway_link` / `trunk_link` |
| Major Road | Primary and secondary roads (and their links) |
| Collector | Tertiary roads |
| Residential | Residential streets |
| Service | Service roads, alleys, driveways |
| Minor | Unclassified and other minor roads |

## Status

| Stage | Description |
| --- | --- |
| Stage 1 ✅ | OSM data pipeline, road classification, verification plot |
| Stage 2 ✅ | Coordinate system, camera model, perspective projection |
| Stage 3 ✅ | Pygame live preview, Scene facade, spatial index |
| Stage 4 ✅ | Land use zones, tiled ground texture, zone colors |
| Stage 5 ✅ | Streetlights, car lights, commercial lights, building windows, export glow and illumination |
| Stage 6 ✅ | Export render with glow, illumination, atmosphere, vignette, stars |
| Stage 6a ✅ | Animation: Kolmogorov heat haze (depth-aware, MPS-accelerated) |
| Stage 6b ✅ | GPU city renderer, `render --gpu`, Studio, `tune` |
| Stage 7 | 3D depth illusion export |
