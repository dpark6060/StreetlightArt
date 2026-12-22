# Plan 07: Window styles by building class, plus inspector-driven Studio panels

Goal: windows that look like the two San Francisco reference photos
(`reference_photos/san-francisco_ferry_*.jpg`, see `reference_photos/PHOTOS.md`).
Window size and shape vary building to building, office floors come in runs of
one color temperature, and residential windows are smaller, sparser, warmer and
less often lit. Every new setting is editable live in Studio through popout
windows built by a generic config inspector. That inspector is the first piece
of the menu-bar program planned next (section 7).

## 1. Starting point (facts from the code, 2026-11-29)

- One window grid for every building: `window_width_m` 1.35, `window_height_m`
  1.37, `window_pitch_m` 2.53, margins, `floor_height_m` as row pitch.
- Per window, independently: lit test, Kelvin uniform in 1900-5500 K,
  brightness uniform. Residential vs everything else differs only in lit
  fraction, and backwards from the photos (0.48 homes, 0.12 other).
- CPU (`building_pass.py`) draws from `random.Random` keyed on
  (seed, edge, row, col). GPU (`city_buildings.wgsl`) draws from a PCG hash of
  the same key. Same rules, different patterns, so parity tests can only
  compare statistics.
- OSM tagging is weak: in the San Bernardino cache, 60% of 122k buildings are
  `building=yes` and 23% have a height tag.
- All `window_*` fields live in `[buildings]`, and the scene cache key includes
  the whole `[buildings]` subtree. Every window look tweak saved from Studio
  invalidates the scene cache for the CLI.
- `serde._generic_from_dict` ignores unknown keys, so renamed or moved TOML
  keys are silently dropped.
- Studio's panel comes from a hand-written spec (`studio_spec.py`). `tune`
  already has a reflective editor (`field_editor.py`) that guesses slider
  ranges from field names (`devmode/field_meta.py`).

## 2. User-facing result

- Every building has a base class from the scene build, `residential` or
  `commercial`, and gets a window style by base class and height. Four styles
  ship: `residential`, `residential_highrise`, `commercial`,
  `commercial_highrise`.
- Styles are data. A new style or height sub-style is a new
  `[windows.styles.<name>]` table in the TOML, with no code change, and it
  shows up in the Studio menu on its own.
- Each building picks its own floor height, window width/height/pitch and
  margins from its style's ranges, so neighboring buildings get different
  window shapes (wide bays, narrow strips, near-continuous ribbons when width
  approaches pitch). Each building also picks its own slice of the style's
  color range.
- Commercial styles: floors are grouped into runs of irregular length. Each
  run picks one color from the building's slice, each window varies slightly
  from it, and a run can go lit or dark as a block.
- Residential styles: no floor grouping. Each window is lit or not on its own,
  with its own color from the building's slice. Smaller, more spaced out,
  warmer windows and a lower lit fraction by default.
- Studio gets a menu bar. `Buildings > Windows` lists `All buildings` and one
  item per style. Picking one opens a popout window. Several can be open at
  once, and edits re-render live.
- CPU and GPU produce the same windows: same lit set, same colors.
- `tune` edits windows through the same inspector.

## 3. Config

New top-level `[windows]` section, moved out of `[buildings]`. Window look
edits stop invalidating the scene cache. It routes to the look file on Save
(not in `PLACE_KEYS`). What stays in `[buildings]` is what changes the built
scene (heights, kinds, colors of mass).

```python
@dataclass(frozen=True)
class FloatRange:            # TOML: width_m = [1.0, 1.6]  (serde hooks)
    lo: float
    hi: float

@dataclass(frozen=True)
class KelvinRange(FloatRange):   # same storage; the inspector draws swatches
    pass

@dataclass
class WindowStyle:
    base: str                         # "residential" or "commercial"
    min_height_m: float               # applies from this height up
    floor_height_m: FloatRange        # row pitch
    width_m: FloatRange               # clamped to <= the building's pitch
    height_m: FloatRange              # clamped to <= the building's floor height
    pitch_m: FloatRange
    side_margin_m: FloatRange
    sill_margin_m: FloatRange
    roof_margin_m: FloatRange
    lit_fraction: float
    floor_lit_correlation: float      # 0 = windows independent, 1 = whole runs on/off
    color_temp_k: KelvinRange         # every color this style can have
    building_color_spread_k: float    # width of one building's slice of that range
    floor_grouping: bool              # off for residential styles
    floor_run_floors: FloatRange      # floors per run, drawn per run (rounded)
    window_color_jitter_k: float      # +/- per-window deviation from its run's color
    saturation: float
    brightness: FloatRange

@dataclass
class WindowConfig:
    glow_m: float
    extinction_strength: float
    max_distance_m: float
    styles: t.Dict[str, WindowStyle]
```

Style selection: among styles whose `base` matches the building, the one with
the highest `min_height_m` at or below the building's height wins. The loader
requires one style with `min_height_m = 0` per base, so every building gets a
style. A new base class (say `industrial`) is the one thing that still needs
code: a classification rule in section 4.

Starting defaults (to tune in Studio against the photos):

| | residential | residential_highrise | commercial | commercial_highrise |
| --- | --- | --- | --- | --- |
| min height | 0 | 40 m | 0 | 40 m |
| floor height | 2.8-3.1 | 2.9-3.2 | 3.6-4.2 | 3.8-4.2 |
| width | 0.9-1.4 | 1.0-2.0 | 1.4-3.0 | 1.2-3.4 |
| height | 1.1-1.4 | 1.3-1.8 | 1.4-2.4 | 1.6-2.6 |
| pitch | 3.0-5.0 | 2.0-3.5 | 1.6-3.2 | 1.5-3.5 |
| lit fraction | 0.25 | 0.25 | 0.15 | 0.20 |
| floor lit correlation | 0 | 0 | 0.6 | 0.8 |
| color temp | 2200-3200 K | 2400-3800 K | 2700-5500 K | 3000-6000 K |
| building spread | 600 K | 1000 K | 2000 K | 2000 K |
| floor grouping | off | off | on, runs 2-6 | on, runs 3-10 |
| window jitter | n/a | n/a | 150 K | 120 K |

Lit fractions are late-night values. The FiDi photo was shot at 17:39 and shows
office-hours occupancy, so don't copy its lit share.

Migration: move the values in `looks/night.toml` (and any `scene_config*.toml`
that sets `window_*`) into `[windows]` by hand. The loader raises a clear error
naming `[windows]` if a `[buildings]` table still has `window_*` keys, instead
of silently dropping them.

## 4. Classification

At scene build (`building_builder`), each `Building` gets
`zone_class: str` (`"residential"` or `"commercial"`):

1. OSM kind in a residential set (house, detached, residential, apartments,
   terrace, semidetached_house, bungalow, static_caravan, dormitory, cabin)
   gives residential.
2. Kind in a commercial set (commercial, retail, office, industrial, warehouse,
   school, university, hospital, hotel, civic, government, supermarket, church)
   gives commercial.
3. Anything else (`yes`, unknown): centroid inside a residential zone boundary
   (ENU polygons, `STRtree`) gives residential, otherwise commercial.
4. Synthetic house lots are residential.

The style (including the height sub-styles) is picked when the window table
is built (section 5), not stored on the building, so `min_height_m` is a live
slider.

`SCENE_CACHE_VERSION` 7 to 8. The kind sets move from `building_pass` to
`building_builder`. `building_pass` stops looking at `building_kind`.

## 5. Window table (built once, read per window)

Everything per building and per floor is computed once in numpy into a
`WindowTable`, then read by both renderers. The per-pixel shader only does
per-window draws. This is the same idea as the `LightTable`: evaluate from
config in Python, upload arrays, re-evaluate on edits.

```python
@dataclass
class WindowTable:
    style_names: t.List[str]
    # per building (B,)
    style_index, rows, floor_start: np.ndarray            # int32
    floor_height, width, height, pitch: np.ndarray       # float32, picked
    side_margin, sill_margin, roof_margin: np.ndarray    # float32, picked
    jitter_k, saturation: np.ndarray                     # float32
    brightness_lo, brightness_hi: np.ndarray             # float32
    lit_fraction, mean_kelvin: np.ndarray                # float32, for the far path
    # per floor (F,), building b's floors at floor_start[b] : floor_start[b] + rows[b]
    floor_kelvin, floor_lit_p: np.ndarray                # float32
```

`build_window_table(buildings, windows) -> WindowTable`, per building:

1. Style: by `zone_class` and height (section 3).
2. Picks: each range gives `lo + u * (hi - lo)`. Width is clamped to pitch,
   height to floor height. The building's color slice is centered at a pick
   inside `color_temp_k` with width `building_color_spread_k`, clipped to the
   style range.
3. Rows: today's row rule (row count, one forced row on short buildings) with
   the picked floor height and margins. Rows are the same on every wall of a
   building, so floors belong to the building, not the wall. A floor run wraps
   all the way around the building, as in the photo.
4. Floor runs (grouping on): walk the floors once, drawing each run's length
   from `floor_run_floors`, so runs are irregular. Each run gets a Kelvin
   uniform in the building slice and a lit probability
   `p = lit * (1 - c) + c * [u_run < lit]`, where `c` is
   `floor_lit_correlation`. Expected lit share stays `lit`. Every floor in the
   run stores the run's Kelvin and `p`.
5. Grouping off: every floor stores the slice center and `p = lit`, and the
   building's jitter is set to half the slice width, so each window draws its
   own color across the slice. Same per-window code path, no branch.

Per window (CPU `window_cell` and WGSL `cell_emission`, identical):

1. Columns: today's column rule with the building's picked pitch and margins
   (depends on wall length).
2. Lit if `u < floor_lit_p[floor_start + row]`.
3. Kelvin = `floor_kelvin[...] + jitter_k * (2u - 1)`. Brightness uniform in
   the building's range.
4. Emission: Kelvin to sRGB with saturation, to linear, times brightness.
   Distance extinction and glow stay global, as today.

The GPU's far path (more than 16x16 cells under a pixel) uses the expected
emission from the building's picked window share, `mean_kelvin`,
`lit_fraction` and mean brightness.

Random draws use one hash in both places: the WGSL `pcg` / `rand01`, ported to
`rendering/window_hash.py` (numpy `uint32`). The table's own draws use it too,
so the table doesn't depend on building order. The CPU stops using
`random.Random` for windows.

| Draw | Key (a, b, c, d) | Salts |
| --- | --- | --- |
| Building picks | (seed, 0xFFFFFFFF, 0, 0) | 10-21, one per range |
| Floor run | (seed, 0xFFFFFFFE, run, 0) | 30 length, 31 color, 32 run lit |
| Window | (seed, edge, row, col) | 1 lit, 2 Kelvin, 3 brightness |

Re-evaluation: every style edit rebuilds the table. Target under 100 ms for
Rochester (142k buildings), done synchronously like the light table. If
measurement in phase A says otherwise, it moves to the background job with the
existing 0.35 s debounce. New Studio work tier `WINDOWS`, between `LIGHTS` and
`PLACEMENT`.

### CPU changes

- `rendering/window_hash.py`: hash port.
- `rendering/window_table.py`: `WindowTable`, `build_window_table`,
  `window_cell(table, b, seed, edge, row, col) -> (lit, kelvin, brightness)`.
  Pure numpy, no rendering.
- `building_pass.py`: builds the table once per render, and the grid helpers
  read a building's row of it instead of `BuildingConfig`. `get_lit_windows`
  and `_accumulate_window_cell` call `window_cell`. `_get_window_rng` and
  `_get_lit_fraction` go away.

### GPU changes

- `city_buffers.py`: `wall.info.w` carries the building index instead of the
  residential flag. The record size doesn't change.
- New `gpu/window_buffers.py`: packs the table into two storage buffers,
  per building (4 vec4, about 9 MB for Rochester) and per floor (vec2). Used on
  upload and on every `WINDOWS` edit.
- `city_frame.py`: the window vec4s keep only globals (extinction, max
  distance, building max distance, glow, quality flag, max glow px).
- `city_buildings.wgsl`: `window_grid` and `area_emission` read the building
  record, and `cell_emission` does the per-window steps. The shader knows
  nothing about styles, so adding styles never touches WGSL.
- `city_renderer.py` / `city_view.py`: two more bindings and
  `refresh_windows()`.

## 6. Studio panels: inspector + registry + popouts

Reflect the structure of the config dataclasses and put the presentation next
to each field in the schema. Types alone aren't enough: a `float` doesn't say
its slider range, unit, tooltip, or what an edit costs. Plan 06 rejected pure
reflection for that reason, and `field_meta.py` shows what guessing ranges
from names turns into.

```python
width_m: FloatRange = field(metadata=ui(
    "Window width", "Width range; each building picks one.", 0.2, 6.0,
    unit="m", work=WINDOWS))
```

The type picks the control, and metadata can override it:

| Type | Control |
| --- | --- |
| `float` / `int` | slider / int slider |
| `bool` | checkbox |
| `FloatRange` | range slider |
| `KelvinRange` | Kelvin range with color swatches |
| `str` + `options=` | combo (used for `base`) |
| `str` + `control="color"` | color picker |
| nested dataclass | collapsible group |
| `Dict[str, dataclass]` | one group per key |

Pieces, none of them Studio-specific:

- `config/ui_meta.py`: `UiMeta` and `ui(...)`. Plain data, no imgui, so
  `schema.py` can import it.
- `gpu/ui/widgets.py`: the existing `studio_controls` widgets reworked to take
  `(label, value, meta)`. `studio_controls.draw_field` becomes a thin adapter,
  so there is one widget set.
- `gpu/ui/inspector.py`: `draw_inspector(obj, id) -> list[work]` walks any
  dataclass. A field without `ui` metadata shows read-only with a
  "no ui metadata" hint, and a test fails on it.
- `gpu/ui/registry.py`: `PanelEntry(menu_path, label, get_target)` plus
  `entries_for_dict(...)`, one entry per dict key, built fresh each frame so a
  style added to the TOML appears in the menu. The registry is data and has no
  idea how it's drawn.
- `gpu/ui/popouts.py`: `PopoutManager` draws the main menu bar from the
  registry (nested menus from `menu_path`), keeps the set of open entries,
  draws each as its own imgui window with a close button, and returns the
  edits' work tags.

Studio wiring: menu bar on top with `Buildings > Windows > All buildings` and
one item per style. The existing left panel stays (moved below the menu bar)
minus its Windows section (`WINDOW_FIELDS` removed). Edits go through the
existing `_route`, which gains the `WINDOWS` tier (`refresh_windows()`).

`tune`: its Building tab draws window globals and the `commercial` style with
`draw_inspector` (the shop is commercial). The `window_` prefix kind leaves
`light_catalog`.

Devmode (pygame) loses its window sliders. Studio replaces it for windows.
The CPU render still draws windows from `[windows]`.

## 7. Designed for the next step (pinned, not built here)

The planned menu-bar program (Streets, Houses, Land, Cars, Camera,
Atmosphere, ..., pick a type, its config pops out, many at once, live render):

- Each remaining `studio_spec` section becomes registry entries over
  schema-annotated dataclasses. The hand-written field lists shrink to
  `ui(...)` metadata on the schema.
- Per-class lists (streetlight pools per road class, car types) use
  `entries_for_dict` or an equivalent list helper, the same way window styles
  do.
- Master sections (one edit to every pool of a class) become an inspector
  mode over a list of targets.
- Nothing in `inspector`, `registry`, or `popouts` imports Studio, so `tune`
  and the next program use them unchanged.

## 8. Files

```text
src/streets_at_night/
  config/ui_meta.py              # new: UiMeta, ui()
  config/schema.py               # FloatRange, KelvinRange, WindowStyle, WindowConfig; window_* out of BuildingConfig
  config/defaults.py             # [windows] defaults, four styles
  config/serde.py                # FloatRange <-> [lo, hi] hooks
  config/loader.py               # reject window_* left in [buildings]; one min_height 0 style per base
  models/building.py             # zone_class
  placement/building_builder.py  # classification, kind sets
  scene/scene_cache.py           # version 8
  rendering/window_hash.py       # new: pcg/rand01 port
  rendering/window_table.py      # new: WindowTable, build_window_table, window_cell
  rendering/building_pass.py     # grid + emission via the table
  gpu/window_buffers.py          # new: table -> storage buffers
  gpu/city_frame.py              # window globals only
  gpu/city_buffers.py            # building index in wall.info.w
  gpu/city_renderer.py, gpu/city_view.py  # bindings, refresh_windows()
  gpu/shaders/city_buildings.wgsl
  gpu/ui/{widgets,inspector,registry,popouts}.py  # new
  gpu/studio_controls.py         # adapter over gpu/ui/widgets
  gpu/studio_spec.py             # WINDOW_FIELDS removed, WINDOWS work tier
  gpu/studio_app.py              # menu bar, popouts, WINDOWS routing
  gpu/tune_app.py                # windows via inspector
  devmode/light_catalog.py       # window kind removed
  devmode/synthetic_scene.py, gpu/tuning_scene.py  # zone_class on Buildings
looks/night.toml, scene_config*.toml  # migrate to [windows]
docs/config.md, CLAUDE.md, notebook/*  # docs and notebook entries
```

## 9. Tests

- Hash: Python port equals WGSL output on a fixed table (GPU, skipped without
  an adapter).
- Classification: kind sets, zone fallback for `yes`, synthetic lots.
- Style selection: highest `min_height_m` at or below height wins, per base.
  A fifth style added in config is picked with no code change. Loader rejects
  a base with no `min_height_m = 0` style.
- Window table: picks inside ranges, width <= pitch, height <= floor height,
  deterministic per seed and independent of building order. Run lengths
  inside `floor_run_floors`. With grouping, every floor in a run has the same
  Kelvin and `p`. Correlation 1 gives `p` of 0 or 1 per run. Lit share over
  many buildings is close to `lit_fraction` for any correlation. Grouping off
  gives per-window colors spread across the slice.
- Re-evaluation time on the Rochester scene, reported (not asserted).
- CPU vs GPU parity: exact lit set and colors on a synthetic building.
- Config: `FloatRange` round-trips as `[lo, hi]`. Old `window_*` keys in
  `[buildings]` raise. Save puts `[windows]` in the look file.
- Inspector (logic only, no imgui): control chosen per type, every field under
  a registered target has `ui` metadata, editing a range writes a
  `FloatRange`. Registry: every entry's target resolves on the default config,
  and a style added to the config gets a menu entry.
- Existing suites rewritten where they hit the flat fields:
  `test_building_pass` (~158 window references), `test_city_gpu`,
  `test_building_builder`, `test_gpu_parity`, `test_light_catalog`,
  `test_tuning_scene`, `test_studio_spec`, `test_config_loader`.

## 10. Phases (each ends working, tested, and editable in Studio)

A. `[windows]` config + migration, `FloatRange` serde, classification + cache
   bump, shared hash, `WindowTable` with style selection, per-building picks
   and color slices (every style ungrouped for now), both renderers reading the
   table, inspector + registry + popouts with the Windows menu, Windows section
   removed from the old panel, re-evaluation timing measured. Visible:
   residential and commercial look different, sizes vary per building.
B. Floor runs inside `build_window_table`: irregular run lengths, run color,
   per-window jitter, floor lit correlation. Python only, no shader change. The
   popouts pick up the fields automatically.
C. `tune` on the inspector, devmode window section removed, docs + CLAUDE.md +
   notebook.

## 11. Decided

- Apartment towers get their own style, `residential_highrise`. Styles and
  height sub-styles are config tables, not code.
- Floor runs are built once per building in the window table (irregular
  lengths), not computed per pixel.
- Residential windows light one at a time. No unit clustering.

## 12. Scope contract for implementation

- Scope: sections 3 to 6 and 8 to 10.
- Out of scope: moving other Studio sections to the menu/popout system,
  residential unit clustering, style inheritance (a sub-style copies its
  table), window ground spill, sub-pixel far-window handling (existing
  future-work item), any other devmode panel changes.
- Output: code and doc changes in the working tree, uncommitted.
- Verification: full `uv run pytest tests/` with pass/fail counts after each
  phase, GPU parity tests on the M4, Studio checked by eye against the two SF
  photos, and one CPU render vs `render --gpu` of the same view to confirm the
  windows match.
