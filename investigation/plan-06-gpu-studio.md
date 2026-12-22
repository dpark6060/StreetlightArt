# Plan 06 — Full-city GPU renderer + "Studio" tuning UI

Goal: render the whole city on the GPU fast enough to tune by eye, with a new
3D devmode ("Studio") built from a fresh look at every object and property.
First pass: static camera (the city config's `[camera]`), no animation, no
heat haze.

## 1. Measured starting point (Rochester, 2026-10-18)

| Item | Count / time |
|---|---|
| Road segments | 29,179 |
| Lights (streetlights + car points + commercial) | 258,586 |
| Car pairs | 38,908 |
| Buildings / footprint vertices | 142,281 / 768,529 |
| Zones (residential / commercial / dark) | 575 / 577 / 5,732 |
| Lit windows if materialized | ~10.6 M (Python: ~200 s) |
| `load_scene` from scene cache | 2.2 s |
| `populate_lights` (re-place every light) | 3.1 s |

Two consequences drive the design:
- Windows can't be materialized per window. They have to be procedural on
  the GPU (computed in the wall shader from wall position + a hash).
- Re-placing lights takes ~3 s, too slow for slider drags. Most light edits
  (brightness, color, beam, height, intensity) don't move lights, so they
  must re-evaluate per-light attributes in numpy (milliseconds) instead of
  re-running placement.

## 2. User-facing result

- `uv run streets-at-night studio` opens a window: the city rendered live from
  the config camera, with an imgui panel on the left.
- Editing a value re-renders immediately: while dragging a slider, or on
  Enter after typing (ctrl/cmd+click a slider to type).
- Edits that change *where* things are (spacing, pool weights, car density,
  side rule, …) re-place lights in the background (~3 s), with a
  "re-placing lights…" indicator; the old frame stays up meanwhile.
- **Save** writes through `write_config` (place/look split preserved).
  **Export** renders the configured quality preset offscreen (8K fits the
  16384 texture limit) to `output/`.
- `render --gpu` does the same export from the CLI.
- The CPU renderer stays as-is (reference + fallback). The `tune` window
  stays as the close-up scale view.

## 3. GPU renderer architecture

All geometry is static per scene build and uploaded once. Per frame only
uniforms change; per edit only the light attribute buffer is re-uploaded.

| Pass | What | Replaces (CPU) |
|---|---|---|
| Ground | Ground plane + zone polygons (residential yards, commercial, park/forest, water, industrial, dark), triangulated once with `shapely.constrained_delaunay_triangles` | `ground_pass` + `ground_tiles` (tile cache no longer needed) |
| Roads | World-width ribbons per segment (`segment.width` meters), road style color | `road_pass` (px-width lines) |
| Buildings | Extruded walls + roofs, face shade as today | `building_pass` mass |
| Windows | Procedural in the wall fragment shader: rows/cols from wall-local (u, z) with the config's floor height, pitch, margins, size; lit / Kelvin / brightness from a hash of (building seed, wall, row, col). Window emission goes to its own target and gets a small blur (`window_glow_px`) | `building_pass` windows (same rules, hash instead of Python RNG — not pixel-identical) |
| Ground pools | Deferred decals: one ground quad per pooled light (radius from `effective_pool_radius`), depth-tested against the scene, additively accumulated into an illumination target; soft knee applied to the sum in composite. Same falloff WGSL as `tune` | `illumination_pass` (2 m/px world map) |
| Cores + glows | Instanced sprites, source-occlusion test, same profile as `tune` | `light_pass` |
| Atmosphere | Horizon glow band + depth-based airlight veil from the depth buffer | `atmosphere_pass` |
| Composite | Stars (procedural hash in sky pixels), vignette, exposure, ACES, sRGB | `compositor` |

Visible behavior changes vs the CPU render (all improvements, but not
pixel-identical): pools no longer paint over building walls in front of
them; windows are lit by hash instead of Python RNG; roads have real world
width instead of distance-scaled pixel width.

Performance target: ≥30 fps at 1600×900 for Rochester on the M4 Pro. Pool
decals are cheap because each covers only its own pool's pixels.

## 4. Light table: live attribute edits

New `placement/light_table.py`: a structure-of-arrays built by the placers
alongside the `LightSource` list. Per light it stores what was placed and the
random draws it used, not the derived values:

- `kind` (streetlight / parking / sign / storefront / headlight / taillight /
  headlight cone), `pool` (road class + pool index for streetlights)
- `xy`, segment direction (cars, cones)
- uniform draws `u_height`, `u_brightness`, `u_color` (palette pick),
  `u_separation`

`evaluate_light_attributes(table, config)` recomputes every light's z,
brightness, color (Kelvin → RGB with the city-wide shift), intensity, beam /
bulb / falloff, glow radius from the *current* config in vectorized numpy
and packs the GPU buffers. That's the per-edit path: milliseconds for 260k
lights.

The placers keep producing identical lights for the CPU path (same RNG
call order), so this is additive; a test asserts the table evaluates to the
same values the `LightSource` objects carry.

Each UI field is tagged with the work it needs:
`render` (uniforms only) → `attributes` (re-evaluate table) →
`placement` (background re-place) → `scene` (buildings/zones rebuild: none in
the first pass; those fields are hidden).

## 5. Studio UI

Built from a hand-written spec (`gpu/studio_spec.py`), not reflected from
the schema, so every control is chosen deliberately. Each entry: config path,
label, tooltip, control, range/step, unit, work tag.

Controls by value kind:
- Kelvin → slider 1500–7000 K with a color swatch of the result
- min/max pairs (height, brightness, spacing, density) → one range slider
  (`drag_float_range2`) instead of two unrelated sliders
- hex colors → color picker
- color pools (sign, parking, storefront, head/taillight palettes) → list
  editor: color picker + weight per row, add/remove
- enums (`side`, `tonemap`) → combo
- booleans → checkbox
- everything gets a hover tooltip saying what it does in the picture
  (e.g. "Bulb fraction — how much of the pool is lit directly by the bulb;
  the rest is the dimmer reflector fade. Lower = smaller bright core.")

Panel layout (collapsing sections):
- **Streetlights** — per road class: `Highway (master)`, `Highway pool 0`,
  `Highway pool 1`, `Highway ramp (master)`, …; plus city-wide color shift.
  A master shows each field's shared value, or "mixed" (with the per-pool
  values in the tooltip) when pools differ. Editing a master field writes
  that field — only that field — to every pool of the class.
- **Parking lots**, **Signs**, **Storefronts** (commercial)
- **Cars** — headlights, taillights, density per road class
- **Windows** — lit fraction, Kelvin range, brightness, size/pitch/margins
- **Buildings** — wall/roof color, face shade
- **Ground** — zone colors, road colors
- **Atmosphere** — extinction distance, airlight (haze color/alpha), horizon
  glow, glow shape (steepness, wings, tail, cutoff)
- **Ground pools** — illumination brightness, knee start/max
- **Grade** — exposure, tonemap, vignette, stars
- Footer: Save, Export, fps, "re-placing lights…" status

Left out as stale or not used by the GPU path: `atmosphere.illumination_min_radius`
(unused), `zones.house.setback` (unused), `quality.ground_tile_resolution`
(unused), `zones.tile_*` and `quality.illumination_resolution_multiplier`
(CPU tiles/map only), `roads.preview` (pygame preview only), `devmode.*`,
`heat_haze.*` (no animation here), `glow_expansion_enabled` /
`scatter_distance` (kept only if still wanted — they currently default off).

## 6. Files

```
src/streets_at_night/gpu/
  city_renderer.py      # CityRenderer: pipelines + passes for the full scene
  city_buffers.py       # Scene → static GPU buffers (ground/zones/roads/buildings)
  light_buffers.py      # Light table → pool-decal + sprite instance buffers
  studio_spec.py        # The UI spec: sections, fields, tooltips, controls, work tags
  studio_controls.py    # imgui widgets per control kind (range, Kelvin, palette, …)
  studio_app.py         # Window, panel, edit → work routing, background re-place, Save/Export
  shaders/
    city_geometry.wgsl  # ground/zones/roads/buildings + procedural windows
    pool_decals.wgsl    # deferred ground pools (reuses illumination falloff fns)
    city_composite.wgsl # atmosphere + stars + grade
src/streets_at_night/placement/light_table.py
main.py                 # `studio` subcommand, `render --gpu`
```

## 7. Tests

- Light table: evaluated attributes equal the placed `LightSource` values;
  editing a pool's brightness changes only that pool's lights.
- Master semantics: editing one field on a master changes that field on all
  pools and nothing else; mixed detection.
- Spec coverage: every spec path resolves on `SceneConfig`; every
  renderer-consumed config field is in the spec or in the stale list.
- GPU parity (skipped without an adapter): pool decals vs numpy falloff,
  composite vs `compositor` math, procedural windows obey lit fraction and
  grid geometry.
- Offscreen export renders a small synthetic city without errors.

## 8. Phases (each ends with a working, testable state)

A. City renderer with static camera + `render --gpu` export (lights from
   today's `LightSource` list).
B. Light table + attribute re-evaluation + background re-placement.
C. Studio UI (spec, controls, masters, tooltips, Save/Export).
