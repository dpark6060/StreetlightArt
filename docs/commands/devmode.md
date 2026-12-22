# `devmode` — Live lighting & atmosphere tuning

```bash
uv run streets-at-night devmode
```

`devmode` is now an **alias that opens the [tabbed UI](ui.md) on its Devmode
tab** — the same view you get from `uv run streets-at-night ui --tab Devmode`.
The old standalone pygame window and its hand-written per-road-type slider panel
were removed in the UI rework; everything below describes the current tab.

**This is how you dial in the look** — light colors, glow, ground pools,
atmosphere, exposure — without hand-editing TOML and re-running `render`.
Adjust values, click **Rerender**, and when it looks right click **Save** to
write a TOML you can hand to [`render`](render.md).

Devmode renders a small test scene on the CPU. To tune against the whole city
live on the GPU, use [`studio`](studio.md); to tune one fixture at human scale
(road, shop, car, person, poles), use [`tune`](tune.md).

By default it renders a compact **synthetic scene** of 12 rows: one road per
road type (highway, major road, collector, residential, service) with
streetlights and cars, a car-only row, sign / parking / storefront rows, a row
of houses and apartment blocks with lit windows, and two parking-lot grid rows
(medium and high density). Each row has a text label and a red 4.7 m
car-length scale marker at its start. Flip the **Real Tiles** toggle to tune
against an actual strip of OSM road data instead: a corridor ±0.025° of
longitude (about 2.5 km per side) around the `[camera]` target, clipped from
the full roads cache once and then cached on its own. Roads only; there are no
zones, buildings, or commercial lights in the strip.

There is no highway-ramp row in the synthetic scene, so edits to the
**Streetlight: Highway Ramp** pools and the ramp car density only show with
Real Tiles on (or in `studio` / a render).

## Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--cache-dir` | `cache` | Base directory for OSM cache files (used by the Real Tiles mode). If the config sets `region_name`, the effective directory is `<cache-dir>/<region_name>` |

The old `--real-tiles` flag is gone — it's an in-panel toggle now. The global
`--config` flag picks the starting TOML (default: `scene_config.toml`).

## Layout

- **Left — render view** with a **minimap** overlaid in the bottom-left corner.
- **Right — control panel**, top to bottom:
  1. **Cam height / Focal height** fields (camera and target Z, in ENU meters).
  2. **Section list** — pick what to edit.
  3. **Property editor** — the controls for the selected section.
  4. **Action buttons** — `Rerender`, `Save`, and the **Real Tiles: ON/OFF** toggle.

Loading a different config is done from the UI's shared config bar (**Load**),
not from this panel.

## The section list

Two hand-built sections sit at the top, followed by one entry per **light kind**
the current config actually contains:

| Section | What it edits |
| --- | --- |
| Atmosphere | Extinction/airlight (`falloff_distance`), `scatter_distance`, glow alpha and steepness (`glow_max_alpha`, `glow_falloff_steepness`), the glow core/wing knobs (`glow_wing_exponent`, `glow_tail_strength`, `glow_cutoff_mult`), airlight strength (`haze_alpha`), `min_brightness_threshold`, ground-pool brightness (`illumination_brightness`), the `glow_expansion_enabled` and `haze_enabled` toggles, and the airlight `haze_color` |
| Devmode Camera | Position, target, and FOV of the devmode camera (ENU meters) |
| Streetlight: `<road type>` (pool N) | One entry **per fixture pool per road type** (Highway, Highway Ramp, Major Road, Collector, Residential, Service) — color temperature, saturation, beam angle, bulb fraction, reflector falloff, glow, illumination intensity, brightness/height/spacing ranges, side rule |
| Cars: Headlights / Taillights / Density / Separation | The matching group of car-light fields. Headlights include the forward ground cone (`beam_length`, `beam_angle_deg`); Density includes the highway-ramp range |
| Commercial: Signs / Parking / Storefronts | Per commercial light type: brightness, glow, color pool, and its ground pool. Signs and storefronts use the authored cone (radius / falloff / inner fraction); parking uses the physical beam (pole height range, beam angle, bulb fraction, reflector falloff) plus grid spacing |
| Illumination: Ground Pools | Soft-knee compression for overlapping ground light pools (`knee_start` / `knee_max`) |
| Streetlights: Global | The city-wide `color_temp_shift_k` lever (see below) |
| Grade | `exposure` in stops (slider −3 to +3, typed values can go further) and `tonemap` (`aces`; any other value clips instead of tone-mapping) |

Windows are not editable here. Edit `[windows]` in Studio (`Buildings > Windows`).

> **Per-pool editing.** Each streetlight *pool* is its own section, so editing
> "Streetlight: Highway (pool 0)" no longer collapses that road type's
> sodium/LED mix to one temperature — the old panel's foot-gun. Edit each pool
> independently to keep an authored mix. Pool numbers count only pools that
> have a profile, so a road type whose first entry is "no lights" still starts
> at pool 0. To set one field on every pool of a class at once, use the
> "(master)" sections in [`studio`](studio.md).

## The property editor (how it's built)

The editor is generated by reflecting over the selected light kind's config
dataclass, so every field shows up without per-section UI code. For each field:

- **numbers** → a slider + a value box you can also type into. The slider range
  comes from field-name rules in `devmode/field_meta.py` (e.g. any `beam_angle`
  field gets 10–170, any `height` field 0–30), and the label carries a unit
  suffix where one applies: `m`, `deg`, `K`, `stops`, or `m/car` for car
  density
- **booleans** → an ON/OFF toggle
- **strings** (e.g. a fixture's `side`) → a text field
- **weighted color pools** → an editable hex + weight row per color. Edit a
  color's hex or its weight inline; the count is fixed this version, so
  add or remove colors via the TOML directly

### Color swatches and the picker

Every `#RRGGBB` field — a section's color entry (e.g. Atmosphere's haze color)
and each hex row of a color pool — shows a small filled swatch beside its text
box. Click a swatch to open a color picker seeded with the current color; hit OK
and the picked color is written into the entry and applied exactly like typing
the hex by hand (Cancel or closing the dialog changes nothing). One picker is
open at a time, and it closes when you switch sections. Camera and minimap input
is ignored while the picker or the save dialog is open.

### Sliders never clamp your values

Slider ranges are *typical editing* ranges, not hard caps. A value the config
already holds is always representable — if it sits at or above a slider's max,
the range widens to give headroom — and **typing a value beyond the range
expands the range to fit it** rather than clamping. The UI imposes no artificial
ceiling; type what you want.

### Edits apply immediately

Moving a slider, finishing a value box, or flipping a toggle writes into the
in-memory working config **right away**. So you can edit one light kind, switch
to another, come back, and your earlier edits are still there. (Disk is only
touched on **Save**.) Each edit also drops the UI's cached city scene, so the
Preview and Render tabs rebuild with it.

## The minimap

The bottom-left overlay is a top-down map of the scene with two dots:

- **Cyan** = camera, **orange** = focal point (target).
- **Drag either dot** to move it in X/Y (the view re-renders as you drag).
- Height is 2D-independent, so set Z with the **Cam height** / **Focal height**
  fields above the section list.

Dragging writes the new position into the devmode camera config and moves the
live camera to match.

## Camera navigation

The same keys as [`preview`](preview.md) move the camera in the render view
(only while the cursor is over the view); it shows a cheap frame while moving and
a full-quality frame once you settle:

| Key / input | Action |
| --- | --- |
| W / S / A / D | Move forward / back / strafe |
| Q / E | Raise / lower altitude |
| Left Shift (held) | 3× movement speed |
| ↑ / ↓ / ← / → | Tilt and pan |
| `+` / `-` | Zoom (adjust FOV) |
| Scroll wheel | Adjust altitude |
| Right-click drag | Rotate view |
| `R` | Reset camera |

`ESC`, `P`, and `C` do **not** quit / screenshot / save here — those were the old
standalone-window bindings. Use **Save** to persist your work and the
**minimap + height fields** or the **Devmode Camera** section to set the camera.

## Workflow

1. Pick a section and adjust values (drag sliders or type exact numbers).
2. Click **Rerender**. In synthetic mode this rebuilds the scene from scratch;
   with Real Tiles on it re-places the lights on the already-loaded strip (no
   OSM reload). A rebuild is required because most light parameters (color,
   beam angle, height, spacing) are baked in when lights are placed, so a value
   change only shows after a rebuild.
3. Repeat until it looks right.
4. Click **Save**. With a config loaded it writes back to that file; with none
   loaded it prompts for a path and writes the full config. If the config is a
   place file layered over a look (`look = "looks/night.toml"`), every light,
   atmosphere, grade, and buildings edit lands in the **shared look file**, and
   only the devmode camera and other place sections go to the place file. See
   [Layered configs](ui.md#layered-configs-place--look).
5. Render it at print quality:

```bash
uv run streets-at-night render --config <your_saved>.toml --quality high
```

To iterate across sessions, load an existing TOML from the config bar.

## `color_temp_shift_k` — the global retrofit lever

`color_temp_shift_k` is a single additive Kelvin offset applied to **all**
streetlights at once — "retrofit the whole city from sodium to LED in one
number," on top of the per-pool colors. It's editable in the **Streetlights:
Global** section, or directly in `[lights.streetlights]` of your TOML.

## Notes

- Saved TOMLs are complete round-trips: every field the panel shows is written
  back, including color temperature, saturation, beam angle, bulb/reflector
  shape, the glow wing knobs, `color_temp_shift_k`, the knee, grade, and all
  atmosphere fields.
- Streetlight and parking ground pools are derived physically from **pole
  height + beam angle**, so those sections expose `beam_angle_deg` rather than
  an explicit radius. The outer radius is `height × tan(beam / 2)`; inside
  `bulb_fraction` of it the pool follows the plain inverse-square curve, and
  past that it fades to zero with `reflector_falloff`. Peak strength scales with `(13.5 m / height)²`,
  so shorter poles give smaller, brighter pools. See
  [`streetlight_tuning.md`](../streetlight_tuning.md).
- Headlights cast one forward ground cone per car (`beam_length`,
  `beam_angle_deg`, falloff, inner fraction), whichever way the car faces the
  camera. Taillights, signs, and storefronts use the authored round cone
  (`illumination_radius` / `falloff` / `inner_fraction`).

## Related config

- [`[lights.streetlights]`](../config.md) — fixture pools, color temperature, beam angle, master shift
- [`[lights.illumination]`](../config.md) — ground-pool soft knee
- [`[atmosphere]`](../config.md) — extinction, airlight, glow wings, vignette
- [`[grade]`](../config.md) — exposure and tone map
- [`[devmode]`](../config.md#devmode) — devmode camera + render-resolution defaults
