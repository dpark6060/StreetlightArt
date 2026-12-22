# `tune` — Human-scale GPU light tuning

```bash
uv run streets-at-night tune
uv run streets-at-night --config scene_config_NewDevmode_Rochester.toml tune
```

Opens a wgpu (Metal) window with a small street scene at human scale and an
imgui panel. Use it to get one fixture right up close: lamp color, pool shape,
glow, window light. Then check it on the whole city in [`studio`](studio.md).

The scene: an east-west road, a small shop with lit windows, a sign, and
storefronts, a 4.7 m car, a 1.75 m person for scale, and 4 poles spaced at the
selected fixture's sampled spacing. Random draws use the config seed, so dragging
a slider doesn't reshuffle pole heights or colors underneath you.

`tune` takes no flags. The global `--config` flag (before `tune`) picks the TOML
to load and Save back to. If that file does not exist, Save is disabled.

## Camera

| Input | Action |
| --- | --- |
| Drag | Orbit |
| Shift + drag | Pan |
| Scroll | Zoom |
| `R` or **Reset view** | Back to the default view (45 m out, 15° down) |

## Panel

Top of the panel:

- **Road lights** / **Building lights** toggles: hide pole and car lights, or
  windows, the sign, and storefronts, to see one group alone.
- **On poles:** the fixture currently mounted on the 4 poles.

Tabs:

| Tab | What it edits |
| --- | --- |
| Road / Commercial | A combo of every streetlight pool (`Streetlight: <road type> (pool N)`), parking lot lights, headlights, and taillights. Picking a streetlight pool or parking mounts it on the poles. |
| Building | Window settings for all buildings and for the shop's window style (the same inspector as Studio's popouts), then signs and storefronts |
| Scene | Illumination brightness (0-255), ground-pool knee, grade (exposure, tone map), glow shape (`glow_*` atmosphere fields) |

Field editors reuse the devmode catalog and slider ranges
(`devmode/light_catalog.py`, `devmode/field_meta.py`). Car density, car
separation, and the citywide color shift aren't in `tune`; edit them in Studio.

Every edit rebuilds the scene and re-renders immediately. The footer has
**Save to `<file>`** (writes via `write_config`), **Reset view**, a status line,
and an fps readout.

## GPU and CPU parity

The light math (pool falloff, glow, knee, tone map) is a WGSL port of the CPU
passes. `tests/test_gpu_parity.py` renders on the GPU and compares against the
numpy functions. The test skips when no wgpu adapter is available.

## Related

- [`studio`](studio.md): the same tuning on the whole city
- [`devmode`](devmode.md): 2D synthetic-scene tuning in the tabbed UI
- [`docs/config.md`](../config.md): field reference
