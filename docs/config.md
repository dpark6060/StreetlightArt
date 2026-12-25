# `scene_config.toml` reference

Every parameter that controls scene generation, rendering, and animation comes from a TOML config file, `scene_config.toml` at the project root unless you pass `--config`. The file is **optional**. If it doesn't exist, all defaults are used. You only need to specify values you want to override; everything else falls back to built-in defaults defined in `src/streets_at_night/config/defaults.py`. The defaults listed below are those built-in values. The shipped `looks/night.toml` overrides many of them.

Deep merge applies at every nesting level, so you can override a single sub-key without repeating the whole section. The exception is **list-valued** keys (e.g. `[[heat_haze.layers]]`, `[[lights.streetlights.highway]]`): providing any entries replaces the entire default list. Keys that aren't in the schema are ignored.

## Sections

- [Place and look files](#place-and-look-files)
- [`[camera]`](#camera)
- [`[bounds]`](#bounds)
- [`[quality.low]` / `[quality.medium]` / `[quality.high]`](#qualitylow--qualitymedium--qualityhigh)
- [`seed`](#seed)
- [`region_name`](#region_name)
- [`[roads.export.<road_type>]`](#roadsexportroad_type)
- [`[roads.preview.<road_type>]`](#roadspreviewroad_type)
- [`[zones.colors]`](#zonescolors)
- [`[zones.house]`](#zoneshouse)
- [`[zones.house.exterior_colors]`](#zoneshouseexterior_colors)
- [`[zones]` tile settings](#zones-tile-settings)
- [`[lights.streetlights]`](#lightsstreetlights)
- [Light rendering: glow vs ground pool](#light-rendering-glow-vs-ground-pool)
- [`[lights.cars]`](#lightscars)
- [`[lights.commercial]`](#lightscommercial)
- [`[lights.illumination]`](#lightsillumination)
- [`[buildings]`](#buildings)
- [`[windows]`](#windows)
- [`[atmosphere]`](#atmosphere)
- [`[grade]`](#grade)
- [`[terrain]`](#terrain)
- [`[skyline]`](#skyline)
- [`[weather]`](#weather)
- [`[water]`](#water)
- [`[relief]`](#relief)
- [`[vibes.<name>]`](#vibesname)
- [`[stars]`](#stars)
- [`[moon]`](#moon)
- [`[heat_haze]`](#heat_haze)
- [`[devmode]`](#devmode)
- [Examples](#examples)

---

## Place and look files

A config can be split in two: a **place** file that says where a city is and how it's framed, and a shared **look** file that says how the night looks. The place file names its look with a top-level key, relative to the place file:

```toml
look = "looks/night.toml"
```

Loading merges `DEFAULTS` ← look ← place, so a city can still override any single look value. A look file can't name its own `look` (no nesting), and a missing look file is an error.

The place file owns these top-level keys: `look`, `region_name`, `bounds`, `camera`, `devmode`, `seed`, `terrain`, `skyline`, `weather`. Everything else (`lights`, `atmosphere`, `grade`, `buildings`, `roads`, `zones`, `quality`, `stars`, `heat_haze`, `water`, `relief`, `vibes`) belongs to the look.

Saving from devmode, `tune`, or `studio` splits the config back apart: place keys go to the place file, everything else to the look file. A look value the place file already overrides stays in the place file, so a city's override never leaks into the shared look. A config with no `look` key is self-contained and saves to one file.

Shipped place files: `scene_config.toml` (San Bernardino, flat) and `scene_config_SanBernardino_Terrain.toml` (the same with [terrain](#terrain) on and a higher camera) and `scene_config_NewDevmode_Rochester.toml`, `scene_config_LosAngeles.toml`, `scene_config_Chicago.toml`, `scene_config_Seattle.toml` and `scene_config_NewYork.toml` (all with the [skyline](#skyline) on) point at `looks/night_v2.toml`.

## `[camera]`

Camera position and orientation in WGS84.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `lat` | float | 34.2349 | Camera latitude |
| `lon` | float | -117.3116 | Camera longitude |
| `altitude_ft` | float | 5186.0 | Camera height in feet |
| `target_lat` | float | 34.1083 | Look-at point latitude |
| `target_lon` | float | -117.2968 | Look-at point longitude |
| `target_altitude_ft` | float | 1000.0 | Look-at point height in feet |
| `fov` | float | 60.0 | Field of view in degrees |
| `near` | float | 100.0 | Near clipping plane in meters |
| `far` | float | 60000.0 | Far clipping plane in meters |

The ENU origin is the camera/target midpoint, and the UTM zone is derived from that origin, so any city projects correctly.

Used by: [`render`](commands/render.md), [`preview`](commands/preview.md), [`animate`](commands/animate.md), `studio`.

## `[bounds]`

Bounding box for the OSM data download. The larger this is, the longer the initial download and the more segments in the scene.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `north` | float | 34.35 | Northern edge in degrees |
| `south` | float | 33.95 | Southern edge in degrees |
| `east` | float | -117.05 | Eastern edge in degrees |
| `west` | float | -117.55 | Western edge in degrees |

Used by: [`verify`](commands/verify.md), [`render`](commands/render.md), [`preview`](commands/preview.md).

## `[quality.low]` / `[quality.medium]` / `[quality.high]`

Output resolution for static renders. Also controls the internal illumination resolution of the CPU renderer.

| Key | Type | Default (low / medium / high) | Description |
| --- | --- | --- | --- |
| `width` | int | 1920 / 3840 / 7680 | Output width in pixels |
| `height` | int | 1080 / 2160 / 4320 | Output height in pixels |
| `illumination_resolution_multiplier` | float | 0.5 / 0.75 / 1.0 | Scale factor for the CPU light buffer's resolution. Not used by the GPU renderer. |
| `ground_tile_resolution` | float | 4.0 / 2.0 / 1.0 | Unused. Parsed but nothing reads it. |

Used by: [`render`](commands/render.md) (CPU and `--gpu`), `studio` Export, [`preview`](commands/preview.md) (for screenshots).

## `seed`

Top-level integer seed for reproducible procedural generation (house colors, light placement, star field). Default: `42`.

## `region_name`

Optional top-level string naming the city, e.g. `"san_bernardino"`. It's used as a suffix on the flat-map output filename and is part of the scene-cache key, so two cities with otherwise matching settings don't share caches. Default: unset.

## `[roads.export.<road_type>]`

Road colors and widths for the **export** render path. Defaults are very dark asphalt tones. Roads are barely visible without illumination, but slightly brighter than the surrounding ground (`#080706`), so they pop where streetlights and car headlights illuminate them. The GPU renderer uses `color` for its road ribbons and ignores `width`.

Each road type (`highway`, `major_road`, `collector`, `residential`, `service`, `minor`) has two fields:

| Field | Type | Description |
| --- | --- | --- |
| `color` | str | Hex color of the road line |
| `width` | int | Base line width in pixels (scaled by perspective distance) |

Highway ramps (`motorway_link` / `trunk_link`, road type `highway_ramp`) have no style entry of their own. They're drawn with the `highway` style but get their own streetlight pool and traffic density.

Defaults:

| Road Type | Color | Width |
| --- | --- | --- |
| `highway` | `"#141210"` | 4 |
| `major_road` | `"#121010"` | 3 |
| `collector` | `"#100E0E"` | 2 |
| `residential` | `"#0E0C0C"` | 1 |
| `service` | `"#0C0A0A"` | 1 |
| `minor` | `"#0A0908"` | 1 |

## `[roads.preview.<road_type>]`

Road line colors and widths for the **interactive preview**. Same structure as export, but defaults are bright colors for easy navigation. Ramps use the `highway` entry here too.

| Road Type | Color | Width |
| --- | --- | --- |
| `highway` | `"#FFD700"` (gold) | 4 |
| `major_road` | `"#FF6B35"` (orange) | 3 |
| `collector` | `"#FFFFFF"` (white) | 2 |
| `residential` | `"#888888"` (gray) | 1 |
| `service` | `"#555555"` (dark gray) | 1 |
| `minor` | `"#64647A"` (slate) | 1 |

## `[zones.colors]`

Base fill colors for each zone type. These represent very dark night ambient light. In production use they are nearly black. Set bright colors here when debugging zone boundaries.

| Key | Default | Controls |
| --- | --- | --- |
| `commercial` | `"#0A0A0C"` | Commercial and retail areas |
| `industrial` | `"#080808"` | Industrial areas |
| `park_forest` | `"#040804"` | Parks, gardens, forests |
| `water` | `"#040408"` | Water bodies |
| `road_surface` | `"#0C0C0C"` | Road surface fill in CPU ground tiles |
| `default_ground` | `"#080706"` | Unzoned areas |

## `[zones.house]`

Parameters for synthetic houses, which fill residential zones where OSM has almost no buildings. They line both sides of the zone's local roads, turned to face them, and keep 5 m clear of every road's edge. A zone no local road reaches gets a plain grid. Houses render as extruded buildings with lit windows (see [`[buildings]`](#buildings)); they no longer emit point lights. All of these are baked in at scene build.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `yard_base_color` | str | `"#060A04"` | Base hex color for yard fill |
| `yard_variation` | int | 2 | Per-channel RGB noise added to yard color |
| `footprint_coverage` | float | 0.65 | Fraction of lot area covered by house footprint |
| `lot_width` | float | 15.0 | Synthetic lot width in meters |
| `lot_depth` | float | 25.0 | Synthetic lot depth in meters |
| `setback` | float | 10.0 | Distance from the road's edge to the front of a house, in meters |

## `[zones.house.exterior_colors]`

Weighted color pool for house exterior color selection. Each entry is a `["#hexcolor", weight]` pair. Higher weight = more likely to be picked. The default pool has five near-black browns at weight 1.0.

```toml
[zones.house.exterior_colors]
colors = [
    ["#0D0A08", 1.0],
    ["#0C0907", 1.0],
    ["#0B0808", 1.0],
    ["#0A0907", 1.0],
    ["#0C0A09", 1.0],
]
```

## `[zones]` tile settings

Used only by the CPU export's ground tile cache.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `tile_size_meters` | float | 256.0 | World-space size of each ground tile in meters |
| `tile_resolution_px` | int | 128 | Pixel resolution per tile |

## `[lights.streetlights]`

Streetlight fixtures per road type. Each road type (`highway`, `highway_ramp`, `major_road`, `collector`, `residential`, `service`) has a pool of weighted fixture entries. One entry is drawn from the pool by weight per road: segments that share a road type and OSM road key share one pick, so both carriageways of a named highway match. Unkeyed segments pick their own. A `profile`-less entry (just `weight`) is the unlit share for that road type. See [`streetlight_tuning.md`](streetlight_tuning.md) for researched values.

One section-level key sits beside the pools:

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `color_temp_shift_k` | float | 0.0 | City-wide Kelvin offset added to every streetlight's `color_temp_k`. Raise it to push the whole scene from sodium toward LED in one edit. |

Each fixture profile has these fields:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `weight` | float | required | Relative probability this fixture is picked (on the pool entry, not the profile) |
| `color_temp_k` | float | required | Lamp color as a blackbody temperature. ~2000 K is high-pressure sodium, 2700-3000 K warm LED, 4000-5000 K white LED. |
| `saturation` | float | 1.0 | Pushes the color past the pure blackbody color (>1) or toward gray (<1). Sodium reads best around 1.2-1.4. |
| `height_min` / `height_max` | float | required | Pole height range in meters |
| `brightness_min` / `brightness_max` | float | required | Brightness range of the lamp itself (its core and glow) |
| `glow_radius` | float | required | Radius of the glow halo in meters |
| `beam_angle_deg` | float | required | Full cone angle. Sets the pool's outer edge: radius = height × tan(angle / 2). Near 180 the pool gets very wide. |
| `illumination_intensity` | float | required | Strength of the ground pool, independent of how bright the lamp looks |
| `bulb_fraction` | float | 1.0 | Share of the pool radius lit directly by the bulb. Past it only the reflector lights the ground and the pool fades out. |
| `reflector_falloff` | float | 1.0 | Fade exponent for the outer reflector band. 1 is gentle; higher dies off faster for a tighter pool. |
| `road_stretch` | float | 1.0 | How many times longer the pool is along the road, and how many times narrower across it. 1 is round; total light stays the same. |
| `at_intersections` | bool | false | One pole with a round pool at every intersection, and each block divided evenly at about the spacing, on one side of the road (`side` is ignored). Driveways and alleys don't count as intersections. |
| `intersection_boost` | float | 1.0 | Times the ground light of the poles at intersections. Needs `at_intersections`. |
| `spacing_min` / `spacing_max` | float | required | Distance between poles along the road in meters |
| `side` | str | required | Placement side: `"both"`, `"alternating"`, or `"one"` |

The ground pool is always physical: inverse-square with cosine incidence, `1 / (1 + (r/h)^2)^1.5`, cut off at `h × tan(beam/2)`. The peak is scaled by `(13.5 m / h)^2`, so a shorter pole gives a smaller, brighter pool and total light depends on intensity alone. With `bulb_fraction = 1.0` and `reflector_falloff = 1.0` you get a single-cutoff pool. The pool is centered on the road, up to 4 m in from the pole, the way a lamp's arm and tilt aim it.

One-way highway and ramp segments are lit on their right-hand (outer) edge only, whatever `side` says, so a divided highway's median rows don't double up. Near-duplicate poles where ways overlap or ramps merge are removed after placement.

A profile without `color_temp_k` or `beam_angle_deg` fails to load with a message about the Kelvin/beam-angle migration. The old `color` and `illumination_radius` profile fields are gone.

Default pools (all lit profiles use the same height, brightness, glow, beam, intensity, and spacing within a road type; only color varies):

| Road type | Pool mix | Height (m) | Brightness | Glow (m) | Beam (deg) | Intensity | Spacing (m) | Side |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `highway` | 90% 2000 K sodium, 10% 5000 K LED | 12-15 | 0.85-1.0 | 25 | 150 | 0.9 | 40-60 | both |
| `highway_ramp` | 100% 2000 K sodium | 10-12 | 0.7-0.85 | 20 | 150 | 0.7 | 50-70 | both |
| `major_road` | 55% 2000 K, 35% 5000 K, 10% 2700 K | 8-10 | 0.75-0.9 | 18 | 148 | 0.75 | 35-50 | both |
| `collector` | 40% 2000 K, 40% 5000 K, 20% 2700 K | 7-9 | 0.65-0.85 | 14 | 140 | 0.65 | 45-65 | alternating |
| `residential` | 25% unlit, 30% 2700 K, 25% 5000 K, 15% 2000 K, 5% 2400 K decorative | 5-7 (decorative 4-5) | 0.5-0.7 (decorative 0.45-0.65) | 10 (decorative 8) | 136 | 0.5 (decorative 0.45) | 80-120 (decorative 60-80) | one (decorative both) |
| `service` | 70% unlit, 20% 5000 K, 10% 2000 K | 4-6 | 0.4-0.6 | 8 | 135 | 0.4 | 80-150 | one |

Saturation defaults per color: 2000 K uses 1.3, 2400/2700 K use 1.1, 5000 K uses 1.0. No default profile sets `bulb_fraction`, `reflector_falloff`, `road_stretch`, `at_intersections` or `intersection_boost`.

To override a road type's fixture pool, replace the entire pool for that road type. The example below replaces highway lights with a single fixture type (cool LED white):

```toml
[[lights.streetlights.highway]]
weight = 1.0

[lights.streetlights.highway.profile]
color_temp_k = 5000.0
saturation = 1.0
height_min = 12.0
height_max = 15.0
brightness_min = 0.85
brightness_max = 1.0
glow_radius = 25.0
beam_angle_deg = 150.0
illumination_intensity = 0.9
bulb_fraction = 0.4
reflector_falloff = 2.0
spacing_min = 40.0
spacing_max = 60.0
side = "both"
```

## Light rendering: glow vs ground pool

Every light has two independent visual effects that run in separate render passes.

**Glow** (`glow_radius`, `sign_glow_radius`, ...) is the halo around the light source itself, drawn in `light_pass.py` into the linear light buffer. Measured in world meters; projected to screen pixels via `glow_radius / camera_distance × focal_length`, and dropped when it's under 2 px. The halo is a gaussian core plus a power-law glare tail, shaped by the `glow_*` keys in [`[atmosphere]`](#atmosphere). When `glow_expansion_enabled` is on, the radius grows with distance as `glow_radius × (1 + distance / scatter_distance)`. A bright core disc is drawn on top.

**Ground pool** is the light falling on the ground, accumulated in world space in `illumination_pass.py` (a top-down illumination map, sampled through the per-pixel ground raycast). Streetlights and parking lights use the physical pool described under [`[lights.streetlights]`](#lightsstreetlights). Signs, storefronts, and taillights use an authored cone: flat at full strength out to `*_illumination_inner_fraction × radius`, then fading with the `*_illumination_falloff` curve to `*_illumination_radius`. Headlights cast one directional cone along the car's travel bearing. Pool peak = `illumination_brightness / 255 × illumination_intensity × brightness after extinction`. Stacked pools are compressed by the soft knee in [`[lights.illumination]`](#lightsillumination).

**How they interact:** the two passes are completely independent. Glow is "light in the air"; the pool is "light on the ground." Zeroing out either has no effect on the other. Both add into the unclamped linear buffer, so overlapping pools and halos accumulate, and only the compositor tone-maps.

**Quick tuning:**

| Goal | What to change |
| --- | --- |
| Larger halo | Increase `glow_radius` |
| Brighter halos everywhere | Increase `glow_max_alpha` in `[atmosphere]` |
| Wider streetlight pool | Increase `beam_angle_deg` or pole height |
| Brighter streetlight pool | Increase `illumination_intensity` |
| Tight bright core with a faded edge | Lower `bulb_fraction`, raise `reflector_falloff` |
| Light that follows the road and stops near the curb | Raise `road_stretch` |
| Brighter ground pools everywhere | Increase `illumination_brightness` in `[atmosphere]` |
| Distant lights bloom more | Enable `glow_expansion_enabled` and decrease `scatter_distance` |
| Keep halo, remove ground pool | Set `illumination_intensity = 0.0` |

## `[lights.cars]`

Controls car density, lamp brightness, headlight beams, taillight spill, and color pools. Every car is a headlight pair plus a taillight pair.

**Traffic:**

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `separation_min` / `separation_max` | float | 1.6 / 2.4 | Distance between a car's two lamps in meters |

Each road class has four more keys, named `<key>_<class>` (for example
`density_highway`). Minor roads use the residential ones.

| Class | `density_` (cars per km) | `min_gap_` (m) | `platoon_` | `speed_` (m/s) |
| --- | --- | --- | --- | --- |
| `highway` | 26.7 | 30.0 | 0.3 | 29.0 |
| `ramp` | 4.8 | 20.0 | 0.1 | 18.0 |
| `major` | 16.7 | 15.0 | 0.5 | 18.0 |
| `collector` | 8.7 | 12.0 | 0.3 | 13.0 |
| `residential` | 3.6 | 10.0 | 0.0 | 11.0 |
| `service` | 1.8 | 8.0 | 0.0 | 5.0 |

- `density_*`: cars per km of road, both directions together. 0 = no cars.
- `min_gap_*`: smallest distance between two cars in a lane. Capped at 90% of
  the average gap.
- `platoon_*`: share of cars, 0 to 1, that follow the car ahead at the smallest
  distance. The other gaps are the smallest distance plus an exponentially
  distributed stretch of open road (Cowan's M3 headway model).
- `speed_*`: driving speed, used by Studio's View > Moving cars only.

Files with the old `density_<class>_min` / `_max` spacings in meters still load:
each pair becomes `1000 / average spacing` cars per km.

**Headlights:** one directional ground cone per car along its travel bearing.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `headlight_brightness_min` / `headlight_brightness_max` | float | 0.7 / 0.9 | Lamp brightness range |
| `headlight_glow_radius` | float | 8.0 | Glow halo radius in meters |
| `headlight_illumination_intensity` | float | 0.6 | Beam strength on the road |
| `headlight_beam_length` | float | 25.0 | How far ahead the beam reaches, in meters |
| `headlight_beam_angle_deg` | float | 40.0 | Full horizontal beam angle |
| `headlight_illumination_inner_fraction` | float | 0.3 | Share of the beam length at full strength before it fades |
| `headlight_illumination_falloff` | float | 1.5 | Fade curve toward the beam's end; higher fades sooner |

**Taillights:** a small round red spill behind the car.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `taillight_brightness_min` / `taillight_brightness_max` | float | 0.3 / 0.5 | Lamp brightness range |
| `taillight_glow_radius` | float | 3.0 | Glow halo radius in meters |
| `taillight_illumination_radius` | float | 2.0 | Spill radius in meters |
| `taillight_illumination_intensity` | float | 0.1 | Spill strength |
| `taillight_illumination_inner_fraction` | float | 0.0 | Share of the spill at full strength before it fades |
| `taillight_illumination_falloff` | float | 2.0 | Fade curve of the spill edge |

### `[lights.cars.headlight_colors]` / `[lights.cars.taillight_colors]`

Weighted color pools for car headlights and taillights. Each entry is `["#hexcolor", weight]`.

Default headlight pool: 50% bright white, 30% warm white, 15% yellow, 5% blue-white HID.

Default taillight pool: 60% red, 25% dark red, 15% red-orange.

```toml
[lights.cars.headlight_colors]
colors = [
    ["#FFFFFF", 0.5],
    ["#FFF4E0", 0.3],
    ["#FFEE80", 0.15],
    ["#CCE0FF", 0.05],
]

[lights.cars.taillight_colors]
colors = [
    ["#FF2020", 0.6],
    ["#CC1010", 0.25],
    ["#FF3010", 0.15],
]
```

## `[lights.commercial]`

Controls signs, parking lots and storefronts in commercial zones, and wall lights on low commercial buildings. Each sub-type has a color pool (`sign_colors`, `parking_colors`, `storefront_colors`, `wall_light_colors`, same `colors = [...]` format as the car pools), a brightness range, a glow radius, and a ground pool.

**Sign lights** (authored cone spill):

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `sign_brightness_min` / `sign_brightness_max` | float | 0.6 / 0.9 | Brightness range |
| `sign_glow_radius` | float | 12.0 | Glow halo radius in meters |
| `sign_illumination_radius` | float | 20.0 | Ground spill radius in meters |
| `sign_illumination_intensity` | float | 0.7 | Spill strength |
| `sign_illumination_inner_fraction` | float | 0.0 | Share of the spill at full strength before it fades |
| `sign_illumination_falloff` | float | 2.0 | Fade curve of the spill edge |

Default sign color pool: 35% warm white, 12% red, 12% blue, 10% green, 10% yellow, 8% purple, 8% orange, 5% pink.

**Parking lot lights** (pole-mounted, physical pool like a streetlight):

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `parking_brightness_min` / `parking_brightness_max` | float | 0.75 / 0.9 | Brightness range |
| `parking_glow_radius` | float | 1.5 | Glow halo radius in meters |
| `parking_height_min` / `parking_height_max` | float | 8.0 / 12.0 | Pole height range in meters |
| `parking_beam_angle_deg` | float | 160.0 | Full cone angle; pool radius = height × tan(angle / 2) |
| `parking_bulb_fraction` | float | 0.3 | Share of the pool lit directly by the bulb |
| `parking_reflector_falloff` | float | 3.0 | Fade exponent of the outer reflector band |
| `parking_illumination_intensity` | float | 0.8 | Pool strength |
| `parking_grid_spacing_min` / `parking_grid_spacing_max` | float | 40.0 / 45.0 | Grid spacing between lot poles in meters |

| `parking_by_property` | bool | false | Off: one pole grid covers all open ground of a commercial zone. On: each building gets its own lot (below). `looks/night_v2.toml` has it on |

With `parking_by_property`, roads cut each commercial zone into blocks, and each block is divided so that ground belongs to its nearest building. Buildings that touch, and small ones within 15 m of each other, share a property. A lot goes on one side of the building, usually toward the road, or where OSM has parking aisles. It lines up with the building and has one color, brightness, pole height and spacing.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `parking_share` | float | 0.85 | Share of properties with a building that have a lot |
| `parking_lot_size_min` / `parking_lot_size_max` | float | 0.8 / 2.5 | Lot area as a multiple of the building's footprint; always between 600 m² and 4 ha |
| `parking_ring_share` | float | 0.3 | Share of lots up to 6,000 m² whose poles ring the edge, at 0.6 times the spacing, instead of standing in a grid |
| `parking_leftover_dark` / `_yard` / `_driveway` | float | 0.5 / 0.25 / 0.25 | How often the rest of the ground, in parts of up to 3 ha, is dark, has a few scattered poles, or has lights along its driveway. A part with no mapped driveway stays dark. Blocks without buildings only get this |
| `parking_yard_spacing_min` / `parking_yard_spacing_max` | float | 60.0 / 110.0 | Rough distance between scattered yard poles in meters |

Default parking color pool: 70% LED white, 30% sodium. Each lot picks one color.

**Storefront lights** (authored cone spill):

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `storefront_brightness_min` / `storefront_brightness_max` | float | 0.5 / 0.7 | Brightness range |
| `storefront_glow_radius` | float | 8.0 | Glow halo radius in meters |
| `storefront_illumination_radius` | float | 12.0 | Ground spill radius in meters |
| `storefront_illumination_intensity` | float | 0.5 | Spill strength |
| `storefront_illumination_inner_fraction` | float | 0.0 | Share of the spill at full strength before it fades |
| `storefront_illumination_falloff` | float | 2.0 | Fade curve of the spill edge |
| `storefront_spacing_min` / `storefront_spacing_max` | float | 5.0 / 8.0 | Spacing between storefront lights along a building face in meters |

Default storefront color pool: 60% warm white, 25% warm yellow, 15% fluorescent.

**Wall lights** (authored cone spill): evenly spaced fixtures around the outside of low commercial buildings. A building qualifies when its class is commercial (its OSM kind, else standing outside every residential zone), it is no taller than `wall_light_max_building_height` and its footprint is at least `wall_light_min_building_area`. Color, brightness, height and spacing are picked once per building.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `wall_light_brightness_min` / `wall_light_brightness_max` | float | 0.5 / 0.8 | Brightness range |
| `wall_light_glow_radius` | float | 1.5 | Glow halo radius in meters |
| `wall_light_height_min` / `wall_light_height_max` | float | 3.0 / 5.0 | Mounting height in meters, never above the roof |
| `wall_light_illumination_radius` | float | 9.0 | Ground spill radius in meters |
| `wall_light_illumination_intensity` | float | 0.8 | Spill strength |
| `wall_light_illumination_inner_fraction` | float | 0.0 | Share of the spill at full strength before it fades |
| `wall_light_illumination_falloff` | float | 1.5 | Fade curve of the spill edge |
| `wall_light_spacing_min` / `wall_light_spacing_max` | float | 12.0 / 20.0 | Spacing along the walls in meters |
| `wall_light_share` | float | 0.8 | Share of qualifying buildings that have them (0 turns them off) |
| `wall_light_max_building_height` | float | 12.0 | Tallest building that gets them, in meters |
| `wall_light_min_building_area` | float | 300.0 | Smallest footprint that gets them, in square meters |

Default wall light color pool: 45% warm white, 35% neutral, 20% cool white.

## `[lights.illumination]`

A soft knee applied once to the finished ground illumination map, taming blown-out patches where parking-lot and storefront pools stack on top of each other. Values below `knee_start` pass through unchanged; above it they compress smoothly and asymptote toward `knee_max`, so overlapping pools still read brighter than a single pool but can never blow out. Set `knee_max <= knee_start` to disable it entirely.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `knee_start` | float | 1.5 | Linear intensity where compression begins; below this the map is untouched |
| `knee_max` | float | 4.0 | Asymptotic intensity ceiling the compressed values approach but never reach |

## `[buildings]`

Extruded building masses (walls and roofs) from OSM footprints and residential house lots. Lit windows are configured in [`[windows]`](#windows). Omit the whole section, or set `enabled = false`, to skip buildings. Every key here except `reflectance` is part of the scene cache key.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `true` | Master switch |
| `floor_height_m` | float | 3.2 | Height per `building:levels` level |
| `height_jitter` | float | 0.12 | Random fractional jitter applied only to heights that fall back to `height_defaults` (a real `height` tag or level count is used as-is) |
| `building_max_distance_m` | float | 12000.0 | Buildings farther than this are not drawn |
| `wall_color` | str | `"#0B0A09"` | Base wall color |
| `roof_color` | str | `"#080807"` | Roof color |
| `face_shade_strength` | float | 0.2 | How different walls facing different directions look (a fixed moonlight cue) |
| `reflectance` | float | 0.4 | How much light walls and roofs catch from nearby pools (0 to 1) |

`reflectance` applies to `render`, `render --gpu` and Studio. Streetlights, parking lights and headlights wash the walls that face them, brightest near the ground and gone 6 m up, plus 0.15 m per meter between the wall and the light. A wall can end up brighter than the ground in front of it, since light from a distant pole meets it more squarely. A roof is lit only by lights above it. Signs, storefronts and taillights light only the ground, and buildings cast no shadows on each other. At 0, buildings stay dark. Above 0 the CPU `render` also stops ground pools from showing through the buildings in front of them, which it does at 0 (the GPU never shows them).

Each building is classed `residential` or `commercial` at scene build: by its OSM `building` tag when the tag is specific (house, apartments, ... vs retail, office, ...), otherwise by whether it stands in a residential zone. The class and the building's height pick its window style.

The old `window_*` keys moved to `[windows]`. A `[buildings]` table that still has them fails to load with a message saying so.

### `[buildings.height_defaults]`

Height in meters by OSM `building` tag, used when a footprint has neither a `height` nor a `building:levels` tag. Unknown tags use `default`.

| Tag | Default height (m) |
| --- | --- |
| `house`, `detached`, `residential`, `garage` | 4.5 |
| `apartments` | 9.6 |
| `retail`, `commercial`, `office` | 6.5 |
| `industrial`, `warehouse` | 8.0 |
| `default` | 5.0 |

## `[windows]`

Lit windows on every building. Not part of the scene cache key, so window edits never force a scene rebuild. Ranges are written `[lo, hi]`; each building picks its own value from every range, so neighboring buildings get different window shapes.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `glow_m` | float | 0.5 | Soft blur around windows, in meters on the wall. Shrinks with distance and is dropped under 2 px |
| `glow_fade_px` | range | `[4.0, 12.0]` | Glow fades out as windows get taller on screen: full glow below the low end (px), none above the high end. Keeps close-up windows sharp; distant views are unaffected |
| `wall_glow` | float | 0.4 | How much light lit windows cast on the wall around them. 0 leaves walls dark; 1 is about all the light the windows give. GPU city renderer only |
| `wall_glow_reach_m` | float | 25.0 | How far that light spreads, in meters. More lights walls more evenly with the same light in all; under about 10 it makes spots around single windows |
| `extinction_strength` | float | 1.0 | How much distant windows dim through the air. 0 = no fade, 1 = same extinction as lamps |
| `max_distance_m` | float | 6000.0 | Windows farther than this are not drawn |

### `[windows.styles.<name>]`

One table per window style. A building uses the style whose `base` matches its class and whose `min_height_m` is the highest one at or below its height. Every base needs a style with `min_height_m = 0`. To add a style or a height band, add a table; it shows up in Studio's `Buildings > Windows` menu on its own.

| Key | Type | Description |
| --- | --- | --- |
| `base` | str | `"residential"` or `"commercial"` |
| `min_height_m` | float | Buildings this tall or taller use this style |
| `floor_height_m` | range | Distance between window rows |
| `width_m` / `height_m` | range | Window size. Width is capped at the pitch, height at the floor height |
| `pitch_fill` | range | Windows are at least this share of the building's picked pitch wide. `[0.0, 0.0]` (the default, also when the key is missing): `width_m` alone decides. 0.9: long glass with thin dividers. 1: one unbroken band. The wider of `width_m` and `pitch_fill` wins, so keep `width_m` small to let the share decide |
| `pitch_m` | range | Distance between window centers along a wall |
| `side_margin_m` / `sill_margin_m` / `roof_margin_m` | range | Blank wall at wall ends, at ground level, and under the roof |
| `lit_fraction` | float | Fraction of windows lit |
| `floor_lit_correlation` | float | 0: each window lit on its own. 1: a run of floors is all lit or all dark. The lit share stays `lit_fraction` |
| `color_temp_k` | range | Every window color (Kelvin) this style can have |
| `building_color_spread_k` | float | Width of one building's slice of that range |
| `floor_grouping` | bool | Floors come in runs that share one color (offices). Off: every window picks its own color from the building's slice |
| `floor_run_floors` | range | Floors per run, drawn per run |
| `window_color_jitter_k` | float | How far each window strays from its run's color |
| `saturation` | float | Color saturation of window light |
| `brightness` | range | Brightness of lit windows; each window picks one |

Shipped styles (lit shares are late-night values):

| | `residential` | `residential_highrise` | `commercial` | `commercial_highrise` |
| --- | --- | --- | --- | --- |
| base, from | residential, 0 m | residential, 40 m | commercial, 0 m | commercial, 40 m |
| window width x height | 0.9-1.4 x 1.1-1.4 | 1.0-2.0 x 1.3-1.8 | 1.2-2.6 x 1.4-2.4 | 1.0-2.8 x 1.6-2.6 |
| pitch | 3.0-5.0 | 2.0-3.5 | 1.8-3.2 | 1.6-3.4 |
| lit share | 0.25 | 0.25 | 0.15 | 0.20 |
| color | 2200-3200 K | 2400-3800 K | 2700-5500 K | 3000-6000 K |
| floor runs | off | off | 2-6 floors, correlation 0.6 | 3-10 floors, correlation 0.8 |

```toml
[windows.styles.commercial_midrise]   # a new height band, copied from commercial
base = "commercial"
min_height_m = 20.0
floor_height_m = [3.6, 4.0]
# ... every other key, as in [windows.styles.commercial]
```

#### Example: long bands of glass

Office towers like the San Francisco Financial District at the end of a workday (`reference_photos/san-francisco_ferry_financial-district-towers.jpg`). Paste into the look file, or into a place file to change one city; keys left out keep their current values.

```toml
[windows.styles.commercial_highrise]
pitch_m = [1.5, 6.0]
width_m = [1.0, 1.0]            # small, so pitch_fill decides
pitch_fill = [0.85, 1.0]
height_m = [1.8, 2.4]
side_margin_m = [0.3, 1.0]
lit_fraction = 0.55             # office hours; the late-night default is 0.2
floor_lit_correlation = 0.65
floor_run_floors = [1.0, 4.0]
color_temp_k = [2900.0, 5000.0]
window_color_jitter_k = 250.0
```

Each pitch-wide piece of a band still lights on its own, so dark pieces break it up. For longer unbroken stretches raise `floor_lit_correlation`.

## `[atmosphere]`

Controls light extinction, the airlight veil, glow halo shape, the horizon glow, and the corner vignette.

**Extinction and haze:**

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `falloff_distance` | float | 8000.0 | Shared extinction distance k. Lights dim by `exp(-d/k)` (to ~37% at k), and the airlight veil grows as `1 - exp(-d/k)`. Lower is hazier. |
| `haze_enabled` | bool | `true` | Master switch for the airlight veil over distant ground. No effect in a vibe, like the two below: vibes have their own haze |
| `haze_color` | str | `"#3A2010"` | Veil color |
| `haze_alpha` | int | 30 | Veil strength (0–255) |
| `min_brightness_threshold` | float | 0.05 | Lights dimmer than this after extinction are skipped entirely |

**Ground pools:**

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `illumination_brightness` | int | 60 | Master strength of every ground light pool (0–255 scale, divided by 255) |
| `illumination_min_radius` | float | 15.0 | Unused. Parsed but nothing reads it. |

**Glow shape:** each halo is `peak × ((1 - tail) × gaussian + tail × 1 / (1 + (d / rc)^n))`, with `rc` half the glow radius.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `glow_max_alpha` | int | 80 | Halo peak brightness (0–255 scale) for every lamp |
| `glow_falloff_steepness` | float | 1.0 | Gaussian core width multiplier (sigma = glow radius / 2 × this); higher is a wider core |
| `glow_tail_strength` | float | 0.15 | Share of the halo carried by the wide power-law glare tail instead of the gaussian core (0–1) |
| `glow_wing_exponent` | float | 2.5 | Tail exponent n; lower reaches farther |
| `glow_cutoff_mult` | float | 8.0 | Where the tail is cut off, as a multiple of the glow radius |
| `glow_expansion_enabled` | bool | `false` | Grow halos with distance |
| `scatter_distance` | float | 10000.0 | Distance (m) at which a halo has doubled in size, when `glow_expansion_enabled` is on |

**Horizon and vignette:**

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `horizon_glow_color` | str | `"#28180A"` | Color of the warm band along the horizon |
| `horizon_glow_width_px` | int | 120 | Vertical extent of the horizon glow band |
| `horizon_glow_peak_alpha` | int | 90 | Maximum alpha of the horizon glow |
| `vignette_strength` | float | 0.35 | Corner darkening intensity (0 = none) |
| `vignette_radius` | float | 0.7 | Where darkening starts, as a fraction of the half-diagonal |

The old `max_distance` key is gone.

## `[grade]`

Final grade applied once by the compositor (and the GPU composite shader) to the linear light buffer.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `exposure` | float | 0.0 | Exposure in stops, applied as a `2**exposure` multiplier before tone mapping. 0 is neutral. |
| `tonemap` | str | `"aces"` | `"aces"` rolls bright lights off with the Narkowicz ACES curve. Any other value (the Studio offers `"clip"`) is a hard linear clamp. |

## `[terrain]`

Real ground elevation, for the GPU renderer (`studio`, `render --gpu`) and the depth `animate` scales its heat haze by. The CPU renderer, `preview`, and devmode stay flat, and `render` without `--gpu` exits with an error while terrain is on. A place-file section: the camera altitude is framed against the ground.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Off is flat ground at 0 m |
| `vertical_exaggeration` | float | 1.0 | Multiplies every ground height |

Heights are meters above sea level, the same scale as `camera.altitude_ft` (converted to meters), so turning terrain on raises the ground toward the camera by the local elevation. Re-check your camera altitude: the camera in `scene_config.toml` (5186 ft) sits about 5 m below the mountainside under it. For San Bernardino with terrain, use `scene_config_SanBernardino_Terrain.toml` (7483 ft, about 695 m above the ground).

Elevation comes from the public AWS Terrain Tiles (Terrarium PNGs, no API key; USGS 3DEP in the US). The first use downloads 80–90 tiles (7–10 MB) into `<cache>/terrain/` and keeps the resampled grid there too (16 MB), so later loads read the cache. Bad points in the tiles (holes over 10 km deep, thin spikes and pits) are filled from the ground around them. The first load prints how many there were, and a warning with a location if any ground still looks too steep to be real. The ground is a 2048 × 2048 grid over a square reaching the camera's far plane on every side (about 59 m between points for a 60 km far plane). Roads, zone colors, and ground pools are painted onto it per pixel, buildings stand on the lowest ground under their footprint, and lights stand on the ground under them. Tunnels are drawn on the surface.

Bridges are decks of their own: straight from bank to bank, 6.5 m above any road they cross, stacked by OSM `layer`, with their streetlights and cars on top. The roads leading up to them rise to meet them. Bridge tags come from the OSM response saved when the roads were downloaded, so existing road data doesn't change. If that response is gone and downloading it again fails, the scene still loads, with bridges on the ground, and says so. With terrain off, bridges are painted flat like any other road.

## `[skyline]`

Real 3D buildings, for the GPU renderer (`studio`, `render --gpu`). A place-file section. The CPU renderer always draws boxes. See [where the buildings come from](skyline_sources.md).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Draw real building shapes around the middle of the view |
| `min_height_m` | float | 30.0 | Buildings really lower than this stay boxes. 30 m is about 10 stories; 0 shapes every building |
| `radius_km` | float | 3.0 | How far around it to load them |
| `lidar` | bool | `true` | Shape buildings with a footprint of 300 m² and up that no model covers from USGS lidar |

`render --gpu` loads around the camera target and waits for the downloads (1 to 4 minutes the first time, mostly lidar; about 15 s after that). Studio loads in the background and follows the view.

## `[weather]`

Rain, snow, clouds and lightning, for the GPU renderer (`studio`, `render --gpu`). A place-file section, all off by default. See [Weather in Studio](commands/studio.md#weather).

| Table or key | What it holds |
| --- | --- |
| `is_over_look` | `false` lets a vibe recolor the weather, `true` keeps the weather's own colors |
| `.wind` | For the clouds: `speed` (m/s), `from_deg` (compass direction it blows from), `gusts` (also vary the lean of rain and snow) |
| `.rain` | `enabled`, `amount`, `speed` (m/s), `direction` (as seen: 0 down, -180 left, 180 right), `size_mm`, `streak_ms`, `brightness`, `light_catch`, `color`, `visibility_km`, `wetness` |
| `.snow` | The same without `streak_ms` and `wetness`, plus `flutter_m` and `cover` (how white the ground and roofs are) |
| `.clouds` | `enabled`, `base_m` (height above the city), `thickness_m`, `coverage`, `darkness`, `color`, `density`, `softness`, `feature_km`, `detail`, `city_glow`, `moonlight`, `moonlight_color`, `fade_km`, `speed_up` |
| `.lightning` | `enabled`, `per_minute`, `bolt_share`, `radius_km`, `cloud_light`, `city_light`, `color`, `is_smooth`, `thunder` (volume), `still_strike` (which flash a still shows, 0 for none) |

Every field, with its default, range and what it does, is in `config/weather_schema.py`; the panels show the same text as tooltips.

## `[water]`

Ripples and reflections on the sea, lakes and rivers, for the GPU renderer (`studio`, `render --gpu`). The CPU renderer ignores it. Water's own color is `zones.colors.water`, and `weather.wind.from_deg` turns the ripples. See [Water in Studio](commands/studio.md#water).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Draw it. The first time, this downloads the water's outlines from OpenStreetMap |
| `ripple_strength` | float | 0.5 | How steep the ripples are: 0 a mirror, 1 a light breeze, 3 a strong wind |
| `ripple_m` | float | 1.5 | Length of a typical ripple, in meters |
| `patches` | float | 0.4 | How much calmer and rougher spots differ |
| `patch_speed` | float | 3.0 | How fast those spots drift with the wind, in m/s |
| `reflection` | float | 1.0 | How much water reflects; 1 is real |
| `buildings` | float | 4.0 | Strength of lit buildings in the water; 1 is real, but dim next to a long exposure |
| `lamps` | float | 4.0 | Strength of the lamps' streaks; 1 is real |
| `speed` | float | 1.0 | How fast ripples move |
| `loop_s` | float | 20.0 | Seconds until the ripples repeat |

## `[relief]`

What sets overlapping buildings apart in the GPU city renderer. The CPU renderer ignores it. It applies in every vibe too, except the color.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `outline` | float | 0.35 | A faint line where a building stands in front of something farther away, fainter along its corners and roof edges. Fades out in the distance. 0 turns it off |
| `outline_width_px` | float | 1.0 | Its width in pixels of a picture 1080 high; larger pictures get a wider line |
| `side_shading` | float | 0.4 | How much lighter walls facing the light are. The light is a vibe's sun or moon, else it comes from the northeast. 0 turns it off |
| `color` | hex | `#8C96AA` | Color of the outline and of the light on the walls. Vibes have their own, `lights.outline` |

## `[vibes.<name>]`

Settings of Studio's **View > Vibe** looks, in a look file: `[vibes.vaporwave]` and `[vibes.cyberpunk]`. They change nothing while the look is off. The rest of the config applies in a vibe as well, except `[relief] color` and the `[atmosphere]` keys `haze_enabled`, `haze_color`, `haze_alpha` and `horizon_glow_color`.

| Table or key | What it holds |
| --- | --- |
| `is_night` | `true` draws the night, `false` the day |
| `.day.sun`, `.day.sky`, `.day.haze` | Sun, sky and haze by day |
| `.night.moon`, `.night.sky`, `.night.haze` | Moon, sky and haze by night. `moon.phase`: 0 new, 0.25 first quarter, 0.5 full, 0.75 last quarter, 1 new. `moon.surface`: how dark its seas are, 0 a plain disc. `haze.disc_share` (day too): how much the haze hides a low sun or moon and glows in its color, 0 to 1 |
| `.lights`, `.windows`, `.image` | Light filter with the outline color, neon windows and whole-picture adjustments, day and night |

Colors are sRGB hex. A key left out takes that vibe's starting value from `config/vibes.py`. Every field, with its range and what it does, is in `config/vibe_schema.py`; the panel shows the same text as tooltips.

## `[stars]`

Optional star field rendered into the sky region of the export. Disabled by default.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `stars_enabled` | bool | `false` | Master switch |
| `count` | int | 200 | Number of stars |
| `brightness_min` / `brightness_max` | float | 0.03 / 0.15 | Brightness range (0–1) |
| `color_variation` | int | 15 | Per-channel RGB jitter on the white base |
| `radius` | float | 1.0 | Star sprite radius in pixels |
| `real_sky` | bool | `false` | GPU renderer only: stars fixed in the sky instead of on the screen, a few bright among many faint, 6 times as bright as the range says. `count` is then about how many a 60° wide view of only sky shows, and `radius` 1 is their normal size |

## `[moon]`

The moon of the normal night look, for the GPU renderer (`studio`, `render --gpu`). In the look file, off by default. The CPU renderer ignores it, and vibes have their own. See [Moon and stars in Studio](commands/studio.md#moon-and-stars).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Draw it |
| `opacity` | float | 1.0 | Brightness of its lit side and glow, 0 to 4 |
| `side_deg` | float | 0.0 | Place along the horizon; 0 is where the config camera faces |
| `height_deg` | float | 10.0 | Height of its center above the horizon |
| `radius_deg` | float | 1.0 | Radius in the sky. The real moon is 0.25 |
| `phase` | float | 0.4 | 0 new, 0.25 first quarter, 0.5 full, 0.75 last quarter, 1 new |
| `surface` | float | 0.6 | How dark its seas are; 0 is a plain disc |
| `tint` | hex | `#FFF6E4` | Color of its lit side |
| `glow` | float | 0.2 | Strength of the glow around it |
| `glow_color` | hex | `#8FA6D8` | Color of that glow |

## `[heat_haze]`

Controls the multi-layer Kolmogorov heat shimmer used by [`preview`](commands/preview.md) and [`animate`](commands/animate.md).

This section has its own dedicated tuning guide. See **[`commands/animate.md`](commands/animate.md#tuning-the-look-heat_haze-config-section)** for full discussion of eddy size, wind direction, layer balance, and recipe presets. The raw fields:

**Top-level scalars:**

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `true` | Master on/off switch. `false` = no distortion at all. |
| `amplitude_px` | float | `0.5` | **Overall shimmer intensity.** How many pixels the image wavers at the horizon (defined at 1920 px wide; scales automatically at higher resolutions). Turn this up for more dramatic heat, down for subtler shimmer. Values above ~2 start to look like a bad TV signal. |
| `speed` | float | `1.0` | Multiplies every layer's wind speed. |
| `start_distance_m` | float | `0.0` | Nothing closer than this shimmers; distortion ramps up from here to `max_distance_m`. |
| `max_distance_m` | float | `20000.0` | **How far away "full shimmer" is.** Distortion ramps up with distance and saturates at this point. |
| `distance_exponent` | float | `1.5` | **How quickly shimmer fades toward the camera.** `1.0` = linear falloff (foreground shimmers noticeably). `2.0` = quadratic (only the far distance shimmers; foreground is calm). `0.5` = very gentle falloff (shimmer spreads across the whole frame). |
| `sky_distance_factor` | float | `0.5` | **How much the sky/stars shimmer relative to the horizon ground.** `0.0` = sky is locked (no shimmer). `1.0` = sky shimmers as hard as the farthest ground. `0.5` means sky gets `0.5^exponent ≈ 35%` of the maximum distortion, visible but quieter than the horizon. |
| `seed` | int | `42` | Random seed. Change this to get a different shimmer pattern; same value always produces the same result. |
| `screen_width_px` | int | `2048` | Internal phase-screen width. Larger = longer before the horizontal pattern repeats. Rarely needs changing unless you see a visible horizontal cycle. |
| `screen_height_px` | int | `4096` | Internal phase-screen height. Larger = longer before the vertical (rising-heat) pattern repeats. Increase if you see a repeating loop in long animations. |

**Per-layer settings** (one or more `[[heat_haze.layers]]` entries):

| Key | Type | Description |
| --- | --- | --- |
| `L0` | float | Outer scale (m), the largest eddy size |
| `pixel_scale_m` | float | Phase-plane meters per pixel |
| `weight` | float | Mix coefficient |
| `wind_x_pxs` | float | Horizontal advection (px/s); positive = features move LEFT |
| `wind_y_pxs` | float | Vertical advection (px/s); positive = features move UP |

Default layers (`L0` / `pixel_scale_m` / `weight` / `wind_x_pxs` / `wind_y_pxs`): `2.5 / 0.5 / 0.6 / 4.0 / 35.0`, `1.0 / 0.2 / 0.8 / -3.0 / 70.0`, `0.3 / 0.1 / 1.0 / 8.0 / 120.0`.

There is no `r0` key. Each phase screen is renormalized to a target amplitude, so the Fried parameter cancels out; per-layer strength comes from `weight`.

**Eddy size in pixels = `L0 / pixel_scale_m`**. Keep this well below the image dimensions or the whole frame bulges as one eddy. See [`commands/animate.md`](commands/animate.md) for the full guide.

## `[devmode]`

Configuration for the [Devmode tab](commands/devmode.md) (the live lighting/atmosphere tuning view in the [`ui`](commands/ui.md)). These fields set the devmode scene's render resolution and its camera; the production `render`/`preview` commands ignore them.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `render_width` | int | 896 | Devmode render width |
| `render_height` | int | 720 | Devmode render height |

### `[devmode.camera]`

ENU-space camera (meters from the scene origin) for the devmode scene.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `pos_x` / `pos_y` / `pos_z` | float | -500.0 / 0.0 / 800.0 | Camera position |
| `target_x` / `target_y` / `target_z` | float | 5000.0 / 0.0 / 0.0 | Look-at point |
| `fov` | float | 60.0 | Field of view in degrees |
| `near` | float | 100.0 | Near clipping plane in meters |
| `far` | float | 60000.0 | Far clipping plane in meters |

`tune` and `studio` have no config section of their own. They read and save the sections above (Save goes through the same place/look split).

---

## Examples

### Minimal override

Only override the camera altitude and bounds. Everything else stays at defaults:

```toml
[camera]
altitude_ft = 8000.0

[bounds]
north = 34.20
south = 34.05
east = -117.20
west = -117.40
```

### New city on the shared look

A place file for another city that reuses `looks/night.toml` and overrides one look value:

```toml
seed = 42
region_name = "rochester"
look = "looks/night.toml"

[camera]
# ...

[bounds]
# ...

[grade]
exposure = 0.5
```

### Tune road visibility for export

Make highway roads slightly brighter so they stand out more under illumination:

```toml
[roads.export.highway]
color = "#1E1A16"
width = 5
```

### Debug zone colors

Use obviously distinct colors to verify zone classification before tuning final aesthetics:

```toml
[zones.colors]
commercial = "#FF0000"    # red
industrial = "#FF8800"    # orange
park_forest = "#00FF00"   # green
water = "#0000FF"         # blue
road_surface = "#FF00FF"  # magenta
default_ground = "#222222"
```

### Shift the whole city toward LED

```toml
[lights.streetlights]
color_temp_shift_k = 1500.0
```

### Lock the sky during animation

Stars stay perfectly still while the ground shimmers:

```toml
[heat_haze]
sky_distance_factor = 0.0
```

### Aggressive heat shimmer

Doubled amplitude, faster rise:

```toml
[heat_haze]
amplitude_px = 1.5

[[heat_haze.layers]]
L0 = 2.5
pixel_scale_m = 0.5
weight = 0.6
wind_x_pxs = 8.0
wind_y_pxs = 70.0
# ... matching y-doubled values for the other two layers
```
