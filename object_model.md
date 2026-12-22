# Object Model

This defines the configurable object hierarchy for the project. All objects pull from
parameter ranges and color pools on instantiation, making the scene highly tunable without
code changes.

See `.claude/work/architecture-plan.md` for the original module map, and `CLAUDE.md` for the
current structure and data flow.

## Shared Utilities

### ColorPool

Weighted random color selection, reused across all palette-picked lights (cars, signs,
parking, storefronts) and house exterior colors. Accepts a seeded RNG for reproducibility.

```text
ColorPool
    __init__(colors: list[tuple[str, float]], rng: Random)   # (hex_color, weight) pairs
    pick() -> tuple[int, int, int]                           # weighted random RGB
```

Example usage:

```python
sodium_pool = ColorPool([
    ("#FFA040", 0.70),  # sodium orange
    ("#E0E8FF", 0.20),  # LED white
    ("#FFE080", 0.10),  # soft yellow
], rng=rng)
color = sodium_pool.pick()
```

Streetlights do not use a ColorPool. Their color comes from a blackbody temperature
(`color_temp_k` plus the city-wide `color_temp_shift_k`) and a `saturation`, converted with
`kelvin_to_rgb`.

### Numeric ranges

No shared abstraction — numeric ranges are sampled directly at the call site with
`rng.uniform(min_val, max_val)` using a seeded RNG for reproducibility.

---

## Light Hierarchy

### LightSource (base)

The renderer interacts with this interface. Everything that emits light is reduced to a
LightSource before rendering. It is a plain dataclass, not a base class: streetlights,
cars, and commercial lights are built by factory functions, not subclasses.

```text
LightSource
    position: np.ndarray             # (x, y, z) in local ENU meters; z is pole/mount height
    color: tuple[int, int, int]      # sRGB 0-255
    brightness: float                # relative intensity, 1.0 = "normal", can exceed 1
    size: float                      # core disc radius in meters
    glow_radius: float               # glow halo radius in meters
    illumination_intensity: float    # ground-pool strength, 0-1
    illumination: IlluminationModel  # ground-pool shape, or None for no pool
    emits_core: bool = True          # False = ground pool only, no core dot or glow
    tag: LightTag | None             # provenance, see below
```

### Illumination models

A light describes its ground pool with exactly one of these (`models/illumination.py`), or
`None` for lights that cast no pool (headlight point lights, window emitters).

```text
BeamIllumination                  # physical pole light: streetlights, parking lots
    beam_angle_deg: float         # housing cutoff; pool radius = z * tan(beam / 2)
    bulb_fraction: float = 1.0    # bulb-visible zone as a fraction of the radius
    reflector_falloff: float = 1.0  # fade exponent for the reflector band past the bulb zone

ConeIllumination                  # authored round pool: taillights, signs, storefronts
    radius: float                 # meters
    falloff: float                # power-law fade exponent
    inner_fraction: float         # flat full-strength fraction of the radius

DirectionalConeIllumination       # forward wedge: one per car, the headlight cone
    direction: tuple[float, float]  # unit (east, north) heading
    length: float                 # reach in meters
    beam_angle_deg: float         # horizontal spread
    falloff: float
    inner_fraction: float
```

A BeamIllumination pool follows inverse-square + cosine incidence and its peak is scaled by
`(13.5 m / z)²`, so a shorter pole gives a smaller, brighter pool with the same total light.

### LightTag

Frozen provenance record so a light's config can be re-applied without re-placing it. The
GPU `LightTable` (`gpu/light_table.py`) reads it to re-evaluate every light from an edited
config in about 40 ms.

```text
LightTag
    kind: str        # "streetlight", "parking", "sign", "storefront" (car lights are untagged)
    group: str = ""  # streetlight pool group: the StreetLightConfig attribute, e.g. "highway_ramp"
    pool: int = -1   # index into that group's pool-entry list
```

### FixtureProfile

Streetlights are consistent **per road** — a given street has the same fixture type at the
same spacing along its whole length. Variation happens *between* streets, not within them.

A FixtureProfile is the sampled, concrete version of one pool entry's
`FixtureProfileConfig` (`height`, `brightness`, and `spacing` drawn from their min/max
ranges, color resolved from temperature + saturation).

```text
FixtureProfile
    fixture_color: tuple[int, int, int]  # all lights on this road match
    height: float                         # pole height (m)
    brightness: float
    glow_radius: float
    beam_angle_deg: float
    illumination_intensity: float
    spacing: float                        # meters between lights
    side: str                             # "both", "one", "alternating"
    bulb_fraction: float = 1.0
    reflector_falloff: float = 1.0
    pool_index: int = -1                  # pool entry it was sampled from
```

### FixturePool

Each road type has a **FixturePool**: a weighted list of `FixtureProfileConfig` entries,
where an entry with no profile means "no lights". `pick()` chooses an entry by weight and
samples a fresh FixtureProfile from it (or returns `None`).

Pools are configured per road type under `[lights.streetlights]`: `highway`,
`highway_ramp`, `major_road`, `collector`, `residential`, `service`. `MINOR` roads use the
residential pool. Default weights live in `config/defaults.py`; the shipped look
(`looks/night.toml`) overrides them. The character of the defaults:

- **Highway** — always lit, mostly sodium with a small LED share, tall poles (12–15 m).
- **Highway ramp** (`motorway_link` / `trunk_link`) — sodium, shorter (10–12 m), sparser,
  and dimmer than the mainline so interchanges read as secondary.
- **Major road** — always lit, mix of sodium, LED white, and warm LED.
- **Collector** — sodium / LED white / warm yellow, alternating sides.
- **Residential** — the most variety, including a "no lights" share and a short decorative
  pool.
- **Service** — mostly unlit.

**Key point**: the fixture is picked ONCE per road and applied to ALL lights on it.
Segments that share a road type and a `road_key` (the OSM `ref` route number, else the
street `name`) share one pick, so both carriageways of a named highway and every segment
of one street match. Segments with no key pick their own profile. Individual lights do
NOT roll their own color. One street is all sodium orange, the next is all LED white, and
a third has no lights. That's how real cities look.

### StreetLight (factory)

`StreetLight.create_from_profile(profile, position, road_type)` turns a FixtureProfile plus a
pole position into a LightSource with a `BeamIllumination` pool and a `streetlight`
LightTag. There are no per-road-type subclasses; road-type behavior lives in the pool
config and the placer.

Placement rules (`placement/streetlight_placer.py`):

- Lights are placed every `spacing` meters along the road edge(s) per the profile's `side`
  rule.
- One-way highway carriageways and one-way ramps are lit on their right-hand (outer) edge
  only.
- After placement, near-duplicate poles are dropped: a light closer than 0.6 × the wider
  road's width to an already-kept light is removed, with bigger road classes kept first
  (overlapping ways, ramps merging, way breaks). The two edges of one road never dedupe
  each other.

---

### CarLightPair (two point lights plus a headlight cone)

A car is always two point lights, never one, plus one illumination-only light that carries
its headlight ground cone.

**Important**: Cars store their absolute travel direction, NOT camera-relative facing.
Headlight vs taillight is resolved at **render time** by comparing the travel bearing to
the camera look direction. This keeps car placement valid when the camera moves.

```text
CarLightPair
    __init__(position, travel_bearing, config: CarConfig, rng,
             headlight_pool=None, taillight_pool=None)
    travel_bearing: float            # radians, 0 = East, pi/2 = North
    resolve_facing(camera_forward)   # set point lights to headlight or taillight look
    get_lights() -> list[LightSource]  # always three: two point lights + the cone carrier
    headlight_color / headlight_brightness / taillight_color / taillight_brightness
```

On init:

- Headlight and taillight color and brightness are sampled once per car (pools and ranges
  from `[lights.cars]`), so a car keeps its colors as it turns toward or away from the
  camera.
- Pair separation is drawn from `separation_min`–`separation_max`; the two point lights sit
  ±separation/2 perpendicular to the travel bearing.
- The cone carrier sits at the car center with `emits_core=False` and a
  `DirectionalConeIllumination` along the travel bearing (`headlight_beam_length`,
  `headlight_beam_angle_deg`).

At render time, `resolve_facing(camera_forward)`:

- Travel opposing the camera forward → headlights: point lights take the headlight color,
  brightness, and glow, with no ground pool of their own.
- Otherwise → taillights: taillight color, brightness, glow, and a small
  `ConeIllumination` pool.
- The headlight cone is refreshed either way. It is a world-space fact, so a car driving
  away still lights the road ahead of it.

Placement (`placement/car_placer.py`): cars are spaced by the per-road-type density range
(`density_<type>_min/max`, including `density_ramp_*`). On a one-way road every car travels
along the geometry direction. On a two-way road direction is 50/50 and the car drives on
the right of its direction of travel.

---

### House

A house is a footprint plus two dim colors for the ground render. It does not emit light.

```text
House
    __init__(footprint: Polygon, config: HouseConfig, rng, color_pool=None)
    footprint: Polygon                # OSM footprint or a generated lot
    base_color: tuple[int, int, int]  # exterior color from the house exterior pool
    yard_color: tuple[int, int, int]  # yard base color plus random per-house variation
```

Houses are lit through `Building` volumes and their windows, not through point lights.

### Building

An extruded footprint that the building pass renders as walls, a roof, and lit windows.
Buildings come from OSM footprints plus generated residential house lots
(`placement/building_builder.py`).

```text
Building
    footprint: np.ndarray   # (N, 2) ENU ring, CCW, no closing vertex
    height: float           # from OSM height / levels tags, else a per-kind default
    building_kind: str      # raw OSM building tag ("house", "retail", ...)
    window_seed: int        # reproducible window layout
    zone_class: str         # "residential" or "commercial" (OSM tag, else zone)
    centroid: np.ndarray    # precomputed for distance culling
```

No per-window objects are stored. The `[windows]` config is evaluated into a `WindowTable`
(`rendering/window_table.py`): each building's style (by `zone_class` and height), its
picked window size, spacing and color slice, and each floor's color and lit probability.
Both renderers read the table and draw only the per-window choices (lit, color jitter,
brightness) from a shared hash of (`window_seed`, wall, row, column).

---

### Commercial lights (factories)

Commercial lights are plain LightSources built by factory functions in
`models/commercial.py`, all reading `CommercialLightConfig` (`[lights.commercial]`) and each
tagged with its kind. `placement/commercial_placer.py` positions them in commercial zones.

| Factory | Pool model | Notes |
| --- | --- | --- |
| `create_sign_light` | `ConeIllumination` | Palette-picked color (`sign_colors`), placed along road-facing building edges |
| `create_parking_lot_light` | `BeamIllumination` | Pole height from `parking_height_min/max`, beam/bulb/reflector like a streetlight, laid out in a grid (`parking_grid_spacing_min/max`) |
| `create_storefront_light` | `ConeIllumination` | Warm palette, spaced along building faces (`storefront_spacing_min/max`) |

---

## Zone Objects (data containers, do NOT own lights)

Zones hold geometry and child objects (houses, building footprints) but do NOT store
references to placed lights. Lights are placed by the placement engine and stored in
the Scene's flat light collection.

### RoadType

```text
RoadType: HIGHWAY, HIGHWAY_RAMP, MAJOR_ROAD, COLLECTOR, RESIDENTIAL, SERVICE, MINOR
```

Mapped from the OSM `highway` tag in `data/road_classifier.py`. `motorway_link` and
`trunk_link` are `HIGHWAY_RAMP`; footways, cycleways, paths, and similar are dropped.

### RoadSegment

Geometry, metadata, and assigned fixture profile. No light *instances* — those are
created by the placement engine and stored in the Scene.

```text
RoadSegment
    geometry: np.ndarray             # (N, 3) ENU centerline
    road_type: RoadType
    width: float                     # meters, default per road type
    oneway: bool = False             # geometry points in the direction of travel
    road_key: str | None = None      # OSM ref (route number), else name; None if neither
    fixture_profile: FixtureProfile | None = None  # set by the streetlight placer
```

The classifier keeps one copy of each two-way OSM edge (osmnx stores both directions) and
normalizes `oneway` to a bool. The fixture profile is assigned by the streetlight placer,
once per road (see FixturePool). If `fixture_profile is None`, the segment gets no
streetlights.

### ResidentialZone

```text
ResidentialZone
    boundary: Polygon
    houses: list[House]              # from building footprints, or generated lots when sparse
```

### CommercialZone

```text
CommercialZone
    boundary: Polygon
    building_footprints: list[Polygon]  # building shapes within the zone
    parking_areas: list[Polygon]        # open areas for parking lot light grids
```

### DarkZone (parks, water, industrial)

```text
DarkZone
    boundary: Polygon
    zone_type: str                   # "park" (incl. forest, grass), "water", "industrial"
    base_color: tuple[int, int, int] # from [zones.colors]: park_forest, water, industrial
    # No lights
```

---

## Scene Facade

The `Scene` class is the single object that owns all world state. Everything downstream
(placement, rendering) receives a Scene — not a bag of lists.

```text
Scene
    road_segments: list[RoadSegment]
    residential_zones: list[ResidentialZone]
    commercial_zones: list[CommercialZone]
    dark_zones: list[DarkZone]
    buildings: list[Building]
    lights: list[LightSource]                # flat list, populated by placement engine
    car_pairs: list[CarLightPair]            # for render-time facing resolution
    camera: Camera
    config: SceneConfig
    transformer: CoordinateTransformer | None  # ENU <-> WGS84, needed to save the camera

    build_spatial_index() -> None            # road, zone, and building indexes
    add_lights(lights) -> None               # also indexes spatially (lazy light index)
    add_car_pairs(car_pairs) -> None
    get_lights_aabb() -> (min_x, min_y, max_x, max_y) | None
    get_roads_in_rect(min_x, min_y, max_x, max_y) -> list[RoadSegment]
    get_lights_near(x, y, radius) -> list[LightSource]
    get_zones_in_rect(...) -> (residential, commercial, dark)
    get_buildings_in_rect(...) -> list[Building]
```

Built by `placement/scene_builder.py` (`build_scene` then `populate_lights`). A built
scene's content (roads, zones, buildings, lights, car pairs, and the spatial indexes) is
pickled to `<cache-dir>/scene_cache/` by `scene/scene_cache.py`, keyed on the seed, region,
bounds, ENU origin, the `[lights]` / `[zones]` / `[buildings]` sections, and the OSM cache
file signatures. Camera altitude, FOV, atmosphere, and grade are not in the key, so look
tuning reuses the cached scene.

---

## Spatial Index

Uniform grid (500m × 500m cells) for fast spatial queries. The Scene keeps a separate index
per kind (roads, zones, buildings, lights) so a query never scans another kind's items.
Used for:

- Frustum culling (which roads/lights are visible?)
- Ground illumination (which lights are near this point?)
- Building and zone lookups for the ground and building passes

```text
SpatialIndex
    __init__(min_x, min_y, max_x, max_y, cell_size=500.0)
    insert(item, min_x, min_y, max_x, max_y)  # all cells overlapping the bbox
    insert_points(items, xs, ys)              # vectorized point insert (lights)
    query_rect(min_x, min_y, max_x, max_y) -> list
    query_radius(x, y, radius) -> list
    get_item_count() -> int
```

Generic — works for roads, lights, zones, and buildings.

---

## Configuration Structure

All parameter ranges, color pools, and probabilities live in TOML. Defaults are baked into
`config/defaults.py`; a TOML only needs to override what it changes. A config can be split
into a per-city **place** file and a shared **look** file: the place file names the look
with `look = "looks/night.toml"`, and loading merges `DEFAULTS ← look ← place`
(`config/layers.py`). Saving splits it back: place keys (`look`, `region_name`, `seed`,
`[bounds]`, `[camera]`, `[devmode]`) go to the place file, everything else to the look,
except values the place file already overrides.

```python
@dataclass
class SceneConfig:
    camera: CameraConfig                       # lat/lon/altitude, target, fov, near/far
    bounds: BoundsConfig                       # OSM download bbox
    quality_presets: dict[str, QualityPreset]  # TOML key "quality"
    seed: int
    zones: ZoneConfig                          # house generation, zone colors, ground tiles
    lights: LightConfig                        # streetlights, cars, commercial, illumination knee
    roads: RoadsConfig                         # export / preview road styles
    atmosphere: AtmosphereConfig               # extinction, airlight, glow, vignette
    grade: GradeConfig                         # exposure (stops), tonemap
    stars: StarsConfig | None
    devmode: DevmodeConfig | None
    heat_haze: HeatHazeConfig | None
    buildings: BuildingConfig | None           # extrusion and window settings
    region_name: str | None                    # cache subdirectory name
    look: str | None                           # path to the shared look file
```

`LightConfig` holds `streetlights` (`StreetLightConfig`: one pool-entry list per road type
plus `color_temp_shift_k`), `cars` (`CarConfig`), `commercial` (`CommercialLightConfig`),
and `illumination` (`IlluminationConfig`: `knee_start` / `knee_max`).

Loaded via `config/loader.py`: reads the layered TOML, overlays it onto defaults, and builds
the dataclasses by reflection (`config/serde.py`). The result is a mutable dataclass tree;
the UI and GPU tools edit it in place and write it back with `devmode/config_writer.py`.

---

## Design Principles

1. **The renderer is dumb**: it receives a `Scene` with a flat list of `LightSource` objects
   and renders them. It doesn't know about cars vs signs. All the intelligence is in the
   factories and placement logic. (`LightTag` exists for the GPU light table's re-evaluation,
   not for render decisions.)
2. **Zones don't own lights**: zones hold geometry. The placement engine reads zone geometry,
   creates light objects, and stores them in the Scene. This decouples placement from the
   data model.
3. **Car facing is resolved at render time**: CarLightPair stores absolute travel direction.
   The render pipeline calls `resolve_facing(camera_forward)` before drawing. This keeps
   the preview correct when the camera moves.
4. **Randomness is seeded**: every random choice (color picks, fixture picks, car positions,
   window layout) uses a seeded RNG so renders are reproducible. Each placer gets its own RNG
   seeded deterministically from the master seed.
5. **Color pools and fixture pools are the primary tuning knobs**: the fastest way to change
   the scene's feel is adjusting pool weights and color temperatures in the look file.
6. **Objects own their lights**: a CarLightPair generates its three LightSources. The
   placement engine creates objects; objects create their own lights. But the *containers*
   (zones, road segments) do not hold references to those lights.
