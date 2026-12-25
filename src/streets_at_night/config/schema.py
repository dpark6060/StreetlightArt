"""Configuration dataclass definitions for Streets at Night."""

import typing as t
from dataclasses import dataclass, field

from ..models.building import ZONE_CLASSES
from .moon_schema import NightMoonConfig
from .relief_schema import ReliefConfig
from .ui_meta import GEOMETRY, HIDDEN, WINDOWS, ui
from .vibe_schema import VibeConfig
from .vibes import build_vibe_configs
from .water_schema import WaterConfig
from .weather_schema import WeatherConfig


@dataclass
class CameraConfig:
    """Camera position and orientation parameters."""

    lat: float
    lon: float
    altitude_ft: float
    target_lat: float
    target_lon: float
    target_altitude_ft: float
    fov: float
    near: float = 100.0
    far: float = 60000.0


@dataclass
class QualityPreset:
    """Output resolution and quality multipliers for a named quality level."""

    width: int
    height: int
    illumination_resolution_multiplier: float = 1.0
    ground_tile_resolution: float = 2.0


@dataclass
class BoundsConfig:
    """Geographic bounding box for OSM data download."""

    north: float
    south: float
    east: float
    west: float


@dataclass
class ColorPoolConfig:
    """Configuration for a weighted color pool."""

    colors: t.List[t.Tuple[str, float]]


@dataclass
class HouseConfig:
    """Configuration for house generation within residential zones."""

    exterior_colors: ColorPoolConfig
    yard_base_color: str
    yard_variation: int
    footprint_coverage: float
    lot_width: float
    lot_depth: float
    setback: float


@dataclass
class ZoneColorsConfig:
    """Base colors for zone types representing very dark night ambient."""

    commercial: str
    industrial: str
    park_forest: str
    water: str
    road_surface: str
    default_ground: str


@dataclass
class ZoneConfig:
    """Configuration for zone generation and ground plane rendering."""

    house: HouseConfig
    colors: ZoneColorsConfig
    tile_size_meters: float
    tile_resolution_px: int


@dataclass
class FixtureProfileConfig:
    """Configuration for a single streetlight fixture profile.

    Color is authored as a blackbody temperature plus a saturation knob
    (see utils.colors.kelvin_to_rgb). The ground pool is derived physically
    from pole height and ``beam_angle_deg`` in the illumination pass, so the
    legacy cone shape parameters are not part of a streetlight profile.
    ``bulb_fraction`` and ``reflector_falloff`` split the pool into a direct
    bulb zone and a fading reflector zone (see ``BeamIllumination``); their
    defaults give the single-cutoff pool, so older configs load unchanged.
    ``road_stretch`` makes the pool longer along the road and narrower across it.
    ``at_intersections`` puts a pole at every intersection, with a round pool, and
    divides each block evenly instead of measuring from where the road starts;
    ``intersection_boost`` multiplies the ground light of the intersection poles.
    """

    color_temp_k: float
    height_min: float
    height_max: float
    brightness_min: float
    brightness_max: float
    glow_radius: float
    beam_angle_deg: float
    illumination_intensity: float
    spacing_min: float
    spacing_max: float
    side: str
    saturation: float = 1.0
    bulb_fraction: float = 1.0
    reflector_falloff: float = 1.0
    road_stretch: float = 1.0
    at_intersections: bool = False
    intersection_boost: float = 1.0


@dataclass
class FixturePoolEntry:
    """A weighted entry in a fixture pool."""

    weight: float
    profile: t.Optional[FixtureProfileConfig] = None


@dataclass
class StreetLightConfig:
    """Streetlight configuration per road type, as weighted fixture pools.

    ``color_temp_shift_k`` is a city-wide master lever: an additive Kelvin
    offset applied to every streetlight's authored temperature, so the whole
    scene can be shifted from old sodium toward LED retrofit in one edit.
    """

    highway: t.List[FixturePoolEntry]
    highway_ramp: t.List[FixturePoolEntry]
    major_road: t.List[FixturePoolEntry]
    collector: t.List[FixturePoolEntry]
    residential: t.List[FixturePoolEntry]
    service: t.List[FixturePoolEntry]
    color_temp_shift_k: float = 0.0


@dataclass
class CarConfig:
    """Car lights and the traffic on each class of road.

    Traffic, per road class: ``density_*`` is cars per km of road (both
    directions together), ``min_gap_*`` the smallest distance between cars in a
    lane in meters, ``platoon_*`` the share of cars following at that distance
    (0 to 1), and ``speed_*`` how fast cars drive in m/s. Minor roads share the
    residential values.

    Each car casts a single directional headlight cone along its travel
    bearing: ``headlight_beam_length`` sets the cone reach in meters and
    ``headlight_beam_angle_deg`` sets the full horizontal cone angle.
    """

    headlight_colors: ColorPoolConfig
    taillight_colors: ColorPoolConfig
    separation_min: float
    separation_max: float
    headlight_brightness_min: float
    headlight_brightness_max: float
    taillight_brightness_min: float
    taillight_brightness_max: float
    headlight_glow_radius: float
    headlight_illumination_intensity: float
    headlight_illumination_falloff: float
    headlight_illumination_inner_fraction: float
    taillight_glow_radius: float
    taillight_illumination_radius: float
    taillight_illumination_intensity: float
    taillight_illumination_falloff: float
    taillight_illumination_inner_fraction: float
    headlight_beam_length: float = 25.0
    headlight_beam_angle_deg: float = 40.0
    density_highway: float = 26.7
    density_ramp: float = 4.8
    density_major: float = 16.7
    density_collector: float = 8.7
    density_residential: float = 3.6
    density_service: float = 1.8
    min_gap_highway: float = 30.0
    min_gap_ramp: float = 20.0
    min_gap_major: float = 15.0
    min_gap_collector: float = 12.0
    min_gap_residential: float = 10.0
    min_gap_service: float = 8.0
    platoon_highway: float = 0.3
    platoon_ramp: float = 0.1
    platoon_major: float = 0.5
    platoon_collector: float = 0.3
    platoon_residential: float = 0.0
    platoon_service: float = 0.0
    speed_highway: float = 29.0
    speed_ramp: float = 18.0
    speed_major: float = 18.0
    speed_collector: float = 13.0
    speed_residential: float = 11.0
    speed_service: float = 5.0


@dataclass
class CommercialLightConfig:
    """Commercial light configuration: signs, parking, storefronts, and wall lights.

    Signs and storefronts use an authored cone ground pool. Parking lot lights
    are pole-mounted, so their pool is physical like a streetlight's: derived
    from the sampled pole height (``parking_height_min``/``max``) and the
    ``parking_beam_angle_deg`` / ``parking_bulb_fraction`` /
    ``parking_reflector_falloff`` fixture shape.

    Parking poles fill all open ground of a commercial zone, unless
    ``parking_by_property`` is on. Then the zone is split into one property per
    building: ``parking_share`` of them get a lot of ``parking_lot_size`` times
    the building's footprint, each with its own color, brightness, pole height
    and spacing, and ``parking_ring_share`` of the small lots have their poles
    around the edge. The ``parking_leftover_*`` weights say how often the rest
    of the ground is dark, a yard with scattered poles, or has a lit driveway.

    Wall lights ring the outside of low commercial buildings at an even spacing.
    Buildings above ``wall_light_max_building_height`` or with a footprint under
    ``wall_light_min_building_area`` get none, and ``wall_light_share`` is the
    share of the rest that has them.
    """

    sign_colors: ColorPoolConfig
    sign_brightness_min: float
    sign_brightness_max: float
    sign_glow_radius: float
    sign_illumination_radius: float
    sign_illumination_intensity: float
    sign_illumination_falloff: float
    sign_illumination_inner_fraction: float
    parking_colors: ColorPoolConfig
    parking_brightness_min: float
    parking_brightness_max: float
    parking_glow_radius: float
    parking_height_min: float
    parking_height_max: float
    parking_beam_angle_deg: float
    parking_bulb_fraction: float
    parking_reflector_falloff: float
    parking_illumination_intensity: float
    parking_grid_spacing_min: float
    parking_grid_spacing_max: float
    storefront_colors: ColorPoolConfig
    storefront_brightness_min: float
    storefront_brightness_max: float
    storefront_glow_radius: float
    storefront_illumination_radius: float
    storefront_illumination_intensity: float
    storefront_illumination_falloff: float
    storefront_illumination_inner_fraction: float
    storefront_spacing_min: float
    storefront_spacing_max: float
    wall_light_colors: ColorPoolConfig = field(
        default_factory=lambda: ColorPoolConfig(colors=[("#FFF1DC", 1.0)])
    )
    wall_light_brightness_min: float = 0.5
    wall_light_brightness_max: float = 0.8
    wall_light_glow_radius: float = 1.5
    wall_light_height_min: float = 3.0
    wall_light_height_max: float = 5.0
    wall_light_illumination_radius: float = 9.0
    wall_light_illumination_intensity: float = 0.8
    wall_light_illumination_falloff: float = 1.5
    wall_light_illumination_inner_fraction: float = 0.0
    wall_light_spacing_min: float = 12.0
    wall_light_spacing_max: float = 20.0
    wall_light_share: float = 0.8
    wall_light_max_building_height: float = 12.0
    wall_light_min_building_area: float = 300.0
    parking_by_property: bool = False
    parking_share: float = 0.85
    parking_lot_size_min: float = 0.8
    parking_lot_size_max: float = 2.5
    parking_ring_share: float = 0.3
    parking_leftover_dark: float = 0.5
    parking_leftover_yard: float = 0.25
    parking_leftover_driveway: float = 0.25
    parking_yard_spacing_min: float = 60.0
    parking_yard_spacing_max: float = 110.0


@dataclass
class IlluminationConfig:
    """Ground illumination-map post-processing parameters.

    The soft knee compresses stacked (overlapping) light pools: values up to
    ``knee_start`` pass through unchanged; above it they compress smoothly
    and asymptotically approach ``knee_max``, so overlapping pools still read
    brighter than a single pool but can never blow out. Setting
    ``knee_max <= knee_start`` disables the knee.
    """

    knee_start: float = 1.5
    knee_max: float = 4.0


@dataclass
class LightConfig:
    """Top-level light configuration for all light types in the scene."""

    streetlights: StreetLightConfig
    cars: CarConfig
    commercial: CommercialLightConfig
    illumination: IlluminationConfig = field(default_factory=IlluminationConfig)


@dataclass
class RoadStyleEntry:
    """Color and base line width for a single road type."""

    color: str
    width: int


@dataclass
class RoadStyleConfig:
    """Road rendering styles for export and preview, per road type."""

    highway: RoadStyleEntry
    major_road: RoadStyleEntry
    collector: RoadStyleEntry
    residential: RoadStyleEntry
    service: RoadStyleEntry
    minor: RoadStyleEntry


@dataclass
class RoadsConfig:
    """Road rendering configuration for export and preview paths."""

    export: RoadStyleConfig
    preview: RoadStyleConfig


@dataclass
class AtmosphereConfig:
    """Atmospheric perspective parameters for distance-based light rendering."""

    falloff_distance: float
    haze_color: t.Tuple[int, int, int] = field(metadata={"serde": "hex_color"})
    scatter_distance: float
    glow_expansion_enabled: bool = False
    glow_max_alpha: int = 80
    glow_falloff_steepness: float = 1.0
    glow_wing_exponent: float = 2.5
    glow_tail_strength: float = 0.15
    glow_cutoff_mult: float = 8.0
    min_brightness_threshold: float = 0.05
    illumination_brightness: int = 60
    illumination_min_radius: float = 15.0
    horizon_glow_color: str = "#28180A"
    horizon_glow_width_px: int = 120
    horizon_glow_peak_alpha: int = 90
    haze_enabled: bool = True
    haze_alpha: int = 30
    vignette_strength: float = 0.35
    vignette_radius: float = 0.7


@dataclass
class GradeConfig:
    """Final color-grade parameters for the linear-light pipeline.

    Attributes:
        exposure: Exposure adjustment in stops (EV), applied as a linear
            multiplier of 2**exposure before tone mapping. 0.0 is neutral.
        tonemap: Tone-mapping operator name. "aces" applies the Narkowicz ACES
            filmic curve; any other value falls back to a linear clamp.
    """

    exposure: float = 0.0
    tonemap: str = "aces"


@dataclass
class StarsConfig:
    """Configuration for optional star rendering in the sky region."""

    stars_enabled: bool
    count: int
    brightness_min: float
    brightness_max: float
    color_variation: int
    radius: float = 1.0
    # Fixed in the sky instead of on the screen, a few bright among many faint
    # (gpu.night_sky; GPU city renderer only).
    real_sky: bool = False


@dataclass
class HeatHazeLayerConfig:
    """One atmospheric turbulence layer in the heat haze stack.

    The eddy size in pixels of a layer is approximately
    ``L0 / pixel_scale_m``. Keep this well below the image width to avoid
    the whole frame bulging as one big eddy.
    """

    L0: float
    pixel_scale_m: float
    weight: float
    wind_x_pxs: float
    wind_y_pxs: float


@dataclass
class HeatHazeConfig:
    """Configuration for the multi-layer heat haze atmospheric distortion.

    The distortion grows from nothing at ``start_distance_m`` to
    ``amplitude_px`` at ``max_distance_m``. ``speed`` multiplies every layer's
    wind.
    """

    enabled: bool
    amplitude_px: float
    max_distance_m: float
    distance_exponent: float
    sky_distance_factor: float
    seed: int
    screen_width_px: int
    screen_height_px: int
    layers: t.List[HeatHazeLayerConfig]
    start_distance_m: float = 0.0
    speed: float = 1.0


@dataclass
class DevmodeCameraConfig:
    """ENU-space camera configuration for the devmode synthetic scene."""

    pos_x: float
    pos_y: float
    pos_z: float
    target_x: float
    target_y: float
    target_z: float
    fov: float
    near: float
    far: float


@dataclass
class DevmodeConfig:
    """Configuration for the devmode parameter tuning tool."""

    camera: DevmodeCameraConfig
    render_width: int
    render_height: int


@dataclass
class BuildingConfig:
    """Configuration for building mass: generation from OSM and wall/roof look.

    ``floor_height_m`` turns an OSM ``building:levels`` tag into a height.
    ``reflectance`` is the share of nearby light pools walls and roofs catch, 0
    to 1; it doesn't change the scene, so ``scene_cache`` leaves it out of its key.
    Window look lives in ``WindowConfig`` (``[windows]``), outside the scene
    cache key.
    """

    enabled: bool
    floor_height_m: float
    height_jitter: float
    building_max_distance_m: float
    wall_color: str
    roof_color: str
    face_shade_strength: float
    reflectance: float
    height_defaults: t.Dict[str, float]


@dataclass(frozen=True)
class FloatRange:
    """A closed numeric range. TOML stores it as ``[lo, hi]``."""

    lo: float
    hi: float


@dataclass(frozen=True)
class KelvinRange(FloatRange):
    """A color temperature range in Kelvin (editors show color swatches)."""


@dataclass
class WindowStyle:
    """How the windows of one kind of building look.

    Each building picks its own value from every range (so neighbors differ),
    and its own slice of ``color_temp_k``. See ``rendering.window_table``.
    """

    base: str = field(metadata=ui(
        "Applies to", "Which buildings this style can apply to.",
        work=WINDOWS, options=ZONE_CLASSES,
    ))
    min_height_m: float = field(metadata=ui(
        "From height", "Buildings this tall or taller use this style, unless a style "
        "with the same base and a higher threshold also fits.", 0, 300,
        work=WINDOWS, unit="m", fmt="%.0f",
    ))
    floor_height_m: FloatRange = field(metadata=ui(
        "Floor height", "Distance between window rows; each building picks one.", 2, 6,
        work=WINDOWS, unit="m",
    ))
    width_m: FloatRange = field(metadata=ui(
        "Window width", "Width of each window; each building picks one. Capped at the "
        "pitch. Pitch fill can widen it.", 0.2, 10,
        work=WINDOWS, unit="m",
    ))
    # Keyword-only so it can have a default (styles written without it) and
    # still sit next to the width in editors.
    pitch_fill: FloatRange = field(default=FloatRange(0.0, 0.0), kw_only=True, metadata=ui(
        "Pitch fill", "Windows are at least this share of the pitch wide; each building "
        "picks one. 0: window width alone decides. 0.9: long glass with thin dividers. "
        "1: one unbroken band. The wider of this and window width wins.", 0, 1,
        work=WINDOWS,
    ))
    height_m: FloatRange = field(metadata=ui(
        "Window height", "Height of each window; each building picks one. Capped at the "
        "floor height.", 0.2, 5, work=WINDOWS, unit="m",
    ))
    pitch_m: FloatRange = field(metadata=ui(
        "Window pitch", "Distance between window centers along a wall; each building "
        "picks one. Wide windows need a pitch at least as wide.", 0.5, 12,
        work=WINDOWS, unit="m",
    ))
    side_margin_m: FloatRange = field(metadata=ui(
        "Side margin", "Blank wall kept at each wall end.", 0, 6, work=WINDOWS, unit="m",
    ))
    sill_margin_m: FloatRange = field(metadata=ui(
        "Ground margin", "Blank wall kept at ground level (lobbies, storefronts).", 0, 12,
        work=WINDOWS, unit="m",
    ))
    roof_margin_m: FloatRange = field(metadata=ui(
        "Roof margin", "Blank wall kept under the roof (parapets, mechanical floors).",
        0, 12, work=WINDOWS, unit="m",
    ))
    lit_fraction: float = field(metadata=ui(
        "Lit share", "Fraction of windows lit.", 0, 1, work=WINDOWS,
    ))
    floor_lit_correlation: float = field(metadata=ui(
        "Floors on/off together", "0: every window lit or dark on its own. 1: a run of "
        "floors is all lit or all dark. The lit share stays the same.", 0, 1,
        work=WINDOWS,
    ))
    color_temp_k: KelvinRange = field(metadata=ui(
        "Color temperature", "Every window color this style can have.", 1500, 7000,
        work=WINDOWS, unit="K", fmt="%.0f",
    ))
    building_color_spread_k: float = field(metadata=ui(
        "Per-building spread", "Width of one building's slice of the color range. Small: "
        "each building has its own tint. Large: every building uses the whole range.",
        0, 5000, work=WINDOWS, unit="K", fmt="%.0f",
    ))
    floor_grouping: bool = field(metadata=ui(
        "Group floors", "Floors come in runs that share one color (offices). Off: every "
        "window picks its own color from the building's slice.", work=WINDOWS,
    ))
    floor_run_floors: FloatRange = field(metadata=ui(
        "Floors per run", "How many floors share one color; drawn per run.", 1, 20,
        work=WINDOWS, fmt="%.0f",
    ))
    window_color_jitter_k: float = field(metadata=ui(
        "Window color variation", "How far each window strays from its run's color.",
        0, 1000, work=WINDOWS, unit="K", fmt="%.0f",
    ))
    saturation: float = field(metadata=ui(
        "Saturation", "Color saturation of window light.", 0, 2, work=WINDOWS,
    ))
    brightness: FloatRange = field(metadata=ui(
        "Brightness", "Brightness range of lit windows; each window picks one.", 0, 5,
        work=WINDOWS,
    ))


@dataclass
class WindowConfig:
    """Lit-window look: settings for every building plus one style per kind."""

    glow_m: float = field(metadata=ui(
        "Glow", "Soft blur around windows, in meters on the wall (shrinks with "
        "distance; dropped under 2 px).", 0, 3, unit="m",
    ))
    glow_fade_px: FloatRange = field(metadata=ui(
        "Glow fade", "Glow fades out as windows get bigger on screen: full glow while a "
        "window is shorter than the low end, none once it is taller than the high end. "
        "Keeps close-up windows sharp.", 0, 40, unit="px", fmt="%.1f",
    ))
    wall_glow: float = field(metadata=ui(
        "Light on walls", "How much light lit windows cast on the wall around them. 0 "
        "leaves walls dark; 1 is about all the light the windows give.", 0, 5,
    ))
    wall_glow_reach_m: float = field(metadata=ui(
        "Light on walls: reach", "How far that light spreads. More lights walls more evenly, "
        "with the same light in all; less makes spots around single windows.", 1, 60, unit="m", fmt="%.1f",
    ))
    extinction_strength: float = field(metadata=ui(
        "Fade with distance", "How much distant windows dim through the air (0 = no "
        "fade, 1 = like lamps).", 0, 2,
    ))
    max_distance_m: float = field(metadata=ui(
        "Max distance", "Windows farther than this are not drawn.", 500, 60000,
        unit="m", fmt="%.0f",
    ))
    styles: t.Dict[str, WindowStyle] = field(metadata=ui(
        "Styles", "Window styles, each edited in its own panel.", control=HIDDEN,
    ))


@dataclass
class TerrainConfig:
    """Ground elevation for the GPU renderer (the CPU renderer is always flat)."""

    enabled: bool = field(default=False, metadata=ui(
        "Terrain", "Real ground elevation from public elevation tiles (downloaded once "
        "per area). Heights are meters above sea level, the same as the camera "
        "altitude. Off is flat ground at 0 m.", work=GEOMETRY,
    ))
    vertical_exaggeration: float = field(default=1.0, metadata=ui(
        "Vertical exaggeration", "Multiplies every ground height (1 = real). Also moves "
        "the ground relative to the camera, since both are measured from sea level.",
        0, 5, work=GEOMETRY,
    ))


@dataclass
class SkylineConfig:
    """Real 3D buildings for the GPU renderer (see placement.skyline)."""

    enabled: bool = field(default=False, metadata=ui(
        "Real buildings", "Draw the real 3D shape of tall buildings around the middle of "
        "the view, from public city models (downloaded once per area). Off, every "
        "building is a box.", work=GEOMETRY,
    ))
    min_height_m: float = field(default=30.0, metadata=ui(
        "Only taller than", "Lower buildings stay boxes, which draw much faster. 30 m is "
        "about 10 stories; 0 gives every building its real shape.", 0.0, 150.0, work=GEOMETRY,
        unit="m", fmt="%.0f",
    ))
    radius_km: float = field(default=3.0, metadata=ui(
        "Radius", "How far from the middle of the view to load them. Moving the view "
        "loads more.", 0.5, 15.0, work=GEOMETRY, unit="km", fmt="%.1f",
    ))
    lidar: bool = field(default=True, metadata=ui(
        "Fill in from lidar", "Shape big buildings the models lack from USGS laser "
        "scans of their roofs (several MB per 500 m square, downloaded once).", work=GEOMETRY,
    ))


@dataclass
class SceneConfig:
    """Top-level scene configuration.

    Holds all parameters needed to load data, build the scene, and
    produce a verification plot.
    """

    camera: CameraConfig
    bounds: BoundsConfig
    quality_presets: t.Dict[str, QualityPreset] = field(metadata={"toml_key": "quality"})
    seed: int
    zones: ZoneConfig
    lights: LightConfig
    roads: RoadsConfig
    atmosphere: AtmosphereConfig
    grade: GradeConfig = field(default_factory=GradeConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    skyline: SkylineConfig = field(default_factory=SkylineConfig)
    relief: ReliefConfig = field(default_factory=ReliefConfig)
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    water: WaterConfig = field(default_factory=WaterConfig)
    moon: NightMoonConfig = field(default_factory=NightMoonConfig)
    # By Vibe.name (see config.vibes).
    vibes: t.Dict[str, VibeConfig] = field(default_factory=build_vibe_configs)
    stars: t.Optional[StarsConfig] = None
    devmode: t.Optional["DevmodeConfig"] = None
    heat_haze: t.Optional["HeatHazeConfig"] = None
    buildings: t.Optional["BuildingConfig"] = None
    windows: t.Optional["WindowConfig"] = None
    region_name: t.Optional[str] = None
    # Shared look file this config layers over, relative to the config file
    # (see config.layers). None for a self-contained config.
    look: t.Optional[str] = None
