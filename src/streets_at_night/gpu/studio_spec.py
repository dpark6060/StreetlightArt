"""What Studio's hand-written settings panels show: sections, fields, controls, tooltips, work.

Each section becomes one menu item and popout panel (``gpu.studio_menus``).
Hand-written on purpose (not reflected from the schema): each field picks a
control that fits the value, a range that makes sense to drag, and a tooltip
that says what it does to the picture. Config fields left out here are either
edited in an inspector panel (``windows.*``, see ``gpu.studio_menus``), unused
by the GPU renderer, or fixed at scene build (see STALE_OR_SCENE_FIELDS).

Every field carries a ``work`` tag (``config.ui_meta``) saying what an edit has
to redo.
"""

import typing as t
from dataclasses import dataclass

from ..config.schema import SceneConfig
from ..config.ui_meta import GEOMETRY, LIGHTS, PLACEMENT, RENDER, WORK_ORDER

# Controls: slider, int, range (min/max pair), kelvin, kelvin_range, color,
# palette (ColorPoolConfig), combo, checkbox.


@dataclass(frozen=True)
class Field:
    """One editable value (or min/max pair) on a section's targets.

    Attributes:
        attr: Attribute path from the target ("a.b" for nested). For range
            controls, the min attribute; ``attr_max`` is the max.
        label: Short label.
        tooltip: What the value does to the picture.
        control: Control kind (see module comment).
        lo: Slider minimum.
        hi: Slider maximum.
        work: What an edit redoes.
        unit: Unit suffix for the label.
        fmt: printf format for the value.
        attr_max: Max attribute for range controls.
        options: Choices for combo controls.
    """

    attr: str
    label: str
    tooltip: str
    control: str
    lo: float = 0.0
    hi: float = 1.0
    work: str = LIGHTS
    unit: str = ""
    fmt: str = "%.2f"
    attr_max: str = ""
    options: t.Tuple[str, ...] = ()


@dataclass
class Section:
    """A settings panel editing one or more config objects at once.

    A master section has several targets (every pool of a road class); an
    edit writes the edited field, and only that field, to all of them.

    Attributes:
        category: Top-level menu.
        title: Menu item and panel title.
        targets: Config objects edited by this section.
        fields: Fields shown.
        master: True when this section edits several pools at once.
        group: Submenu under the category ("" for none), e.g. a road class.
    """

    category: str
    title: str
    targets: t.List[t.Any]
    fields: t.List[Field]
    master: bool = False
    group: str = ""


def max_work(works: t.Iterable[str]) -> t.Optional[str]:
    """The heaviest work among several edits (None for no edits)."""
    present = set(works)
    for work in reversed(WORK_ORDER):
        if work in present:
            return work
    return None


# ---------------------------------------------------------------------------
# Field lists
# ---------------------------------------------------------------------------

_LAMP_BRIGHTNESS_TIP = (
    "How bright the lamp itself looks (its core and glow). Each road segment "
    "picks one value in this range."
)

STREETLIGHT_FIELDS: t.List[Field] = [
    Field("profile.color_temp_k", "Color temperature",
          "Lamp color. ~2000 K is old high-pressure sodium (orange); 3000 K warm LED; "
          "4000-5000 K white LED.", "kelvin", 1500, 7000, LIGHTS, "K", "%.0f"),
    Field("profile.saturation", "Saturation",
          "Pushes the lamp color past the pure blackbody color (>1) or toward gray (<1). "
          "Sodium reads best around 1.2-1.4.", "slider", 0, 2, LIGHTS),
    Field("profile.brightness_min", "Lamp brightness", _LAMP_BRIGHTNESS_TIP, "range",
          0, 10, LIGHTS, attr_max="profile.brightness_max"),
    Field("profile.illumination_intensity", "Ground pool strength",
          "How strongly the lamp lights the ground under it. Independent of how bright "
          "the lamp itself looks.", "slider", 0, 3, LIGHTS),
    Field("profile.height_min", "Pole height",
          "Pole height range. Taller poles spread a wider, dimmer pool (brightness under "
          "the lamp falls with 1/height^2).", "range", 2, 30, LIGHTS, "m", "%.1f",
          attr_max="profile.height_max"),
    Field("profile.beam_angle_deg", "Beam angle",
          "Full angle of the light cone. Sets the pool's outer edge: radius = height x "
          "tan(angle / 2). Near 180 the pool gets very wide.", "slider", 10, 175, LIGHTS,
          "deg", "%.1f"),
    Field("profile.bulb_fraction", "Bulb zone",
          "Share of the pool lit directly by the bulb. Past it only the fixture's "
          "reflector lights the ground and the pool fades out.", "slider", 0, 1, LIGHTS),
    Field("profile.reflector_falloff", "Reflector fade",
          "How fast the outer reflector band fades. 1 is gentle; higher values die off "
          "quickly for a tighter pool.", "slider", 0.1, 8, LIGHTS),
    Field("profile.glow_radius", "Glow size",
          "Size of the glow halo around the lamp, in meters (scales with distance).",
          "slider", 0, 30, LIGHTS, "m", "%.1f"),
    Field("profile.spacing_min", "Pole spacing",
          "Distance between poles along the road. Re-places lights (a few seconds).",
          "range", 5, 200, PLACEMENT, "m", "%.0f", attr_max="profile.spacing_max"),
    Field("profile.side", "Sides lit",
          "Which side(s) of the road get poles. One-way highways and ramps always light "
          "only their outer edge.", "combo", work=PLACEMENT,
          options=("both", "one", "alternating")),
]

POOL_WEIGHT_FIELD = Field(
    "weight", "Share of segments",
    "How often road segments of this class get this fixture, relative to the class's "
    "other pools (and its unlit share). Re-places lights.", "slider", 0, 1, PLACEMENT,
)

UNLIT_WEIGHT_FIELD = Field(
    "weight", "Unlit share",
    "Relative share of road segments in this class with no streetlights at all. "
    "Re-places lights.", "slider", 0, 1, PLACEMENT,
)

PARKING_FIELDS: t.List[Field] = [
    Field("parking_colors", "Colors",
          "Lamp colors and how often each is picked. Re-places lights.", "palette",
          work=PLACEMENT),
    Field("parking_brightness_min", "Lamp brightness", "How bright each lot lamp looks.",
          "range", 0, 10, LIGHTS, attr_max="parking_brightness_max"),
    Field("parking_illumination_intensity", "Ground pool strength",
          "How strongly each lamp lights the lot surface.", "slider", 0, 3, LIGHTS),
    Field("parking_height_min", "Pole height", "Lot pole height range.", "range", 2, 25,
          LIGHTS, "m", "%.1f", attr_max="parking_height_max"),
    Field("parking_beam_angle_deg", "Beam angle",
          "Full cone angle; pool radius = height x tan(angle / 2).", "slider", 10, 175,
          LIGHTS, "deg", "%.1f"),
    Field("parking_bulb_fraction", "Bulb zone",
          "Share of the pool lit directly by the bulb before the reflector fade.",
          "slider", 0, 1, LIGHTS),
    Field("parking_reflector_falloff", "Reflector fade",
          "How fast the outer band fades; higher is tighter.", "slider", 0.1, 8, LIGHTS),
    Field("parking_glow_radius", "Glow size", "Glow halo size in meters.", "slider", 0, 30,
          LIGHTS, "m", "%.1f"),
    Field("parking_grid_spacing_min", "Pole spacing",
          "Grid spacing between lot poles. Re-places lights.", "range", 5, 100, PLACEMENT,
          "m", "%.0f", attr_max="parking_grid_spacing_max"),
]

SIGN_FIELDS: t.List[Field] = [
    Field("sign_colors", "Colors", "Sign colors and how often each is picked. Re-places "
          "lights.", "palette", work=PLACEMENT),
    Field("sign_brightness_min", "Brightness", "How bright each sign looks.", "range", 0,
          10, LIGHTS, attr_max="sign_brightness_max"),
    Field("sign_glow_radius", "Glow size", "Glow halo size in meters.", "slider", 0, 30,
          LIGHTS, "m", "%.1f"),
    Field("sign_illumination_intensity", "Spill strength",
          "How strongly a sign lights the ground in front of it.", "slider", 0, 3, LIGHTS),
    Field("sign_illumination_radius", "Spill radius", "How far the ground spill reaches.",
          "slider", 0, 40, LIGHTS, "m", "%.1f"),
    Field("sign_illumination_inner_fraction", "Flat center",
          "Share of the spill at full strength before it fades.", "slider", 0, 1, LIGHTS),
    Field("sign_illumination_falloff", "Spill fade",
          "Fade curve of the spill edge; higher is a tighter spot.", "slider", 0.1, 8, LIGHTS),
]

STOREFRONT_FIELDS: t.List[Field] = [
    Field("storefront_colors", "Colors", "Storefront colors and how often each is picked. "
          "Re-places lights.", "palette", work=PLACEMENT),
    Field("storefront_brightness_min", "Brightness", "How bright each storefront light "
          "looks.", "range", 0, 10, LIGHTS, attr_max="storefront_brightness_max"),
    Field("storefront_glow_radius", "Glow size", "Glow halo size in meters.", "slider", 0,
          30, LIGHTS, "m", "%.1f"),
    Field("storefront_illumination_intensity", "Spill strength",
          "How strongly it lights the sidewalk in front.", "slider", 0, 3, LIGHTS),
    Field("storefront_illumination_radius", "Spill radius", "How far the spill reaches.",
          "slider", 0, 40, LIGHTS, "m", "%.1f"),
    Field("storefront_illumination_inner_fraction", "Flat center",
          "Share of the spill at full strength before it fades.", "slider", 0, 1, LIGHTS),
    Field("storefront_illumination_falloff", "Spill fade",
          "Fade curve of the spill edge; higher is a tighter spot.", "slider", 0.1, 8, LIGHTS),
    Field("storefront_spacing_min", "Spacing", "Distance between storefront lights along a "
          "building face. Re-places lights.", "range", 1, 30, PLACEMENT, "m", "%.1f",
          attr_max="storefront_spacing_max"),
]

HEADLIGHT_FIELDS: t.List[Field] = [
    Field("headlight_colors", "Colors", "Headlight colors and how often each is picked. "
          "Re-places lights.", "palette", work=PLACEMENT),
    Field("headlight_brightness_min", "Brightness", "How bright headlights look.", "range",
          0, 10, LIGHTS, attr_max="headlight_brightness_max"),
    Field("headlight_glow_radius", "Glow size", "Glow halo size in meters.", "slider", 0,
          20, LIGHTS, "m", "%.1f"),
    Field("headlight_illumination_intensity", "Beam strength",
          "How strongly the headlight beam lights the road ahead.", "slider", 0, 3, LIGHTS),
    Field("headlight_beam_length", "Beam length", "How far ahead the beam reaches.",
          "slider", 0, 80, LIGHTS, "m", "%.1f"),
    Field("headlight_beam_angle_deg", "Beam width", "Full horizontal beam angle.", "slider",
          5, 120, LIGHTS, "deg", "%.0f"),
    Field("headlight_illumination_inner_fraction", "Flat near part",
          "Share of the beam length at full strength before it fades.", "slider", 0, 1,
          LIGHTS),
    Field("headlight_illumination_falloff", "Beam fade",
          "Fade curve toward the beam's end; higher fades sooner.", "slider", 0.1, 8, LIGHTS),
]

TAILLIGHT_FIELDS: t.List[Field] = [
    Field("taillight_colors", "Colors", "Taillight colors and how often each is picked. "
          "Re-places lights.", "palette", work=PLACEMENT),
    Field("taillight_brightness_min", "Brightness", "How bright taillights look.", "range",
          0, 10, LIGHTS, attr_max="taillight_brightness_max"),
    Field("taillight_glow_radius", "Glow size", "Glow halo size in meters.", "slider", 0,
          20, LIGHTS, "m", "%.1f"),
    Field("taillight_illumination_intensity", "Glow on road",
          "How strongly taillights tint the road behind the car.", "slider", 0, 3, LIGHTS),
    Field("taillight_illumination_radius", "Glow-on-road radius", "Size of that red tint.",
          "slider", 0, 15, LIGHTS, "m", "%.1f"),
    Field("taillight_illumination_inner_fraction", "Flat center",
          "Share of the tint at full strength before it fades.", "slider", 0, 1, LIGHTS),
    Field("taillight_illumination_falloff", "Fade", "Fade curve of the tint edge.",
          "slider", 0.1, 8, LIGHTS),
]

_TRAFFIC_TIP = ("Distance between cars on {road} roads; smaller is busier. "
                "Re-places lights.")
TRAFFIC_FIELDS: t.List[Field] = [
    *[
        Field(f"density_{key}_min", f"{label} spacing", _TRAFFIC_TIP.format(road=label.lower()),
              "range", 5, 500, PLACEMENT, "m", "%.0f", attr_max=f"density_{key}_max")
        for key, label in (("highway", "Highway"), ("ramp", "Ramp"), ("major", "Major road"),
                           ("collector", "Collector"), ("residential", "Residential"),
                           ("service", "Service"))
    ],
    Field("separation_min", "Lamp separation",
          "Distance between a car's two lamps. Re-places lights.", "range", 0.5, 4,
          PLACEMENT, "m", "%.2f", attr_max="separation_max"),
]

BUILDING_FIELDS: t.List[Field] = [
    Field("wall_color", "Wall color", "Base color of building walls.", "color",
          work=GEOMETRY),
    Field("roof_color", "Roof color", "Color of roofs.", "color", work=GEOMETRY),
    Field("face_shade_strength", "Wall shading",
          "How different walls facing different ways look (a fixed moonlight cue).",
          "slider", 0, 1, GEOMETRY),
    Field("building_max_distance_m", "Max distance",
          "Buildings farther than this are not drawn.", "slider", 500, 60000, RENDER, "m",
          "%.0f"),
]

SURFACE_FIELDS: t.List[Field] = [
    Field("reflectance", "Reflectance",
          "How much light walls and roofs catch from nearby streetlights, parking lights and "
          "headlights. 0 leaves buildings dark.", "slider", 0, 1,
          RENDER),
]

GROUND_FIELDS: t.List[Field] = [
    Field("zones.colors.default_ground", "Ground", "Color of ground outside any zone.",
          "color", work=GEOMETRY),
    Field("zones.colors.commercial", "Commercial zones", "Ground color of commercial areas.",
          "color", work=GEOMETRY),
    Field("zones.colors.industrial", "Industrial zones", "Ground color of industrial areas.",
          "color", work=GEOMETRY),
    Field("zones.colors.park_forest", "Parks and forest", "Ground color of parks and woods.",
          "color", work=GEOMETRY),
    Field("zones.colors.water", "Water", "Color of rivers and lakes.", "color",
          work=GEOMETRY),
    *[
        Field(f"roads.export.{key}.color", f"{label} roads",
              f"Surface color of {label.lower()} roads.", "color", work=GEOMETRY)
        for key, label in (("highway", "Highway"), ("major_road", "Major"),
                           ("collector", "Collector"), ("residential", "Residential"),
                           ("service", "Service"), ("minor", "Minor"))
    ],
]

POOL_FIELDS: t.List[Field] = [
    Field("atmosphere.illumination_brightness", "Pool brightness",
          "Master strength of every ground light pool.", "int", 0, 255, LIGHTS),
    Field("lights.illumination.knee_start", "Knee start",
          "Where overlapping pools start to compress instead of adding up.", "slider", 0,
          10, RENDER),
    Field("lights.illumination.knee_max", "Knee ceiling",
          "The brightest stacked pools can get.", "slider", 0, 10, RENDER),
    Field("lights.streetlights.color_temp_shift_k", "Citywide color shift",
          "Adds to every streetlight's color temperature: push the whole city from sodium "
          "toward LED.", "slider", -3000, 3000, LIGHTS, "K", "%.0f"),
]

ATMOSPHERE_FIELDS: t.List[Field] = [
    Field("atmosphere.falloff_distance", "Air clarity",
          "Distance at which lights dim to ~37% through the air. Lower is hazier.",
          "slider", 1000, 60000, LIGHTS, "m", "%.0f"),
    Field("atmosphere.haze_enabled", "Haze", "Adds the glowing veil of lit air over "
          "distant ground.", "checkbox", work=RENDER),
    Field("atmosphere.haze_color", "Haze color", "Color of the veil.", "color", work=RENDER),
    Field("atmosphere.haze_alpha", "Haze strength", "Strength of the veil.", "int", 0, 255,
          RENDER),
    Field("atmosphere.horizon_glow_color", "Horizon glow color",
          "Color of the band of light along the horizon.", "color", work=RENDER),
    Field("atmosphere.horizon_glow_width_px", "Horizon glow width",
          "Height of that band in pixels.", "int", 0, 600, RENDER, "px"),
    Field("atmosphere.horizon_glow_peak_alpha", "Horizon glow strength",
          "Strength of that band.", "int", 0, 255, RENDER),
    Field("atmosphere.min_brightness_threshold", "Cutoff",
          "Lamps dimmer than this after the air's fade are not drawn.", "slider", 0, 0.5,
          LIGHTS, fmt="%.3f"),
]

GLOW_FIELDS: t.List[Field] = [
    Field("atmosphere.glow_max_alpha", "Glow strength",
          "Brightness of every lamp's glow halo.", "int", 0, 255, LIGHTS),
    Field("atmosphere.glow_falloff_steepness", "Core sharpness",
          "Width of the bright center of each halo.", "slider", 0.1, 4, RENDER),
    Field("atmosphere.glow_tail_strength", "Glare share",
          "How much of the halo is wide, faint glare instead of the tight center.",
          "slider", 0, 1, RENDER),
    Field("atmosphere.glow_wing_exponent", "Glare falloff",
          "How quickly the glare fades; lower reaches farther.", "slider", 1, 6, RENDER),
    Field("atmosphere.glow_cutoff_mult", "Glare reach",
          "Where the glare is cut off, as a multiple of the halo size.", "slider", 1, 20,
          RENDER),
    Field("atmosphere.glow_expansion_enabled", "Grow with distance",
          "Make halos larger with distance, like scattering in hazy air.", "checkbox",
          work=LIGHTS),
    Field("atmosphere.scatter_distance", "Growth distance",
          "Distance at which a halo has doubled in size (when growing).", "slider", 500,
          60000, LIGHTS, "m", "%.0f"),
]

GRADE_FIELDS: t.List[Field] = [
    Field("grade.exposure", "Exposure", "Overall brightness in stops.", "slider", -3, 3,
          RENDER, "stops"),
    Field("grade.tonemap", "Tone map", "ACES rolls bright lights off softly; clip cuts "
          "them hard.", "combo", work=RENDER, options=("aces", "clip")),
    Field("atmosphere.vignette_strength", "Vignette", "How much the corners darken.",
          "slider", 0, 1, RENDER),
    Field("atmosphere.vignette_radius", "Vignette start",
          "Where darkening starts, as a fraction of the half-diagonal.", "slider", 0, 1,
          RENDER),
    Field("stars.stars_enabled", "Stars", "Faint stars in the sky.", "checkbox",
          work=LIGHTS),
    Field("stars.count", "Star count", "Number of stars.", "int", 0, 5000, LIGHTS),
    Field("stars.brightness_min", "Star brightness", "Brightness range of stars.", "range",
          0, 1, LIGHTS, attr_max="stars.brightness_max"),
]

# Config fields deliberately not in the panel: unused by the GPU renderer, or
# baked in when the scene is built (changing them needs a scene rebuild).
STALE_OR_SCENE_FIELDS: t.Tuple[str, ...] = (
    "atmosphere.illumination_min_radius",       # unused anywhere
    "zones.house.setback",                      # unused anywhere
    "quality.ground_tile_resolution",           # unused anywhere
    "quality.illumination_resolution_multiplier",  # CPU illumination map only
    "zones.tile_size_meters", "zones.tile_resolution_px",  # CPU ground tiles only
    "roads.preview", "roads.export.*.width",    # pygame preview / CPU pixel widths
    "devmode", "heat_haze",                     # 2D devmode / animation only
    "zones.house.*", "buildings.height_jitter", "buildings.height_defaults",  # scene build
    "buildings.floor_height_m",                 # scene build (OSM levels -> height)
)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

_STREETLIGHT_CLASSES: t.Tuple[t.Tuple[str, str], ...] = (
    ("highway", "Highway"), ("highway_ramp", "Highway ramp"), ("major_road", "Major road"),
    ("collector", "Collector"), ("residential", "Residential"), ("service", "Service"),
)


def build_sections(config: SceneConfig) -> t.List[Section]:
    """All panel sections, with targets pointing into the live config.

    Rebuild after the config object is replaced (targets hold references).

    Args:
        config (SceneConfig): Working config.

    Returns:
        list[Section]: Sections in display order.
    """
    lights = config.lights
    sections: t.List[Section] = []
    for key, label in _STREETLIGHT_CLASSES:
        entries = getattr(lights.streetlights, key)
        lit = [e for e in entries if e.profile is not None]
        unlit = [e for e in entries if e.profile is None]
        if len(lit) > 1:
            sections.append(Section(
                "Streetlights", "All pools", lit, list(STREETLIGHT_FIELDS), master=True,
                group=label,
            ))
        if unlit:
            sections.append(Section(
                "Streetlights", "Unlit share", unlit, [UNLIT_WEIGHT_FIELD], group=label,
            ))
        for i, entry in enumerate(lit):
            sections.append(Section(
                "Streetlights", f"Pool {i}", [entry],
                [*STREETLIGHT_FIELDS, POOL_WEIGHT_FIELD], group=label,
            ))

    commercial, cars = lights.commercial, lights.cars
    sections += [
        Section("Commercial", "Parking lots", [commercial], PARKING_FIELDS),
        Section("Commercial", "Signs", [commercial], SIGN_FIELDS),
        Section("Commercial", "Storefronts", [commercial], STOREFRONT_FIELDS),
        Section("Cars", "Headlights", [cars], HEADLIGHT_FIELDS),
        Section("Cars", "Taillights", [cars], TAILLIGHT_FIELDS),
        Section("Cars", "Traffic", [cars], TRAFFIC_FIELDS),
    ]
    if config.buildings is not None:
        sections += [
            Section("Buildings", "Walls and roofs", [config.buildings], BUILDING_FIELDS),
            Section("Buildings", "Surface", [config.buildings], SURFACE_FIELDS),
        ]
    sections += [
        Section("Ground", "Ground and road colors", [config], GROUND_FIELDS),
        Section("Scene", "Ground pools", [config], POOL_FIELDS),
        Section("Scene", "Atmosphere", [config], ATMOSPHERE_FIELDS),
        Section("Scene", "Glow", [config], GLOW_FIELDS),
        Section("Scene", "Grade and sky", [config], [
            f for f in GRADE_FIELDS if config.stars is not None or not f.attr.startswith("stars.")
        ]),
    ]
    return sections


# ---------------------------------------------------------------------------
# Attribute paths
# ---------------------------------------------------------------------------


def get_value(target: t.Any, attr: str) -> t.Any:
    """Read a dotted attribute path from a target."""
    for part in attr.split("."):
        target = getattr(target, part)
    return target


def set_value(target: t.Any, attr: str, value: t.Any) -> None:
    """Write a dotted attribute path on a target."""
    *parents, last = attr.split(".")
    for part in parents:
        target = getattr(target, part)
    setattr(target, last, value)
