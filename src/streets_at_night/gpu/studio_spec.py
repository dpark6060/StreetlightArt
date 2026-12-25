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
        vibe_note: As ``UiMeta.vibe_note``: the field does nothing while a vibe is on.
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
    vibe_note: str = ""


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
    Field("profile.road_stretch", "Stretch along road",
          "How much longer the pool is along the road, and narrower across it. 1 is round. "
          "Total light stays the same.", "slider", 1, 3, LIGHTS, "x"),
    Field("profile.intersection_boost", "Intersection boost",
          "Times the ground light of poles at intersections. Needs Poles at intersections.",
          "slider", 0, 4, LIGHTS, "x"),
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
    Field("profile.at_intersections", "Poles at intersections",
          "One pole with a round pool at every intersection, and each block divided evenly at "
          "about the pole spacing, on one side of the road. Re-places lights.", "checkbox",
          work=PLACEMENT),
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
    Field("parking_by_property", "Lots per building",
          "Give each building its own lot beside it, with its own color, spacing and height. "
          "Off: one pole grid covers all open ground. Everything below needs this on. "
          "Re-places lights.", "checkbox", work=PLACEMENT),
    Field("parking_share", "Buildings with parking",
          "Share of commercial buildings that have a lot. Re-places lights.", "slider", 0, 1,
          PLACEMENT),
    Field("parking_lot_size_min", "Lot size",
          "Lot area as a multiple of the building's footprint. Re-places lights.", "range",
          0.1, 8, PLACEMENT, "x", "%.1f", attr_max="parking_lot_size_max"),
    Field("parking_ring_share", "Poles around the edge",
          "Share of small lots whose poles ring the edge, close together, instead of standing "
          "in a grid. Re-places lights.", "slider", 0, 1, PLACEMENT),
    Field("parking_leftover_dark", "Rest: dark",
          "How often ground without a lot has no lights, relative to the two below. "
          "Re-places lights.", "slider", 0, 1, PLACEMENT),
    Field("parking_leftover_yard", "Rest: yard lights",
          "How often it has a few scattered poles. Re-places lights.", "slider", 0, 1, PLACEMENT),
    Field("parking_leftover_driveway", "Rest: lit driveway",
          "How often its driveway has a line of lights. Dark where the map has no driveway. "
          "Re-places lights.", "slider", 0, 1, PLACEMENT),
    Field("parking_yard_spacing_min", "Yard light spacing",
          "Rough distance between scattered yard poles. Re-places lights.", "range", 20, 300,
          PLACEMENT, "m", "%.0f", attr_max="parking_yard_spacing_max"),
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

WALL_LIGHT_FIELDS: t.List[Field] = [
    Field("wall_light_colors", "Colors", "Lamp colors and how often each is picked, once per "
          "building. Re-places lights.", "palette", work=PLACEMENT),
    Field("wall_light_brightness_min", "Brightness", "How bright each building's wall lights "
          "look.", "range", 0, 10, LIGHTS, attr_max="wall_light_brightness_max"),
    Field("wall_light_glow_radius", "Glow size", "Glow halo size in meters.", "slider", 0, 30,
          LIGHTS, "m", "%.1f"),
    Field("wall_light_illumination_intensity", "Spill strength",
          "How strongly each lights the ground along the wall.", "slider", 0, 3, LIGHTS),
    Field("wall_light_illumination_radius", "Spill radius", "How far the spill reaches.",
          "slider", 0, 40, LIGHTS, "m", "%.1f"),
    Field("wall_light_illumination_inner_fraction", "Flat center",
          "Share of the spill at full strength before it fades.", "slider", 0, 1, LIGHTS),
    Field("wall_light_illumination_falloff", "Spill fade",
          "Fade curve of the spill edge; higher is a tighter spot.", "slider", 0.1, 8, LIGHTS),
    Field("wall_light_spacing_min", "Spacing", "Distance between lights along a wall, picked "
          "once per building. Re-places lights.", "range", 3, 60, PLACEMENT, "m", "%.0f",
          attr_max="wall_light_spacing_max"),
    Field("wall_light_height_min", "Mounting height", "Height on the wall, never above the "
          "roof. Re-places lights.", "range", 1, 12, PLACEMENT, "m", "%.1f",
          attr_max="wall_light_height_max"),
    Field("wall_light_share", "Share of buildings", "Share of the buildings that qualify that "
          "have wall lights. Re-places lights.", "slider", 0, 1, PLACEMENT),
    Field("wall_light_max_building_height", "Tallest building", "Buildings taller than this "
          "get no wall lights. Re-places lights.", "slider", 3, 60, PLACEMENT, "m", "%.0f"),
    Field("wall_light_min_building_area", "Smallest footprint", "Buildings with a smaller "
          "footprint get no wall lights. Re-places lights.", "slider", 0, 3000, PLACEMENT,
          "m2", "%.0f"),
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

_TRAFFIC_CLASSES: t.Tuple[t.Tuple[str, str, float], ...] = (  # key, label, most cars per km
    ("highway", "Highway", 100), ("ramp", "Ramp", 50), ("major", "Major road", 80),
    ("collector", "Collector", 50), ("residential", "Residential", 30),
    ("service", "Service", 20),
)
DENSITY_FIELDS: t.List[Field] = [
    Field(f"density_{key}", label,
          f"Cars per km on {label.lower()}s, both directions together. Re-places lights.",
          "slider", 0, most, PLACEMENT, "cars/km", "%.1f")
    for key, label, most in _TRAFFIC_CLASSES
]
SPEED_FIELDS: t.List[Field] = [
    Field(f"speed_{key}", label,
          f"How fast cars drive on {label.lower()}s. Turn driving on with View > Moving cars.",
          "slider", 0, 60, RENDER, "m/s", "%.1f")
    for key, label, _ in _TRAFFIC_CLASSES
]
GAP_FIELDS: t.List[Field] = [
    *[
        Field(f"min_gap_{key}", f"{label} closest gap",
              "Smallest distance between two cars in a lane. Re-places lights.", "slider",
              5, 100, PLACEMENT, "m", "%.0f")
        for key, label, _ in _TRAFFIC_CLASSES
    ],
    *[
        Field(f"platoon_{key}", f"{label} bunching",
              "Share of cars following the one ahead at the closest gap. Higher gives tight "
              "groups with long empty stretches between. Re-places lights.", "slider", 0,
              0.95, PLACEMENT)
        for key, label, _ in _TRAFFIC_CLASSES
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

_VIBE_HAZE_NOTE = "The vibe has its own: View > Vibe > Day or Night > haze."

ATMOSPHERE_FIELDS: t.List[Field] = [
    Field("atmosphere.falloff_distance", "Air clarity",
          "Distance at which lights dim to ~37% through the air. Lower is hazier. "
          "The haze below builds up over it too; a vibe's haze has its own distance.",
          "slider", 1000, 60000, LIGHTS, "m", "%.0f"),
    Field("atmosphere.haze_enabled", "Haze", "Adds the glowing veil of lit air over "
          "distant ground.", "checkbox", work=RENDER, vibe_note=_VIBE_HAZE_NOTE),
    Field("atmosphere.haze_color", "Haze color", "Color of the veil.", "color", work=RENDER,
          vibe_note=_VIBE_HAZE_NOTE),
    Field("atmosphere.haze_alpha", "Haze strength", "Strength of the veil.", "int", 0, 255,
          RENDER, vibe_note=_VIBE_HAZE_NOTE),
    Field("atmosphere.horizon_glow_color", "Horizon glow color",
          "Color of the band of light along the horizon.", "color", work=RENDER,
          vibe_note="The band takes the vibe's own horizon color: View > Vibe > Day or Night > sky."),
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
    Field("stars.real_sky", "Real sky", "Fix the stars in the sky, so they move with the view, "
          "with a few bright ones among many faint ones. Hills and buildings hide them. Off, "
          "they are dim dots that stay in the same place on the screen.", "checkbox", work=LIGHTS,
          vibe_note="A vibe's stars stay fixed to the screen."),
    Field("stars.count", "Star count", "Number of stars. With Real sky, about how many a view of "
          "only sky, 60 degrees wide, shows.", "int", 0, 5000, LIGHTS),
    Field("stars.brightness_min", "Star brightness", "Brightness range of stars. Real sky draws "
          "them 6 times as bright.", "range", 0, 1, LIGHTS, attr_max="stars.brightness_max"),
]

SHIMMER_FIELDS: t.List[Field] = [
    Field("amplitude_px", "Amount",
          "How far the air shifts the farthest lights, in pixels of a 1920 pixel wide view. "
          "Under 1 they flicker in place; above it they visibly wobble. Turn it on with "
          "View > Shimmer. `animate` uses these settings too.", "slider", 0, 10, RENDER, "px"),
    Field("speed", "Speed", "How fast the air moves: multiplies every layer's speeds.",
          "slider", 0, 5, RENDER, "x"),
    Field("start_distance_m", "Start distance",
          "Lights nearer than this hold still.", "slider", 0, 30000, RENDER, "m", "%.0f"),
    Field("max_distance_m", "Full distance",
          "Lights this far away or farther shimmer the full amount.", "slider", 1000, 60000,
          RENDER, "m", "%.0f"),
    Field("distance_exponent", "Distance curve",
          "How the shimmer grows from the start distance to the full distance. 1 is even; "
          "higher keeps it for the farthest lights.",
          "slider", 0.1, 5, RENDER),
]

SHIMMER_LAYER_FIELDS: t.List[Field] = [
    Field("weight", "Strength", "This layer's share of the shimmer.", "slider", 0, 2, RENDER),
    Field("L0", "Swirl size",
          "Size of this layer's swirls of air. Small ones move every light on its own; large "
          "ones sway neighboring lights together.", "slider", 0.1, 20, RENDER, "m"),
    Field("wind_y_pxs", "Vertical speed",
          "How fast this layer drifts up or down the view. Faster means quicker flicker.",
          "slider", -200, 200, RENDER, "px/s", "%.0f"),
    Field("wind_x_pxs", "Sideways speed", "How fast this layer drifts across the view.",
          "slider", -200, 200, RENDER, "px/s", "%.0f"),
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
    "devmode",                                  # 2D devmode only
    "heat_haze.enabled", "heat_haze.sky_distance_factor",  # animate / preview only
    "heat_haze.screen_*_px",                    # animate only
    "heat_haze.seed", "heat_haze.layers.*.pixel_scale_m",  # noise grain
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
        Section("Commercial", "Wall lights", [commercial], WALL_LIGHT_FIELDS),
        Section("Cars", "Headlights", [cars], HEADLIGHT_FIELDS),
        Section("Cars", "Taillights", [cars], TAILLIGHT_FIELDS),
        Section("Cars", "Density", [cars], DENSITY_FIELDS, group="Traffic"),
        Section("Cars", "Speed", [cars], SPEED_FIELDS, group="Traffic"),
        Section("Cars", "Gaps", [cars], GAP_FIELDS, group="Traffic"),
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
    if config.heat_haze is not None:
        sections.append(Section("Scene", "All layers", [config.heat_haze], SHIMMER_FIELDS,
                                group="Shimmer"))
        sections += [
            Section("Scene", f"Layer {i}", [layer], SHIMMER_LAYER_FIELDS, group="Shimmer")
            for i, layer in enumerate(config.heat_haze.layers)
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
