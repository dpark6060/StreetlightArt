"""Every placed light as flat arrays, re-evaluated from the config in numpy.

Placement (where lights are, which pool each streetlight drew, which palette
color each sign got) is slow and stays in the placers. Everything else about
a light (height, brightness, color temperature, glow, beam shape, pool
strength) is a pure function of the config plus the random draw it was placed
with. The table stores those draws, so an edit to any of those values is a
vectorized re-evaluation over all lights instead of a 3 s re-placement.

Placed heights are above the ground; the table also holds the height of the
terrain or bridge deck under each light (``ground_z``), added when positions are
evaluated.

``evaluate`` produces exactly what ``gpu_scene.pack_pool_lights`` and
``pack_sprites`` produce from the LightSource objects on flat ground (tests
hold the two paths equal), in the same record layouts, plus each pool's decal
box height in the free ``b.zw`` slots.
"""

import dataclasses
import math
import typing as t
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..camera.camera import Camera
from ..config.schema import AtmosphereConfig, SceneConfig
from ..models.car import CAR_LIGHT_SIZE_M, get_facing
from ..models.commercial import (
    PARKING_CORE_SIZE_M,
    SIGN_CORE_SIZE_M,
    STOREFRONT_CORE_SIZE_M,
    WALL_CORE_SIZE_M,
)
from ..models.illumination import BeamIllumination
from ..models.streetlight import STREETLIGHT_CORE_SIZE_M
from ..models.terrain import Terrain
from ..models.water import Water
from ..rendering.color_space import srgb_to_linear
from ..rendering.illumination_pass import REFERENCE_POLE_HEIGHT_M
from ..rendering.light_pass import MIN_GLOW_RADIUS_PX
from ..rendering.render_utils import compute_focal_length
from ..scene.bridge_decks import MIN_LIFT_M, BridgeDecks, get_raised_share
from ..utils.colors import kelvin_to_rgb
from .gpu_scene import (
    POOL_CONE,
    POOL_DIRECTIONAL,
    POOL_LIGHT_FLOATS,
    POOL_PHYSICAL,
    SPRITE_FLOATS,
)
from .water_lamps import find_water_heights

# Light kinds.
STREETLIGHT, PARKING, SIGN, STOREFRONT, CAR_POINT, CAR_CONE, WALL = range(7)

# A pool's decal box reaches this far above and below the ground at its light
# on flat ground, plus its reach times the steepest slope near the light. A box
# much taller than its ground needs costs the GPU a lot: it covers more pixels.
DECAL_GROUND_MARGIN_M: float = 1.0
# How far around each light that slope is looked up. A pool reaching further uses
# the steepest slope anywhere.
SLOPE_RADIUS_M: float = 250.0
# A light on a raised road reaches at least this far instead: where surface_match
# in city_decals.wgsl has faded to nothing along the deck.
DECAL_DECK_MARGIN_M: float = 2.5
DECAL_DECK_SLOPE: float = 0.15

# City pool record: a PoolLight plus the light's raised share (0 on the ground,
# 1 on a deck of its own).
CITY_POOL_FLOATS: int = POOL_LIGHT_FLOATS + 1

_KIND_BY_TAG = {"streetlight": STREETLIGHT, "parking": PARKING, "sign": SIGN,
                "storefront": STOREFRONT, "wall": WALL}

# fs_sprite draws a core of radius r as clamp(r - d + 0.5, 0, 1), which adds
# pi * (r^2 + 1/12) px^2 of light for r >= 0.5: the 1/12 is its soft edge.
_CORE_EDGE_PX2: float = 1.0 / 12.0

# A glow is radial inside a square, so its light is eight equal wedges; these
# are the Gauss-Legendre directions and weights across one wedge (0 to 45 deg).
_WEDGE_NODES, _WEDGE_NODE_WEIGHTS = np.polynomial.legendre.leggauss(8)
_WEDGE_ANGLES: np.ndarray = (_WEDGE_NODES + 1.0) * math.pi / 8.0
_WEDGE_WEIGHTS: np.ndarray = _WEDGE_NODE_WEIGHTS * math.pi / 8.0

# A city's lights are evaluated in runs of this many, a few at a time: numpy works
# outside Python's lock, so 300,000 lights take 16 ms instead of 46. Shorter runs
# spend more of their time holding the lock.
_LIGHTS_PER_RUN: int = 40_000
_RUNS = ThreadPoolExecutor(max_workers=5, thread_name_prefix="lights")

# Steps in the table of the glow tail's radial integral.
_TAIL_TABLE_STEPS: int = 4096


@dataclass
class LightTable:
    """Placed lights as structure-of-arrays.

    Attributes:
        kind: (N,) light kind code.
        group: (N,) index into ``groups`` for streetlights, else -1.
        groups: (road-class key, pool index) per streetlight group.
        xyz: (N, 3) placed position; z is height above the ground (replaced
            for height-sampled kinds).
        u_height: (N,) the uniform draw behind the pole height.
        u_brightness: (N,) the uniform draw behind the brightness (of a car's
            headlights).
        color: (N, 3) fixed sRGB color for palette-picked kinds (0-255); a
            car's headlight color.
        u_taillight: (N,) the uniform draw behind a car's taillight brightness.
        taillight_color: (N, 3) a car's taillight color (0-255).
        direction: (N, 2) travel direction of a car; direction of the road a
            streetlight's pool stretches along, 0 at an intersection (a round pool).
        aim: (N, 2) from a streetlight to the center of its pool.
        center: (N, 2) center of the car a light is on.
        road: (N,) index of the road a streetlight or car is on, else -1.
        ground_z: (N,) height of the surface each light stands on: the
            terrain, or its road's deck where that is raised.
        lift: (N,) how far that surface is above the terrain; 0 on the ground.
        nearby_slope: (N,) steepest slope of the terrain within SLOPE_RADIUS_M of
            each light (rise over run).
        ground_slope: The terrain's steepest slope anywhere.
        water_z: (N,) height of the water a lamp shows in, NaN for lamps that show in
            none and for cars; None without water.
    """

    kind: np.ndarray
    group: np.ndarray
    groups: t.List[t.Tuple[str, int]]
    xyz: np.ndarray
    u_height: np.ndarray
    u_brightness: np.ndarray
    color: np.ndarray
    u_taillight: np.ndarray
    taillight_color: np.ndarray
    direction: np.ndarray
    aim: np.ndarray
    center: np.ndarray
    road: np.ndarray
    ground_z: np.ndarray
    lift: np.ndarray
    nearby_slope: np.ndarray
    ground_slope: float
    water_z: t.Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.kind)

    def __post_init__(self) -> None:
        """Precompute row indices per kind and per streetlight group.

        Index arrays instead of boolean masks keep each evaluation pass
        proportional to the lights it touches, not to the whole table.
        """
        self.rows = {kind: np.flatnonzero(self.kind == kind) for kind in range(7)}
        street = self.rows[STREETLIGHT]
        self.group_rows = [street[self.group[street] == g] for g in range(len(self.groups))]

    @cached_property
    def runs(self) -> t.List["LightTable"]:
        """The table cut into runs of _LIGHTS_PER_RUN lights, in order."""
        if len(self) <= _LIGHTS_PER_RUN:
            return [self]
        return [
            self.take(slice(start, start + _LIGHTS_PER_RUN))
            for start in range(0, len(self), _LIGHTS_PER_RUN)
        ]

    def take(self, rows: t.Union[np.ndarray, slice]) -> "LightTable":
        """The table with only some of its lights."""
        return dataclasses.replace(self, **{
            f.name: getattr(self, f.name)[rows] for f in dataclasses.fields(self)
            if isinstance(getattr(self, f.name), np.ndarray)
        })


def pick_lights(table: LightTable, with_cars: bool, with_fixed: bool) -> LightTable:
    """The table without the lights a frame draws in another way.

    Args:
        table (LightTable): Placed lights.
        with_cars (bool): Keep the lights of cars.
        with_fixed (bool): Keep all the others.
    """
    is_car = (table.kind == CAR_POINT) | (table.kind == CAR_CONE)
    return table.take(np.where(is_car, with_cars, with_fixed))


def set_light_water(
    table: LightTable, water: t.Optional[Water], terrain: Terrain, buildings: t.Sequence[t.Any]
) -> LightTable:
    """The same lights beside other water.

    Args:
        table (LightTable): Placed lights.
        water (Water, optional): Water that reflects.
        terrain (Terrain): The ground.
        buildings (Sequence[Building]): What can stand between a lamp and the water.

    Returns:
        LightTable: A copy with the height of the water each lamp shows in.
    """
    if water is None:
        return dataclasses.replace(table, water_z=None)
    lamps = np.flatnonzero((table.kind != CAR_POINT) & (table.kind != CAR_CONE))
    water_z = np.full(len(table), np.nan)
    water_z[lamps] = find_water_heights(table.xyz[lamps, :2], water, terrain, buildings)
    return dataclasses.replace(table, water_z=water_z)


def _u(value: float, lo: float, hi: float) -> float:
    """Recover the uniform draw behind rng.uniform(lo, hi) == value.

    A degenerate range carries no draw; 0.5 places the value mid-range if the
    range is later widened.
    """
    if hi - lo <= 1e-12:
        return 0.5
    return min(max((value - lo) / (hi - lo), 0.0), 1.0)


def _get_surface(
    xy: np.ndarray, road: np.ndarray, terrain: Terrain, decks: BridgeDecks
) -> t.Tuple[np.ndarray, np.ndarray]:
    """Height of the surface under each light, and how far it is above the terrain.

    Args:
        xy (np.ndarray): (N, 2) light positions.
        road (np.ndarray): (N,) road index of each light, or -1.
        terrain (Terrain): The ground.
        decks (BridgeDecks): The raised roads.

    Returns:
        tuple[np.ndarray, np.ndarray]: (N,) heights and (N,) lifts, in meters.
    """
    surface = terrain.get_heights(xy)
    lift = np.zeros(len(xy))
    rows = np.flatnonzero(np.isin(road, list(decks.profiles)))
    rows = rows[np.argsort(road[rows], kind="stable")]
    roads, starts = np.unique(road[rows], return_index=True)
    for index, on_road in zip(roads.tolist(), np.split(rows, starts[1:])):
        road_z, road_lift = decks.profiles[index].get_surface(xy[on_road])
        raised = road_lift > MIN_LIFT_M
        surface[on_road[raised]] = road_z[raised]
        lift[on_road[raised]] = road_lift[raised]
    return surface, lift


def set_light_ground(table: LightTable, terrain: Terrain, decks: BridgeDecks) -> LightTable:
    """The same lights standing on a different terrain and its bridges.

    Args:
        table (LightTable): Placed lights.
        terrain (Terrain): Ground to stand them on.
        decks (BridgeDecks): Raised roads; their own lights and cars stand on them.

    Returns:
        LightTable: A copy with the surface height under each light.
    """
    xy = table.xyz[:, :2]
    ground_z, lift = _get_surface(xy, table.road, terrain, decks)
    return dataclasses.replace(
        table, ground_z=ground_z, lift=lift,
        nearby_slope=terrain.get_slopes_around(xy, SLOPE_RADIUS_M), ground_slope=terrain.max_slope,
    )


def build_light_table(
    scene: t.Any, config: SceneConfig, terrain: Terrain, decks: BridgeDecks
) -> LightTable:
    """Build the table from a placed scene standing on a terrain.

    Args:
        scene: Placed scene (lights tagged by their factories, car_pairs set).
        config (SceneConfig): The config the scene was placed with.
        terrain (Terrain): Ground under the scene.
        decks (BridgeDecks): The scene's raised roads.

    Returns:
        LightTable: The table.
    """
    lights = config.lights
    rows_kind, rows_group, rows_xyz, rows_uh, rows_ub = [], [], [], [], []
    rows_color, rows_road, rows_dir, rows_aim = [], [], [], []
    groups: t.List[t.Tuple[str, int]] = []
    group_index: t.Dict[t.Tuple[str, int], int] = {}

    car_light_ids = {id(light) for pair in scene.car_pairs for light in pair.get_lights()}
    for light in scene.lights:
        if id(light) in car_light_ids or light.tag is None:
            continue
        kind = _KIND_BY_TAG[light.tag.kind]
        u_height = u_brightness = 0.5
        group = -1
        if kind == STREETLIGHT:
            key = (light.tag.group, light.tag.pool)
            if key not in group_index:
                group_index[key] = len(groups)
                groups.append(key)
            group = group_index[key]
            profile = getattr(lights.streetlights, key[0])[key[1]].profile
            u_height = _u(float(light.position[2]), profile.height_min, profile.height_max)
            u_brightness = _u(light.brightness, profile.brightness_min, profile.brightness_max)
        elif kind == PARKING:
            c = lights.commercial
            u_height = _u(float(light.position[2]), c.parking_height_min, c.parking_height_max)
            u_brightness = _u(light.brightness, c.parking_brightness_min, c.parking_brightness_max)
        elif kind == SIGN:
            c = lights.commercial
            u_brightness = _u(light.brightness, c.sign_brightness_min, c.sign_brightness_max)
        elif kind == STOREFRONT:
            c = lights.commercial
            u_brightness = _u(light.brightness, c.storefront_brightness_min, c.storefront_brightness_max)
        elif kind == WALL:
            c = lights.commercial
            u_brightness = _u(light.brightness, c.wall_light_brightness_min, c.wall_light_brightness_max)
        rows_kind.append(kind)
        rows_group.append(group)
        rows_xyz.append(light.position)
        rows_uh.append(u_height)
        rows_ub.append(u_brightness)
        rows_color.append(light.color)
        rows_road.append(light.tag.road)
        is_beam = isinstance(light.illumination, BeamIllumination)
        rows_dir.append((light.illumination.direction if is_beam else None) or (0.0, 0.0))
        rows_aim.append(light.illumination.offset if is_beam else (0.0, 0.0))

    cars = lights.cars
    others = len(rows_kind)
    rows_ut, rows_tail, rows_center = [], [], []
    for pair in scene.car_pairs:
        u_head = _u(pair.headlight_brightness, cars.headlight_brightness_min, cars.headlight_brightness_max)
        u_tail = _u(pair.taillight_brightness, cars.taillight_brightness_min, cars.taillight_brightness_max)
        car_lights = pair.get_lights()  # two points, then the headlight cone
        count = len(car_lights)
        rows_kind += [CAR_POINT] * (count - 1) + [CAR_CONE]
        rows_xyz += [light.position for light in car_lights]
        rows_group += [-1] * count
        rows_uh += [0.5] * count
        rows_ub += [u_head] * count
        rows_color += [pair.headlight_color] * count
        rows_road += [pair.road] * count
        rows_ut += [u_tail] * count
        rows_tail += [pair.taillight_color] * count
        rows_dir += [(math.cos(pair.travel_bearing), math.sin(pair.travel_bearing))] * count
        rows_aim += [(0.0, 0.0)] * count
        rows_center += [pair.center] * count

    def with_others(rows: list, columns: int) -> np.ndarray:
        """A car-only column over the whole table: 0 for the other lights."""
        cars_only = np.array(rows, dtype=np.float64).reshape(-1, columns)
        return np.concatenate([np.zeros((others, columns)), cars_only])

    xyz = np.array(rows_xyz, dtype=np.float64).reshape(-1, 3)
    road = np.array(rows_road, dtype=np.int64)
    ground_z, lift = _get_surface(xyz[:, :2], road, terrain, decks)
    return LightTable(
        kind=np.array(rows_kind, dtype=np.int8),
        group=np.array(rows_group, dtype=np.int32),
        groups=groups,
        xyz=xyz,
        u_height=np.array(rows_uh, dtype=np.float64),
        u_brightness=np.array(rows_ub, dtype=np.float64),
        color=np.array(rows_color, dtype=np.float64).reshape(-1, 3),
        u_taillight=with_others(rows_ut, 1)[:, 0],
        taillight_color=with_others(rows_tail, 3),
        direction=np.array(rows_dir, dtype=np.float64).reshape(-1, 2),
        aim=np.array(rows_aim, dtype=np.float64).reshape(-1, 2),
        center=with_others(rows_center, 2),
        road=road,
        ground_z=ground_z,
        lift=lift,
        nearby_slope=terrain.get_slopes_around(xyz[:, :2], SLOPE_RADIUS_M),
        ground_slope=terrain.max_slope,
    )


@dataclass
class _Attributes:
    """Per-light values derived from the config (internal)."""

    z: np.ndarray
    brightness: np.ndarray
    rgb: np.ndarray            # sRGB 0-255
    size: np.ndarray
    glow_radius: np.ndarray
    intensity: np.ndarray
    model: np.ndarray          # 0 none, else POOL_* code
    a: np.ndarray              # (N, 4) model params (see PoolLight in WGSL)
    b: np.ndarray              # (N, 4)
    emits_core: np.ndarray


def _lerp(lo: float, hi: float, u: np.ndarray) -> np.ndarray:
    return lo + (hi - lo) * u


def _attributes(table: LightTable, config: SceneConfig, camera: Camera) -> _Attributes:
    """Derive every light's renderable values from the current config.

    The camera decides whether each car shows head- or taillights.
    """
    n = len(table)
    lights = config.lights
    c, cars = lights.commercial, lights.cars
    z = table.xyz[:, 2].copy()
    brightness = np.zeros(n)
    rgb = table.color.copy()
    size = np.zeros(n)
    glow = np.zeros(n)
    intensity = np.zeros(n)
    model = np.zeros(n)
    a = np.zeros((n, 4))
    b = np.zeros((n, 4))
    emits = np.ones(n, dtype=bool)

    def beam(mask, height, beam_deg, bulb, falloff):
        model[mask] = POOL_PHYSICAL
        a[mask, 0] = height * math.tan(math.radians(beam_deg / 2.0))
        a[mask, 1] = bulb
        a[mask, 2] = falloff
        a[mask, 3] = height

    def cone(mask, radius, inner, falloff):
        model[mask] = POOL_CONE
        a[mask, 0] = radius
        a[mask, 1] = inner
        a[mask, 2] = falloff

    for gi, (key, pool) in enumerate(table.groups):
        mask = table.group_rows[gi]
        profile = getattr(lights.streetlights, key)[pool].profile
        if profile is None:
            emits[mask] = False
            continue
        z[mask] = _lerp(profile.height_min, profile.height_max, table.u_height[mask])
        brightness[mask] = _lerp(profile.brightness_min, profile.brightness_max, table.u_brightness[mask])
        rgb[mask] = kelvin_to_rgb(
            profile.color_temp_k + lights.streetlights.color_temp_shift_k, profile.saturation
        )
        size[mask] = STREETLIGHT_CORE_SIZE_M
        glow[mask] = profile.glow_radius
        at_intersection = ~table.direction[mask].any(axis=1)
        intensity[mask] = profile.illumination_intensity * np.where(
            at_intersection, profile.intersection_boost, 1.0)
        beam(mask, z[mask], profile.beam_angle_deg, profile.bulb_fraction, profile.reflector_falloff)
        b[mask, 0:2] = table.direction[mask] * profile.road_stretch

    m = table.rows[PARKING]
    z[m] = _lerp(c.parking_height_min, c.parking_height_max, table.u_height[m])
    brightness[m] = _lerp(c.parking_brightness_min, c.parking_brightness_max, table.u_brightness[m])
    size[m], glow[m], intensity[m] = PARKING_CORE_SIZE_M, c.parking_glow_radius, c.parking_illumination_intensity
    beam(m, z[m], c.parking_beam_angle_deg, c.parking_bulb_fraction, c.parking_reflector_falloff)

    m = table.rows[SIGN]
    brightness[m] = _lerp(c.sign_brightness_min, c.sign_brightness_max, table.u_brightness[m])
    size[m], glow[m], intensity[m] = SIGN_CORE_SIZE_M, c.sign_glow_radius, c.sign_illumination_intensity
    cone(m, c.sign_illumination_radius, c.sign_illumination_inner_fraction, c.sign_illumination_falloff)

    m = table.rows[STOREFRONT]
    brightness[m] = _lerp(c.storefront_brightness_min, c.storefront_brightness_max, table.u_brightness[m])
    size[m], glow[m], intensity[m] = STOREFRONT_CORE_SIZE_M, c.storefront_glow_radius, c.storefront_illumination_intensity
    cone(m, c.storefront_illumination_radius, c.storefront_illumination_inner_fraction,
         c.storefront_illumination_falloff)

    # Height stays as placed: it is capped by the building the light hangs on.
    m = table.rows[WALL]
    brightness[m] = _lerp(c.wall_light_brightness_min, c.wall_light_brightness_max, table.u_brightness[m])
    size[m], glow[m], intensity[m] = WALL_CORE_SIZE_M, c.wall_light_glow_radius, c.wall_light_illumination_intensity
    cone(m, c.wall_light_illumination_radius, c.wall_light_illumination_inner_fraction,
         c.wall_light_illumination_falloff)

    points = table.rows[CAR_POINT]
    shows_headlights, share = get_facing(
        table.direction[points], table.center[points], camera.position[:2])
    head, tail = points[shows_headlights], points[~shows_headlights]
    brightness[head] = share[shows_headlights] * _lerp(
        cars.headlight_brightness_min, cars.headlight_brightness_max, table.u_brightness[head])
    size[head], glow[head], intensity[head] = CAR_LIGHT_SIZE_M, cars.headlight_glow_radius, cars.headlight_illumination_intensity

    brightness[tail] = share[~shows_headlights] * _lerp(
        cars.taillight_brightness_min, cars.taillight_brightness_max, table.u_taillight[tail])
    rgb[tail] = table.taillight_color[tail]
    size[tail], glow[tail], intensity[tail] = CAR_LIGHT_SIZE_M, cars.taillight_glow_radius, cars.taillight_illumination_intensity
    cone(tail, cars.taillight_illumination_radius, cars.taillight_illumination_inner_fraction,
         cars.taillight_illumination_falloff)

    m = table.rows[CAR_CONE]
    brightness[m] = _lerp(cars.headlight_brightness_min, cars.headlight_brightness_max, table.u_brightness[m])
    intensity[m] = cars.headlight_illumination_intensity
    emits[m] = False
    model[m] = POOL_DIRECTIONAL
    a[m, 0:2] = table.direction[m]
    a[m, 2] = cars.headlight_beam_length
    a[m, 3] = math.radians(cars.headlight_beam_angle_deg / 2.0)
    b[m, 0] = cars.headlight_illumination_falloff
    b[m, 1] = cars.headlight_illumination_inner_fraction

    return _Attributes(z, brightness, rgb, size, glow, intensity, model, a, b, emits)


def _linear(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0-255 -> linear, vectorized (same math as srgb255_to_linear)."""
    return srgb_to_linear((rgb / 255.0).astype(np.float32))


def _get_tail_integral(reach: np.ndarray, exponent: float) -> np.ndarray:
    """The glow tail's radial integral: v / (1 + v^exponent) from 0 to each reach.

    Args:
        reach (np.ndarray): Upper limits, in knee radii.
        exponent (float): The tail's wing exponent.

    Returns:
        np.ndarray: The integral for each reach, same shape.
    """
    step = float(reach.max()) / _TAIL_TABLE_STEPS
    grid = np.arange(_TAIL_TABLE_STEPS + 1) * step
    values = grid / (1.0 + grid ** exponent)
    table = np.concatenate([[0.0], np.cumsum((values[1:] + values[:-1]) / 2.0 * step)])
    # The grid is even, so each reach indexes it directly; np.interp searches
    # the grid per point, which was most of the match's time over a city's glows.
    position = reach / step
    below = np.minimum(position.astype(np.int64), _TAIL_TABLE_STEPS - 1)
    return table[below] + (position - below) * (table[below + 1] - table[below])


def get_glow_light(glow_px: np.ndarray, atmos: AtmosphereConfig) -> np.ndarray:
    """Light each glow adds to a frame per unit of its peak, in px^2.

    This is fs_sprite's glow (its sigma and knee floors, its square cutoff)
    summed over the pixels it covers. The cutoff's half-frame cap is left out:
    it only binds for a light a few meters from the camera.

    Args:
        glow_px (np.ndarray): (G,) glow radii in pixels, all above 0.
        atmos (AtmosphereConfig): Glow shape settings.

    Returns:
        np.ndarray: (G,) light per unit of glow peak.
    """
    sigma = np.maximum(glow_px / 2.0 * atmos.glow_falloff_steepness, 0.5)[:, None]
    knee = np.maximum(glow_px * 0.5, 1.0)[:, None]
    margin = (np.floor(glow_px * atmos.glow_cutoff_mult) + 2.0)[:, None]
    # Distance from the center to the square's edge along each wedge direction.
    edge = margin / np.cos(_WEDGE_ANGLES)[None, :]
    gaussian = sigma ** 2 * (1.0 - np.exp(-(edge ** 2) / (2.0 * sigma ** 2)))
    tail = knee ** 2 * _get_tail_integral(edge / knee, atmos.glow_wing_exponent)
    strength = atmos.glow_tail_strength
    radial = (1.0 - strength) * gaussian + strength * tail
    return 8.0 * (radial * _WEDGE_WEIGHTS).sum(axis=1)


def _match_reference_frame(
    sprites: np.ndarray, scale: float, atmos: AtmosphereConfig
) -> np.ndarray:
    """Sprites sized for a reference frame, for a frame ``scale`` times as wide.

    Every core and glow keeps the share of the frame's light it has in the
    reference frame, so the two frames have the same light level. Sizes scale
    with the frame down to what fs_sprite draws (a 1 px core, the glow's sigma
    and knee floors); brightness makes up the rest.

    Args:
        sprites (np.ndarray): (S, SPRITE_FLOATS) sprites sized for the
            reference frame.
        scale (float): This frame's width over the reference frame's.
        atmos (AtmosphereConfig): Glow shape settings.

    Returns:
        np.ndarray: (S, SPRITE_FLOATS) sprites for this frame.
    """
    out = sprites.copy()
    core_px = sprites[:, 7].astype(np.float64)
    out[:, 7] = np.maximum(1.0, core_px * scale)
    drawn_core_px = out[:, 7].astype(np.float64)
    core_share = (core_px ** 2 + _CORE_EDGE_PX2) / (drawn_core_px ** 2 + _CORE_EDGE_PX2)
    out[:, 8] = sprites[:, 8] * scale ** 2 * core_share

    glowing = np.flatnonzero(sprites[:, 9] > 0.0)
    if len(glowing) == 0:
        return out
    glow_px = sprites[glowing, 9].astype(np.float64)
    out[glowing, 9] = glow_px * scale
    drawn_glow_px = out[glowing, 9].astype(np.float64)
    glow_share = get_glow_light(glow_px, atmos) / get_glow_light(drawn_glow_px, atmos)
    out[glowing, 10] = sprites[glowing, 10] * scale ** 2 * glow_share
    return out


def evaluate(
    table: LightTable,
    config: SceneConfig,
    camera: Camera,
    width: int,
    reference_width: t.Optional[int] = None,
    haze_per_m: float = 0.0,
) -> t.Tuple[np.ndarray, np.ndarray]:
    """Pool decal records and sprite instances for the current config.

    Sprite sizes have pixel floors (a 1 px core, no glow under
    MIN_GLOW_RADIUS_PX), so the light they add to a frame depends on its
    width. ``reference_width`` takes that out: sprites are sized as a frame
    that wide draws them, then redrawn for this frame with the same light.

    Args:
        table (LightTable): Placed lights.
        config (SceneConfig): Current config.
        camera (Camera): Render camera.
        width (int): Output width in pixels (focal length for sprites).
        reference_width (int, optional): Width of the frame whose light level
            the sprites match; None sizes them for ``width`` alone.
        haze_per_m (float): Extinction of rain and snow, which dims sprites on
            top of the air. The composite dims pools by it, with the ground.

    Returns:
        tuple[np.ndarray, np.ndarray]: ((K, CITY_POOL_FLOATS) pools,
        (S, SPRITE_FLOATS) sprites), float32. With water, a sprite's fourth value is
        its water_z.
    """
    if len(table.runs) == 1:
        return _evaluate_run(table, config, camera, width, reference_width, haze_per_m)
    done = _RUNS.map(
        lambda run: _evaluate_run(run, config, camera, width, reference_width, haze_per_m),
        table.runs)
    pools, sprites = zip(*done)
    return np.concatenate(pools), np.concatenate(sprites)


def get_light_output(
    table: LightTable, config: SceneConfig, camera: Camera
) -> t.Tuple[np.ndarray, np.ndarray]:
    """Where every lamp that lights the ground stands, and how much light it gives.

    Args:
        table (LightTable): Placed lights.
        config (SceneConfig): Current config.
        camera (Camera): Decides whether a car shows head- or taillights.

    Returns:
        tuple[np.ndarray, np.ndarray]: (N, 2) places and (N, 3) linear light, without
        any loss on the way to the camera.
    """
    attrs = _attributes(table, config, camera)
    shining = attrs.model != 0
    strength = (attrs.brightness * attrs.intensity)[shining]
    return table.xyz[shining, :2], _linear(attrs.rgb[shining]) * strength[:, None]


def _evaluate_run(
    table: LightTable, config: SceneConfig, camera: Camera, width: int,
    reference_width: t.Optional[int], haze_per_m: float,
) -> t.Tuple[np.ndarray, np.ndarray]:
    """evaluate() for one run of lights."""
    attrs = _attributes(table, config, camera)
    atmos = config.atmosphere
    pos = np.c_[table.xyz[:, :2], table.ground_z + attrs.z]
    distance = np.linalg.norm(pos - camera.position[None, :], axis=1)
    effective = attrs.brightness * np.exp(-distance / atmos.falloff_distance)
    linear = _linear(attrs.rgb)

    pools = _pack_pools(table, attrs, pos, linear, effective, atmos)

    effective = effective * np.exp(-distance * haze_per_m)
    visible = attrs.emits_core & (effective >= atmos.min_brightness_threshold)
    sized_for = width if reference_width is None else reference_width
    focal = compute_focal_length(camera, sized_for)
    d = distance[visible]
    glow_m = attrs.glow_radius[visible]
    if atmos.glow_expansion_enabled:
        glow_m = glow_m * (1.0 + d / atmos.scatter_distance)
    glow_px = glow_m / d * focal
    glow_px = np.where(glow_px < MIN_GLOW_RADIUS_PX, 0.0, glow_px)
    eff = effective[visible]
    core_px = np.maximum(1.0, attrs.size[visible] / d * focal * eff)
    sprites = np.zeros((int(visible.sum()), SPRITE_FLOATS), dtype=np.float32)
    sprites[:, 0:3] = pos[visible]
    if table.water_z is not None:
        sprites[:, 3] = table.water_z[visible]
    sprites[:, 4:7] = linear[visible]
    sprites[:, 7] = core_px
    sprites[:, 8] = eff
    sprites[:, 9] = glow_px
    sprites[:, 10] = (atmos.glow_max_alpha / 255.0) * eff
    if reference_width is not None:
        sprites = _match_reference_frame(sprites, width / reference_width, atmos)
    return pools, sprites


def _pack_pools(  # noqa: PLR0913 - one step of a run's evaluation, split off
    table: LightTable, attrs: _Attributes, pos: np.ndarray, linear: np.ndarray,
    effective: np.ndarray, atmos: AtmosphereConfig,
) -> np.ndarray:
    """(K, CITY_POOL_FLOATS) pool records of the lights that have one.

    Args:
        table (LightTable): Placed lights.
        attrs (_Attributes): Their values from the config.
        pos (np.ndarray): (N, 3) places above sea level.
        linear (np.ndarray): (N, 3) linear colors.
        effective (np.ndarray): (N,) brightness each pool is drawn with.
        atmos (AtmosphereConfig): Pool brightness.
    """
    has_pool = attrs.model != 0
    peak = (atmos.illumination_brightness / 255.0) * attrs.intensity * effective
    physical = attrs.model == POOL_PHYSICAL
    peak[physical] *= (REFERENCE_POLE_HEIGHT_M / attrs.z[physical]) ** 2
    pools = np.zeros((int(has_pool.sum()), CITY_POOL_FLOATS), dtype=np.float32)
    pools[:, 0:3] = pos[has_pool]
    pools[:, 0:2] += table.aim[has_pool]
    pools[:, 3] = attrs.model[has_pool]
    pools[:, 4:7] = linear[has_pool]
    pools[:, 7] = peak[has_pool]
    pools[:, 8:12] = attrs.a[has_pool]
    pools[:, 12:14] = attrs.b[has_pool, 0:2]
    # Decal box: surface height at the light, and how far it reaches up and down.
    reach = np.where(attrs.model == POOL_DIRECTIONAL, attrs.a[:, 2], attrs.a[:, 0])
    reach[physical] *= np.maximum(1.0, np.hypot(attrs.b[physical, 0], attrs.b[physical, 1]))
    reach = (reach + np.hypot(table.aim[:, 0], table.aim[:, 1]))[has_pool]
    pools[:, 14] = table.ground_z[has_pool]
    slope = np.where(reach <= SLOPE_RADIUS_M, table.nearby_slope[has_pool], table.ground_slope)
    pools[:, 15] = DECAL_GROUND_MARGIN_M + reach * slope
    raised = get_raised_share(table.lift[has_pool])
    on_deck = raised > 0.0
    pools[on_deck, 15] = np.maximum(
        pools[on_deck, 15], DECAL_DECK_MARGIN_M + reach[on_deck] * DECAL_DECK_SLOPE)
    pools[:, 16] = raised
    return pools


def build_fixed_lights(
    table: LightTable, config: SceneConfig, camera: Camera
) -> t.Tuple[np.ndarray, np.ndarray]:
    """What ``evaluate`` works out about lights before it needs to know the camera.

    Args:
        table (LightTable): Placed lights without cars, whose lights turn with the camera.
        config (SceneConfig): Current config.
        camera (Camera): Any camera.

    Returns:
        tuple[np.ndarray, np.ndarray]: (K, CITY_POOL_FLOATS) pools as bright as from
        nearby, and (S, SPRITE_FLOATS) lamps (Lamp in city_fixed_lights.wgsl), float32.
    """
    pools, lamps = zip(*_RUNS.map(
        lambda run: _build_fixed_run(run, config, camera), table.runs))
    return np.concatenate(pools), np.concatenate(lamps)


def _build_fixed_run(
    table: LightTable, config: SceneConfig, camera: Camera
) -> t.Tuple[np.ndarray, np.ndarray]:
    """build_fixed_lights() for one run of lights."""
    attrs = _attributes(table, config, camera)
    pos = np.c_[table.xyz[:, :2], table.ground_z + attrs.z]
    linear = _linear(attrs.rgb)
    pools = _pack_pools(table, attrs, pos, linear, attrs.brightness, config.atmosphere)

    shining = attrs.emits_core
    lamps = np.zeros((int(shining.sum()), SPRITE_FLOATS), dtype=np.float32)
    lamps[:, 0:3] = pos[shining]
    lamps[:, 4:7] = linear[shining]
    lamps[:, 7] = attrs.brightness[shining]
    lamps[:, 8] = attrs.size[shining]
    lamps[:, 9] = attrs.glow_radius[shining]
    if table.water_z is not None:
        lamps[:, 3] = np.nan_to_num(table.water_z[shining])
        lamps[:, 10] = ~np.isnan(table.water_z[shining])
    return pools, lamps
