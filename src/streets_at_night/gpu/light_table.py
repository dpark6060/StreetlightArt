"""Every placed light as flat arrays, re-evaluated from the config in numpy.

Placement (where lights are, which pool each streetlight drew, which palette
color each sign got) is slow and stays in the placers. Everything else about
a light (height, brightness, color temperature, glow, beam shape, pool
strength) is a pure function of the config plus the random draw it was placed
with. The table stores those draws, so an edit to any of those values is a
vectorized re-evaluation over all lights instead of a 3 s re-placement.

Placed heights are above the ground; the table also holds the terrain height
under each light (``ground_z``), added when positions are evaluated.

``evaluate`` produces exactly what ``gpu_scene.pack_pool_lights`` and
``pack_sprites`` produce from the LightSource objects on flat ground (tests
hold the two paths equal), in the same record layouts, plus each pool's decal
box height in the free ``b.zw`` slots.
"""

import dataclasses
import math
import typing as t
from dataclasses import dataclass

import numpy as np

from ..camera.camera import Camera
from ..config.schema import SceneConfig
from ..models.car import CAR_LIGHT_SIZE_M
from ..models.commercial import (
    PARKING_CORE_SIZE_M,
    SIGN_CORE_SIZE_M,
    STOREFRONT_CORE_SIZE_M,
)
from ..models.streetlight import STREETLIGHT_CORE_SIZE_M
from ..models.terrain import Terrain
from ..rendering.color_space import srgb_to_linear
from ..rendering.illumination_pass import REFERENCE_POLE_HEIGHT_M
from ..rendering.light_pass import MIN_GLOW_RADIUS_PX
from ..rendering.render_utils import compute_focal_length
from ..utils.colors import kelvin_to_rgb
from .gpu_scene import (
    POOL_CONE,
    POOL_DIRECTIONAL,
    POOL_LIGHT_FLOATS,
    POOL_PHYSICAL,
    SPRITE_FLOATS,
)

# Light kinds.
STREETLIGHT, PARKING, SIGN, STOREFRONT, CAR_POINT, CAR_CONE = range(6)

# A pool's decal box reaches this far above and below the ground at its light
# on flat ground, plus its reach times the terrain's steepest slope.
DECAL_GROUND_MARGIN_M: float = 1.0

_KIND_BY_TAG = {"streetlight": STREETLIGHT, "parking": PARKING, "sign": SIGN,
                "storefront": STOREFRONT}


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
        u_brightness: (N,) the uniform draw behind the brightness.
        color: (N, 3) fixed sRGB color for palette-picked kinds (0-255).
        headlight: (N,) True when a car point shows headlights to the camera.
        direction: (N, 2) car travel direction (cones).
        ground_z: (N,) terrain height under each light.
        ground_slope: The terrain's steepest slope (rise over run).
    """

    kind: np.ndarray
    group: np.ndarray
    groups: t.List[t.Tuple[str, int]]
    xyz: np.ndarray
    u_height: np.ndarray
    u_brightness: np.ndarray
    color: np.ndarray
    headlight: np.ndarray
    direction: np.ndarray
    ground_z: np.ndarray
    ground_slope: float

    def __len__(self) -> int:
        return len(self.kind)

    def __post_init__(self) -> None:
        """Precompute row indices per kind and per streetlight group.

        Index arrays instead of boolean masks keep each evaluation pass
        proportional to the lights it touches, not to the whole table.
        """
        self.rows = {kind: np.flatnonzero(self.kind == kind) for kind in range(6)}
        self.head_rows = np.flatnonzero((self.kind == CAR_POINT) & self.headlight)
        self.tail_rows = np.flatnonzero((self.kind == CAR_POINT) & ~self.headlight)
        street = self.rows[STREETLIGHT]
        self.group_rows = [street[self.group[street] == g] for g in range(len(self.groups))]


def _u(value: float, lo: float, hi: float) -> float:
    """Recover the uniform draw behind rng.uniform(lo, hi) == value.

    A degenerate range carries no draw; 0.5 places the value mid-range if the
    range is later widened.
    """
    if hi - lo <= 1e-12:
        return 0.5
    return min(max((value - lo) / (hi - lo), 0.0), 1.0)


def set_light_ground(table: LightTable, terrain: Terrain) -> LightTable:
    """The same lights standing on a different terrain.

    Args:
        table (LightTable): Placed lights.
        terrain (Terrain): Ground to stand them on.

    Returns:
        LightTable: A copy with the ground height under each light.
    """
    return dataclasses.replace(
        table, ground_z=terrain.get_heights(table.xyz[:, :2]), ground_slope=terrain.max_slope,
    )


def build_light_table(
    scene: t.Any, config: SceneConfig, camera: Camera, terrain: Terrain
) -> LightTable:
    """Build the table from a placed scene standing on a terrain.

    Car head/tail facing is resolved for the given camera, exactly like the
    render-time resolve_facing.

    Args:
        scene: Placed scene (lights tagged by their factories, car_pairs set).
        config (SceneConfig): The config the scene was placed with.
        camera (Camera): Render camera (car facing).
        terrain (Terrain): Ground under the scene.

    Returns:
        LightTable: The table.
    """
    lights = config.lights
    rows_kind, rows_group, rows_xyz, rows_uh, rows_ub = [], [], [], [], []
    rows_color, rows_head, rows_dir = [], [], []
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
        rows_kind.append(kind)
        rows_group.append(group)
        rows_xyz.append(light.position)
        rows_uh.append(u_height)
        rows_ub.append(u_brightness)
        rows_color.append(light.color)
        rows_head.append(False)
        rows_dir.append((0.0, 0.0))

    cars = lights.cars
    forward = camera.get_forward()
    for pair in scene.car_pairs:
        direction = (math.cos(pair.travel_bearing), math.sin(pair.travel_bearing))
        head = (direction[0] * forward[0] + direction[1] * forward[1]) < 0.0
        u_head = _u(pair.headlight_brightness, cars.headlight_brightness_min, cars.headlight_brightness_max)
        u_tail = _u(pair.taillight_brightness, cars.taillight_brightness_min, cars.taillight_brightness_max)
        *points, cone = pair.get_lights()
        for point in points:
            rows_kind.append(CAR_POINT)
            rows_group.append(-1)
            rows_xyz.append(point.position)
            rows_uh.append(0.5)
            rows_ub.append(u_head if head else u_tail)
            rows_color.append(pair.headlight_color if head else pair.taillight_color)
            rows_head.append(head)
            rows_dir.append(direction)
        rows_kind.append(CAR_CONE)
        rows_group.append(-1)
        rows_xyz.append(cone.position)
        rows_uh.append(0.5)
        rows_ub.append(u_head)
        rows_color.append(pair.headlight_color)
        rows_head.append(True)
        rows_dir.append(direction)

    xyz = np.array(rows_xyz, dtype=np.float64).reshape(-1, 3)
    return LightTable(
        kind=np.array(rows_kind, dtype=np.int8),
        group=np.array(rows_group, dtype=np.int32),
        groups=groups,
        xyz=xyz,
        u_height=np.array(rows_uh, dtype=np.float64),
        u_brightness=np.array(rows_ub, dtype=np.float64),
        color=np.array(rows_color, dtype=np.float64).reshape(-1, 3),
        headlight=np.array(rows_head, dtype=bool),
        direction=np.array(rows_dir, dtype=np.float64).reshape(-1, 2),
        ground_z=terrain.get_heights(xyz[:, :2]),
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


def _attributes(table: LightTable, config: SceneConfig) -> _Attributes:
    """Derive every light's renderable values from the current config."""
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
        intensity[mask] = profile.illumination_intensity
        beam(mask, z[mask], profile.beam_angle_deg, profile.bulb_fraction, profile.reflector_falloff)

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

    head = table.head_rows
    brightness[head] = _lerp(cars.headlight_brightness_min, cars.headlight_brightness_max, table.u_brightness[head])
    size[head], glow[head], intensity[head] = CAR_LIGHT_SIZE_M, cars.headlight_glow_radius, cars.headlight_illumination_intensity

    tail = table.tail_rows
    brightness[tail] = _lerp(cars.taillight_brightness_min, cars.taillight_brightness_max, table.u_brightness[tail])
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


def evaluate(
    table: LightTable, config: SceneConfig, camera: Camera, width: int
) -> t.Tuple[np.ndarray, np.ndarray]:
    """Pool decal records and sprite instances for the current config.

    Args:
        table (LightTable): Placed lights.
        config (SceneConfig): Current config.
        camera (Camera): Render camera.
        width (int): Output width in pixels (focal length for sprites).

    Returns:
        tuple[np.ndarray, np.ndarray]: ((K, POOL_LIGHT_FLOATS) pools,
        (S, SPRITE_FLOATS) sprites), float32.
    """
    attrs = _attributes(table, config)
    atmos = config.atmosphere
    pos = np.c_[table.xyz[:, :2], table.ground_z + attrs.z]
    distance = np.linalg.norm(pos - camera.position[None, :], axis=1)
    effective = attrs.brightness * np.exp(-distance / atmos.falloff_distance)
    linear = _linear(attrs.rgb)

    has_pool = attrs.model != 0
    peak = (atmos.illumination_brightness / 255.0) * attrs.intensity * effective
    physical = attrs.model == POOL_PHYSICAL
    peak[physical] *= (REFERENCE_POLE_HEIGHT_M / attrs.z[physical]) ** 2
    pools = np.zeros((int(has_pool.sum()), POOL_LIGHT_FLOATS), dtype=np.float32)
    pools[:, 0:3] = pos[has_pool]
    pools[:, 3] = attrs.model[has_pool]
    pools[:, 4:7] = linear[has_pool]
    pools[:, 7] = peak[has_pool]
    pools[:, 8:12] = attrs.a[has_pool]
    pools[:, 12:14] = attrs.b[has_pool, 0:2]
    # Decal box: ground height at the light, and how far it reaches up and down.
    reach = np.where(attrs.model == POOL_DIRECTIONAL, attrs.a[:, 2], attrs.a[:, 0])
    pools[:, 14] = table.ground_z[has_pool]
    pools[:, 15] = DECAL_GROUND_MARGIN_M + reach[has_pool] * table.ground_slope

    visible = attrs.emits_core & (effective >= atmos.min_brightness_threshold)
    focal = compute_focal_length(camera, width)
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
    sprites[:, 4:7] = linear[visible]
    sprites[:, 7] = core_px
    sprites[:, 8] = eff
    sprites[:, 9] = glow_px
    sprites[:, 10] = (atmos.glow_max_alpha / 255.0) * eff
    return pools, sprites
