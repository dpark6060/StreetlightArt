"""Traffic -> GPU buffers for the moving cars (shaders/city_cars.wgsl).

Points, lanes and cars are uploaded once; per frame only the CarFrame uniform
block and one distance per lane change.
"""

import math
import struct
import typing as t
from dataclasses import dataclass

import numpy as np

from ..camera.camera import Camera
from ..config.schema import AtmosphereConfig, SceneConfig
from ..models.car import CAR_LIGHT_SIZE_M
from ..models.terrain import Terrain
from ..rendering.color_space import srgb_to_linear
from ..rendering.light_pass import MIN_GLOW_RADIUS_PX
from ..rendering.phase_screen import HAZE_REFERENCE_WIDTH_PX
from ..rendering.render_utils import compute_focal_length
from ..scene.car_roads import CarRoads
from ..scene.traffic import LANE_OFFSET_M, Traffic, get_end_fade_length, get_lane_shifts
from .city_frame import get_reversed_view_projection
from .light_table import get_glow_light

CAR_FRAME_FLOATS: int = 16 + 5 * 4 + 9 * 4
CAR_FRAME_BYTES: int = CAR_FRAME_FLOATS * 4

# Match GLOW_MATCH_LO and GLOW_MATCH_STEPS in city_light_records.wgsl; up to 2^14 px.
_GLOW_MATCH_LO: float = -2.0
_GLOW_MATCH_STEPS: int = 32
_GLOW_MATCH_HI: float = 14.0

# The noise that shifts lights has unit strength; it practically never exceeds this.
_SHIMMER_SIGMAS: float = 5.0


@dataclass(frozen=True)
class CarBuffers:
    """A scene's cars, packed for upload, and what moves them.

    Attributes:
        points: (P, 8) float32 road points (Point in WGSL).
        lanes: (L, 8) float32 lanes (Lane in WGSL).
        cars: (N, 12) float32 cars (Car in WGSL).
        lane_class: (L,) index in TRAFFIC_CLASSES.
        lane_velocity: (L,) pace times direction.
        lane_length: (L,) road length in meters.
    """

    points: np.ndarray
    lanes: np.ndarray
    cars: np.ndarray
    lane_class: np.ndarray
    lane_velocity: np.ndarray
    lane_length: np.ndarray

    def get_shifts(self, travel: np.ndarray) -> np.ndarray:
        """(L,) float32 meters each lane has driven within its lap.

        Wrapped here in float64: float32 would lose the motion after hours.

        Args:
            travel (np.ndarray): (C,) meters each traffic class has driven.
        """
        return get_lane_shifts(
            self.lane_class, self.lane_velocity, self.lane_length, travel).astype(np.float32)


def pack_traffic(traffic: Traffic, roads: CarRoads, placement: SceneConfig) -> CarBuffers:
    """Pack a scene's cars.

    Args:
        traffic (Traffic): The cars.
        roads (CarRoads): Their roads, with bridge decks added.
        placement (SceneConfig): The config the cars were placed with (their
            brightness draws are recovered against it).

    Returns:
        CarBuffers: Arrays to upload.
    """
    points = np.zeros((len(roads.distance), 8), dtype=np.float32)
    points[:, :2], points[:, 2], points[:, 3] = roads.xy, roads.distance, roads.z
    points[:, 4], points[:, 5] = roads.lift, roads.tilt

    road = traffic.lane_road
    length = roads.lengths[road]
    lanes = np.zeros((len(road), 8), dtype=np.float32)
    lanes[:, 0], lanes[:, 1] = roads.starts[road], roads.starts[road + 1] - 1
    lanes[:, 2], lanes[:, 3] = length, get_end_fade_length(length, roads.is_closed[road])
    lanes[:, 4], lanes[:, 5] = traffic.lane_direction, LANE_OFFSET_M * traffic.lane_side

    lamps = placement.lights.cars
    cars = np.zeros((len(traffic), 12), dtype=np.float32)
    cars[:, 0], cars[:, 1], cars[:, 2] = traffic.car_lane, traffic.car_start, traffic.separation
    cars[:, 4:7] = _to_linear(traffic.headlight_color)
    cars[:, 7] = _get_draws(traffic.headlight_brightness, lamps.headlight_brightness_min,
                            lamps.headlight_brightness_max)
    cars[:, 8:11] = _to_linear(traffic.taillight_color)
    cars[:, 11] = _get_draws(traffic.taillight_brightness, lamps.taillight_brightness_min,
                             lamps.taillight_brightness_max)
    return CarBuffers(
        points, lanes, cars, traffic.lane_class, traffic.lane_pace * traffic.lane_direction, length)


def _to_linear(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0-255 to linear."""
    return srgb_to_linear((rgb / 255.0).astype(np.float32))


def _get_draws(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """The uniform draws behind values picked between lo and hi (0.5 for no range)."""
    if hi - lo <= 1e-12:
        return np.full(len(values), 0.5)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def pack_car_frame(
    config: SceneConfig, camera: Camera, size: t.Tuple[int, int],
    reference_width: t.Optional[int], terrain: Terrain, ground_slope: float,
) -> bytes:
    """Pack the CarFrame uniform block.

    Args:
        config (SceneConfig): Working config.
        camera (Camera): Render camera.
        size (tuple[int, int]): (width, height) of the output in pixels.
        reference_width (int, optional): Width of the frame whose light level
            the cars match (as in light_table.evaluate); None for this one's own.
        terrain (Terrain): Ground under the scene.
        ground_slope (float): The terrain's steepest slope.

    Returns:
        bytes: CAR_FRAME_BYTES of little-endian float32.
    """
    width, height = size
    cars, atmos = config.lights.cars, config.atmosphere
    sized_for = width if reference_width is None else reference_width
    view_proj = get_reversed_view_projection(camera)
    pool = atmos.illumination_brightness / 255.0
    values = [
        *view_proj.T.reshape(-1),
        *get_frustum_planes(view_proj).reshape(-1),
        *camera.position, compute_focal_length(camera, sized_for),
        float(width), float(height), width / sized_for, get_longest_shimmer(config, width),
        atmos.falloff_distance,
        1.0 / atmos.scatter_distance if atmos.glow_expansion_enabled else 0.0,
        atmos.min_brightness_threshold, atmos.glow_max_alpha / 255.0,
        cars.headlight_brightness_min, cars.headlight_brightness_max,
        cars.headlight_glow_radius, pool * cars.headlight_illumination_intensity,
        cars.taillight_brightness_min, cars.taillight_brightness_max,
        cars.taillight_glow_radius, pool * cars.taillight_illumination_intensity,
        cars.headlight_beam_length, math.radians(cars.headlight_beam_angle_deg / 2.0),
        cars.headlight_illumination_falloff, cars.headlight_illumination_inner_fraction,
        cars.taillight_illumination_radius, cars.taillight_illumination_inner_fraction,
        cars.taillight_illumination_falloff, 0.0,
        *terrain.origin, terrain.spacing, ground_slope,
        CAR_LIGHT_SIZE_M, MIN_GLOW_RADIUS_PX, atmos.glow_cutoff_mult,
        0.0 if reference_width is None else 1.0,
    ]
    assert len(values) == CAR_FRAME_FLOATS, len(values)
    return struct.pack(f"<{CAR_FRAME_FLOATS}f", *values)


def get_frustum_planes(view_proj: np.ndarray) -> np.ndarray:
    """(5, 4) left, right, bottom, top and near planes, normals of length 1 pointing in.

    Args:
        view_proj (np.ndarray): (4, 4) matrix with reversed depth.
    """
    x, y, z, w = view_proj
    planes = np.stack([w + x, w - x, w + y, w - y, w - z])
    return planes / np.linalg.norm(planes[:, :3], axis=1, keepdims=True)


def get_longest_shimmer(config: SceneConfig, width: int) -> float:
    """How far the shimmer can move a light, in output pixels (0 without one)."""
    haze = config.heat_haze
    if haze is None:
        return 0.0
    strength = sum(abs(layer.weight) for layer in haze.layers)
    return _SHIMMER_SIGMAS * strength * haze.amplitude_px * width / HAZE_REFERENCE_WIDTH_PX


def build_glow_match(
    atmos: AtmosphereConfig, width: int, reference_width: t.Optional[int]
) -> np.ndarray:
    """Brightness change that keeps a glow's light when it is redrawn at another size.

    The glow half of light_table._match_reference_frame, tabulated by glow
    radius in the reference frame (evenly in its log2).

    Args:
        atmos (AtmosphereConfig): Glow shape settings.
        width (int): Output width in pixels.
        reference_width (int, optional): Width of the frame to match, or None.

    Returns:
        np.ndarray: float32 factors; ones when there is nothing to match.
    """
    if reference_width is None:
        return np.ones(2, dtype=np.float32)
    steps = np.arange(int((_GLOW_MATCH_HI - _GLOW_MATCH_LO) * _GLOW_MATCH_STEPS) + 1)
    glow_px = 2.0 ** (_GLOW_MATCH_LO + steps / _GLOW_MATCH_STEPS)
    share = get_glow_light(glow_px, atmos) / get_glow_light(glow_px * width / reference_width, atmos)
    return share.astype(np.float32)
