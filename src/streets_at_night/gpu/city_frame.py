"""Per-frame inputs for the city renderer: the uniform block and the stars.

Layout of the uniform block must match ``Frame`` in shaders/city_common.wgsl.
"""

import struct
import typing as t

import numpy as np

from ..camera.camera import Camera
from ..config.schema import SceneConfig
from ..rendering.building_light import lights_buildings
from ..rendering.building_pass import get_window_glow_px
from ..rendering.color_space import hex_to_linear, srgb255_to_linear
from ..rendering.render_utils import compute_focal_length, compute_horizon_y

CITY_FRAME_FLOATS: int = 76
CITY_FRAME_BYTES: int = CITY_FRAME_FLOATS * 4

# Cap on the window glow blur radius (px). Only a camera a few meters off the
# ground gets near it; the CPU path has no cap.
MAX_WINDOW_GLOW_PX: float = 64.0

# Floats per star instance: pixel x, pixel y, radius, linear rgb.
STAR_FLOATS: int = 6

# Same night sky the CPU ground pass clears to.
SKY_COLOR: t.Tuple[int, int, int] = (5, 5, 15)


def pack_city_frame(  # noqa: PLR0913 - one caller (CityView), all per-frame inputs
    camera: Camera,
    width: int,
    height: int,
    config: SceneConfig,
    encode_srgb: bool,
    high_quality: bool,
    nearest_building_m: float,
    reference_width: t.Optional[int] = None,
) -> bytes:
    """Pack the city renderer's per-frame uniform block.

    Args:
        camera (Camera): Render camera.
        width (int): Output width in pixels.
        height (int): Output height in pixels.
        config (SceneConfig): Working config.
        encode_srgb (bool): True when the output texture is not an sRGB
            format, so the composite pass must encode itself.
        high_quality (bool): Area-integrate windows over each pixel (as
            the CPU does) instead of point-sampling them.
        nearest_building_m (float): Distance from the camera to the closest
            building centroid at its base (bounds the window glow blur).
        reference_width (int, optional): Width of the frame this one matches:
            the horizon glow band, set in pixels, keeps the share of the
            frame it has at that width. None uses its pixel width as is.

    Returns:
        bytes: CITY_FRAME_BYTES of little-endian float32.
    """
    view_proj = get_reversed_view_projection(camera)
    inv_view_proj = np.linalg.inv(view_proj)
    atmos = config.atmosphere
    knee = config.lights.illumination
    grade = config.grade
    horizon_y = compute_horizon_y(
        camera, camera.get_view_matrix(), camera.get_projection_matrix(), width, height
    )
    focal_length = compute_focal_length(camera, width)
    horizon_half_width = float(atmos.horizon_glow_width_px // 2)
    if reference_width is not None:
        horizon_half_width *= width / reference_width
    values = [
        *view_proj.T.reshape(-1),        # WGSL matrices are column-major
        *inv_view_proj.T.reshape(-1),
        *camera.position, focal_length,
        float(width), float(height), float(horizon_y), 0.0,
        knee.knee_start, knee.knee_max, 0.0, 0.0,
        atmos.glow_falloff_steepness, atmos.glow_wing_exponent,
        atmos.glow_tail_strength, atmos.glow_cutoff_mult,
        2.0 ** grade.exposure, atmos.vignette_strength, atmos.vignette_radius,
        1.0 if encode_srgb else 0.0,
        1.0 if grade.tonemap == "aces" else 0.0,
        config.buildings.reflectance if lights_buildings(config) else 0.0, 0.0, 0.0,
        *srgb255_to_linear(atmos.haze_color), atmos.haze_alpha / 255.0,
        atmos.falloff_distance, 1.0 if atmos.haze_enabled else 0.0,
        horizon_half_width, atmos.horizon_glow_peak_alpha / 255.0,
        *hex_to_linear(atmos.horizon_glow_color), 0.0,
        *_window_values(config, nearest_building_m, focal_length, high_quality),
    ]
    assert len(values) == CITY_FRAME_FLOATS, len(values)
    return struct.pack(f"<{CITY_FRAME_FLOATS}f", *values)


def get_reversed_view_projection(camera: Camera) -> np.ndarray:
    """Projection @ view with clip depth from 1 at the near plane to 0 at the far one.

    Standard depth packs everything past a few hundred near distances into the
    last float32 steps below 1. Reversed, distant depths fall near 0, where
    floats are finest, so a light 1 m above the ground kilometers away stays
    apart from it.

    Args:
        camera (Camera): Camera with OpenGL-convention matrices.

    Returns:
        np.ndarray: (4, 4) float64 view-projection matrix.
    """
    depth_remap = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -0.5, 0.5],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return depth_remap @ camera.get_projection_matrix() @ camera.get_view_matrix()


def get_nearest_building_m(camera: Camera, building_points: np.ndarray) -> float:
    """Distance from the camera to the closest building centroid (at its base).

    Args:
        camera (Camera): Render camera.
        building_points (np.ndarray): (B, 3) building centroids at base height.

    Returns:
        float: The distance in meters, at least 1; the camera height above
        0 m when there are no buildings.
    """
    if len(building_points) == 0:
        return max(abs(float(camera.position[2])), 1.0)
    nearest = np.min(np.linalg.norm(building_points - camera.position[None, :], axis=1))
    return max(float(nearest), 1.0)


def _max_window_glow_px(glow_m: float, nearest_m: float, focal_length: float) -> float:
    """Upper bound on any building's window glow radius this frame, in pixels.

    Glow shrinks with distance to a building's centroid, so the nearest
    building has the largest. Bounds the blur loop.

    Args:
        glow_m (float): Window glow radius in meters.
        nearest_m (float): Distance to the nearest building centroid.
        focal_length (float): Focal length in pixels.

    Returns:
        float: Largest radius in whole pixels (capped), or 0.0 for no glow.
    """
    glow_px = get_window_glow_px(glow_m, nearest_m, focal_length, fade=1.0)  # unfaded bound
    return float(min(round(glow_px), MAX_WINDOW_GLOW_PX))


def _window_values(
    config: SceneConfig, nearest_m: float, focal_length: float, high_quality: bool
) -> t.List[float]:
    """The window vec4 plus the distance vec4 (zeros without buildings or windows).

    Per-building and per-floor window values live in the window table
    buffers (gpu/window_buffers.py); only settings for every building are here.

    Args:
        config (SceneConfig): Working config.
        nearest_m (float): Distance to the nearest building centroid.
        focal_length (float): Focal length in pixels.
        high_quality (bool): Area-integrated windows.

    Returns:
        list[float]: 8 floats.
    """
    buildings, windows = config.buildings, config.windows
    if buildings is None or windows is None:
        return [0.0] * 8
    return [
        windows.extinction_strength, windows.max_distance_m,
        windows.glow_fade_px.lo, windows.glow_fade_px.hi,
        buildings.building_max_distance_m, windows.glow_m, 1.0 if high_quality else 0.0,
        _max_window_glow_px(windows.glow_m, nearest_m, focal_length),
    ]


def build_stars(camera: Camera, width: int, height: int, config: SceneConfig) -> np.ndarray:
    """Draw star instances exactly as compositor._add_stars does.

    Same seeded generator and draw order, so the GPU and CPU renders put the
    same stars in the same pixels.

    Args:
        camera (Camera): Render camera (for the horizon row).
        width (int): Output width in pixels.
        height (int): Output height in pixels.
        config (SceneConfig): Working config.

    Returns:
        np.ndarray: (N, STAR_FLOATS) float32 instances, possibly empty.
    """
    stars = config.stars
    empty = np.zeros((0, STAR_FLOATS), dtype=np.float32)
    if stars is None or not stars.stars_enabled:
        return empty
    horizon_y = compute_horizon_y(
        camera, camera.get_view_matrix(), camera.get_projection_matrix(), width, height
    )
    if horizon_y <= 0:
        return empty
    rng = np.random.default_rng(config.seed)
    xs = rng.integers(0, width, size=stars.count)
    ys = rng.integers(0, min(horizon_y, height), size=stars.count)
    brightnesses = rng.uniform(stars.brightness_min, stars.brightness_max, size=stars.count)
    variations = rng.integers(
        -stars.color_variation, stars.color_variation + 1, size=(stars.count, 3)
    )
    base = (brightnesses[:, np.newaxis] * 255.0).astype(np.int32)
    rgb = np.clip(base + variations, 0, 255)
    colors = [srgb255_to_linear(tuple(int(c) for c in row)) for row in rgb]
    out = np.empty((stars.count, STAR_FLOATS), dtype=np.float32)
    out[:, 0] = xs
    out[:, 1] = ys
    out[:, 2] = stars.radius
    out[:, 3:] = np.array(colors, dtype=np.float32)
    return out
