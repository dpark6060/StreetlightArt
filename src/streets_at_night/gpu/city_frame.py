"""Per-frame inputs for the city renderer: the uniform block and the stars."""

import math
import typing as t

import numpy as np

from ..camera.camera import Camera
from ..config.schema import SceneConfig
from ..rendering.building_light import lights_buildings
from ..rendering.building_pass import get_window_glow_px
from ..rendering.color_space import hex_to_linear, srgb255_to_linear
from ..rendering.render_utils import compute_focal_length, compute_horizon_y
from .uniform_block import UniformBlock

# ``Frame`` in shaders/city_common.wgsl, which says what each member holds.
FRAME_BLOCK = UniformBlock({
    "view_proj": 4, "inv_view_proj": 4, "camera": 1, "viewport": 1, "knee": 1, "glow": 1,
    "grade": 1, "grade2": 1, "haze": 1, "atmos": 1, "horizon_color": 1, "win": 1, "dist": 1,
    "relief": 1, "relief_color": 1,
})

# Cap on the window glow blur radius (px). Only a camera a few meters off the
# ground gets near it; the CPU path has no cap.
MAX_WINDOW_GLOW_PX: float = 64.0

# Height of the picture that outline widths are given for (px).
_OUTLINE_REFERENCE_PX: float = 1080.0

# Where the light on walls comes from without a vibe (rad from east): the same
# northeast as the walls' own shading in city_buffers.
MOON_ANGLE: float = math.pi / 4.0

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
    has_vibe: bool = False,
    light_angle: float = MOON_ANGLE,
    star_gain: float = 1.0,
    has_water: bool = False,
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
        has_vibe (bool): A vibe draws this frame (see marks_buildings).
        light_angle (float): Compass direction side shading's light comes
            from, in radians counterclockwise from east.
        star_gain (float): Multiplies the light of the stars.
        has_water (bool): Water reflects buildings (see marks_buildings).

    Returns:
        bytes: The packed FRAME_BLOCK.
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
    relief = config.relief
    outline_px = max(1.0, round(relief.outline_width_px * height / _OUTLINE_REFERENCE_PX))
    return FRAME_BLOCK.pack({
        "view_proj": view_proj.T,        # WGSL matrices are column-major
        "inv_view_proj": inv_view_proj.T,
        "camera": (*camera.position, focal_length),
        "viewport": (width, height, horizon_y, star_gain),
        "knee": (knee.knee_start, knee.knee_max, 0.0, 0.0),
        "glow": (atmos.glow_falloff_steepness, atmos.glow_wing_exponent,
                 atmos.glow_tail_strength, atmos.glow_cutoff_mult),
        "grade": (2.0 ** grade.exposure, atmos.vignette_strength, atmos.vignette_radius,
                  encode_srgb),
        "grade2": (grade.tonemap == "aces",
                   config.buildings.reflectance if lights_buildings(config) else 0.0,
                   *_wall_glow_values(config)),
        "haze": (*srgb255_to_linear(atmos.haze_color), atmos.haze_alpha / 255.0),
        "atmos": (atmos.falloff_distance, atmos.haze_enabled, horizon_half_width,
                  atmos.horizon_glow_peak_alpha / 255.0),
        "horizon_color": (*hex_to_linear(atmos.horizon_glow_color), 0.0),
        **_window_values(config, nearest_building_m, focal_length, high_quality),
        "relief": (relief.outline, outline_px, relief.side_shading, light_angle),
        "relief_color": (*hex_to_linear(relief.color), marks_buildings(config, has_vibe, has_water)),
    })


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


def _wall_glow_values(config: SceneConfig) -> t.Tuple[float, float]:
    """Strength and reach (m) of the windows' light on walls; zeros without windows."""
    windows = config.windows
    return (0.0, 0.0) if windows is None else (windows.wall_glow, windows.wall_glow_reach_m)


def marks_buildings(config: SceneConfig, has_vibe: bool, has_water: bool = False) -> bool:
    """Whether walls and roofs write what they are and face into the albedo's alpha.

    Args:
        config (SceneConfig): Working config.
        has_vibe (bool): A vibe draws the frame: walls and roofs have their own colors.
        has_water (bool): Water reflects walls, but not roofs.

    Returns:
        bool: True while buildings catch pools, have shaded sides, a vibe is on, or
        snow lies on roofs, lightning lights walls or water reflects them.
    """
    needs_weather = config.weather.snow.enabled or config.weather.lightning.enabled
    return (
        has_vibe or has_water or lights_buildings(config) or config.relief.side_shading > 0.0
        or needs_weather
    )


def _window_values(
    config: SceneConfig, nearest_m: float, focal_length: float, high_quality: bool
) -> t.Dict[str, t.Tuple[float, ...]]:
    """The ``win`` and ``dist`` members (zeros without buildings or windows).

    Per-building and per-floor window values live in the window table
    buffers (gpu/window_buffers.py); only settings for every building are here.

    Args:
        config (SceneConfig): Working config.
        nearest_m (float): Distance to the nearest building centroid.
        focal_length (float): Focal length in pixels.
        high_quality (bool): Area-integrated windows.

    Returns:
        dict[str, tuple[float, ...]]: Both members' values, by name.
    """
    buildings, windows = config.buildings, config.windows
    if buildings is None or windows is None:
        return {"win": (0.0,) * 4, "dist": (0.0,) * 4}
    return {
        "win": (windows.extinction_strength, windows.max_distance_m,
                windows.glow_fade_px.lo, windows.glow_fade_px.hi),
        "dist": (buildings.building_max_distance_m, windows.glow_m, high_quality,
                 _max_window_glow_px(windows.glow_m, nearest_m, focal_length)),
    }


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
    if stars is None or not stars.stars_enabled or stars.count == 0:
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
