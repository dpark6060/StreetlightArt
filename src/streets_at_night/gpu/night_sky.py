"""The normal look's sky: its moon, and stars that are fixed in the sky.

Stars are directions, uploaded once: shaders/city_sky_stars.wgsl finds their pixels.
"""

import math

import numpy as np

from ..camera.camera import Camera
from ..config.moon_schema import NightMoonConfig
from ..config.schema import StarsConfig
from ..rendering.color_space import hex_to_linear
from .city_frame import get_reversed_view_projection
from .uniform_block import UniformBlock
from .vibe_uniforms import get_disc_direction

# ``Moon`` in shaders/city_night_moon.wgsl, which says what each member holds.
MOON_BLOCK = UniformBlock({"disc": 1, "face": 1, "glow": 1, "shape": 1})

# Floats per star: unit direction, radius, linear rgb.
SKY_STAR_FLOATS: int = 7

# The whole sky over the share of it in a view 60 degrees wide and 9/16 as high.
_SKY_OVER_VIEW: float = 10.0
# Real sky stars over the brightness setting, which is made for dots nobody notices.
_BRIGHTNESS: float = 6.0
# How fast stars get rarer with brightness, as a power: this is the real sky's.
_BRIGHTNESS_SPREAD: float = 1.26
# How much the air dims a star straight up, and what keeps one at the horizon visible.
_AIR: float = 0.05
_AIR_AT_HORIZON: float = 0.05
# Color variation that turns a star fully orange or blue.
_FULL_TINT: float = 60.0


def pack_moon(camera: Camera, moon: NightMoonConfig) -> bytes:
    """Pack the moon's uniforms.

    Args:
        camera: The config camera, which the moon is placed against.
        moon: Its settings.

    Returns:
        The packed MOON_BLOCK.
    """
    glow = np.array(hex_to_linear(moon.glow_color)) * moon.glow * moon.lit_share * moon.opacity
    return MOON_BLOCK.pack({
        "disc": (*get_disc_direction(camera, moon), math.radians(moon.radius_deg)),
        "face": (*np.array(hex_to_linear(moon.tint)) * moon.opacity, 0.0),
        "glow": (*glow, 0.0),
        "shape": (math.tau * moon.phase, moon.surface, 0.0, 0.0),
    })


def build_sky_stars(stars: StarsConfig, seed: int) -> np.ndarray:
    """Scatter stars evenly over the sky.

    Args:
        stars: Star settings.
        seed: The scene's seed.

    Returns:
        (N, SKY_STAR_FLOATS) float32, all above the horizon.
    """
    count = round(stars.count * _SKY_OVER_VIEW)
    rng = np.random.default_rng(seed)
    # One row a star, so more stars leave the first ones where they are.
    turn, up, rank, tint = rng.random((count, 4)).T
    flat, heading = np.sqrt(1.0 - up**2), math.tau * turn
    low, high = (
        _to_light(_BRIGHTNESS * value)
        for value in sorted((stars.brightness_min, stars.brightness_max)))
    light = _pick_light(rank, low, high) * np.exp(-_AIR / (up + _AIR_AT_HORIZON))
    warmth = np.clip((2.0 * tint - 1.0) * stars.color_variation / _FULL_TINT, -1.0, 1.0)
    return np.column_stack([
        flat * np.sin(heading), flat * np.cos(heading), up, np.full(count, stars.radius),
        light * (1.0 + 0.5 * warmth), light, light * (1.0 - 0.5 * warmth),
    ]).astype(np.float32)


def _to_light(value: float) -> float:
    """Linear light of an sRGB brightness, which may be over 1."""
    return ((value + 0.055) / 1.055) ** 2.4 if value > 0.04045 else value / 12.92


def _pick_light(rank: np.ndarray, low: float, high: float) -> np.ndarray:
    """Light of stars by their rank, 0 to 1: many near ``low``, a few up to ``high``."""
    if low <= 0.0:
        low = 1e-3 * high
    if high <= low:
        return np.full(rank.shape, high)
    share = 1.0 - (low / high) ** _BRIGHTNESS_SPREAD
    return low * (1.0 - rank * share) ** (-1.0 / _BRIGHTNESS_SPREAD)


def drop_hidden_sky_stars(
    stars: np.ndarray, camera: Camera, moon: NightMoonConfig
) -> np.ndarray:
    """The ``build_sky_stars`` stars that aren't behind the moon.

    Args:
        stars: (N, SKY_STAR_FLOATS) stars.
        camera: The config camera, which the moon is placed against.
        moon: The moon.
    """
    return stars[~_is_behind_moon(stars[:, :3], camera, moon)]


def drop_hidden_screen_stars(
    stars: np.ndarray, view: Camera, size: tuple[int, int], camera: Camera, moon: NightMoonConfig
) -> np.ndarray:
    """The ``city_frame.build_stars`` stars that aren't in front of the moon.

    Args:
        stars: (N, STAR_FLOATS) stars; x and y are pixels.
        view: Render camera.
        size: (width, height) in pixels.
        camera: The config camera, which the moon is placed against.
        moon: The moon.
    """
    if len(stars) == 0:
        return stars
    places = (stars[:, :2] + 0.5) / size * (2.0, -2.0) + (-1.0, 1.0)
    ends = np.column_stack([places, np.zeros(len(stars)), np.ones(len(stars))])
    world = ends @ np.linalg.inv(get_reversed_view_projection(view)).T
    ways = world[:, :3] / world[:, 3:] - view.position
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    return stars[~_is_behind_moon(ways, camera, moon)]


def _is_behind_moon(ways: np.ndarray, camera: Camera, moon: NightMoonConfig) -> np.ndarray:
    """(N,) True for unit directions that end on the moon's disc."""
    return ways @ get_disc_direction(camera, moon) > math.cos(math.radians(moon.radius_deg))
