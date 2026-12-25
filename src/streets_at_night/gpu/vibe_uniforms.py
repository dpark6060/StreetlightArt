"""Pack a vibe's settings into the uniform block of shaders/city_neon.wgsl."""

import math

import numpy as np

from ..camera.camera import Camera
from ..config.vibe_schema import SkyDiscConfig, VibeConfig
from ..utils.colors import hex_to_rgb
from .uniform_block import UniformBlock

# ``Neon`` in shaders/city_neon.wgsl, which says what each member holds.
VIBE_BLOCK = UniformBlock({
    "disc": 1, "lights": 1, "haze": 1, "image": 1, "extra": 1, "moon": 1,
    "shadow": 1, "warm": 4, "cool": 4, "walls": 1, "roofs": 1, "outline": 1, "sky": 3,
    "disc_face": 3, "disc_glow": 1, "haze_near": 1, "haze_far": 1, "window_colors": 4,
})


def get_disc_direction(camera: Camera, disc: SkyDiscConfig) -> np.ndarray:
    """Unit direction to the center of the sun or moon.

    Args:
        camera: The camera whose compass direction the disc is placed against.
            Straight down counts as facing north.
        disc: The sun or moon.

    Returns:
        (3,) east, north, up.
    """
    east, north = (float(v) for v in (camera.target - camera.position)[:2])
    if math.hypot(east, north) < 1e-6:
        east, north = 0.0, 1.0
    heading = math.atan2(north, east) - math.radians(disc.side_deg)
    height = math.radians(disc.height_deg)
    flat = math.cos(height)
    return np.array([flat * math.cos(heading), flat * math.sin(heading), math.sin(height)])


def pack_vibe(camera: Camera, config: VibeConfig) -> bytes:
    """Pack a vibe's uniforms, with the sky and haze of its time of day.

    Args:
        camera: The config camera, which the sun and moon are placed against.
        config: The vibe's settings.

    Returns:
        The packed VIBE_BLOCK.
    """
    time_of_day = config.time_of_day
    disc, sky, haze = time_of_day.disc, time_of_day.sky, time_of_day.haze
    lights, windows, image = config.lights, config.windows, config.image
    moon = config.night.moon
    return VIBE_BLOCK.pack({
        "disc": (*get_disc_direction(camera, disc), math.radians(disc.radius_deg)),
        "lights": (lights.strength, lights.gain, lights.split, 0.0),
        "haze": (haze.amount, haze.distance_km * 1000.0, math.radians(sky.height_deg),
                 disc.glow * disc.lit_share),
        "image": (math.radians(image.hue_deg), image.saturation, image.contrast, image.brightness),
        "extra": (disc.opacity, windows.share, windows.glow, haze.disc_share * haze.amount),
        "moon": (config.is_night, math.tau * moon.phase, moon.surface, 0.0),
        "shadow": _to_rgb(lights.shadow),
        "warm": _to_rgb(lights.warm_dim, lights.warm_mid, lights.warm_bright, lights.warm_hot),
        "cool": _to_rgb(lights.cool_dim, lights.cool_mid, lights.cool_bright, lights.cool_hot),
        "walls": _to_rgb(lights.walls),
        "roofs": _to_rgb(lights.roofs),
        "outline": _to_rgb(lights.outline),
        "sky": _to_rgb(sky.horizon, sky.middle, sky.top),
        "disc_face": _to_rgb(*disc.face_colors),
        "disc_glow": _to_rgb(disc.glow_color),
        "haze_near": _to_rgb(haze.near_color),
        "haze_far": _to_rgb(haze.far_color),
        "window_colors": _to_rgb(windows.first, windows.second, windows.third, windows.fourth),
    })


def _to_rgb(*colors: str) -> np.ndarray:
    """Hex colors as (N, 4) rows of sRGB from 0 to 1, with 0 in the last column."""
    return np.array([(*hex_to_rgb(color), 0.0) for color in colors]) / 255.0
