"""Studio's vibes: their settings packed for the shader, and the songs that play along.

The looks themselves are shaders/city_neon.wgsl; their settings are
``config.vibe_schema``.
"""

import math
import typing as t
from pathlib import Path

import numpy as np

from ..camera.camera import Camera
from ..config.vibe_schema import NeonConfig
from ..utils.colors import hex_to_rgb

# ``Neon`` in shaders/city_neon.wgsl: 5 vec4s of settings, then the colors.
_COLORS: int = 24
NEON_BYTES: int = (5 + _COLORS) * 16

_MUSIC_DIR: Path = Path(__file__).parents[3] / "assets" / "music"
# By the vibe's name in SceneConfig. Resonance is copyrighted and kept out of
# git; Night Grid is ours, written by tools/write_night_grid.py.
SONG_PATHS: t.Dict[str, Path] = {
    "vaporwave": _MUSIC_DIR / "Home - Resonance.mp3",
    "cyberpunk": _MUSIC_DIR / "Night Grid.ogg",
}

_FADE_OUT_MS: int = 600


def get_sun_direction(camera: Camera, side_deg: float, height_deg: float) -> np.ndarray:
    """Unit direction to the sun's center.

    Args:
        camera (Camera): The camera whose compass direction the sun stands in.
            Straight down counts as facing north.
        side_deg (float): Degrees to the right of that direction.
        height_deg (float): Degrees above the horizon.

    Returns:
        np.ndarray: (3,) east, north, up.
    """
    east, north = (float(v) for v in (camera.target - camera.position)[:2])
    if math.hypot(east, north) < 1e-6:
        east, north = 0.0, 1.0
    heading = math.atan2(north, east) - math.radians(side_deg)
    height = math.radians(height_deg)
    flat = math.cos(height)
    return np.array([flat * math.cos(heading), flat * math.sin(heading), math.sin(height)])


def pack_neon(camera: Camera, config: NeonConfig) -> bytes:
    """Pack a vibe's uniforms.

    Args:
        camera (Camera): The config camera, which the sun is placed against.
        config (NeonConfig): The vibe's settings.

    Returns:
        bytes: NEON_BYTES of little-endian float32.
    """
    sun, lights, windows, sky, haze, image = (
        config.sun, config.lights, config.windows, config.sky, config.haze, config.image)
    direction = get_sun_direction(camera, sun.side_deg, sun.height_deg)
    settings = [
        *direction, math.radians(sun.radius_deg),
        lights.strength, lights.gain, lights.split, sky.stars,
        haze.amount, haze.distance_km * 1000.0, math.radians(sky.height_deg), sun.glow,
        math.radians(image.hue_deg), image.saturation, image.contrast, image.brightness,
        sun.opacity, windows.share, windows.glow, 0.0,
    ]
    colors: t.List[str] = [  # in the order of the shader's color constants
        lights.shadow, lights.warm_dim, lights.warm_mid, lights.warm_bright, lights.warm_hot,
        lights.cool_dim, lights.cool_mid, lights.cool_bright, lights.cool_hot,
        lights.walls, lights.roofs, sky.horizon, sky.middle, sky.top,
        sun.top_color, sun.middle_color, sun.bottom_color, sun.glow_color,
        haze.near_color, haze.far_color,
        windows.first, windows.second, windows.third, windows.fourth,
    ]
    table = np.zeros((_COLORS, 4), dtype="<f4")
    table[:, :3] = np.array([hex_to_rgb(color) for color in colors]) / 255.0
    return np.array(settings, dtype="<f4").tobytes() + table.tobytes()


class SongPlayer:
    """Loops a song through pygame's mixer; no file or no sound device means silence."""

    def __init__(self) -> None:
        self._is_playing = False

    def start(self, path: Path) -> str:
        """Play a song from its start, over and over, in place of the one playing.

        Args:
            path (Path): The song.

        Returns:
            str: Why it stays silent, or "" when it plays.
        """
        self.stop()
        if not path.is_file():
            return f"no song at {path}"
        import pygame  # noqa: PLC0415 - only vibes need sound

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            pygame.mixer.music.load(path)
            pygame.mixer.music.play(loops=-1)
        except pygame.error as exc:
            return f"can't play the song: {exc}"
        self._is_playing = True
        return ""

    def stop(self) -> None:
        """Fade the song out in the background."""
        if self._is_playing:
            import pygame  # noqa: PLC0415

            pygame.mixer.music.fadeout(_FADE_OUT_MS)
            self._is_playing = False
