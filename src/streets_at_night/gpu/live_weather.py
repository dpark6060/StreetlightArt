"""The live view's weather: moves it on every frame, and lets its thunder be heard."""

import time

import numpy as np

from ..camera.camera import Camera
from ..config.weather_schema import WeatherConfig
from ..scene.storm import Storm
from ..scene.weather_motion import WeatherMoment, WeatherMotion
from .thunder_player import ThunderPlayer

# Longest step in one frame: after a stall the weather doesn't jump.
_MAX_STEP_S: float = 0.1

# A flash this far to the side of the view is heard on that side only, about.
_WIDEST_PAN: float = 0.8


class LiveWeather:
    """Motion, storm and thunder, kept in step with the clock."""

    def __init__(self, seed: int, city_center: np.ndarray) -> None:
        """Start in still weather.

        Args:
            seed: Draws the storm.
            city_center: (2,) the storm's middle, m.
        """
        self.motion = WeatherMotion()
        self._storm = Storm(seed, city_center)
        self._thunder = ThunderPlayer()
        self._last_time = time.perf_counter()

    @property
    def problem(self) -> str:
        """Why thunder stays silent, or ""."""
        return self._thunder.problem

    def advance(self, config: WeatherConfig, camera: Camera) -> WeatherMoment:
        """Move the weather on by the time since the last call.

        Args:
            config: Weather settings.
            camera: The view, from which thunder is heard and rain and snow lean.

        Returns:
            The weather to draw now.
        """
        now = time.perf_counter()
        step = min(now - self._last_time, _MAX_STEP_S)
        self._last_time = now
        self.motion.advance(config, camera.get_right(), step)
        flash = self._storm.advance(config.lightning, step)
        if flash is not None:
            self._thunder.add_flash(*_get_hearing(np.array(flash.place), camera))
        self._thunder.advance(config.lightning, step)
        return WeatherMoment(self.motion, self._storm.light)

    def stop(self) -> None:
        """Silence the thunder."""
        self._thunder.stop()


def _get_hearing(place: np.ndarray, camera: Camera) -> tuple[float, float]:
    """How far a place is from the camera (m), and on which side of it, -1 (left) to 1."""
    apart = place - camera.position[:2]
    distance = float(np.linalg.norm(apart))
    east, north = (camera.target - camera.position)[:2]
    right = np.array([north, -east]) / max(float(np.hypot(east, north)), 1e-6)
    return distance, _WIDEST_PAN * float(apart @ right) / max(distance, 1.0)
