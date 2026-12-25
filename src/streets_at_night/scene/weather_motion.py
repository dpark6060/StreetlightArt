"""How far the weather has moved: the air, the clouds, and what falls through it.

Distances are added up step by step, instead of speed times time, so nothing
jumps while a speed is being changed.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from ..config.weather_schema import WeatherConfig, WindConfig
from .storm import FlashLight

# Two slow waves of the wind's speed that together don't repeat for hours (rad/s).
_GUST_RATES: tuple[float, float] = (0.61, 0.233)


def get_wind(wind: WindConfig, seconds: float) -> np.ndarray:
    """(2,) velocity of the air toward east and north at a time, in m/s, with its gusts."""
    toward = math.radians(wind.from_deg + 180.0)
    first, second = _GUST_RATES
    gust = 0.6 * math.sin(first * seconds) + 0.4 * math.cos(second * seconds)
    return wind.speed * (1.0 + wind.gusts * gust) * np.array([math.sin(toward), math.cos(toward)])


@dataclass
class WeatherMotion:
    """Distances moved since the weather started, all 0 at first.

    Attributes:
        seconds: Time passed.
        air: (2,) how far the air near the ground has blown, m.
        clouds: (2,) how far the clouds have drifted, m.
        rain_fallen: How far an average drop has fallen, m.
        snow_fallen: How far an average flake has fallen, m.
    """

    seconds: float = 0.0
    air: np.ndarray = field(default_factory=lambda: np.zeros(2))
    clouds: np.ndarray = field(default_factory=lambda: np.zeros(2))
    rain_fallen: float = 0.0
    snow_fallen: float = 0.0

    def advance(self, config: WeatherConfig, seconds: float) -> None:
        """Let time pass.

        Args:
            config: Weather settings, for the speeds.
            seconds: Time since the last call.
        """
        blown = get_wind(config.wind, self.seconds) * seconds
        self.seconds += seconds
        self.air = self.air + blown
        self.clouds = self.clouds + blown * config.clouds.speed_up
        self.rain_fallen += config.rain.fall_speed * seconds
        self.snow_fallen += config.snow.fall_speed * seconds


@dataclass(frozen=True)
class WeatherMoment:
    """The weather in one frame.

    Attributes:
        motion: How far everything has moved.
        lightning: The flash that is on, if any.
    """

    motion: WeatherMotion
    lightning: FlashLight | None = None
