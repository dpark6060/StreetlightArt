"""How far the weather has moved: the clouds, the rain and the snow.

Distances are added up step by step, instead of speed times time, so nothing
jumps while a speed is being changed. ``get_looped_motion`` works them out for a
video instead, whose end meets its beginning.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from ..config.weather_schema import PrecipitationConfig, WeatherConfig, WindConfig
from .storm import FlashLight

# Two slow waves of the wind's speed that together don't repeat for hours (rad/s).
_GUST_RATES: tuple[float, float] = (0.61, 0.233)


def get_gust(seconds: float) -> float:
    """How far the wind is from its average at a time, -1 to 1, at full gusts."""
    first, second = _GUST_RATES
    return 0.6 * math.sin(first * seconds) + 0.4 * math.cos(second * seconds)


def get_fall_way(
    config: PrecipitationConfig, right: np.ndarray, down_s: float, sideways_s: float
) -> np.ndarray:
    """How far an average drop or flake goes in some time.

    Args:
        config: Settings of the rain or the snow.
        right: (3,) unit vector to the right of the view, level.
        down_s: The time, s.
        sideways_s: The time with the gusts in it: longer when they push harder.

    Returns:
        (3,) meters toward east, north and up. For times of 1, its velocity in m/s.
    """
    # The slider's end, 180, is a quarter turn from straight down: level.
    angle = math.radians(0.5 * config.direction)
    down = np.array([0.0, 0.0, -1.0])
    return config.speed * (
        math.sin(angle) * sideways_s * right + math.cos(angle) * down_s * down)


def _get_drift(config: WeatherConfig, blown_s: float) -> np.ndarray:
    """(2,) how far the clouds drift in some time with the gusts in it, m."""
    return config.wind.speed * config.clouds.speed_up * blown_s * _get_heading(config.wind)


def _get_heading(wind: WindConfig) -> np.ndarray:
    """(2,) unit vector the wind blows toward."""
    toward = math.radians(wind.from_deg + 180.0)
    return np.array([math.sin(toward), math.cos(toward)])


@dataclass(frozen=True)
class WeatherLoop:
    """How a looping video repeats, for what falls (city_fall.wgsl).

    Each particle goes back by what it moved in one loop, once per loop and at a
    moment of its own, while it is faded out.

    Attributes:
        seconds: How long one loop takes.
        share: How much of it has passed, 0 to 1.
        gust: As ``get_gust`` now, with gusts that repeat.
        rain: (3,) how far an average drop goes in one loop, m.
        snow: (3,) how far an average flake goes in one loop, m.
    """

    seconds: float
    share: float
    gust: float
    rain: np.ndarray
    snow: np.ndarray


@dataclass
class WeatherMotion:
    """Distances moved since the weather started, all 0 at first.

    Attributes:
        seconds: Time passed.
        clouds: (2,) how far the clouds have drifted, m.
        rain: (3,) how far an average drop has gone toward east, north and up, m.
        snow: (3,) how far an average flake has, m.
        loop: The loop this is a moment of, in a looping video.
    """

    seconds: float = 0.0
    clouds: np.ndarray = field(default_factory=lambda: np.zeros(2))
    rain: np.ndarray = field(default_factory=lambda: np.zeros(3))
    snow: np.ndarray = field(default_factory=lambda: np.zeros(3))
    loop: WeatherLoop | None = None

    @property
    def gust(self) -> float:
        """How far the wind is from its average now, -1 to 1, at full gusts."""
        return get_gust(self.seconds) if self.loop is None else self.loop.gust

    def advance(self, config: WeatherConfig, right: np.ndarray, seconds: float) -> None:
        """Let time pass.

        Args:
            config: Weather settings, for the speeds.
            right: (3,) unit vector to the right of the view, which rain and snow lean along.
            seconds: Time since the last call.
        """
        blown_s = (1.0 + config.wind.gusts * self.gust) * seconds
        self.seconds += seconds
        self.clouds = self.clouds + _get_drift(config, blown_s)
        self.rain = self.rain + get_fall_way(config.rain, right, seconds, blown_s)
        self.snow = self.snow + get_fall_way(config.snow, right, seconds, blown_s)


def get_looped_motion(
    config: WeatherConfig, right: np.ndarray, start: WeatherMotion, elapsed_s: float,
    loop_s: float,
) -> WeatherMotion:
    """The weather some time into a loop, after which everything moves as at its start.

    Gusts are fitted to the loop: each of their waves takes the nearest whole number
    of turns, and one too slow for a single turn stays as strong as it was.

    Args:
        config: Weather settings, which hold for the whole loop.
        right: (3,) unit vector to the right of the view, which holds still.
        start: The weather at the loop's start.
        elapsed_s: Seconds since then. Below 0 is the time before it.
        loop_s: How long the loop takes.

    Returns:
        How far everything has moved by then.
    """
    first, second = _GUST_RATES
    # As in get_gust, all as sines: size, rate, phase at the start.
    waves = (
        (0.6, first, first * start.seconds),
        (0.4, second, second * start.seconds + math.pi / 2.0),
    )
    # The gusts now, and summed since the start and over a whole loop.
    gust = gust_s = loop_gust_s = 0.0
    for size, rate, phase in waves:
        fitted = 2.0 * math.pi * round(rate * loop_s / (2.0 * math.pi)) / loop_s
        gust += size * math.sin(fitted * elapsed_s + phase)
        if fitted == 0.0:
            gust_s += size * math.sin(phase) * elapsed_s
            loop_gust_s += size * math.sin(phase) * loop_s
        else:
            gust_s += size * (math.cos(phase) - math.cos(fitted * elapsed_s + phase)) / fitted
    blown_s = elapsed_s + config.wind.gusts * gust_s
    loop_blown_s = loop_s + config.wind.gusts * loop_gust_s
    return WeatherMotion(
        seconds=start.seconds + elapsed_s,
        clouds=start.clouds + _get_drift(config, blown_s),
        rain=start.rain + get_fall_way(config.rain, right, elapsed_s, blown_s),
        snow=start.snow + get_fall_way(config.snow, right, elapsed_s, blown_s),
        loop=WeatherLoop(
            seconds=loop_s,
            share=elapsed_s / loop_s,
            gust=gust,
            rain=get_fall_way(config.rain, right, loop_s, loop_blown_s),
            snow=get_fall_way(config.snow, right, loop_s, loop_blown_s),
        ),
    )


@dataclass(frozen=True)
class WeatherMoment:
    """The weather in one frame.

    Attributes:
        motion: How far everything has moved.
        lightning: The flash that is on, if any.
    """

    motion: WeatherMotion
    lightning: FlashLight | None = None
