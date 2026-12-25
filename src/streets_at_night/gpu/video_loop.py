"""A video of the city that loops: where everything is in each of its frames.

Ripples, rain, snow, lightning, gusts and shimmer come around by themselves by the
end. Cars, clouds and the water's calm patches don't, so over the last frames they
fade into where they would have been before the start: the frame after the last one
is the first. A fade mixes whole pictures, which leaves everything else as it is.
"""

import dataclasses
import itertools
from dataclasses import dataclass

import numpy as np

from ..config.schema import HeatHazeConfig, SceneConfig
from ..config.water_schema import WaterConfig
from ..rendering.color_space import linear_to_srgb, srgb_to_linear
from ..scene.storm import StormLoop
from ..scene.traffic import get_speeds
from ..scene.weather_motion import WeatherMoment, WeatherMotion, get_looped_motion
from .haze_buffers import fit_haze_to_loop

# A fade takes at most this share of the video.
MAX_FADE_SHARE: float = 0.5

_LINEAR_OF_SRGB: np.ndarray = srgb_to_linear(np.arange(256) / 255.0)


@dataclass(frozen=True)
class CityMoment:
    """Where everything that moves is.

    Attributes:
        water_s: Seconds the ripples have moved.
        patch_m: Meters the water's calm and rough patches have drifted.
        weather: How far the weather has moved, and the flash that is on.
        car_travel: (C,) meters each traffic class has driven; None for parked cars.
        shimmer_s: Seconds into the lights' shimmer; None holds them still.
        haze: The shimmer's settings; None takes the config's.
    """

    water_s: float
    patch_m: float
    weather: WeatherMoment
    car_travel: np.ndarray | None = None
    shimmer_s: float | None = None
    haze: HeatHazeConfig | None = None


@dataclass(kw_only=True)
class VideoSettings:
    """What the video export can be told.

    Attributes:
        loops: Wave periods in the video.
        seconds: Its length where no waves set one.
        fps: Frames a second.
        preset: Quality preset, for its size.
        is_lossless: Keep every pixel exactly (.mkv); else a smaller .mp4.
        cars_move: Cars drive; else they stay where they are.
        car_fade_s: How long cars take to fade into the first frame's.
        clouds_move: Clouds drift; else they stay where they are.
        cloud_fade_s: How long clouds and the water's calm patches take.
    """

    loops: int = 1
    seconds: float = 10.0
    fps: int = 30
    preset: str = "medium"
    is_lossless: bool = False
    cars_move: bool = True
    car_fade_s: float = 1.0
    clouds_move: bool = True
    cloud_fade_s: float = 4.0


def get_wave_period(water: WaterConfig) -> float | None:
    """Seconds after which the ripples repeat, or None when nothing ripples."""
    if not water.enabled or water.speed <= 0.0:
        return None
    return water.loop_s / water.speed


def get_duration(settings: VideoSettings, period_s: float | None) -> float:
    """How long the video is (s).

    Args:
        settings: The video's settings.
        period_s: The waves' period, or None without waves.
    """
    return settings.seconds if period_s is None else settings.loops * period_s


class VideoLoop:
    """Every frame of one video, worked out from the settings when it starts."""

    def __init__(
        self, config: SceneConfig, settings: VideoSettings, start: CityMoment,
        duration_s: float, storm_center: np.ndarray, right: np.ndarray, has_water: bool,
    ) -> None:
        """Plan the video.

        Args:
            config: Scene settings; they must not change until the last frame.
            settings: The video's settings.
            start: The first frame. Its shimmer is on when ``shimmer_s`` is set.
            duration_s: How long the video is; whole wave periods, if waves move.
            storm_center: (2,) middle of the lightning, m.
            right: (3,) unit vector to the right of the view, along which rain and snow lean.
            has_water: The scene has water, whose patches drift.
        """
        self._config = config
        self._right = right
        self._start = start
        self._duration_s = duration_s
        self._cars_move = settings.cars_move
        self._clouds_move = settings.clouds_move
        self._travel = np.zeros(1) if start.car_travel is None else start.car_travel
        self._speeds = get_speeds(config.lights.cars)
        self._storm = StormLoop(config.weather.lightning, config.seed, storm_center, duration_s)
        self._haze = None
        if start.shimmer_s is not None and config.heat_haze is not None:
            self._haze = fit_haze_to_loop(config.heat_haze, duration_s)
        self.frame_count = max(round(duration_s * settings.fps), 2)
        patches_drift = has_water and config.water.patches > 0.0 and config.water.patch_speed > 0.0
        clouds_drift = settings.clouds_move and config.weather.clouds.enabled
        self._car_fade = self._count_fade_frames(settings.car_fade_s, settings.cars_move)
        self._drift_fade = self._count_fade_frames(
            settings.cloud_fade_s, clouds_drift or patches_drift)

    def _count_fade_frames(self, fade_s: float, is_moving: bool) -> int:
        """Frames a fade takes: at least one, or 0 for what doesn't move."""
        if not is_moving:
            return 0
        frames = round(fade_s / self._duration_s * self.frame_count)
        return min(max(frames, 1), max(int(self.frame_count * MAX_FADE_SHARE), 1))

    def get_pictures(self, frame: int) -> list[tuple[float, CityMoment]]:
        """What to draw for a frame: pictures and their shares of it, which add up to 1.

        Args:
            frame: Its number, from 0.

        Returns:
            One picture, or up to four in a fade.
        """
        ways = itertools.product(
            self._get_fade(frame, self._car_fade), self._get_fade(frame, self._drift_fade))
        return [
            (car_share * drift_share, self.get_moment(frame, cars_early, drift_early))
            for (car_share, cars_early), (drift_share, drift_early) in ways]

    def _get_fade(self, frame: int, length: int) -> list[tuple[float, bool]]:
        """Shares of what runs on and of what comes from before the start (True)."""
        left = self.frame_count - 1 - frame
        if left >= length:
            return [(1.0, False)]
        share = 1.0 - left / length
        return [(1.0, True)] if left == 0 else [(1.0 - share, False), (share, True)]

    def get_moment(self, frame: int, cars_early: bool, drift_early: bool) -> CityMoment:
        """Where everything is in a frame.

        Args:
            frame: Its number, from 0.
            cars_early: Cars as they were one video earlier: before the start.
            drift_early: The same for clouds and the water's patches.

        Returns:
            The moment.
        """
        config, start, step = self._config, self._start, self._duration_s / self.frame_count
        now = frame * step
        car_s = now - self._duration_s if cars_early else now
        drift_s = now - self._duration_s if drift_early else now
        motion = dataclasses.replace(self._get_motion(now), clouds=self._get_clouds(drift_s))
        return CityMoment(
            water_s=start.water_s + now * config.water.speed,
            patch_m=start.patch_m + drift_s * config.water.patch_speed,
            weather=WeatherMoment(motion, self._storm.get_light(now - step, now)),
            car_travel=self._travel + self._speeds * car_s if self._cars_move else start.car_travel,
            shimmer_s=None if self._haze is None else now,
            haze=self._haze,
        )

    def _get_motion(self, seconds: float) -> WeatherMotion:
        """How far the weather has moved some time after the start, or before it."""
        return get_looped_motion(
            self._config.weather, self._right, self._start.weather.motion, seconds,
            self._duration_s)

    def _get_clouds(self, seconds: float) -> np.ndarray:
        """(2,) how far the clouds have drifted by then, if they move."""
        if not self._clouds_move:
            return self._start.weather.motion.clouds
        return self._get_motion(seconds).clouds


def mix_pictures(pictures: list[tuple[float, np.ndarray]]) -> np.ndarray:
    """Mix pictures as light, so a pixel that is the same in all of them stays the same.

    Args:
        pictures: Each one's share, adding up to 1, and its (H, W, 3) uint8 sRGB pixels.

    Returns:
        (H, W, 3) uint8 sRGB pixels.
    """
    if len(pictures) == 1:
        return pictures[0][1]
    light = sum(np.float32(share) * _LINEAR_OF_SRGB[image] for share, image in pictures)
    return np.round(linear_to_srgb(light) * 255.0).astype(np.uint8)
