# Radical
"""Tests for the looping video: its last frame leads into its first."""

import dataclasses

import numpy as np
import pytest

from streets_at_night.config.water_schema import WaterConfig
from streets_at_night.gpu.haze_buffers import pack_haze
from streets_at_night.gpu.video_loop import (
    CityMoment,
    VideoLoop,
    VideoSettings,
    get_duration,
    get_wave_period,
    mix_pictures,
)
from streets_at_night.scene.traffic import TRAFFIC_CLASSES, get_speeds
from streets_at_night.scene.weather_motion import WeatherMoment, WeatherMotion

_PERIOD_S = 20.0
_FPS = 30
_RIGHT = np.array([1.0, 0.0, 0.0])


@pytest.fixture
def config(default_scene_config):
    """Water, clouds, rain, snow and lightning, all on."""
    default_scene_config.water.enabled = True
    default_scene_config.water.loop_s = _PERIOD_S
    weather = default_scene_config.weather
    for part in (weather.rain, weather.snow, weather.clouds, weather.lightning):
        part.enabled = True
    return default_scene_config


@pytest.fixture
def start(config) -> CityMoment:
    """A view that has run for a while, with cars driving and shimmer on."""
    motion = WeatherMotion()
    for _ in range(100):
        motion.advance(config.weather, _RIGHT, 0.37)
    return CityMoment(
        12.3, 45.6, WeatherMoment(motion), np.arange(len(TRAFFIC_CLASSES)) * 100.0, 0.0)


@pytest.fixture
def build_loop(config, start):
    """A function that plans a one-period video with some settings."""

    def build(has_water: bool = True, first: CityMoment = start, **settings) -> VideoLoop:
        """The planned video."""
        return VideoLoop(
            config, VideoSettings(fps=_FPS, **settings), first, _PERIOD_S, np.zeros(2),
            _RIGHT, has_water)

    return build


def test_first_picture_is_the_view(build_loop, start):
    # Act
    pictures = build_loop().get_pictures(0)

    # Assert
    assert len(pictures) == 1
    share, moment = pictures[0]
    assert share == 1.0
    assert (moment.water_s, moment.patch_m) == (start.water_s, start.patch_m)
    np.testing.assert_array_equal(moment.car_travel, start.car_travel)
    np.testing.assert_allclose(moment.weather.motion.clouds, start.weather.motion.clouds)
    assert moment.weather.lightning is None


def test_last_picture_is_one_frame_before_the_first(config, build_loop, start):
    """All of it comes from before the start by then."""
    # Arrange
    loop, step = build_loop(), 1.0 / _FPS

    # Act
    pictures = loop.get_pictures(loop.frame_count - 1)

    # Assert
    assert loop.frame_count == _PERIOD_S * _FPS
    assert [share for share, _ in pictures] == [1.0]
    moment = pictures[0][1]
    np.testing.assert_allclose(
        start.car_travel - moment.car_travel, get_speeds(config.lights.cars) * step)
    assert start.patch_m - moment.patch_m == pytest.approx(config.water.patch_speed * step)
    drift = np.linalg.norm(start.weather.motion.clouds - moment.weather.motion.clouds)
    wind = config.weather.wind
    fastest = wind.speed * (1.0 + wind.gusts) * config.weather.clouds.speed_up * step
    assert 0.0 < drift <= fastest


def test_ripples_and_shimmer_are_back_after_the_last_frame(config, build_loop):
    # Arrange
    loop = build_loop()

    # Act
    first, after = (loop.get_moment(frame, False, False) for frame in (0, loop.frame_count))

    # Assert
    turns = (after.water_s - first.water_s) / config.water.loop_s
    assert turns == pytest.approx(1.0)
    shifts = [
        np.frombuffer(pack_haze(m.haze, 1920, m.shimmer_s), dtype="<f4")[8:].reshape(-1, 4)[:, :2]
        for m in (first, after)]
    away = np.abs(shifts[0] - shifts[1]) % 512.0
    np.testing.assert_allclose(np.minimum(away, 512.0 - away), 0.0, atol=1e-3)


def test_shimmer_keeps_blowing_about_as_fast(config, build_loop):
    """Fitted to the loop, not stopped."""
    # Act
    fitted = build_loop().get_moment(0, False, False).haze

    # Assert: at most half a tile per loop off
    for layer, original in zip(fitted.layers, config.heat_haze.layers, strict=True):
        assert abs(layer.wind_y_pxs - original.wind_y_pxs) <= 256.0 / _PERIOD_S + 1e-9
        assert layer.wind_y_pxs > 0.0


def test_fades_take_their_own_time_and_shares_add_up(build_loop):
    # Arrange: cars fade over 30 frames, clouds over 120
    loop = build_loop(car_fade_s=1.0, cloud_fade_s=4.0)

    # Act
    counts = [len(loop.get_pictures(frame)) for frame in range(loop.frame_count)]
    totals = [
        sum(share for share, _ in loop.get_pictures(frame)) for frame in range(loop.frame_count)]

    # Assert: one picture, then the clouds' fade, then both, then what comes before the start
    assert counts == [1] * 480 + [2] * 90 + [4] * 29 + [1]
    np.testing.assert_allclose(totals, 1.0)


def test_fade_shares_grow_evenly(build_loop):
    # Arrange: only the cars fade
    loop = build_loop(has_water=False, clouds_move=False, car_fade_s=1.0)

    # Act
    shares = [loop.get_pictures(frame)[-1][0] for frame in range(570, 600)]

    # Assert
    np.testing.assert_allclose(shares, np.arange(1, 31) / 30.0)


def test_still_cars_and_clouds_stay_where_the_view_has_them(build_loop, start):
    # Arrange
    loop = build_loop(has_water=False, cars_move=False, clouds_move=False)

    # Act
    pictures = [loop.get_pictures(frame) for frame in (0, 300, loop.frame_count - 1)]

    # Assert
    assert [len(picture) for picture in pictures] == [1, 1, 1]
    for [(_, moment)] in pictures:
        np.testing.assert_array_equal(moment.car_travel, start.car_travel)
        np.testing.assert_array_equal(moment.weather.motion.clouds, start.weather.motion.clouds)
    assert pictures[1][0][1].weather.motion.rain[2] < start.weather.motion.rain[2]


def test_parked_cars_can_drive_in_the_video_or_stay_parked(build_loop, start):
    # Arrange
    parked = dataclasses.replace(start, car_travel=None)

    # Act
    driven = build_loop(first=parked).get_moment(60, False, False)
    still = build_loop(first=parked, cars_move=False).get_moment(60, False, False)

    # Assert
    assert (driven.car_travel > 0.0).all()
    assert still.car_travel is None


def test_fade_longer_than_half_the_video_is_cut_to_half(build_loop):
    loop = build_loop(has_water=False, clouds_move=False, car_fade_s=60.0)
    assert len(loop.get_pictures(299)) == 1
    assert len(loop.get_pictures(300)) == 2


@pytest.mark.parametrize(
    "water, period_s",
    [
        (WaterConfig(enabled=True, loop_s=20.0, speed=2.0), 10.0),
        (WaterConfig(enabled=True, loop_s=20.0, speed=0.0), None),
        (WaterConfig(enabled=False), None),
    ],
    ids=["fast", "held", "off"],
)
def test_get_wave_period_is_the_loop_at_its_speed(water, period_s):
    assert get_wave_period(water) == period_s


def test_get_duration_counts_periods_or_takes_seconds():
    settings = VideoSettings(loops=3, seconds=7.0)
    assert get_duration(settings, 20.0) == 60.0
    assert get_duration(settings, None) == 7.0


def test_mix_pictures_leaves_what_they_share_as_it_is():
    # Arrange: every sRGB value, in four pictures
    image = np.arange(256, dtype=np.uint8).reshape(16, 16)[..., None].repeat(3, axis=2)

    # Act
    mixed = mix_pictures([(0.07, image), (0.13, image), (0.28, image), (0.52, image)])

    # Assert
    np.testing.assert_array_equal(mixed, image)


def test_mix_pictures_mixes_light_not_pixel_values():
    # Arrange
    black, white = np.zeros((1, 1, 3), dtype=np.uint8), np.full((1, 1, 3), 255, dtype=np.uint8)

    # Act
    mixed = mix_pictures([(0.5, black), (0.5, white)])

    # Assert: half the light is sRGB 188
    np.testing.assert_array_equal(mixed, 188)
