# Radical
"""Tests for how far clouds, rain and snow have moved."""

import numpy as np
import pytest

from streets_at_night.config.weather_schema import RainConfig, WeatherConfig
from streets_at_night.scene.weather_motion import (
    WeatherMotion,
    get_fall_way,
    get_gust,
    get_looped_motion,
)

_RIGHT = np.array([1.0, 0.0, 0.0])


@pytest.mark.parametrize(
    "from_deg, toward",
    [(0.0, (0.0, -1.0)), (90.0, (-1.0, 0.0)), (270.0, (1.0, 0.0))],
    ids=["north", "east", "west"],
)
def test_advance_clouds_drift_away_from_where_the_wind_comes_from(from_deg, toward):
    # Arrange
    config, motion = WeatherConfig(), WeatherMotion()
    config.wind.speed, config.wind.from_deg, config.wind.gusts = 5.0, from_deg, 0.0
    config.clouds.speed_up = 20.0

    # Act
    motion.advance(config, _RIGHT, 0.5)

    # Assert
    np.testing.assert_allclose(motion.clouds, np.array(toward) * 50.0, atol=1e-9)


def test_get_gust_stays_within_one():
    gusts = [get_gust(s) for s in np.linspace(0.0, 600.0, 2000)]
    assert -1.0 <= min(gusts) < -0.8
    assert 0.8 < max(gusts) <= 1.0


@pytest.mark.parametrize(
    "direction, way",
    [
        (0.0, (0.0, 0.0, -10.0)), (180.0, (10.0, 0.0, 0.0)), (-180.0, (-10.0, 0.0, 0.0)),
        (90.0, (np.sqrt(50.0), 0.0, -np.sqrt(50.0))),
    ],
    ids=["down", "right", "left", "between"],
)
def test_get_fall_way_turns_from_down_to_the_sides_at_the_same_speed(direction, way):
    config = RainConfig(speed=10.0, direction=direction)
    np.testing.assert_allclose(get_fall_way(config, _RIGHT, 1.0, 1.0), way, atol=1e-9)


def test_advance_changed_speed_moves_on_from_where_things_are():
    """Speed times time would throw every drop to another place."""
    # Arrange
    config, motion = WeatherConfig(), WeatherMotion()
    config.rain.speed = 7.0
    motion.advance(config, _RIGHT, 100.0)

    # Act
    config.rain.speed = 14.0
    motion.advance(config, _RIGHT, 0.1)

    # Assert
    np.testing.assert_allclose(motion.rain, (0.0, 0.0, -700.0 - 1.4), atol=1e-9)


def test_advance_turned_view_moves_on_from_where_things_are():
    # Arrange
    config, motion = WeatherConfig(), WeatherMotion()
    config.wind.gusts, config.snow.speed, config.snow.direction = 0.0, 2.0, 180.0

    # Act
    motion.advance(config, _RIGHT, 10.0)
    motion.advance(config, np.array([0.0, 1.0, 0.0]), 1.0)

    # Assert
    np.testing.assert_allclose(motion.snow, (20.0, 2.0, 0.0), atol=1e-9)


@pytest.mark.parametrize("loop_s", [4.0, 20.0, 60.0])
def test_get_looped_motion_gusts_repeat_and_push_the_rain(loop_s):
    """The rain's velocity is the one its streaks show, at every moment and one loop later."""
    # Arrange
    config, start = WeatherConfig(), WeatherMotion(seconds=33.0, rain=np.array([5.0, 6.0, 7.0]))
    config.wind.gusts, config.rain.direction, config.snow.direction = 1.0, 70.0, -120.0
    tick = 1e-4

    for elapsed in np.linspace(-loop_s, loop_s, 9):
        # Act
        now, soon, later = (
            get_looped_motion(config, _RIGHT, start, seconds, loop_s)
            for seconds in (elapsed, elapsed + tick, elapsed + loop_s))

        # Assert
        velocity = get_fall_way(config.rain, _RIGHT, 1.0, 1.0 + now.gust)
        np.testing.assert_allclose((soon.rain - now.rain) / tick, velocity, atol=2e-3)
        assert later.gust == pytest.approx(now.gust)
        np.testing.assert_allclose(later.rain - now.rain, now.loop.rain, atol=1e-9)
        np.testing.assert_allclose(later.snow - now.snow, now.loop.snow, atol=1e-9)


def test_get_looped_motion_starts_where_the_weather_is():
    # Arrange
    config, start = WeatherConfig(), WeatherMotion()
    config.rain.direction = 45.0
    for _ in range(40):
        start.advance(config, _RIGHT, 0.3)

    # Act
    first = get_looped_motion(config, _RIGHT, start, 0.0, 20.0)

    # Assert
    np.testing.assert_allclose(first.clouds, start.clouds)
    np.testing.assert_allclose(first.rain, start.rain)
    np.testing.assert_allclose(first.snow, start.snow)
    assert first.gust == pytest.approx(start.gust)
