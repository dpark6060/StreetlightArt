# Radical
"""Tests for how far wind, clouds, rain and snow have moved."""

import numpy as np
import pytest

from streets_at_night.config.weather_schema import WeatherConfig, WindConfig
from streets_at_night.scene.weather_motion import WeatherMotion, get_wind


@pytest.mark.parametrize(
    "from_deg, toward",
    [(0.0, (0.0, -1.0)), (90.0, (-1.0, 0.0)), (270.0, (1.0, 0.0))],
    ids=["north", "east", "west"],
)
def test_get_wind_blows_away_from_where_it_comes_from(from_deg, toward):
    wind = WindConfig(speed=5.0, from_deg=from_deg, gusts=0.0)
    np.testing.assert_allclose(get_wind(wind, 12.0), np.array(toward) * 5.0, atol=1e-9)


def test_get_wind_gusts_stay_within_their_share():
    # Arrange
    wind = WindConfig(speed=10.0, gusts=0.5)

    # Act
    speeds = [np.linalg.norm(get_wind(wind, s)) for s in np.linspace(0.0, 600.0, 2000)]

    # Assert
    assert 5.0 <= min(speeds) < 6.0
    assert 14.0 < max(speeds) <= 15.0


def test_advance_changed_speed_moves_on_from_where_things_are():
    """Speed times time would throw every drop to another place."""
    # Arrange
    config, motion = WeatherConfig(), WeatherMotion()
    config.rain.fall_speed = 7.0
    motion.advance(config, 100.0)

    # Act
    config.rain.fall_speed = 14.0
    motion.advance(config, 0.1)

    # Assert
    assert motion.rain_fallen == pytest.approx(700.0 + 1.4)


def test_advance_clouds_drift_faster_than_the_air_by_the_time_lapse():
    # Arrange
    config, motion = WeatherConfig(), WeatherMotion()
    config.clouds.speed_up = 20.0

    # Act
    motion.advance(config, 0.5)

    # Assert
    np.testing.assert_allclose(motion.clouds, 20.0 * motion.air)
    assert np.linalg.norm(motion.air) > 0.0
