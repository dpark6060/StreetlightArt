# Radical
"""Tests for the live view's weather clock and its thunder."""

from unittest import mock

import numpy as np
import pytest

from streets_at_night.camera.camera import Camera
from streets_at_night.config.weather_schema import WeatherConfig
from streets_at_night.gpu.live_weather import LiveWeather
from streets_at_night.scene.storm import Flash

_MODULE = "streets_at_night.gpu.live_weather"


@pytest.fixture
def mock_thunder():
    """Patch the thunder so no test makes a sound."""
    with mock.patch(f"{_MODULE}.ThunderPlayer", autospec=True) as mock_class:
        yield mock_class.return_value


@pytest.fixture
def camera() -> Camera:
    """A view north from the origin."""
    return Camera(
        position=np.array([0.0, 0.0, 100.0]), target=np.array([0.0, 1000.0, 100.0]), fov_deg=60.0,
        aspect_ratio=16 / 9, near=1.0, far=5000.0)


def test_advance_a_stall_counts_as_a_tenth_of_a_second(mock_thunder, camera):
    # Act
    with mock.patch(f"{_MODULE}.time.perf_counter", side_effect=[0.0, 0.02, 90.0]):
        weather = LiveWeather(1, np.zeros(2))
        soon = weather.advance(WeatherConfig(), camera).motion.seconds
        stalled = weather.advance(WeatherConfig(), camera).motion.seconds

    # Assert
    assert soon == pytest.approx(0.02)
    assert stalled == pytest.approx(0.12)


def test_advance_new_flash_is_heard_from_its_side(mock_thunder, camera):
    """East is right of a view north."""
    # Arrange
    weather = LiveWeather(1, np.zeros(2))
    flash = Flash((3000.0, 0.0), ((0.0, 1.0),), 0.0, 0.07, None)

    # Act
    with mock.patch.object(weather._storm, "advance", autospec=True, return_value=flash):
        weather.advance(WeatherConfig(), camera)

    # Assert
    distance, pan = mock_thunder.add_flash.call_args.args
    assert distance == pytest.approx(3000.0)
    assert pan == pytest.approx(0.8)
