# Radical
"""Tests for what rain and snow hand to the GPU."""

import numpy as np
import pytest

from streets_at_night.camera.camera import Camera
from streets_at_night.config.weather_schema import WeatherConfig
from streets_at_night.gpu.precipitation import FALL_BLOCK, PRECIPITATION, WRAP_STEPS, Rain
from streets_at_night.scene.weather_motion import WeatherMotion


@pytest.fixture
def weather() -> WeatherConfig:
    """Rain and snow in still air."""
    config = WeatherConfig()
    config.rain.enabled = config.snow.enabled = True
    config.wind.speed = 0.0
    return config


def _build_camera(east: float) -> Camera:
    """A view north from a place, 300 m up."""
    return Camera(
        position=np.array([east, 0.0, 300.0]), target=np.array([east, 100.0, 300.0]), fov_deg=60.0,
        aspect_ratio=16 / 9, near=1.0, far=5000.0)


@pytest.mark.parametrize("kind", PRECIPITATION, ids=lambda kind: kind.name)
def test_build_draw_amount_sets_the_count_and_off_draws_nothing(weather, kind):
    # Act
    kind.get_config(weather).amount = 0.25
    some = kind.build_draw(weather, WeatherMotion(), _build_camera(0.0), 1000.0)
    kind.get_config(weather).amount = 0.0
    none = kind.build_draw(weather, WeatherMotion(), _build_camera(0.0), 1000.0)
    kind.get_config(weather).amount = 1.0
    kind.get_config(weather).enabled = False
    off = kind.build_draw(weather, WeatherMotion(), _build_camera(0.0), 1000.0)

    # Assert
    assert some.count == kind.max_count // 4
    assert none is None and off is None


def test_build_draw_moving_camera_leaves_drops_where_they_are(weather):
    """A drop's place depends on the box's middle only through a wrap by the box's side."""
    # Arrange
    rain, random = Rain(), np.random.default_rng(1).random((500, 3))

    # Act: as particle_place in city_fall.wgsl
    places = []
    for east in (0.0, 3.0):
        draw = rain.build_draw(weather, WeatherMotion(), _build_camera(east), 1000.0)
        values = FALL_BLOCK.unpack(draw.uniforms)
        center, side = values["center"][:3], values["center"][3]
        offsets = (random - values["place"][:3] + 0.5) % 1.0 - 0.5
        places.append(center + offsets * side)

    # Assert: the drops in both boxes are in the same place
    same = np.abs(places[0] - places[1]).max(axis=1) < 1e-3
    assert np.mean(same) == pytest.approx(1.0 - 3.0 / rain.box_m, abs=0.05)


def test_build_draw_fallen_distance_wraps_without_a_jump(weather):
    """Every drop's speed is a whole step of 1 / WRAP_STEPS, so all are back where they were."""
    # Arrange
    rain = Rain()
    wrap = WRAP_STEPS * rain.box_m

    # Act
    draws = [
        rain.build_draw(weather, WeatherMotion(rain_fallen=fallen), _build_camera(0.0), 1000.0)
        for fallen in (5.0, 5.0 + wrap)]

    # Assert
    assert draws[0] == draws[1]
