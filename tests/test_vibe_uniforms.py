# Radical
"""Tests for packing a vibe's settings for the shader."""

import math

import numpy as np
import pytest

from streets_at_night.camera.camera import Camera
from streets_at_night.config.vibes import CYBERPUNK, VAPORWAVE
from streets_at_night.gpu.vibe_uniforms import VIBE_BLOCK, pack_vibe

_NORTH = (0.0, 3000.0, 0.0)


@pytest.fixture
def vaporwave():
    """Vaporwave's starting settings, which open on day."""
    return VAPORWAVE.build_config()


def _pack(target, config):
    """The packed settings for a camera 1 km up at the origin.

    Args:
        target: Point the camera looks at (east, north, up).
        config: The vibe's settings.

    Returns:
        Each member of the shader's block, by name.
    """
    camera = Camera(
        position=np.array([0.0, 0.0, 1000.0]), target=np.array(target), fov_deg=60.0,
        aspect_ratio=1.5, near=1.0, far=5000.0,
    )
    return VIBE_BLOCK.unpack(pack_vibe(camera, config))


@pytest.mark.parametrize(
    "target, compass",
    [((3000.0, 0.0, 0.0), (1.0, 0.0)), ((-300.0, -400.0, 900.0), (-0.6, -0.8)),
     ((0.0, 0.0, 0.0), (0.0, 1.0))],
    ids=["east", "southwest", "straight_down_is_north"],
)
def test_pack_vibe_sun_stands_on_the_horizon_where_the_camera_faces(vaporwave, target, compass):
    """Vaporwave's sun is cut by the horizon, whichever way the config camera points."""
    # Act
    east, north, up, radius = _pack(target, vaporwave)["disc"]

    # Assert: a unit direction whose disc crosses the horizon
    assert math.hypot(east, north, up) == pytest.approx(1.0)
    np.testing.assert_allclose(np.array([east, north]) / math.hypot(east, north), compass, atol=1e-6)
    assert radius == pytest.approx(math.radians(vaporwave.day.sun.radius_deg))
    assert 0.0 < math.asin(up) < radius


def test_pack_vibe_position_sliders_move_the_disc_right_and_up(vaporwave):
    """90 degrees to the right of north is east."""
    # Arrange
    vaporwave.day.sun.side_deg, vaporwave.day.sun.height_deg = 90.0, 30.0

    # Act
    disc = _pack(_NORTH, vaporwave)["disc"]

    # Assert
    np.testing.assert_allclose(disc[:3], [math.cos(math.radians(30.0)), 0.0, 0.5], atol=1e-6)


def test_pack_vibe_colors_are_srgb_shares(vaporwave):
    # Arrange
    vaporwave.lights.shadow, vaporwave.windows.fourth = "#FF0000", "#0000FF"
    vaporwave.lights.outline = "#00FF00"

    # Act
    packed = _pack(_NORTH, vaporwave)

    # Assert
    np.testing.assert_allclose(packed["shadow"], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(packed["outline"], [0.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(packed["window_colors"][3], [0.0, 0.0, 1.0, 0.0])


@pytest.mark.parametrize("is_night", [False, True], ids=["day", "night"])
def test_pack_vibe_other_time_of_day_has_no_effect(vaporwave, is_night):
    """Tuning the night must never change a day picture, or the other way round."""
    # Arrange
    vaporwave.is_night = is_night
    before = _pack(_NORTH, vaporwave)
    hidden = vaporwave.day if is_night else vaporwave.night
    hidden.sky.horizon, hidden.haze.near_color = "#123456", "#654321"
    hidden.sky.stars, hidden.haze.amount = 19.0, 0.11
    hidden.disc.side_deg, hidden.disc.glow_color = 77.0, "#0F0F0F"

    # Act
    after = _pack(_NORTH, vaporwave)

    # Assert
    for name, values in before.items():
        np.testing.assert_array_equal(values, after[name])


def test_pack_vibe_night_draws_the_moon_and_its_sky(vaporwave):
    """The switch swaps the disc, sky and haze together."""
    # Arrange
    vaporwave.is_night = True
    vaporwave.night.moon.tint, vaporwave.night.sky.horizon = "#00FF00", "#0000FF"
    vaporwave.night.haze.amount = 0.25

    # Act
    packed = _pack(_NORTH, vaporwave)

    # Assert
    assert packed["moon"][0] == 1.0
    assert packed["haze"][0] == 0.25
    np.testing.assert_allclose(packed["sky"][0], [0.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(packed["disc_face"], [[0.0, 1.0, 0.0, 0.0]] * 3)


@pytest.mark.parametrize(
    "phase, share", [(0.0, 0.0), (0.25, 0.5), (0.5, 1.0), (0.75, 0.5), (1.0, 0.0)],
)
def test_pack_vibe_moon_glow_follows_its_phase(vaporwave, phase, share):
    """A new moon has no glow, which would otherwise ring an unlit disc."""
    # Arrange
    vaporwave.is_night = True
    vaporwave.night.moon.phase, vaporwave.night.moon.glow = phase, 0.8
    vaporwave.night.moon.surface = 0.6

    # Act
    packed = _pack(_NORTH, vaporwave)

    # Assert
    assert packed["haze"][3] == pytest.approx(0.8 * share, abs=1e-6)
    assert packed["moon"][1] == pytest.approx(math.tau * phase)
    assert packed["moon"][2] == pytest.approx(0.6)


def test_pack_vibe_haze_amount_scales_what_haze_does_to_the_disc(vaporwave):
    """Without haze, nothing can hide the sun or catch its light."""
    # Arrange
    vaporwave.day.haze.disc_share, vaporwave.day.haze.amount = 0.5, 0.6

    # Act
    share = _pack(_NORTH, vaporwave)["extra"][3]

    # Assert
    assert share == pytest.approx(0.3)


def test_pack_vibe_neon_windows_only_in_cyberpunk(vaporwave):
    """Vaporwave's windows keep the light filter's colors."""
    # Act
    shares = [
        _pack(_NORTH, config)["extra"][1] for config in (vaporwave, CYBERPUNK.build_config())]

    # Assert
    assert shares == [0.0, 0.5]
