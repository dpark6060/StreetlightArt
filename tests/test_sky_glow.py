# Radical
"""Tests for the city's light on the underside of the clouds."""

import numpy as np
import pytest

from streets_at_night.gpu.sky_glow import GLOW_CELLS, SkyGlow


@pytest.fixture
def glow() -> SkyGlow:
    """One red lamp, and a dark one 10 km away to give the city its size."""
    places = np.array([[0.0, 0.0], [10_000.0, 0.0]])
    return SkyGlow(places, np.array([[100.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))


def test_get_map_is_brightest_over_the_lamp_in_its_color(glow):
    # Act
    light = glow.get_map(500.0)

    # Assert
    row, column = np.unravel_index(light[:, :, 0].argmax(), light.shape[:2])
    cell = glow.side_m / GLOW_CELLS
    place = glow.corner + (np.array([column, row]) + 0.5) * cell
    np.testing.assert_allclose(place, [0.0, 0.0], atol=cell)
    assert light[:, :, 1:3].max() < 1e-3 * light[:, :, 0].max()


def test_get_map_higher_clouds_catch_a_wider_dimmer_patch(glow):
    # Act
    low, high = (glow.get_map(height)[:, :, 0].astype(float) for height in (500.0, 2000.0))

    # Assert
    assert low.max() > 4.0 * high.max()
    assert np.mean(low > low.max() / 2) < np.mean(high > high.max() / 2)


def test_get_map_same_height_is_not_worked_out_again(glow):
    """The renderer uploads it only when it is another array."""
    assert glow.get_map(800.0) is glow.get_map(800.0)


def test_city_without_lamps_is_dark():
    assert SkyGlow(np.zeros((0, 2)), np.zeros((0, 3))).get_map(500.0).max() == 0.0
