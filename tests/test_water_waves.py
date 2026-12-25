# Radical
"""The ripple tile: looping, and its strength at every size."""

import numpy as np
import pytest

from streets_at_night.gpu.water_waves import TILE, WaveTile


@pytest.fixture(scope="module")
def tile() -> WaveTile:
    """The ripples."""
    return WaveTile()


def test_get_levels_repeats_after_the_loop_and_moves_in_between(tile):
    # Act
    start, later, end = [tile.get_levels(time_s, 1.5, 20.0)[0] for time_s in (0.0, 7.0, 20.0)]

    # Assert
    np.testing.assert_array_equal(start, end)
    assert np.abs(later - start).max() > 0.5


def test_get_levels_changes_little_from_frame_to_frame(tile):
    # Act
    first, second = [tile.get_levels(time_s, 1.5, 20.0)[0][..., :2] for time_s in (5.0, 5.0 + 1 / 60)]

    # Assert: ripples have a mean square slope of 1
    assert np.sqrt(np.mean((first.astype(float) - second) ** 2)) < 0.2


def test_get_levels_patches_stay_while_the_ripples_move(tile):
    # Act
    start, later = [tile.get_levels(time_s, 1.5, 20.0)[0] for time_s in (0.0, 7.0)]

    # Assert
    np.testing.assert_array_equal(later[..., 3], start[..., 3])
    np.testing.assert_array_equal(start[..., 3], start[..., 0])


def test_get_levels_long_ripples_in_a_short_loop_still_move(tile):
    # Act: a 200 m ripple takes 11 s to pass
    start, later = [tile.get_levels(time_s, 200.0, 4.0)[0] for time_s in (0.0, 1.0)]

    # Assert
    assert np.abs(later[..., 0] - start[..., 0]).max() > 0.5


def test_get_levels_halves_down_to_one_texel_and_keeps_the_strength(tile):
    # Act
    levels = tile.get_levels(3.0, 1.5, 20.0)

    # Assert
    assert [len(level) for level in levels] == [TILE >> i for i in range(9)]
    assert all(level.shape == (len(level), len(level), 4) for level in levels)
    for level in levels:
        assert level[..., 2].astype(float).mean() == pytest.approx(1.0, abs=0.1)
