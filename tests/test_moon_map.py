# Radical
"""Tests for loading the moon's surface map."""

import numpy as np
from PIL import Image

from streets_at_night.gpu.moon_map import load_moon_mips


def test_load_moon_mips_without_the_file_is_one_white_pixel(tmp_path):
    """Git ignores the map, so a fresh clone draws a plain moon."""
    # Act
    mips = load_moon_mips(tmp_path / "missing.png")

    # Assert
    assert [mip.tolist() for mip in mips] == [[[255]]]


def test_load_moon_mips_halves_down_to_the_average(tmp_path):
    """Each level averages the one before, so a small moon doesn't flicker."""
    # Arrange: left half black, right half white
    pixels = np.zeros((8, 8), dtype=np.uint8)
    pixels[:, 4:] = 255
    path = tmp_path / "map.png"
    Image.fromarray(pixels).save(path)

    # Act
    mips = load_moon_mips(path)

    # Assert
    assert [mip.shape for mip in mips] == [(8, 8), (4, 4), (2, 2), (1, 1)]
    np.testing.assert_array_equal(mips[0], pixels)
    np.testing.assert_array_equal(mips[2], [[0, 255], [0, 255]])
    assert abs(int(mips[3][0, 0]) - 127) <= 1
