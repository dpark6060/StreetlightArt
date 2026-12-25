# Radical
"""Tests for the stored light that windows cast on their walls."""

import numpy as np

from streets_at_night.gpu.city_buffers import WALL_FLOATS
from streets_at_night.gpu.window_buffers import WINDOW_BUILDING_FLOATS
from streets_at_night.gpu.window_glow import get_first_cells


def _walls(lengths, buildings):
    """Wall records with just a length and a building."""
    walls = np.zeros((len(lengths), WALL_FLOATS), dtype=np.float32)
    walls[:, 3] = lengths
    walls[:, 4] = np.array(buildings, dtype=np.uint32).view(np.float32)
    return walls


def _windows(rows, pitch, margin):
    """One building's window record with just what its grid needs."""
    record = np.zeros(WINDOW_BUILDING_FLOATS, dtype=np.float32)
    record[[2, 3, 6]] = rows, pitch, margin
    return record


def test_get_first_cells_packs_walls_one_after_another():
    # Arrange: 4 x 2 cells, none (too short), 2 x 3 cells
    buildings = np.stack([_windows(2, 2.0, 1.0), _windows(3, 4.0, 0.5)])
    walls = _walls([10.5, 1.5, 9.5], [0, 0, 1])

    # Act
    first, count = get_first_cells(walls, buildings)

    # Assert
    assert first.dtype == np.uint32
    np.testing.assert_array_equal(first, [0, 8, 8])
    assert count == 14


def test_get_first_cells_keeps_room_for_a_column_that_just_fits():
    """float32 rounding may leave 2.9999998 columns here and 3 in the shader."""
    # Arrange
    walls = _walls([np.nextafter(np.float32(8.8), np.float32(0.0))], [0])

    # Act
    _, count = get_first_cells(walls, _windows(1, 2.4, 0.8)[None])

    # Assert
    assert count == 3


def test_get_first_cells_without_buildings_has_no_cells():
    """The placeholder records of a scene without buildings are all zero."""
    # Act
    _, count = get_first_cells(
        np.zeros((1, WALL_FLOATS), np.float32), np.zeros((1, WINDOW_BUILDING_FLOATS), np.float32))

    # Assert
    assert count == 0
