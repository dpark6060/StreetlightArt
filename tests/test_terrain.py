# Radical
"""Tests for streets_at_night.models.terrain: heights on the GPU's triangles."""

import numpy as np
import pytest

from streets_at_night.models.terrain import Terrain


@pytest.fixture
def cell() -> Terrain:
    """One 10 m cell: corners (0,0)=0, (10,0)=10, (0,10)=20, (10,10)=60 m."""
    heights = np.array([[0.0, 10.0], [20.0, 60.0]], dtype=np.float32)
    return Terrain((0.0, 0.0), 10.0, heights)


def test_get_heights_grid_points_return_their_heights(cell):
    # Act
    heights = cell.get_heights(np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]]))

    # Assert
    np.testing.assert_allclose(heights, [0.0, 10.0, 20.0, 60.0])


def test_get_heights_lower_triangle_is_plane_through_its_three_corners(cell):
    """Below the (10,0)-(0,10) diagonal the height ignores the (10,10) corner."""
    # Act — (2, 3): 0 + 0.2 * 10 + 0.3 * 20
    height = cell.get_heights(np.array([[2.0, 3.0]]))

    # Assert
    assert height[0] == pytest.approx(8.0)


def test_get_heights_upper_triangle_is_plane_through_its_three_corners(cell):
    """Above the diagonal the height ignores the (0,0) corner, as the GPU mesh does."""
    # Act — (8, 7): 60 + 0.2 * (20 - 60) + 0.3 * (10 - 60)
    height = cell.get_heights(np.array([[8.0, 7.0]]))

    # Assert
    assert height[0] == pytest.approx(37.0)


def test_get_heights_on_the_diagonal_both_triangles_agree(cell):
    # Act — (5, 5) is on the shared edge, halfway between 10 m and 20 m
    height = cell.get_heights(np.array([[5.0, 5.0]]))

    # Assert
    assert height[0] == pytest.approx(15.0)


def test_get_heights_off_grid_takes_nearest_edge(cell):
    # Act
    heights = cell.get_heights(np.array([[-50.0, -50.0], [500.0, 500.0], [5.0, -9.0]]))

    # Assert
    np.testing.assert_allclose(heights, [0.0, 60.0, 5.0])


def test_flat_is_zero_everywhere_over_its_square():
    # Act
    flat = Terrain.flat((-100.0, -200.0), 400.0)

    # Assert
    np.testing.assert_allclose(flat.get_heights(np.array([[0.0, 0.0], [299.0, 199.0]])), 0.0)
    assert (flat.origin, flat.spacing) == ((-100.0, -200.0), 400.0)
    assert flat.max_slope == 0.0


def test_is_flat_only_without_height_differences(cell):
    # Act & Assert
    assert Terrain.flat((0.0, 0.0), 400.0).is_flat is True
    assert cell.is_flat is False


def test_max_slope_is_the_steepest_triangle(cell):
    # Act
    slope = cell.max_slope

    # Assert — upper triangle: (60 - 20) / 10 along x, (60 - 10) / 10 along y
    assert slope == pytest.approx(np.hypot(4.0, 5.0))


def test_get_slopes_around_sees_only_what_is_near():
    # Arrange: flat 10 m cells with one 10 m high point at (50, 50)
    heights = np.zeros((11, 11), dtype=np.float32)
    heights[5, 5] = 10.0
    ground = Terrain((0.0, 0.0), 10.0, heights)
    points = np.array([[52.0, 52.0], [75.0, 52.0], [52.0, 25.0], [95.0, 95.0], [-900.0, 0.0]])

    # Act
    near, wide = ground.get_slopes_around(points, 5.0), ground.get_slopes_around(points, 20.0)

    # Assert: the point's cells reach from 40 to 60
    np.testing.assert_allclose(near, [np.sqrt(2.0), 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(wide, [np.sqrt(2.0), np.sqrt(2.0), np.sqrt(2.0), 0.0, 0.0])


def test_get_slopes_around_a_radius_past_the_grid_is_the_steepest_slope(cell):
    # Act
    slopes = cell.get_slopes_around(np.array([[5.0, 5.0], [900.0, 0.0]]), 1000.0)

    # Assert
    np.testing.assert_allclose(slopes, cell.max_slope)


def test_max_height_is_highest_grid_point(cell):
    # Act & Assert
    assert cell.max_height == 60.0
