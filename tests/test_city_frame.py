# Radical
"""Tests for streets_at_night.gpu.city_frame."""

import numpy as np
import pytest

from streets_at_night.camera.camera import Camera
from streets_at_night.gpu.city_frame import get_reversed_view_projection
from streets_at_night.gpu.gpu_scene import webgpu_view_projection


@pytest.fixture
def camera() -> Camera:
    """A camera at the origin looking north with a 1 m near plane and 60 km far plane."""
    return Camera(
        position=np.zeros(3), target=np.array([0.0, 1000.0, 0.0]),
        fov_deg=60.0, aspect_ratio=1.5, near=1.0, far=60000.0,
    )


def _project(matrix: np.ndarray, point: tuple[float, float, float]) -> np.ndarray:
    """Normalized device coordinates of a point.

    Args:
        matrix: (4, 4) view-projection matrix.
        point: World point in meters.

    Returns:
        (3,) x, y and depth.
    """
    clip = matrix @ np.array([*point, 1.0])
    return clip[:3] / clip[3]


def test_get_reversed_view_projection_depth_runs_from_near_one_to_far_zero(camera):
    # Act
    matrix = get_reversed_view_projection(camera)

    # Assert
    assert _project(matrix, (0.0, 1.0, 0.0))[2] == pytest.approx(1.0)
    assert _project(matrix, (0.0, 60000.0, 0.0))[2] == pytest.approx(0.0, abs=1e-12)


def test_get_reversed_view_projection_keeps_screen_position(camera):
    """Only depth is reversed; everything stays on the pixel standard depth puts it on."""
    # Arrange
    point = (120.0, 900.0, -75.0)

    # Act
    reversed_xy = _project(get_reversed_view_projection(camera), point)[:2]

    # Assert
    standard_xy = _project(webgpu_view_projection(camera).astype(np.float64), point)[:2]
    np.testing.assert_allclose(reversed_xy, standard_xy, atol=1e-6)


def test_get_reversed_view_projection_separates_far_depths_in_float32(camera):
    """10 cm apart at 10 km stays apart as the GPU's float32 depth, with near at 1 m."""
    # Act
    matrix = get_reversed_view_projection(camera)
    nearer = np.float32(_project(matrix, (0.0, 10000.0, 0.0))[2])
    farther = np.float32(_project(matrix, (0.0, 10000.1, 0.0))[2])

    # Assert
    assert nearer > farther
