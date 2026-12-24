# Radical
"""Unit tests for streets_at_night.rendering.render_utils module."""

from unittest import mock

import numpy as np
import pytest

from streets_at_night.camera.camera import Camera
from streets_at_night.rendering.render_utils import (
    apply_brightness_falloff,
    camera_distance,
    compute_focal_length,
    compute_horizon_y,
    extract_positions,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_camera():
    """Return a mock Camera with known position and far distance."""
    camera = mock.MagicMock()
    camera.position = np.array([0.0, 0.0, 500.0])
    camera.far = 10000.0
    camera.fov_deg = 60.0
    camera.get_forward.return_value = np.array([0.0, 1.0, 0.0])
    return camera


# ---------------------------------------------------------------------------
# compute_horizon_y
# ---------------------------------------------------------------------------


def _get_horizon_y(tilt_deg, height=400):
    """Horizon row of a 60 degree camera 1.5 km up, tilted up (+) or down (-), facing south."""
    tilt = np.radians(tilt_deg)
    position = np.array([0.0, 0.0, 1500.0])
    camera = Camera(
        position=position, target=position + 1000 * np.array([0.0, -np.cos(tilt), np.sin(tilt)]),
        fov_deg=60.0, aspect_ratio=1.5, near=5.0, far=60000.0,
    )
    return compute_horizon_y(
        camera, camera.get_view_matrix(), camera.get_projection_matrix(), 600, height
    )


def test_compute_horizon_y_level_camera_is_just_below_the_middle():
    assert 200 <= _get_horizon_y(0.0) <= 215


@pytest.mark.parametrize("tilt_deg", [-35.0, -50.0, -75.0, -89.0])
def test_compute_horizon_y_looking_down_is_above_the_image(tilt_deg):
    """The glow band sits on this row, so it must not fall back into the picture."""
    assert _get_horizon_y(tilt_deg) < 0


def test_compute_horizon_y_moves_off_the_top_without_a_jump():
    rows = [_get_horizon_y(tilt) for tilt in np.arange(-20.0, -40.0, -0.5)]

    assert rows == sorted(rows, reverse=True)
    assert max(-np.diff(rows)) < 10


@pytest.mark.parametrize("tilt_deg", [40.0, 88.0])
def test_compute_horizon_y_looking_up_is_below_the_image(tilt_deg):
    assert _get_horizon_y(tilt_deg) > 400


# ---------------------------------------------------------------------------
# extract_positions — stacks light positions
# ---------------------------------------------------------------------------


def test_extract_positions_returns_correct_shape():
    # Arrange
    mock_lights = [mock.MagicMock(), mock.MagicMock()]
    mock_lights[0].position = np.array([1.0, 2.0, 3.0])
    mock_lights[1].position = np.array([4.0, 5.0, 6.0])

    # Act
    result = extract_positions(mock_lights)

    # Assert
    assert result.shape == (2, 3)
    assert result[0, 0] == 1.0
    assert result[1, 2] == 6.0


def test_extract_positions_empty_list_returns_empty_array():
    # Act
    result = extract_positions([])

    # Assert — empty input produces an empty array with zero elements
    assert result.size == 0


# ---------------------------------------------------------------------------
# camera_distance — Euclidean distance clamped to at least 1.0
# ---------------------------------------------------------------------------


def test_camera_distance_returns_euclidean_distance():
    # Arrange
    light_pos = np.array([3.0, 4.0, 0.0])
    cam_pos = np.array([0.0, 0.0, 0.0])

    # Act
    result = camera_distance(light_pos, cam_pos)

    # Assert
    assert abs(result - 5.0) < 1e-6


def test_camera_distance_clamps_to_minimum_of_one():
    # Arrange — same position: distance would be 0
    pos = np.array([1.0, 1.0, 1.0])

    # Act
    result = camera_distance(pos, pos)

    # Assert
    assert result == 1.0


# ---------------------------------------------------------------------------
# compute_focal_length — derived from FOV and screen width
# ---------------------------------------------------------------------------


def test_compute_focal_length_90_degree_fov_equals_half_width(mock_camera):
    # Arrange — tan(45deg) = 1.0, so focal_length = width / (2 * 1.0) = width / 2
    mock_camera.fov_deg = 90.0

    # Act
    result = compute_focal_length(mock_camera, 640)

    # Assert
    assert abs(result - 320.0) < 1e-6


def test_compute_focal_length_scales_with_width(mock_camera):
    # Arrange
    mock_camera.fov_deg = 60.0

    # Act
    result_640 = compute_focal_length(mock_camera, 640)
    result_1280 = compute_focal_length(mock_camera, 1280)

    # Assert — doubling width doubles focal length
    assert abs(result_1280 - 2.0 * result_640) < 1e-6


# ---------------------------------------------------------------------------
# apply_brightness_falloff — exponential attenuation
# ---------------------------------------------------------------------------


def test_apply_brightness_falloff_returns_input_at_zero_distance():
    # At distance 0, falloff = exp(0) = 1.0, so result == brightness
    result = apply_brightness_falloff(1.0, 0.0, 1000.0)
    assert abs(result - 1.0) < 1e-6


def test_apply_brightness_falloff_decays_with_distance():
    # At distance = falloff_distance, exp(-1) ≈ 0.368
    result = apply_brightness_falloff(1.0, 1000.0, 1000.0)
    import math
    assert abs(result - math.exp(-1.0)) < 1e-6
