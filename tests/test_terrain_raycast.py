# Radical
"""Tests for streets_at_night.rendering.terrain_raycast."""

import numpy as np
import pytest

from streets_at_night.camera.camera import Camera
from streets_at_night.models.terrain import Terrain
from streets_at_night.rendering.terrain_raycast import get_terrain_distances

# Fine enough that every test ray gets a compass direction of its own.
_AZIMUTH_STEP = 1e-3


@pytest.fixture
def camera() -> Camera:
    """A camera 600 m up, 3 km south of the ridge, looking level to the north."""
    return Camera(
        position=np.array([0.0, -3000.0, 600.0]), target=np.array([0.0, 0.0, 600.0]),
        fov_deg=60.0, aspect_ratio=1.5, near=10.0, far=4500.0,
    )


def _get_directions(camera: Camera, points: list[tuple[float, float, float]]) -> np.ndarray:
    """Unit directions from a camera to points.

    Args:
        camera: The camera.
        points: World points in meters.

    Returns:
        (N, 3) directions.
    """
    offsets = np.array(points) - camera.position
    return offsets / np.linalg.norm(offsets, axis=1, keepdims=True)


def test_get_terrain_distances_reach_visible_ground_points(ridge_terrain, camera):
    """Rays aimed at ground in plain view stop exactly there: plain, slope, near the crest."""
    # Arrange — heights from the fixture: 100 m plain, 300 m halfway up, 460 m near the top
    points = [(0.0, -2000.0, 100.0), (300.0, -500.0, 300.0), (-700.0, -100.0, 460.0)]
    directions = _get_directions(camera, points)

    # Act
    distances = get_terrain_distances(ridge_terrain, camera, directions, _AZIMUTH_STEP)

    # Assert
    expected = np.linalg.norm(np.array(points) - camera.position, axis=1)
    np.testing.assert_allclose(distances, expected, rtol=1e-3)


def test_get_terrain_distances_ground_behind_ridge_stops_at_ridge(ridge_terrain, camera):
    # Arrange — the plain 1.4 km past the crest is hidden by it
    target = (0.0, 1400.0, 100.0)
    directions = _get_directions(camera, [target])

    # Act
    distance = get_terrain_distances(ridge_terrain, camera, directions, _AZIMUTH_STEP)[0]

    # Assert — it stops on the slope facing the camera
    hit = camera.position + directions[0] * distance
    assert -1000.0 < hit[1] < 0.0
    assert hit[2] == pytest.approx(ridge_terrain.get_heights(hit[None, :2])[0], abs=0.5)


def test_get_terrain_distances_straight_down_is_height_above_ground(ridge_terrain):
    """A vertical ray has no compass direction and an endless slope."""
    # Arrange
    camera = Camera(
        position=np.array([0.0, -3000.0, 600.0]), target=np.array([0.0, -2999.0, 0.0]),
        fov_deg=60.0, aspect_ratio=1.5, near=10.0, far=4500.0,
    )

    # Act
    distances = get_terrain_distances(
        ridge_terrain, camera, np.array([[0.0, 0.0, -1.0]]), _AZIMUTH_STEP
    )

    # Assert
    assert distances[0] == pytest.approx(500.0)


def test_get_terrain_distances_above_hills_and_past_far_plane_miss(ridge_terrain, camera):
    """Over the crest, and ground 4.9 km ahead with the far plane at 4.5 km."""
    # Arrange — high enough that the ridge doesn't hide the ground past it
    camera.position[2] = 1500.0
    directions = _get_directions(camera, [(0.0, 0.0, 1600.0), (0.0, 1900.0, 100.0)])

    # Act
    distances = get_terrain_distances(ridge_terrain, camera, directions, _AZIMUTH_STEP)

    # Assert
    assert np.isinf(distances).all()


def test_get_terrain_distances_past_grid_edge_miss(camera):
    """Nothing is drawn off the grid, even within the far plane."""
    # Arrange — ground ends 1 km ahead of the camera
    small = Terrain((-1000.0, -4000.0), 1000.0, np.zeros((3, 3), dtype=np.float32))
    directions = _get_directions(camera, [(0.0, -2500.0, 0.0), (0.0, -1000.0, 0.0)])

    # Act
    distances = get_terrain_distances(small, camera, directions, _AZIMUTH_STEP)

    # Assert
    assert np.isfinite(distances).tolist() == [True, False]


def test_get_terrain_distances_eye_just_inside_hill_sees_out(ridge_terrain):
    """The near plane cuts away the hillside around a shallowly buried eye."""
    # Arrange — 4 m under the south slope, looking down at the plain
    camera = Camera(
        position=np.array([0.0, -500.0, 296.0]), target=np.array([0.0, -2500.0, 100.0]),
        fov_deg=60.0, aspect_ratio=1.5, near=100.0, far=4500.0,
    )
    level = np.array([[0.0, -1.0, 0.0]])

    # Act
    distance = get_terrain_distances(ridge_terrain, camera, level, _AZIMUTH_STEP)[0]

    # Assert — the slope falls away faster than the ray, which meets no ground
    assert np.isinf(distance)
