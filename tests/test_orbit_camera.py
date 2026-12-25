# Radical
"""Tests for streets_at_night.gpu.orbit_camera."""

import numpy as np
import pytest

from streets_at_night.camera.camera import Camera
from streets_at_night.gpu.orbit_camera import MIN_HEIGHT_M, OrbitCamera
from streets_at_night.models.terrain import Terrain


@pytest.fixture
def orbit() -> OrbitCamera:
    """Return an orbit camera at a known pose."""
    return OrbitCamera(pivot=np.array([0.0, 0.0, 0.0]), yaw_deg=0.0, pitch_deg=30.0, distance=10.0)


def test_eye_position_distance_matches_orbit_distance(orbit):
    # Act
    eye = orbit.eye_position()

    # Assert
    assert np.linalg.norm(eye - orbit.pivot) == pytest.approx(10.0)


def test_eye_position_yaw_zero_is_east_of_pivot(orbit):
    # Act
    eye = orbit.eye_position()

    # Assert
    assert eye[0] > 0.0
    assert eye[1] == pytest.approx(0.0)
    assert eye[2] == pytest.approx(10.0 * np.sin(np.radians(30.0)))


def test_rotate_pitch_clamped_above_horizon(orbit):
    # Act
    orbit.rotate(0.0, -10000.0)

    # Assert
    assert orbit.pitch_deg == pytest.approx(2.0)


def test_rotate_pitch_clamped_below_straight_down(orbit):
    # Act
    orbit.rotate(0.0, 10000.0)

    # Assert
    assert orbit.pitch_deg == pytest.approx(89.0)


def test_pan_keeps_pivot_on_ground(orbit):
    # Act
    orbit.pan(120.0, -45.0, 1000)

    # Assert
    assert orbit.pivot[2] == 0.0


def test_pan_drag_right_moves_pivot_against_camera_right(orbit):
    # Arrange
    right = orbit.to_camera(1.5).get_right()

    # Act
    orbit.pan(100.0, 0.0, 1000)

    # Assert — scene follows the mouse, so the pivot slides the other way
    assert float(np.dot(orbit.pivot, right)) < 0.0


def test_pan_drag_down_moves_pivot_away_from_camera(orbit):
    # Arrange
    forward = orbit.to_camera(1.5).get_forward()

    # Act
    orbit.pan(0.0, 100.0, 1000)

    # Assert
    assert float(np.dot(orbit.pivot, forward)) > 0.0


def test_zoom_in_reduces_distance(orbit):
    # Act
    orbit.zoom(1.0)

    # Assert
    assert orbit.distance == pytest.approx(10.0 / 1.1)


def test_zoom_clamped_to_minimum_distance(orbit):
    # Act
    orbit.zoom(1000.0)

    # Assert
    assert orbit.distance == pytest.approx(2.0)


def test_zoom_clamped_to_instance_maximum_distance(orbit):
    # Arrange
    orbit.max_distance = 50.0

    # Act
    orbit.zoom(-1000.0)

    # Assert
    assert orbit.distance == pytest.approx(50.0)


def test_from_camera_reproduces_eye_and_target():
    # Arrange
    camera = Camera(
        position=np.array([-3000.0, 8000.0, 1500.0]),
        target=np.array([200.0, -4000.0, 300.0]),
        fov_deg=60.0, aspect_ratio=16 / 9, near=100.0, far=60000.0,
    )

    # Act
    orbit = OrbitCamera.from_camera(camera, 200.0, 30000.0)

    # Assert
    np.testing.assert_allclose(orbit.eye_position(), camera.position, atol=1e-6)
    np.testing.assert_allclose(orbit.pivot, camera.target)
    assert (orbit.near, orbit.far, orbit.fov_deg) == (100.0, 60000.0, 60.0)
    assert (orbit.min_distance, orbit.max_distance) == (200.0, 30000.0)


@pytest.fixture
def build_terrain_orbit(ridge_terrain):
    """A function that opens an orbit on the ridge terrain from a camera's eye and target."""

    def build(eye: list[float], target: list[float], near: float = 10.0) -> OrbitCamera:
        """Open the orbit the way Studio does."""
        camera = Camera(
            position=np.array(eye), target=np.array(target),
            fov_deg=60.0, aspect_ratio=1.5, near=near, far=8000.0,
        )
        orbit = OrbitCamera.from_camera(camera, 2.0 * near, 4000.0)
        orbit.set_terrain(ridge_terrain)
        return orbit

    return build


def _get_ground(terrain: Terrain, point: np.ndarray) -> float:
    """Terrain height under a point.

    Args:
        terrain: The ground.
        point: (3,) world point in meters.

    Returns:
        The height in meters.
    """
    return float(terrain.get_heights(point[None, :2])[0])


def test_set_terrain_keeps_view_and_puts_pivot_on_ground_in_view(
    build_terrain_orbit, ridge_terrain
):
    """The target is buried under the ridge; the pivot moves up the line of sight to its slope."""
    # Arrange
    eye, target = np.array([0.0, -3000.0, 900.0]), np.array([0.0, 0.0, 200.0])

    # Act
    orbit = build_terrain_orbit(list(eye), list(target))

    # Assert
    forward = (target - eye) / np.linalg.norm(target - eye)
    np.testing.assert_allclose(orbit.eye_position(), eye, atol=1e-6)
    np.testing.assert_allclose(orbit.to_camera(1.5).get_forward(), forward, atol=1e-9)
    assert orbit.pivot[1] < 0.0
    assert orbit.pivot[2] == pytest.approx(_get_ground(ridge_terrain, orbit.pivot), abs=0.5)


def test_set_terrain_eye_inside_hill_is_lifted_above_it(build_terrain_orbit):
    """A buried camera opens at standing height above the ground over it (300 m)."""
    # Act
    orbit = build_terrain_orbit([0.0, -500.0, 296.0], [0.0, -2500.0, 100.0])

    # Assert
    np.testing.assert_allclose(orbit.eye_position(), [0.0, -500.0, 300.0 + MIN_HEIGHT_M], atol=1e-6)


def test_set_terrain_eye_close_above_ground_is_not_lifted(build_terrain_orbit):
    """Only an underground camera may open off its config position, however low it is."""
    # Act
    orbit = build_terrain_orbit([0.0, -500.0, 301.0], [0.0, -2500.0, 100.0])

    # Assert
    np.testing.assert_allclose(orbit.eye_position(), [0.0, -500.0, 301.0], atol=1e-6)


def test_low_opening_clearance_grows_to_standing_height_and_stays(build_terrain_orbit, ridge_terrain):
    """An eye that opens 1 m up is held to standing height once it has climbed past that."""
    # Arrange
    orbit = build_terrain_orbit([0.0, -500.0, 301.0], [0.0, -2500.0, 100.0])

    # Act — swing high up, then back down to the lowest angle
    orbit.rotate(0.0, 200.0)
    orbit.rotate(0.0, -10000.0)

    # Assert
    eye = orbit.eye_position()
    assert eye[2] == pytest.approx(_get_ground(ridge_terrain, eye) + MIN_HEIGHT_M)


def test_low_opening_first_small_drag_does_not_jump(build_terrain_orbit):
    """The clearance follows the eye up; it must not pull it up to standing height."""
    # Arrange
    orbit = build_terrain_orbit([0.0, -500.0, 301.0], [0.0, -2500.0, 100.0])
    before = orbit.eye_position()

    # Act — a tenth of a pixel swings the eye about 1 m
    orbit.rotate(0.0, 0.1)

    # Assert
    assert np.linalg.norm(orbit.eye_position() - before) < 2.0


def test_set_terrain_back_to_flat_keeps_lifted_view(build_terrain_orbit):
    """Turning terrain off while a hill holds the eye up must not drop it."""
    # Arrange — at the lowest angle the ridge lifts the eye far above the orbit
    orbit = build_terrain_orbit([0.0, 0.0, 1200.0], [0.0, 1100.0, 100.0])
    orbit.rotate(0.0, -10000.0)
    eye, pivot = orbit.eye_position(), orbit.pivot.copy()

    # Act
    orbit.set_terrain(Terrain.flat((-8000.0, -8000.0), 16000.0))

    # Assert
    np.testing.assert_allclose(orbit.eye_position(), eye, atol=1e-6)
    np.testing.assert_allclose(orbit.pivot, pivot)


def test_set_terrain_view_center_in_sky_keeps_pivot(build_terrain_orbit):
    # Act — looking over the crest at a point 900 m up
    orbit = build_terrain_orbit([0.0, -3000.0, 1000.0], [0.0, 0.0, 900.0])

    # Assert
    np.testing.assert_allclose(orbit.pivot, [0.0, 0.0, 900.0])


def test_set_terrain_flat_keeps_target_height_as_pivot():
    """With terrain off the pivot stays at the config target's height, on and after a pan."""
    # Arrange
    camera = Camera(
        position=np.array([0.0, -3000.0, 900.0]), target=np.array([0.0, 0.0, 305.0]),
        fov_deg=60.0, aspect_ratio=1.5, near=10.0, far=8000.0,
    )
    orbit = OrbitCamera.from_camera(camera, 20.0, 4000.0)

    # Act
    orbit.set_terrain(Terrain.flat((-8000.0, -8000.0), 16000.0))
    orbit.pan(40.0, 90.0, 1000)

    # Assert
    assert orbit.pivot[2] == 305.0


def test_pan_over_terrain_pivot_climbs_ridge(build_terrain_orbit, ridge_terrain):
    # Arrange — pivot on the plain, 2.5 km south of the crest
    orbit = build_terrain_orbit([0.0, -4000.0, 900.0], [0.0, -2500.0, 100.0])

    # Act — drag down until the pivot is most of the way up the south slope
    while orbit.pivot[1] < -200.0:
        orbit.pan(0.0, 20.0, 1000)

    # Assert
    assert orbit.pivot[2] > 400.0
    assert orbit.pivot[2] == pytest.approx(_get_ground(ridge_terrain, orbit.pivot), abs=0.5)


def test_rotate_eye_swung_into_ridge_rides_over_it(build_terrain_orbit, ridge_terrain):
    """Dropping to a low angle with the ridge at the eye's back must not enter it."""
    # Arrange — pivot on the plain 1.1 km north of the crest, eye high over the ridge
    orbit = build_terrain_orbit([0.0, 0.0, 1200.0], [0.0, 1100.0, 100.0])

    # Act
    orbit.rotate(0.0, -10000.0)

    # Assert
    eye = orbit.eye_position()
    assert eye[2] == pytest.approx(_get_ground(ridge_terrain, eye) + MIN_HEIGHT_M)


def _open_flat(near: float = 100.0) -> OrbitCamera:
    """Studio's camera over flat ground: 900 m up, aimed 305 m above a point 10 km north."""
    return OrbitCamera.from_camera(Camera(
        position=np.array([0.0, -10000.0, 900.0]), target=np.array([0.0, 0.0, 305.0]),
        fov_deg=60.0, aspect_ratio=1.5, near=near, far=60000.0,
    ), 2.0 * near, 30000.0)


def test_city_camera_comes_down_to_standing_height_over_flat_ground():
    # Arrange
    orbit = _open_flat()

    # Act
    orbit.set_altitude(-50.0)

    # Assert
    assert orbit.eye_position()[2] == pytest.approx(MIN_HEIGHT_M)
    assert orbit.tilt_deg > 0.0


def test_drag_past_level_looks_up_from_where_the_camera_is():
    """Its pivot is 305 m up, so level is 305 m up too."""
    # Arrange
    orbit = _open_flat()
    orbit.rotate(0.0, -20.0)
    eye = orbit.eye_position()

    # Act: on up, around, and back down past level
    orbit.rotate(0.0, -100.0)
    orbit.rotate(300.0, 0.0)
    up, up_eye = orbit.tilt_deg, orbit.eye_position()
    orbit.rotate(0.0, 120.0)

    # Assert
    assert eye[2] == pytest.approx(305.0)
    assert up < -30.0
    np.testing.assert_allclose(up_eye, eye, atol=1e-6)
    np.testing.assert_allclose(orbit.eye_position(), eye, atol=1e-6)
    assert 0.0 < orbit.tilt_deg < 10.0
    assert orbit.is_looking_at_ground()


@pytest.mark.parametrize("tilt", [-89.0, -20.0, 0.0, 30.0, 89.0])
def test_set_tilt_turns_without_moving(build_terrain_orbit, ridge_terrain, tilt):
    # Arrange
    orbit = build_terrain_orbit([0.0, -3000.0, 900.0], [0.0, -500.0, 300.0])

    # Act
    orbit.set_tilt(tilt)

    # Assert
    np.testing.assert_allclose(orbit.eye_position(), [0.0, -3000.0, 900.0], atol=1e-6)
    assert orbit.tilt_deg == pytest.approx(tilt)
    assert orbit.is_looking_at_ground() == (tilt > 0.0)
    if tilt > 0.0:
        assert orbit.pivot[2] == pytest.approx(_get_ground(ridge_terrain, orbit.pivot), abs=0.5)


@pytest.mark.parametrize("tilt", [-40.0, 0.0])
def test_set_altitude_looking_at_the_sky_keeps_the_direction(build_terrain_orbit, tilt):
    # Arrange
    orbit = build_terrain_orbit([0.0, -3000.0, 900.0], [0.0, -500.0, 300.0])
    orbit.set_tilt(tilt)

    # Act
    orbit.set_altitude(0.0)

    # Assert
    assert orbit.get_height_above_ground() == pytest.approx(MIN_HEIGHT_M)
    assert orbit.tilt_deg == pytest.approx(tilt, abs=1e-6)


def test_zoom_after_looking_straight_down_from_low_does_not_jump(build_terrain_orbit):
    """The ground is then closer than the closest zoom (20 m)."""
    # Arrange
    orbit = build_terrain_orbit([0.0, -3000.0, 900.0], [0.0, -500.0, 300.0])
    orbit.set_altitude(0.0)
    orbit.set_tilt(80.0)
    before = orbit.distance

    # Act
    orbit.zoom(1.0)

    # Assert
    assert orbit.distance == before < 5.0


def test_set_altitude_goes_below_the_ground_it_looks_at(build_terrain_orbit):
    """From the plain, the ridge in the middle of the view is higher than the camera."""
    # Arrange
    orbit = build_terrain_orbit([0.0, -3000.0, 900.0], [0.0, -500.0, 300.0])
    pivot = orbit.pivot.copy()

    # Act
    orbit.set_altitude(0.0)

    # Assert
    assert orbit.get_height_above_ground() == pytest.approx(MIN_HEIGHT_M)
    np.testing.assert_allclose(orbit.pivot, pivot)
    assert orbit.tilt_deg < 0.0


@pytest.mark.parametrize("height, near", [(900.0, 100.0), (200.0, 100.0), (50.0, 25.0), (0.0, 0.915)])
def test_to_camera_near_plane_shrinks_only_when_low(height, near):
    # Arrange
    orbit = _open_flat()
    orbit.set_altitude(height)

    # Act & Assert
    assert orbit.to_camera(1.5).near == pytest.approx(near)


def test_reset_restores_defaults(orbit):
    # Arrange
    default = OrbitCamera()
    orbit.pan(300.0, 300.0, 1000)
    orbit.zoom(-5.0)

    # Act
    orbit.reset()

    # Assert
    np.testing.assert_allclose(orbit.eye_position(), default.eye_position())


def test_to_camera_looks_at_pivot(orbit):
    # Act
    camera = orbit.to_camera(16 / 9)

    # Assert
    np.testing.assert_allclose(camera.target, orbit.pivot)
    assert camera.near == pytest.approx(0.1)
