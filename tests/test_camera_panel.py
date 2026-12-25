# Radical
"""Tests for Studio's Camera panel and the orbit camera moves behind it."""

from unittest import mock

import numpy as np
import pytest

from streets_at_night.camera.coordinates import create_transformer, feet_to_meters
from streets_at_night.gpu.camera_panel import CameraPanel
from streets_at_night.gpu.orbit_camera import MIN_HEIGHT_M, OrbitCamera

_LAT, _LON = 43.156, -77.608


@pytest.fixture
def orbit() -> OrbitCamera:
    """A camera 1 km up, 2 km south of a pivot that lies under the flat ground."""
    camera = OrbitCamera(min_distance=10.0, max_distance=30000.0)
    camera._aim(np.array([0.0, -2000.0, 1000.0]), np.array([0.0, 0.0, -500.0]))
    return camera


@pytest.fixture
def panel(orbit) -> CameraPanel:
    """The panel over the orbit, in a scene that reaches 60 km."""
    return CameraPanel(orbit, create_transformer(_LAT, _LON), 60000.0)


def _draw(panel, **edits):
    """Draw the panel with the widgets of the given labels edited; returns the shown values."""
    shown = {}

    def widget(label, value, *args, **kwargs):
        shown.setdefault(label, value)
        return (True, edits.pop(label)) if label in edits else (False, value)

    with mock.patch("streets_at_night.gpu.camera_panel.imgui", autospec=True) as mock_imgui:
        for name in ("input_double", "drag_float", "slider_float"):
            getattr(mock_imgui, name).side_effect = widget
        panel._draw(None)
    return shown


def test_draw_shows_where_the_camera_is_after_it_moves(panel, orbit):
    # Arrange
    before = _draw(panel)
    orbit.move_eye_to(0.0, 0.0)

    # Act
    after = _draw(panel)

    # Assert
    assert before["Latitude"] < after["Latitude"] == pytest.approx(_LAT, abs=1e-6)
    assert after["Heading (deg)"] == pytest.approx(0.0, abs=1e-6)
    assert feet_to_meters(after["Altitude (ft)"]) == pytest.approx(1000.0)


def test_draw_shows_meters_from_the_ground_beside_the_altitude(panel):
    # Act
    with mock.patch("streets_at_night.gpu.camera_panel.imgui", autospec=True) as mock_imgui:
        for name in ("input_double", "drag_float", "slider_float"):
            getattr(mock_imgui, name).side_effect = lambda label, value, *a, **k: (False, value)
        panel._draw(None)

    # Assert
    mock_imgui.text_disabled.assert_called_once_with("1,000 m from ground")


def test_edit_tilt_can_look_at_the_sky(panel, orbit):
    # Arrange
    eye = orbit.eye_position()

    # Act
    _draw(panel, **{"Tilt down (deg)": -30.0})
    shown = _draw(panel)

    # Assert
    np.testing.assert_allclose(orbit.eye_position(), eye, atol=1e-6)
    assert shown["Tilt down (deg)"] == pytest.approx(-30.0)


def test_edit_latitude_moves_the_whole_view(panel, orbit):
    # Arrange
    offset = orbit.eye_position() - orbit.pivot

    # Act
    before = _draw(panel, Latitude=_LAT)

    # Assert: on the new latitude, at the same longitude and height
    after = _draw(panel)
    assert after["Latitude"] == pytest.approx(_LAT, abs=1e-6)
    assert after["Longitude"] == pytest.approx(before["Longitude"], abs=1e-6)
    assert orbit.eye_position()[2] == pytest.approx(1000.0)
    np.testing.assert_allclose(orbit.eye_position() - orbit.pivot, offset, atol=1e-6)


def test_edit_altitude_keeps_the_ground_in_the_middle(panel, orbit):
    # Arrange: a third of the way from 1000 to -500 is the ground
    center = orbit.get_view_center()

    # Act
    _draw(panel, **{"Altitude (ft)": 6561.68})

    # Assert
    np.testing.assert_allclose(center, [0.0, -2000.0 / 3.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(orbit.eye_position(), [0.0, -2000.0, 2000.0], atol=0.01)
    np.testing.assert_allclose(orbit.get_view_center(), center, atol=1e-6)


def test_edit_coordinate_out_of_reach_is_refused(panel, orbit):
    # Arrange
    before = orbit.eye_position()

    # Act
    _draw(panel, Latitude=4.3)

    # Assert
    np.testing.assert_array_equal(orbit.eye_position(), before)
    assert "outside" in panel._problem


def test_revert_goes_back_to_the_view_it_opened_on(panel, orbit):
    # Arrange
    before = orbit.eye_position()
    panel.track_open(True)
    orbit.rotate(200.0, 30.0)
    panel.track_open(True)
    orbit.fov_deg = 20.0

    # Act
    panel._revert(None, None)

    # Assert
    np.testing.assert_allclose(orbit.eye_position(), before)
    assert orbit.fov_deg == 60.0


def test_move_center_to_puts_the_point_in_the_middle(orbit):
    # Act
    orbit.move_center_to(300.0, 400.0)

    # Assert
    np.testing.assert_allclose(orbit.get_view_center(), [300.0, 400.0, 0.0], atol=1e-6)


@pytest.mark.parametrize("heading, east, north", [(0.0, 0.0, 1.0), (90.0, 1.0, 0.0)])
def test_set_heading_faces_the_compass_direction(orbit, heading, east, north):
    # Act
    orbit.set_heading(heading)

    # Assert
    ahead = (orbit.pivot - orbit.eye_position())[:2]
    np.testing.assert_allclose(ahead / np.linalg.norm(ahead), [east, north], atol=1e-9)
    assert orbit.heading_deg == pytest.approx(heading)


@pytest.mark.parametrize("z", [-5000.0, 1e6], ids=["underground", "space"])
def test_set_altitude_stays_within_the_view_limits(orbit, z):
    # Act
    orbit.set_altitude(z)

    # Assert
    assert orbit.eye_position()[2] > 0.0
    assert orbit.distance <= orbit.max_distance + 1e-6
    assert 2.0 - 1e-6 <= orbit.pitch_deg <= 89.0 + 1e-6


def test_set_altitude_does_not_enter_a_hill(ridge_terrain):
    # Arrange
    orbit = OrbitCamera(near=1.0, min_distance=2.0, max_distance=5000.0)
    orbit._aim(np.array([0.0, -500.0, 800.0]), np.array([0.0, 0.0, 0.0]))
    orbit.set_terrain(ridge_terrain)

    # Act
    orbit.set_altitude(-100.0)

    # Assert
    assert orbit.get_height_above_ground() == pytest.approx(MIN_HEIGHT_M)


def test_studio_draws_the_open_camera_panel(orbit, panel, press_command_key, default_scene_config):
    """The real widgets take the panel's values and leave an untouched camera alone."""
    # Arrange
    from imgui_bundle import imgui

    before = orbit.eye_position()

    # Act
    for _ in range(3):
        imgui.new_frame()
        imgui.begin("Camera")
        works = panel._draw(default_scene_config)
        imgui.end()
        imgui.render()

    # Assert
    assert works == []
    np.testing.assert_array_equal(orbit.eye_position(), before)
