# Radical
"""Tests for the vibes' sun, settings and songs."""

import math
from unittest import mock

import numpy as np
import pygame
import pytest

from streets_at_night.camera.camera import Camera
from streets_at_night.config.vibe_schema import NeonConfig, build_cyberpunk
from streets_at_night.gpu.vibes import NEON_BYTES, SongPlayer, pack_neon


@pytest.fixture
def song(tmp_path):
    """A file standing in for the song."""
    path = tmp_path / "song.mp3"
    path.write_bytes(b"x")
    return path


@pytest.fixture
def mock_mixer():
    """Pygame's mixer, not started yet and without sound."""
    with mock.patch.object(pygame, "mixer", autospec=True) as mock_module:
        mock_module.get_init.return_value = None
        yield mock_module


def _pack(target, config):
    """The packed settings for a camera 1 km up at the origin, as (N, 4) floats."""
    camera = Camera(
        position=np.array([0.0, 0.0, 1000.0]), target=np.array(target), fov_deg=60.0,
        aspect_ratio=1.5, near=1.0, far=5000.0,
    )
    data = pack_neon(camera, config)
    assert len(data) == NEON_BYTES
    return np.frombuffer(data, dtype="<f4").reshape(-1, 4)


@pytest.mark.parametrize(
    "target, compass",
    [((3000.0, 0.0, 0.0), (1.0, 0.0)), ((-300.0, -400.0, 900.0), (-0.6, -0.8)),
     ((0.0, 0.0, 0.0), (0.0, 1.0))],
    ids=["east", "southwest", "straight_down_is_north"],
)
def test_pack_neon_sun_stands_on_the_horizon_where_the_camera_faces(target, compass):
    # Act
    east, north, up, radius = _pack(target, NeonConfig())[0]

    # Assert: a unit direction whose disc crosses the horizon
    assert math.hypot(east, north, up) == pytest.approx(1.0)
    np.testing.assert_allclose(np.array([east, north]) / math.hypot(east, north), compass, atol=1e-6)
    assert radius == pytest.approx(math.radians(NeonConfig().sun.radius_deg))
    assert 0.0 < math.asin(up) < radius


def test_pack_neon_sun_sliders_move_it_right_and_up():
    # Arrange: the camera faces north
    config = NeonConfig()
    config.sun.side_deg, config.sun.height_deg = 90.0, 30.0

    # Act
    sun = _pack((0.0, 3000.0, 0.0), config)[0]

    # Assert: 90 degrees to the right of north is east
    np.testing.assert_allclose(sun[:3], [math.cos(math.radians(30.0)), 0.0, 0.5], atol=1e-6)


def test_pack_neon_colors_come_after_the_settings():
    # Arrange
    config = NeonConfig()
    config.lights.shadow, config.windows.fourth = "#FF0000", "#0000FF"

    # Act
    packed = _pack((0.0, 3000.0, 0.0), config)

    # Assert: first and last color of the shader's table
    np.testing.assert_allclose(packed[5], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(packed[-1], [0.0, 0.0, 1.0, 0.0])


def test_pack_neon_cyberpunk_hides_the_sun_and_colors_windows():
    # Act
    vaporwave = _pack((0.0, 3000.0, 0.0), NeonConfig())[4]
    cyberpunk = _pack((0.0, 3000.0, 0.0), build_cyberpunk())[4]

    # Assert: sun opacity, share of neon windows
    assert tuple(vaporwave[:2]) == (1.0, 0.0)
    assert cyberpunk[0] == 0.0 and cyberpunk[1] > 0.0


def test_start_another_song_stops_the_first(song, mock_mixer):
    # Arrange
    player = SongPlayer()
    player.start(song)

    # Act: switching to a vibe whose song is missing must not leave this one playing
    player.start(song.with_name("missing.ogg"))

    # Assert
    mock_mixer.music.fadeout.assert_called_once()


def test_start_loops_the_song_and_stop_fades_it(song, mock_mixer):
    # Arrange
    player = SongPlayer()

    # Act
    problem = player.start(song)
    player.stop()
    player.stop()

    # Assert
    assert problem == ""
    mock_mixer.music.load.assert_called_once_with(song)
    mock_mixer.music.play.assert_called_once_with(loops=-1)
    mock_mixer.music.fadeout.assert_called_once()


def test_start_without_the_file_is_silent(tmp_path, mock_mixer):
    # Arrange
    player = SongPlayer()

    # Act
    problem = player.start(tmp_path / "missing.mp3")
    player.stop()

    # Assert
    assert "missing.mp3" in problem
    mock_mixer.init.assert_not_called()
    mock_mixer.music.fadeout.assert_not_called()


def test_start_without_a_sound_device_is_silent(song, mock_mixer):
    # Arrange
    mock_mixer.init.side_effect = pygame.error("no device")

    # Act
    problem = SongPlayer().start(song)

    # Assert
    assert "no device" in problem
