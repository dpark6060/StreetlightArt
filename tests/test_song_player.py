# Radical
"""Tests for the vibes' looping songs."""

from unittest import mock

import pygame
import pytest

from streets_at_night.gpu.song_player import SongPlayer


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


def test_start_another_song_stops_the_first(song, mock_mixer):
    """Switching to a vibe whose song is missing must not leave the old one playing."""
    # Arrange
    player = SongPlayer()
    player.start(song)

    # Act
    player.start(song.with_name("missing.ogg"))

    # Assert
    mock_mixer.music.fadeout.assert_called_once()


def test_start_loops_the_song_and_stop_fades_it(song, mock_mixer):
    """A second stop finds nothing to fade."""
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
    """Git ignores the copyrighted song, so a fresh clone doesn't have it."""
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
    """The look still works on a machine that can't play sound."""
    # Arrange
    mock_mixer.init.side_effect = pygame.error("no device")

    # Act
    problem = SongPlayer().start(song)

    # Assert
    assert "no device" in problem
