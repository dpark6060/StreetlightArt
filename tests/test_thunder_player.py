# Radical
"""Tests for thunder: late, quieter from afar, and on the right side."""

from unittest import mock

import pygame
import pytest

from streets_at_night.config.weather_schema import LightningConfig
from streets_at_night.gpu.thunder_player import ThunderPlayer


@pytest.fixture
def config() -> LightningConfig:
    """Lightning switched on, at full volume."""
    return LightningConfig(enabled=True, thunder=1.0)


@pytest.fixture
def mock_mixer():
    """Pygame's mixer without sound."""
    with mock.patch.object(pygame, "mixer", autospec=True) as mock_module:
        yield mock_module


def _get_volume(mock_mixer: mock.Mock) -> tuple[float, float]:
    """Left and right volume of the last clap."""
    return mock_mixer.Sound.return_value.play.return_value.set_volume.call_args.args


def test_thunder_arrives_three_seconds_per_kilometer_late(config, mock_mixer):
    # Arrange
    player = ThunderPlayer()
    player.add_flash(1029.0, 0.0)

    # Act
    player.advance(config, 2.9)
    early = mock_mixer.Sound.return_value.play.call_count
    player.advance(config, 0.2)

    # Assert
    assert early == 0
    mock_mixer.Sound.return_value.play.assert_called_once_with()


@pytest.mark.parametrize(
    "distance, kind", [(500.0, "near"), (3000.0, "middle"), (12000.0, "far")])
def test_far_thunder_is_another_sound(config, mock_mixer, distance, kind):
    # Arrange
    player = ThunderPlayer()
    player.add_flash(distance, 0.0)

    # Act
    player.advance(config, 60.0)

    # Assert: a sound that exists
    path = mock_mixer.Sound.call_args.args[0]
    assert f"thunder_{kind}_" in path.name
    assert path.is_file()


def test_thunder_is_quieter_from_afar_and_louder_on_its_side(config, mock_mixer):
    # Arrange
    player = ThunderPlayer()

    # Act
    player.add_flash(500.0, 0.6)
    player.advance(config, 60.0)
    near = _get_volume(mock_mixer)
    player.add_flash(9000.0, 0.6)
    player.advance(config, 60.0)
    far = _get_volume(mock_mixer)

    # Assert
    assert near[1] > near[0] > 0.0
    assert near[1] > 2.0 * far[1]


@pytest.mark.parametrize(
    "changes", [{"thunder": 0.0}, {"enabled": False}], ids=["volume_zero", "off"])
def test_silenced_thunder_does_not_play_later(config, mock_mixer, changes):
    # Arrange
    player = ThunderPlayer()
    player.add_flash(300.0, 0.0)
    for name, value in changes.items():
        setattr(config, name, value)

    # Act
    player.advance(config, 5.0)
    player.advance(LightningConfig(enabled=True), 5.0)

    # Assert
    mock_mixer.Sound.assert_not_called()


def test_stop_forgets_thunder_on_its_way(config, mock_mixer):
    # Arrange
    player = ThunderPlayer()
    player.add_flash(300.0, 0.0)

    # Act
    player.stop()
    player.advance(config, 5.0)

    # Assert
    mock_mixer.Sound.assert_not_called()


def test_no_sound_device_says_so(config, mock_mixer):
    # Arrange
    mock_mixer.get_init.return_value = None
    mock_mixer.init.side_effect = pygame.error("no device")
    player = ThunderPlayer()
    player.add_flash(300.0, 0.0)

    # Act
    player.advance(config, 5.0)

    # Assert
    assert "no device" in player.problem
