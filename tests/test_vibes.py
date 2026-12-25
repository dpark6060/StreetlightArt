# Radical
"""Tests for the vibe definitions and their settings in config files."""

import pytest

from streets_at_night.config.loader import load_config
from streets_at_night.config.vibes import CYBERPUNK, VAPORWAVE, VIBES, build_vibe_configs
from streets_at_night.devmode.config_writer import write_config


@pytest.fixture
def place_file(tmp_path):
    """A place file over a look that sets two of Cyberpunk's settings."""
    (tmp_path / "look.toml").write_text(
        "[vibes.cyberpunk]\nis_night = false\n[vibes.cyberpunk.night.moon]\nphase = 0.1\n")
    path = tmp_path / "place.toml"
    path.write_text('look = "look.toml"\n')
    return path


def test_vibes_names_are_unique():
    """A shared name would share settings and a panel."""
    # Act
    names = [vibe.name for vibe in VIBES]

    # Assert
    assert len(set(names)) == len(names)


def test_build_config_edits_leave_the_definition_alone():
    """Two open configs, and a Revert, must not see each other's edits."""
    # Arrange
    config = VAPORWAVE.build_config()

    # Act
    config.night.moon.phase = 0.9
    config.day.sky.top = "#000000"

    # Assert
    assert VAPORWAVE.build_config() == VAPORWAVE.starting_config
    assert VAPORWAVE.build_config() != config


def test_load_config_without_vibes_has_every_starting_setting(tmp_path):
    """Files saved before vibes had settings still load."""
    # Arrange
    path = tmp_path / "place.toml"
    path.write_text("seed = 1\n")

    # Act
    config = load_config(path)

    # Assert
    assert config.vibes == build_vibe_configs()


def test_load_config_partial_vibe_keeps_its_own_other_settings(place_file):
    """The rest comes from that vibe, not from another or from class defaults."""
    # Arrange
    expected = CYBERPUNK.build_config()
    expected.is_night = False
    expected.night.moon.phase = 0.1

    # Act
    config = load_config(place_file)

    # Assert
    assert config.vibes == {"vaporwave": VAPORWAVE.build_config(), "cyberpunk": expected}


def test_write_config_saves_vibes_to_the_look(place_file):
    """Every city that shares the look gets the tuned vibe."""
    # Arrange
    config = load_config(place_file)
    config.vibes["vaporwave"].is_night = True
    config.vibes["vaporwave"].night.moon.tint = "#ABCDEF"

    # Act
    write_config(config, place_file)

    # Assert
    assert load_config(place_file).vibes == config.vibes
    assert "vibes" not in place_file.read_text()
    assert "#ABCDEF" in (place_file.parent / "look.toml").read_text()
