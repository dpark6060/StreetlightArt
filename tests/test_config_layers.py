# Radical
"""Tests for place/look layered configs: loading (config.layers) and saving (config_writer)."""

import tomllib
from pathlib import Path

import pytest

from streets_at_night.config.layers import PLACE_KEYS, load_layered, split_for_save
from streets_at_night.config.loader import load_config
from streets_at_night.config.schema import FloatRange
from streets_at_night.devmode.config_writer import write_config


@pytest.fixture
def layered(tmp_path: Path) -> Path:
    """Write a look file and a place file that layers over it; return the place path."""
    (tmp_path / "looks").mkdir()
    (tmp_path / "looks" / "night.toml").write_text(
        "[atmosphere]\nfalloff_distance = 5000.0\nillumination_brightness = 70\n"
        "[grade]\nexposure = 0.5\n"
    )
    place = tmp_path / "rochester.toml"
    place.write_text(
        'look = "looks/night.toml"\nregion_name = "rochester"\n'
        "[bounds]\nnorth = 43.3\nsouth = 42.9\neast = -77.3\nwest = -77.8\n"
        "[atmosphere]\nillumination_brightness = 90\n"
    )
    return place


def _read(path: Path) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


# ---------------------------------------------------------------------------
# load_layered / load_config
# ---------------------------------------------------------------------------


def test_load_config_uses_look_values(layered):
    # Act
    config = load_config(layered)

    # Assert
    assert config.atmosphere.falloff_distance == 5000.0
    assert config.grade.exposure == 0.5


def test_load_config_place_overrides_look(layered):
    # Act
    config = load_config(layered)

    # Assert
    assert config.atmosphere.illumination_brightness == 90


def test_load_config_keeps_look_reference(layered):
    # Act
    config = load_config(layered)

    # Assert
    assert config.look == "looks/night.toml"
    assert config.region_name == "rochester"


def test_load_layered_missing_look_raises(tmp_path):
    # Arrange
    place = tmp_path / "city.toml"
    place.write_text('look = "looks/nope.toml"\n')

    # Act / Assert
    with pytest.raises(FileNotFoundError, match="nope.toml"):
        load_layered(place)


def test_load_layered_nested_look_raises(tmp_path):
    # Arrange
    (tmp_path / "a.toml").write_text('look = "b.toml"\n')
    place = tmp_path / "city.toml"
    place.write_text('look = "a.toml"\n')

    # Act / Assert
    with pytest.raises(ValueError, match="can't nest"):
        load_layered(place)


def test_load_config_without_look_is_unchanged(tmp_path):
    # Arrange
    single = tmp_path / "single.toml"
    single.write_text("[grade]\nexposure = 1.5\n")

    # Act
    config = load_config(single)

    # Assert
    assert config.look is None
    assert config.grade.exposure == 1.5


# ---------------------------------------------------------------------------
# split_for_save
# ---------------------------------------------------------------------------


def test_split_for_save_routes_place_keys_to_place():
    # Arrange
    full = {"look": "l.toml", "camera": {"fov": 60}, "bounds": {"north": 1.0}, "grade": {"exposure": 1.0}}

    # Act
    place, look = split_for_save(full, place_raw={}, look_raw={})

    # Assert
    assert set(place) == {"look", "camera", "bounds"}
    assert set(look) == {"grade"}
    assert set(place) <= PLACE_KEYS


def test_split_for_save_terrain_goes_to_place():
    """Camera altitudes are framed against the ground, so terrain is the city's, not the look's."""
    # Arrange
    full = {"camera": {"fov": 60}, "terrain": {"enabled": True}, "grade": {"exposure": 1.0}}

    # Act
    place, look = split_for_save(full, place_raw={}, look_raw={})

    # Assert
    assert place["terrain"] == {"enabled": True}
    assert "terrain" not in look


def test_split_for_save_place_override_stays_in_place_and_look_keeps_its_value():
    # Arrange — the city overrides exposure; the shared look says 0.5
    full = {"look": "l.toml", "grade": {"exposure": 2.0, "tonemap": "aces"}}
    place_raw = {"look": "l.toml", "grade": {"exposure": 1.0}}
    look_raw = {"grade": {"exposure": 0.5}}

    # Act
    place, look = split_for_save(full, place_raw, look_raw)

    # Assert — edited override lands in the city file, shared look untouched
    assert place["grade"] == {"exposure": 2.0}
    assert look["grade"]["exposure"] == 0.5
    assert look["grade"]["tonemap"] == "aces"


def test_split_for_save_override_of_default_restores_default_in_look():
    # Arrange — the look file doesn't set exposure, so its value is the default
    full = {"grade": {"exposure": 2.0}}
    place_raw = {"grade": {"exposure": 1.0}}

    # Act
    _, look = split_for_save(full, place_raw, look_raw={})

    # Assert
    assert look["grade"]["exposure"] == 0.0


def test_split_for_save_override_the_look_lacks_stays_out_of_the_look():
    """A city's pitch_fill on the look's own style must not reach other cities."""
    # Arrange — "tower" isn't a default style, so nothing says what to restore
    full = {"windows": {"styles": {"tower": {"lit_fraction": 0.4, "pitch_fill": [0.9, 1.0]}}}}
    place_raw = {"windows": {"styles": {"tower": {"pitch_fill": [0.9, 1.0]}}}}
    look_raw = {"windows": {"styles": {"tower": {"lit_fraction": 0.2}}}}

    # Act
    place, look = split_for_save(full, place_raw, look_raw)

    # Assert
    assert place["windows"]["styles"]["tower"] == {"pitch_fill": [0.9, 1.0]}
    assert look["windows"]["styles"]["tower"] == {"lit_fraction": 0.4}


def test_split_for_save_style_only_the_place_has_stays_whole_in_the_place():
    """A leftover half style in the look would stop every other city from loading."""
    # Arrange — pitch_fill was filled in by the loader, not written by the user
    tower = {"base": "commercial", "lit_fraction": 0.4, "pitch_fill": [0.0, 0.0]}
    full = {"windows": {"glow_m": 0.6, "styles": {"tower": tower}}}
    place_raw = {"windows": {"styles": {"tower": {"base": "commercial", "lit_fraction": 0.4}}}}

    # Act
    place, look = split_for_save(full, place_raw, look_raw={})

    # Assert
    assert place["windows"] == {"styles": {"tower": tower}}
    assert look["windows"] == {"glow_m": 0.6, "styles": {}}


# ---------------------------------------------------------------------------
# write_config with a layered config
# ---------------------------------------------------------------------------


def test_write_config_light_edit_goes_to_look_file(layered):
    # Arrange
    config = load_config(layered)
    config.lights.streetlights.color_temp_shift_k = 750.0

    # Act
    write_config(config, layered)

    # Assert
    look = _read(layered.parent / "looks" / "night.toml")
    assert look["lights"]["streetlights"]["color_temp_shift_k"] == 750.0
    assert "lights" not in _read(layered)


def test_write_config_window_style_edit_goes_to_look_file_and_reloads(layered):
    """Window styles are look, shared by every city; ranges must survive the round trip."""
    # Arrange
    config = load_config(layered)
    config.windows.styles["commercial"].width_m = FloatRange(1.1, 2.2)

    # Act
    write_config(config, layered)

    # Assert
    look = _read(layered.parent / "looks" / "night.toml")
    assert look["windows"]["styles"]["commercial"]["width_m"] == [1.1, 2.2]
    assert "windows" not in _read(layered)
    assert load_config(layered).windows.styles["commercial"].width_m == FloatRange(1.1, 2.2)


def test_write_config_pitch_fill_round_trips_through_the_look_file(layered):
    """A band set in Studio is shared look and must survive save and reload."""
    # Arrange
    config = load_config(layered)
    config.windows.styles["commercial_highrise"].pitch_fill = FloatRange(0.85, 1.0)

    # Act
    write_config(config, layered)

    # Assert
    look = _read(layered.parent / "looks" / "night.toml")
    assert look["windows"]["styles"]["commercial_highrise"]["pitch_fill"] == [0.85, 1.0]
    assert load_config(layered) == config


def test_write_config_camera_edit_goes_to_place_file(layered):
    # Arrange
    config = load_config(layered)
    config.camera.fov = 42.0

    # Act
    write_config(config, layered)

    # Assert
    assert _read(layered)["camera"]["fov"] == 42.0
    assert "camera" not in _read(layered.parent / "looks" / "night.toml")


def test_write_config_keeps_city_override_out_of_shared_look(layered):
    # Arrange
    config = load_config(layered)

    # Act
    write_config(config, layered)

    # Assert
    assert _read(layered)["atmosphere"] == {"illumination_brightness": 90}
    look = _read(layered.parent / "looks" / "night.toml")
    assert look["atmosphere"]["illumination_brightness"] == 70


def test_write_config_layered_round_trips(layered):
    # Arrange
    config = load_config(layered)
    config.grade.exposure = -1.25
    config.bounds.north = 43.31

    # Act
    write_config(config, layered)
    reloaded = load_config(layered)

    # Assert
    assert reloaded == config


# ---------------------------------------------------------------------------
# Old car spacings
# ---------------------------------------------------------------------------


def test_old_car_spacing_in_a_file_becomes_cars_per_km(tmp_path):
    # Arrange: meters between cars, 25 to 50, is 26.7 cars per km
    place = tmp_path / "city.toml"
    place.write_text("[lights.cars]\ndensity_highway_min = 25.0\ndensity_highway_max = 50.0\n")

    # Act
    cars = load_config(place).lights.cars

    # Assert
    assert cars.density_highway == 26.7


def test_place_density_beats_the_looks_old_spacing(tmp_path):
    # Arrange
    (tmp_path / "old.toml").write_text(
        "[lights.cars]\ndensity_major_min = 40.0\ndensity_major_max = 80.0\n")
    place = tmp_path / "city.toml"
    place.write_text('look = "old.toml"\n[lights.cars]\ndensity_major = 3.0\n')

    # Act / Assert
    assert load_config(place).lights.cars.density_major == 3.0
