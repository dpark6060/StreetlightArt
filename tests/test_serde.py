# Radical
"""Unit tests for streets_at_night.config.serde reflection walkers."""

import copy
import typing as t
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.loader import load_config
from streets_at_night.config.schema import (
    AtmosphereConfig,
    BuildingConfig,
    ColorPoolConfig,
    FixtureProfileConfig,
    FloatRange,
    KelvinRange,
    WindowConfig,
    WindowStyle,
)
from streets_at_night.config.serde import dataclass_from_dict, dataclass_to_dict


# ---------------------------------------------------------------------------
# Toy dataclasses exercising each generic-walker feature
# ---------------------------------------------------------------------------


@dataclass
class _Leaf:
    a: int
    b: float = 1.5


@dataclass
class _Branch:
    leaf: _Leaf
    leaves: t.List[_Leaf]
    tag: str = "x"
    opt: t.Optional[_Leaf] = None
    mapping: t.Dict[str, _Leaf] = field(default_factory=dict)
    renamed: int = field(default=0, metadata={"toml_key": "aka"})


# ---------------------------------------------------------------------------
# dataclass_from_dict — generic behavior
# ---------------------------------------------------------------------------


def test_from_dict_recurses_into_nested_dataclass():
    # Act
    result = dataclass_from_dict(_Branch, {"leaf": {"a": 2}, "leaves": []})

    # Assert
    assert result.leaf == _Leaf(a=2, b=1.5)


def test_from_dict_recurses_into_list_of_dataclasses():
    # Act
    result = dataclass_from_dict(_Branch, {"leaf": {"a": 1}, "leaves": [{"a": 3}, {"a": 4, "b": 9.0}]})

    # Assert
    assert result.leaves == [_Leaf(a=3), _Leaf(a=4, b=9.0)]


def test_from_dict_recurses_into_dict_of_dataclasses():
    # Act
    result = dataclass_from_dict(
        _Branch, {"leaf": {"a": 1}, "leaves": [], "mapping": {"k": {"a": 7}}}
    )

    # Assert
    assert result.mapping == {"k": _Leaf(a=7)}


def test_from_dict_missing_key_uses_field_default():
    # Act — 'tag' and 'opt' omitted
    result = dataclass_from_dict(_Branch, {"leaf": {"a": 1}, "leaves": []})

    # Assert
    assert result.tag == "x"
    assert result.opt is None


def test_from_dict_optional_present_recurses():
    # Act
    result = dataclass_from_dict(_Branch, {"leaf": {"a": 1}, "leaves": [], "opt": {"a": 5}})

    # Assert
    assert result.opt == _Leaf(a=5)


def test_from_dict_honors_toml_key_rename():
    # Act — TOML key is 'aka', dataclass field is 'renamed'
    result = dataclass_from_dict(_Branch, {"leaf": {"a": 1}, "leaves": [], "aka": 42})

    # Assert
    assert result.renamed == 42


def test_from_dict_coerces_int_field_from_float():
    # Act — a whole-number float in TOML for an int-typed field
    result = dataclass_from_dict(_Leaf, {"a": 3.0})

    # Assert
    assert result.a == 3
    assert isinstance(result.a, int)


# ---------------------------------------------------------------------------
# dataclass_to_dict — generic behavior
# ---------------------------------------------------------------------------


def test_to_dict_drops_none_values():
    # Arrange
    branch = _Branch(leaf=_Leaf(a=1), leaves=[], opt=None)

    # Act
    result = dataclass_to_dict(branch)

    # Assert — TOML has no null, so opt is omitted entirely
    assert "opt" not in result


def test_to_dict_applies_toml_key_rename():
    # Arrange
    branch = _Branch(leaf=_Leaf(a=1), leaves=[], renamed=9)

    # Act
    result = dataclass_to_dict(branch)

    # Assert
    assert result["aka"] == 9
    assert "renamed" not in result


def test_to_dict_recurses_into_nested_and_lists():
    # Arrange
    branch = _Branch(leaf=_Leaf(a=1, b=2.0), leaves=[_Leaf(a=3)])

    # Act
    result = dataclass_to_dict(branch)

    # Assert
    assert result["leaf"] == {"a": 1, "b": 2.0}
    assert result["leaves"] == [{"a": 3, "b": 1.5}]


# ---------------------------------------------------------------------------
# Registered special cases
# ---------------------------------------------------------------------------


def test_color_pool_from_dict_produces_tuples():
    # Act
    result = dataclass_from_dict(ColorPoolConfig, {"colors": [["#FFAA00", 1.0], ["#001122", 2.0]]})

    # Assert
    assert result.colors == [("#FFAA00", 1.0), ("#001122", 2.0)]


def test_color_pool_to_dict_produces_lists():
    # Arrange
    pool = ColorPoolConfig(colors=[("#FFAA00", 1.0)])

    # Act
    result = dataclass_to_dict(pool)

    # Assert — TOML pairs are lists, not tuples
    assert result == {"colors": [["#FFAA00", 1.0]]}


def test_hex_color_field_parses_to_rgb_tuple():
    # Act — haze_color carries the hex_color serde marker
    result = dataclass_from_dict(
        AtmosphereConfig,
        {"falloff_distance": 1.0, "haze_color": "#204060", "scatter_distance": 2.0},
    )

    # Assert
    assert result.haze_color == (0x20, 0x40, 0x60)


def test_hex_color_field_serializes_back_to_hex():
    # Arrange
    atmosphere = dataclass_from_dict(
        AtmosphereConfig,
        {"falloff_distance": 1.0, "haze_color": "#204060", "scatter_distance": 2.0},
    )

    # Act
    result = dataclass_to_dict(atmosphere)

    # Assert
    assert result["haze_color"] == "#204060"


def test_fixture_profile_missing_migration_fields_raises():
    # Arrange — a pre-migration profile with no color_temp_k / beam_angle_deg
    stale = {"height_min": 5.0, "height_max": 6.0}

    # Act & Assert
    with pytest.raises(ValueError, match="Kelvin/beam-angle migration"):
        dataclass_from_dict(FixtureProfileConfig, stale)


def test_scene_config_quality_rename_round_trips():
    # Arrange — a pure-defaults config exercises the field<->key rename
    cfg = load_config(Path("nonexistent.toml"))

    # Act
    as_dict = dataclass_to_dict(cfg)

    # Assert — serialized under "quality", not "quality_presets"
    assert "quality" in as_dict
    assert "quality_presets" not in as_dict
    assert set(cfg.quality_presets.keys()) == set(as_dict["quality"].keys())


# ---------------------------------------------------------------------------
# Ranges and window config
# ---------------------------------------------------------------------------


@pytest.fixture
def windows_data() -> dict:
    """A copy of the default [windows] table."""
    return copy.deepcopy(DEFAULTS["windows"])


def test_window_style_ranges_load_as_typed_ranges(windows_data):
    """Editors pick the control from the type, so Kelvin ranges must stay KelvinRange."""
    # Act
    style = dataclass_from_dict(WindowStyle, windows_data["styles"]["commercial"])

    # Assert
    assert type(style.width_m) is FloatRange
    assert type(style.color_temp_k) is KelvinRange
    assert style.width_m == FloatRange(*windows_data["styles"]["commercial"]["width_m"])


def test_window_config_round_trips_ranges_as_lists(windows_data):
    # Act
    as_dict = dataclass_to_dict(dataclass_from_dict(WindowConfig, windows_data))

    # Assert
    assert as_dict == windows_data


def test_window_style_without_pitch_fill_loads_with_it_off(windows_data):
    """A style the user added before the setting existed has no default to merge from."""
    # Arrange
    del windows_data["styles"]["commercial"]["pitch_fill"]

    # Act
    style = dataclass_from_dict(WindowStyle, windows_data["styles"]["commercial"])

    # Assert
    assert style.pitch_fill == FloatRange(0.0, 0.0)


def test_range_with_lo_above_hi_raises(windows_data):
    # Arrange
    windows_data["styles"]["commercial"]["width_m"] = [3.0, 1.0]

    # Act & Assert
    with pytest.raises(ValueError, match="lo > hi"):
        dataclass_from_dict(WindowConfig, windows_data)


def test_range_with_wrong_length_raises(windows_data):
    # Arrange
    windows_data["styles"]["commercial"]["width_m"] = [1.0]

    # Act & Assert
    with pytest.raises(ValueError, match=r"\[lo, hi\]"):
        dataclass_from_dict(WindowConfig, windows_data)


def test_window_style_unknown_base_raises(windows_data):
    # Arrange
    windows_data["styles"]["commercial"]["base"] = "industrial"

    # Act & Assert
    with pytest.raises(ValueError, match="industrial"):
        dataclass_from_dict(WindowConfig, windows_data)


def test_window_config_base_without_ground_style_raises(windows_data):
    """Low buildings of that base would get no style and render no windows."""
    # Arrange
    del windows_data["styles"]["residential"]

    # Act & Assert
    with pytest.raises(ValueError, match="min_height_m = 0"):
        dataclass_from_dict(WindowConfig, windows_data)


def test_building_config_with_old_window_keys_raises():
    """Pre-[windows] configs would otherwise lose their window tuning silently."""
    # Arrange
    data = copy.deepcopy(DEFAULTS["buildings"])
    data["window_glow_m"] = 0.6

    # Act & Assert
    with pytest.raises(ValueError, match=r"\[windows\]"):
        dataclass_from_dict(BuildingConfig, data)
