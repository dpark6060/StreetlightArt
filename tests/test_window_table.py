# Radical
"""Unit tests for streets_at_night.rendering.window_table."""

import dataclasses

import numpy as np
import pytest

from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import FloatRange, KelvinRange, SceneConfig, WindowConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.rendering.window_table import (
    BuildingKeys,
    build_window_table,
    get_wall_columns,
    get_window_draws,
)


@pytest.fixture
def windows() -> WindowConfig:
    """The default window config: four styles, residential and commercial with
    high-rise sub-styles from 40 m."""
    return dataclass_from_dict(SceneConfig, DEFAULTS).windows


def _get_keys(heights, zone_classes, first_seed: int = 1) -> BuildingKeys:
    """Keys for buildings with consecutive seeds.

    Args:
        heights: Building heights in meters.
        zone_classes: Zone class per building (or one for all).
        first_seed: Seed of the first building.

    Returns:
        BuildingKeys: The keys.
    """
    heights = np.asarray(heights, dtype=np.float64)
    classes = np.broadcast_to(np.asarray(zone_classes, dtype=str), heights.shape)
    seeds = np.arange(first_seed, first_seed + len(heights), dtype=np.uint32)
    return BuildingKeys(seed=seeds, height=heights, zone_class=np.array(classes))


def _get_floors(table, b: int) -> tuple[np.ndarray, np.ndarray]:
    """One building's per-floor Kelvin and lit probability, bottom first.

    Args:
        table: Window table.
        b: Building index.

    Returns:
        tuple[np.ndarray, np.ndarray]: (Kelvin, lit probability).
    """
    start, count = table.floor_start[b], table.rows[b]
    return table.floor_kelvin[start:start + count], table.floor_lit_p[start:start + count]


def _get_run_lengths(values: np.ndarray) -> list[int]:
    """Lengths of runs of equal consecutive values.

    Args:
        values: 1-D array.

    Returns:
        list[int]: Run lengths in order.
    """
    breaks = np.flatnonzero(np.diff(values) != 0) + 1
    edges = np.concatenate([[0], breaks, [len(values)]])
    return np.diff(edges).tolist()


# ---------------------------------------------------------------------------
# Style selection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "height,zone_class,expected",
    [
        (6.0, "residential", "residential"),
        (39.9, "residential", "residential"),
        (40.0, "residential", "residential_highrise"),
        (150.0, "residential", "residential_highrise"),
        (6.0, "commercial", "commercial"),
        (40.0, "commercial", "commercial_highrise"),
    ],
)
def test_build_window_table_style_by_base_and_height(windows, height, zone_class, expected):
    # Act
    table = build_window_table(_get_keys([height], zone_class), windows)

    # Assert
    assert table.style_names[table.style_index[0]] == expected


def test_build_window_table_added_sub_style_is_picked_without_code(windows):
    """A new height band is just another config table."""
    # Arrange
    windows.styles["commercial_midrise"] = dataclasses.replace(
        windows.styles["commercial"], min_height_m=20.0
    )

    # Act
    table = build_window_table(_get_keys([10.0, 25.0, 60.0], "commercial"), windows)

    # Assert
    picked = [table.style_names[i] for i in table.style_index]
    assert picked == ["commercial", "commercial_midrise", "commercial_highrise"]


def test_build_window_table_no_style_for_zone_class_raises(windows):
    # Arrange
    del windows.styles["residential"]

    # Act & Assert — 10 m residential has only the 40 m style left
    with pytest.raises(ValueError, match="residential"):
        build_window_table(_get_keys([10.0], "residential"), windows)


# ---------------------------------------------------------------------------
# Per-building picks
# ---------------------------------------------------------------------------

def test_build_window_table_picks_stay_inside_style_ranges(windows):
    # Act
    table = build_window_table(_get_keys(np.full(500, 20.0), "commercial"), windows)

    # Assert
    style = windows.styles["commercial"]
    for picked, rng in (
        (table.floor_height, style.floor_height_m), (table.pitch, style.pitch_m),
        (table.side_margin, style.side_margin_m),
    ):
        assert picked.min() >= np.float32(rng.lo) and picked.max() <= np.float32(rng.hi)
    assert table.width.min() >= np.float32(style.width_m.lo)


def test_build_window_table_window_fits_its_cell(windows):
    """Width over pitch or height over floor height would overlap neighbors."""
    # Act
    table = build_window_table(_get_keys(np.full(500, 60.0), "commercial"), windows)

    # Assert
    assert (table.width <= table.pitch).all()
    assert (table.height <= table.floor_height).all()


def test_build_window_table_pitch_fill_sets_width_as_share_of_picked_pitch(windows):
    """Buildings with different pitches all get the same share of glass."""
    # Arrange — width_m too narrow to matter
    style = windows.styles["commercial"]
    style.width_m = FloatRange(0.2, 0.2)
    style.pitch_fill = FloatRange(0.8, 0.9)

    # Act
    table = build_window_table(_get_keys(np.full(500, 20.0), "commercial"), windows)

    # Assert
    share = table.width / table.pitch
    assert share.min() >= 0.8 - 1e-6 and share.max() <= 0.9 + 1e-6
    assert np.ptp(share) > 0.08 and np.ptp(table.pitch) > 3.0


def test_build_window_table_full_pitch_fill_makes_windows_touch(windows):
    """Exactly equal, so a continuous band has no hairline gaps."""
    # Arrange
    windows.styles["commercial"].pitch_fill = FloatRange(1.0, 1.0)

    # Act
    table = build_window_table(_get_keys(np.full(500, 20.0), "commercial"), windows)

    # Assert
    np.testing.assert_array_equal(table.width, table.pitch)


@pytest.mark.parametrize(
    "width_m,width,is_widened", [(1.0, 2.0, True), (3.0, 3.0, False), (5.0, 4.0, False)]
)
def test_build_window_table_wider_of_width_and_pitch_fill_wins(
    windows, width_m, width, is_widened
):
    """Pitch fill is a floor under the width, and counts only where it raised it."""
    # Arrange — pitch 4 m, half filled: 2 m
    style = windows.styles["commercial"]
    style.pitch_m = FloatRange(4.0, 4.0)
    style.pitch_fill = FloatRange(0.5, 0.5)
    style.width_m = FloatRange(width_m, width_m)

    # Act
    table = build_window_table(_get_keys([20.0], "commercial"), windows)

    # Assert
    assert table.width[0] == width
    assert table.is_widened[0] == is_widened


def test_build_window_table_pitch_fill_changes_only_the_width(windows):
    """Turning it on must not reshuffle a building's other picks."""
    # Arrange
    keys = _get_keys(np.full(100, 60.0), "commercial")
    before = build_window_table(keys, windows)
    windows.styles["commercial_highrise"].pitch_fill = FloatRange(0.9, 1.0)

    # Act
    after = build_window_table(keys, windows)

    # Assert
    assert (after.width != before.width).any()
    for field in dataclasses.fields(before):
        if field.name not in ("style_names", "width", "is_widened"):
            np.testing.assert_array_equal(getattr(after, field.name), getattr(before, field.name))


def test_build_window_table_neighbors_get_different_window_shapes(windows):
    """The point of per-building ranges: no two buildings look stamped."""
    # Act
    table = build_window_table(_get_keys([20.0, 20.0], "commercial"), windows)

    # Assert
    assert table.width[0] != table.width[1]
    assert table.pitch[0] != table.pitch[1]


def test_build_window_table_is_independent_of_building_order(windows):
    """The CPU pass builds a table over visible buildings, the GPU over all of them."""
    # Arrange
    keys = _get_keys([12.0, 70.0, 5.0], ["commercial", "commercial", "residential"])
    reversed_keys = BuildingKeys(keys.seed[::-1], keys.height[::-1], keys.zone_class[::-1])

    # Act
    table = build_window_table(keys, windows)
    reversed_table = build_window_table(reversed_keys, windows)

    # Assert
    np.testing.assert_array_equal(table.width, reversed_table.width[::-1])
    np.testing.assert_array_equal(_get_floors(table, 1)[0], _get_floors(reversed_table, 1)[0])


def test_build_window_table_color_slice_has_spread_width_inside_range(windows):
    # Arrange — ungrouped residential: the per-window jitter spans the slice
    style = windows.styles["residential"]

    # Act
    table = build_window_table(_get_keys(np.full(200, 6.0), "residential"), windows)

    # Assert
    slice_lo = table.mean_kelvin - table.jitter_k
    slice_hi = table.mean_kelvin + table.jitter_k
    np.testing.assert_allclose(slice_hi - slice_lo, style.building_color_spread_k, rtol=1e-4)
    assert slice_lo.min() >= style.color_temp_k.lo - 0.5
    assert slice_hi.max() <= style.color_temp_k.hi + 0.5


def test_build_window_table_spread_wider_than_range_uses_whole_range(windows):
    # Arrange
    style = windows.styles["residential"]
    style.building_color_spread_k = 99999.0

    # Act
    table = build_window_table(_get_keys([6.0], "residential"), windows)

    # Assert
    assert table.mean_kelvin[0] == pytest.approx(
        (style.color_temp_k.lo + style.color_temp_k.hi) / 2
    )
    assert table.jitter_k[0] == pytest.approx((style.color_temp_k.hi - style.color_temp_k.lo) / 2)


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------

@pytest.fixture
def fixed_windows(windows) -> WindowConfig:
    """Default config with the commercial style's sizes fixed: floor 3.2 m,
    window height 1.1 m, sill 0.9 m, roof 0.6 m, side 0.8 m, pitch 2.4 m."""
    style = windows.styles["commercial"]
    for name, value in (
        ("floor_height_m", 3.2), ("height_m", 1.1), ("width_m", 1.4), ("pitch_m", 2.4),
        ("sill_margin_m", 0.9), ("roof_margin_m", 0.6), ("side_margin_m", 0.8),
    ):
        setattr(style, name, FloatRange(value, value))
    return windows


@pytest.mark.parametrize(
    "height,rows",
    [(1.0, 0), (2.0, 0), (4.5, 1), (6.0, 1), (10.0, 2)],
)
def test_build_window_table_rows(fixed_windows, height, rows):
    """Too short for a window: none. Short of a floor but a window fits: one row."""
    # Act
    table = build_window_table(_get_keys([height], "commercial"), fixed_windows)

    # Assert
    assert table.rows[0] == rows


def test_build_window_table_rows_are_centered_between_margins(fixed_windows):
    # Act — 10 m: usable 8.5, two 3.2 m floors, 2.1 m left over
    table = build_window_table(_get_keys([10.0], "commercial"), fixed_windows)

    # Assert
    assert table.row_base[0] == pytest.approx(0.9 + (8.5 - 6.4) / 2)


@pytest.mark.parametrize(
    "length,cols,base",
    [(10.0, 3, 0.8 + (8.4 - 7.2) / 2), (1.0, 0, 0.8), (3.9, 0, 0.8 + 2.3 / 2)],
)
def test_get_wall_columns(fixed_windows, length, cols, base):
    # Arrange
    table = build_window_table(_get_keys([10.0], "commercial"), fixed_windows)

    # Act
    result = get_wall_columns(table, 0, length)

    # Assert
    assert result[0] == cols
    if cols:
        assert result[1] == pytest.approx(base)


# ---------------------------------------------------------------------------
# Floor runs
# ---------------------------------------------------------------------------

def test_build_window_table_grouped_runs_share_color_and_lit_chance(windows):
    # Arrange
    style = windows.styles["commercial_highrise"]

    # Act
    table = build_window_table(_get_keys(np.full(50, 150.0), "commercial"), windows)

    # Assert — every run (equal Kelvin) has one p; lengths within the range,
    # except the top run, which the roof can cut short
    for b in range(50):
        kelvin, lit_p = _get_floors(table, b)
        lengths = _get_run_lengths(kelvin)
        starts = np.cumsum([0, *lengths[:-1]])
        for start, length in zip(starts, lengths):
            assert len(set(lit_p[start:start + length])) == 1
        assert max(lengths) <= style.floor_run_floors.hi
        assert min(lengths[:-1], default=style.floor_run_floors.lo) >= style.floor_run_floors.lo


def test_build_window_table_full_correlation_turns_whole_runs_on_or_off(windows):
    # Arrange
    windows.styles["commercial_highrise"].floor_lit_correlation = 1.0

    # Act
    table = build_window_table(_get_keys(np.full(50, 150.0), "commercial"), windows)

    # Assert
    assert set(np.unique(table.floor_lit_p)) <= {0.0, 1.0}


@pytest.mark.parametrize("correlation", [0.0, 0.5, 1.0])
def test_build_window_table_lit_share_holds_for_any_correlation(windows, correlation):
    """Correlation moves light between floors; it must not change how much is lit."""
    # Arrange
    style = windows.styles["commercial_highrise"]
    style.floor_lit_correlation = correlation

    # Act
    table = build_window_table(_get_keys(np.full(3000, 120.0), "commercial"), windows)

    # Assert
    assert table.floor_lit_p.mean() == pytest.approx(style.lit_fraction, abs=0.03)


def test_build_window_table_ungrouped_floors_share_center_and_lit_fraction(windows):
    # Act
    table = build_window_table(_get_keys([40.0], "residential"), windows)

    # Assert
    kelvin, lit_p = _get_floors(table, 0)
    assert len(set(kelvin)) == 1 and kelvin[0] == pytest.approx(table.mean_kelvin[0])
    assert (lit_p == np.float32(windows.styles["residential_highrise"].lit_fraction)).all()


# ---------------------------------------------------------------------------
# Per-window draws
# ---------------------------------------------------------------------------

def test_get_window_draws_respect_floor_values_and_ranges(windows):
    # Arrange
    style = windows.styles["commercial_highrise"]
    style.brightness = FloatRange(0.5, 0.9)
    table = build_window_table(_get_keys([150.0], "commercial"), windows)
    rows = np.repeat(np.arange(table.rows[0]), 20)
    cols = np.tile(np.arange(20), table.rows[0])

    # Act
    draws = get_window_draws(table, 0, 3, rows, cols)

    # Assert
    floor_kelvin = table.floor_kelvin[table.floor_start[0] + rows]
    assert (np.abs(draws.kelvin - floor_kelvin) <= table.jitter_k[0] + 1e-3).all()
    assert draws.brightness.min() >= 0.5 and draws.brightness.max() <= 0.9


def test_get_window_draws_lit_follows_floor_probability(windows):
    # Arrange — all floors on or off as whole runs
    windows.styles["commercial_highrise"].floor_lit_correlation = 1.0
    table = build_window_table(_get_keys([150.0], "commercial"), windows)
    rows = np.repeat(np.arange(table.rows[0]), 30)
    cols = np.tile(np.arange(30), table.rows[0])

    # Act
    draws = get_window_draws(table, 0, 0, rows, cols)

    # Assert — a dark run has no lit window, a lit run has every window lit
    floor_p = table.floor_lit_p[table.floor_start[0] + rows]
    assert not draws.lit[floor_p == 0.0].any()
    assert draws.lit[floor_p == 1.0].all()


def test_get_window_draws_ungrouped_colors_cover_the_building_slice(windows):
    """Residential windows each pick a color; they must not collapse to the center."""
    # Arrange
    windows.styles["residential"].color_temp_k = KelvinRange(2000.0, 4000.0)
    windows.styles["residential"].building_color_spread_k = 2000.0
    table = build_window_table(_get_keys([6.0], "residential"), windows)
    cols = np.arange(400)

    # Act
    draws = get_window_draws(table, 0, 0, np.zeros(400, dtype=int), cols)

    # Assert
    assert draws.kelvin.min() < 2200.0 and draws.kelvin.max() > 3800.0
