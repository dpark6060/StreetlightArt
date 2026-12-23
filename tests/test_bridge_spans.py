# Radical
"""Tests for streets_at_night.data.bridge_spans."""

import geopandas as gpd
import pytest
from shapely.geometry import LineString

from streets_at_night.data.bridge_spans import add_bridge_spans, parse_layer
from streets_at_night.models.road_segment import BridgeSpan

_POINTS = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.5), (3.0, 0.5), (4.0, 0.0)]


def _make_roads(*lines: list) -> gpd.GeoDataFrame:
    """Roads with the given point lists."""
    return gpd.GeoDataFrame({"geometry": [LineString(line) for line in lines]}, crs="EPSG:4326")


def _make_bridges(*pieces: tuple) -> gpd.GeoDataFrame:
    """Bridge pieces from (first point index, bridge tag, layer tag, reversed) tuples."""
    lines = [
        LineString([_POINTS[k], _POINTS[k + 1]][::-1 if is_reversed else 1])
        for k, _, _, is_reversed in pieces
    ]
    return gpd.GeoDataFrame(
        {"bridge": [p[1] for p in pieces], "layer": [p[2] for p in pieces], "geometry": lines},
        crs="EPSG:4326",
    )


@pytest.mark.parametrize("value, expected", [
    ("2", 2), ("-1", -1), (None, 1), (float("nan"), 1), ("1;2", 1), ("upper", 1),
])
def test_parse_layer_reads_whole_numbers_and_defaults_to_one(value, expected):
    """A missing or unreadable layer tag means layer 1."""
    # Act / Assert
    assert parse_layer(value) == expected


def test_add_bridge_spans_marks_only_the_bridge_part_of_a_merged_edge():
    """A long edge with one bridge in it is raised only along that bridge."""
    # Arrange
    bridges = _make_bridges((1, "yes", "2", False), (2, "yes", "2", True))

    # Act
    roads = add_bridge_spans(_make_roads(_POINTS), bridges)

    # Assert — both pieces, whichever way they run, join into one span
    assert roads["bridge_spans"].iloc[0] == (BridgeSpan(1, 3, 2),)


def test_add_bridge_spans_splits_where_the_layer_changes():
    """Neighboring pieces on different layers stay separate spans."""
    # Arrange
    bridges = _make_bridges((1, "yes", "1", False), (2, "viaduct", "2", False))

    # Act
    roads = add_bridge_spans(_make_roads(_POINTS), bridges)

    # Assert
    assert roads["bridge_spans"].iloc[0] == (BridgeSpan(1, 2, 1), BridgeSpan(2, 3, 2))


@pytest.mark.parametrize("tag", ["no", "low_water_crossing"])
def test_add_bridge_spans_ignores_values_that_do_not_raise_the_road(tag):
    """Fords and explicit non-bridges stay on the ground."""
    # Act
    roads = add_bridge_spans(_make_roads(_POINTS), _make_bridges((1, tag, None, False)))

    # Assert
    assert roads["bridge_spans"].iloc[0] == ()


def test_add_bridge_spans_leaves_a_road_that_only_touches_a_bridge():
    """A side road meeting the end of a bridge has no span of its own."""
    # Arrange
    side_road = [(1.0, 0.0), (1.0, 5.0)]
    source = _make_roads(_POINTS, side_road)

    # Act
    roads = add_bridge_spans(source, _make_bridges((1, "yes", None, False)))

    # Assert
    assert roads["bridge_spans"].tolist() == [(BridgeSpan(1, 2, 1),), ()]
    assert "bridge_spans" not in source.columns
