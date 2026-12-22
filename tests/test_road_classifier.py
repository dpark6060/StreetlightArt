# Radical
"""Tests for streets_at_night.data.road_classifier.classify_roads."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString

from streets_at_night.data.road_classifier import classify_roads
from streets_at_night.models.road_types import RoadType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_roads_gdf(highway_values: list) -> gpd.GeoDataFrame:
    """Build a minimal GeoDataFrame with a highway column for testing."""
    return gpd.GeoDataFrame(
        {
            "highway": highway_values,
            "geometry": [LineString([(0, 0), (1, 1)])] * len(highway_values),
        },
        crs="EPSG:4326",
    )


# ---------------------------------------------------------------------------
# Classification — mapped types
# ---------------------------------------------------------------------------

def test_classify_roads_motorway_returns_highway_type():
    # Arrange
    gdf = make_roads_gdf(["motorway"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 1
    assert result.iloc[0]["road_type"] == RoadType.HIGHWAY


@pytest.mark.parametrize("tag", ["motorway_link", "trunk_link"])
def test_classify_roads_highway_links_return_ramp_type(tag):
    # Arrange
    gdf = make_roads_gdf([tag])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 1
    assert result.iloc[0]["road_type"] == RoadType.HIGHWAY_RAMP


def test_classify_roads_primary_returns_major_road_type():
    # Arrange
    gdf = make_roads_gdf(["primary"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 1
    assert result.iloc[0]["road_type"] == RoadType.MAJOR_ROAD


def test_classify_roads_secondary_link_returns_major_road_type():
    # Arrange
    gdf = make_roads_gdf(["secondary_link"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 1
    assert result.iloc[0]["road_type"] == RoadType.MAJOR_ROAD


def test_classify_roads_tertiary_returns_collector_type():
    # Arrange
    gdf = make_roads_gdf(["tertiary"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 1
    assert result.iloc[0]["road_type"] == RoadType.COLLECTOR


def test_classify_roads_residential_returns_residential_type():
    # Arrange
    gdf = make_roads_gdf(["residential"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 1
    assert result.iloc[0]["road_type"] == RoadType.RESIDENTIAL


def test_classify_roads_living_street_returns_residential_type():
    # Arrange
    gdf = make_roads_gdf(["living_street"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 1
    assert result.iloc[0]["road_type"] == RoadType.RESIDENTIAL


def test_classify_roads_service_returns_service_type():
    # Arrange
    gdf = make_roads_gdf(["service"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 1
    assert result.iloc[0]["road_type"] == RoadType.SERVICE


def test_classify_roads_unclassified_returns_minor_type():
    # Arrange
    gdf = make_roads_gdf(["unclassified"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 1
    assert result.iloc[0]["road_type"] == RoadType.MINOR


# ---------------------------------------------------------------------------
# Dropped types — ignored set
# ---------------------------------------------------------------------------

def test_classify_roads_footway_is_dropped():
    # Arrange
    gdf = make_roads_gdf(["footway"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 0


def test_classify_roads_cycleway_is_dropped():
    # Arrange
    gdf = make_roads_gdf(["cycleway"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 0


def test_classify_roads_path_is_dropped():
    # Arrange
    gdf = make_roads_gdf(["path"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 0


def test_classify_roads_steps_is_dropped():
    # Arrange
    gdf = make_roads_gdf(["steps"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 0


# ---------------------------------------------------------------------------
# Dropped types — unrecognized tags
# ---------------------------------------------------------------------------

def test_classify_roads_unknown_tag_is_dropped():
    # Arrange
    gdf = make_roads_gdf(["unknown_future_tag"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 0


# ---------------------------------------------------------------------------
# List-valued highway tags
# ---------------------------------------------------------------------------

def test_classify_roads_list_highway_tag_classified_by_first_match():
    # Arrange — list value with motorway first; should resolve to HIGHWAY
    gdf = make_roads_gdf([["motorway", "residential"]])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 1
    assert result.iloc[0]["road_type"] == RoadType.HIGHWAY


# ---------------------------------------------------------------------------
# Mixed input
# ---------------------------------------------------------------------------

def test_classify_roads_mixed_input_returns_only_valid_types():
    # Arrange — motorway (keep HIGHWAY), footway (drop), unknown_tag (drop), residential (keep RESIDENTIAL)
    gdf = make_roads_gdf(["motorway", "footway", "unknown_tag", "residential"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 2
    road_types = list(result["road_type"])
    assert RoadType.HIGHWAY in road_types
    assert RoadType.RESIDENTIAL in road_types


# ---------------------------------------------------------------------------
# Column presence
# ---------------------------------------------------------------------------

def test_classify_roads_returns_road_type_column():
    # Arrange
    gdf = make_roads_gdf(["motorway", "residential"])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert "road_type" in result.columns
    assert all(isinstance(v, RoadType) for v in result["road_type"])


# ---------------------------------------------------------------------------
# Reverse-duplicate edges and oneway
# ---------------------------------------------------------------------------


def make_graph_edges(rows: list) -> gpd.GeoDataFrame:
    """Build edges like osmnx graph_to_gdfs output: (u, v, key, oneway, coords)."""
    return gpd.GeoDataFrame(
        {
            "u": [r[0] for r in rows],
            "v": [r[1] for r in rows],
            "key": [r[2] for r in rows],
            "oneway": [r[3] for r in rows],
            "highway": ["residential"] * len(rows),
            "geometry": [LineString(r[4]) for r in rows],
        },
        crs="EPSG:4326",
    )


def test_classify_roads_drops_reverse_copy_of_two_way_edge():
    # Arrange — one two-way street stored once per direction
    gdf = make_graph_edges([
        (1, 2, 0, False, [(0, 0), (1, 0)]),
        (2, 1, 0, False, [(1, 0), (0, 0)]),
    ])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 1


def test_classify_roads_keeps_both_carriageways_of_divided_road():
    # Arrange — two one-way ways between the same nodes, opposite directions
    gdf = make_graph_edges([
        (1, 2, 0, True, [(0, 0), (1, 0)]),
        (2, 1, 0, True, [(1, 0.001), (0, 0.001)]),
    ])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 2


def test_classify_roads_keeps_parallel_two_way_edges_with_different_keys():
    # Arrange
    gdf = make_graph_edges([
        (1, 2, 0, False, [(0, 0), (1, 0)]),
        (2, 1, 0, False, [(1, 0), (0, 0)]),
        (1, 2, 1, False, [(0, 0), (0.5, 0.5), (1, 0)]),
        (2, 1, 1, False, [(1, 0), (0.5, 0.5), (0, 0)]),
    ])

    # Act
    result = classify_roads(gdf)

    # Assert
    assert len(result) == 2


def test_classify_roads_without_oneway_column_marks_two_way():
    # Act
    result = classify_roads(make_roads_gdf(["residential"]))

    # Assert
    assert list(result["oneway"]) == [False]


@pytest.mark.parametrize("raw, expected", [(True, True), ("True", True), (False, False), (None, False)])
def test_classify_roads_normalizes_oneway_values(raw, expected):
    # Arrange
    gdf = make_roads_gdf(["residential"])
    gdf["oneway"] = [raw]

    # Act
    result = classify_roads(gdf)

    # Assert
    assert bool(result["oneway"].iloc[0]) is expected
