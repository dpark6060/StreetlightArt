# Radical
"""Tests for streets_at_night.data.osm_loader cache correctness.

Covers three bugs in the OSM cache round-trip:
  A. list-valued OSM tags getting stringified by the GPKG round-trip
  B. schema divergence between first-run and cached-run GeoDataFrames
  C. cache key not being sensitive to per-loader download params
"""

from pathlib import Path
from unittest import mock

import geopandas as gpd
import pytest
import requests
from osmnx._errors import InsufficientResponseError, ResponseStatusCodeError
from shapely.geometry import LineString, Point, Polygon

from streets_at_night.data import osm_loader
from streets_at_night.data.osm_loader import (
    _cache_path,
    _save_to_gpkg,
    load_bridges,
    load_building_parts,
    load_roads,
    load_service_roads,
    load_water,
)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

_BBOX = (34.20, 34.10, -117.20, -117.30)


def _make_roads_gdf(highway_values: list) -> gpd.GeoDataFrame:
    """Build a minimal roads GeoDataFrame with a highway column for testing."""
    return gpd.GeoDataFrame(
        {
            "highway": highway_values,
            "geometry": [LineString([(0, 0), (1, 1)])] * len(highway_values),
        },
        crs="EPSG:4326",
    )


# ---------------------------------------------------------------------------
# Bug A — list-valued cells are scalarized before the GPKG round-trip
# ---------------------------------------------------------------------------


def test_save_to_gpkg_scalarizes_list_valued_cells_on_round_trip(tmp_path):
    # Arrange — a list-valued highway cell, as osmnx produces for merged ways
    gdf = _make_roads_gdf([["residential", "unclassified"]])
    path = tmp_path / "roads.gpkg"

    # Act
    _save_to_gpkg(gdf, path, keep_cols=["geometry", "highway"])
    result = gpd.read_file(path)

    # Assert — the round-tripped value is the scalar first element, not a
    # stringified list
    assert result["highway"].iloc[0] == "residential"


def test_save_to_gpkg_empty_list_cell_does_not_raise(tmp_path):
    # Arrange — an empty-list highway cell should not raise IndexError
    gdf = _make_roads_gdf([[]])
    path = tmp_path / "roads.gpkg"

    # Act
    _save_to_gpkg(gdf, path, keep_cols=["geometry", "highway"])
    result = gpd.read_file(path)

    # Assert — falls through to a missing value, not a crash
    assert result["highway"].iloc[0] is None


def test_save_to_gpkg_colon_column_survives_round_trip(tmp_path):
    # Arrange — a "building:levels" column, as OSM building footprints carry
    gdf = gpd.GeoDataFrame(
        {
            "geometry": [LineString([(0, 0), (1, 1)])],
            "building:levels": ["3"],
        },
        crs="EPSG:4326",
    )
    path = tmp_path / "buildings.gpkg"

    # Act
    _save_to_gpkg(gdf, path, keep_cols=["geometry", "building:levels"])
    result = gpd.read_file(path)

    # Assert — the colon-bearing column name and its value both survive.
    # If GDAL sanitizes the colon out of the column name, this fails and
    # signals a real bug: building:levels silently breaks downstream.
    assert "building:levels" in result.columns
    assert result["building:levels"].iloc[0] == "3"


# ---------------------------------------------------------------------------
# Bug B — cold and warm loads return identical schemas
# ---------------------------------------------------------------------------


def test_load_roads_cold_and_warm_return_identical_schema(tmp_path):
    # Arrange — a raw-shaped GDF like osmnx's graph_to_gdfs output, with
    # extra columns and a list-valued highway cell
    raw_gdf = gpd.GeoDataFrame(
        {
            "highway": [["residential", "unclassified"]],
            "name": ["Main St"],
            "osmid": [123],
            "oneway": [False],
            "length": [42.0],
            "maxspeed": ["25 mph"],
            "some_other_osm_column": ["irrelevant"],
            "geometry": [LineString([(0, 0), (1, 1)])],
        },
        crs="EPSG:4326",
    )

    with mock.patch.object(osm_loader, "_download_roads", return_value=raw_gdf):
        cold_result = load_roads(_BBOX, tmp_path)
        warm_result = load_roads(_BBOX, tmp_path)

    # Assert — identical columns and dtypes regardless of cache state
    assert list(cold_result.columns) == list(warm_result.columns)
    assert list(cold_result.dtypes) == list(warm_result.dtypes)
    assert cold_result["highway"].iloc[0] == "residential"
    assert warm_result["highway"].iloc[0] == "residential"


# ---------------------------------------------------------------------------
# Bridges — their own file, so existing roads files stay valid
# ---------------------------------------------------------------------------


@pytest.fixture
def unmerged_edges() -> gpd.GeoDataFrame:
    """Edges as osmnx returns them unmerged: one bridge piece, one plain road."""
    return gpd.GeoDataFrame(
        {
            "highway": ["primary", "primary"], "bridge": ["yes", None],
            "geometry": [LineString([(0, 0), (1, 1)]), LineString([(1, 1), (2, 2)])],
        },
        crs="EPSG:4326",
    )


def test_load_bridges_keeps_only_bridge_pieces_and_caches_them(tmp_path, unmerged_edges):
    """An area with no layer tags at all still gets a layer column."""
    # Arrange
    with mock.patch.object(osm_loader.ox, "graph_from_bbox", autospec=True) as graph, \
            mock.patch.object(osm_loader.ox, "graph_to_gdfs", autospec=True,
                              return_value=unmerged_edges):
        # Act
        cold = load_bridges(_BBOX, tmp_path)
        warm = load_bridges(_BBOX, tmp_path)

    # Assert
    graph.assert_called_once()
    assert graph.call_args.kwargs["simplify"] is False
    assert cold["bridge"].tolist() == warm["bridge"].tolist() == ["yes"]
    assert cold["layer"].isna().all()


@pytest.mark.parametrize("error", [
    requests.ConnectionError, requests.ReadTimeout, ResponseStatusCodeError,
    InsufficientResponseError,
])
def test_load_bridges_failed_download_returns_none_and_caches_nothing(tmp_path, error):
    """However the download fails, the caller is told and can try again later."""
    # Arrange
    with mock.patch.object(osm_loader.ox, "graph_from_bbox", autospec=True, side_effect=error):
        # Act
        bridges = load_bridges(_BBOX, tmp_path)

    # Assert
    assert bridges is None
    assert list((tmp_path / "osm").iterdir()) == []


def test_load_bridges_offline_does_not_wait_and_restores_osmnx_settings(tmp_path):
    """osmnx itself runs here: with its rate limit on, it would sleep 60 s offline."""
    # Arrange
    settings = osm_loader.ox.settings
    before = (settings.useful_tags_way, settings.overpass_rate_limit)
    with mock.patch("requests.get", autospec=True, side_effect=requests.ConnectionError), \
            mock.patch("requests.post", autospec=True,
                       side_effect=requests.ConnectionError) as post, \
            mock.patch("time.sleep", autospec=True) as sleep:
        # Act
        bridges = load_bridges(_BBOX, tmp_path)

    # Assert
    assert bridges is None
    post.assert_called_once()
    assert sum(call.args[0] for call in sleep.call_args_list) == 0
    assert (settings.useful_tags_way, settings.overpass_rate_limit) == before


def test_load_bridges_interrupted_write_leaves_no_file(tmp_path, unmerged_edges):
    """A write that dies halfway must not leave a file that breaks the next load."""
    # Arrange
    def write_half(gdf, path, **kwargs):
        """Write some bytes, then fail."""
        Path(path).write_bytes(b"half a file")
        raise KeyboardInterrupt

    with mock.patch.object(osm_loader, "_download_bridges", autospec=True,
                           return_value=unmerged_edges.assign(layer=None)):
        with mock.patch.object(gpd.GeoDataFrame, "to_file", autospec=True,
                               side_effect=write_half), pytest.raises(KeyboardInterrupt):
            load_bridges(_BBOX, tmp_path)

        # Act
        bridges = load_bridges(_BBOX, tmp_path)

    # Assert
    assert len(bridges) == 2
    assert [path.suffix for path in (tmp_path / "osm").iterdir()] == [".gpkg"]


def test_load_roads_reads_a_file_without_bridge_columns_and_leaves_it_alone(tmp_path):
    """A roads file written before bridges existed loads without a download."""
    # Arrange
    path = _cache_path(tmp_path, "roads", _BBOX, osm_loader._ROADS_PARAMS)
    _save_to_gpkg(_make_roads_gdf(["primary"]), path, keep_cols=["geometry", "highway"])
    before = path.read_bytes()

    with mock.patch.object(osm_loader, "_download_roads", autospec=True) as download:
        # Act
        roads = load_roads(_BBOX, tmp_path)

    # Assert
    download.assert_not_called()
    assert roads["highway"].tolist() == ["primary"]
    assert path.read_bytes() == before


# ---------------------------------------------------------------------------
# Bug C — cache key incorporates params and schema version, not just bbox
# ---------------------------------------------------------------------------


def test_cache_path_different_params_produce_different_paths(tmp_path):
    # Arrange
    params_a = {"network_type": "drive"}
    params_b = {"network_type": "walk"}

    # Act
    path_a = _cache_path(tmp_path, "roads", _BBOX, params_a)
    path_b = _cache_path(tmp_path, "roads", _BBOX, params_b)

    # Assert
    assert path_a != path_b


def test_cache_path_same_bbox_as_list_or_tuple_produces_same_path(tmp_path):
    # Arrange
    params = {"network_type": "drive"}
    bbox_tuple = _BBOX
    bbox_list = list(_BBOX)

    # Act
    path_tuple = _cache_path(tmp_path, "roads", bbox_tuple, params)
    path_list = _cache_path(tmp_path, "roads", bbox_list, params)

    # Assert
    assert path_tuple == path_list


# ---------------------------------------------------------------------------
# Service roads
# ---------------------------------------------------------------------------


def test_load_service_roads_keeps_lines_and_caches_them(tmp_path):
    # Arrange: a driveway line and a service area mapped as a polygon
    features = gpd.GeoDataFrame(
        {"service": ["driveway", None], "geometry": [
            LineString([(0, 0), (1, 1)]), Polygon([(0, 0), (1, 0), (1, 1)])]},
        crs="EPSG:4326",
    )
    with mock.patch.object(
        osm_loader.ox, "features_from_bbox", autospec=True, return_value=features
    ) as download:
        # Act
        cold = load_service_roads(_BBOX, tmp_path)
        warm = load_service_roads(_BBOX, tmp_path)

    # Assert
    download.assert_called_once()
    assert cold["service"].tolist() == warm["service"].tolist() == ["driveway"]


def test_load_building_parts_keeps_areas_and_caches_them(tmp_path):
    # Arrange: a part, and a stray line tagged as one
    features = gpd.GeoDataFrame(
        {"building:part": ["yes", "yes"], "height": ["170", None], "min_height": ["150", None],
         "roof:shape": ["dome", None],
         "geometry": [Polygon([(0, 0), (1, 0), (1, 1)]), LineString([(0, 0), (1, 1)])]},
        crs="EPSG:4326",
    )
    with mock.patch.object(
        osm_loader.ox, "features_from_bbox", autospec=True, return_value=features
    ) as download:
        # Act
        load_building_parts(_BBOX, tmp_path)
        parts = load_building_parts(_BBOX, tmp_path)

    # Assert
    download.assert_called_once()
    assert parts[["height", "min_height", "roof:shape"]].values.tolist() == [["170", "150", "dome"]]


def test_load_building_parts_none_mapped_or_offline(tmp_path):
    with mock.patch.object(osm_loader.ox, "features_from_bbox", autospec=True,
                           side_effect=[requests.ConnectionError, InsufficientResponseError]):
        # Act & Assert: a failure isn't cached, an empty answer is
        assert load_building_parts(_BBOX, tmp_path) is None
        assert len(load_building_parts(_BBOX, tmp_path)) == 0
        assert len(load_building_parts(_BBOX, tmp_path)) == 0


def test_load_water_keeps_areas_and_coastline_and_caches_them(tmp_path):
    # Arrange: a lake, a coastline, and a spring mapped as a point
    features = gpd.GeoDataFrame(
        {"natural": ["water", "coastline", "water"], "water": ["lake", None, None],
         "geometry": [Polygon([(0, 0), (1, 0), (1, 1)]), LineString([(0, 0), (1, 1)]),
                      Point(0, 0)]},
        crs="EPSG:4326",
    )
    with mock.patch.object(
        osm_loader.ox, "features_from_bbox", autospec=True, return_value=features
    ) as download:
        # Act
        load_water(_BBOX, tmp_path)
        water = load_water(_BBOX, tmp_path)

    # Assert: a tag nothing here has is still a column
    download.assert_called_once()
    assert water["natural"].tolist() == ["water", "coastline"]
    assert water["intermittent"].isna().all()


def test_load_water_none_mapped_or_offline(tmp_path):
    with mock.patch.object(osm_loader.ox, "features_from_bbox", autospec=True,
                           side_effect=[requests.ConnectionError, InsufficientResponseError]):
        # Act & Assert: a failure isn't cached, an empty answer is
        assert load_water(_BBOX, tmp_path) is None
        assert len(load_water(_BBOX, tmp_path)) == 0
        assert len(load_water(_BBOX, tmp_path)) == 0


def test_load_service_roads_none_mapped_is_an_empty_cached_result(tmp_path):
    with mock.patch.object(osm_loader.ox, "features_from_bbox", autospec=True,
                           side_effect=InsufficientResponseError) as download:
        load_service_roads(_BBOX, tmp_path)
        lines = load_service_roads(_BBOX, tmp_path)

    download.assert_called_once()
    assert len(lines) == 0


@pytest.mark.parametrize("error", [requests.ConnectionError, ResponseStatusCodeError])
def test_load_service_roads_failed_download_returns_none_and_caches_nothing(tmp_path, error):
    with mock.patch.object(osm_loader.ox, "features_from_bbox", autospec=True, side_effect=error):
        assert load_service_roads(_BBOX, tmp_path) is None

    assert list((tmp_path / "osm").iterdir()) == []
