# Radical
"""Outlines of water from OSM features."""

import geopandas as gpd
import numpy as np
import pytest
import shapely

from streets_at_night.camera.coordinates import create_transformer
from streets_at_night.data.water_shapes import build_water, find_sea
from streets_at_night.models.water import WaterKind

# (north, south, east, west), about 11 by 9 km.
_BBOX = (34.1, 34.0, -117.0, -117.1)
_MAP = shapely.box(0.0, 0.0, 10.0, 10.0)


def _build_features(rows: list[tuple]) -> gpd.GeoDataFrame:
    """OSM features from (natural, water, intermittent, geometry) rows."""
    columns = ["natural", "water", "intermittent", "geometry"]
    return gpd.GeoDataFrame(
        [dict(zip(columns, row)) for row in rows], columns=columns, crs="EPSG:4326")


def _build_square(west: float, south: float, side: float = 0.01) -> shapely.Polygon:
    """A square in degrees."""
    return shapely.box(west, south, west + side, south + side)


@pytest.mark.parametrize("ends, sea_x", [((-1.0, 11.0), 7.5), ((11.0, -1.0), 2.5)])
def test_find_sea_is_on_the_right_of_the_coastline(ends, sea_x):
    """The same line drawn north and drawn south."""
    # Arrange
    coast = np.array([shapely.LineString([(5.0, ends[0]), (5.0, ends[1])])])

    # Act
    sea = find_sea(coast, _MAP)

    # Assert
    assert shapely.union_all(sea).area == pytest.approx(50.0)
    assert shapely.union_all(sea).centroid.x == pytest.approx(sea_x)


def test_find_sea_without_a_coastline_is_none():
    assert find_sea(np.array([], dtype=object), _MAP) == []


def test_build_water_island_is_land_in_the_sea():
    """osmnx gives a closed coastline as a polygon, here turned the wrong way."""
    # Arrange
    island = shapely.Polygon(_build_square(-117.05, 34.05).exterior.coords[::-1])
    transformer = create_transformer(34.05, -117.05)

    # Act
    water = build_water(
        _build_features([("coastline", None, None, island)]), _BBOX, transformer)

    # Assert
    inside = transformer.wgs84_to_enu_batch(np.array([34.055]), np.array([-117.045]))[0, :2]
    outside = transformer.wgs84_to_enu_batch(np.array([34.02]), np.array([-117.08]))[0, :2]
    assert [body.kind for body in water.bodies] == [WaterKind.SEA]
    assert not water.bodies[0].polygon.contains(shapely.Point(inside))
    assert water.bodies[0].polygon.contains(shapely.Point(outside))


def test_build_water_sorts_lakes_and_rivers_and_skips_what_is_dry():
    # Arrange
    rows = [
        ("water", "lake", None, _build_square(-117.09, 34.01)),
        ("water", "river", None, _build_square(-117.07, 34.01)),
        (None, None, None, _build_square(-117.05, 34.01)),  # an old riverbank
        ("water", "basin", None, _build_square(-117.03, 34.01)),
        ("water", None, "yes", _build_square(-117.09, 34.05)),
    ]

    # Act
    water = build_water(_build_features(rows), _BBOX, create_transformer(34.05, -117.05))

    # Assert
    assert [body.kind for body in water.bodies] == [
        WaterKind.LAKE, WaterKind.RIVER, WaterKind.RIVER]


def test_build_water_skips_ponds_but_keeps_small_pieces_of_a_large_river():
    # Arrange: a pond, and a river in ten touching pieces, all of about 0.1 km2
    pond = _build_square(-117.09, 34.01, 0.003)
    river = [_build_square(-117.05 + 0.003 * piece, 34.05, 0.003) for piece in range(10)]
    rows = [("water", "pond", None, pond), *[("water", "river", None, part) for part in river]]

    # Act
    water = build_water(_build_features(rows), _BBOX, create_transformer(34.05, -117.05))

    # Assert
    assert [body.kind for body in water.bodies] == [WaterKind.RIVER] * 10


def test_build_water_lake_is_cut_off_past_the_map_and_the_cut_is_no_shore():
    # Arrange: a lake that goes on for a degree
    lake = shapely.box(-117.05, 34.05, -116.0, 35.0)

    # Act
    body = build_water(
        _build_features([("water", None, None, lake)]), _BBOX,
        create_transformer(34.05, -117.05)).bodies[0]

    # Assert: only its southwest corner is on land
    assert body.polygon.area < 20_000.0**2
    np.testing.assert_allclose(body.shore, 0.0, atol=1.0)


def test_build_water_nothing_mapped_has_no_bodies():
    # Act
    water = build_water(_build_features([]), _BBOX, create_transformer(34.05, -117.05))

    # Assert
    assert water.bodies == ()
