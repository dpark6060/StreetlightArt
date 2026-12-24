# Radical
"""Unit tests for data.properties: commercial zones split into properties."""

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, box

from streets_at_night.data.properties import PropertyBuilder, ServiceRoads, group_buildings
from streets_at_night.data.road_lines import RoadLines
from streets_at_night.models.road_segment import RoadSegment
from streets_at_night.models.road_types import RoadType

ZONE = box(0, 0, 400, 200)
WEST_STORE, EAST_STORE = box(50, 80, 100, 120), box(300, 80, 350, 120)


@pytest.fixture
def road() -> RoadSegment:
    """A street along x = 200, through the middle of the zone."""
    return RoadSegment(
        geometry=np.array([[200.0, -50.0, 0.0], [200.0, 250.0, 0.0]]),
        road_type=RoadType.COLLECTOR, width=10.0,
    )


def _get_ground(property_):
    return shapely.union_all(property_.ground)


def test_build_road_divides_the_zone_and_keeps_its_own_ground(road):
    properties = PropertyBuilder(RoadLines([road]), ServiceRoads.empty()).build(
        ZONE, [WEST_STORE, EAST_STORE])
    properties.sort(key=lambda p: p.buildings[0].bounds)

    assert [p.buildings for p in properties] == [[WEST_STORE], [EAST_STORE]]
    for p in properties:
        assert _get_ground(p).distance(LineString([(200, 0), (200, 200)])) >= 7.9
    np.testing.assert_allclose(properties[0].road_direction, (1.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(properties[1].road_direction, (-1.0, 0.0), atol=1e-6)


def test_build_ground_goes_to_the_nearest_building_and_covers_the_zone():
    properties = PropertyBuilder(RoadLines([]), ServiceRoads.empty()).build(
        ZONE, [WEST_STORE, EAST_STORE])

    west, east = (_get_ground(p) for p in properties)
    assert west.contains(box(1, 1, 190, 70)) and east.contains(box(210, 1, 399, 70))
    assert west.intersection(east).area < 1e-3
    assert west.area + east.area == pytest.approx(400 * 200 - 2 * 50 * 40)


def test_build_block_without_buildings_is_a_property(road):
    properties = PropertyBuilder(RoadLines([road]), ServiceRoads.empty()).build(
        ZONE, [WEST_STORE])

    assert sorted(len(p.buildings) for p in properties) == [0, 1]


def test_build_tells_aisles_from_driveways():
    aisle, driveway = LineString([(20, 20), (60, 20)]), LineString([(20, 40), (60, 40)])
    far = LineString([(900, 900), (950, 900)])
    services = ServiceRoads([aisle, driveway, far], np.array([True, False, False]))

    (only,) = PropertyBuilder(RoadLines([]), services).build(ZONE, [WEST_STORE])

    assert [line.length for line in only.aisles] == [40.0]
    assert [line.bounds for line in only.driveways] == [driveway.bounds]


def test_group_buildings_keeps_strip_mall_units_together():
    units = [box(x, 0, x + 50, 60) for x in (0, 50, 100)]

    assert group_buildings([*units, box(155, 0, 205, 60)]) == [units, [box(155, 0, 205, 60)]]


def test_build_buildings_close_together_splits_without_losing_ground():
    left, right = box(100, 50, 150, 100), box(151, 50, 201, 100)

    properties = PropertyBuilder(RoadLines([]), ServiceRoads.empty()).build(ZONE, [left, right])

    assert sum(_get_ground(p).area for p in properties) == pytest.approx(400 * 200 - 5000)


def test_group_buildings_merges_only_small_neighbors():
    small = [box(0, 0, 10, 10), box(20, 0, 30, 10), box(40, 0, 50, 10)]
    large, distant = box(55, 0, 105, 50), box(300, 0, 310, 10)

    assert group_buildings([*small, large, distant]) == [small, [large], [distant]]
