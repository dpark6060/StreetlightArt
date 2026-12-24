# Radical
"""Unit tests for data.road_lines and data.house_lots."""

import numpy as np
import pytest
import shapely
from shapely.geometry import box

from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import HouseConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.data.house_lots import build_roadside_houses, drop_overlapping
from streets_at_night.data.road_lines import RoadLines
from streets_at_night.data.zone_builder import _HOUSE_ROAD_GAP_M, _build_synthetic_lots
from streets_at_night.models.road_segment import RoadSegment
from streets_at_night.models.road_types import RoadType


def _road(points, road_type=RoadType.RESIDENTIAL, width=8.0):
    return RoadSegment(
        geometry=np.array([(x, y, 0.0) for x, y in points], dtype=float),
        road_type=road_type, width=width,
    )


@pytest.fixture
def house_config() -> HouseConfig:
    return dataclass_from_dict(HouseConfig, DEFAULTS["zones"]["house"])


@pytest.fixture
def curved_streets():
    """A curving street and one that crosses it."""
    angles = np.radians(np.arange(0, 91, 5))
    curve = [(150 * np.cos(a), 150 * np.sin(a)) for a in angles]
    return [_road(curve), _road([(0.0, 0.0), (250.0, 250.0)])]


def test_synthetic_lots_stay_clear_of_every_road(house_config, curved_streets):
    lots = _build_synthetic_lots(box(-50, -50, 250, 250), house_config, RoadLines(curved_streets))

    assert len(lots) > 20
    for road in curved_streets:
        line = shapely.linestrings(road.geometry[:, :2])
        assert shapely.distance(lots, line).min() >= road.width / 2 + _HOUSE_ROAD_GAP_M


def test_synthetic_lots_do_not_overlap(house_config, curved_streets):
    lots = _build_synthetic_lots(box(-50, -50, 250, 250), house_config, RoadLines(curved_streets))

    first, second = shapely.STRtree(lots).query(lots, predicate="intersects")
    assert (first == second).all()


def test_roadside_houses_face_a_curving_road(house_config, curved_streets):
    """On a circle about the origin, a house facing the road has its depth along the radius."""
    houses = build_roadside_houses(box(-50, -50, 250, 250), house_config,
                                   RoadLines(curved_streets[:1]))

    for house in houses:
        corners = np.array(house.exterior.coords)
        depth = corners[2] - corners[1]
        center = np.array(house.centroid.coords[0])
        cosine = abs(depth @ center) / np.linalg.norm(depth) / np.linalg.norm(center)
        assert cosine > np.cos(np.radians(4))


def test_roadside_houses_stand_at_the_setback(house_config):
    houses = build_roadside_houses(box(0, -60, 300, 60), house_config,
                                   RoadLines([_road([(0, 0), (300, 0)])]))

    assert len(houses) == 2 * int(300 // house_config.lot_width)
    gaps = shapely.distance(houses, shapely.linestrings([(0, 0), (300, 0)]))
    np.testing.assert_allclose(gaps, 4.0 + house_config.setback)


def test_synthetic_lots_without_local_roads_use_the_grid_but_skip_the_highway(house_config):
    highway = _road([(0, 100), (200, 100)], RoadType.HIGHWAY, width=20.0)

    lots = _build_synthetic_lots(box(0, 0, 200, 200), house_config, RoadLines([highway]))

    assert len(lots) > 20
    assert shapely.distance(lots, shapely.linestrings([(0, 100), (200, 100)])).min() >= 15.0


def test_drop_overlapping_keeps_a_house_whose_only_rival_was_dropped():
    houses = [box(0, 0, 10, 10), box(8, 0, 18, 10), box(16, 0, 26, 10)]

    assert drop_overlapping(houses) == [houses[0], houses[2]]


def test_road_lines_without_roads_is_harmless():
    roads = RoadLines([])

    assert roads.are_clear([box(0, 0, 1, 1)], 5.0).tolist() == [True]
    assert roads.get_corridor(box(0, 0, 1, 1), 3.0).is_empty
    assert roads.get_direction_to_nearest(box(0, 0, 1, 1)) is None
