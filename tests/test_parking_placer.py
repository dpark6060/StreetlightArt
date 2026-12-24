# Radical
"""Unit tests for placement.parking_placer."""

import random

import numpy as np
import pytest
import shapely
from shapely.affinity import rotate
from shapely.geometry import LineString, box

from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import CommercialLightConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.models.color_pool import ColorPool
from streets_at_night.models.zones import Property
from streets_at_night.placement.parking_placer import place_property_lights, split_ground

STORE = box(-30, -20, 30, 20)
FIELD = box(-200, -200, 200, 200)


@pytest.fixture
def config() -> CommercialLightConfig:
    """Every building has a gridded lot and the rest is dark."""
    config = dataclass_from_dict(CommercialLightConfig, DEFAULTS["lights"]["commercial"])
    config.parking_share, config.parking_ring_share = 1.0, 0.0
    config.parking_leftover_dark = 1.0
    config.parking_leftover_yard = config.parking_leftover_driveway = 0.0
    config.parking_grid_spacing_min, config.parking_grid_spacing_max = 24.0, 42.0
    return config


def _place(property_, config, seed=1):
    rng = random.Random(seed)
    return place_property_lights(
        property_, config, rng, ColorPool(config.parking_colors.colors, rng))


def _points(lights):
    return np.array([light.position[:2] for light in lights]).reshape(-1, 2)


def _store(**kwargs):
    return Property(ground=[FIELD.difference(STORE)], buildings=[STORE], **kwargs)


def test_lot_is_beside_the_building_and_the_rest_stays_dark(config):
    for seed in range(20):
        points = _points(_place(_store(), config, seed))

        assert len(points) > 0
        assert shapely.distance(shapely.points(points), STORE).max() < 150
        assert np.ptp(points, axis=0).prod() < 2.5 * STORE.area  # not the whole field


def test_lot_usually_faces_the_road(config):
    facing = [
        _points(_place(_store(road_direction=(0.0, -1.0)), config, seed))[:, 1].max() < -20
        for seed in range(100)
    ]

    assert 0.6 < np.mean(facing) <= 1.0


def test_lot_goes_where_the_mapped_aisles_are(config):
    aisle = LineString([(-25, 35), (25, 35)])

    for seed in range(20):
        points = _points(
            _place(_store(road_direction=(0.0, -1.0), aisles=[aisle]), config, seed))
        assert points[:, 1].min() > 20


def test_lot_moves_to_another_side_when_one_has_no_room(config):
    ground = box(-200, -22, 200, 200).difference(STORE)
    property_ = Property(ground=[ground], buildings=[STORE], road_direction=(0.0, -1.0))

    for seed in range(10):
        points = _points(_place(property_, config, seed))
        assert len(points) > 0
        assert shapely.contains_xy(ground, points[:, 0], points[:, 1]).all()


def test_lot_fits_in_the_bend_of_an_l_shaped_building(config):
    """The only open ground is inside the building's bounding box."""
    building = box(0, 0, 100, 100).difference(box(40, 40, 100, 100))
    property_ = Property(ground=[box(40, 40, 100, 100)], buildings=[building])

    for seed in range(10):
        assert len(_place(property_, config, seed)) > 0


def test_lot_is_smaller_when_no_side_has_room(config):
    strip = box(-30, 20, 30, 28)

    points = _points(_place(Property(ground=[strip], buildings=[STORE]), config))

    assert len(points) > 0
    assert shapely.contains_xy(strip, points[:, 0], points[:, 1]).all()


def test_lot_has_one_kind_of_pole_and_lots_differ(config):
    lots = [_place(_store(), config, seed) for seed in range(12)]

    for lot in lots:
        assert len({(tuple(p.color), p.brightness, p.position[2]) for p in lot}) == 1
    assert len({lot[0].brightness for lot in lots}) == 12


def test_grid_lines_up_with_a_turned_building(config):
    config.parking_lot_size_min = config.parking_lot_size_max = 3.0
    store = rotate(STORE, 30)
    property_ = Property(ground=[FIELD.difference(store)], buildings=[store])

    points = _points(_place(property_, config))

    steps = points[1:] - points[0]
    nearest = steps[np.argmin(np.linalg.norm(steps, axis=1))]
    assert np.degrees(np.arctan2(nearest[1], nearest[0])) % 90 == pytest.approx(30.0, abs=0.1)


def test_ring_poles_stand_just_inside_the_edge_of_a_small_lot(config):
    config.parking_ring_share = 1.0
    config.parking_lot_size_min = config.parking_lot_size_max = 1.0

    points = _points(_place(_store(), config))

    hull = shapely.multipoints(points).convex_hull
    assert len(points) >= 6
    assert shapely.distance(shapely.points(points), hull.exterior).max() < 1.0


def test_share_zero_places_no_lots(config):
    config.parking_share = 0.0

    assert _place(_store(), config) == []


def test_all_leftover_weights_zero_is_dark(config):
    config.parking_share = config.parking_leftover_dark = 0.0

    assert _place(_store(), config) == []


def test_unbuilt_ground_gets_only_a_few_yard_lights(config):
    config.parking_leftover_dark, config.parking_leftover_yard = 0.0, 1.0

    points = _points(_place(Property(ground=[FIELD]), config))

    per_pole = FIELD.area / len(points)
    assert config.parking_yard_spacing_min ** 2 < per_pole < 3 * config.parking_yard_spacing_max ** 2


def test_driveway_lights_follow_the_driveway_or_stay_off(config):
    config.parking_leftover_dark, config.parking_leftover_driveway = 0.0, 1.0
    driveway = LineString([(-190, 0), (0, 50), (190, 50)])

    points = _points(_place(Property(ground=[FIELD], driveways=[driveway]), config))

    assert len(points) >= 6
    assert shapely.distance(shapely.points(points), driveway).max() < 4.5
    assert _place(Property(ground=[FIELD]), config) == []


def test_split_ground_keeps_the_area_in_parts_of_limited_size():
    parts = split_ground(rotate(box(0, 0, 900, 300), 20))

    assert sum(part.area for part in parts) == pytest.approx(900 * 300)
    assert max(part.area for part in parts) <= 30_000 + 1e-6
