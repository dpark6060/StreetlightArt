# Radical
"""Tests for streets_at_night.placement.car_placer module."""

import math
import random

import numpy as np
import pytest

from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import LightConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.models.car import CarLightPair
from streets_at_night.models.light_source import LightSource
from streets_at_night.models.road_segment import RoadSegment
from streets_at_night.models.road_types import RoadType
from streets_at_night.placement.car_placer import _draw_places, place_cars


@pytest.fixture
def rng() -> random.Random:
    """Return a seeded RNG for reproducible tests."""
    return random.Random(42)


@pytest.fixture
def light_config() -> LightConfig:
    """Return a default LightConfig for tests."""
    return dataclass_from_dict(LightConfig, DEFAULTS["lights"])


def _straight(road_type, length=500.0, y=0.0) -> RoadSegment:
    """A straight eastbound road."""
    return RoadSegment(np.array([[0.0, y, 0.0], [length, y, 0.0]]), road_type, 8.0)


@pytest.fixture
def straight_segment() -> RoadSegment:
    """Return a 500m straight road segment along the X axis."""
    return _straight(RoadType.MAJOR_ROAD)


@pytest.fixture
def highway_segment() -> RoadSegment:
    """Return a 500m highway segment."""
    return _straight(RoadType.HIGHWAY)


# ---------------------------------------------------------------------------
# place_cars — return values
# ---------------------------------------------------------------------------


def test_place_cars_gives_three_lights_per_car_and_matching_traffic(
    straight_segment, light_config, rng
):
    # Act
    lights, pairs, traffic = place_cars([straight_segment], light_config, rng)

    # Assert — two point lights plus the cone carrier per car
    assert pairs
    assert all(isinstance(light, LightSource) for light in lights)
    assert all(isinstance(pair, CarLightPair) for pair in pairs)
    assert len(lights) == 3 * len(pairs)
    assert len(traffic) == len(pairs)
    for i, pair in enumerate(pairs):
        assert traffic.separation[i] == pair.separation
        assert tuple(traffic.headlight_color[i]) == pair.headlight_color
        assert tuple(traffic.taillight_color[i]) == pair.taillight_color
        assert traffic.headlight_brightness[i] == pair.headlight_brightness


def test_place_cars_empty_segment_list_returns_empty(light_config, rng):
    # Act
    lights, pairs, traffic = place_cars([], light_config, rng)

    # Assert
    assert (lights, pairs, len(traffic)) == ([], [], 0)


def test_place_cars_same_seed_reproducible(straight_segment, light_config):
    # Act
    lights_a, _, _ = place_cars([straight_segment], light_config, random.Random(5))
    lights_b, _, _ = place_cars([straight_segment], light_config, random.Random(5))

    # Assert
    np.testing.assert_array_equal(
        [light.position for light in lights_a], [light.position for light in lights_b])


# ---------------------------------------------------------------------------
# Density and gaps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("road_type, name", [
    (RoadType.HIGHWAY, "highway"), (RoadType.HIGHWAY_RAMP, "ramp"),
    (RoadType.MAJOR_ROAD, "major"), (RoadType.COLLECTOR, "collector"),
    (RoadType.RESIDENTIAL, "residential"), (RoadType.SERVICE, "service"),
    (RoadType.MINOR, "residential"),
])
def test_place_cars_density_is_cars_per_km_on_short_roads_too(light_config, rng, road_type, name):
    """Short blocks used to start empty, which lost most residential cars."""
    # Arrange — 200 km of road in 200 m blocks
    setattr(light_config.cars, f"density_{name}", 12.0)
    blocks = [_straight(road_type, 200.0, 50.0 * i) for i in range(1000)]

    # Act
    _, pairs, _ = place_cars(blocks, light_config, rng)

    # Assert
    assert len(pairs) == pytest.approx(200 * 12.0, rel=0.1)


def test_place_cars_zero_density_is_an_empty_road(straight_segment, light_config, rng):
    # Arrange
    light_config.cars.density_major = 0.0

    # Act / Assert
    assert place_cars([straight_segment], light_config, rng)[1] == []


def test_place_cars_density_edit_leaves_other_classes_alone(light_config):
    # Arrange
    roads = [_straight(RoadType.MAJOR_ROAD, 5000.0), _straight(RoadType.HIGHWAY, 5000.0, 100.0)]

    def place_on_highway():
        traffic = place_cars(roads, light_config, random.Random(1))[2]
        return traffic.car_start[traffic.lane_road[traffic.car_lane] == 1]

    before = place_on_highway()

    # Act
    light_config.cars.density_major *= 2.0

    # Assert
    np.testing.assert_array_equal(place_on_highway(), before)


def test_draw_places_gaps_follow_cowan_m3():
    # Act
    places = _draw_places(5_000_000.0, 100.0, 15.0, 0.4, np.random.default_rng(0))
    gaps = np.diff(places)

    # Assert — the platoon share sits at the minimum; the rest is minimum + exponential,
    # whose spread equals its mean
    assert gaps.min() == pytest.approx(15.0, abs=1e-6)
    assert gaps.mean() == pytest.approx(100.0, rel=0.02)
    is_free = gaps > 15.0 + 1e-6
    assert is_free.mean() == pytest.approx(0.6, abs=0.01)
    free = gaps[is_free] - 15.0
    assert free.std() == pytest.approx(free.mean(), rel=0.03)


def test_place_cars_minimum_gap_bigger_than_the_density_allows_still_hits_the_density(
    light_config, rng
):
    # Arrange — 50 cars/km is one per 40 m of lane; the gap setting asks for 60
    light_config.cars.density_highway, light_config.cars.min_gap_highway = 50.0, 60.0

    # Act
    _, pairs, _ = place_cars([_straight(RoadType.HIGHWAY, 40_000.0)], light_config, rng)

    # Assert
    assert len(pairs) == pytest.approx(2000, rel=0.05)


def test_place_cars_on_a_ring_keeps_the_gap_across_its_start(light_config):
    # Arrange — bunched traffic, where the seam is most likely to be too tight
    light_config.cars.density_major, light_config.cars.min_gap_major = 60.0, 25.0
    ring = np.array([[0, 0, 0], [300, 0, 0], [300, 300, 0], [0, 300, 0], [0, 0, 0]], dtype=float)
    rings = [RoadSegment(ring + [500.0 * i, 0, 0], RoadType.MAJOR_ROAD, 8.0) for i in range(200)]

    # Act
    traffic = place_cars(rings, light_config, random.Random(2))[2]

    # Assert
    for lane in range(len(traffic.lane_road)):
        start = traffic.car_start[traffic.car_lane == lane]
        if len(start) > 1:
            assert start[0] + 1200.0 - start[-1] >= 25.0 - 1e-6


# ---------------------------------------------------------------------------
# Travel direction: one-way and right-hand traffic
# ---------------------------------------------------------------------------


def test_place_cars_headlights_face_the_camera_ahead(highway_segment, light_config, rng):
    # Arrange
    highway_segment.oneway = True
    _, pairs, _ = place_cars([highway_segment], light_config, rng)

    # Act
    pairs[0].resolve_facing(np.array([1e6, 0.0, 0.0]))
    light_a, light_b = pairs[0].get_lights()[:2]

    # Assert — lamps are side by side across the road
    assert light_a.glow_radius == light_config.cars.headlight_glow_radius
    assert abs(light_a.position[1] - light_b.position[1]) == pytest.approx(pairs[0].separation)
    assert light_a.position[0] == pytest.approx(light_b.position[0])


def test_place_cars_oneway_segment_all_cars_follow_geometry(straight_segment, light_config, rng):
    # Arrange — geometry runs east, so every car must travel east
    straight_segment.oneway = True

    # Act
    _, pairs, _ = place_cars([straight_segment], light_config, rng)

    # Assert
    assert pairs
    assert all(math.isclose(math.cos(p.travel_bearing), 1.0, abs_tol=1e-9) for p in pairs)


def test_place_cars_records_the_road_each_car_is_on(
    straight_segment, highway_segment, light_config, rng
):
    """The road's index lets the GPU renderer put a car on its bridge."""
    # Act
    _, pairs, _ = place_cars([straight_segment, highway_segment], light_config, rng)

    # Assert — cars come out in road order
    roads = [pair.road for pair in pairs]
    assert set(roads) == {0, 1}
    assert roads == sorted(roads)


def test_place_cars_two_way_segment_drives_on_the_right(straight_segment, light_config, rng):
    # Act
    _, pairs, _ = place_cars([straight_segment], light_config, rng)

    # Assert — eastbound cars sit south of the centerline, westbound north
    assert pairs
    for pair in pairs:
        y = float(np.mean([light.position[1] for light in pair.get_lights()[:2]]))
        eastbound = math.cos(pair.travel_bearing) > 0
        assert (y < 0) == eastbound
