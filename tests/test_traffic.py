# Radical
"""Tests for streets_at_night.scene.traffic: where cars are after driving a while."""

import random

import numpy as np
import pytest

from streets_at_night.models.road_segment import RoadSegment
from streets_at_night.models.road_types import RoadType
from streets_at_night.placement.car_placer import place_cars
from streets_at_night.scene.traffic import (
    LANE_OFFSET_M,
    TRAFFIC_CLASSES,
    get_car_poses,
    get_speeds,
    get_traffic_class,
)

_CLASSES = len(TRAFFIC_CLASSES)


def _build_traffic(config, geometry, oneway=False):
    """Cars on one major road."""
    points = np.array([[x, y, 0.0] for x, y in geometry], dtype=np.float64)
    road = RoadSegment(points, RoadType.MAJOR_ROAD, 8.0, oneway=oneway)
    return place_cars([road], config.lights, random.Random(3))[2]


@pytest.fixture
def straight(default_scene_config):
    """Cars on a 3 km two-way road running east."""
    return _build_traffic(default_scene_config, [(0, 0), (1000, 0), (3000, 0)])


def test_every_road_type_has_a_traffic_class():
    # Act / Assert
    assert {get_traffic_class(road_type) for road_type in RoadType} == set(range(_CLASSES))
    assert get_traffic_class(RoadType.MINOR) == get_traffic_class(RoadType.RESIDENTIAL)


def test_get_speeds_follows_the_class_order(default_scene_config):
    # Arrange
    default_scene_config.lights.cars.speed_major = 33.0

    # Act / Assert
    assert get_speeds(default_scene_config.lights.cars)[TRAFFIC_CLASSES.index("major")] == 33.0


def test_cars_drive_on_the_right_at_their_lanes_pace(straight):
    # Arrange
    start = get_car_poses(straight, straight.roads, np.zeros(_CLASSES))

    # Act
    after = get_car_poses(straight, straight.roads, np.full(_CLASSES, 10.0))

    # Assert — cars that reached the end of the road went back to its start
    east = straight.lane_direction[straight.car_lane]
    pace = straight.lane_pace[straight.car_lane]
    moved = after.xy[:, 0] - start.xy[:, 0]
    stayed = np.abs(moved) < 100.0
    assert stayed.sum() >= len(straight) - 2
    np.testing.assert_allclose(moved[stayed], (10.0 * pace * east)[stayed], atol=1e-6)
    np.testing.assert_allclose(after.xy[:, 1], -LANE_OFFSET_M * east)
    np.testing.assert_allclose(after.direction[:, 0], east)


def test_gaps_hold_however_far_cars_drive(straight):
    """Cars on a lane share a pace, so nobody catches anybody."""
    # Arrange
    def get_gaps(travel):
        poses = get_car_poses(straight, straight.roads, np.full(_CLASSES, travel))
        first_lane = np.sort(poses.xy[straight.car_lane == 0, 0])
        return np.sort(np.diff(np.append(first_lane, first_lane[0] + 3000.0)))

    # Act / Assert
    np.testing.assert_allclose(get_gaps(123_456.7), get_gaps(0.0), atol=1e-6)


def test_fade_is_dark_at_road_ends_and_full_past_fifteen_meters(straight):
    # Act — many moments, to catch cars near the ends
    poses = [get_car_poses(straight, straight.roads, np.full(_CLASSES, step * 1.7))
             for step in range(400)]
    x = np.concatenate([pose.xy[:, 0] for pose in poses])
    fade = np.concatenate([pose.fade for pose in poses])

    # Assert
    to_end = np.minimum(x, 3000.0 - x)
    assert to_end.min() < 1.0
    assert fade[to_end < 1.0].max() < 0.02
    np.testing.assert_allclose(fade[to_end > 15.0], 1.0)
    assert ((fade >= 0.0) & (fade <= 1.0)).all()


def test_cars_on_a_ring_never_fade(default_scene_config):
    # Arrange
    traffic = _build_traffic(
        default_scene_config, [(0, 0), (900, 0), (900, 900), (0, 900), (0, 0)], oneway=True)

    # Act
    poses = get_car_poses(traffic, traffic.roads, np.full(_CLASSES, 777.0))

    # Assert
    assert len(traffic) > 0
    np.testing.assert_array_equal(poses.fade, 1.0)
