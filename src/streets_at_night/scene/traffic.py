"""The cars of a scene as arrays, and where each one is after driving a while.

A car's place is worked out from how far its traffic class has driven, with no
other state: it starts at a point on its lane, moves at the lane's pace, and
goes back to the start of its road from the end (fading out and in there, see
``get_end_fade``). Every car on a lane keeps one pace, so gaps hold and cars
never run into each other. ``gpu/shaders/city_cars.wgsl`` does the same math.
"""

import typing as t
from dataclasses import dataclass

import numpy as np

from ..config.schema import CarConfig
from ..models.road_types import RoadType
from .car_roads import CarRoads

# Road classes with traffic settings of their own, as named in the
# density_/min_gap_/platoon_/speed_ fields of CarConfig.
TRAFFIC_CLASSES: t.Tuple[str, ...] = (
    "highway", "ramp", "major", "collector", "residential", "service",
)

_CLASS_BY_ROAD_TYPE: t.Dict[RoadType, str] = {
    RoadType.HIGHWAY: "highway",
    RoadType.HIGHWAY_RAMP: "ramp",
    RoadType.MAJOR_ROAD: "major",
    RoadType.COLLECTOR: "collector",
    RoadType.RESIDENTIAL: "residential",
    RoadType.SERVICE: "service",
    RoadType.MINOR: "residential",
}

# Lane center to road center.
LANE_OFFSET_M: float = 1.5

# Cars fade in and out over this much of their road at each end, or over a
# quarter of a road too short for that.
END_FADE_M: float = 15.0
_MAX_FADE_SHARE: float = 0.25


def get_traffic_class(road_type: RoadType) -> int:
    """Index in TRAFFIC_CLASSES of a road type."""
    return TRAFFIC_CLASSES.index(_CLASS_BY_ROAD_TYPE[road_type])


def get_speeds(cars: CarConfig) -> np.ndarray:
    """(C,) speed of each traffic class, in m/s."""
    return np.array([getattr(cars, f"speed_{name}") for name in TRAFFIC_CLASSES], dtype=np.float64)


@dataclass(frozen=True)
class Traffic:
    """Every car of a scene, on lanes of joined roads.

    Attributes:
        roads: The roads, on flat ground.
        lane_road: (L,) road of each lane.
        lane_class: (L,) index in TRAFFIC_CLASSES.
        lane_direction: (L,) 1 to drive along the road's points, -1 against.
        lane_side: (L,) 1 for left of the road's points, -1 for right.
        lane_pace: (L,) the lane's speed over its class's.
        car_lane: (N,) lane of each car.
        car_start: (N,) meters along the road where each car starts.
        separation: (N,) distance between a car's two lamps, in meters.
        headlight_color: (N, 3) sRGB, 0 to 255.
        taillight_color: (N, 3) sRGB, 0 to 255.
        headlight_brightness: (N,) as drawn when the cars were placed.
        taillight_brightness: (N,) as drawn when the cars were placed.
    """

    roads: CarRoads
    lane_road: np.ndarray
    lane_class: np.ndarray
    lane_direction: np.ndarray
    lane_side: np.ndarray
    lane_pace: np.ndarray
    car_lane: np.ndarray
    car_start: np.ndarray
    separation: np.ndarray
    headlight_color: np.ndarray
    taillight_color: np.ndarray
    headlight_brightness: np.ndarray
    taillight_brightness: np.ndarray

    def __len__(self) -> int:
        return len(self.car_lane)


@dataclass(frozen=True)
class CarPoses:
    """Where cars are.

    Attributes:
        xy: (N, 2) center of each car, in its lane.
        direction: (N, 2) unit vector each car drives along.
        point: (N,) index of the road point behind each car.
        share: (N,) how far each car is from that point to the next, 0 to 1.
        fade: (N,) brightness share near the ends of its road.
    """

    xy: np.ndarray
    direction: np.ndarray
    point: np.ndarray
    share: np.ndarray
    fade: np.ndarray


def get_lane_shifts(
    lane_class: np.ndarray, lane_velocity: np.ndarray, lane_length: np.ndarray, travel: np.ndarray
) -> np.ndarray:
    """How far each lane's cars have moved along their road, within one lap.

    Args:
        lane_class (np.ndarray): (L,) index in TRAFFIC_CLASSES.
        lane_velocity (np.ndarray): (L,) pace times direction.
        lane_length (np.ndarray): (L,) road length in meters.
        travel (np.ndarray): (C,) meters each traffic class has driven.

    Returns:
        np.ndarray: (L,) meters, 0 up to the road's length.
    """
    return lane_velocity * travel[lane_class] % lane_length


def get_end_fade_length(length: np.ndarray, is_closed: np.ndarray) -> np.ndarray:
    """Meters over which cars fade at each end of a road; 0 on a ring."""
    return np.where(is_closed, 0.0, np.minimum(END_FADE_M, _MAX_FADE_SHARE * length))


def get_car_poses(traffic: Traffic, roads: CarRoads, travel: np.ndarray) -> CarPoses:
    """Every car's place after its traffic class has driven some distance.

    Args:
        traffic (Traffic): The cars.
        roads (CarRoads): Their roads, or the same roads with decks added.
        travel (np.ndarray): (C,) meters each traffic class has driven; zeros
            for where the cars were placed.

    Returns:
        CarPoses: One pose per car.
    """
    lane, road = traffic.car_lane, traffic.lane_road[traffic.car_lane]
    length = roads.lengths[road]
    shifts = get_lane_shifts(
        traffic.lane_class, traffic.lane_pace * traffic.lane_direction,
        roads.lengths[traffic.lane_road], travel)
    along = (traffic.car_start + shifts[lane]) % length

    # One search over all roads: each starts past the end of the one before.
    begin = np.concatenate([[0.0], np.cumsum(roads.lengths + 1.0)])
    keys = roads.distance + np.repeat(begin[:-1], np.diff(roads.starts))
    point = np.searchsorted(keys, begin[road] + along, side="right") - 1
    point = np.clip(point, roads.starts[road], roads.starts[road + 1] - 2)

    step = roads.xy[point + 1] - roads.xy[point]
    size = np.maximum(roads.distance[point + 1] - roads.distance[point], 1e-9)
    share = np.clip((along - roads.distance[point]) / size, 0.0, 1.0)
    forward = step / size[:, None]
    left = np.stack([-forward[:, 1], forward[:, 0]], axis=1)
    center = roads.xy[point] + share[:, None] * step
    offset = LANE_OFFSET_M * traffic.lane_side[lane]
    return CarPoses(
        xy=center + offset[:, None] * left,
        direction=forward * traffic.lane_direction[lane][:, None],
        point=point, share=share,
        fade=_get_end_fade(along, length, get_end_fade_length(length, roads.is_closed[road])),
    )


def _get_end_fade(along: np.ndarray, length: np.ndarray, fade_length: np.ndarray) -> np.ndarray:
    """Smooth rise from 0 at each end of a road to 1; always 1 where it has no fade."""
    to_end = np.minimum(along, length - along)
    ramp = np.clip(to_end / np.maximum(fade_length, 1e-6), 0.0, 1.0)
    return np.where(fade_length > 0.0, ramp * ramp * (3.0 - 2.0 * ramp), 1.0)
