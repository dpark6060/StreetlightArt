"""Place cars along the scene's roads.

Gaps between cars follow Cowan's M3 headway model, a standard description of
free-flowing traffic: a share of cars (the platoon share) follows the car
ahead at the minimum gap, and the rest leave the minimum gap plus an
exponentially distributed stretch of open road.
"""

import math
import random
import typing as t

import numpy as np

from ..config.schema import CarConfig, LightConfig
from ..models.car import CarLightPair
from ..models.color_pool import ColorPool
from ..models.light_source import LightSource
from ..models.road_segment import RoadSegment
from ..scene.car_roads import CarRoads, build_car_roads
from ..scene.traffic import TRAFFIC_CLASSES, Traffic, get_car_poses, get_traffic_class

LANES_PER_ROAD: int = 2

# A minimum gap or platoon share too big for the density would leave no room for
# any randomness; these keep some.
_MAX_MIN_GAP_SHARE: float = 0.9
_MAX_PLATOON: float = 0.95

# Lanes differ from their class's speed by up to this share either way.
_PACE_SPREAD: float = 0.06


def place_cars(
    road_segments: t.List[RoadSegment],
    config: LightConfig,
    rng: random.Random,
) -> t.Tuple[t.List[LightSource], t.List[CarLightPair], Traffic]:
    """Place cars along all roads.

    Args:
        road_segments (List[RoadSegment]): All road segments in the scene.
        config (LightConfig): Light configuration ([lights.cars] traffic
            settings and car lamps).
        rng (random.Random): Seeded RNG for reproducible car placement.

    Returns:
        Tuple[List[LightSource], List[CarLightPair], Traffic]:
            - Flat list of all car LightSources.
            - All CarLightPair objects for resolve_facing at render time.
            - The same cars, in the same order, as arrays that can drive.
    """
    cars = config.cars
    roads = build_car_roads(road_segments)
    seed = rng.getrandbits(32)
    lanes = _build_lanes(road_segments, roads, np.random.default_rng(seed))
    car_lane, car_start = _place_on_lanes(roads, lanes, cars, seed)
    # The poses need no lamps, so the cars are posed first and their lamps drawn after.
    count = len(car_lane)
    placed = Traffic(
        roads=roads, **lanes, car_lane=car_lane, car_start=car_start,
        separation=np.zeros(count),
        headlight_color=np.zeros((count, 3)), taillight_color=np.zeros((count, 3)),
        headlight_brightness=np.zeros(count), taillight_brightness=np.zeros(count),
    )
    pairs = _create_pairs(placed, cars, rng)
    for i, pair in enumerate(pairs):
        placed.separation[i] = pair.separation
        placed.headlight_color[i] = pair.headlight_color
        placed.taillight_color[i] = pair.taillight_color
        placed.headlight_brightness[i] = pair.headlight_brightness
        placed.taillight_brightness[i] = pair.taillight_brightness
    return [light for pair in pairs for light in pair.get_lights()], pairs, placed


def _build_lanes(
    segments: t.List[RoadSegment], roads: CarRoads, rng: np.random.Generator
) -> t.Dict[str, np.ndarray]:
    """The lane_* arrays of Traffic: two lanes per road, right lane first.

    Two-way roads drive on the right; both lanes of a one-way road run along it.
    """
    first_piece = roads.piece[roads.starts[:-1]]
    road_class = [get_traffic_class(segments[i].road_type) for i in first_piece]
    oneway = np.array([segments[i].oneway for i in first_piece], dtype=bool)
    side = np.tile([-1.0, 1.0], len(roads))
    direction = np.where(np.repeat(oneway, LANES_PER_ROAD), 1.0, -side)
    return {
        "lane_road": np.repeat(np.arange(len(roads)), LANES_PER_ROAD),
        "lane_class": np.repeat(np.array(road_class, dtype=np.int64), LANES_PER_ROAD),
        "lane_direction": direction,
        "lane_side": side,
        "lane_pace": rng.uniform(1.0 - _PACE_SPREAD, 1.0 + _PACE_SPREAD, len(side)),
    }


def _place_on_lanes(
    roads: CarRoads, lanes: t.Dict[str, np.ndarray], cars: CarConfig, seed: int
) -> t.Tuple[np.ndarray, np.ndarray]:
    """Lane and starting distance of every car, in lane order.

    Each class's lanes are laid end to end and filled in one go, so short
    roads get their fair share of cars. Classes draw from their own random
    streams: changing one's density leaves the others where they are.
    """
    lengths = roads.lengths[lanes["lane_road"]]
    car_lane, car_start = [np.zeros(0, dtype=np.int64)], [np.zeros(0)]
    for index, name in enumerate(TRAFFIC_CLASSES):
        members = np.flatnonzero(lanes["lane_class"] == index)
        density = getattr(cars, f"density_{name}")
        if len(members) == 0 or density <= 0.0:
            continue
        mean_gap = 1000.0 * LANES_PER_ROAD / density
        min_gap = min(getattr(cars, f"min_gap_{name}"), _MAX_MIN_GAP_SHARE * mean_gap)
        begins = np.concatenate([[0.0], np.cumsum(lengths[members])])
        place = _draw_places(
            begins[-1], mean_gap, min_gap, getattr(cars, f"platoon_{name}"),
            np.random.default_rng([seed, index]))
        k = np.minimum(np.searchsorted(begins, place, side="right") - 1, len(members) - 1)
        lane, start = members[k], place - begins[k]
        keep = ~_is_crowding_ring_start(lane, start, min_gap, lengths, roads, lanes)
        car_lane.append(lane[keep])
        car_start.append(start[keep])
    lane, start = np.concatenate(car_lane), np.concatenate(car_start)
    order = np.argsort(lane, kind="stable")
    return lane[order], start[order]


def _draw_places(
    length: float, mean_gap: float, min_gap: float, platoon: float, rng: np.random.Generator
) -> np.ndarray:
    """Places of cars along a line, with Cowan M3 gaps.

    Args:
        length (float): Line length in meters.
        mean_gap (float): Average gap, front to front, in meters.
        min_gap (float): Smallest gap in meters.
        platoon (float): Share of cars at the smallest gap.
        rng (np.random.Generator): Random source.

    Returns:
        np.ndarray: Rising distances below length.
    """
    platoon = min(max(platoon, 0.0), _MAX_PLATOON)
    count = int(length / min(mean_gap, length)) // 4 + 16
    place = np.array([-rng.uniform(0.0, mean_gap)])
    while place[-1] < length:
        is_free = rng.random(count) >= platoon
        gaps = min_gap + is_free * rng.exponential((mean_gap - min_gap) / (1.0 - platoon), count)
        place = np.concatenate([place, place[-1] + np.cumsum(gaps)])
    return place[(place >= 0.0) & (place < length)]


def _is_crowding_ring_start(
    lane: np.ndarray, start: np.ndarray, min_gap: float, lengths: np.ndarray, roads: CarRoads,
    lanes: t.Dict[str, np.ndarray],
) -> np.ndarray:
    """True for the last car on a ring when it is too close behind the first."""
    if len(lane) == 0:
        return np.zeros(0, dtype=bool)
    is_first = np.concatenate([[True], np.diff(lane) != 0])
    is_last = np.concatenate([np.diff(lane) != 0, [True]])
    first_start = start[is_first][np.cumsum(is_first) - 1]
    gap = first_start + lengths[lane] - start
    on_ring = roads.is_closed[lanes["lane_road"][lane]]
    return on_ring & is_last & ~is_first & (gap < min_gap)


def _create_pairs(traffic: Traffic, cars: CarConfig, rng: random.Random) -> t.List[CarLightPair]:
    """A CarLightPair for every car, standing where it starts."""
    headlights = ColorPool(cars.headlight_colors.colors, rng)
    taillights = ColorPool(cars.taillight_colors.colors, rng)
    poses = get_car_poses(traffic, traffic.roads, np.zeros(len(TRAFFIC_CLASSES)))
    pieces = traffic.roads.piece[poses.point].tolist()
    pairs = []
    for (x, y), (dx, dy), piece in zip(poses.xy.tolist(), poses.direction.tolist(), pieces):
        pair = CarLightPair(
            np.array([x, y, 0.0]), math.atan2(dy, dx), cars, rng, headlights, taillights)
        pair.road = piece
        pairs.append(pair)
    return pairs
