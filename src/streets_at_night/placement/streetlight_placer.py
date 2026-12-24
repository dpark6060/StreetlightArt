"""Place streetlights along road segments using their fixture profiles."""

import collections
import dataclasses
import random
import typing as t

import numpy as np

from ..config.schema import LightConfig
from ..models.light_source import LightSource
from ..models.road_segment import RoadSegment
from ..models.road_types import RoadType
from ..models.streetlight import FixtureProfile, StreetLight, create_fixture_pool
from ..scene.car_roads import CarRoads, build_car_roads, get_node
from .geometry_utils import perpendicular_2d as _perpendicular_2d


# Lane offset in meters — lights placed on road edge (half road width outward)
_BOTH_SIDES = "both"
_ONE_SIDE = "one"
_ALTERNATING = "alternating"

# Side sign of the right-hand road edge (perpendicular_2d points left).
_RIGHT_SIDE = -1

# Two streetlights closer than this fraction of the wider road's width are
# treated as the same pole (overlapping ways, ramps merging, way breaks).
# Kept below 1.0 so the two edges of one road never dedupe each other.
_DEDUPE_WIDTH_FRACTION = 0.6

_HIGHWAY_TYPES: t.FrozenSet[RoadType] = frozenset({RoadType.HIGHWAY, RoadType.HIGHWAY_RAMP})

# Arm and tilt put the center of a lamp's pool this far toward the middle of the road.
MAX_AIM_M: float = 4.0

_Node = t.Tuple[int, int]


def place_streetlights(
    road_segments: t.List[RoadSegment],
    config: LightConfig,
    rng: random.Random,
) -> t.List[LightSource]:
    """Place streetlights along all road segments and return all LightSources.

    Creates a FixturePool per road type, assigns one FixtureProfile to each
    road (segments sharing a road type and road_key share one pick, so both
    carriageways of a named highway match; unkeyed segments pick their own),
    then walks the segment geometry at fixed intervals placing
    lights on the road edge(s) according to the profile's side rule. One-way
    highway carriageways and ramps are lit on their outer (right-hand) edge
    only.
    Finally, near-duplicate poles are removed (see _dedupe_streetlights).

    Segments whose profile is None receive no lights.

    Args:
        road_segments (List[RoadSegment]): All road segments in the scene.
        config (LightConfig): Light configuration (passed to pool factory).
        rng (random.Random): Seeded RNG for reproducible fixture selection.

    Returns:
        List[LightSource]: All streetlight LightSources for the scene.
    """
    pools = _build_pools_per_road_type(config, rng)
    placed: t.List[t.Tuple[LightSource, RoadSegment]] = []
    road_profiles: t.Dict[t.Tuple[RoadType, str], t.Optional[FixtureProfile]] = {}

    for road_index, segment in enumerate(road_segments):
        if segment.road_key is None:
            profile = pools[segment.road_type].pick()
        else:
            road = (segment.road_type, segment.road_key)
            if road not in road_profiles:
                road_profiles[road] = pools[segment.road_type].pick()
            profile = road_profiles[road]
        segment.fixture_profile = profile

        if profile is None or profile.at_intersections:
            continue

        for light in place_lights_on_segment(segment, rng):
            light.tag = dataclasses.replace(light.tag, road=road_index)
            placed.append((light, segment))

    placed += _place_lights_by_block(road_segments, rng)
    return _dedupe_streetlights(placed)


def _dedupe_streetlights(
    placed: t.List[t.Tuple[LightSource, RoadSegment]],
) -> t.List[LightSource]:
    """Drop streetlights that land on top of an already-kept one.

    Lights are considered in road-class order (highway first, then by
    placement order), so a smaller road's light yields to the bigger road's
    pole. A light is dropped when a kept light is closer than
    ``_dedupe_radius`` for the pair.

    Args:
        placed (list[tuple[LightSource, RoadSegment]]): Each light with the
            segment it was placed on.

    Returns:
        list[LightSource]: The kept lights.
    """
    if not placed:
        return []
    priority = {road_type: i for i, road_type in enumerate(RoadType)}
    ordered = sorted(placed, key=lambda item: priority[item[1].road_type])
    cell = _DEDUPE_WIDTH_FRACTION * max(segment.width for _, segment in placed)

    grid: t.Dict[t.Tuple[int, int], t.List[t.Tuple[np.ndarray, RoadSegment]]] = {}
    kept: t.List[LightSource] = []
    for light, segment in ordered:
        xy = light.position[:2]
        cx, cy = int(np.floor(xy[0] / cell)), int(np.floor(xy[1] / cell))
        if _has_close_neighbor(grid, cx, cy, xy, segment):
            continue
        grid.setdefault((cx, cy), []).append((xy, segment))
        kept.append(light)
    return kept


def _dedupe_radius(candidate: RoadSegment, kept: RoadSegment) -> float:
    """Distance under which a candidate light is a duplicate of a kept one.

    _DEDUPE_WIDTH_FRACTION x the wider road's width, which never merges the
    two edges of one road.

    Args:
        candidate (RoadSegment): Segment of the light being considered.
        kept (RoadSegment): Segment of an already-kept light.

    Returns:
        float: Dedupe radius in meters.
    """
    return _DEDUPE_WIDTH_FRACTION * max(candidate.width, kept.width)


def _has_close_neighbor(
    grid: t.Dict[t.Tuple[int, int], t.List[t.Tuple[np.ndarray, RoadSegment]]],
    cx: int,
    cy: int,
    xy: np.ndarray,
    segment: RoadSegment,
) -> bool:
    """Check the 3x3 cells around (cx, cy) for a kept light too close to xy.

    Args:
        grid: Kept lights bucketed by cell, each with its segment.
        cx (int): Cell x index of the candidate.
        cy (int): Cell y index of the candidate.
        xy (np.ndarray): Candidate (x, y) in meters.
        segment (RoadSegment): Candidate's segment.

    Returns:
        bool: True if any kept light is within the pair's dedupe radius.
    """
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for other_xy, other_segment in grid.get((cx + dx, cy + dy), ()):
                limit = _dedupe_radius(segment, other_segment)
                if float(np.sum((xy - other_xy) ** 2)) < limit * limit:
                    return True
    return False


# ---------------------------------------------------------------------------
# Block-by-block placement (profiles with at_intersections)
# ---------------------------------------------------------------------------


def _place_lights_by_block(
    road_segments: t.List[RoadSegment], rng: random.Random
) -> t.List[t.Tuple[LightSource, RoadSegment]]:
    """Light every intersection once, and divide the blocks between them evenly.

    Road pieces are joined into whole roads first, so a piece that ends at a
    driveway doesn't restart the spacing.

    Args:
        road_segments (list[RoadSegment]): All roads, with fixture profiles set.
        rng (random.Random): Seeded RNG, for the side of the road.

    Returns:
        list[tuple[LightSource, RoadSegment]]: Lights of the roads whose profile
        has at_intersections, each with the segment it is on.
    """
    indices = [
        i for i, segment in enumerate(road_segments)
        if segment.fixture_profile is not None and segment.fixture_profile.at_intersections
    ]
    segments = [road_segments[i] for i in indices]
    intersections = _get_intersections(road_segments)
    roads = build_car_roads(segments)
    lit: t.Set[_Node] = set()
    placed: t.List[t.Tuple[LightSource, RoadSegment]] = []
    for road in range(len(roads)):
        side_choice = rng.choice([-1, 1])
        for distance, node in _get_block_stops(roads, road, segments, intersections):
            if node in lit:
                continue
            if node is not None:
                lit.add(node)
            piece, light = _place_light_at(roads, road, distance, node, segments, side_choice)
            light.tag = dataclasses.replace(light.tag, road=indices[piece])
            placed.append((light, segments[piece]))
    return placed


def _get_intersections(road_segments: t.List[RoadSegment]) -> t.Set[_Node]:
    """Places where three or more roads meet, driveways and alleys left out."""
    ends = collections.Counter(
        get_node(segment.geometry[end]) for segment in road_segments
        if segment.road_type is not RoadType.SERVICE for end in (0, -1)
    )
    return {node for node, count in ends.items() if count >= 3}


def _get_block_stops(
    roads: CarRoads, road: int, segments: t.List[RoadSegment], intersections: t.Set[_Node]
) -> t.List[t.Tuple[float, t.Optional[_Node]]]:
    """Where one road's lights go.

    Args:
        roads (CarRoads): Joined roads.
        road (int): Index of the road.
        segments (list[RoadSegment]): Pieces the roads were joined from.
        intersections (set[_Node]): Places where roads meet.

    Returns:
        list[tuple[float, _Node | None]]: Distance along the road of each light,
        and its intersection (None between intersections).
    """
    span = slice(roads.starts[road], roads.starts[road + 1])
    distance, points = roads.distance[span], roads.xy[span]
    stops = [(float(d), node) for d, node in zip(distance, map(get_node, points))
             if node in intersections]
    # A road end that isn't an intersection bounds a block but gets no pole.
    bounds = sorted({0.0, float(distance[-1]), *(d for d, _ in stops)})
    spacing = segments[int(roads.piece[span][0])].fixture_profile.spacing
    for start, end in zip(bounds[:-1], bounds[1:]):
        count = max(round((end - start) / spacing), 1)
        stops += [(start + (end - start) * i / count, None) for i in range(1, count)]
    return sorted(stops, key=lambda stop: stop[0])


def _place_light_at(
    roads: CarRoads,
    road: int,
    distance: float,
    node: t.Optional[_Node],
    segments: t.List[RoadSegment],
    side: int,
) -> t.Tuple[int, LightSource]:
    """Put one light beside a joined road.

    Args:
        roads (CarRoads): Joined roads.
        road (int): Index of the road.
        distance (float): Distance along it.
        node (_Node, optional): The intersection it lights, if any. Its pool is
            round and centered on the crossing, and the pole is on a corner.
        segments (list[RoadSegment]): Pieces the roads were joined from.
        side (int): +1 for the left edge of the road, -1 for the right.

    Returns:
        tuple[int, LightSource]: Index of the piece it is on, and the light.
    """
    first, last = int(roads.starts[road]), int(roads.starts[road + 1]) - 1
    after = first + int(np.searchsorted(roads.distance[first:last + 1], distance, side="right"))
    after = min(max(after, first + 1), last)
    start, end = roads.xy[after - 1], roads.xy[after]
    length = roads.distance[after] - roads.distance[after - 1]
    tangent = (end - start) / length
    point = np.array([*(start + tangent * (distance - roads.distance[after - 1])), 0.0])

    piece = int(roads.piece[after - 1])
    segment = segments[piece]
    profile = segment.fixture_profile
    direction = np.array([*tangent, 0.0])
    if node is None:
        return piece, _create_roadside_light(point, direction, side, segment)
    position = _compute_light_position(point, direction, side, segment.width, profile.height)
    position[:2] -= tangent * segment.width / 2.0
    offset = point[:2] - position[:2]
    return piece, StreetLight.create_from_profile(
        profile, position, segment.road_type, offset=(float(offset[0]), float(offset[1])))


# ---------------------------------------------------------------------------
# Pool creation
# ---------------------------------------------------------------------------


def _build_pools_per_road_type(
    config: LightConfig,
    rng: random.Random,
) -> t.Dict[RoadType, t.Any]:
    """Build one FixturePool per RoadType.

    Args:
        config (LightConfig): Passed through to create_fixture_pool.
        rng (random.Random): Shared RNG for pool construction.

    Returns:
        Dict[RoadType, FixturePool]: One pool per road type.
    """
    return {
        road_type: create_fixture_pool(road_type, config.streetlights, rng)
        for road_type in RoadType
    }


# ---------------------------------------------------------------------------
# Per-segment placement
# ---------------------------------------------------------------------------


def place_lights_on_segment(
    segment: RoadSegment,
    rng: random.Random,
) -> t.List[LightSource]:
    """Place all lights on a single road segment.

    Walks the segment at the profile spacing interval and creates LightSource
    instances at each point based on the profile's side rule, or on the
    right-hand edge only for a one-way highway carriageway or ramp.

    Args:
        segment (RoadSegment): The road segment with a non-None fixture_profile.
        rng (random.Random): RNG used to pick a consistent side for "one" mode.

    Returns:
        List[LightSource]: All lights created for this segment.
    """
    profile = segment.fixture_profile
    sample_points, sample_tangents = _sample_geometry(
        segment.geometry, profile.spacing
    )

    side_choice = rng.choice([-1, 1])
    outer_edge_only = segment.oneway and segment.road_type in _HIGHWAY_TYPES
    lights: t.List[LightSource] = []

    for i, (point, tangent) in enumerate(zip(sample_points, sample_tangents)):
        # A divided highway's two carriageways (and its ramps) are separate
        # one-way ways; lighting only each one's right-hand (outer) edge
        # keeps the median-side rows from doubling up.
        if outer_edge_only:
            sides = [_RIGHT_SIDE]
        else:
            sides = _get_sides_for_step(profile.side, i, side_choice)
        for side_sign in sides:
            lights.append(_create_roadside_light(point, tangent, side_sign, segment))

    return lights


def _create_roadside_light(
    point: np.ndarray, tangent: np.ndarray, side_sign: int, segment: RoadSegment
) -> LightSource:
    """A light on the road's edge, with its pool on the pavement along the road.

    Args:
        point (np.ndarray): (3,) point on the centerline.
        tangent (np.ndarray): (3,) unit direction of the road there.
        side_sign (int): +1 for left side, -1 for right side.
        segment (RoadSegment): The road, with its fixture profile.

    Returns:
        LightSource: The light.
    """
    profile = segment.fixture_profile
    position = _compute_light_position(point, tangent, side_sign, segment.width, profile.height)
    aim = _perpendicular_2d(tangent)[:2] * -side_sign * min(segment.width / 2.0, MAX_AIM_M)
    return StreetLight.create_from_profile(
        profile, position, segment.road_type,
        direction=(float(tangent[0]), float(tangent[1])),
        offset=(float(aim[0]), float(aim[1])),
    )


def _get_sides_for_step(
    side_rule: str,
    step_index: int,
    side_choice: int,
) -> t.List[int]:
    """Return the list of side signs (+1 / -1) to place lights on for this step.

    Args:
        side_rule (str): One of "both", "one", or "alternating".
        step_index (int): Index of the current spacing step along the segment.
        side_choice (int): Per-segment coin flip (+1 or -1) for "one" mode.

    Returns:
        List[int]: Side signs to place a light on. +1 = left, -1 = right.
    """
    if side_rule == _BOTH_SIDES:
        return [1, -1]
    if side_rule == _ONE_SIDE:
        return [side_choice]
    # alternating: odd steps go left (+1), even steps go right (-1)
    return [1 if step_index % 2 == 0 else -1]


def _compute_light_position(
    point: np.ndarray,
    tangent: np.ndarray,
    side_sign: int,
    road_width: float,
    pole_height: float,
) -> np.ndarray:
    """Compute the 3D ENU position of a light on the road edge.

    Offsets perpendicular to the road tangent by half the road width,
    then sets z to the pole height.

    Args:
        point (np.ndarray): 3-element centerline point in ENU meters.
        tangent (np.ndarray): 3-element unit tangent vector at this point.
        side_sign (int): +1 for left side, -1 for right side.
        road_width (float): Road width in meters.
        pole_height (float): Streetlight pole height in meters (becomes z).

    Returns:
        np.ndarray: 3-element ENU position for the light.
    """
    perp = _perpendicular_2d(tangent)
    offset = perp * (road_width / 2.0) * side_sign
    position = point.copy()
    position[:2] += offset[:2]
    position[2] = pole_height
    return position


# ---------------------------------------------------------------------------
# Geometry sampling
# ---------------------------------------------------------------------------


def _sample_geometry(
    geometry: np.ndarray,
    spacing: float,
) -> t.Tuple[t.List[np.ndarray], t.List[np.ndarray]]:
    """Sample positions and tangents along a polyline at fixed intervals.

    Computes cumulative arc length, then samples at multiples of spacing.
    Each sample yields an interpolated position and the local tangent direction.

    Args:
        geometry (np.ndarray): (N, 3) array of ENU points along the road.
        spacing (float): Distance between samples in meters.

    Returns:
        Tuple[List[np.ndarray], List[np.ndarray]]:
            Parallel lists of sampled positions and tangent unit vectors.
    """
    cum_lengths, segment_lengths = _compute_arc_lengths(geometry)
    total_length = cum_lengths[-1]

    if total_length < spacing:
        return [], []

    sample_distances = _get_sample_distances(total_length, spacing)
    return _interpolate_samples(geometry, cum_lengths, segment_lengths, sample_distances)


def _compute_arc_lengths(
    geometry: np.ndarray,
) -> t.Tuple[np.ndarray, np.ndarray]:
    """Compute cumulative arc lengths and per-segment lengths for a polyline.

    Args:
        geometry (np.ndarray): (N, 3) array of ENU points.

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - cumulative arc lengths starting at 0, shape (N,)
            - per-segment lengths, shape (N-1,)
    """
    deltas = np.diff(geometry, axis=0)
    segment_lengths = np.linalg.norm(deltas, axis=1)
    cum_lengths = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    return cum_lengths, segment_lengths


def _get_sample_distances(total_length: float, spacing: float) -> t.List[float]:
    """Generate evenly spaced sample distances along the polyline.

    Starts at spacing/2 so lights appear centered within each interval.

    Args:
        total_length (float): Total arc length of the polyline in meters.
        spacing (float): Desired distance between samples in meters.

    Returns:
        List[float]: Sample distances in meters from the polyline start.
    """
    start = spacing / 2.0
    distances = []
    d = start
    while d < total_length:
        distances.append(d)
        d += spacing
    return distances


def _interpolate_samples(
    geometry: np.ndarray,
    cum_lengths: np.ndarray,
    segment_lengths: np.ndarray,
    sample_distances: t.List[float],
) -> t.Tuple[t.List[np.ndarray], t.List[np.ndarray]]:
    """Interpolate positions and tangents at each sample distance.

    Args:
        geometry (np.ndarray): (N, 3) array of ENU points.
        cum_lengths (np.ndarray): Cumulative arc lengths, shape (N,).
        segment_lengths (np.ndarray): Per-segment lengths, shape (N-1,).
        sample_distances (List[float]): Target distances for sampling.

    Returns:
        Tuple[List[np.ndarray], List[np.ndarray]]:
            Parallel lists of interpolated positions and tangent unit vectors.
    """
    positions = []
    tangents = []

    for dist in sample_distances:
        seg_idx = _find_segment_index(cum_lengths, dist)
        position, tangent = _interpolate_on_segment(
            geometry, cum_lengths, segment_lengths, seg_idx, dist
        )
        positions.append(position)
        tangents.append(tangent)

    return positions, tangents


def _find_segment_index(cum_lengths: np.ndarray, dist: float) -> int:
    """Find the polyline segment index that contains the given arc distance.

    Args:
        cum_lengths (np.ndarray): Cumulative arc lengths, shape (N,).
        dist (float): Target arc distance.

    Returns:
        int: Index of the segment (0-based), clamped to valid range.
    """
    idx = int(np.searchsorted(cum_lengths, dist, side="right")) - 1
    return max(0, min(idx, len(cum_lengths) - 2))


def _interpolate_on_segment(
    geometry: np.ndarray,
    cum_lengths: np.ndarray,
    segment_lengths: np.ndarray,
    seg_idx: int,
    dist: float,
) -> t.Tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate a position and tangent within a single segment.

    Args:
        geometry (np.ndarray): (N, 3) array of ENU points.
        cum_lengths (np.ndarray): Cumulative arc lengths, shape (N,).
        segment_lengths (np.ndarray): Per-segment lengths, shape (N-1,).
        seg_idx (int): Index of the segment to interpolate within.
        dist (float): Target arc distance.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Interpolated position and unit tangent.
    """
    seg_len = segment_lengths[seg_idx]
    start = geometry[seg_idx]
    end = geometry[seg_idx + 1]

    direction = end - start
    if seg_len > 1e-9:
        t_frac = (dist - cum_lengths[seg_idx]) / seg_len
        position = start + direction * np.clip(t_frac, 0.0, 1.0)
        tangent = direction / seg_len
    else:
        position = start.copy()
        tangent = np.array([1.0, 0.0, 0.0])

    return position, tangent
