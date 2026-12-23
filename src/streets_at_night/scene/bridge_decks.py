"""Heights for bridges: where each road leaves the ground, and how high it runs.

The terrain is bare earth, so a road drawn on it runs through the river or over
the road it should cross. This works out a height along every road that has to
leave the ground:

1. A deck runs straight between the points where it meets ground roads. Bridges
   split into several segments, or joined by ramps, are solved together, so
   connected pieces share one height where they meet.
2. A deck stays above the ground, and CLEARANCE_M above every road it crosses.
   Among bridges, the higher OSM ``layer`` is the one on top.
3. Where that lifts a deck above the ground road at its end, the road climbs to
   it no steeper than MAX_GRADE. These raised approaches are ordinary roads, so
   a crossing street or ramp they meet rises with them.

Heights are solved on samples every SAMPLE_M along the roads. Only bridges and
the roads around them are sampled; every other road stays on the ground.
"""

import logging
import typing as t
from collections import deque
from dataclasses import dataclass

import numpy as np
import shapely

from ..models.road_segment import BridgeSpan, RoadSegment
from ..models.terrain import Terrain

log = logging.getLogger(__name__)

# Distance between height samples along a road.
SAMPLE_M: float = 8.0
# Road surface to road surface: about 5 m of headroom plus the deck itself.
CLEARANCE_M: float = 6.5
# Steepest a deck or approach climbs beyond the slope it would have anyway.
MAX_GRADE: float = 0.06
# A road counts as raised above this height; lower is on the ground.
MIN_LIFT_M: float = 0.01
# A road this far up is level from side to side; at the ground it tilts with it.
LEVEL_LIFT_M: float = 2.0

# See get_raised_share.
_SHARED_LIFT_M: float = 1.5
_SEPARATE_LIFT_M: float = 3.5

# A deck keeps this far above bare ground away from its ends.
_GROUND_GAP_M: float = 0.5
# Raising one deck can raise a road that passes under another, so crossings are
# rechecked until they hold. Where a deck and the road under it join too soon
# for the climb between them, each raises the other without end. Roads still
# rising after this many rounds may climb twice as steeply, and all is redone.
_MAX_ROUNDS: int = 8
_MAX_GRADE_DOUBLINGS: int = 4
# Safety stop for raise_roads, which settles on its own.
_MAX_STEPS_PER_SAMPLE: int = 100
_TOLERANCE_M: float = 1e-3
# Longest a mitered corner may reach, in half widths.
_MAX_MITER: float = 2.0


class _UnsettledHeightsError(RuntimeError):
    """The solver hit its safety stop."""


def get_raised_share(lift: np.ndarray) -> np.ndarray:
    """How much a surface counts as a deck of its own rather than as ground.

    A road just off the ground shares its light with the ground around it; one
    high above doesn't. The share runs from 0 to 1 between the two, so pools
    change over smoothly along an approach.

    Args:
        lift (np.ndarray): Heights above the ground in meters.

    Returns:
        np.ndarray: 0 (ground) to 1 (deck), same shape.
    """
    return np.clip((lift - _SHARED_LIFT_M) / (_SEPARATE_LIFT_M - _SHARED_LIFT_M), 0.0, 1.0)


@dataclass(frozen=True)
class RoadProfile:
    """The surface of one road that is raised somewhere, as samples along it.

    Attributes:
        distance: (N,) meters along the road from its first point.
        xy: (N, 2) centerline points.
        side: (N, 2) vectors toward the left edge, in half widths (longer than
            1 at corners, so neighboring pieces share an edge point).
        half_width: Half the road's width in meters.
        z: (N,) surface height at the centerline, in meters above sea level.
        lift: (N,) height above the ground at the centerline.
        tilt: (N,) how much higher the left edge is than the centerline.
        is_bridge: (N - 1,) True between two samples of an OSM bridge, False on
            an approach.
        edge: (N - 1,) index of the road's own geometry edge each piece is on.
    """

    distance: np.ndarray
    xy: np.ndarray
    side: np.ndarray
    half_width: float
    z: np.ndarray
    lift: np.ndarray
    tilt: np.ndarray
    is_bridge: np.ndarray
    edge: np.ndarray

    def get_surface(self, xy: np.ndarray) -> t.Tuple[np.ndarray, np.ndarray]:
        """Surface height and lift of the road beside each point.

        Args:
            xy: (M, 2) points on or near the road.

        Returns:
            tuple[np.ndarray, np.ndarray]: (M,) heights and (M,) lifts, at the
            nearest point of the road's surface.
        """
        start, step = self.xy[:-1], np.diff(self.xy, axis=0)
        length2 = np.maximum((step ** 2).sum(axis=1), 1e-12)
        along = ((xy[:, None] - start[None]) * step[None]).sum(axis=2) / length2
        along = np.clip(along, 0.0, 1.0)
        offset = xy[:, None] - (start[None] + along[..., None] * step[None])
        piece = (offset ** 2).sum(axis=2).argmin(axis=1)
        rows = np.arange(len(xy))
        u = along[rows, piece]
        left = np.stack([-step[piece, 1], step[piece, 0]], axis=1)
        across = (offset[rows, piece] * left).sum(axis=1) / np.sqrt(length2[piece])
        across = np.clip(across / self.half_width, -1.0, 1.0)

        def at(values: np.ndarray) -> np.ndarray:
            return values[piece] + u * (values[piece + 1] - values[piece])

        return at(self.z) + across * at(self.tilt), at(self.lift)


@dataclass(frozen=True)
class BridgeDecks:
    """Every road that leaves the ground.

    Attributes:
        profiles: Surface of each raised road, by its index in the scene's roads.
    """

    profiles: t.Dict[int, RoadProfile]


@dataclass(frozen=True)
class _Crossing:
    """A deck passing over another road.

    Attributes:
        upper: Road index of the deck.
        upper_distance: Where along it, in meters.
        lower: Road index of the road below.
        lower_distance: Where along it, in meters.
        ground: Ground height at the crossing.
        reach: How far each way along the deck the clearance must hold.
    """

    upper: int
    upper_distance: float
    lower: int
    lower_distance: float
    ground: float
    reach: float


@dataclass(frozen=True)
class _Samples:
    """One road's samples (internal): positions plus each sample's height row."""

    distance: np.ndarray
    xy: np.ndarray
    is_bridge: np.ndarray
    edge: np.ndarray
    rows: np.ndarray


def build_bridge_decks(segments: t.List[RoadSegment], terrain: Terrain) -> BridgeDecks:
    """Work out the height of every bridge and of the roads leading up to them.

    Args:
        segments (list[RoadSegment]): The scene's roads.
        terrain (Terrain): Ground under them.

    Returns:
        BridgeDecks: Profiles of the roads that leave the ground; none, with a
        logged warning, if the heights can't be solved.
    """
    if not any(segment.bridge_spans for segment in segments):
        return BridgeDecks({})
    try:
        return BridgeDecks(_solve_heights(segments, terrain).get_profiles())
    except _UnsettledHeightsError:  # flat bridges beat a render that never ends
        log.warning("Bridge heights did not settle; bridges stay on the ground.")
        return BridgeDecks({})


def _solve_heights(segments: t.List[RoadSegment], terrain: Terrain) -> "_DeckNetwork":
    """Solve the network, letting roads that can't fit climb more steeply each time."""
    crossings = _find_crossings(segments, terrain)
    grades = {}
    for _ in range(_MAX_GRADE_DOUBLINGS + 1):
        network = _DeckNetwork(segments, terrain, grades)
        network.set_straight_decks()
        network.raise_roads()
        moving = _settle_crossings(network, crossings)
        if not moving:
            return network
        grades.update({road: 2.0 * grades.get(road, MAX_GRADE) for road in moving})
    log.warning("Bridges on %d roads may be too low over what they cross.", len(moving))
    return network


def _settle_crossings(network: "_DeckNetwork", crossings: t.List[_Crossing]) -> t.Set[int]:
    """Raise decks over what they cross; returns the roads still rising at the end."""
    for _ in range(_MAX_ROUNDS):
        network.start_round()
        if not network.raise_crossings(crossings):
            return set()
        network.raise_roads()
    return network.get_raised_roads()


class _DeckNetwork:
    """The sampled roads around bridges, joined where they share an end point.

    Every sample has a height that only ever goes up. Roads are sampled when a
    raised road reaches them, so the network grows only as far as approaches run.
    """

    def __init__(
        self, segments: t.List[RoadSegment], terrain: Terrain, grades: t.Dict[int, float]
    ) -> None:
        """Join the roads' end points and sample every road with a bridge.

        Args:
            segments (list[RoadSegment]): The scene's roads.
            terrain (Terrain): Ground under them.
            grades (dict[int, float]): Steepest climb of the roads allowed more
                than MAX_GRADE, by road index.
        """
        self._grades = grades
        self._segments = segments
        self._terrain = terrain
        self._ground: t.List[float] = []
        self._z: t.List[float] = []
        # Neighbors of each sample: (row, most it can differ in height, is on a bridge).
        self._links: t.List[t.List[t.Tuple[int, float, bool]]] = []
        self._samples: t.Dict[int, _Samples] = {}
        self._junction_rows: t.Dict[int, int] = {}
        self._junction_of_row: t.Dict[int, int] = {}
        self._changed: t.Deque[int] = deque()
        self._raised: t.Set[int] = set()

        ends = np.array([s.geometry[[0, -1], :2] for s in segments]).reshape(-1, 2)
        # Shared OSM nodes project to the same point; centimeters absorb rounding.
        _, junction = np.unique(np.round(ends * 100.0).astype(np.int64), axis=0,
                                return_inverse=True)
        self._junctions = junction.reshape(-1, 2)
        order = np.argsort(junction.reshape(-1), kind="stable")
        starts = np.searchsorted(junction.reshape(-1)[order], np.arange(junction.max() + 2))
        self._ends_by_junction = order
        self._junction_starts = starts
        for road, segment in enumerate(segments):
            if segment.bridge_spans:
                self._add_road(road)

    # -- network -----------------------------------------------------------

    def _get_ends(self, junction: int) -> t.List[t.Tuple[int, int]]:
        """(road, end) of every road end at a junction; end 0 is the first point."""
        lo, hi = self._junction_starts[junction], self._junction_starts[junction + 1]
        return [divmod(int(end), 2) for end in self._ends_by_junction[lo:hi]]

    def _add_row(self, ground: float) -> int:
        """Add one sample standing on the ground."""
        self._ground.append(ground)
        self._z.append(ground)
        self._links.append([])
        return len(self._z) - 1

    def _add_road(self, road: int) -> None:
        """Sample a road and link its samples, sharing the ones at its ends."""
        segment = self._segments[road]
        points = segment.geometry[:, :2]
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        pieces = np.maximum(np.ceil(lengths / SAMPLE_M), 1).astype(np.int64)
        edge = np.repeat(np.arange(len(lengths)), pieces)
        share = (np.arange(len(edge)) - np.repeat(np.cumsum(pieces) - pieces, pieces)) / pieces[edge]
        xy = np.concatenate([points[edge] + share[:, None] * np.diff(points, axis=0)[edge],
                             points[-1:]])
        begin = np.concatenate([[0.0], np.cumsum(lengths)])
        distance = np.concatenate([begin[edge] + share * lengths[edge], begin[-1:]])
        on_bridge = np.zeros(len(lengths), dtype=bool)
        for span in segment.bridge_spans:
            on_bridge[span.start:span.end] = True
        is_bridge = on_bridge[edge]

        ground = self._terrain.get_heights(xy).tolist()
        rows = [self._get_junction_row(int(self._junctions[road, 0]), ground[0])]
        rows += [self._add_row(height) for height in ground[1:-1]]
        rows.append(self._get_junction_row(int(self._junctions[road, 1]), ground[-1]))
        for k, gap in enumerate(np.diff(distance).tolist()):
            a, b, bridge = rows[k], rows[k + 1], bool(is_bridge[k])
            climb = gap * self._grades.get(road, MAX_GRADE)
            self._links[a].append((b, climb, bridge))
            self._links[b].append((a, climb, bridge))
        self._samples[road] = _Samples(distance, xy, is_bridge, edge, np.array(rows))

    def _get_junction_row(self, junction: int, ground: float) -> int:
        """The sample shared by every road end at a junction (added on first use)."""
        if junction not in self._junction_rows:
            row = self._add_row(ground)
            self._junction_rows[junction] = row
            self._junction_of_row[row] = junction
        return self._junction_rows[junction]

    def _is_floating(self, junction: int) -> bool:
        """True where bridges join only bridges, so nothing holds them at the ground.

        A bridge that just stops (a dead end, or the edge of the map) does
        come down to the ground there.
        """
        ends = self._get_ends(junction)
        if len(ends) < 2:
            return False
        for road, end in ends:
            segment = self._segments[road]
            last = len(segment.geometry) - 1
            point = last if end else 0
            if not any(point in (span.start, span.end) for span in segment.bridge_spans):
                return False
        return True

    # -- heights -----------------------------------------------------------

    def set_straight_decks(self) -> None:
        """Lay every deck straight between its ends, but never under the ground."""
        runs = [run for road in list(self._samples) for run in self._get_runs(road)]
        ends = {row for rows, _ in runs for row in (int(rows[0]), int(rows[-1]))}
        floating = [
            row for row in sorted(ends)
            if row in self._junction_of_row and self._is_floating(self._junction_of_row[row])
        ]
        heights = self._solve_floating(runs, floating)
        for rows, distance in runs:
            a, b = int(rows[0]), int(rows[-1])
            straight = np.interp(
                distance, distance[[0, -1]],
                [heights.get(a, self._ground[a]), heights.get(b, self._ground[b])],
            )
            to_ground = np.full(len(rows), np.inf)
            if a not in heights:
                to_ground = distance - distance[0]
            if b not in heights:
                to_ground = np.minimum(to_ground, distance[-1] - distance)
            gap = np.minimum(_GROUND_GAP_M, to_ground * MAX_GRADE)
            for row, height, above in zip(rows.tolist(), straight.tolist(), gap.tolist()):
                self._raise_row(row, max(height, self._ground[row] + above))

    def _get_runs(self, road: int) -> t.List[t.Tuple[np.ndarray, np.ndarray]]:
        """(rows, distances) of each unbroken stretch of bridge on a road."""
        samples = self._samples[road]
        padded = np.concatenate([[False], samples.is_bridge, [False]])
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        stops = np.flatnonzero(~padded[1:] & padded[:-1])
        return [
            (samples.rows[a:b + 1], samples.distance[a:b + 1]) for a, b in zip(starts, stops)
        ]

    def _solve_floating(
        self, runs: t.List[t.Tuple[np.ndarray, np.ndarray]], floating: t.List[int]
    ) -> t.Dict[int, float]:
        """Heights where bridges join in the air: each the average of its neighbors.

        Weighting neighbors by 1 / distance puts a joint of two pieces exactly
        on the straight line between their far ends.

        Args:
            runs: Every bridge stretch.
            floating: Rows of the joints to solve.

        Returns:
            dict[int, float]: Height of each joint.
        """
        if not floating:
            return {}
        index = {row: i for i, row in enumerate(floating)}
        # The tiny pull to the ground settles a loop of bridges that never lands.
        matrix = np.eye(len(floating)) * 1e-9
        target = np.array([self._ground[row] for row in floating]) * 1e-9
        for rows, distance in runs:
            weight = 1.0 / max(float(distance[-1] - distance[0]), 1e-3)
            for row, other in ((int(rows[0]), int(rows[-1])), (int(rows[-1]), int(rows[0]))):
                if row not in index:
                    continue
                matrix[index[row], index[row]] += weight
                if other in index:
                    matrix[index[row], index[other]] -= weight
                else:
                    target[index[row]] += weight * self._ground[other]
        return dict(zip(floating, np.linalg.solve(matrix, target).tolist()))

    def _raise_row(self, row: int, height: float) -> bool:
        """Raise a sample to at least a height; True when it moved."""
        if not height > self._z[row] + _TOLERANCE_M:  # also turns down NaN
            return False
        self._z[row] = height
        self._changed.append(row)
        self._raised.add(row)
        return True

    def raise_roads(self) -> None:
        """Raise whatever is next to a raised sample until no step is too steep.

        Along a bridge the height itself may fall by MAX_GRADE. Along a ground
        road going downhill the lift does, so an approach keeps the hill it is
        on. Going uphill the height does, and the hill comes up to meet it: were
        the lift kept there too, a loop of bridge down and road up would gain
        height on every lap. No sample ever raises another above itself.

        Raises:
            _UnsettledHeightsError: The heights are still moving after far more
                steps than real roads take.
        """
        steps = 0
        while self._changed:
            steps += 1
            if steps > _MAX_STEPS_PER_SAMPLE * len(self._z):
                raise _UnsettledHeightsError
            row = self._changed.popleft()
            lift = self._z[row] - self._ground[row]
            if lift > MIN_LIFT_M:
                self._add_roads_at(row)
            for other, climb, is_bridge in self._links[row]:
                base = self._z[row]
                if not is_bridge:
                    base = min(base, self._ground[other] + lift)
                self._raise_row(other, base - climb)

    def _add_roads_at(self, row: int) -> None:
        """Sample the roads that meet at a row, if it is a junction."""
        if row not in self._junction_of_row:
            return
        for road, _ in self._get_ends(self._junction_of_row[row]):
            if road not in self._samples:
                self._add_road(road)

    def _get_height(self, road: int, distance: float, ground: float) -> float:
        """Height of a road at a point; the ground there when it isn't sampled."""
        samples = self._samples.get(road)
        if samples is None:
            return ground
        k = int(np.searchsorted(samples.distance, distance, side="right")) - 1
        k = min(max(k, 0), len(samples.distance) - 2)
        a, b = int(samples.rows[k]), int(samples.rows[k + 1])
        gap = float(samples.distance[k + 1] - samples.distance[k])
        u = (distance - float(samples.distance[k])) / max(gap, 1e-9)
        return self._z[a] + u * (self._z[b] - self._z[a])

    def start_round(self) -> None:
        """Forget which samples have been raised so far (see get_raised_roads)."""
        self._raised.clear()

    def get_raised_roads(self) -> t.Set[int]:
        """Roads with a sample raised since the last start_round."""
        return {
            road for road, samples in self._samples.items()
            if not self._raised.isdisjoint(samples.rows.tolist())
        }

    def raise_crossings(self, crossings: t.List[_Crossing]) -> bool:
        """Raise each deck to its clearance over the road below; True if any moved."""
        moved = False
        for crossing in crossings:
            needed = CLEARANCE_M + self._get_height(
                crossing.lower, crossing.lower_distance, crossing.ground)
            samples = self._samples[crossing.upper]
            first = np.searchsorted(
                samples.distance, crossing.upper_distance - crossing.reach, side="right") - 1
            last = np.searchsorted(samples.distance, crossing.upper_distance + crossing.reach)
            for row in samples.rows[max(first, 0):last + 1].tolist():
                moved |= self._raise_row(row, needed)
        return moved

    # -- result ------------------------------------------------------------

    def get_profiles(self) -> t.Dict[int, RoadProfile]:
        """Surfaces of the sampled roads that ended up off the ground."""
        ground, z = np.array(self._ground), np.array(self._z)
        profiles = {}
        for road, samples in self._samples.items():
            lift = z[samples.rows] - ground[samples.rows]
            if lift.max() <= MIN_LIFT_M:
                continue
            half_width = self._segments[road].width / 2.0
            side = _get_sides(samples.xy)
            left = self._terrain.get_heights(samples.xy + side * half_width)
            right = self._terrain.get_heights(samples.xy - side * half_width)
            follow = 1.0 - np.clip(lift / LEVEL_LIFT_M, 0.0, 1.0)
            profiles[road] = RoadProfile(
                samples.distance, samples.xy, side, half_width, z[samples.rows], lift,
                (left - right) / 2.0 * follow, samples.is_bridge, samples.edge,
            )
        return profiles


def _get_sides(xy: np.ndarray) -> np.ndarray:
    """Mitered vectors toward the left edge at each point of a line, in half widths."""
    step = np.diff(xy, axis=0)
    length = np.linalg.norm(step, axis=1, keepdims=True)
    left = np.stack([-step[:, 1], step[:, 0]], axis=1) / np.maximum(length, 1e-9)
    before = np.concatenate([left[:1], left])
    after = np.concatenate([left, left[-1:]])
    total = before + after
    middle = total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-9)
    cosine = (middle * after).sum(axis=1, keepdims=True)
    return middle / np.maximum(cosine, 1.0 / _MAX_MITER)


def _find_crossings(segments: t.List[RoadSegment], terrain: Terrain) -> t.List[_Crossing]:
    """Every place a bridge passes over another road without joining it.

    The road below is one on the ground, or a bridge on a lower layer. Two
    bridges on the same layer say nothing about which is on top, so they are
    left alone.

    Args:
        segments (list[RoadSegment]): The scene's roads.
        terrain (Terrain): Ground under them.

    Returns:
        list[_Crossing]: The crossings.
    """
    lines = np.array([shapely.linestrings(s.geometry[:, :2]) for s in segments], dtype=object)
    spans = [(road, span) for road, segment in enumerate(segments) for span in segment.bridge_spans]
    decks = np.array(
        [shapely.linestrings(segments[road].geometry[span.start:span.end + 1, :2])
         for road, span in spans], dtype=object)
    deck_index, lower_index = shapely.STRtree(lines).query(decks, predicate="intersects")
    upper_index = np.array([road for road, _ in spans])[deck_index]
    other = upper_index != lower_index
    deck_index, lower_index, upper_index = deck_index[other], lower_index[other], upper_index[other]
    points, pair = shapely.get_parts(
        shapely.extract_unique_points(shapely.intersection(decks[deck_index], lines[lower_index])),
        return_index=True)
    upper, lower, deck = upper_index[pair], lower_index[pair], deck_index[pair]
    upper_distance = shapely.line_locate_point(lines[upper], points)
    lower_distance = shapely.line_locate_point(lines[lower], points)
    ground = terrain.get_heights(shapely.get_coordinates(points))
    at_end = _is_near_end(lines[upper], upper_distance) & _is_near_end(lines[lower], lower_distance)
    crossings = []
    for i in np.flatnonzero(~at_end).tolist():
        below = segments[lower[i]]
        if _get_layer(below, float(lower_distance[i])) >= spans[deck[i]][1].layer:
            continue
        crossings.append(_Crossing(
            int(upper[i]), float(upper_distance[i]), int(lower[i]), float(lower_distance[i]),
            float(ground[i]), below.width / 2.0,
        ))
    for road, span in spans:
        if not lines[road].is_simple:
            crossings += _find_self_crossings(road, span, segments[road], terrain)
    return crossings


def _find_self_crossings(
    road: int, span: BridgeSpan, segment: RoadSegment, terrain: Terrain
) -> t.List[_Crossing]:
    """Where a bridge passes over another part of its own road, as on a loop ramp."""
    points = segment.geometry[:, :2]
    deck = shapely.linestrings(points[span.start:span.end + 1])
    deck_begin = shapely.length(shapely.linestrings(points[:span.start + 1])) if span.start else 0.0
    rest = ((points[:span.start + 1], 0.0), (points[span.end:], deck_begin + deck.length))
    shared = [
        (along, begin + part_distance)
        for part, begin in rest for along, part_distance in _get_shared_points(deck, part)
    ]
    crossings = []
    for along, lower_distance in shared:
        # The bridge's own ends touch the rest of the road.
        if (min(along, deck.length - along) < 0.5
                or _get_layer(segment, lower_distance) >= span.layer):
            continue
        point = shapely.get_coordinates(deck.interpolate(along))
        crossings.append(_Crossing(
            road, deck_begin + along, road, lower_distance,
            float(terrain.get_heights(point)[0]), segment.width / 2.0,
        ))
    return crossings


def _get_shared_points(
    deck: shapely.LineString, part: np.ndarray
) -> t.List[t.Tuple[float, float]]:
    """Where a deck meets another line: distances along the deck and along the line.

    Args:
        deck: The bridge's centerline.
        part: (N, 2) points of the other line; no line with fewer than 2.

    Returns:
        list[tuple[float, float]]: One pair per shared point.
    """
    if len(part) < 2:
        return []
    line = shapely.linestrings(part)
    points = shapely.get_parts(shapely.extract_unique_points(deck.intersection(line)))
    return [(deck.project(point), line.project(point)) for point in points]


def _is_near_end(lines: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """True where a point is at an end of its line, where roads join."""
    return (distance < 0.5) | (distance > shapely.length(lines) - 0.5)


def _get_layer(segment: RoadSegment, distance: float) -> float:
    """Layer of the bridge a road is on at a distance; below every bridge if none."""
    points = segment.geometry[:, :2]
    begin = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    for span in segment.bridge_spans:
        if begin[span.start] <= distance <= begin[span.end]:
            return span.layer
    return -np.inf
