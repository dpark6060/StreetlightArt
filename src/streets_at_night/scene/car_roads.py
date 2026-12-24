"""Whole roads for cars to drive: map pieces joined end to end.

OSM splits a road at every junction. A car that only knew its own piece would
appear and vanish every block, so pieces are joined where exactly two ends of
the same road (class, name and one-way flag) meet. Three or more such ends are
a real fork: the road stops there. Unnamed pieces are never joined.
"""

import dataclasses
import typing as t
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..models.road_segment import RoadSegment
from .bridge_decks import BridgeDecks

# One end of a road piece: (index in the scene's roads, True for its first point).
_End = t.Tuple[int, bool]


@dataclass(frozen=True)
class CarRoads:
    """Joined roads as flat arrays; road r owns points ``starts[r]:starts[r + 1]``.

    Attributes:
        starts: (R + 1,) index of each road's first point.
        xy: (P, 2) centerline points in ENU meters.
        distance: (P,) meters along the road from its first point.
        piece: (P,) index in the scene's roads of the piece leaving each point
            (a road's last point repeats the one before).
        is_closed: (R,) True for a ring, whose end is its start.
        z: (P,) surface height where the road is raised, in meters.
        lift: (P,) height of the road above the ground; 0 on the ground.
        tilt: (P,) rise of the surface per meter toward the road's left.
    """

    starts: np.ndarray
    xy: np.ndarray
    distance: np.ndarray
    piece: np.ndarray
    is_closed: np.ndarray
    z: np.ndarray
    lift: np.ndarray
    tilt: np.ndarray

    def __len__(self) -> int:
        return len(self.is_closed)

    @property
    def lengths(self) -> np.ndarray:
        """(R,) length of each road in meters."""
        return self.distance[self.starts[1:] - 1]


def build_car_roads(segments: t.List[RoadSegment]) -> CarRoads:
    """Join the scene's road pieces into whole roads on flat ground.

    A one-way road keeps its direction of travel; a two-way piece may be
    turned around to follow the piece before it.

    Args:
        segments (list[RoadSegment]): The scene's roads.

    Returns:
        CarRoads: Every piece in exactly one road; pieces with no length left out.
    """
    lengths = [_get_steps(segment.geometry).sum() for segment in segments]
    usable = [i for i, length in enumerate(lengths) if length > 0.0]
    chains = _join_pieces(segments, usable)

    xy, distance, piece, starts, is_closed = [], [], [], [0], []
    for chain in chains:
        points, owner = _get_chain_points(segments, chain)
        along = np.concatenate([[0.0], np.cumsum(_get_steps(points))])
        xy.append(points)
        distance.append(along)
        piece.append(owner)
        starts.append(starts[-1] + len(points))
        is_closed.append(get_node(points[0]) == get_node(points[-1]))
    count = starts[-1]
    return CarRoads(
        starts=np.array(starts, dtype=np.int64),
        xy=np.concatenate(xy) if xy else np.zeros((0, 2)),
        distance=np.concatenate(distance) if distance else np.zeros(0),
        piece=np.concatenate(piece) if piece else np.zeros(0, dtype=np.int64),
        is_closed=np.array(is_closed, dtype=bool),
        z=np.zeros(count), lift=np.zeros(count), tilt=np.zeros(count),
    )


def add_decks(roads: CarRoads, segments: t.List[RoadSegment], decks: BridgeDecks) -> CarRoads:
    """The same roads with the heights of bridges and the climbs up to them.

    Pieces that leave the ground take the points of their deck, so cars follow
    the surface that is drawn.

    Args:
        roads (CarRoads): Roads from build_car_roads.
        segments (list[RoadSegment]): The scene's roads they were joined from.
        decks (BridgeDecks): The scene's raised roads.

    Returns:
        CarRoads: The same roads, with more points where they are raised.
    """
    if not decks.profiles:
        return roads
    road = np.repeat(np.arange(len(roads)), np.diff(roads.starts))
    is_raised = np.isin(roads.piece, list(decks.profiles))
    # Runs of points leaving along one piece; a road's last point belongs to the last run.
    is_new = np.concatenate([[True], (np.diff(roads.piece) != 0) | (np.diff(road) != 0)])
    begins = np.flatnonzero(is_new)
    ends = np.concatenate([begins[1:], [len(road)]])

    columns: t.Dict[str, t.List[np.ndarray]] = defaultdict(list)
    counts = np.zeros(len(roads), dtype=np.int64)
    for begin, end in zip(begins.tolist(), ends.tolist()):
        is_last = end == roads.starts[road[begin] + 1]
        if is_raised[begin]:
            part = _get_deck_points(roads, segments, decks, begin, is_last)
        else:
            part = {name: getattr(roads, name)[begin:end]
                    for name in ("xy", "distance", "z", "lift", "tilt")}
        for name, values in part.items():
            columns[name].append(values)
        size = len(part["distance"])
        columns["piece"].append(np.full(size, roads.piece[begin]))
        counts[road[begin]] += size
    return dataclasses.replace(
        roads, starts=np.concatenate([[0], np.cumsum(counts)]),
        **{name: np.concatenate(parts) for name, parts in columns.items()},
    )


def _get_deck_points(
    roads: CarRoads, segments: t.List[RoadSegment], decks: BridgeDecks, begin: int, is_last: bool
) -> t.Dict[str, np.ndarray]:
    """A raised piece's points, in the direction its road runs.

    The point it shares with the next piece is left to that piece, unless the
    road ends here.
    """
    piece = int(roads.piece[begin])
    profile = decks.profiles[piece]
    along, tilt = profile.distance, profile.tilt / profile.half_width
    order = slice(None)
    start = roads.xy[begin]
    geometry = segments[piece].geometry
    # The next point tells a ring's two directions apart; its ends are one point.
    ahead = roads.xy[begin + 1]
    if not (np.array_equal(start, geometry[0, :2]) and np.array_equal(ahead, geometry[1, :2])):
        order, along, tilt = slice(None, None, -1), along[-1] - along, -tilt
    part = {
        "xy": profile.xy[order], "distance": roads.distance[begin] + along[order],
        "z": profile.z[order], "lift": profile.lift[order], "tilt": tilt[order],
    }
    return part if is_last else {name: values[:-1] for name, values in part.items()}


def _get_steps(points: np.ndarray) -> np.ndarray:
    """Length of each step of a polyline, seen from above."""
    return np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)


def get_node(point: np.ndarray) -> t.Tuple[int, int]:
    """The junction a road end is at; centimeters absorb rounding."""
    return round(float(point[0]) * 100.0), round(float(point[1]) * 100.0)


def _join_pieces(segments: t.List[RoadSegment], usable: t.List[int]) -> t.List[t.List[_End]]:
    """Order pieces into roads.

    Args:
        segments (list[RoadSegment]): The scene's roads.
        usable (list[int]): Indices of the pieces to join.

    Returns:
        list[list[_End]]: Per road, the pieces in driving order, each with the
        end it is entered by.
    """
    meeting: t.Dict[tuple, t.List[_End]] = defaultdict(list)
    for i in usable:
        segment = segments[i]
        if segment.road_key is None:
            continue
        road = (segment.road_type, segment.road_key, segment.oneway)
        meeting[(get_node(segment.geometry[0]), road)].append((i, True))
        meeting[(get_node(segment.geometry[-1]), road)].append((i, False))
    partner: t.Dict[_End, _End] = {}
    for ends in meeting.values():
        if len(ends) != 2 or ends[0][0] == ends[1][0]:
            continue
        a, b = ends
        if segments[a[0]].oneway and a[1] == b[1]:
            continue  # two one-way pieces pointing at each other
        partner[a], partner[b] = b, a

    done: t.Set[int] = set()

    def drive(entered: t.Optional[_End]) -> t.List[_End]:
        chain = []
        while entered is not None and entered[0] not in done:
            done.add(entered[0])
            chain.append(entered)
            entered = partner.get((entered[0], not entered[1]))
        return chain

    chains = []
    for i in usable:
        # A two-way road may also start at a piece's far end.
        for end in ((i, True),) if segments[i].oneway else ((i, True), (i, False)):
            if i not in done and end not in partner:
                chains.append(drive(end))
    # Only rings are left; they start anywhere.
    chains += [drive((i, True)) for i in usable if i not in done]
    return chains


def _get_chain_points(
    segments: t.List[RoadSegment], chain: t.List[_End]
) -> t.Tuple[np.ndarray, np.ndarray]:
    """A road's (N, 2) points and the piece leaving each, without repeated points."""
    points, owner = [], []
    for i, from_start in chain:
        geometry = segments[i].geometry[:, :2]
        geometry = geometry if from_start else geometry[::-1]
        points.append(geometry[:-1])
        owner.append(np.full(len(geometry) - 1, i, dtype=np.int64))
    last = geometry[-1:]
    return np.concatenate([*points, last]), np.concatenate([*owner, owner[-1][-1:]])
