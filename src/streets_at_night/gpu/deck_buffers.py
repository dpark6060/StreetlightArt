"""Turn raised roads into deck triangles, and find what is left to paint.

A raised road is a flat strip at its profile's height, with side faces: down by
the deck's thickness on a bridge, down into the ground on an approach. Where a
road leaves the ground it is drawn both ways for a few meters, painted and as a
strip of the same color at the same height, so the seam doesn't show.
"""

import typing as t

import numpy as np

from ..models.terrain import Terrain
from ..scene.bridge_decks import MIN_LIFT_M, RoadProfile, get_raised_share

# Deck vertex: centerline point at the edge's height (3), vector to the edge in
# half widths (2), half width (1), linear color (3), surface (1): the albedo
# alpha it writes, which tells city_decals.wgsl how to light it. The top is 1
# (like the ground) plus its raised share. A side is DECK_SIDE minus the distance
# below the top (m). The underside is 0, like a building: never lit.
DECK_FLOATS: int = 10
DECK_SIDE: float = -1.0
DECK_UNDERSIDE: float = 0.0

DECK_THICKNESS_M: float = 1.0
# Side faces of an approach reach this far into the ground.
APPROACH_SINK_M: float = 1.0
# A road is no longer painted on the ground once it is this far above it.
PAINT_MAX_LIFT_M: float = 0.3

# Triangles rounding off each raised road end, so roads meeting at an angle
# leave no gap between their square ends.
_CAP_TRIANGLES: int = 6


def build_deck_triangles(
    profile: RoadProfile, color: t.Sequence[float], terrain: Terrain
) -> np.ndarray:
    """Deck triangles of one raised road.

    Args:
        profile (RoadProfile): The road's surface.
        color: Linear road color.
        terrain (Terrain): Ground under it (how far approach sides reach down).

    Returns:
        np.ndarray: (3T, DECK_FLOATS) float32 vertices.
    """
    pieces = np.flatnonzero(np.maximum(profile.lift[:-1], profile.lift[1:]) > MIN_LIFT_M)
    a, b = pieces, pieces + 1
    is_bridge = profile.is_bridge[pieces]
    top_surface = 1.0 + get_raised_share(profile.lift)
    parts = [_quads(profile, color, [
        (a, 1.0, profile.z[a] + profile.tilt[a], top_surface[a]),
        (b, 1.0, profile.z[b] + profile.tilt[b], top_surface[b]),
        (a, -1.0, profile.z[a] - profile.tilt[a], top_surface[a]),
        (b, -1.0, profile.z[b] - profile.tilt[b], top_surface[b]),
    ])]
    under = {}
    for sign in (1.0, -1.0):
        ground = terrain.get_heights(profile.xy + sign * profile.side * profile.half_width)
        top = profile.z + sign * profile.tilt
        for rows, key in ((a, "a"), (b, "b")):
            under[sign, key] = np.where(
                is_bridge, top[rows] - DECK_THICKNESS_M, ground[rows] - APPROACH_SINK_M)
        parts.append(_quads(profile, color, [
            (a, sign, top[a], DECK_SIDE), (b, sign, top[b], DECK_SIDE),
            (a, sign, under[sign, "a"], DECK_SIDE - (top[a] - under[sign, "a"])),
            (b, sign, under[sign, "b"], DECK_SIDE - (top[b] - under[sign, "b"])),
        ]))
    parts.append(_quads(profile, color, [
        (a, 1.0, under[1.0, "a"], DECK_UNDERSIDE), (b, 1.0, under[1.0, "b"], DECK_UNDERSIDE),
        (a, -1.0, under[-1.0, "a"], DECK_UNDERSIDE), (b, -1.0, under[-1.0, "b"], DECK_UNDERSIDE),
    ]))
    parts += [_cap(profile, color, end) for end in (0, -1) if profile.lift[end] > PAINT_MAX_LIFT_M]
    return np.concatenate(parts)


def _quads(
    profile: RoadProfile,
    color: t.Sequence[float],
    corners: t.List[t.Tuple[np.ndarray, float, np.ndarray, t.Union[np.ndarray, float]]],
) -> np.ndarray:
    """Two triangles per piece from four corners.

    Args:
        profile (RoadProfile): The road.
        color: Linear color.
        corners: (samples, edge sign, heights, surface values) of the near and
            far corner on one edge, then the near and far corner on the other.

    Returns:
        np.ndarray: (6 * pieces, DECK_FLOATS) float32 vertices.
    """
    out = np.empty((len(corners[0][0]), 6, DECK_FLOATS), dtype=np.float32)
    for slot, corner in enumerate((0, 1, 2, 2, 1, 3)):
        rows, sign, z, surface = corners[corner]
        out[:, slot, 0:2] = profile.xy[rows]
        out[:, slot, 2] = z
        out[:, slot, 3:5] = sign * profile.side[rows]
        out[:, slot, 9] = surface
    out[:, :, 5] = profile.half_width
    out[:, :, 6:9] = color
    return out.reshape(-1, DECK_FLOATS)


def _cap(profile: RoadProfile, color: t.Sequence[float], end: int) -> np.ndarray:
    """A level half circle past one end of a raised road (end 0 or -1)."""
    left = np.arctan2(profile.side[end, 1], profile.side[end, 0])
    turn = np.pi if end == 0 else -np.pi
    angles = left + np.linspace(0.0, turn, _CAP_TRIANGLES + 1)
    rim = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    out = np.zeros((_CAP_TRIANGLES, 3, DECK_FLOATS), dtype=np.float32)
    out[:, :, 0:2] = profile.xy[end]
    out[:, :, 2] = profile.z[end]
    out[:, 1, 3:5] = rim[:-1]
    out[:, 2, 3:5] = rim[1:]
    out[:, :, 5] = profile.half_width
    out[:, :, 6:9] = color
    out[:, :, 9] = 1.0 + get_raised_share(profile.lift[end])
    return out.reshape(-1, DECK_FLOATS)


def get_painted_edges(profile: RoadProfile) -> t.Tuple[np.ndarray, np.ndarray]:
    """The parts of a raised road that are still on the ground, as line pieces.

    Args:
        profile (RoadProfile): The road's surface.

    Returns:
        tuple[np.ndarray, np.ndarray]: (P, 2) start and end points, one piece
        per unbroken painted stretch of each of the road's geometry edges.
    """
    painted = np.minimum(profile.lift[:-1], profile.lift[1:]) < PAINT_MAX_LIFT_M
    new_edge = np.concatenate([[True], np.diff(profile.edge) != 0])
    was_painted = np.concatenate([[False], painted[:-1]])
    starts = np.flatnonzero(painted & (new_edge | ~was_painted))
    is_last = np.concatenate([new_edge[1:] | ~painted[1:], [True]])
    stops = np.flatnonzero(painted & is_last) + 1
    return profile.xy[starts], profile.xy[stops]
