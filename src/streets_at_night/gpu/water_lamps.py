"""Which lamps show in the water, and how high that water is."""

import typing as t

import numpy as np
import shapely

from ..models.terrain import Terrain
from ..models.water import Water

# Lamps farther than this from water don't show in it: something is in the way (m).
SHORE_REACH_M: float = 200.0


def find_water_heights(
    xy: np.ndarray, water: Water, terrain: Terrain, buildings: t.Sequence[t.Any]
) -> np.ndarray:
    """Height of the water each lamp shows in.

    A lamp shows in the nearest water, unless that is out of reach or a building
    stands between them.

    Args:
        xy: (N, 2) places of the lamps, in ENU meters.
        water: The scene's water.
        terrain: The ground, level under the water.
        buildings: The scene's buildings.

    Returns:
        (N,) heights above sea level; NaN for lamps that show in none.
    """
    heights = np.full(len(xy), np.nan)
    if len(xy) == 0 or not water.bodies:
        return heights
    nearest = _find_nearest_water(xy, np.array([body.polygon for body in water.bodies]))
    near = np.flatnonzero(~np.isnan(nearest[:, 0]))
    ways = shapely.linestrings(np.stack([xy[near], nearest[near]], axis=1))
    if len(buildings) and len(near):
        # Outlines, not areas: a lamp on a building's wall stands on one.
        tree = shapely.STRtree([shapely.Polygon(b.footprint) for b in buildings])
        blocked = np.unique(tree.query(ways, predicate="crosses")[0])
        near = np.delete(near, blocked)
    heights[near] = terrain.get_heights(nearest[near])
    return heights


def _find_nearest_water(xy: np.ndarray, polygons: np.ndarray) -> np.ndarray:
    """(N, 2) nearest place with water; a lamp over water is there already, NaN is none."""
    nearest = np.full(xy.shape, np.nan)
    points = shapely.points(xy)
    # Edge by edge: a coast is one outline with tens of thousands of them.
    corners, ring = shapely.get_coordinates(
        shapely.get_parts(shapely.boundary(polygons)), return_index=True)
    is_edge = np.diff(ring) == 0
    edges = shapely.linestrings(np.stack([corners[:-1], corners[1:]], axis=1)[is_edge])
    point, edge = shapely.STRtree(edges).query_nearest(
        points, max_distance=SHORE_REACH_M, all_matches=False)
    ways = shapely.shortest_line(points[point], edges[edge])
    nearest[point] = shapely.get_coordinates(ways).reshape(-1, 2, 2)[:, 1]
    over_water = np.unique(shapely.STRtree(polygons).query(points, predicate="within")[0])
    nearest[over_water] = xy[over_water]
    return nearest
