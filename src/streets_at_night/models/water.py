"""The water in a scene, and the ground made level under it."""

from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
import shapely

from .terrain import Terrain

# Elevation data has a lake's banks in some shoreline points, so its level is low
# among them (percent).
_SHORE_PERCENTILE: float = 25.0


class WaterKind(Enum):
    """What sets a body of water's level."""

    SEA = "sea"      # 0 m
    LAKE = "lake"    # its shore
    RIVER = "river"  # follows the ground


@dataclass(frozen=True)
class WaterBody:
    """One stretch of water.

    Attributes:
        polygon: Its outline, in ENU meters, cut off at the edge of the map.
        shore: (N, 2) points where it meets land.
        kind: What sets its level.
    """

    polygon: shapely.Polygon
    shore: np.ndarray
    kind: WaterKind


@dataclass(frozen=True)
class Water:
    """All the water in a scene; no bodies where there is none."""

    bodies: tuple[WaterBody, ...]


def level_terrain(terrain: Terrain, water: Water) -> Terrain:
    """Flatten the ground under the sea and lakes.

    Elevation data has the sea floor in places, and bumps on lakes.

    Args:
        terrain: The ground.
        water: The water on it.

    Returns:
        The ground with each sea and lake at one height; rivers are left alone.
    """
    if terrain.is_flat:
        return terrain
    heights = terrain.heights.copy()
    for body in water.bodies:
        if body.kind is not WaterKind.RIVER:
            _level_body(terrain, body, heights)
    return replace(terrain, heights=heights)


def _level_body(terrain: Terrain, body: WaterBody, heights: np.ndarray) -> None:
    """Set the grid points inside a body to its level, in place."""
    level = 0.0
    if body.kind is WaterKind.LAKE and len(body.shore):
        level = float(np.percentile(terrain.get_heights(body.shore), _SHORE_PERCENTILE))
    box = (np.array(body.polygon.bounds).reshape(2, 2) - terrain.origin) / terrain.spacing
    low = np.maximum(np.ceil(box[0]).astype(int), 0)
    high = np.minimum(np.floor(box[1]).astype(int) + 1, heights.shape[::-1])
    if (high <= low).any():
        return  # smaller than the grid's cells
    cols, rows = np.meshgrid(np.arange(low[0], high[0]), np.arange(low[1], high[1]))
    x = terrain.origin[0] + cols * terrain.spacing
    y = terrain.origin[1] + rows * terrain.spacing
    shapely.prepare(body.polygon)
    inside = shapely.contains_xy(body.polygon, x, y)
    heights[rows[inside], cols[inside]] = level
