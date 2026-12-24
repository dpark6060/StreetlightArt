"""Shape a building from measured roof heights: a stack of flat-topped tiers.

Lidar gives a height every meter or so over a footprint. The lowest roof level
fills the footprint; each higher level fills the part of it that stands above
the one before, so a tower on a podium, or a stepped crown, keeps its outline.
"""

import math
import typing as t

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient

# Heights below this are the ground, or a gap in the building (m).
_MIN_ROOF_M: float = 2.5
# A new tier starts this far above the last one: meters, or a share of its height.
_MIN_STEP_M: float = 4.0
_MIN_STEP_SHARE: float = 0.08
# The smallest tier: square meters, or a share of the footprint.
_MIN_TIER_M2: float = 12.0
_MIN_TIER_SHARE: float = 0.03
_MAX_TIERS: int = 8
_CELL_M: float = 1.0
_MAX_CELLS: int = 40000
# Footprints with fewer measured cells than this share are left alone.
_MIN_MEASURED_SHARE: float = 0.3
# Each tier is this much further inside the footprint than the one below, so
# walls never share a plane.
_INSET_M: float = 0.15


def build_tiers(
    footprint: np.ndarray, get_heights: t.Callable[[np.ndarray], np.ndarray]
) -> np.ndarray | None:
    """Build a building's mesh from measured heights.

    Args:
        footprint: (N, 2) ring in meters.
        get_heights: Heights above the ground at (M, 2) points, NaN where unmeasured.

    Returns:
        (T, 3, 3) triangles with z above the ground, or None when too little of
        the footprint was measured or nothing stands on it.
    """
    outline = shapely.make_valid(Polygon(footprint))
    angle = _get_long_side_angle(footprint)
    # Cells line up with the building's walls, so tier edges come out straight.
    turned = shapely.affinity.rotate(outline, -angle, origin=(0.0, 0.0), use_radians=True)
    west, south, east, north = turned.bounds
    cell = max(_CELL_M, math.sqrt((east - west) * (north - south) / _MAX_CELLS))
    xs = np.arange(west + cell / 2.0, east, cell)
    ys = np.arange(south + cell / 2.0, north, cell)
    grid_x, grid_y = np.meshgrid(xs, ys)
    inside = shapely.contains_xy(turned, grid_x, grid_y)
    if not inside.any():
        return None
    cos, sin = math.cos(angle), math.sin(angle)
    heights = np.full(grid_x.shape, np.nan)
    x, y = grid_x[inside], grid_y[inside]
    heights[inside] = get_heights(np.stack([x * cos - y * sin, x * sin + y * cos], axis=1))

    measured = np.isfinite(heights)
    roof = measured & (np.nan_to_num(heights) >= _MIN_ROOF_M)
    if measured.sum() < _MIN_MEASURED_SHARE * inside.sum() or roof.sum() < 0.5 * measured.sum():
        return None
    meshes = []
    for level, (mask, top) in enumerate(_find_levels(heights, roof, inside.sum(), cell)):
        limit = turned.buffer(-_INSET_M * level, join_style="mitre")
        shape = limit if level == 0 else _outline(mask, xs, ys, cell).intersection(limit)
        meshes += [extrude(part, top) for part in _get_polygons(shape)]
    if not meshes:
        return None
    mesh = np.concatenate(meshes)
    x, y = mesh[..., 0].copy(), mesh[..., 1].copy()
    mesh[..., 0], mesh[..., 1] = x * cos - y * sin, x * sin + y * cos
    return mesh


def _get_long_side_angle(footprint: np.ndarray) -> float:
    """Direction of the footprint's longest edge, in radians."""
    edges = np.roll(footprint, -1, axis=0) - footprint
    longest = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    return math.atan2(longest[1], longest[0])


def _find_levels(
    heights: np.ndarray, roof: np.ndarray, cells: int, cell: float
) -> list[tuple[np.ndarray, float]]:
    """The cells each tier fills and its roof height, lowest first."""
    smallest = max(_MIN_TIER_M2 / cell**2, _MIN_TIER_SHARE * cells)
    levels = []
    mask = roof
    while mask.sum() >= (smallest if levels else 1) and len(levels) < _MAX_TIERS:
        low = float(np.percentile(heights[mask], 10))
        above = mask & (np.nan_to_num(heights) > low + max(_MIN_STEP_M, _MIN_STEP_SHARE * low))
        own = mask & ~above
        levels.append((mask, float(np.median(heights[own]))))
        mask = above
    return levels


def _outline(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray, cell: float) -> t.Any:
    """The area of a cell mask, without slivers and pixel steps."""
    row, col = np.nonzero(mask)
    half = cell / 2.0
    squares = shapely.box(xs[col] - half, ys[row] - half, xs[col] + half, ys[row] + half)
    area = shapely.union_all(squares)
    for grow in (cell, -2.0 * cell, cell):  # close gaps, then drop slivers
        area = area.buffer(grow, join_style="mitre")
    return area.simplify(1.2 * cell)


def _get_polygons(shape: t.Any) -> list[Polygon]:
    """The polygons of a shape that are big enough to be a tier."""
    parts = shape.geoms if hasattr(shape, "geoms") else [shape]
    flat = [p for part in parts for p in (part.geoms if isinstance(part, MultiPolygon) else [part])]
    return [p for p in flat if isinstance(p, Polygon) and p.area >= _MIN_TIER_M2 / 2.0]


def extrude(polygon: Polygon, top: float) -> np.ndarray:
    """Walls from the ground up and a flat roof over a polygon (holes allowed).

    Args:
        polygon: Outline in meters.
        top: Roof height in meters.

    Returns:
        (T, 3, 3) triangles facing outward.
    """
    walls = []
    # Outer rings counterclockwise and holes clockwise: outside is on the right.
    oriented = orient(polygon)
    for ring in (oriented.exterior, *oriented.interiors):
        p = np.asarray(ring.coords)[:, :2]
        a, b = p[:-1], p[1:]
        low, high = np.zeros((len(a), 1)), np.full((len(a), 1), top)
        a0, b0, a1, b1 = np.c_[a, low], np.c_[b, low], np.c_[a, high], np.c_[b, high]
        walls += [np.stack([a0, b0, b1], axis=1), np.stack([a0, b1, a1], axis=1)]
    parts = shapely.get_parts(shapely.constrained_delaunay_triangles(polygon))
    flat = shapely.get_coordinates(shapely.get_exterior_ring(parts)).reshape(-1, 4, 2)[:, :3]
    roof = np.concatenate([flat, np.full((*flat.shape[:2], 1), top)], axis=2)
    u, v = roof[:, 1] - roof[:, 0], roof[:, 2] - roof[:, 0]
    down = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] < 0.0
    roof[down] = roof[down, ::-1]
    return np.concatenate([*walls, roof])
