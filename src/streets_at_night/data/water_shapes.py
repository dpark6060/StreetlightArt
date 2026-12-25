"""Outlines of the sea, lakes and rivers from OSM features.

OSM has lakes and wide rivers as areas. The sea is only a coastline, drawn so that
water lies on its right.
"""

import geopandas as gpd
import numpy as np
import shapely

from ..camera.coordinates import CoordinateTransformer
from ..models.water import Water, WaterBody, WaterKind

# Mapped as water, but dry most of the year, or nothing that reflects a city.
_DULL_KINDS: frozenset[str] = frozenset({"basin", "wastewater"})

_RIVER_KINDS: frozenset[str] = frozenset({"river", "canal", "stream", "ditch", "drain", "lock"})

# Lakes are kept this far past the map's edge, where the view goes on (m).
_MARGIN_M: float = 10_000.0

# Smallest stretch of connected water worth reflecting in (m^2). Between a pond in a
# park and a city reservoir.
_MIN_AREA_M2: float = 250_000.0

# Pieces of water closer than this are one: OSM cuts a river into many (m).
_JOIN_M: float = 2.0

# Side of a coastline a point this far from it is on (degrees, about 0.1 m).
_NUDGE_DEG: float = 1e-6


def build_water(
    features: gpd.GeoDataFrame, bbox: tuple[float, float, float, float],
    transformer: CoordinateTransformer,
) -> Water:
    """Turn OSM water features into the scene's water.

    Args:
        features: From ``osm_loader.load_water``.
        bbox: (north, south, east, west) of the map, in WGS84 degrees.
        transformer: WGS84 to ENU converter.

    Returns:
        The larger bodies of water, in ENU meters. Ponds are left out.
    """
    north, south, east, west = bbox
    map_box = shapely.box(west, south, east, north)
    is_coast = (features["natural"] == "coastline").to_numpy(dtype=bool)
    coast = _get_lines(features.geometry[is_coast].to_numpy())
    corners = transformer.wgs84_to_enu_batch(
        np.array([south, south, north, north]), np.array([west, east, west, east]))
    limit = shapely.box(
        *(corners[:, :2].min(axis=0) - _MARGIN_M), *(corners[:, :2].max(axis=0) + _MARGIN_M))

    bodies = []
    for polygon in find_sea(coast, map_box):
        bodies += _build_bodies(_to_enu(polygon, transformer), WaterKind.SEA, limit)
    for row in features[~is_coast].itertuples():
        if row.intermittent != "yes" and row.water not in _DULL_KINDS:
            kind = WaterKind.RIVER if _is_river(row) else WaterKind.LAKE
            bodies += _build_bodies(_to_enu(row.geometry, transformer), kind, limit)
    return Water(tuple(_get_large(bodies)))


def find_sea(coast: np.ndarray, map_box: shapely.Polygon) -> list[shapely.Polygon]:
    """The parts of a map that lie on the water side of its coastline.

    The coastline cuts the map into pieces; the side of it that a piece touches
    says whether it is sea.

    Args:
        coast: Coastline geometries, water on their right.
        map_box: The map's outline, in the same coordinates.

    Returns:
        The pieces that are sea; none without a coastline.
    """
    lines = shapely.get_parts(shapely.intersection(coast, map_box))
    lines = lines[shapely.length(lines) > 0.0]
    if len(lines) == 0:
        return []
    cut = shapely.union_all([*lines, map_box.exterior])
    pieces = shapely.get_parts(shapely.polygonize(shapely.get_parts(cut)))
    middles, rights, lengths = _get_edges(lines)
    tree = shapely.STRtree(pieces)
    votes = np.zeros(len(pieces))
    for side in (1.0, -1.0):
        points = shapely.points(middles + side * _NUDGE_DEG * rights)
        edge, piece = tree.query(points, predicate="within")
        np.add.at(votes, piece, side * lengths[edge])
    return list(pieces[votes > 0.0])


def _get_lines(coast: np.ndarray) -> np.ndarray:
    """Coastline features as lines with water on their right.

    osmnx makes a closed coastline, an island, a polygon and may turn it around.
    """
    is_island = shapely.get_type_id(coast) == shapely.GeometryType.POLYGON
    islands = shapely.get_exterior_ring(shapely.orient_polygons(coast[is_island]))
    return np.concatenate([coast[~is_island], islands])


def _get_edges(lines: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Middle, unit vector to the right, and length of every edge of some lines."""
    points, line = shapely.get_coordinates(lines, return_index=True)
    along = np.diff(points, axis=0)
    lengths = np.linalg.norm(along, axis=1)
    keep = (np.diff(line) == 0) & (lengths > 0.0)
    along, lengths = along[keep], lengths[keep]
    rights = np.stack([along[:, 1], -along[:, 0]], axis=1) / lengths[:, None]
    return (points[:-1][keep] + points[1:][keep]) / 2.0, rights, lengths


def _is_river(row: object) -> bool:
    """Whether a feature is flowing water; old ones are tagged only as a riverbank."""
    return row.water in _RIVER_KINDS or row.natural != "water"


def _to_enu(geometry: shapely.Geometry, transformer: CoordinateTransformer) -> shapely.Geometry:
    """A WGS84 geometry in ENU meters."""
    return shapely.transform(
        geometry, lambda xy: transformer.wgs84_to_enu_batch(xy[:, 1], xy[:, 0])[:, :2])


def _build_bodies(
    outline: shapely.Geometry, kind: WaterKind, limit: shapely.Polygon
) -> list[WaterBody]:
    """The polygons of one feature inside a limit."""
    clipped = shapely.intersection(shapely.make_valid(outline), limit)
    return [
        WaterBody(part, _get_shore(part, limit), kind)
        for part in shapely.get_parts(clipped)
        if part.geom_type == "Polygon"
    ]


def _get_large(bodies: list[WaterBody]) -> list[WaterBody]:
    """The bodies that are part of a large enough stretch of connected water."""
    polygons = np.array([body.polygon for body in bodies], dtype=object)
    stretches = shapely.get_parts(shapely.union_all(shapely.buffer(polygons, _JOIN_M / 2.0)))
    large = stretches[shapely.area(stretches) >= _MIN_AREA_M2]
    _, kept = shapely.STRtree(polygons).query(large, predicate="intersects")
    return [bodies[index] for index in np.unique(kept)]


def _get_shore(polygon: shapely.Polygon, limit: shapely.Polygon) -> np.ndarray:
    """A polygon's corners, without those where the limit cut it."""
    points = shapely.get_coordinates(polygon)
    return points[shapely.distance(shapely.points(points), limit.exterior) > 1.0]
