"""Shape a landmark from its OSM building parts.

Mappers build landmarks out of ``building:part`` outlines, each with a height, a
height it starts at, and sometimes a roof shape: the Space Needle is 17 of them.
"""

import typing as t

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from ..camera.coordinates import CoordinateTransformer
from .building_builder import parse_height_tag, parse_levels_tag
from .roof_tiers import extrude

# Height of a floor where a part only says how many it has (m).
_FLOOR_M: float = 3.5
# Heights of a dome's rings, as shares of its rise, below the tip.
_DOME_RINGS: tuple[float, ...] = (0.0, 0.35, 0.65, 0.87)
# Roof shapes that narrow to a point over the middle. Others are drawn flat.
_POINTED_ROOFS: frozenset[str] = frozenset({"pyramidal", "cone", "dome", "onion"})


def build_part_meshes(
    parts: gpd.GeoDataFrame, transformer: CoordinateTransformer
) -> tuple[list[Polygon], list[np.ndarray]]:
    """Turn building parts into solids.

    Args:
        parts: From osm_loader.load_building_parts.
        transformer: ENU <-> WGS84 converter of the scene.

    Returns:
        (outlines in ENU meters, one (T, 3, 3) mesh each with z above the
        ground). Parts without a height are left out.
    """
    outlines, meshes = [], []
    for row in parts.to_dict("records"):
        top = _get_height(row, "height", "building:levels")
        bottom = _get_height(row, "min_height", "building:min_level") or 0.0
        if row.get("building:part") == "no" or top is None or top <= bottom:
            continue
        rise = 0.0
        if row.get("roof:shape") in _POINTED_ROOFS:
            # Some are tagged with more roof than there is room for.
            rise = min(parse_height_tag(row.get("roof:height")) or 0.0, top - bottom)
        geometry = shapely.transform(
            row["geometry"], lambda p: transformer.wgs84_to_enu_batch(p[:, 1], p[:, 0])[:, :2])
        for polygon in shapely.get_parts(geometry):
            if not isinstance(polygon, Polygon) or not polygon.is_valid or polygon.area < 0.5:
                continue
            outlines.append(polygon)
            meshes.append(shape_part(polygon, bottom, top, rise, row.get("roof:shape") == "dome"))
    return outlines, meshes


def shape_part(
    polygon: Polygon, bottom: float, top: float, rise: float = 0.0, is_dome: bool = False
) -> np.ndarray:
    """One part as a solid: walls, a roof, and an underside where it hangs in the air.

    Args:
        polygon: Outline in meters.
        bottom: Height it starts at, in meters.
        top: Height it ends at, roof included.
        rise: Height of a roof that narrows to a point; 0 is flat.
        is_dome: Round that roof instead of drawing it straight.

    Returns:
        (T, 3, 3) triangles facing outward.
    """
    if polygon.interiors:
        rise = 0.0
    eaves = top - rise
    solid = extrude(polygon, 1.0)
    is_flat = np.ptp(solid[..., 2], axis=1) == 0.0
    walls, roof = solid[~is_flat], solid[is_flat]
    walls[..., 2] = bottom + walls[..., 2] * (eaves - bottom)
    pieces = [walls] if eaves > bottom else []
    if rise > 0.0:
        pieces.append(_build_point(polygon, eaves, rise, is_dome))
    else:
        roof[..., 2] = top
        pieces.append(roof)
    if bottom > 0.0:
        floor = solid[is_flat][:, ::-1].copy()
        floor[..., 2] = bottom
        pieces.append(floor)
    return np.concatenate(pieces)


def _build_point(polygon: Polygon, eaves: float, rise: float, is_dome: bool) -> np.ndarray:
    """A roof from an outline to a point above its middle."""
    ring = np.asarray(orient(polygon).exterior.coords)[:-1, :2]
    middle = np.asarray(polygon.centroid.coords[0])
    shares = _DOME_RINGS if is_dome else (0.0,)
    rings = [
        np.c_[
            middle + (ring - middle) * (np.sqrt(1.0 - share**2) if is_dome else 1.0),
            np.full(len(ring), eaves + share * rise),
        ] for share in shares
    ]
    triangles = []
    for low, high in zip(rings, rings[1:]):
        low_next, high_next = np.roll(low, -1, axis=0), np.roll(high, -1, axis=0)
        triangles += [
            np.stack([low, low_next, high_next], axis=1), np.stack([low, high_next, high], axis=1)]
    last = rings[-1]
    tip = np.broadcast_to([*middle, eaves + rise], last.shape)
    return np.concatenate([*triangles, np.stack([last, np.roll(last, -1, axis=0), tip], axis=1)])


def _get_height(row: dict[str, t.Any], height: str, levels: str) -> float | None:
    """A height in meters from its tag, or from the number of floors."""
    meters = parse_height_tag(row.get(height))
    if meters is not None:
        return meters
    floors = parse_levels_tag(row.get(levels))
    return None if floors is None else floors * _FLOOR_M
