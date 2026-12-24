"""House footprints lined up along the roads of a residential zone.

Used where OSM has the neighborhood's roads but not its houses. Each house
faces its road at the configured setback and turns with the road's curve.
"""

import typing as t

import numpy as np
import shapely
from shapely.geometry import Polygon

from ..config.schema import HouseConfig
from ..models.road_types import RoadType
from .road_lines import RoadLines

# Roads that houses face. Bigger ones have back fences along them.
_FRONTAGE_TYPES: t.FrozenSet[RoadType] = frozenset({
    RoadType.RESIDENTIAL, RoadType.COLLECTOR, RoadType.MINOR,
})
# Free ground between neighboring houses.
_HOUSE_GAP_M: float = 2.0


def build_roadside_houses(
    zone_boundary: Polygon, config: HouseConfig, roads: RoadLines
) -> t.List[Polygon]:
    """Line both sides of every local road near a zone with houses.

    Houses can overlap each other, other roads or the zone's edge; the caller
    filters those out.

    Args:
        zone_boundary (Polygon): Residential zone in ENU meters.
        config (HouseConfig): Lot size, coverage and setback.
        roads (RoadLines): The scene's roads.

    Returns:
        list[Polygon]: House footprints, empty when no local road is near.
    """
    reach = config.setback + config.lot_depth
    houses: t.List[Polygon] = []
    for index in roads.get_near(zone_boundary, reach):
        if roads.types[index] in _FRONTAGE_TYPES:
            houses.extend(_line_road(roads.lines[index], roads.half_widths[index], config))
    return houses


def _line_road(
    line: shapely.LineString, half_width: float, config: HouseConfig
) -> t.List[Polygon]:
    """Houses at even steps along both sides of one road, each turned to face it."""
    count = int(line.length // config.lot_width)
    if count == 0:
        return []
    stops = (np.arange(count) + 0.5) * line.length / count
    centers = shapely.get_coordinates(shapely.line_interpolate_point(line, stops))
    # The chord across the whole lot, so a kink inside it doesn't twist the house.
    half_lot = config.lot_width / 2.0
    ahead = shapely.get_coordinates(
        shapely.line_interpolate_point(line, np.minimum(stops + half_lot, line.length)))
    behind = shapely.get_coordinates(
        shapely.line_interpolate_point(line, np.maximum(stops - half_lot, 0.0)))
    along = ahead - behind
    length = np.hypot(along[:, 0], along[:, 1])
    usable = length > 1e-6  # a tight loop can close on itself
    centers, along = centers[usable], along[usable] / length[usable, None]
    outward = np.column_stack([-along[:, 1], along[:, 0]])

    half_front = config.lot_width * config.footprint_coverage / 2.0
    half_depth = config.lot_depth * config.footprint_coverage / 2.0
    offset = half_width + config.setback + half_depth
    houses: t.List[Polygon] = []
    for side in (1.0, -1.0):
        middle = centers + side * offset * outward
        front, depth = half_front * along, half_depth * outward
        rings = np.stack(
            [middle - front - depth, middle + front - depth,
             middle + front + depth, middle - front + depth], axis=1)
        houses.extend(shapely.polygons(rings))
    return houses


def drop_overlapping(houses: t.List[Polygon]) -> t.List[Polygon]:
    """Keep the first of any houses that touch or nearly touch each other.

    Args:
        houses (list[Polygon]): House footprints, most wanted first.

    Returns:
        list[Polygon]: Houses at least ``_HOUSE_GAP_M`` apart.
    """
    if not houses:
        return []
    first, second = shapely.STRtree(houses).query(
        houses, predicate="dwithin", distance=_HOUSE_GAP_M)
    later = second > first
    pairs = np.column_stack([first[later], second[later]])
    keep = np.ones(len(houses), dtype=bool)
    # By first index: every house is settled before it can push out another.
    for i, j in pairs[np.argsort(pairs[:, 0], kind="stable")]:
        if keep[i]:
            keep[j] = False
    return [house for house, kept in zip(houses, keep) if kept]
