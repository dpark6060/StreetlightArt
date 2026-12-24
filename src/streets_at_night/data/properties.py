"""Split commercial zones into properties.

OSM maps a commercial area as one polygon, often tens of hectares. Here roads
cut it into blocks, and each block is divided so that every spot belongs to
its nearest building. Small buildings close together count as one property, and
so do buildings that touch, such as the units of a strip mall.
"""

import typing as t

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from ..models.zones import Property
from .road_lines import RoadLines

# Ground kept free beside a road: sidewalk and verge.
_ROAD_MARGIN_M: float = 3.0
# Buildings under this footprint share a property with small ones this close.
_SMALL_BUILDING_M2: float = 1000.0
_MERGE_DISTANCE_M: float = 15.0
# Buildings of any size this close share a wall.
_TOUCHING_M: float = 0.5
# Distance between the outline points that nearest-building borders come from.
_OUTLINE_STEP_M: float = 8.0
# Scraps of ground smaller than this belong to nobody.
_MIN_GROUND_M2: float = 50.0


class ServiceRoads(t.NamedTuple):
    """Driveways and other service ways in ENU meters."""

    lines: t.List[LineString]
    is_aisle: np.ndarray  # (N,) bool: a parking aisle, not a driveway

    @classmethod
    def empty(cls) -> "ServiceRoads":
        """No service roads."""
        return cls([], np.zeros(0, dtype=bool))


class PropertyBuilder:
    """Splits zones into properties around one scene's roads and service roads."""

    def __init__(self, roads: RoadLines, services: ServiceRoads) -> None:
        """Index the service roads.

        Args:
            roads (RoadLines): The scene's roads.
            services (ServiceRoads): Driveways and parking aisles.
        """
        self._roads = roads
        self._services = np.array(services.lines, dtype=object)
        self._is_aisle = services.is_aisle
        self._tree = shapely.STRtree(self._services)

    def build(self, boundary: Polygon, footprints: t.List[Polygon]) -> t.List[Property]:
        """Split one commercial zone.

        Args:
            boundary (Polygon): Zone boundary in ENU meters.
            footprints (list[Polygon]): The zone's buildings.

        Returns:
            list[Property]: Properties with at least some open ground. Blocks
            without buildings are properties too.
        """
        area = shapely.make_valid(boundary)
        corridor = self._roads.get_corridor(area, _ROAD_MARGIN_M)
        blocks = _get_polygons(area.difference(corridor))
        if not blocks:
            return []
        buildings = [b for f in footprints for b in _get_polygons(shapely.make_valid(f))]
        by_block: t.List[t.List[Polygon]] = [[] for _ in blocks]
        if buildings:
            points = shapely.point_on_surface(np.array(buildings, dtype=object))
            for building, block in zip(buildings, shapely.STRtree(blocks).nearest(points)):
                by_block[block].append(building)
        return [
            built for block, inside in zip(blocks, by_block)
            for built in self._split_block(block, inside)
        ]

    def _split_block(self, block: Polygon, buildings: t.List[Polygon]) -> t.List[Property]:
        """Divide a block between its groups of buildings."""
        if not buildings:
            return self._make_property(block, [])
        open_ground = block.difference(shapely.union_all(buildings))
        groups = group_buildings(buildings)
        if len(groups) == 1:
            return self._make_property(open_ground, buildings)
        properties: t.List[Property] = []
        for territory, group in zip(_get_territories(block, groups), groups):
            properties.extend(self._make_property(open_ground.intersection(territory), group))
        return properties

    def _make_property(
        self, ground: BaseGeometry, buildings: t.List[Polygon]
    ) -> t.List[Property]:
        """A property in a list, or an empty list when it has no ground."""
        pieces = [p for p in _get_polygons(ground) if p.area >= _MIN_GROUND_M2]
        if not pieces:
            return []
        union = shapely.union_all(pieces)
        found = np.sort(self._tree.query(union, predicate="intersects"))
        clipped = shapely.intersection(self._services[found], union)
        lines = [_get_lines(g) for g in clipped]
        road_direction = None
        if buildings:
            largest = max(buildings, key=lambda b: b.area)
            road_direction = self._roads.get_direction_to_nearest(largest)
        return [Property(
            ground=pieces,
            buildings=buildings,
            road_direction=road_direction,
            aisles=[line for i, parts in zip(found, lines) if self._is_aisle[i] for line in parts],
            driveways=[
                line for i, parts in zip(found, lines) if not self._is_aisle[i] for line in parts],
        )]


def group_buildings(buildings: t.List[Polygon]) -> t.List[t.List[Polygon]]:
    """Group buildings that share a property: touching ones, and small ones close together.

    Args:
        buildings (list[Polygon]): Footprints in one block.

    Returns:
        list[list[Polygon]]: Groups, in order of their first building.
    """
    parent = list(range(len(buildings)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    shapes = np.array(buildings, dtype=object)
    small = shapely.area(shapes) < _SMALL_BUILDING_M2
    a, b = shapely.STRtree(shapes).query(shapes, predicate="dwithin", distance=_MERGE_DISTANCE_M)
    joined = (small[a] & small[b]) | shapely.dwithin(shapes[a], shapes[b], _TOUCHING_M)
    for i, j in zip(a[joined], b[joined]):
        first, second = sorted((find(i), find(j)))
        parent[second] = first
    groups: t.Dict[int, t.List[Polygon]] = {}
    for i, building in enumerate(buildings):
        groups.setdefault(find(i), []).append(building)
    return list(groups.values())


def _get_territories(
    block: Polygon, groups: t.List[t.List[Polygon]]
) -> t.List[BaseGeometry]:
    """The ground closer to each group's outlines than to any other group's."""
    points, owners = [], []
    for index, group in enumerate(groups):
        outlines = shapely.segmentize([b.exterior for b in group], _OUTLINE_STEP_M)
        coords = shapely.get_coordinates(outlines)
        points.append(coords)
        owners.append(np.full(len(coords), index))
    # Buildings that share a wall share points, and a point can have one cell only.
    unique, first = np.unique(np.round(np.concatenate(points), 2), axis=0, return_index=True)
    owner = np.concatenate(owners)[first]
    cells = shapely.get_parts(shapely.voronoi_polygons(
        shapely.multipoints(unique), extend_to=block, ordered=True))
    return [shapely.union_all(cells[owner == index]) for index in range(len(groups))]


def _get_polygons(geometry: BaseGeometry) -> t.List[Polygon]:
    """The polygons in any geometry."""
    parts = shapely.get_parts(shapely.get_parts(geometry))
    return [part for part in parts if part.geom_type == "Polygon" and not part.is_empty]


def _get_lines(geometry: BaseGeometry) -> t.List[LineString]:
    """The lines in any geometry."""
    parts = shapely.get_parts(shapely.get_parts(geometry))
    return [part for part in parts if part.geom_type == "LineString" and not part.is_empty]
