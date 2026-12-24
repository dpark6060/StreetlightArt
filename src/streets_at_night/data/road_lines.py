"""Road centerlines with a spatial index, for building lots and houses around them."""

import typing as t

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from ..models.road_segment import RoadSegment
from ..models.road_types import RoadType


class RoadLines:
    """Centerlines, half widths and types of many roads, indexed by place."""

    def __init__(self, segments: t.Sequence[RoadSegment]) -> None:
        """Index the segments that have at least two points.

        Args:
            segments (Sequence[RoadSegment]): Roads in ENU meters.
        """
        usable = [s for s in segments if len(s.geometry) >= 2]
        self.lines = np.array(
            [shapely.linestrings(s.geometry[:, :2]) for s in usable], dtype=object
        )
        self.half_widths = np.array([s.width / 2.0 for s in usable], dtype=float)
        self.types: t.List[RoadType] = [s.road_type for s in usable]
        self._tree = shapely.STRtree(self.lines)

    def get_near(self, geometry: BaseGeometry, distance: float) -> np.ndarray:
        """Indices, in order, of the roads within a distance of a geometry."""
        return np.sort(self._tree.query(geometry, predicate="dwithin", distance=distance))

    def get_corridor(self, geometry: BaseGeometry, margin: float) -> BaseGeometry:
        """The ground that roads near a geometry take up, plus a margin on each side.

        Args:
            geometry (BaseGeometry): Area of interest.
            margin (float): Meters kept free beyond each road edge.

        Returns:
            BaseGeometry: One geometry, empty when no road is near.
        """
        reach = float(self.half_widths.max(initial=0.0)) + margin
        near = self.get_near(geometry, reach)
        return shapely.union_all(shapely.buffer(self.lines[near], self.half_widths[near] + margin))

    def get_direction_to_nearest(
        self, footprint: Polygon
    ) -> t.Optional[t.Tuple[float, float]]:
        """Unit vector from a footprint's center to the closest road, or None without roads."""
        if not len(self.lines):
            return None
        center = footprint.centroid
        line = self.lines[self._tree.nearest(center)]
        closest = line.interpolate(line.project(center))
        offset = np.array([closest.x - center.x, closest.y - center.y])
        length = float(np.hypot(*offset))
        if length < 1e-6:
            return None
        return float(offset[0] / length), float(offset[1] / length)

    def are_clear(self, footprints: t.Sequence[Polygon], margin: float) -> np.ndarray:
        """Check which footprints stay a margin away from every road's edge.

        Args:
            footprints (Sequence[Polygon]): Footprints to check.
            margin (float): Meters to keep between footprint and road edge.

        Returns:
            np.ndarray: (len(footprints),) bool.
        """
        clear = np.ones(len(footprints), dtype=bool)
        if not len(footprints) or not len(self.lines):
            return clear
        area = shapely.box(*shapely.total_bounds(np.asarray(footprints, dtype=object)))
        near = self.get_near(area, float(self.half_widths.max()) + margin)
        if not len(near):
            return clear
        hits = shapely.STRtree(footprints).query(
            self.lines[near], predicate="dwithin", distance=self.half_widths[near] + margin
        )
        clear[hits[1]] = False
        return clear
