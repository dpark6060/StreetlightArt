"""Zone data containers — residential, commercial, and dark zones."""

import typing as t
from dataclasses import dataclass, field

from shapely.geometry import LineString, Polygon

from .house import House


@dataclass
class ResidentialZone:
    """A residential zone boundary with its collection of houses.

    Data container only.  Houses are lit via extruded building geometry
    (building_pass), not by a dedicated light-placement engine.
    """

    boundary: Polygon
    houses: t.List[House] = field(default_factory=list)


@dataclass
class Property:
    """One business's piece of a commercial zone.

    Attributes:
        ground: Its open ground: no buildings, no roads.
        buildings: Its building footprints; empty for an unbuilt block.
        road_direction: Unit (x, y) from its largest building toward the
            nearest road, or None.
        aisles: Mapped parking aisles on its ground.
        driveways: Other mapped service ways on its ground.
    """

    ground: t.List[Polygon]
    buildings: t.List[Polygon] = field(default_factory=list)
    road_direction: t.Optional[t.Tuple[float, float]] = None
    aisles: t.List[LineString] = field(default_factory=list)
    driveways: t.List[LineString] = field(default_factory=list)


@dataclass
class CommercialZone:
    """A commercial zone boundary with building footprints and its open ground.

    The open ground comes two ways: ``parking_areas`` is all of it, and
    ``properties`` divides it between the zone's buildings.

    Data container only.  Lights (SignLight, ParkingLotLight, StorefrontLight)
    are created by commercial_placer in Stage 5 and stored in the Scene's
    flat light collection.
    """

    boundary: Polygon
    building_footprints: t.List[Polygon] = field(default_factory=list)
    parking_areas: t.List[Polygon] = field(default_factory=list)
    properties: t.List[Property] = field(default_factory=list)


@dataclass
class DarkZone:
    """A dark zone (park, forest, water) with a uniform base color.

    Data container only.  No light placement occurs within dark zones
    (parks may gain sparse path lights in a future stage, but that is
    not implemented here).
    """

    boundary: Polygon
    zone_type: str
    base_color: t.Tuple[int, int, int]
