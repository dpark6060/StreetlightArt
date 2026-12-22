"""Road type enumeration used for classification and rendering."""

from enum import Enum


class RoadType(Enum):
    """Categories of roads derived from OSM highway tags."""

    HIGHWAY = "highway"
    # motorway_link / trunk_link: on- and off-ramps. Lit and populated as
    # their own class so they can read as secondary to the mainline.
    HIGHWAY_RAMP = "highway_ramp"
    MAJOR_ROAD = "major_road"
    COLLECTOR = "collector"
    RESIDENTIAL = "residential"
    SERVICE = "service"
    MINOR = "minor"
