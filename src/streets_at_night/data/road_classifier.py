"""Classify OSM road edges into RoadType categories."""

import geopandas as gpd

from ..models.road_types import RoadType


_HIGHWAY_TO_ROAD_TYPE: dict = {
    "motorway": RoadType.HIGHWAY,
    "motorway_link": RoadType.HIGHWAY_RAMP,
    "trunk": RoadType.HIGHWAY,
    "trunk_link": RoadType.HIGHWAY_RAMP,
    "primary": RoadType.MAJOR_ROAD,
    "primary_link": RoadType.MAJOR_ROAD,
    "secondary": RoadType.MAJOR_ROAD,
    "secondary_link": RoadType.MAJOR_ROAD,
    "tertiary": RoadType.COLLECTOR,
    "tertiary_link": RoadType.COLLECTOR,
    "residential": RoadType.RESIDENTIAL,
    "living_street": RoadType.RESIDENTIAL,
    "service": RoadType.SERVICE,
    "unclassified": RoadType.MINOR,
}

_IGNORED_HIGHWAY_TYPES: set = {
    "footway",
    "cycleway",
    "path",
    "pedestrian",
    "track",
    "steps",
    "bridleway",
}


def classify_roads(roads_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add a road_type column and drop irrelevant highway types.

    Rows with highway tags in the ignored set (footways, cycleways, etc.)
    are dropped. Rows with unrecognized tags that are not in the mapping
    are also dropped. The reverse-direction copy of every two-way edge is
    dropped (see _drop_reverse_duplicates), and ``oneway`` is normalized to
    a plain bool column.

    Args:
        roads_gdf (GeoDataFrame): Road edges with an OSM 'highway' column.

    Returns:
        GeoDataFrame: Filtered roads with an added 'road_type' column.
    """
    gdf = roads_gdf.copy()
    gdf = _normalize_oneway_column(gdf)
    gdf = _drop_reverse_duplicates(gdf)
    gdf = _normalize_highway_column(gdf)
    gdf = _drop_ignored_types(gdf)
    gdf = _apply_road_type_mapping(gdf)
    gdf = _drop_unrecognized_types(gdf)
    return gdf


def _normalize_oneway_column(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Coerce ``oneway`` to bool; missing or unknown values mean two-way.

    Args:
        gdf (GeoDataFrame): Roads, possibly without a 'oneway' column.

    Returns:
        GeoDataFrame: Roads with a bool 'oneway' column.
    """
    gdf = gdf.copy()
    if "oneway" not in gdf.columns:
        gdf["oneway"] = False
        return gdf
    gdf["oneway"] = gdf["oneway"].apply(lambda v: v is True or v in ("True", "true", "yes", 1))
    return gdf


def _drop_reverse_duplicates(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Keep one copy of each two-way edge.

    osmnx road graphs are directed: a two-way street appears twice, as
    (u, v, key) and (v, u, key) with reversed geometry, and both would get
    lit and populated. One-way edges are single and already point in the
    travel direction, so they are kept as-is. Frames without u/v/key
    columns (hand-built test data) are returned unchanged.

    Args:
        gdf (GeoDataFrame): Roads with a bool 'oneway' column.

    Returns:
        GeoDataFrame: Roads with reverse two-way copies removed.
    """
    if not {"u", "v", "key"} <= set(gdf.columns):
        return gdf
    twoway = gdf[~gdf["oneway"]]
    undirected = twoway.assign(
        _lo=twoway[["u", "v"]].min(axis=1), _hi=twoway[["u", "v"]].max(axis=1)
    )
    duplicate_index = undirected.index[undirected.duplicated(subset=["_lo", "_hi", "key"])]
    return gdf.drop(index=duplicate_index).copy()


def _normalize_highway_column(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Coerce the highway column to a simple string, handling list values.

    OSM edges can have multiple highway tags stored as a list. This takes
    the first value in that case.

    Args:
        gdf (GeoDataFrame): Roads GeoDataFrame.

    Returns:
        GeoDataFrame: GeoDataFrame with highway column as plain strings.
    """
    gdf = gdf.copy()
    gdf["highway"] = gdf["highway"].apply(
        lambda v: v[0] if isinstance(v, list) else v
    )
    return gdf


def _drop_ignored_types(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Remove rows whose highway tag is in the ignore list.

    Args:
        gdf (GeoDataFrame): Roads with a string 'highway' column.

    Returns:
        GeoDataFrame: Roads with ignored types removed.
    """
    mask = ~gdf["highway"].isin(_IGNORED_HIGHWAY_TYPES)
    return gdf[mask].copy()


def _apply_road_type_mapping(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Map OSM highway tag strings to RoadType enum values.

    Args:
        gdf (GeoDataFrame): Roads with a string 'highway' column.

    Returns:
        GeoDataFrame: Roads with a new 'road_type' column (may contain None).
    """
    gdf = gdf.copy()
    gdf["road_type"] = gdf["highway"].map(_HIGHWAY_TO_ROAD_TYPE)
    return gdf


def _drop_unrecognized_types(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Drop rows that could not be mapped to a known RoadType.

    Args:
        gdf (GeoDataFrame): Roads with 'road_type' column (may contain NaN).

    Returns:
        GeoDataFrame: Roads with all unrecognized types removed.
    """
    return gdf[gdf["road_type"].notna()].copy()
