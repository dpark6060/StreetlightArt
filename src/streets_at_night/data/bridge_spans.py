"""Find which stretches of each road are bridges.

osmnx merges the OSM ways between two intersections into one edge and keeps one
``bridge`` value for all of it, so a 2 km edge with one 40 m bridge reads as all
bridge. Bridges are therefore loaded as unmerged pieces (one per pair of
neighboring OSM nodes, see ``osm_loader.load_bridges``) and matched here to each
road's own point pairs. Both come from the same OSM nodes, so coordinates match
exactly.
"""

import typing as t

import geopandas as gpd
import numpy as np
import shapely

from ..models.road_segment import BridgeSpan

# ``bridge`` values that don't lift the road: a low water crossing is a ford.
_NOT_RAISED: t.FrozenSet[str] = frozenset({"no", "low_water_crossing"})

# Layer of a bridge whose way has no usable ``layer`` tag (the OSM convention).
_DEFAULT_LAYER: int = 1

_Point = t.Tuple[float, float]


def add_bridge_spans(roads: gpd.GeoDataFrame, bridges: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add a ``bridge_spans`` column: the stretches of each road that are bridges.

    Args:
        roads (GeoDataFrame): Road edges with LineString geometry.
        bridges (GeoDataFrame): Two-point bridge pieces with ``bridge`` and
            ``layer`` columns, from the same OSM data as the roads.

    Returns:
        GeoDataFrame: A copy of roads with a tuple of BridgeSpan per row.
    """
    layers = _get_piece_layers(bridges)
    out = roads.copy()
    points, row = shapely.get_coordinates(roads.geometry.values, return_index=True)
    starts = np.searchsorted(row, np.arange(len(roads) + 1))
    # Only roads touching some bridge point can hold a bridge piece.
    bridge_x = np.array([x for piece in layers for x, _ in piece])
    candidates = np.unique(row[np.isin(points[:, 0], bridge_x)])
    spans: t.List[t.Tuple[BridgeSpan, ...]] = [()] * len(roads)
    for i in candidates:
        road_points = [tuple(p) for p in points[starts[i]:starts[i + 1]].tolist()]
        spans[i] = _get_spans(road_points, layers)
    # Filled by hand: assigning a list of tuples would be read as a 2D table.
    column = np.empty(len(roads), dtype=object)
    column[:] = spans
    out["bridge_spans"] = column
    return out


def parse_layer(value: t.Any) -> int:
    """A bridge's layer from its OSM ``layer`` tag.

    Args:
        value: The tag as read: a string, or None/NaN when the way has none.

    Returns:
        int: The layer; 1 when the tag is missing or not a whole number.
    """
    try:
        return int(value)
    except (TypeError, ValueError):  # free text tag: anything can be in it
        return _DEFAULT_LAYER


def _get_piece_layers(bridges: gpd.GeoDataFrame) -> t.Dict[t.FrozenSet[_Point], int]:
    """Layer of each raised bridge piece, keyed by its two points in either order."""
    raised = bridges[~bridges["bridge"].isin(_NOT_RAISED)]
    ends = shapely.get_coordinates(raised.geometry.values).reshape(-1, 2, 2).tolist()
    return {
        frozenset((tuple(a), tuple(b))): parse_layer(layer)
        for (a, b), layer in zip(ends, raised["layer"])
    }


def _get_spans(
    points: t.List[_Point], layers: t.Dict[t.FrozenSet[_Point], int]
) -> t.Tuple[BridgeSpan, ...]:
    """Bridge stretches of one road; neighboring pieces on one layer are one span."""
    spans: t.List[BridgeSpan] = []
    for k in range(len(points) - 1):
        layer = layers.get(frozenset((points[k], points[k + 1])))
        if layer is None:
            continue
        if spans and spans[-1].end == k and spans[-1].layer == layer:
            spans[-1] = BridgeSpan(spans[-1].start, k + 1, layer)
        else:
            spans.append(BridgeSpan(k, k + 1, layer))
    return tuple(spans)
