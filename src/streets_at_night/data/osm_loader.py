"""Download and cache OSM road, bridge, driveway, land use, and building data via osmnx."""

import contextlib
import hashlib
import logging
import tempfile
import typing as t
from pathlib import Path

import geopandas as gpd
import osmnx as ox
import requests
from osmnx._errors import InsufficientResponseError, ResponseStatusCodeError

log = logging.getLogger(__name__)

# Bump whenever keep-cols or on-disk normalization change, so stale caches
# written by an older version of this module are bypassed automatically.
# v3: added "height" and "building:levels" to _BUILDINGS_KEEP_COLS so cached
# buildings .gpkg files written before this change (which have neither
# column) are transparently bypassed and re-downloaded with height data.
# v4: added "ref" to _ROADS_KEEP_COLS (route numbers group a road's segments).
_CACHE_SCHEMA_VERSION: int = 4

_ROADS_PARAMS: dict = {"network_type": "drive"}

_LAND_USE_PARAMS: dict = {
    "tags": {
        "landuse": True,
        "leisure": ["park", "garden", "nature_reserve"],
        "natural": ["water", "wood", "grassland"],
        "waterway": ["riverbank"],
    }
}

_BUILDINGS_PARAMS: dict = {"tags": {"building": True}}

_BUILDING_PARTS_PARAMS: dict = {"tags": {"building:part": True}}

_SERVICE_ROADS_PARAMS: dict = {"tags": {"highway": "service"}}

_WATER_PARAMS: dict = {
    "tags": {"natural": ["water", "coastline"], "waterway": ["riverbank"]}
}


def load_roads(bbox: t.Tuple[float, float, float, float], cache_dir: Path) -> gpd.GeoDataFrame:
    """Download or load cached road network edges for the given bounding box.

    Args:
        bbox (tuple): (north, south, east, west) bounding box in WGS84 degrees.
        cache_dir (Path): Region cache directory; osm/ and osmnx/ subdirs are
            created automatically.

    Returns:
        GeoDataFrame: Road network edges with OSM tags.
    """
    _configure_osmnx_cache(cache_dir)
    cache_path = _cache_path(cache_dir, "roads", bbox, _ROADS_PARAMS)
    if cache_path.exists():
        return gpd.read_file(cache_path)
    gdf = _download_roads(bbox)
    _save_to_gpkg(gdf, cache_path, keep_cols=_ROADS_KEEP_COLS)
    return gpd.read_file(cache_path)


def load_bridges(
    bbox: t.Tuple[float, float, float, float], cache_dir: Path
) -> t.Optional[gpd.GeoDataFrame]:
    """Load the road network's bridge pieces: one two-point line per OSM node pair.

    They have their own cache file, so roads files written before bridges were
    needed keep working unchanged. osmnx rebuilds the network from its saved
    response when it has one, and downloads only when it doesn't.

    Args:
        bbox (tuple): (north, south, east, west) bounding box in WGS84 degrees.
        cache_dir (Path): Region cache directory; osm/ and osmnx/ subdirs are
            created automatically.

    Returns:
        GeoDataFrame | None: Pieces with ``bridge`` and ``layer`` tags, or None
        when they aren't cached and the download fails.
    """
    _configure_osmnx_cache(cache_dir)
    cache_path = _cache_path(cache_dir, "bridges", bbox, _ROADS_PARAMS)
    if not cache_path.exists():
        try:
            gdf = _download_bridges(bbox)
        except (
            requests.RequestException, ResponseStatusCodeError, InsufficientResponseError
        ) as error:  # the roads still draw, on the ground
            log.warning("Bridge download failed: %s", error)
            return None
        _save_to_gpkg(gdf, cache_path, keep_cols=_BRIDGES_KEEP_COLS)
    return gpd.read_file(cache_path)


def load_service_roads(
    bbox: t.Tuple[float, float, float, float], cache_dir: Path
) -> t.Optional[gpd.GeoDataFrame]:
    """Load driveways, parking aisles and other service ways.

    The road network has none of these. They only say where commercial lots and
    driveways are, so nothing draws them.

    Args:
        bbox (tuple): (north, south, east, west) bounding box in WGS84 degrees.
        cache_dir (Path): Region cache directory; osm/ and osmnx/ subdirs are
            created automatically.

    Returns:
        GeoDataFrame | None: Lines with a ``service`` tag (``driveway``,
        ``parking_aisle``, ... or empty), or None when they aren't cached and
        the download fails.
    """
    _configure_osmnx_cache(cache_dir)
    cache_path = _cache_path(cache_dir, "service_roads", bbox, _SERVICE_ROADS_PARAMS)
    if not cache_path.exists():
        try:
            gdf = _download_service_roads(bbox)
        except InsufficientResponseError:  # nothing mapped here, which is an answer
            gdf = gpd.GeoDataFrame({"service": []}, geometry=[], crs="EPSG:4326")
        except (requests.RequestException, ResponseStatusCodeError) as error:
            log.warning("Driveway download failed: %s", error)
            return None
        _save_to_gpkg(gdf, cache_path, keep_cols=_SERVICE_ROADS_KEEP_COLS)
    return gpd.read_file(cache_path)


def load_land_use(bbox: t.Tuple[float, float, float, float], cache_dir: Path) -> gpd.GeoDataFrame:
    """Download or load cached land use polygons for the given bounding box.

    Args:
        bbox (tuple): (north, south, east, west) bounding box in WGS84 degrees.
        cache_dir (Path): Region cache directory; osm/ and osmnx/ subdirs are
            created automatically.

    Returns:
        GeoDataFrame: Land use polygons with OSM tags.
    """
    _configure_osmnx_cache(cache_dir)
    cache_path = _cache_path(cache_dir, "land_use", bbox, _LAND_USE_PARAMS)
    if cache_path.exists():
        return gpd.read_file(cache_path)
    gdf = _download_land_use(bbox)
    _save_to_gpkg(gdf, cache_path)
    return gpd.read_file(cache_path)


def load_buildings(bbox: t.Tuple[float, float, float, float], cache_dir: Path) -> gpd.GeoDataFrame:
    """Download or load cached building footprints for the given bounding box.

    Args:
        bbox (tuple): (north, south, east, west) bounding box in WGS84 degrees.
        cache_dir (Path): Region cache directory; osm/ and osmnx/ subdirs are
            created automatically.

    Returns:
        GeoDataFrame: Building footprint polygons with OSM tags.
    """
    _configure_osmnx_cache(cache_dir)
    cache_path = _cache_path(cache_dir, "buildings", bbox, _BUILDINGS_PARAMS)
    if cache_path.exists():
        return gpd.read_file(cache_path)
    gdf = _download_buildings(bbox)
    _save_to_gpkg(gdf, cache_path, keep_cols=_BUILDINGS_KEEP_COLS)
    return gpd.read_file(cache_path)


def load_building_parts(
    bbox: t.Tuple[float, float, float, float], cache_dir: Path
) -> t.Optional[gpd.GeoDataFrame]:
    """Load the pieces that landmarks are mapped in (see placement.building_parts).

    Args:
        bbox (tuple): (north, south, east, west) bounding box in WGS84 degrees.
        cache_dir (Path): Region cache directory; osm/ and osmnx/ subdirs are
            created automatically.

    Returns:
        GeoDataFrame | None: Outlines with their height and roof tags, or None
        when they aren't cached and the download fails.
    """
    _configure_osmnx_cache(cache_dir)
    cache_path = _cache_path(cache_dir, "building_parts", bbox, _BUILDING_PARTS_PARAMS)
    if not cache_path.exists():
        try:
            gdf = _download_building_parts(bbox)
        except InsufficientResponseError:  # nothing mapped here, which is an answer
            gdf = gpd.GeoDataFrame({"building:part": []}, geometry=[], crs="EPSG:4326")
        except (requests.RequestException, ResponseStatusCodeError) as error:
            log.warning("Building part download failed: %s", error)
            return None
        _save_to_gpkg(gdf, cache_path, keep_cols=_BUILDING_PARTS_KEEP_COLS)
    return gpd.read_file(cache_path)


def load_water(
    bbox: t.Tuple[float, float, float, float], cache_dir: Path
) -> t.Optional[gpd.GeoDataFrame]:
    """Load lakes, rivers and the coastline (see data.water_shapes).

    The land use file has no coastline, so no sea, and doesn't say which basins are
    dry most of the year.

    Args:
        bbox (tuple): (north, south, east, west) bounding box in WGS84 degrees.
        cache_dir (Path): Region cache directory; osm/ and osmnx/ subdirs are
            created automatically.

    Returns:
        GeoDataFrame | None: Water areas and coastline lines with ``natural``, ``water``
        and ``intermittent`` tags, or None when they aren't cached and the download
        fails.
    """
    _configure_osmnx_cache(cache_dir)
    cache_path = _cache_path(cache_dir, "water", bbox, _WATER_PARAMS)
    if not cache_path.exists():
        try:
            gdf = _download_water(bbox)
        except InsufficientResponseError:  # nothing mapped here, which is an answer
            gdf = gpd.GeoDataFrame({"natural": []}, geometry=[], crs="EPSG:4326")
        except (requests.RequestException, ResponseStatusCodeError) as error:
            log.warning("Water download failed: %s", error)
            return None
        _save_to_gpkg(gdf, cache_path, keep_cols=_WATER_KEEP_COLS)
    return gpd.read_file(cache_path)


def _download_roads(bbox: t.Tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    """Download road network from OSM and convert to a GeoDataFrame of edges.

    osmnx 2.x expects bbox as (left, bottom, right, top) = (west, south, east, north).

    Args:
        bbox (tuple): (north, south, east, west) — our internal convention.

    Returns:
        GeoDataFrame: Road edges.
    """
    north, south, east, west = bbox
    graph = ox.graph_from_bbox(
        bbox=(west, south, east, north),
        network_type=_ROADS_PARAMS["network_type"],
    )
    _, edges = ox.graph_to_gdfs(graph)
    return edges


def _download_bridges(bbox: t.Tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    """Get the unmerged edges of the road network that are tagged as bridges.

    The same query as _download_roads, so osmnx answers both from one response.

    Args:
        bbox (tuple): (north, south, east, west) — our internal convention.

    Returns:
        GeoDataFrame: Bridge edges with ``bridge`` and ``layer`` columns.
    """
    north, south, east, west = bbox
    with _quick_settings():
        graph = ox.graph_from_bbox(
            bbox=(west, south, east, north),
            network_type=_ROADS_PARAMS["network_type"],
            simplify=False,
        )
    edges = ox.graph_to_gdfs(graph, nodes=False)
    # A tag no way in the area has gets no column at all.
    edges = edges.reindex(columns=edges.columns.union(["bridge", "layer"]))
    return edges[edges["bridge"].notna()]


@contextlib.contextmanager
def _quick_settings() -> t.Iterator[None]:
    """osmnx settings for the bridge and driveway queries, put back afterwards.

    Keeps the ``layer`` tag, which osmnx drops by default, and skips asking the
    server how long to wait: offline, that question alone costs 60 s.
    """
    tags, rate_limit = ox.settings.useful_tags_way, ox.settings.overpass_rate_limit
    ox.settings.useful_tags_way = [*tags, "layer"]
    ox.settings.overpass_rate_limit = False
    try:
        yield
    finally:
        ox.settings.useful_tags_way = tags
        ox.settings.overpass_rate_limit = rate_limit


def _download_service_roads(bbox: t.Tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    """Download service ways from OSM, lines only (a few are mapped as areas).

    Args:
        bbox (tuple): (north, south, east, west) — our internal convention.

    Returns:
        GeoDataFrame: Service ways with a ``service`` column.
    """
    north, south, east, west = bbox
    with _quick_settings():
        features = ox.features_from_bbox(
            bbox=(west, south, east, north), tags=_SERVICE_ROADS_PARAMS["tags"]
        )
    features = features.reindex(columns=features.columns.union(["service"]))
    return features[features.geom_type == "LineString"]


def _download_building_parts(bbox: t.Tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    """Download building parts from OSM, areas only.

    Args:
        bbox (tuple): (north, south, east, west) — our internal convention.

    Returns:
        GeoDataFrame: Building part polygons.
    """
    north, south, east, west = bbox
    with _quick_settings():
        features = ox.features_from_bbox(
            bbox=(west, south, east, north), tags=_BUILDING_PARTS_PARAMS["tags"]
        )
    return features[features.geom_type.isin(["Polygon", "MultiPolygon"])]


def _download_water(bbox: t.Tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    """Download water areas and coastline from OSM.

    Args:
        bbox (tuple): (north, south, east, west) — our internal convention.

    Returns:
        GeoDataFrame: Areas and lines, with every column of _WATER_KEEP_COLS.
    """
    north, south, east, west = bbox
    with _quick_settings():
        features = ox.features_from_bbox(
            bbox=(west, south, east, north), tags=_WATER_PARAMS["tags"]
        )
    # A tag nothing in the area has gets no column at all.
    features = features.reindex(columns=features.columns.union(_WATER_KEEP_COLS))
    return features[features.geom_type != "Point"]


def _download_land_use(bbox: t.Tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    """Download land use features from OSM.

    osmnx 2.x expects bbox as (left, bottom, right, top) = (west, south, east, north).

    Args:
        bbox (tuple): (north, south, east, west) — our internal convention.

    Returns:
        GeoDataFrame: Land use polygons.
    """
    north, south, east, west = bbox
    return ox.features_from_bbox(
        bbox=(west, south, east, north), tags=_LAND_USE_PARAMS["tags"]
    )


def _download_buildings(bbox: t.Tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    """Download building footprints from OSM.

    osmnx 2.x expects bbox as (left, bottom, right, top) = (west, south, east, north).

    Args:
        bbox (tuple): (north, south, east, west) — our internal convention.

    Returns:
        GeoDataFrame: Building footprint polygons.
    """
    north, south, east, west = bbox
    return ox.features_from_bbox(
        bbox=(west, south, east, north), tags=_BUILDINGS_PARAMS["tags"]
    )


_FEATURES_KEEP_COLS: t.List[str] = [
    "geometry",
    "landuse",
    "leisure",
    "natural",
    "waterway",
    "name",
]

_BUILDINGS_KEEP_COLS: t.List[str] = [
    "geometry",
    "building",
    "name",
    "height",
    "building:levels",
]

_BUILDING_PARTS_KEEP_COLS: t.List[str] = [
    "geometry",
    "building:part",
    "height",
    "min_height",
    "building:levels",
    "building:min_level",
    "roof:shape",
    "roof:height",
]

_SERVICE_ROADS_KEEP_COLS: t.List[str] = ["geometry", "service"]

_WATER_KEEP_COLS: t.List[str] = ["geometry", "natural", "water", "intermittent"]

_BRIDGES_KEEP_COLS: t.List[str] =["geometry", "bridge", "layer"]

_ROADS_KEEP_COLS: t.List[str] = [
    "geometry",
    "highway",
    "name",
    "ref",
    "osmid",
    "oneway",
    "length",
    "maxspeed",
]


def _save_to_gpkg(
    gdf: gpd.GeoDataFrame, path: Path, keep_cols: t.Optional[t.List[str]] = None
) -> None:
    """Save a GeoDataFrame to a GeoPackage, retaining only the needed columns.

    OSM features GeoDataFrames contain hundreds of columns, many with names
    that are invalid in GeoPackage format (colons, case collisions). We only
    keep the columns needed downstream. List-valued cells (OSM merged-way
    tags such as `highway=['residential', 'unclassified']`) are scalarized
    to their first element before writing, since the GPKG round-trip would
    otherwise stringify them (e.g. to `"['residential', 'unclassified']"`),
    which fails downstream tag matching and silently drops the row.

    Args:
        gdf (GeoDataFrame): Data to save.
        path (Path): Destination .gpkg file path.
        keep_cols (list[str] | None): Columns to retain. Columns not present
            in the GeoDataFrame are silently skipped.
    """
    if keep_cols is None:
        keep_cols = _FEATURES_KEEP_COLS
    present = [c for c in keep_cols if c in gdf.columns]
    to_save = _scalarize_list_cells(gdf[present].copy(), present)
    # Swapped in when complete, so a crash mid-write can't leave a partial file.
    # A folder rather than a .tmp name: GDAL warns unless the name ends in .gpkg.
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        to_save.to_file(tmp, driver="GPKG")
        tmp.replace(path)


def _scalarize_list_cells(gdf: gpd.GeoDataFrame, cols: t.List[str]) -> gpd.GeoDataFrame:
    """Replace list-valued cells with their first element (OSM merged-way convention).

    Mirrors `zone_builder._safe_tag`'s handling of list-valued OSM tags: an
    empty list falls through to None, the same value a missing/None cell
    would already produce, rather than raising an IndexError.

    Args:
        gdf (GeoDataFrame): Data whose columns may contain list-valued cells.
        cols (list[str]): Column names to scalarize. Callers pass only
            columns already known to be present in `gdf`.

    Returns:
        GeoDataFrame: Same frame with list cells replaced by their first element.
    """
    for col in cols:
        gdf[col] = gdf[col].map(lambda v: (v[0] if v else None) if isinstance(v, list) else v)
    return gdf


def _configure_osmnx_cache(cache_dir: Path) -> None:
    """Point osmnx's HTTP response cache at cache_dir/osmnx/.

    Args:
        cache_dir (Path): Region cache directory.
    """
    osmnx_dir = cache_dir / "osmnx"
    osmnx_dir.mkdir(parents=True, exist_ok=True)
    ox.settings.cache_folder = str(osmnx_dir)
    ox.settings.use_cache = True


def _cache_path(
    cache_dir: Path,
    prefix: str,
    bbox: t.Tuple[float, float, float, float],
    params: dict,
) -> Path:
    """Build the .gpkg cache file path under cache_dir/osm/.

    The key incorporates the schema version, the rounded bbox, and the
    per-loader download params (e.g. network_type, tags), so changing any
    of those — or bumping `_CACHE_SCHEMA_VERSION` after a keep-cols or
    normalization change — invalidates old caches instead of silently
    serving stale data.

    Args:
        cache_dir (Path): Region cache directory.
        prefix (str): File name prefix (e.g. "roads", "land_use").
        bbox (tuple): Bounding box used as part of the cache key.
        params (dict): Per-loader download parameters used as part of the
            cache key (e.g. network_type, tags).

    Returns:
        Path: Full path to the .gpkg cache file.
    """
    osm_dir = cache_dir / "osm"
    osm_dir.mkdir(parents=True, exist_ok=True)
    rounded_bbox = tuple(round(v, 6) for v in bbox)
    key_src = repr((_CACHE_SCHEMA_VERSION, rounded_bbox, sorted(params.items())))
    key = hashlib.md5(key_src.encode()).hexdigest()[:8]
    return osm_dir / f"{prefix}_{key}.gpkg"
