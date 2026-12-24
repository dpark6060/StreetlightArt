"""Measured building heights from USGS airborne lidar, for places without 3D models.

Source: the USGS 3DEP point clouds on AWS Open Data (public domain, no API key),
stored as Entwine Point Tiles: an octree of LAZ files in Web Mercator, coarse
points in the top nodes and finer ones below. Each web map tile at zoom 16
(about 450 m across at 43 degrees north) becomes one raster of the highest
surface and one of the ground, kept under ``<cache_dir>/skyline/lidar/``.
"""

import io
import json
import re
import typing as t
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import laspy
import numpy as np
import shapely

from .elevation_loader import get_world_pixels
from .scene_layers import download, request_bytes

INDEX_URL: str = (
    "https://raw.githubusercontent.com/hobu/usgs-lidar/master/boundaries/resources.geojson"
)
TILE_ZOOM: int = 16
# Raster pixels are web map pixels at this zoom: about 0.9 m at 43 degrees north.
_PIXEL_ZOOM: int = 17
_TILE_PX: int = 512
# Rasters reach past their tile, for buildings that cross its edge.
MARGIN_PX: int = 96
# Stop going down the octree once one node's points are this close together (m).
# With the points of the nodes above it that comes to more than one per square meter.
_POINT_SPACING_M: float = 3.0
_DOWNLOADS: int = 6
# Tiles share the coarse nodes, so the last files downloaded stay in memory.
_KEPT_FILES: int = 48

_EARTH_HALF_M: float = 20037508.342789244
_WORLD_PX: int = 256 * 2**_PIXEL_ZOOM

_GROUND: int = 2
_NOISE: tuple[int, ...] = (7, 18)
_GROUND_BLOCK_PX: int = 16


@dataclass(frozen=True)
class LidarTile:
    """Heights over one web map tile and its margin.

    Attributes:
        origin: (x, y) world pixel of the north-west corner.
        height: (H, W) float32 meters above the ground, NaN where nothing was measured.
    """

    origin: tuple[int, int]
    height: np.ndarray

    def sample(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        """Heights above the ground at points; NaN outside the raster."""
        px, py = get_world_pixels(lats, lons, _PIXEL_ZOOM)
        col = np.floor(px).astype(np.int64) - self.origin[0]
        row = np.floor(py).astype(np.int64) - self.origin[1]
        rows, cols = self.height.shape
        inside = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
        out = np.full(np.shape(px), np.nan, dtype=np.float32)
        out[inside] = self.height[row[inside], col[inside]]
        return out


def get_tiles(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """The (N, 2) zoom 16 web map tile (x, y) of each point."""
    px, py = get_world_pixels(lats, lons, TILE_ZOOM)
    return np.stack([px // 256, py // 256], axis=-1).astype(np.int64)


def load_lidar_tile(tile: tuple[int, int], cache_dir: Path) -> LidarTile | None:
    """One tile's heights, from cache or the point cloud.

    Args:
        tile: (x, y) web map tile at zoom 16.
        cache_dir: Region cache directory.

    Returns:
        The tile, or None where no survey covers it.

    Raises:
        OSError: The points could not be downloaded.
    """
    folder = cache_dir / "skyline" / "lidar"
    path = folder / f"{tile[0]}_{tile[1]}.npy"
    origin = (tile[0] * _TILE_PX - MARGIN_PX, tile[1] * _TILE_PX - MARGIN_PX)
    if path.exists():
        height = np.load(path)
        return LidarTile(origin, height) if height.size else None
    url = _find_survey(tile, folder)
    height = np.zeros((0, 0), dtype=np.float32)
    if url is not None:
        size = _TILE_PX + 2 * MARGIN_PX
        height = build_heights(_read_points(url, origin, size, folder), size)
    # Renamed into place, so a program stopped half way leaves no broken file.
    partial = path.with_suffix(".part.npy")
    np.save(partial, height)
    partial.replace(path)
    return LidarTile(origin, height) if height.size else None


@lru_cache(maxsize=_KEPT_FILES)
def _get_shared(url: str) -> bytes:
    """A survey file's bytes, from memory when it was among the last ones used."""
    return request_bytes(url)


def _find_survey(tile: tuple[int, int], folder: Path) -> str | None:
    """Address of the newest survey that covers a whole tile, or None."""
    n = 2**TILE_ZOOM
    west, east = (x / n * 360.0 - 180.0 for x in (tile[0], tile[0] + 1))
    north, south = (
        float(np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * y / n)))))
        for y in (tile[1], tile[1] + 1)
    )
    names, urls, outlines = _load_index(folder)
    covering = np.nonzero(shapely.covers(outlines, shapely.box(west, south, east, north)))[0]
    if len(covering) == 0:
        return None
    return urls[max(covering, key=lambda i: get_survey_year(names[i]))]


@lru_cache(maxsize=2)
def _load_index(folder: Path) -> tuple[list[str], list[str], np.ndarray]:
    """Every survey's name, address and outline."""
    features = json.loads(download(INDEX_URL, folder / "surveys.geojson"))["features"]
    outlines = shapely.from_geojson([json.dumps(f["geometry"]) for f in features])
    return (
        [f["properties"]["name"] for f in features],
        [f["properties"]["url"].removesuffix("/ept.json") for f in features],
        shapely.make_valid(outlines),
    )


def get_survey_year(name: str) -> int:
    """The year in a survey's name: the first four-digit one, or a trailing B23 or D23; else 0."""
    four = re.search(r"(?<!\d)(20[0-3]\d)(?!\d)", name)
    if four:
        return int(four.group(1))
    two = re.search(r"_[A-D](\d\d)$", name)
    return 2000 + int(two.group(1)) if two else 0


def _read_points(url: str, origin: tuple[int, int], size: int, folder: Path) -> np.ndarray:
    """The (N, 4) points (col, row, z, class) of a survey inside a raster."""
    info = json.loads(download(f"{url}/ept.json", folder / f"{url.rsplit('/', 1)[1]}.json"))
    low = np.array(info["bounds"][:3], dtype=np.float64)
    width = float(info["bounds"][3] - info["bounds"][0])
    # The raster's box in the survey's Web Mercator meters (rows go south).
    meters = 2.0 * _EARTH_HALF_M / _WORLD_PX
    x0 = origin[0] * meters - _EARTH_HALF_M
    y1 = _EARTH_HALF_M - origin[1] * meters
    box = (x0, y1 - size * meters, x0 + size * meters, y1)
    stretch = float(np.cosh((box[1] + box[3]) / 2.0 / 6378137.0))
    depth = max(0, int(np.ceil(np.log2(width / info["span"] / stretch / _POINT_SPACING_M))))

    def read(node: str) -> np.ndarray:
        """One node's points inside the raster. Not kept: only the raster is."""
        las = laspy.read(io.BytesIO(_get_shared(f"{url}/ept-data/{node}.laz")))
        col = (np.asarray(las.x) - box[0]) / meters
        row = (box[3] - np.asarray(las.y)) / meters
        inside = (col >= 0) & (col < size) & (row >= 0) & (row < size)
        return np.stack(
            [col, row, np.asarray(las.z), np.asarray(las.classification)], axis=1)[inside]

    with ThreadPoolExecutor(_DOWNLOADS) as pool:
        parts = list(pool.map(read, _find_nodes(url, low, width, box, depth)))
    return np.concatenate([np.zeros((0, 4)), *parts])


def _find_nodes(
    url: str, low: np.ndarray, width: float, box: tuple[float, float, float, float], depth: int
) -> list[str]:
    """Names of the octree nodes over a box, down to a depth."""
    counts: dict[str, int] = json.loads(_get_shared(f"{url}/ept-hierarchy/0-0-0-0.json"))
    nodes: list[str] = []
    stack = [(0, 0, 0, 0)]
    while stack:
        d, x, y, z = stack.pop()
        name = f"{d}-{x}-{y}-{z}"
        side = width / 2**d
        west, south = low[0] + x * side, low[1] + y * side
        if west > box[2] or west + side < box[0] or south > box[3] or south + side < box[1]:
            continue
        if counts.get(name) == -1:  # its counts are in a file of their own
            counts.update(json.loads(_get_shared(f"{url}/ept-hierarchy/{name}.json")))
        if counts.get(name, 0) <= 0:
            continue
        nodes.append(name)
        if d < depth:
            stack += [
                (d + 1, 2 * x + i, 2 * y + j, 2 * z + k)
                for i in (0, 1) for j in (0, 1) for k in (0, 1)
            ]
    return nodes


def build_heights(points: np.ndarray, size: int) -> np.ndarray:
    """Rasterize points to meters above the ground.

    Args:
        points: (N, 4) col, row, z, class.
        size: Pixels per side.

    Returns:
        (size, size) float32, NaN where nothing was measured; empty when the
        points hold no ground.
    """
    points = points[~np.isin(points[:, 3], _NOISE)]
    ground = points[points[:, 3] == _GROUND]
    if len(ground) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    surface = np.full(size * size, -np.inf)
    np.maximum.at(
        surface, points[:, 1].astype(np.int64) * size + points[:, 0].astype(np.int64), points[:, 2])
    surface = surface.reshape(size, size)
    surface = _median3(np.where(np.isfinite(surface), surface, np.nan))
    floor = _build_ground(ground, size)
    return (surface - floor).astype(np.float32)


def _build_ground(ground: np.ndarray, size: int) -> np.ndarray:
    """Ground height per pixel: medians of blocks, with the gaps under buildings filled in."""
    blocks = size // _GROUND_BLOCK_PX
    cell = (
        np.minimum(ground[:, 1] // _GROUND_BLOCK_PX, blocks - 1).astype(np.int64) * blocks
        + np.minimum(ground[:, 0] // _GROUND_BLOCK_PX, blocks - 1).astype(np.int64)
    )
    order = np.lexsort((ground[:, 2], cell))
    cells, starts, counts = np.unique(cell[order], return_index=True, return_counts=True)
    grid = np.full(blocks * blocks, np.nan)
    grid[cells] = ground[order, 2][starts + counts // 2]
    grid = grid.reshape(blocks, blocks)
    while np.isnan(grid).any():  # each pass grows the known blocks by one
        near = _get_neighbors(grid)
        with np.errstate(invalid="ignore"):
            count = np.sum(~np.isnan(near), axis=0)
            mean = np.nansum(near, axis=0) / np.maximum(count, 1)
        grid = np.where(np.isnan(grid) & (count > 0), mean, grid)
    return np.kron(grid, np.ones((_GROUND_BLOCK_PX, _GROUND_BLOCK_PX)))


def _get_neighbors(image: np.ndarray) -> np.ndarray:
    """(9, H, W) each pixel's 3 x 3 neighborhood, NaN past the edge."""
    padded = np.pad(image, 1, constant_values=np.nan)
    rows, cols = image.shape
    return np.stack([
        padded[i:i + rows, j:j + cols] for i in range(3) for j in range(3)
    ])


def _median3(image: np.ndarray) -> np.ndarray:
    """The median of each 3 x 3 neighborhood, which drops birds and fills small gaps."""
    near = np.sort(_get_neighbors(image), axis=0)  # NaN sorts last
    count = np.sum(~np.isnan(near), axis=0)
    middle = np.maximum(count - 1, 0) // 2
    return np.take_along_axis(near, middle[None], axis=0)[0]


def iter_tiles(tiles: np.ndarray) -> t.Iterator[tuple[tuple[int, int], np.ndarray]]:
    """Each distinct tile and the indices of the points in it."""
    distinct, inverse = np.unique(tiles, axis=0, return_inverse=True)
    for i, (x, y) in enumerate(distinct):
        yield (int(x), int(y)), np.nonzero(inverse.reshape(-1) == i)[0]
