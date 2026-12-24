"""Read real 3D building models from public I3S scene layers.

``skyline_models.json`` lists the layers: city models published by Seattle and
New York, and the National Geospatial-Intelligence Agency's models of about 100
other US cities. No API key. Earlier entries win where two places overlap;
entries with the same name are parts of one place and load together.

An I3S layer is a tree of nodes. The leaves hold the full detail: triangle
meshes in longitude, latitude and meters above sea level, grouped by building
(or by part of a building, such as a tower on its podium). Everything
downloaded is kept under ``<cache_dir>/skyline/``.
"""

import gzip
import hashlib
import json
import struct
import time
import typing as t
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CATALOG_PATH: Path = Path(__file__).with_name("skyline_models.json")
METERS_PER_DEGREE: float = 111320.0

# Generic client name; the request carries nothing about the user.
_USER_AGENT: str = "streets-at-night"
_TIMEOUT_S: float = 40.0
_ATTEMPTS: int = 3
_DOWNLOADS: int = 12

# A geometry buffer: a header, then per vertex position (3 floats), normal
# (3 floats), uv (2 floats) and color (4 bytes), then the feature table.
_HEADER_BYTES: int = 8
_VERTEX_BYTES: int = 36


@dataclass(frozen=True)
class SceneLayer:
    """One published layer of 3D buildings.

    Attributes:
        name: Place it covers.
        credit: Who made it.
        year: Year of the survey; None when unknown.
        url: The layer's REST address.
        extent: (west, south, east, north) in degrees.
    """

    name: str
    credit: str
    year: int | None
    url: str
    extent: tuple[float, float, float, float]

    def contains(self, lat: float, lon: float) -> bool:
        """True when a point is inside the layer's bounding box."""
        west, south, east, north = self.extent
        return west <= lon <= east and south <= lat <= north


@dataclass(frozen=True)
class Leaf:
    """One full-detail node of a layer.

    Attributes:
        url: Address of its geometry buffer.
        center: (lon, lat, z) its vertex positions are relative to.
    """

    url: str
    center: tuple[float, float, float]


@dataclass(frozen=True)
class LeafMeshes:
    """The buildings of one leaf.

    Attributes:
        triangles: (T, 3, 3) float64 vertices as (lon, lat, meters above sea level).
        feature: (T,) index of the building or part each triangle belongs to,
            counting up from 0.
        ids: (F,) uint64 the layer's own id for each feature.
    """

    triangles: np.ndarray
    feature: np.ndarray
    ids: np.ndarray


def get_places(lat: float, lon: float, catalog: Path = CATALOG_PATH) -> list[list[SceneLayer]]:
    """The layers whose bounding box holds a point, grouped by place, best place first."""
    places: dict[str, list[SceneLayer]] = {}
    for entry in json.loads(catalog.read_text()):
        layer = SceneLayer(**{**entry, "extent": tuple(entry["extent"])})
        if layer.contains(lat, lon):
            places.setdefault(layer.name, []).append(layer)
    return list(places.values())


def download(url: str, path: Path) -> bytes:
    """A URL's bytes, from path when they were downloaded before.

    Args:
        url: What to download.
        path: Where to keep it.

    Returns:
        The bytes, decompressed.

    Raises:
        OSError: It could not be downloaded.
    """
    if path.exists():
        return path.read_bytes()
    data = request_bytes(url)
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Renamed into place, so a program stopped half way leaves no broken file.
    partial = path.with_name(f"{path.name}.{time.monotonic_ns()}.part")
    partial.write_bytes(data)
    partial.replace(path)
    return data


def request_bytes(url: str) -> bytes:
    """Download a URL, trying again after a dropped connection."""
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or attempt == _ATTEMPTS:
                raise
        except OSError:
            if attempt == _ATTEMPTS:
                raise
        time.sleep(attempt)
    raise AssertionError("unreachable")


class SceneLayerReader:
    """Finds and reads the leaves of one layer, through the cache."""

    def __init__(self, layer: SceneLayer, cache_dir: Path) -> None:
        """Point the reader at a layer.

        Args:
            layer: The layer to read.
            cache_dir: Region cache directory.
        """
        self._url = layer.url
        self._folder = cache_dir / "skyline" / hashlib.sha1(layer.url.encode()).hexdigest()[:12]
        self._pages: dict[int, list[dict]] = {}
        self._info: dict | None = None

    def find_leaves(self, lat: float, lon: float, radius_m: float) -> list[Leaf]:
        """The leaves that reach within a distance of a point.

        Args:
            lat: Latitude of the point.
            lon: Longitude of the point.
            radius_m: The distance in meters.

        Returns:
            The leaves, in no particular order.

        Raises:
            OSError: The layer could not be read.
        """
        if self._info is None:
            self._info = self._get_json("layer", "?f=json")
        with ThreadPoolExecutor(_DOWNLOADS) as pool:
            find = self._find_in_pages if "nodePages" in self._info else self._find_in_documents
            return find(_Circle(lat, lon, radius_m), pool)

    def read(self, leaf: Leaf) -> LeafMeshes:
        """A leaf's buildings.

        Raises:
            OSError: The leaf could not be downloaded.
        """
        name = leaf.url.removeprefix(f"{self._url}/").replace("/", "_")
        return decode_geometry(download(leaf.url, self._folder / name), leaf.center)

    def _get_json(self, name: str, path: str) -> dict:
        """A JSON document of the layer."""
        separator = "" if path.startswith("?") else "/"
        return json.loads(download(f"{self._url}{separator}{path}", self._folder / f"{name}.json"))

    def _find_in_pages(self, circle: "_Circle", pool: ThreadPoolExecutor) -> list[Leaf]:
        """Walk the node tree of a layer that packs its nodes into pages (I3S 1.7 on)."""
        per_page = self._info["nodePages"]["nodesPerPage"]

        def load_page(page: int) -> None:
            self._pages[page] = self._get_json(f"page_{page}", f"nodepages/{page}")["nodes"]

        leaves: list[Leaf] = []
        level = [0]
        while level:
            wanted = {index // per_page for index in level} - self._pages.keys()
            list(pool.map(load_page, wanted))
            nodes = [self._pages[i // per_page][i % per_page] for i in level]
            level = []
            for node in nodes:
                box = node["obb"]
                if not circle.reaches(box["center"], float(np.linalg.norm(box["halfSize"]))):
                    continue
                if node.get("children"):
                    level += node["children"]
                elif "mesh" in node:
                    resource = node["mesh"]["geometry"]["resource"]
                    leaves.append(self._get_leaf(resource, box["center"]))
        return leaves

    def _find_in_documents(self, circle: "_Circle", pool: ThreadPoolExecutor) -> list[Leaf]:
        """Walk the node tree of an older layer, one document per node."""
        leaves: list[Leaf] = []
        level = ["root"]
        while level:
            nodes = list(pool.map(lambda i: self._get_json(f"node_{i}", f"nodes/{i}"), level))
            level = []
            for node in nodes:
                if node.get("children"):
                    level += [
                        child["id"] for child in node["children"]
                        if circle.reaches(child["mbs"], child["mbs"][3])
                    ]
                elif node.get("geometryData"):
                    leaves.append(self._get_leaf(node["id"], node["mbs"]))
        return leaves

    def _get_leaf(self, resource: t.Any, center: t.Sequence[float]) -> Leaf:
        """The leaf whose geometry is stored under a resource id."""
        return Leaf(f"{self._url}/nodes/{resource}/geometries/0", tuple(center[:3]))


@dataclass(frozen=True)
class _Circle:
    """A circle on the ground."""

    lat: float
    lon: float
    radius_m: float

    def reaches(self, center: t.Sequence[float], reach_m: float) -> bool:
        """True when something around a (lon, lat, ...) center touches the circle."""
        east = (center[0] - self.lon) * np.cos(np.radians(self.lat)) * METERS_PER_DEGREE
        north = (center[1] - self.lat) * METERS_PER_DEGREE
        return bool(np.hypot(east, north) <= self.radius_m + reach_m)


def decode_geometry(data: bytes, center: t.Sequence[float]) -> LeafMeshes:
    """Unpack an uncompressed I3S geometry buffer.

    Args:
        data: The buffer (position, normal, uv0, color, feature id, face range).
        center: (lon, lat, z) added to every position.

    Returns:
        The meshes.

    Raises:
        ValueError: The buffer is shorter than its header says.
    """
    vertices, features = struct.unpack_from("<II", data)
    table = _HEADER_BYTES + vertices * _VERTEX_BYTES
    if len(data) < table + features * 16:
        raise ValueError("Truncated scene layer geometry")
    positions = np.frombuffer(data, "<f4", vertices * 3, _HEADER_BYTES).reshape(-1, 3, 3)
    ids = np.frombuffer(data, "<u8", features, table)
    ranges = np.frombuffer(data, "<u4", features * 2, table + features * 8).reshape(-1, 2)
    # A face range is its first and last triangle, both included.
    feature = np.repeat(np.arange(features), ranges[:, 1].astype(np.int64) - ranges[:, 0] + 1)
    triangles = positions.astype(np.float64) + np.asarray(center, dtype=np.float64)
    return LeafMeshes(triangles[:len(feature)], feature, ids)
