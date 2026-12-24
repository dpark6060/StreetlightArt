# Radical
"""Tests for streets_at_night.data.scene_layers (no network)."""

import gzip
import json
import struct
from unittest import mock

import numpy as np
import pytest

from streets_at_night.data.scene_layers import (
    CATALOG_PATH,
    SceneLayer,
    SceneLayerReader,
    decode_geometry,
    download,
    get_places,
)

_MODULE = "streets_at_night.data.scene_layers"
_URL = "https://example.com/SceneServer/layers/0"


def _pack_geometry(triangles, ids, ranges) -> bytes:
    """An I3S geometry buffer."""
    vertices = np.asarray(triangles, dtype="<f4").reshape(-1, 3)
    n = len(vertices)
    return b"".join([
        struct.pack("<II", n, len(ids)), vertices.tobytes(), bytes(n * 24),
        np.asarray(ids, dtype="<u8").tobytes(), np.asarray(ranges, dtype="<u4").tobytes(),
    ])


@pytest.fixture
def layer() -> SceneLayer:
    """A layer around (40 N, 80 W)."""
    return SceneLayer("Town", "Someone", 2014, _URL, (-81.0, 39.0, -79.0, 41.0))


@pytest.fixture
def mock_request():
    """Patch the download; ``pages`` maps the end of an address to its JSON."""
    with mock.patch(f"{_MODULE}.request_bytes", autospec=True) as mock_function:
        mock_function.pages = {}

        def answer(url: str) -> bytes:
            return json.dumps(mock_function.pages[url.removeprefix(_URL)]).encode()

        mock_function.side_effect = answer
        yield mock_function


def test_catalog_entries_are_complete_and_inside_their_box():
    # Act
    entries = json.loads(CATALOG_PATH.read_text())

    # Assert
    assert len({e["url"] for e in entries}) == len(entries) > 100
    for entry in entries:
        west, south, east, north = entry["extent"]
        assert west < east and south < north
        assert entry["url"].endswith("/SceneServer/layers/0")
        assert entry["year"] is None or 2000 < entry["year"] < 2030


@pytest.mark.parametrize(
    "lat, lon, name",
    [(43.156, -77.608, "Rochester NY"), (34.05, -118.25, "Los Angeles CA"),
     (41.88, -87.63, "Chicago IL"), (47.606, -122.335, "Seattle WA"),
     (40.75, -73.985, "New York")],
    ids=["rochester", "la", "chicago", "seattle", "manhattan"],
)
def test_get_places_puts_the_best_source_first(lat, lon, name):
    # Act
    places = get_places(lat, lon)

    # Assert
    assert places[0][0].name.startswith(name)


def test_get_places_nowhere_is_empty():
    # Act / Assert
    assert get_places(0.0, 0.0) == []


def test_decode_geometry_adds_the_center_and_splits_features():
    # Arrange: two features of 1 and 2 triangles
    triangles = np.arange(27, dtype=float).reshape(3, 3, 3)
    data = _pack_geometry(triangles, [7, 9], [[0, 0], [1, 2]])

    # Act
    meshes = decode_geometry(data, (100.0, 200.0, 300.0))

    # Assert
    np.testing.assert_allclose(meshes.triangles, triangles + [100.0, 200.0, 300.0])
    assert meshes.feature.tolist() == [0, 1, 1]
    assert meshes.ids.tolist() == [7, 9]


def test_decode_geometry_truncated_raises():
    # Arrange
    data = _pack_geometry(np.zeros((1, 3, 3)), [1], [[0, 0]])

    # Act / Assert
    with pytest.raises(ValueError, match="Truncated"):
        decode_geometry(data[:-4], (0.0, 0.0, 0.0))


def test_find_leaves_paged_layer_keeps_near_leaves_only(layer, tmp_path, mock_request):
    # Arrange: a root with a near and a far child, on two pages
    def node(lon, **extra):
        return {"obb": {"center": [lon, 40.0, 0.0], "halfSize": [50.0, 50.0, 20.0]}, **extra}

    root = node(-80.0, children=[1, 2])
    root["obb"]["halfSize"] = [90000.0, 90000.0, 100.0]
    mock_request.pages = {
        "?f=json": {"nodePages": {"nodesPerPage": 2}},
        "/nodepages/0": {"nodes": [root, node(-80.0, mesh={"geometry": {"resource": 11}})]},
        "/nodepages/1": {"nodes": [node(-79.5, mesh={"geometry": {"resource": 12}})]},
    }

    # Act
    leaves = SceneLayerReader(layer, tmp_path).find_leaves(40.0, -80.0, 1000.0)

    # Assert
    assert [leaf.url for leaf in leaves] == [f"{_URL}/nodes/11/geometries/0"]
    assert leaves[0].center == (-80.0, 40.0, 0.0)


def test_find_leaves_older_layer_walks_node_documents(layer, tmp_path, mock_request):
    # Arrange
    near, far = [-80.0, 40.0, 5.0, 100.0], [-79.5, 40.0, 5.0, 100.0]
    mock_request.pages = {
        "?f=json": {},
        "/nodes/root": {"mbs": near, "children": [{"id": "1", "mbs": near}, {"id": "2", "mbs": far}]},
        "/nodes/1": {"id": "1", "mbs": near, "geometryData": [{}]},
    }

    # Act
    leaves = SceneLayerReader(layer, tmp_path).find_leaves(40.0, -80.0, 1000.0)

    # Assert
    assert [leaf.url for leaf in leaves] == [f"{_URL}/nodes/1/geometries/0"]
    assert leaves[0].center == (-80.0, 40.0, 5.0)


def test_download_unzips_and_asks_only_once(tmp_path):
    # Arrange
    path = tmp_path / "deep" / "file.bin"

    # Act
    with mock.patch(
        f"{_MODULE}.request_bytes", autospec=True, return_value=gzip.compress(b"hello")
    ) as mock_request:
        first, second = download("https://x", path), download("https://x", path)

    # Assert
    assert first == second == b"hello"
    mock_request.assert_called_once_with("https://x")
    assert [p.name for p in path.parent.iterdir()] == ["file.bin"]
