# Radical
"""Tests for streets_at_night.placement.skyline and gpu.skyline_loader (no network)."""

from types import SimpleNamespace
from unittest import mock

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from streets_at_night.camera.coordinates import create_transformer
from streets_at_night.data.scene_layers import Leaf, LeafMeshes, SceneLayer, SceneLayerReader
from streets_at_night.gpu import skyline_loader
from streets_at_night.gpu.skyline_loader import LoadProgress, SkylineLoader, load_skyline
from streets_at_night.models.building import Building
from streets_at_night.placement import skyline
from streets_at_night.placement.roof_tiers import extrude
from streets_at_night.placement.skyline import Skyline, build_models

_LAT, _LON = 43.156, -77.608
_SEA_LEVEL = 150.0


def _box(west: float, height: float, kind: str = "office") -> Building:
    """A 20 x 20 m box building with its south-west corner at (west, 0)."""
    return Building(
        footprint=np.array([[west, 0.0], [west + 20, 0.0], [west + 20, 20.0], [west, 20.0]]),
        height=height, building_kind=kind, window_seed=1,
        zone_class="residential" if kind == "house" else "commercial",
    )


@pytest.fixture
def transformer():
    """ENU around downtown Rochester."""
    return create_transformer(_LAT, _LON)


@pytest.fixture
def set_models(transformer):
    """A function that makes the only 3D model layer hold blocks (west, south, east, north, height)."""
    layer = SceneLayer("Town", "Someone", 2014, "https://x", (-180.0, -90.0, 180.0, 90.0))
    mock_reader = mock.create_autospec(SceneLayerReader, instance=True)
    mock_reader.find_leaves.return_value = [Leaf("https://x/1", (0.0, 0.0, 0.0))]

    def set_blocks(blocks) -> mock.Mock:
        meshes = [extrude(box(*b[:4]), b[4]) for b in blocks]
        points = np.concatenate(meshes).reshape(-1, 3)
        lats, lons = transformer.enu_to_wgs84_batch(points[:, 0], points[:, 1])
        mock_reader.read.return_value = LeafMeshes(
            np.stack([lons, lats, points[:, 2] + _SEA_LEVEL], axis=1).reshape(-1, 3, 3),
            np.repeat(np.arange(len(meshes)), [len(m) for m in meshes]),
            np.arange(len(meshes), dtype=np.uint64),
        )
        return mock_reader

    with (
        mock.patch.object(skyline, "get_places", autospec=True, return_value=[[layer]]),
        mock.patch.object(skyline, "SceneLayerReader", autospec=True, return_value=mock_reader),
    ):
        yield set_blocks


@pytest.fixture
def mock_lidar():
    """Patch the lidar tiles: 50 m everywhere."""
    tile = mock.Mock()
    tile.sample.side_effect = lambda lats, lons: np.full(len(lats), 50.0)
    with mock.patch.object(
        skyline, "load_lidar_tile", autospec=True, return_value=tile
    ) as mock_function:
        yield mock_function


def _get_heights(buildings) -> list[int]:
    """Rounded heights, sorted."""
    return sorted(round(b.height) for b in buildings)


def test_load_models_replaces_the_box_it_covers(set_models, transformer, tmp_path):
    """The model takes the box's place and its zone; a box elsewhere stays."""
    # Arrange
    set_models([(0, 0, 20, 20, 40.0)])
    line = Skyline([_box(0, 12.0), _box(100, 9.0)], transformer, tmp_path)

    # Act
    changed = line.load_models((0.0, 0.0), 500.0)

    # Assert
    buildings = line.get_buildings()
    assert changed
    assert _get_heights(buildings) == [9, 40]
    model = next(b for b in buildings if b.mesh is not None)
    assert model.building_kind == "office"
    assert model.mesh[..., 2].min() == pytest.approx(0.0)
    np.testing.assert_allclose(model.centroid, [10.0, 10.0], atol=0.2)


def test_load_models_adds_buildings_the_scene_lacks(set_models, transformer, tmp_path):
    # Arrange
    set_models([(200, 0, 220, 20, 40.0), (300, 0, 310, 10, 6.0)])
    line = Skyline([_box(0, 12.0)], transformer, tmp_path)

    # Act
    line.load_models((0.0, 0.0), 500.0)

    # Assert: the small low one counts as a home
    added = [b for b in line.get_buildings() if b.mesh is not None]
    assert {round(b.height): b.zone_class for b in added} == {40: "commercial", 6: "residential"}


def test_load_models_keeps_a_tower_built_after_the_survey(set_models, transformer, tmp_path):
    """OSM says 200 m where the old model has a 10 m building: the model is out of date."""
    # Arrange
    set_models([(0, 0, 20, 20, 10.0)])
    line = Skyline([_box(0, 200.0)], transformer, tmp_path)

    # Act
    line.load_models((0.0, 0.0), 500.0)

    # Assert
    assert _get_heights(line.get_buildings()) == [200]


@pytest.mark.parametrize("kind, count", [("office", 2), ("house", 1)])
def test_load_models_touching_a_corner_removes_only_houses(
    set_models, transformer, tmp_path, kind, count
):
    # Arrange: the model covers a tenth of the box
    set_models([(18, 0, 38, 20, 8.0)])
    line = Skyline([_box(0, 8.0, kind)], transformer, tmp_path)

    # Act
    line.load_models((0.0, 0.0), 500.0)

    # Assert
    assert len(line.get_buildings()) == count


def test_load_models_again_reads_nothing_twice(set_models, transformer, tmp_path):
    # Arrange
    mock_reader = set_models([(0, 0, 20, 20, 40.0)])
    line = Skyline([_box(0, 12.0)], transformer, tmp_path)
    line.load_models((0.0, 0.0), 500.0)

    # Act
    changed = line.load_models((10.0, 0.0), 500.0)

    # Assert
    assert not changed
    mock_reader.read.assert_called_once()
    assert len(line.get_buildings()) == 1


def test_loads_report_how_far_they_are(set_models, transformer, tmp_path, mock_lidar):
    # Arrange: two pieces of model, and bare boxes on six lidar tiles, which load four at a time
    mock_reader = set_models([(0, 0, 20, 20, 40.0)])
    mock_reader.find_leaves.return_value = [
        Leaf(f"https://x/{i}", (0.0, 0.0, 0.0)) for i in range(2)]
    line = Skyline([_box(x, 12.0) for x in (0, *range(1000, 7000, 1000))], transformer, tmp_path)
    models, lidar = mock.Mock(), mock.Mock()
    tiles = [((i, 0), np.array([i])) for i in range(6)]

    # Act
    line.load_models((0.0, 0.0), 9000.0, models)
    with mock.patch.object(skyline, "iter_tiles", autospec=True, return_value=tiles):
        list(line.load_lidar((0.0, 0.0), 9000.0, lidar))

    # Assert
    assert models.call_args_list == [mock.call(0, 2), mock.call(1, 2)]
    assert lidar.call_args_list == [mock.call(0, 6), mock.call(4, 6)]


def test_load_lidar_shapes_only_what_models_lack(set_models, transformer, tmp_path, mock_lidar):
    # Arrange: a modeled box, a bare one, a house, and one out of reach
    set_models([(0, 0, 20, 20, 40.0)])
    boxes = [_box(0, 12.0), _box(100, 12.0), _box(200, 7.0, "house"), _box(5000, 12.0)]
    line = Skyline(boxes, transformer, tmp_path)
    line.load_models((0.0, 0.0), 500.0)

    # Act
    changed = list(line.load_lidar((0.0, 0.0), 500.0))

    # Assert
    assert changed == [True]
    assert _get_heights(line.get_buildings()) == [7, 12, 40, 50]
    assert _get_heights(line.get_buildings(lidar=False)) == [7, 12, 12, 40]
    assert list(line.load_lidar((0.0, 0.0), 500.0)) == []


def test_get_buildings_leaves_low_buildings_as_boxes(
    set_models, transformer, tmp_path, mock_lidar
):
    """A tall one is known by its survey, whatever height OSM gives it."""
    # Arrange: a low model, a tall one, and a box lidar measures at 50 m
    set_models([(0, 0, 20, 20, 15.0), (100, 0, 120, 20, 40.0), (300, 0, 320, 20, 8.0)])
    line = Skyline([_box(0, 12.0), _box(100, 9.0), _box(200, 7.0)], transformer, tmp_path)
    line.load_models((0.0, 0.0), 500.0)
    list(line.load_lidar((0.0, 0.0), 500.0))

    # Act
    tall = line.get_buildings(min_height_m=30.0)
    towers = line.get_buildings(min_height_m=45.0)

    # Assert: the low model with no box under it isn't drawn either
    assert _get_heights(tall) == [12, 40, 50]
    assert _get_heights([b for b in tall if b.mesh is None]) == [12]
    assert _get_heights(towers) == [9, 12, 50]
    assert _get_heights(line.get_buildings()) == [8, 15, 40, 50]


def test_get_buildings_keeps_the_low_parts_of_a_tall_building(set_models, transformer, tmp_path):
    # Arrange: a 60 m tower on part of its box, and its 10 m podium beside it
    set_models([(0, 0, 10, 20, 60.0), (10, 0, 20, 20, 10.0)])
    line = Skyline([_box(0, 60.0)], transformer, tmp_path)
    line.load_models((0.0, 0.0), 500.0)

    # Act
    buildings = line.get_buildings(min_height_m=30.0)

    # Assert
    assert _get_heights(buildings) == [10, 60]


def test_take_snapshot_stays_as_it_was(set_models, transformer, tmp_path, mock_lidar):
    # Arrange
    set_models([(0, 0, 20, 20, 40.0)])
    line = Skyline([_box(0, 12.0), _box(100, 12.0)], transformer, tmp_path)
    before = line.take_snapshot()

    # Act
    line.load_models((0.0, 0.0), 500.0)
    models = line.take_snapshot()
    list(line.load_lidar((0.0, 0.0), 500.0))

    # Assert
    assert _get_heights(before.get_buildings()) == [12, 12]
    assert _get_heights(models.get_buildings()) == [12, 40]
    assert _get_heights(line.get_buildings()) == [40, 50]


def _get_parts(transformer, blocks) -> gpd.GeoDataFrame:
    """OSM building parts as (west, south, east, north, min height, height) blocks."""
    def to_lon_lat(points):
        lats, lons = transformer.enu_to_wgs84_batch(points[:, 0], points[:, 1])
        return np.stack([lons, lats], axis=1)

    return gpd.GeoDataFrame({
        "building:part": "yes", "min_height": [str(b[4]) for b in blocks],
        "height": [str(b[5]) for b in blocks],
    }, geometry=[shapely.transform(box(*b[:4]), to_lon_lat) for b in blocks], crs="EPSG:4326")


def test_add_parts_shapes_the_box_and_spares_it_the_lidar(transformer, tmp_path, mock_lidar):
    # Arrange: a slim core under a wide saucer
    line = Skyline([_box(0, 184.0)], transformer, tmp_path)
    parts = _get_parts(transformer, [(8, 8, 12, 12, 0, 150), (0, 0, 20, 20, 150, 170)])

    # Act
    results = [line.add_parts(parts), line.add_parts(parts)]
    measured = list(line.load_lidar((0.0, 0.0), 500.0))

    # Assert: without lidar shapes too
    needle, = line.get_buildings(lidar=False, min_height_m=30.0)
    assert results == [True, False]
    assert measured == []
    assert needle.height == pytest.approx(170.0)
    low = needle.mesh[needle.mesh[..., 2] < 149.0]
    np.testing.assert_allclose((low.min(axis=0)[:2], low.max(axis=0)[:2]), ((8, 8), (12, 12)), atol=0.1)


@pytest.mark.parametrize("block", [(0, 0, 8, 20, 0, 40), (0, 0, 20, 20, 0, 10)])
def test_add_parts_keeps_the_box_when_only_a_piece_is_mapped(transformer, tmp_path, block):
    """A wing alone, or a podium without its tower, would lose the rest of the building."""
    # Arrange
    line = Skyline([_box(0, 60.0)], transformer, tmp_path)

    # Act
    changed = line.add_parts(_get_parts(transformer, [block]))

    # Assert
    assert not changed
    assert line.get_buildings()[0].mesh is None


def test_a_model_wins_over_parts(set_models, transformer, tmp_path):
    # Arrange
    set_models([(0, 0, 20, 20, 40.0)])
    line = Skyline([_box(0, 45.0)], transformer, tmp_path)
    line.load_models((0.0, 0.0), 500.0)

    # Act
    line.add_parts(_get_parts(transformer, [(0, 0, 20, 20, 0, 50)]))

    # Assert
    assert _get_heights(line.get_buildings()) == [40]


def test_load_lidar_keeps_a_tower_built_after_the_scan(transformer, tmp_path, mock_lidar):
    # Arrange
    line = Skyline([_box(0, 200.0)], transformer, tmp_path)

    # Act
    changed = list(line.load_lidar((0.0, 0.0), 500.0))

    # Assert
    assert changed == [False]
    assert line.get_buildings()[0].mesh is None


def test_build_models_drops_flat_pieces_and_undersides():
    # Arrange: a curb, and a block with a floor facing down
    floor = extrude(box(50, 0, 60, 10), 5.0)[-2:, ::-1] * [1.0, 1.0, 0.0]
    block = np.concatenate([extrude(box(50, 0, 60, 10), 5.0), floor])
    curb = extrude(box(0, 0, 10, 10), 0.3)
    triangles = np.concatenate([curb, block])
    feature = np.repeat([0, 1], [len(curb), len(block)])

    # Act
    buildings, roofs, owner = build_models(triangles, feature, np.array([3, 4], np.uint64), 0)

    # Assert
    assert len(buildings) == 1
    assert len(buildings[0].mesh) == len(block) - 2
    assert owner.tolist() == [0, 0]
    assert roofs.shape == (2, 3, 2)


# ---------------------------------------------------------------------------
# Loading in the background and for an export
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_parts():
    """Patch the building parts download: none could be had."""
    with mock.patch.object(
        skyline_loader, "load_building_parts", autospec=True, return_value=None
    ) as mock_function:
        yield mock_function


@pytest.fixture
def mock_skyline(mock_parts):
    """Patch the Skyline that the loaders build."""
    with mock.patch.object(skyline_loader, "Skyline", autospec=True) as mock_class:
        instance = mock_class.return_value
        instance.load_models.return_value = True
        instance.load_lidar.side_effect = lambda *args: iter([True])
        instance.get_buildings.side_effect = lambda lidar, min_height_m: [
            "lidar" if lidar else "models"]
        instance.take_snapshot.side_effect = lambda: mock.Mock(
            get_buildings=instance.get_buildings)
        yield instance


@pytest.fixture
def loader(default_scene_config, tmp_path, mock_skyline) -> SkylineLoader:
    """A loader with the skyline on."""
    default_scene_config.skyline.enabled = True
    return SkylineLoader(SimpleNamespace(buildings=["box"]), default_scene_config, tmp_path)


def test_follow_off_loads_nothing(loader, default_scene_config, mock_skyline):
    # Arrange
    default_scene_config.skyline.enabled = False

    # Act
    news = loader.follow(np.zeros(3))

    # Assert
    assert not news
    assert loader._thread is None
    assert loader.get_buildings(default_scene_config) == ["box"]


def test_follow_loads_once_then_again_only_when_the_view_moves_far(
    loader, default_scene_config, mock_skyline
):
    # Arrange
    radius = default_scene_config.skyline.radius_km * 1000.0

    def follow(x: float) -> bool:
        news = loader.follow(np.array([x, 0.0, 0.0]))
        loader._thread.join()
        return news

    # Act
    news = [follow(0.0), follow(0.0), follow(radius * 0.1), follow(radius * 0.5)]

    # Assert: what arrives is told once, on the call after it
    assert news == [False, True, False, False]
    assert mock_skyline.load_models.call_count == 2
    assert loader.get_buildings(default_scene_config) == ["lidar"]
    default_scene_config.skyline.lidar = False
    default_scene_config.skyline.min_height_m = 45.0
    assert loader.get_buildings(default_scene_config) == ["models"]
    mock_skyline.get_buildings.assert_called_with(False, 45.0)
    assert (loader.progress, loader.error) == (None, "")


def test_follow_failed_download_is_shown_and_keeps_the_boxes(
    loader, default_scene_config, mock_skyline
):
    # Arrange
    mock_skyline.load_models.side_effect = OSError("no network")

    # Act
    loader.follow(np.zeros(3))
    loader._thread.join()

    # Assert
    assert "no network" in loader.error
    assert loader.progress is None
    assert loader.get_buildings(default_scene_config) == ["box"]


def test_progress_follows_each_step_of_a_load(
    loader, default_scene_config, mock_skyline, mock_parts
):
    # Arrange: note the progress shown at every step
    seen = []

    def load_models(center, radius, on_progress):
        seen.append(loader.progress)
        on_progress(3, 7)
        seen.append(loader.progress)
        return False

    def load_lidar(center, radius, on_progress):
        on_progress(4, 80)
        seen.append(loader.progress)
        default_scene_config.skyline.enabled = False
        seen.append(loader.progress)
        yield False

    mock_skyline.load_models.side_effect = load_models
    mock_parts.side_effect = lambda *args: seen.append(loader.progress)
    mock_skyline.load_lidar.side_effect = load_lidar

    # Act
    loader.follow(np.zeros(3))
    loader._thread.join()

    # Assert: nothing is shown once the skyline is switched off
    assert seen == [
        LoadProgress("Loading 3D buildings"), LoadProgress("Loading 3D buildings", 3, 7),
        LoadProgress("Loading landmarks"), LoadProgress("Measuring buildings from lidar", 4, 80),
        None,
    ]


def test_measure_stops_when_the_view_has_moved_on(loader, mock_skyline):
    # Arrange
    loader._skyline = mock_skyline
    loader._is_outdated = True
    batches = iter([True, True, True])
    mock_skyline.load_lidar.side_effect = lambda *args: batches

    # Act
    loader._measure(np.zeros(2), 1000.0)

    # Assert: the shapes that did arrive are handed over
    assert len(list(batches)) == 2
    assert loader._arrived is not loader._told


def test_load_skyline_adds_the_parts_that_arrive(
    default_scene_config, tmp_path, mock_skyline, mock_parts
):
    # Arrange
    default_scene_config.skyline.enabled = True
    scene = SimpleNamespace(buildings=["box"])

    # Act: once without parts, once with
    load_skyline(scene, default_scene_config, (0.0, 0.0), tmp_path)
    mock_skyline.add_parts.assert_not_called()
    mock_parts.return_value = "parts"
    load_skyline(scene, default_scene_config, (0.0, 0.0), tmp_path)

    # Assert
    mock_skyline.add_parts.assert_called_once_with("parts")


@pytest.mark.parametrize(
    "enabled, lidar, expected", [(False, True, ["box"]), (True, False, ["models"]), (True, True, ["lidar"])]
)
def test_load_skyline_waits_for_everything(
    default_scene_config, tmp_path, mock_skyline, enabled, lidar, expected
):
    # Arrange
    default_scene_config.skyline.enabled = enabled
    default_scene_config.skyline.lidar = lidar

    # Act
    result = load_skyline(
        SimpleNamespace(buildings=["box"]), default_scene_config, (0.0, 0.0), tmp_path)

    # Assert
    assert result == expected
    assert mock_skyline.load_models.call_count == int(enabled)
    assert mock_skyline.load_lidar.call_count == int(enabled and lidar)
