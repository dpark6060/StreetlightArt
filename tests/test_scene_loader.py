# Radical
"""Unit tests for scene_loader.load_scene orchestration and helpers."""

from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from streets_at_night import scene_loader
from streets_at_night.camera.camera import Camera
from streets_at_night.config.schema import BoundsConfig
from streets_at_night.models.water import Water


@pytest.fixture
def config():
    cfg = mock.MagicMock()
    preset = mock.MagicMock()
    preset.width = 1920
    preset.height = 1080
    cfg.quality_presets = {"low": preset}
    cfg.bounds = BoundsConfig(north=34.3, south=34.1, east=-117.2, west=-117.4)
    cfg.camera.lat = 34.23
    cfg.camera.lon = -117.31
    cfg.camera.altitude_ft = 5186.0
    cfg.camera.target_lat = 34.11
    cfg.camera.target_lon = -117.30
    cfg.camera.target_altitude_ft = 1000.0
    cfg.camera.fov = 60.0
    cfg.camera.near = 100.0
    cfg.camera.far = 60000.0
    return cfg


@pytest.fixture
def patched_boundary():
    """Patch every module-boundary call load_scene makes."""
    with mock.patch("streets_at_night.scene_loader.load_roads") as load_roads, \
        mock.patch("streets_at_night.scene_loader.classify_roads") as classify_roads, \
        mock.patch("streets_at_night.scene_loader.load_bridges", autospec=True) as load_bridges, \
        mock.patch(
            "streets_at_night.scene_loader.add_bridge_spans", autospec=True
        ) as add_bridge_spans, \
        mock.patch("streets_at_night.scene_loader.load_land_use") as load_land_use, \
        mock.patch("streets_at_night.scene_loader.load_buildings") as load_buildings, \
        mock.patch(
            "streets_at_night.scene_loader.load_service_roads", autospec=True
        ) as load_service_roads, \
        mock.patch("streets_at_night.scene_loader.create_transformer") as create_transformer, \
        mock.patch("streets_at_night.scene_loader.create_camera") as create_camera, \
        mock.patch("streets_at_night.scene_loader.build_scene") as build_scene:
        classify_roads.return_value = ["r1", "r2"]
        load_land_use.return_value = ["lu"]
        load_buildings.return_value = ["b1", "b2", "b3"]
        create_transformer.return_value.wgs84_to_enu.return_value = (1.0, 2.0, 3.0)
        build_scene.return_value.road_segments = ["s1", "s2"]
        yield {
            "load_roads": load_roads,
            "classify_roads": classify_roads,
            "load_bridges": load_bridges,
            "add_bridge_spans": add_bridge_spans,
            "load_land_use": load_land_use,
            "load_buildings": load_buildings,
            "load_service_roads": load_service_roads,
            "create_transformer": create_transformer,
            "create_camera": create_camera,
            "build_scene": build_scene,
        }


def test_load_scene_calls_each_boundary_with_right_args(config, patched_boundary):
    cache_dir = Path("cache")
    bbox = (34.3, 34.1, -117.2, -117.4)

    result = scene_loader.load_scene(config, "low", cache_dir, use_scene_cache=False)

    patched_boundary["load_roads"].assert_called_once_with(bbox, cache_dir)
    patched_boundary["classify_roads"].assert_called_once_with(
        patched_boundary["load_roads"].return_value
    )
    patched_boundary["load_bridges"].assert_called_once_with(bbox, cache_dir)
    patched_boundary["add_bridge_spans"].assert_called_once_with(
        ["r1", "r2"], patched_boundary["load_bridges"].return_value
    )
    patched_boundary["load_land_use"].assert_called_once_with(bbox, cache_dir)
    patched_boundary["load_buildings"].assert_called_once_with(bbox, cache_dir)
    patched_boundary["create_transformer"].assert_called_once()
    patched_boundary["create_camera"].assert_called_once()
    patched_boundary["build_scene"].assert_called_once_with(
        patched_boundary["add_bridge_spans"].return_value,
        patched_boundary["create_transformer"].return_value,
        patched_boundary["create_camera"].return_value,
        config,
        ["lu"],
        ["b1", "b2", "b3"],
        patched_boundary["load_service_roads"].return_value,
    )
    patched_boundary["load_service_roads"].assert_called_once_with(bbox, cache_dir)
    assert result is patched_boundary["build_scene"].return_value


def test_load_scene_passes_preset_aspect_ratio_to_camera(config, patched_boundary):
    scene_loader.load_scene(config, "low", Path("cache"), use_scene_cache=False)

    _, kwargs = patched_boundary["create_camera"].call_args
    assert kwargs["fov_deg"] == 60.0
    assert kwargs["aspect_ratio"] == 1920 / 1080
    assert kwargs["near"] == 100.0
    assert kwargs["far"] == 60000.0


def test_load_scene_with_progress_calls_callback_and_prints_nothing(
    config, patched_boundary, capsys
):
    messages = []

    scene_loader.load_scene(
        config, "low", Path("cache"), progress=messages.append, use_scene_cache=False
    )

    captured = capsys.readouterr()
    assert captured.out == ""
    assert any("Loading road network" in m for m in messages)


def test_load_scene_without_progress_prints_messages(config, patched_boundary, capsys):
    scene_loader.load_scene(config, "low", Path("cache"), use_scene_cache=False)

    captured = capsys.readouterr()
    assert "Loading road network" in captured.out


def test_load_scene_cache_hit_skips_build(config, patched_boundary):
    # A cache hit rehydrates from content and must not touch OSM or build_scene.
    with mock.patch(
        "streets_at_night.scene_loader.compute_scene_cache_key", return_value="k"
    ), mock.patch(
        "streets_at_night.scene_loader.load_scene_content", return_value={"lights": []}
    ), mock.patch(
        "streets_at_night.scene_loader._scene_from_content", return_value="cached_scene"
    ) as from_content:
        result = scene_loader.load_scene(config, "low", Path("cache"))

    assert result == "cached_scene"
    from_content.assert_called_once()
    patched_boundary["load_roads"].assert_not_called()
    patched_boundary["build_scene"].assert_not_called()


def test_load_scene_cache_miss_saves_content(config, patched_boundary):
    # A cache miss builds normally and persists the built content.
    with mock.patch(
        "streets_at_night.scene_loader.compute_scene_cache_key", return_value="k"
    ), mock.patch(
        "streets_at_night.scene_loader.load_scene_content", return_value=None
    ), mock.patch(
        "streets_at_night.scene_loader.save_scene_content"
    ) as save, mock.patch(
        "streets_at_night.scene_loader._content_from_scene", return_value={"c": 1}
    ):
        scene_loader.load_scene(config, "low", Path("cache"))

    patched_boundary["build_scene"].assert_called_once()
    save.assert_called_once_with(Path("cache"), "k", {"c": 1})


def test_load_scene_without_bridge_data_builds_flat_roads_and_caches_nothing(
    config, patched_boundary, capsys
):
    """Offline, the scene still loads, says so, and is rebuilt on the next load."""
    # Arrange
    patched_boundary["load_bridges"].return_value = None

    with mock.patch(
        "streets_at_night.scene_loader.compute_scene_cache_key", return_value="k"
    ), mock.patch(
        "streets_at_night.scene_loader.load_scene_content", return_value=None
    ), mock.patch("streets_at_night.scene_loader.save_scene_content", autospec=True) as save:
        # Act
        scene_loader.load_scene(config, "low", Path("cache"))

    # Assert
    assert patched_boundary["build_scene"].call_args.args[0] == ["r1", "r2"]
    save.assert_not_called()
    assert "Bridge data unavailable" in capsys.readouterr().out


def test_load_scene_without_driveway_data_builds_and_caches_nothing(
    config, patched_boundary, capsys
):
    """Offline, lots are placed without driveways, and the next load tries again."""
    # Arrange
    patched_boundary["load_service_roads"].return_value = None

    with mock.patch(
        "streets_at_night.scene_loader.compute_scene_cache_key", return_value="k"
    ), mock.patch(
        "streets_at_night.scene_loader.load_scene_content", return_value=None
    ), mock.patch("streets_at_night.scene_loader.save_scene_content", autospec=True) as save:
        # Act
        scene_loader.load_scene(config, "low", Path("cache"))

    # Assert
    patched_boundary["build_scene"].assert_called_once()
    save.assert_not_called()
    assert "Driveway data unavailable" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# bounds_to_bbox
# ---------------------------------------------------------------------------


def test_bounds_to_bbox_returns_nsew_tuple():
    bounds = BoundsConfig(north=1.0, south=2.0, east=3.0, west=4.0)

    assert scene_loader.bounds_to_bbox(bounds) == (1.0, 2.0, 3.0, 4.0)


# ---------------------------------------------------------------------------
# camera_position_enu / target_position_enu
# ---------------------------------------------------------------------------


def test_camera_position_enu_converts_via_transformer(config):
    transformer = mock.MagicMock()
    transformer.wgs84_to_enu.return_value = (10.0, 20.0, 30.0)

    result = scene_loader.camera_position_enu(config, transformer)

    assert np.array_equal(result, np.array([10.0, 20.0, 30.0]))


def test_target_position_enu_converts_via_transformer(config):
    transformer = mock.MagicMock()
    transformer.wgs84_to_enu.return_value = (40.0, 50.0, 60.0)

    result = scene_loader.target_position_enu(config, transformer)

    assert np.array_equal(result, np.array([40.0, 50.0, 60.0]))


# ---------------------------------------------------------------------------
# load_terrain
# ---------------------------------------------------------------------------


@pytest.fixture
def terrain_camera() -> Camera:
    """A camera at (1000, -2000, 1500) with a 60 km far plane."""
    return Camera(position=np.array([1000.0, -2000.0, 1500.0]), target=np.array([0.0, 0.0, 0.0]),
                  fov_deg=60.0, aspect_ratio=16 / 9, near=100.0, far=60000.0)


@mock.patch("streets_at_night.scene_loader.load_elevation_grid", autospec=True)
def test_load_terrain_off_is_flat_square_reaching_the_far_plane(
    mock_load_grid, default_scene_config, terrain_camera, tmp_path
):
    """With terrain off nothing is downloaded, and the ground still covers the view."""
    # Arrange
    default_scene_config.terrain.enabled = False

    # Act
    terrain = scene_loader.load_terrain(default_scene_config, terrain_camera, tmp_path)

    # Assert
    mock_load_grid.assert_not_called()
    assert terrain.origin == (1000.0 - 60000.0, -2000.0 - 60000.0)
    assert terrain.spacing == 120000.0
    np.testing.assert_array_equal(terrain.heights, 0.0)


@pytest.fixture
def mock_load_water():
    """Patch the water download."""
    with mock.patch("streets_at_night.scene_loader.load_water", autospec=True) as mock_function:
        yield mock_function


@mock.patch("streets_at_night.scene_loader.build_water", autospec=True)
def test_load_ground_gives_the_water_only_while_it_is_on(
    mock_build, mock_load_water, default_scene_config, terrain_camera, tmp_path
):
    # Arrange
    mock_build.return_value = Water(())

    # Act
    off = scene_loader.load_ground(default_scene_config, terrain_camera, tmp_path)
    downloads_while_off = mock_load_water.call_count
    default_scene_config.water.enabled = True
    on = scene_loader.load_ground(default_scene_config, terrain_camera, tmp_path)

    # Assert
    assert off.water is None
    assert downloads_while_off == 0
    assert on.water is mock_build.return_value


def test_load_ground_failed_download_has_no_water(
    mock_load_water, default_scene_config, terrain_camera, tmp_path
):
    # Arrange
    default_scene_config.water.enabled = True
    mock_load_water.return_value = None

    # Act
    ground = scene_loader.load_ground(default_scene_config, terrain_camera, tmp_path)

    # Assert
    assert ground.water is None
    assert ground.terrain.is_flat


@mock.patch("streets_at_night.scene_loader.load_elevation_grid", autospec=True)
def test_load_terrain_on_loads_grid_and_exaggerates(
    mock_load_grid, default_scene_config, terrain_camera, tmp_path
):
    # Arrange
    default_scene_config.terrain.enabled = True
    default_scene_config.terrain.vertical_exaggeration = 2.0
    points = scene_loader.TERRAIN_GRID_POINTS
    mock_load_grid.return_value = np.full((points, points), 300.0, dtype=np.float32)

    # Act
    terrain = scene_loader.load_terrain(default_scene_config, terrain_camera, tmp_path)

    # Assert
    xs, ys, _, cache_dir = mock_load_grid.call_args.args
    assert (xs[0], xs[-1], len(xs)) == (-59000.0, 61000.0, points)
    assert (ys[0], ys[-1], len(ys)) == (-62000.0, 58000.0, points)
    assert cache_dir == tmp_path
    assert terrain.spacing == pytest.approx(120000.0 / (points - 1))
    np.testing.assert_array_equal(terrain.heights, 600.0)
