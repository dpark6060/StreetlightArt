# Radical
"""Tests for streets_at_night.gpu.city_buffers and gpu.city_frame (no GPU needed)."""

from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon

from streets_at_night.camera.camera import Camera
from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import FloatRange, SceneConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.gpu.city_buffers import (
    ROAD_SEGMENT_FLOATS,
    WALL_FLOATS,
    WALL_SINK_M,
    ZONE_FLOATS,
    build_city_geometry,
    build_road_grid,
)
from streets_at_night.gpu.city_frame import (
    FRAME_BLOCK,
    MAX_WINDOW_GLOW_PX,
    build_stars,
    get_nearest_building_m,
    pack_city_frame,
)
from streets_at_night.gpu.deck_buffers import DECK_FLOATS
from streets_at_night.models.building import Building
from streets_at_night.models.road_segment import RoadSegment
from streets_at_night.models.road_types import RoadType
from streets_at_night.models.terrain import Terrain
from streets_at_night.models.zones import DarkZone
from streets_at_night.placement.roof_tiers import extrude
from streets_at_night.rendering.building_pass import get_window_glow_px
from streets_at_night.rendering.render_utils import compute_focal_length


@pytest.fixture
def config() -> SceneConfig:
    """Return a SceneConfig built from project defaults."""
    return dataclass_from_dict(SceneConfig, DEFAULTS)


@pytest.fixture
def flat() -> Terrain:
    """Flat ground at 0 m around the test scene."""
    return Terrain.flat((-1000.0, -1000.0), 2000.0)


@pytest.fixture
def slope() -> Terrain:
    """Ground rising 1 m per meter east (z = x + 100) around the test scene."""
    xs = np.array([-1000.0, 1000.0])
    return Terrain((-1000.0, -1000.0), 2000.0, np.tile(xs + 100.0, (2, 1)).astype(np.float32))


@pytest.fixture
def camera() -> Camera:
    """Return a camera looking down at the origin from 500 m."""
    return Camera(
        position=np.array([0.0, -800.0, 500.0]), target=np.array([0.0, 0.0, 0.0]),
        fov_deg=60.0, aspect_ratio=16 / 9, near=1.0, far=5000.0,
    )


@pytest.fixture
def tower() -> Building:
    """A 10 x 10 m building at x 50..60 with a mesh: a 20 m tower on half of a 6 m podium."""
    footprint = np.array([[50.0, 0.0], [60.0, 0.0], [60.0, 10.0], [50.0, 10.0]])
    mesh = np.concatenate([
        extrude(Polygon(footprint), 6.0),
        extrude(Polygon([(50, 0.5), (55, 0.5), (55, 9.5), (50, 9.5)]), 20.0),
    ])
    return Building(
        footprint=footprint, height=20.0, building_kind="office", window_seed=5,
        zone_class="commercial", mesh=mesh,
    )


@pytest.fixture
def scene():
    """A tiny scene: one road, one dark zone, one 10x10 m building."""
    building = Building(
        footprint=np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]),
        height=9.0, building_kind="retail", window_seed=123, zone_class="commercial",
    )
    road = RoadSegment(
        geometry=np.array([[-50.0, -20.0, 0.0], [50.0, -20.0, 0.0], [50.0, 30.0, 0.0]]),
        road_type=RoadType.MAJOR_ROAD, width=8.0,
    )
    dark = DarkZone(boundary=Polygon([(100, 100), (200, 100), (200, 200), (100, 200)]),
                    zone_type="park", base_color=(5, 20, 5))
    return SimpleNamespace(
        road_segments=[road], dark_zones=[dark], commercial_zones=[], residential_zones=[],
        buildings=[building],
    )


def test_build_city_geometry_zone_map_covers_zones_in_clip_space(scene, config, flat):
    """The park fills the whole zone map: its bounds become the map's area."""
    # Act
    zones = build_city_geometry(scene, config, flat).zones

    # Assert — the park's 2 triangles span clip space -1..1
    assert zones.triangles.shape == (6, ZONE_FLOATS)
    assert zones.box == (100.0, 100.0, 200.0, 200.0)
    np.testing.assert_allclose(zones.triangles[:, 0:2].min(axis=0), [-1.0, -1.0])
    np.testing.assert_allclose(zones.triangles[:, 0:2].max(axis=0), [1.0, 1.0])
    assert zones.size == (50, 50)


def test_build_city_geometry_no_zones_gives_empty_map(scene, config, flat):
    """A scene without zones still gets a (1x1, empty) map to bind."""
    # Arrange
    scene.dark_zones = []

    # Act
    zones = build_city_geometry(scene, config, flat).zones

    # Assert
    assert len(zones.triangles) == 0
    assert zones.size == (1, 1)


def test_build_city_geometry_one_road_segment_per_edge_with_half_width(scene, config, flat):
    # Act
    roads = build_city_geometry(scene, config, flat).roads

    # Assert — 2 polyline edges; half width = 4 m
    assert roads.shape == (2, ROAD_SEGMENT_FLOATS)
    np.testing.assert_allclose(roads[:, 0:4], [[-50, -20, 50, -20], [50, -20, 50, 30]])
    np.testing.assert_allclose(roads[:, 4], 4.0)


def test_build_city_geometry_terrain_on_lifts_the_bridge_off_the_ground(
    scene, config, valley_bridge, valley_terrain
):
    """The bridge becomes deck triangles, and the valley floor has no road on it."""
    # Arrange
    config.terrain.enabled = True
    scene.road_segments = valley_bridge

    # Act
    geometry = build_city_geometry(scene, config, valley_terrain)

    # Assert
    assert list(geometry.decks.profiles) == [0]
    assert geometry.deck_triangles.shape[1] == DECK_FLOATS
    assert len(geometry.deck_triangles) > 0
    assert not np.any((geometry.roads[:, 0] < 0.0) & (geometry.roads[:, 2] > 0.0))


def test_build_city_geometry_terrain_off_paints_bridges_like_any_road(
    scene, config, valley_bridge, flat
):
    """With terrain off nothing changes: every edge is painted and there are no decks."""
    # Arrange
    config.terrain.enabled = False
    scene.road_segments = valley_bridge

    # Act
    geometry = build_city_geometry(scene, config, flat)

    # Assert
    assert geometry.decks.profiles == {}
    assert len(geometry.deck_triangles) == 0
    np.testing.assert_allclose(geometry.roads[:, [0, 2]],
                               [[-1000, -100], [-100, 100], [100, 1000]])


def test_build_road_grid_lists_segment_in_every_cell_it_reaches():
    """A segment shows up in each cell its padded box touches, and nowhere else."""
    # Arrange — one 300 m east-west segment, 2 m half width, 100 m cells, 10 m padding
    roads = np.zeros((1, ROAD_SEGMENT_FLOATS), dtype=np.float32)
    roads[0, 0:5] = [0.0, 0.0, 300.0, 0.0, 2.0]

    # Act
    grid = build_road_grid(roads, cell_size=100.0, padding=10.0)

    # Assert — box x -12..312, y -12..12: 4 columns x 1 row
    assert (grid.rows, grid.cols) == (1, 4)
    assert grid.origin == (-12.0, -12.0)
    assert grid.starts.tolist() == [0, 1, 2, 3, 4]
    assert grid.items.tolist() == [0, 0, 0, 0]


def test_build_road_grid_keeps_draw_order_within_a_cell():
    """Later segments paint over earlier ones, so a cell lists them in order."""
    # Arrange — three short overlapping segments in one cell
    roads = np.zeros((3, ROAD_SEGMENT_FLOATS), dtype=np.float32)
    roads[:, 0:5] = [[0, 0, 5, 0, 1], [0, 1, 5, 1, 1], [0, 2, 5, 2, 1]]

    # Act
    grid = build_road_grid(roads, cell_size=100.0, padding=0.0)

    # Assert
    assert grid.items[grid.starts[0]:grid.starts[1]].tolist() == [0, 1, 2]


def test_build_road_grid_without_roads_has_one_empty_cell():
    # Act
    grid = build_road_grid(np.zeros((0, ROAD_SEGMENT_FLOATS), dtype=np.float32), 100.0, 10.0)

    # Assert
    assert (grid.rows, grid.cols) == (1, 1)
    assert grid.starts.tolist() == [0, 0]


def test_build_city_geometry_one_wall_record_per_edge(scene, config, flat):
    # Act
    geometry = build_city_geometry(scene, config, flat)

    # Assert
    walls = geometry.walls
    assert walls.shape == (4, WALL_FLOATS)
    np.testing.assert_allclose(walls[:, 3], 10.0)      # wall lengths
    assert walls[:, 4].view(np.uint32).tolist() == [0] * 4  # window table index
    assert walls[:, 5].tolist() == [0, 1, 2, 3]        # edge indices
    assert len(geometry.wall_vertices) == 24


def test_build_city_geometry_roof_at_building_height(scene, config, flat):
    # Act
    roofs = build_city_geometry(scene, config, flat).roofs

    # Assert
    assert len(roofs) == 6
    np.testing.assert_allclose(roofs[:, 2], 9.0)
    np.testing.assert_allclose(roofs[:, 6:8], [[5.0, 5.0]] * 6)


def test_build_city_geometry_mesh_and_box_share_the_arrays(scene, config, flat, tower):
    """Meshes and boxes in any order: walls name their building's place in the scene."""
    # Arrange
    scene.buildings = [tower, *scene.buildings]

    # Act
    geometry = build_city_geometry(scene, config, flat)

    # Assert: the box's 4 walls, then the tower's (two west walls share a plane)
    owners = geometry.walls[:, 4].view(np.uint32)
    assert owners.tolist() == [1] * 4 + [0] * 7
    walls = geometry.wall_vertices["wall"]
    assert set(walls.tolist()) == set(range(11))
    np.testing.assert_allclose(geometry.building_points, [[55, 5, 0], [5, 5, 0]])
    assert len(geometry.building_keys.seed) == 2


def test_build_city_geometry_mesh_walls_run_along_their_wall(scene, config, flat, tower):
    """Every corner is as far along its wall as its record's length allows, on both ends."""
    # Arrange
    scene.buildings = [tower]

    # Act
    geometry = build_city_geometry(scene, config, flat)

    # Assert
    vertices, walls = geometry.wall_vertices, geometry.walls
    for index, wall in enumerate(walls):
        u = vertices["u"][vertices["wall"] == index]
        assert u.min() == pytest.approx(0.0, abs=1e-4)
        assert u.max() == pytest.approx(wall[3], abs=1e-4)
    # The normals point away from the building: south, east, north and west walls.
    angles = np.round(np.degrees(walls[:, 6])) % 360
    assert set(angles.tolist()) == {0.0, 90.0, 180.0, 270.0}


def test_build_city_geometry_mesh_stands_on_lowest_ground(scene, config, slope, tower):
    # Arrange
    scene.buildings = [tower]

    # Act: ground runs 150..160 m under it
    geometry = build_city_geometry(scene, config, slope)

    # Assert
    np.testing.assert_allclose(geometry.walls[:, 10], 150.0)
    assert set(np.unique(geometry.roofs[:, 2])) == {156.0, 170.0}
    z = geometry.wall_vertices["pos"][:, 2]
    assert z.min() == pytest.approx(150.0 - WALL_SINK_M)
    assert z.max() == pytest.approx(170.0)


def test_build_city_geometry_building_stands_on_lowest_ground(scene, config, slope):
    """On a slope the building's base is its lowest corner, so no wall floats."""
    # Act — the footprint spans x 0..10, so ground runs 100..110 m under it
    geometry = build_city_geometry(scene, config, slope)

    # Assert
    np.testing.assert_allclose(geometry.walls[:, 10], 100.0)       # base, for windows
    np.testing.assert_allclose(geometry.roofs[:, 2], 109.0)        # base + 9 m
    z = geometry.wall_vertices["pos"][:, 2]
    assert z.min() == pytest.approx(100.0 - WALL_SINK_M)
    assert z.max() == pytest.approx(109.0)
    np.testing.assert_allclose(geometry.building_points, [[5.0, 5.0, 100.0]])


def test_get_nearest_building_m_measures_to_base_centroids(camera):
    # Arrange — camera at (0, -800, 500)
    points = np.array([[0.0, -800.0, 100.0], [0.0, 0.0, 0.0]])

    # Act
    nearest = get_nearest_building_m(camera, points)

    # Assert
    assert nearest == pytest.approx(400.0)


def test_get_nearest_building_m_without_buildings_uses_camera_height(camera):
    # Act
    nearest = get_nearest_building_m(camera, np.zeros((0, 3)))

    # Assert
    assert nearest == pytest.approx(500.0)


def test_pack_city_frame_has_expected_size(config, camera):
    # Act
    data = pack_city_frame(camera, 640, 360, config, encode_srgb=True, high_quality=False,
                           nearest_building_m=500.0)

    # Assert
    assert len(data) == FRAME_BLOCK.size


@pytest.mark.parametrize("height, width_px", [(540, 2.0), (1080, 3.0), (4320, 12.0)])
def test_pack_city_frame_outline_keeps_its_share_of_the_picture(config, camera, height, width_px):
    """An export's outline is as wide, for its size, as the window's."""
    # Arrange
    config.relief.outline_width_px = 3.0

    # Act
    values = FRAME_BLOCK.unpack(
        pack_city_frame(camera, height * 16 // 9, height, config, True, False, 250.0))

    # Assert
    assert values["relief"][1] == width_px


def test_pack_city_frame_quality_flag_and_glow_reach(config, camera):
    # Arrange
    config.windows.glow_m = 5.0

    # Act
    low = FRAME_BLOCK.unpack(pack_city_frame(camera, 640, 360, config, True, False, 250.0))
    high = FRAME_BLOCK.unpack(pack_city_frame(camera, 640, 360, config, True, True, 250.0))

    # Assert: dist = (max distance, glow m, quality, max glow px)
    assert low["dist"][2] == 0.0 and high["dist"][2] == 1.0
    assert high["dist"][1] == pytest.approx(5.0)
    focal = compute_focal_length(camera, 640)
    expected = get_window_glow_px(5.0, 250.0, focal, fade=1.0)
    assert expected > 0.0
    assert high["dist"][3] == float(min(round(expected), MAX_WINDOW_GLOW_PX))


def test_pack_city_frame_carries_glow_fade_range(config, camera):
    # Arrange
    config.windows.glow_fade_px = FloatRange(3.0, 9.0)

    # Act
    values = FRAME_BLOCK.unpack(pack_city_frame(camera, 640, 360, config, True, False, 500.0))

    # Assert: win = (extinction, max distance, fade lo, fade hi)
    assert tuple(values["win"][2:]) == (3.0, 9.0)


def test_pack_city_frame_reference_width_keeps_horizon_band_share_of_frame(config, camera):
    """The band is set in pixels; matched to a frame 4x as wide it is a quarter as
    many pixels here, the same share of the frame's height."""
    # Arrange
    config.atmosphere.horizon_glow_width_px = 120

    # Act
    plain = FRAME_BLOCK.unpack(pack_city_frame(camera, 640, 360, config, True, False, 500.0))
    matched = FRAME_BLOCK.unpack(
        pack_city_frame(camera, 640, 360, config, True, False, 500.0, reference_width=2560))

    # Assert: atmos = (extinction, haze on, horizon half width, peak); nothing else changes
    assert plain["atmos"][2] == 60.0
    assert matched["atmos"][2] == 15.0
    for name, values in plain.items():
        same = np.arange(4) != 2 if name == "atmos" else np.ones(4, dtype=bool)
        np.testing.assert_array_equal(matched[name][..., same], values[..., same])


def test_build_stars_horizon_above_the_view_draws_none(config, camera):
    config.stars.stars_enabled = True

    assert len(build_stars(camera, 640, 360, config)) == 0


def test_build_stars_count_of_zero_draws_none(config):
    """Dragging Star count to 0 used to stop Studio with an error."""
    config.stars.stars_enabled, config.stars.count = True, 0
    level = Camera(
        position=np.array([0.0, -800.0, 500.0]), target=np.array([0.0, 0.0, 500.0]),
        fov_deg=60.0, aspect_ratio=16 / 9, near=1.0, far=5000.0,
    )

    assert len(build_stars(level, 640, 360, config)) == 0


def test_build_stars_above_horizon_and_reproducible(config):
    # Arrange
    config.stars.stars_enabled = True
    camera = Camera(
        position=np.array([0.0, -800.0, 500.0]), target=np.array([0.0, 0.0, 500.0]),
        fov_deg=60.0, aspect_ratio=16 / 9, near=1.0, far=5000.0,
    )

    # Act
    a = build_stars(camera, 640, 360, config)
    b = build_stars(camera, 640, 360, config)

    # Assert
    np.testing.assert_array_equal(a, b)
    assert len(a) == config.stars.count
