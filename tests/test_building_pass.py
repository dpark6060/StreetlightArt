# Radical
"""Unit tests for streets_at_night.rendering.building_pass."""

import dataclasses
import math
from unittest import mock

import numpy as np
import pytest

from streets_at_night.camera.camera import create_camera
from streets_at_night.config.schema import (
    BuildingConfig,
    FloatRange,
    KelvinRange,
    WindowConfig,
    WindowStyle,
)
from streets_at_night.models.building import Building
from streets_at_night.rendering.building_pass import (
    FacingWall,
    _accumulate_band_window,
    _accumulate_building_windows,
    _accumulate_subpixel_window,
    _accumulate_window_cell,
    _blur_building_windows,
    _get_facing_walls,
    _get_outward_normal,
    _get_quad_area_px,
    _get_window_extinction,
    _is_below_pixel_threshold,
    _is_wall_facing_camera,
    _is_window_subpixel,
    _project_window,
    build_window_grid,
    get_all_walls,
    get_lit_windows,
    get_window_glow_fade,
    get_window_glow_px,
    render_buildings,
)
from streets_at_night.rendering.window_table import (
    BuildingKeys,
    WindowTable,
    build_window_table,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def unit_square_footprint() -> np.ndarray:
    """Return a CCW unit-square-like footprint (10m x 10m), no closing duplicate."""
    return np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])


@pytest.fixture
def building_config() -> BuildingConfig:
    """Return an enabled BuildingConfig with known colors and thresholds."""
    return BuildingConfig(
        enabled=True,
        floor_height_m=3.2,
        height_jitter=0.0,
        building_max_distance_m=12000.0,
        wall_color="#0B0A09",
        roof_color="#080807",
        face_shade_strength=0.2,
        reflectance=0.4,
        height_defaults={"default": 5.0},
    )


def _fixed(value: float) -> FloatRange:
    """A range with no spread, so every building picks exactly ``value``.

    Args:
        value: The one value.

    Returns:
        FloatRange: [value, value].
    """
    return FloatRange(value, value)


@pytest.fixture
def window_config() -> WindowConfig:
    """Window config whose styles have fixed sizes, so grids are hand-computable.

    Floor 3.2 m, window 1.4 x 1.1 m, pitch 2.4 m, margins side 0.8 / sill 0.9 /
    roof 0.6, no floor grouping, glow off.
    """
    commercial = WindowStyle(
        base="commercial", min_height_m=0.0, floor_height_m=_fixed(3.2),
        width_m=_fixed(1.4), height_m=_fixed(1.1), pitch_m=_fixed(2.4),
        side_margin_m=_fixed(0.8), sill_margin_m=_fixed(0.9), roof_margin_m=_fixed(0.6),
        lit_fraction=0.12, floor_lit_correlation=0.0,
        color_temp_k=KelvinRange(1900.0, 5500.0), building_color_spread_k=5000.0,
        floor_grouping=False, floor_run_floors=_fixed(1.0), window_color_jitter_k=0.0,
        saturation=0.85, brightness=FloatRange(0.15, 0.5),
    )
    return WindowConfig(
        glow_m=0.0, glow_fade_px=FloatRange(4.0, 12.0), wall_glow=0.0, wall_glow_reach_m=8.0,
        extinction_strength=1.0, max_distance_m=6000.0,
        styles={
            "commercial": commercial,
            "residential": dataclasses.replace(commercial, base="residential"),
        },
    )


def _get_table(building: Building, window_config: WindowConfig) -> WindowTable:
    """Window table over one building.

    Args:
        building: The building.
        window_config: Window config.

    Returns:
        WindowTable: Table where the building is index 0.
    """
    return build_window_table(BuildingKeys.from_buildings([building]), window_config)


def _make_building(footprint: np.ndarray, height: float) -> Building:
    """A commercial building with window seed 1.

    Args:
        footprint: (N, 2) CCW footprint.
        height: Height in meters.

    Returns:
        Building: The building.
    """
    return Building(
        footprint=footprint, height=height, building_kind="retail", window_seed=1,
        zone_class="commercial",
    )


def _make_scene(building_config, window_config, buildings) -> mock.MagicMock:
    """A mock Scene serving the given buildings with the given configs.

    Args:
        building_config: [buildings] config.
        window_config: [windows] config (None for no windows).
        buildings: Buildings returned by the spatial query.

    Returns:
        mock.MagicMock: The scene.
    """
    scene = mock.MagicMock()
    scene.config.buildings = building_config
    scene.config.windows = window_config
    scene.config.atmosphere.falloff_distance = 8000.0
    scene.get_buildings_in_rect.return_value = buildings
    return scene


@pytest.fixture
def overhead_camera():
    """Return a camera positioned above and south of the origin, looking down."""
    return create_camera(
        position=np.array([5.0, -500.0, 400.0]),
        target=np.array([5.0, 5.0, 0.0]),
        fov_deg=60.0,
        aspect_ratio=16.0 / 9.0,
        near=10.0,
        far=20000.0,
    )


@pytest.fixture
def mock_backend():
    """Return a mock render backend with a fixed 1920x1080 surface size."""
    backend = mock.MagicMock()
    backend.get_surface_size.return_value = (1920, 1080)
    return backend


# ---------------------------------------------------------------------------
# _get_outward_normal / _is_wall_facing_camera — backface culling
# ---------------------------------------------------------------------------

def test_get_outward_normal_points_away_from_square_interior_for_bottom_edge(
    unit_square_footprint,
):
    # Act — bottom edge, from (0,0) to (10,0), interior is at +y
    normal = _get_outward_normal(unit_square_footprint[0], unit_square_footprint[1])

    # Assert — outward normal points in -y
    assert np.allclose(normal, [0.0, -1.0])


def test_get_outward_normal_points_away_from_square_interior_for_right_edge(
    unit_square_footprint,
):
    # Act — right edge, from (10,0) to (10,10), interior is at -x
    normal = _get_outward_normal(unit_square_footprint[1], unit_square_footprint[2])

    # Assert — outward normal points in +x
    assert np.allclose(normal, [1.0, 0.0])


def test_is_wall_facing_camera_true_for_wall_between_camera_and_footprint(
    unit_square_footprint,
):
    # Arrange — camera due south of the square; bottom edge faces south
    p0, p1 = unit_square_footprint[0], unit_square_footprint[1]
    normal = _get_outward_normal(p0, p1)
    cam_xy = np.array([5.0, -100.0])

    # Act
    facing = _is_wall_facing_camera(normal, p0, p1, cam_xy)

    # Assert
    assert facing is True


def test_is_wall_facing_camera_false_for_wall_facing_away_from_camera(
    unit_square_footprint,
):
    # Arrange — camera due south of the square; top edge faces north, away from camera
    p0, p1 = unit_square_footprint[2], unit_square_footprint[3]
    normal = _get_outward_normal(p0, p1)
    cam_xy = np.array([5.0, -100.0])

    # Act
    facing = _is_wall_facing_camera(normal, p0, p1, cam_xy)

    # Assert
    assert facing is False


# ---------------------------------------------------------------------------
# _is_below_pixel_threshold
# ---------------------------------------------------------------------------

def test_is_below_pixel_threshold_true_for_subpixel_polygon():
    # Act
    result = _is_below_pixel_threshold([(10.0, 10.0), (10.5, 10.0), (10.5, 10.5)])

    # Assert
    assert result is True


def test_is_below_pixel_threshold_false_for_large_polygon():
    # Act
    result = _is_below_pixel_threshold([(0.0, 0.0), (100.0, 0.0), (100.0, 100.0)])

    # Assert
    assert result is False


# ---------------------------------------------------------------------------
# render_buildings — config gating
# ---------------------------------------------------------------------------

def test_render_buildings_returns_zero_when_disabled(
    overhead_camera, mock_backend, building_config, unit_square_footprint
):
    # Arrange
    building_config.enabled = False
    scene = mock.MagicMock()
    scene.config.buildings = building_config

    # Act
    stats = render_buildings(scene, overhead_camera, mock_backend)

    # Assert
    assert stats == {"buildings_drawn": 0}
    mock_backend.draw_polygon.assert_not_called()


def test_render_buildings_returns_zero_when_buildings_config_none(
    overhead_camera, mock_backend
):
    # Arrange
    scene = mock.MagicMock()
    scene.config.buildings = None

    # Act
    stats = render_buildings(scene, overhead_camera, mock_backend)

    # Assert
    assert stats == {"buildings_drawn": 0}
    mock_backend.draw_polygon.assert_not_called()


def test_render_buildings_returns_zero_when_no_candidates_in_view(
    overhead_camera, mock_backend, building_config
):
    # Arrange
    scene = mock.MagicMock()
    scene.config.buildings = building_config
    scene.get_buildings_in_rect.return_value = []

    # Act
    stats = render_buildings(scene, overhead_camera, mock_backend)

    # Assert
    assert stats == {"buildings_drawn": 0}


# ---------------------------------------------------------------------------
# render_buildings — draws visible building geometry
# ---------------------------------------------------------------------------

def test_render_buildings_draws_roof_and_walls_for_visible_building(
    overhead_camera, mock_backend, building_config, window_config, unit_square_footprint
):
    # Arrange
    building = _make_building(unit_square_footprint, 6.0)
    scene = _make_scene(building_config, window_config, [building])

    # Act
    stats = render_buildings(scene, overhead_camera, mock_backend)

    # Assert — the building is drawn (roof always, plus any facing walls)
    assert stats == {"buildings_drawn": 1}
    assert mock_backend.draw_polygon.call_count >= 1


def test_render_buildings_drops_buildings_beyond_max_distance(
    overhead_camera, mock_backend, building_config
):
    # Arrange — a building far outside building_max_distance_m
    building_config.building_max_distance_m = 100.0
    far_footprint = np.array(
        [[20000.0, 20000.0], [20010.0, 20000.0], [20010.0, 20010.0], [20000.0, 20010.0]]
    )
    building = _make_building(far_footprint, 6.0)
    scene = mock.MagicMock()
    scene.config.buildings = building_config
    scene.get_buildings_in_rect.return_value = [building]

    # Act
    stats = render_buildings(scene, overhead_camera, mock_backend)

    # Assert
    assert stats == {"buildings_drawn": 0}
    mock_backend.draw_polygon.assert_not_called()


def test_render_buildings_without_window_config_draws_mass_but_no_windows(
    overhead_camera, mock_backend, building_config, unit_square_footprint
):
    """A config with buildings but no [windows] still draws the buildings."""
    # Arrange
    building = _make_building(unit_square_footprint, 6.0)
    scene = _make_scene(building_config, None, [building])

    # Act
    stats = render_buildings(scene, overhead_camera, mock_backend)

    # Assert
    assert stats == {"buildings_drawn": 1}
    mock_backend.add_linear.assert_not_called()


# ---------------------------------------------------------------------------
# build_window_grid — pure geometry, tested heavily
# ---------------------------------------------------------------------------

@pytest.fixture
def south_wall_edge() -> tuple:
    """Return a 10m south-facing wall edge (p0, p1, outward normal)."""
    p0 = np.array([0.0, 0.0])
    p1 = np.array([10.0, 0.0])
    normal = np.array([0.0, -1.0])
    return p0, p1, normal


def _get_grid_table(height: float, window_config: WindowConfig) -> WindowTable:
    """Window table for one commercial building of the given height.

    Args:
        height: Building height in meters.
        window_config: Window config.

    Returns:
        WindowTable: Table where the building is index 0.
    """
    square = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    return _get_table(_make_building(square, height), window_config)


def test_build_window_grid_returns_expected_cell_count(south_wall_edge, window_config):
    # Arrange — 6m tall building, 10m wide wall, fixed margins/pitch
    p0, p1, normal = south_wall_edge
    table = _get_grid_table(6.0, window_config)

    # Act
    cells = build_window_grid(p0, p1, normal, table, 0)

    # Assert — usable height 4.5m / 3.2m floor height -> 1 row;
    # usable width 8.4m / 2.4m pitch -> 3 columns
    assert len(cells) == 3


def test_build_window_grid_cells_carry_row_and_column(south_wall_edge, window_config):
    """Row and column key each window's draws, so they must be its grid position."""
    # Arrange — 10m building: 2 rows of 3
    p0, p1, normal = south_wall_edge
    table = _get_grid_table(10.0, window_config)

    # Act
    cells = build_window_grid(p0, p1, normal, table, 0)

    # Assert
    assert [(cell.row, cell.col) for cell in cells] == [
        (0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2),
    ]


def test_build_window_grid_first_cell_corners_match_expected_position(
    south_wall_edge, window_config
):
    # Arrange — hand-computed expected center for row 0, col 0:
    # row center z = 0.9 + (4.5 - 3.2)/2 + 3.2*0.5 = 3.15
    # col offset   = 0.8 + (8.4 - 7.2)/2 + 2.4*0.5 = 2.6
    p0, p1, normal = south_wall_edge
    table = _get_grid_table(6.0, window_config)

    # Act
    cells = build_window_grid(p0, p1, normal, table, 0)
    first = cells[0]

    # Assert — bottom-left, bottom-right, top-right, top-left, inset 0.05m along normal
    expected = [
        np.array([1.9, -0.05, 2.6]),
        np.array([3.3, -0.05, 2.6]),
        np.array([3.3, -0.05, 3.7]),
        np.array([1.9, -0.05, 3.7]),
    ]
    for actual_corner, expected_corner in zip(first.corners, expected):
        assert np.allclose(actual_corner, expected_corner)


def test_build_window_grid_returns_empty_when_wall_too_short_for_a_column(window_config):
    # Arrange — 1m wide wall: usable width 1 - 1.6 = negative
    p0 = np.array([0.0, 0.0])
    p1 = np.array([1.0, 0.0])
    normal = np.array([0.0, -1.0])
    table = _get_grid_table(6.0, window_config)

    # Act
    cells = build_window_grid(p0, p1, normal, table, 0)

    # Assert
    assert cells == []


def test_build_window_grid_returns_empty_when_building_too_short_for_a_row(
    south_wall_edge, window_config
):
    # Arrange — 1m tall building: usable height 1 - 1.5 = negative
    p0, p1, normal = south_wall_edge
    table = _get_grid_table(1.0, window_config)

    # Act
    cells = build_window_grid(p0, p1, normal, table, 0)

    # Assert
    assert cells == []


def test_build_window_grid_short_house_gets_single_centered_row(south_wall_edge, window_config):
    # Arrange — 4.5m house on a 10m wall
    p0, p1, normal = south_wall_edge
    table = _get_grid_table(4.5, window_config)

    # Act
    cells = build_window_grid(p0, p1, normal, table, 0)

    # Assert — 1 row x 3 cols; row center z = 0.9 + (3.0 - 3.2)/2 + 1.6 = 2.4,
    # so windows span 1.85..2.95, below the 3.9m roofline
    assert len(cells) == 3
    for cell in cells:
        assert cell.corners[0][2] == pytest.approx(1.85)
        assert cell.corners[2][2] == pytest.approx(2.95)


# ---------------------------------------------------------------------------
# _get_facing_walls — reused for both wall drawing and window placement
# ---------------------------------------------------------------------------

def test_get_facing_walls_returns_only_the_camera_facing_edge(unit_square_footprint):
    # Arrange — camera due south; only the bottom edge (index 0) should face it
    building = _make_building(unit_square_footprint, 6.0)
    camera = create_camera(
        position=np.array([5.0, -100.0, 50.0]),
        target=np.array([5.0, 5.0, 0.0]),
        fov_deg=60.0,
        aspect_ratio=16.0 / 9.0,
        near=1.0,
        far=5000.0,
    )

    # Act
    facing_walls = _get_facing_walls(building, camera)

    # Assert
    assert [wall.edge_index for wall in facing_walls] == [0]
    assert isinstance(facing_walls[0], FacingWall)


# ---------------------------------------------------------------------------
# _get_window_extinction
# ---------------------------------------------------------------------------

def test_get_window_extinction_matches_exponential_law():
    # Act — same law as render_utils.apply_brightness_falloff
    factor = _get_window_extinction(8000.0, 1.0, 8000.0)

    # Assert
    assert factor == pytest.approx(math.exp(-1.0))


def test_get_window_extinction_strength_zero_is_exactly_one():
    # Act
    factor = _get_window_extinction(12000.0, 0.0, 8000.0)

    # Assert — bit-for-bit parity with pre-extinction behavior
    assert factor == 1.0


def test_get_window_extinction_nonpositive_falloff_is_one():
    # Act — degenerate config must not divide by zero
    factor = _get_window_extinction(5000.0, 1.0, 0.0)

    # Assert
    assert factor == 1.0


@mock.patch("streets_at_night.rendering.building_pass._get_window_extinction")
def test_render_buildings_passes_3d_distance_to_extinction(
    mock_extinction, overhead_camera, mock_backend, building_config, window_config,
    unit_square_footprint,
):
    # Arrange — building centroid at [5, 5]; camera at [5, -500, 400].
    # XY distance is 505m, but extinction must use the true 3D distance.
    mock_extinction.return_value = 1.0
    building = _make_building(unit_square_footprint, 6.0)
    scene = _make_scene(building_config, window_config, [building])
    expected_distance_3d = math.hypot(505.0, 400.0)

    # Act
    render_buildings(scene, overhead_camera, mock_backend)

    # Assert — extinction called with 3D distance, not the XY 505m
    mock_extinction.assert_called_once()
    passed_distance = mock_extinction.call_args.args[0]
    assert passed_distance == pytest.approx(expected_distance_3d)


# ---------------------------------------------------------------------------
# _accumulate_building_windows / render_buildings — lit selection + accumulation
# ---------------------------------------------------------------------------

@pytest.fixture
def facing_wall_for_windows() -> FacingWall:
    """Return a single south-facing 10m wall edge as a FacingWall."""
    return FacingWall(
        edge_index=0,
        p0=np.array([0.0, 0.0]),
        p1=np.array([10.0, 0.0]),
        normal=np.array([0.0, -1.0]),
    )


@pytest.fixture
def window_test_building() -> Building:
    """Return a 6m-tall building whose south wall fits a 1x3 window grid."""
    footprint = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    return _make_building(footprint, 6.0)


@pytest.fixture
def near_view_and_proj():
    """Return (view_matrix, proj_matrix) for a camera 100m south of the wall."""
    camera = create_camera(
        position=np.array([5.0, -100.0, 3.0]),
        target=np.array([5.0, 0.0, 3.0]),
        fov_deg=60.0,
        aspect_ratio=16.0 / 9.0,
        near=1.0,
        far=5000.0,
    )
    return camera.get_view_matrix(), camera.get_projection_matrix()


def test_accumulate_building_windows_zero_emission_when_lit_fraction_zero(
    window_test_building, facing_wall_for_windows, window_config, near_view_and_proj
):
    # Arrange
    window_config.styles["commercial"].lit_fraction = 0.0
    table = _get_table(window_test_building, window_config)
    view_matrix, proj_matrix = near_view_and_proj
    window_buffer = np.zeros((1080, 1920, 3), dtype=np.float32)

    # Act
    lit_count = _accumulate_building_windows(
        table, 0, [facing_wall_for_windows], 100.0,
        view_matrix, proj_matrix, 1920, 1080, window_buffer, 1.0,
    )

    # Assert
    assert lit_count == 0
    assert np.array_equal(window_buffer, np.zeros_like(window_buffer))


def test_accumulate_building_windows_every_cell_emits_when_lit_fraction_one(
    window_test_building, facing_wall_for_windows, window_config, near_view_and_proj
):
    # Arrange
    window_config.styles["commercial"].lit_fraction = 1.0
    table = _get_table(window_test_building, window_config)
    view_matrix, proj_matrix = near_view_and_proj
    window_buffer = np.zeros((1080, 1920, 3), dtype=np.float32)
    expected_cells = build_window_grid(
        facing_wall_for_windows.p0, facing_wall_for_windows.p1,
        facing_wall_for_windows.normal, table, 0,
    )

    # Act
    lit_count = _accumulate_building_windows(
        table, 0, [facing_wall_for_windows], 100.0,
        view_matrix, proj_matrix, 1920, 1080, window_buffer, 1.0,
    )

    # Assert — every grid cell was lit, and some emission landed in the buffer
    assert lit_count == len(expected_cells)
    assert window_buffer.sum() > 0.0


def test_accumulate_building_windows_deterministic_across_repeated_runs(
    window_test_building, facing_wall_for_windows, window_config, near_view_and_proj
):
    # Arrange
    window_config.styles["commercial"].lit_fraction = 0.5
    view_matrix, proj_matrix = near_view_and_proj

    # Act — run twice with fresh tables and buffers
    buffer_a = np.zeros((1080, 1920, 3), dtype=np.float32)
    count_a = _accumulate_building_windows(
        _get_table(window_test_building, window_config), 0, [facing_wall_for_windows], 100.0,
        view_matrix, proj_matrix, 1920, 1080, buffer_a, 1.0,
    )
    buffer_b = np.zeros((1080, 1920, 3), dtype=np.float32)
    count_b = _accumulate_building_windows(
        _get_table(window_test_building, window_config), 0, [facing_wall_for_windows], 100.0,
        view_matrix, proj_matrix, 1920, 1080, buffer_b, 1.0,
    )

    # Assert — identical seeds produce an identical result
    assert count_a == count_b
    assert np.array_equal(buffer_a, buffer_b)


def test_accumulate_building_windows_full_pitch_fill_is_one_even_band(
    window_test_building, facing_wall_for_windows, window_config, near_view_and_proj
):
    """Touching windows must neither overlap (bright joints) nor leave dark gaps."""
    # Arrange — every window lit, one color, one brightness
    style = window_config.styles["commercial"]
    style.pitch_fill = _fixed(1.0)
    style.lit_fraction = 1.0
    style.color_temp_k = KelvinRange(4000.0, 4000.0)
    style.brightness = _fixed(0.5)
    table = _get_table(window_test_building, window_config)
    view_matrix, proj_matrix = near_view_and_proj
    window_buffer = np.zeros((1080, 1920, 3), dtype=np.float32)

    # Act
    _accumulate_building_windows(
        table, 0, [facing_wall_for_windows], 100.0,
        view_matrix, proj_matrix, 1920, 1080, window_buffer, 1.0,
    )

    # Assert — every pixel column between the band's two ends is equally bright
    columns = window_buffer[:, :, 0].max(axis=0)
    band = columns[np.flatnonzero(columns)][1:-1]
    window = get_lit_windows(window_test_building, window_config)[0]
    assert len(band) > 100
    np.testing.assert_allclose(band, window.linear_color[0] * window.brightness, rtol=1e-5)


@pytest.fixture
def band_config(window_config) -> WindowConfig:
    """Every window lit at brightness 1, 4 m pitch filled edge to edge, no margins."""
    style = window_config.styles["commercial"]
    style.pitch_fill = _fixed(1.0)
    style.pitch_m = _fixed(4.0)
    style.side_margin_m = _fixed(0.0)
    style.lit_fraction = 1.0
    style.brightness = _fixed(1.0)
    style.color_temp_k = KelvinRange(4000.0, 4000.0)
    return window_config


def _render_wall_windows(
    window_config: WindowConfig, camera_position: tuple, size: tuple
) -> tuple[np.ndarray, float]:
    """Window light of a 60 m south wall on a 30 m building, and the light it should add.

    Args:
        window_config: Window config.
        camera_position: (x, y, z) in meters; the camera looks at the wall's middle.
        size: (width, height) of the frame in pixels.

    Returns:
        tuple[np.ndarray, float]: (H, W) red channel over the window color's red, and
        the lit windows' total projected area times brightness.
    """
    width, height = size
    building = _make_building(np.array([[0.0, 0.0], [60.0, 0.0], [60.0, 20.0], [0.0, 20.0]]), 30.0)
    wall = get_all_walls(building)[0]
    target = np.array([30.0, 0.0, 15.0])
    camera = create_camera(
        position=np.array(camera_position), target=target, fov_deg=60.0,
        aspect_ratio=width / height, near=1.0, far=20000.0,
    )
    view_matrix, proj_matrix = camera.get_view_matrix(), camera.get_projection_matrix()
    table = _get_table(building, window_config)
    buffer = np.zeros((height, width, 3), dtype=np.float32)
    distance = float(np.linalg.norm(target - camera_position))
    _accumulate_building_windows(
        table, 0, [wall], distance, view_matrix, proj_matrix, width, height, buffer, 1.0
    )
    windows = [w for w in get_lit_windows(building, window_config) if w.corners[0][1] < 0.0]
    area = sum(
        _get_quad_area_px(_project_window(w.corners, view_matrix, proj_matrix, width, height))
        for w in windows
    )
    return buffer[:, :, 0] / windows[0].linear_color[0], area * windows[0].brightness


@pytest.mark.parametrize(
    "camera_position",
    [
        (30.0 + 245.0, -245.0, 215.0),
        (30.0 + 245.0, -141.0, 298.0),
        (30.0, -1871.0, 345.0),
        (30.0, -2200.0, 15.0),
        (30.0, -9000.0, 15.0),
    ],
    ids=["45_side_30_up", "60_side_45_up", "10_up_1900m", "past_2km", "subpixel_9km"],
)
def test_accumulate_building_windows_band_light_equals_projected_area(
    band_config, camera_position
):
    """Any angle or distance: right total light, and no pixel brighter than a window."""
    # Act
    light, expected = _render_wall_windows(band_config, camera_position, (1920, 1080))

    # Assert
    assert light.sum() == pytest.approx(expected, rel=1e-3)
    assert light.max() <= 1.0 + 1e-4


def test_accumulate_building_windows_band_stays_unbroken_past_the_distance_cutoff(band_config):
    """Far windows become points on other buildings; a band drawn that way is dots."""
    # Act
    light, _ = _render_wall_windows(band_config, (30.0, -2200.0, 15.0), (3840, 2160))

    # Assert — no dark column between the band's ends, and all as bright as each other
    columns = light.max(axis=0)
    lit = np.flatnonzero(columns)
    band = columns[lit[0] + 1:lit[-1]]
    assert len(band) > 70
    np.testing.assert_allclose(band, band[0], rtol=1e-3)


def test_accumulate_building_windows_pitch_fill_below_the_width_changes_nothing(band_config):
    """A fill too small to widen windows must not switch how they are drawn."""
    # Arrange — 1.4 m windows on a 4 m pitch, so 0.1 asks for less than they have
    style = band_config.styles["commercial"]
    style.pitch_fill = _fixed(0.0)
    off, _ = _render_wall_windows(band_config, (150.0, -300.0, 100.0), (1920, 1080))
    style.pitch_fill = _fixed(0.1)

    # Act
    light, _ = _render_wall_windows(band_config, (150.0, -300.0, 100.0), (1920, 1080))

    # Assert
    np.testing.assert_array_equal(light, off)


def test_accumulate_band_window_leaning_quad_covers_pixels_exactly():
    """Slanted sides and floors: a diamond covers half of each pixel it cuts."""
    # Arrange — a diamond around pixels (4..5, 4..5)
    buffer = np.zeros((10, 10, 3), dtype=np.float32)
    quad = np.array([[5.0, 6.0], [6.0, 5.0], [5.0, 4.0], [4.0, 5.0]])

    # Act
    _accumulate_band_window(buffer, quad, (1.0, 1.0, 1.0), 1.0)

    # Assert
    np.testing.assert_allclose(buffer[4:6, 4:6, 0], 0.5, atol=1e-6)
    assert buffer[:, :, 0].sum() == pytest.approx(2.0)


def test_accumulate_band_window_weights_edge_columns_by_coverage():
    """Partly covered pixels are what lets a neighbor fill in the rest of them."""
    # Arrange — covers half of column 2, all of 3, a quarter of 4
    buffer = np.zeros((10, 10, 3), dtype=np.float32)
    quad = np.array([[2.5, 6.0], [4.25, 6.0], [4.25, 3.0], [2.5, 3.0]])

    # Act
    _accumulate_band_window(buffer, quad, (1.0, 0.5, 0.0), 2.0)

    # Assert
    np.testing.assert_allclose(buffer[4, :, 0], [0, 0, 1.0, 2.0, 0.5, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(buffer[4, :, 1], buffer[4, :, 0] / 2)


def test_accumulate_band_window_clips_at_the_frame_edge():
    """The part of a window outside the frame must not wrap or pile up at the edge."""
    # Arrange — starts left of the frame and ends inside it
    buffer = np.zeros((10, 10, 3), dtype=np.float32)
    quad = np.array([[-3.5, 6.0], [1.5, 6.0], [1.5, 3.0], [-3.5, 3.0]])

    # Act
    _accumulate_band_window(buffer, quad, (1.0, 1.0, 1.0), 1.0)

    # Assert
    np.testing.assert_allclose(buffer[4, :3, 0], [1.0, 0.5, 0.0])


def test_render_buildings_does_not_add_linear_when_lit_fraction_zero(
    overhead_camera, mock_backend, building_config, window_config, unit_square_footprint
):
    # Arrange
    window_config.styles["commercial"].lit_fraction = 0.0
    scene = _make_scene(
        building_config, window_config, [_make_building(unit_square_footprint, 6.0)]
    )

    # Act
    render_buildings(scene, overhead_camera, mock_backend)

    # Assert
    mock_backend.add_linear.assert_not_called()


def test_render_buildings_adds_linear_window_buffer_when_lit_fraction_one(
    overhead_camera, mock_backend, building_config, window_config, unit_square_footprint
):
    # Arrange
    window_config.styles["commercial"].lit_fraction = 1.0
    scene = _make_scene(
        building_config, window_config, [_make_building(unit_square_footprint, 6.0)]
    )

    # Act
    render_buildings(scene, overhead_camera, mock_backend)

    # Assert
    mock_backend.add_linear.assert_called_once()
    window_buffer = mock_backend.add_linear.call_args[0][0]
    assert window_buffer.sum() > 0.0


# ---------------------------------------------------------------------------
# Sub-pixel accumulation path — distant windows still add energy
# ---------------------------------------------------------------------------

def test_is_window_subpixel_true_for_tiny_projected_quad():
    # Act
    result = _is_window_subpixel(np.array([[10.0, 10.0], [10.4, 10.0], [10.4, 10.3], [10.0, 10.3]]))

    # Assert
    assert result is True


def test_is_window_subpixel_false_for_large_projected_quad():
    # Act
    result = _is_window_subpixel(np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]]))

    # Assert
    assert result is False


def test_accumulate_subpixel_window_adds_energy_at_rounded_pixel():
    # Arrange
    buffer = np.zeros((10, 10, 3), dtype=np.float32)

    # Act
    _accumulate_subpixel_window(buffer, cx=4.6, cy=2.2, linear_color=(1.0, 0.5, 0.0), energy=2.0)

    # Assert — energy lands only at the rounded-to-nearest pixel (5, 2)
    assert np.allclose(buffer[2, 5], [2.0, 1.0, 0.0])
    buffer[2, 5] = 0.0
    assert np.array_equal(buffer, np.zeros_like(buffer))


def test_accumulate_subpixel_window_ignores_points_outside_buffer():
    # Arrange
    buffer = np.zeros((10, 10, 3), dtype=np.float32)

    # Act
    _accumulate_subpixel_window(buffer, cx=-5.0, cy=-5.0, linear_color=(1.0, 1.0, 1.0), energy=1.0)

    # Assert — no exception, buffer untouched
    assert np.array_equal(buffer, np.zeros_like(buffer))


def test_accumulate_building_windows_uses_subpixel_path_beyond_distance_threshold(
    window_test_building, facing_wall_for_windows, window_config,
):
    # Arrange — a camera far enough away that the projected window quad is
    # sub-pixel, past the forced sub-pixel distance threshold.
    window_config.styles["commercial"].lit_fraction = 1.0
    table = _get_table(window_test_building, window_config)
    camera = create_camera(
        position=np.array([5.0, -5000.0, 3.0]),
        target=np.array([5.0, 0.0, 3.0]),
        fov_deg=60.0,
        aspect_ratio=16.0 / 9.0,
        near=1.0,
        far=20000.0,
    )
    view_matrix = camera.get_view_matrix()
    proj_matrix = camera.get_projection_matrix()
    window_buffer = np.zeros((1080, 1920, 3), dtype=np.float32)

    # Act
    lit_count = _accumulate_building_windows(
        table, 0, [facing_wall_for_windows], 5000.0,
        view_matrix, proj_matrix, 1920, 1080, window_buffer, 1.0,
    )

    # Assert — windows were lit and energy was added somewhere in the buffer
    assert lit_count > 0
    assert window_buffer.sum() > 0.0
    non_zero_pixels = np.count_nonzero(window_buffer.sum(axis=2))
    assert non_zero_pixels <= lit_count


def test_get_quad_area_px_of_axis_aligned_rectangle():
    # Act
    area = _get_quad_area_px(np.array([[0.0, 0.0], [0.5, 0.0], [0.5, 0.2], [0.0, 0.2]]))

    # Assert
    assert area == pytest.approx(0.1)


def test_accumulate_window_cell_subpixel_energy_scales_with_projected_area(
    window_config, near_view_and_proj
):
    # Arrange — one forced sub-pixel window; energy must be brightness x area
    view_matrix, proj_matrix = near_view_and_proj
    cell = build_window_grid(
        np.array([0.0, 0.0]), np.array([10.0, 0.0]), np.array([0.0, -1.0]),
        _get_grid_table(6.0, window_config), 0,
    )[0]
    buffer = np.zeros((1080, 1920, 3), dtype=np.float32)
    color, brightness = (1.0, 0.5, 0.25), 2.0
    area = _get_quad_area_px(_project_window(cell.corners, view_matrix, proj_matrix, 1920, 1080))

    # Act
    drawn = _accumulate_window_cell(
        cell, view_matrix, proj_matrix, 1920, 1080, color, brightness, True, buffer, False,
    )

    # Assert
    assert drawn is True
    np.testing.assert_allclose(
        buffer.sum(axis=(0, 1)), np.array(color) * brightness * area, rtol=1e-5
    )


# ---------------------------------------------------------------------------
# Window glow — radius in meters, projected per building
# ---------------------------------------------------------------------------

def test_get_window_glow_px_projects_meters_by_distance():
    # Act
    glow = get_window_glow_px(glow_m=1.0, distance_m=500.0, focal_length=1000.0, fade=1.0)

    # Assert
    assert glow == pytest.approx(2.0)


def test_get_window_glow_px_drops_glow_under_two_pixels():
    # Act
    glow = get_window_glow_px(glow_m=1.0, distance_m=600.0, focal_length=1000.0, fade=1.0)

    # Assert
    assert glow == 0.0


def test_get_window_glow_px_zero_glow_is_zero():
    # Act
    glow = get_window_glow_px(glow_m=0.0, distance_m=10.0, focal_length=1000.0, fade=1.0)

    # Assert
    assert glow == 0.0


def test_get_window_glow_px_fade_scales_radius():
    # Act — 4 px of glow, half faded
    glow = get_window_glow_px(glow_m=1.0, distance_m=250.0, focal_length=1000.0, fade=0.5)

    # Assert
    assert glow == pytest.approx(2.0)


def test_get_window_glow_px_fade_below_two_pixels_drops_glow():
    """A faded radius under the cutoff disappears rather than blurring by 1 px."""
    # Act
    glow = get_window_glow_px(glow_m=1.0, distance_m=250.0, focal_length=1000.0, fade=0.4)

    # Assert
    assert glow == 0.0


@pytest.mark.parametrize(
    "window_px,fade_px,expected",
    [
        (2.0, (4.0, 12.0), 1.0),
        (4.0, (4.0, 12.0), 1.0),
        (8.0, (4.0, 12.0), 0.5),
        (12.0, (4.0, 12.0), 0.0),
        (40.0, (4.0, 12.0), 0.0),
        (5.9, (6.0, 6.0), 1.0),
        (6.0, (6.0, 6.0), 0.0),
    ],
)
def test_get_window_glow_fade(window_px, fade_px, expected):
    """Small windows keep their glow; windows resolved on screen stay sharp."""
    # Act
    fade = get_window_glow_fade(window_px, FloatRange(*fade_px))

    # Assert
    assert fade == pytest.approx(expected)


def test_render_buildings_close_up_windows_are_not_blurred(
    mock_backend, building_config, window_config, unit_square_footprint
):
    """Windows tens of pixels tall must render sharp even with a big glow set."""
    # Arrange — 40 m from the south wall: a 1.1 m window is ~45 px tall
    window_config.styles["commercial"].lit_fraction = 1.0
    camera = create_camera(
        position=np.array([5.0, -40.0, 3.0]), target=np.array([5.0, 5.0, 3.0]),
        fov_deg=60.0, aspect_ratio=16.0 / 9.0, near=1.0, far=5000.0,
    )
    scene = _make_scene(
        building_config, window_config, [_make_building(unit_square_footprint, 6.0)]
    )
    render_buildings(scene, camera, mock_backend)
    sharp = mock_backend.add_linear.call_args[0][0].copy()
    window_config.glow_m = 3.0

    # Act
    render_buildings(scene, camera, mock_backend)

    # Assert
    np.testing.assert_array_equal(mock_backend.add_linear.call_args[0][0], sharp)


def test_blur_building_windows_moves_blurred_energy_and_clears_scratch(
    window_test_building, near_view_and_proj
):
    # Arrange — one bright pixel inside the building's screen box
    view_matrix, proj_matrix = near_view_and_proj
    scratch = np.zeros((1080, 1920, 3), dtype=np.float32)
    scratch[540, 960] = 9.0
    window_buffer = np.zeros_like(scratch)

    # Act
    _blur_building_windows(
        window_test_building, view_matrix, proj_matrix, 1920, 1080, 1.0, scratch, window_buffer,
    )

    # Assert — a 3x3 box of 1.0, energy conserved, scratch emptied
    np.testing.assert_allclose(window_buffer[539:542, 959:962], 1.0)
    assert window_buffer.sum() == pytest.approx(27.0)
    assert not scratch.any()


def test_render_buildings_glow_spreads_windows_without_changing_energy(
    overhead_camera, mock_backend, building_config, window_config, unit_square_footprint
):
    # Arrange
    window_config.styles["commercial"].lit_fraction = 1.0
    scene = _make_scene(
        building_config, window_config, [_make_building(unit_square_footprint, 6.0)]
    )

    # Act
    render_buildings(scene, overhead_camera, mock_backend)
    sharp = mock_backend.add_linear.call_args[0][0].copy()
    window_config.glow_m = 3.0
    render_buildings(scene, overhead_camera, mock_backend)
    glowing = mock_backend.add_linear.call_args[0][0]

    # Assert
    assert np.count_nonzero(glowing.sum(axis=2)) > np.count_nonzero(sharp.sum(axis=2))
    assert glowing.sum() == pytest.approx(sharp.sum(), rel=1e-4)


# ---------------------------------------------------------------------------
# get_lit_windows — the tune scene's window list
# ---------------------------------------------------------------------------

def test_get_lit_windows_lit_fraction_one_returns_every_cell_on_every_wall(
    window_test_building, window_config
):
    """Unlike the window pass, tune draws all walls, so every wall's cells count."""
    # Arrange
    window_config.styles["commercial"].lit_fraction = 1.0
    table = _get_table(window_test_building, window_config)
    expected = sum(
        len(build_window_grid(wall.p0, wall.p1, wall.normal, table, 0))
        for wall in get_all_walls(window_test_building)
    )

    # Act
    windows = get_lit_windows(window_test_building, window_config)

    # Assert — 4 walls x 1 row x 3 columns
    assert len(windows) == expected == 12


def test_get_lit_windows_lit_fraction_zero_returns_none(window_test_building, window_config):
    # Arrange
    window_config.styles["commercial"].lit_fraction = 0.0

    # Act
    windows = get_lit_windows(window_test_building, window_config)

    # Assert
    assert windows == []


# ---------------------------------------------------------------------------
# _project_window — behind-camera rejection
# ---------------------------------------------------------------------------

def test_project_window_returns_none_when_corner_is_behind_camera(near_view_and_proj):
    # Arrange — a window with one corner far behind the camera
    view_matrix, proj_matrix = near_view_and_proj
    corners = [
        np.array([5.0, 0.0, 2.6]),
        np.array([6.0, 0.0, 2.6]),
        np.array([6.0, -500.0, 3.7]),
        np.array([5.0, 0.0, 3.7]),
    ]

    # Act
    result = _project_window(corners, view_matrix, proj_matrix, 1920, 1080)

    # Assert
    assert result is None
