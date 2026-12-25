# Radical
"""GPU city renderer behavior (skipped without a wgpu adapter)."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

pytest.importorskip("wgpu")

import wgpu

from streets_at_night.camera.camera import Camera
from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import FloatRange, KelvinRange, SceneConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.gpu import city_renderer, window_glow
from streets_at_night.gpu.city_frame import STAR_FLOATS
from streets_at_night.gpu.gpu_scene import SPRITE_FLOATS, pack_pool_lights, webgpu_view_projection
from streets_at_night.gpu.haze_buffers import HAZE_TILE_PX, build_haze_tiles
from streets_at_night.gpu.light_table import CITY_POOL_FLOATS
from streets_at_night.models.building import Building
from streets_at_night.models.illumination import (
    BeamIllumination,
    ConeIllumination,
    DirectionalConeIllumination,
)
from streets_at_night.models.light_source import LightSource, LightTag
from streets_at_night.models.road_segment import BridgeSpan, RoadSegment
from streets_at_night.models.road_types import RoadType
from streets_at_night.models.terrain import Terrain
from streets_at_night.rendering.building_light import SurfacePoints, get_caught_light
from streets_at_night.rendering.building_pass import _get_window_linear_color
from streets_at_night.rendering.illumination_pass import _apply_soft_knee
from streets_at_night.rendering.window_table import (
    BuildingKeys,
    build_window_table,
    get_wall_columns,
    get_window_draws,
)

try:
    from streets_at_night.gpu.city_view import CityView
    from streets_at_night.gpu.renderer import get_device

    _DEVICE = get_device()
except Exception:  # noqa: BLE001 — any adapter failure means no GPU here
    _DEVICE = None

pytestmark = pytest.mark.skipif(_DEVICE is None, reason="no wgpu adapter")

_SIZE = (320, 240)

# Flat ground at 0 m around every test scene.
_FLAT = Terrain.flat((-3000.0, -3000.0), 6000.0)


@pytest.fixture
def config() -> SceneConfig:
    """Defaults with atmosphere, stars, vignette, and both window glows off, and a
    commercial window style with no randomness in size or color."""
    cfg = dataclass_from_dict(SceneConfig, DEFAULTS)
    cfg.atmosphere.haze_enabled = False
    cfg.atmosphere.horizon_glow_width_px = 0
    cfg.atmosphere.vignette_strength = 0.0
    cfg.stars.stars_enabled = False
    cfg.windows.glow_m = 0.0
    cfg.windows.wall_glow = 0.0
    cfg.relief.outline = cfg.relief.side_shading = 0.0
    cfg.windows.extinction_strength = 0.0
    style = cfg.windows.styles["commercial"]
    for name, value in (
        ("floor_height_m", 3.2), ("width_m", 1.4), ("height_m", 1.1), ("pitch_m", 2.4),
        ("side_margin_m", 0.8), ("sill_margin_m", 0.9), ("roof_margin_m", 0.6),
    ):
        setattr(style, name, FloatRange(value, value))
    style.color_temp_k = KelvinRange(4000.0, 4000.0)
    style.floor_grouping = False
    return cfg


@pytest.fixture
def camera() -> Camera:
    """Camera south of a building at the origin, looking at its south wall."""
    return Camera(
        position=np.array([5.0, -60.0, 40.0]), target=np.array([5.0, 5.0, 5.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=2000.0,
    )


def _scene(camera, lights, side=10.0, height=12.0, roads=()):
    building = Building(
        footprint=np.array([[0.0, 0.0], [side, 0.0], [side, side], [0.0, side]]),
        height=height, building_kind="retail", window_seed=7, zone_class="commercial",
    )
    return SimpleNamespace(
        road_segments=list(roads), dark_zones=[], commercial_zones=[], residential_zones=[],
        buildings=[building], lights=lights, car_pairs=[], camera=camera,
        traffic=None,
    )


def _pixel(camera, point):
    clip = webgpu_view_projection(camera).astype(np.float64) @ np.array([*point, 1.0])
    ndc = clip[:3] / clip[3]
    return int((1.0 - ndc[1]) * 0.5 * _SIZE[1]), int((ndc[0] + 1.0) * 0.5 * _SIZE[0])


def _render(config, camera, lights, terrain=_FLAT, roads=()):
    view = CityView(_scene(camera, lights, roads=roads), config, "rgba8unorm", terrain,
                    device=_DEVICE)
    return view.render_image(camera, _SIZE).astype(np.int32)


def _raise(camera, dz):
    """The same camera moved up by dz meters."""
    return Camera(
        position=camera.position + np.array([0.0, 0.0, dz]),
        target=camera.target + np.array([0.0, 0.0, dz]),
        fov_deg=camera.fov_deg, aspect_ratio=camera.aspect_ratio, near=camera.near,
        far=camera.far,
    )


def _pool_light():
    # A highway streetlight above the building: the light table re-derives
    # height (clamped into the pool's range), brightness, and beam from config.
    return LightSource(
        position=np.array([5.0, 5.0, 40.0]), color=(255, 200, 120), brightness=1.0,
        size=0.0, glow_radius=0.0, illumination_intensity=1.0,
        illumination=BeamIllumination(150.0), tag=LightTag("streetlight", "highway", 0),
    )


def test_pool_lights_only_the_ground_at_reflectance_0(config, camera):
    # Arrange — glow off so only the ground pool differs
    config.buildings.reflectance = 0.0
    config.windows.styles["commercial"].lit_fraction = 0.0
    config.atmosphere.glow_max_alpha = 0
    config.lights.streetlights.highway[0].profile.brightness_max = 1.0
    config.lights.streetlights.highway[0].profile.brightness_min = 1.0
    dark = _render(config, camera, [])

    # Act
    lit = _render(config, camera, [_pool_light()])

    # Assert — ground beside the building brightens, the roof stays as it was
    ground = _pixel(camera, (5.0, -20.0, 0.0))
    roof = _pixel(camera, (5.0, 5.0, 12.0))
    assert lit[ground].sum() > dark[ground].sum() + 10
    assert np.abs(lit[roof] - dark[roof]).max() <= 1


def test_lights_upload_only_when_they_change(config, camera):
    # Arrange
    view = CityView(_scene(camera, [_pool_light()]), config, "rgba8unorm", _FLAT, device=_DEVICE)

    # Act
    with mock.patch.object(
        view._renderer, "set_lights", autospec=True, side_effect=view._renderer.set_lights
    ) as mock_set_lights:
        view.render_image(camera, _SIZE)
        view.render_image(camera, _SIZE)
        still = mock_set_lights.call_count
        view.render_image(_raise(camera, 10.0), _SIZE)
        moved = mock_set_lights.call_count
        view.refresh_lights()
        view.render_image(_raise(camera, 10.0), _SIZE)

    # Assert
    assert (still, moved, mock_set_lights.call_count) == (1, 2, 3)


def test_windows_light_only_window_cells(config, camera):
    # Arrange — every window lit, bright
    style = config.windows.styles["commercial"]
    style.lit_fraction = 0.0
    off = _render(config, camera, [])
    style.lit_fraction = 1.0
    style.brightness = FloatRange(2.0, 2.0)

    # Act
    on = _render(config, camera, [])

    # Assert — a window center on the south wall lights; the corner margin doesn't
    floor_h, sill, roof, side, pitch = 3.2, 0.9, 0.6, 0.8, 2.4
    usable = 12.0 - roof - sill
    rows = int(usable // floor_h)
    z = sill + (usable - rows * floor_h) / 2 + floor_h * 0.5
    usable_w = 10.0 - 2 * side
    cols = int(usable_w // pitch)
    u = side + (usable_w - cols * pitch) / 2 + pitch * 0.5
    window_px = _pixel(camera, (u, 0.0, z))
    margin_px = _pixel(camera, (0.1, 0.0, 11.9))
    assert on[window_px].sum() > off[window_px].sum() + 30
    assert np.abs(on[margin_px] - off[margin_px]).max() <= 1


def test_window_glow_fades_out_for_windows_big_on_screen(config):
    """Close up, windows render sharp; the same view with no fade blurs them."""
    # Arrange — ~20 m from the wall, so windows are ~11 px tall
    config.windows.styles["commercial"].lit_fraction = 1.0
    config.windows.glow_m = 3.0
    camera = Camera(
        position=np.array([5.0, -20.0, 4.0]), target=np.array([5.0, 5.0, 4.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=2000.0,
    )
    config.windows.glow_fade_px = FloatRange(100.0, 200.0)
    always_glow = _render(config, camera, [])
    config.windows.glow_fade_px = FloatRange(2.0, 4.0)

    # Act
    faded = _render(config, camera, [])
    config.windows.glow_m = 0.0
    sharp = _render(config, camera, [])

    # Assert
    assert np.abs(faded - sharp).max() <= 1
    assert np.abs(always_glow - sharp).max() > 10


def test_scene_on_a_plateau_renders_like_flat_ground(config, camera):
    """Lifting the ground, the scene and the camera by the same 300 m changes nothing:
    buildings, windows, light positions and pools all follow the ground."""
    # Arrange
    config.windows.styles["commercial"].lit_fraction = 1.0
    plateau = Terrain((-3000.0, -3000.0), 6000.0, np.full((2, 2), 300.0, dtype=np.float32))
    flat = _render(config, camera, [_pool_light()])

    # Act
    raised = _render(config, _raise(camera, 300.0), [_pool_light()], terrain=plateau)

    # Assert
    diff = np.abs(raised - flat).max(axis=2)
    assert flat.max() > 50
    assert (diff <= 2).mean() > 0.999


def test_road_is_painted_on_sloped_ground(config):
    """A road across a slope shows on the slope's surface, not at 0 m."""
    # Arrange — ground rising 0.2 m per meter north; a bright road along y = 100
    config.roads.export.major_road.color = "#ffffff"
    heights = np.array([[0.0, 0.0], [1200.0, 1200.0]], dtype=np.float32)
    slope = Terrain((-3000.0, -3000.0), 6000.0, heights)
    ground_z = float(slope.get_heights(np.array([[0.0, 100.0]]))[0])
    road = RoadSegment(geometry=np.array([[-200.0, 100.0, 0.0], [200.0, 100.0, 0.0]]),
                       road_type=RoadType.MAJOR_ROAD, width=10.0)
    camera = Camera(
        position=np.array([0.0, -100.0, ground_z + 150.0]), target=np.array([0.0, 100.0, ground_z]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=1.0, far=5000.0,
    )

    # Act
    image = _render(config, camera, [], terrain=slope, roads=[road])

    # Assert
    on_road = _pixel(camera, (-60.0, 100.0, ground_z))
    off_road = _pixel(camera, (-60.0, 130.0, float(slope.get_heights(np.array([[-60.0, 130.0]]))[0])))
    assert image[on_road].min() > 150
    assert image[off_road].max() < 30


def test_pool_lights_sloped_ground(config):
    """The decal box reaches the ground across a pool on a slope."""
    # Arrange — ground rising 0.3 m per meter east; the light stands at x = 0
    config.atmosphere.glow_max_alpha = 0
    config.lights.streetlights.highway[0].profile.brightness_min = 1.0
    config.lights.streetlights.highway[0].profile.brightness_max = 1.0
    heights = np.array([[-900.0, 900.0], [-900.0, 900.0]], dtype=np.float32)
    slope = Terrain((-3000.0, -3000.0), 6000.0, heights)
    light = _pool_light()
    light.position = np.array([-200.0, -200.0, 40.0])
    edge = np.array([[-200.0 + 15.0, -200.0]])
    edge_z = float(slope.get_heights(edge)[0])
    camera = Camera(
        position=np.array([-200.0, -320.0, edge_z + 80.0]), target=np.array([-200.0, -200.0, edge_z]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=1.0, far=5000.0,
    )
    dark = _render(config, camera, [], terrain=slope)

    # Act
    lit = _render(config, camera, [light], terrain=slope)

    # Assert — 15 m uphill of the pole, inside its pool, the ground brightens
    pixel = _pixel(camera, (*edge[0], edge_z))
    assert lit[pixel].sum() > dark[pixel].sum() + 10


def _get_spread(count, spacing, reach):
    """(count, count) share of each cell's light that lands on each other cell."""
    away = 2.0 * np.arange(-200, 201) * spacing / reach
    weights = np.exp(-0.5 * away**2)
    steps = np.subtract.outer(np.arange(count), np.arange(count))
    return weights[steps + 200] / weights.sum()


def _unpack_light(packed):
    """(N, 3) linear light of city_windows.wgsl's pack_light."""
    parts = np.stack([packed >> shift & 511 for shift in (0, 9, 18)], axis=1)
    return parts * np.exp2((packed >> 27).astype(np.float64) - 24.0)[:, None]


def test_window_glow_matches_numpy(config, camera):
    """Every stored cell is the light of the wall's lit windows, spread as a gaussian."""
    # Arrange: a wall big enough for the light to fade across it
    style = config.windows.styles["commercial"]
    style.lit_fraction, style.brightness = 0.4, FloatRange(0.3, 1.0)
    config.windows.wall_glow, config.windows.wall_glow_reach_m = 1.0, 6.0
    scene = _scene(camera, [], side=39.0, height=30.0)
    table = build_window_table(BuildingKeys.from_buildings(scene.buildings), config.windows)
    rows, (cols, _) = int(table.rows[0]), get_wall_columns(table, 0, 39.0)
    row, col = (axis.ravel() for axis in np.mgrid[:rows, :cols])
    share = float(table.width[0] * table.height[0] / (table.pitch[0] * table.floor_height[0]))
    color = np.array(_get_window_linear_color(4000.0, float(table.saturation[0])))
    across = _get_spread(cols, float(table.pitch[0]), 6.0)
    up = _get_spread(rows, float(table.floor_height[0]), 6.0)
    expected = []
    for edge in range(4):
        draws = get_window_draws(table, 0, edge, row, col)
        light = np.where(draws.lit, draws.brightness, 0.0).reshape(rows, cols)
        expected.append(share * (up @ light @ across).ravel())
    view = CityView(scene, config, "rgba8unorm", _FLAT, device=_DEVICE)

    # Act
    view.render_image(camera, _SIZE)

    # Assert
    packed = np.frombuffer(
        _DEVICE.queue.read_buffer(view._renderer._window_glow.cells), dtype=np.uint32)
    expected = np.concatenate(expected)
    assert expected.max() > 3.0 * expected.min()
    np.testing.assert_allclose(
        _unpack_light(packed), expected[:, None] * color, rtol=0.02, atol=1e-5)


def test_window_glow_lights_the_wall_between_windows(config, camera):
    # Arrange: every window lit
    config.windows.styles["commercial"].lit_fraction = 1.0
    config.windows.wall_glow_reach_m = 10.0
    view = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)
    blank = _pixel(camera, (0.4, 0.0, 6.0))  # in the wall's side margin

    # Act
    levels = []
    for config.windows.wall_glow in (0.0, 0.5, 2.0):
        levels.append(int(view.render_image(camera, _SIZE)[blank].astype(int).sum()))

    # Assert
    assert levels[0] < 40
    assert levels[0] + 30 < levels[1] < levels[2] - 30


def test_window_glow_is_worked_out_once_per_window_setup(config, camera, monkeypatch):
    """Not for a camera move or a new strength; again for the windows or the reach."""
    # Arrange
    runs = []
    count_cells = window_glow.get_first_cells
    monkeypatch.setattr(
        window_glow, "get_first_cells", lambda *args: runs.append(1) or count_cells(*args))
    windows = config.windows
    windows.wall_glow = 0.0
    view = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)
    moved = Camera(
        position=camera.position + 5.0, target=camera.target, fov_deg=60.0,
        aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=2000.0,
    )

    def render_and_count(at=camera):
        view.render_image(at, _SIZE)
        return len(runs)

    # Act
    counts = [render_and_count()]
    windows.wall_glow = 1.0
    counts += [render_and_count(), render_and_count(moved)]
    windows.wall_glow = 2.0
    counts.append(render_and_count())
    windows.wall_glow_reach_m += 5.0
    counts.append(render_and_count())
    windows.styles["commercial"].lit_fraction = 0.9
    view.refresh_windows()
    counts.append(render_and_count())

    # Assert
    assert counts == [0, 1, 1, 1, 2, 3]


@pytest.fixture
def bridge_view(config, valley_bridge):
    """The valley bridge moved clear of the test building, and a camera above it.

    Returns:
        tuple: (roads, camera, point on the deck, point on the valley floor
        straight below it, which the deck doesn't hide from this camera).
    """
    config.terrain.enabled = True
    config.windows.styles["commercial"].lit_fraction = 0.0
    config.atmosphere.glow_max_alpha = 0
    profile = config.lights.streetlights.highway[0].profile
    profile.brightness_min = profile.brightness_max = 1.0
    valley_bridge[0].geometry[:, 1] = -100.0
    camera = Camera(
        position=np.array([0.0, -190.0, 160.0]), target=np.array([0.0, -100.0, 90.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=1.0, far=5000.0,
    )
    return valley_bridge, camera, (4.0, -100.0, 100.0), (4.0, -100.0, 71.2)


def _valley_light(road):
    """A highway streetlight at the middle of the valley bridge, on a road (-1: none)."""
    light = _pool_light()
    light.position = np.array([0.0, -100.0, 13.0])
    light.tag = LightTag("streetlight", "highway", 0, road=road)
    return light


def test_bridge_is_drawn_over_the_valley_and_not_on_its_floor(
    config, bridge_view, valley_terrain
):
    """The road shows at deck height; the ground under it has no road on it."""
    # Arrange
    roads, camera, on_deck, on_floor = bridge_view
    config.roads.export.highway.color = "#ffffff"

    # Act
    image = _render(config, camera, [], terrain=valley_terrain, roads=roads)

    # Assert
    assert image[_pixel(camera, on_deck)].min() > 150
    assert image[_pixel(camera, on_floor)].max() < 30


@pytest.mark.parametrize("road, lit_point, dark_point", [(0, 2, 3), (-1, 3, 2)])
def test_pool_lands_only_on_the_surface_its_light_stands_on(
    config, bridge_view, valley_terrain, road, lit_point, dark_point
):
    """A bridge's light leaves the valley floor dark, and one below leaves the deck dark."""
    # Arrange
    roads, camera = bridge_view[:2]
    lit_pixel = _pixel(camera, bridge_view[lit_point])
    dark_pixel = _pixel(camera, bridge_view[dark_point])
    before = _render(config, camera, [], terrain=valley_terrain, roads=roads)

    # Act
    after = _render(config, camera, [_valley_light(road)], terrain=valley_terrain, roads=roads)

    # Assert
    assert after[lit_pixel].sum() > before[lit_pixel].sum() + 10
    assert np.abs(after[dark_pixel] - before[dark_pixel]).max() <= 1


@pytest.fixture
def approach_wall(config):
    """The south wall of an approach climbing to a bridge, seen from the south.

    The road runs along y = -100 on flat ground, 10 m wide, and bridges a road at
    x = 0. At the points tested, x = -45, its top is 4.4 m up.

    Returns:
        callable: Light added at each named point by a streetlight at an (x, y),
        on a road (-1: on the ground), as summed 8-bit values.
    """
    config.terrain.enabled = True
    config.windows.styles["commercial"].lit_fraction = 0.0
    config.atmosphere.glow_max_alpha = 0
    profile = config.lights.streetlights.highway[0].profile
    profile.brightness_min = profile.brightness_max = 1.0
    roads = [
        RoadSegment(
            geometry=np.array([[x, -100.0, 0.0] for x in (-500.0, -25.0, 25.0, 500.0)]),
            road_type=RoadType.HIGHWAY, width=10.0, bridge_spans=(BridgeSpan(1, 2, 1),)),
        RoadSegment(geometry=np.array([[0.0, -300.0, 0.0], [0.0, -50.0, 0.0]]),
                    road_type=RoadType.HIGHWAY, width=10.0),
    ]
    camera = Camera(
        position=np.array([-45.0, -160.0, 22.0]), target=np.array([-45.0, -100.0, 2.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=1.0, far=5000.0,
    )
    points = {
        "ground": (-45.0, -106.0, 0.0), "foot": (-45.0, -105.0, 0.5),
        "middle": (-45.0, -105.0, 2.2), "top": (-45.0, -105.0, 3.9),
        "building": (5.0, 0.0, 2.0), "building ground": (5.0, -3.0, 0.0),
    }
    dark = _render(config, camera, [], roads=roads)

    def get_added_light(xy, road=-1):
        light = _pool_light()
        light.position = np.array([*xy, 13.0])
        light.tag = LightTag("streetlight", "highway", 0, road=road)
        added = _render(config, camera, [light], roads=roads) - dark
        return {name: added[_pixel(camera, point)].sum() for name, point in points.items()}

    return get_added_light


def test_approach_wall_catches_a_fading_share_of_a_light_in_front(approach_wall):
    """The wall is lit less than the ground at its foot, and less further up."""
    # Act
    added = approach_wall((-45.0, -112.0))

    # Assert
    assert added["ground"] > added["foot"] + 30
    assert added["foot"] > added["middle"] > added["top"] > 0


def test_approach_wall_stays_dark_for_a_light_behind_it(approach_wall):
    """A light on the ground across the road doesn't shine through."""
    # Act
    added = approach_wall((-45.0, -88.0))

    # Assert — its pool does reach past the wall
    assert added["ground"] > 30
    assert added["foot"] == added["middle"] == added["top"] == 0


def test_light_on_the_approach_spills_over_the_edge_only(approach_wall):
    """The road's own light reaches the top of the wall but not its foot."""
    # Act
    added = approach_wall((-45.0, -100.0), road=0)

    # Assert
    assert added["top"] > 5
    assert added["foot"] == added["ground"] == 0


@pytest.mark.parametrize("reflectance", [0.0, 0.4])
def test_reflectance_lights_buildings_and_leaves_approach_walls_alone(
    approach_wall, config, reflectance
):
    """Bridges and approaches keep their own share, whatever buildings catch."""
    # Arrange
    config.buildings.reflectance = 0.0
    wall_before = approach_wall((-45.0, -112.0))
    config.buildings.reflectance = reflectance

    # Act
    wall_after = approach_wall((-45.0, -112.0))
    added = approach_wall((5.0, -8.0))

    # Assert
    assert added["building ground"] > 30
    assert (added["building"] > 10) == (reflectance > 0.0)
    assert all(abs(wall_after[name] - wall_before[name]) <= 3 for name in wall_before)


def _render_pools(config, camera, lights, pole_ground=0.0, raised=0.0):
    """Render the test building under the given lights, untouched by the light table.

    Args:
        config (SceneConfig): Working config.
        camera (Camera): Render camera.
        lights (list[LightSource]): Lights, their heights above what they stand on.
        pole_ground (float): Height of what they stand on; the building stands at 0 m.
        raised (float): Its raised share: 0 for ground, 1 for a deck.

    Returns:
        np.ndarray: (H, W, 3) linear image.
    """
    view = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)
    inputs = view._inputs(camera, _SIZE, True)
    pools = np.zeros((len(lights), CITY_POOL_FLOATS), dtype=np.float32)
    if lights:
        pools[:, :-1] = pack_pool_lights(lights, camera, config)
        pools[:, 2] += pole_ground
        pools[:, 14:17] = pole_ground, 30.0, raised
    view._renderer.set_lights(
        pools, np.zeros((0, SPRITE_FLOATS), np.float32), np.zeros((0, STAR_FLOATS), np.float32)
    )
    image = view._renderer.render_offscreen(*inputs, size=_SIZE)
    return _srgb_to_linear(image.astype(np.float64))


def _get_face_points(camera, on_roof):
    """Where the test building's south wall or roof is seen at each pixel center.

    Args:
        camera (Camera): Render camera.
        on_roof (bool): The roof at 12 m, else the wall at y = 0.

    Returns:
        tuple[np.ndarray, np.ndarray]: (H, W, 3) points, and (H, W) True where
        they're at least 0.3 m inside the face.
    """
    inverse = np.linalg.inv(webgpu_view_projection(camera).astype(np.float64))
    cols, rows = np.meshgrid(np.arange(_SIZE[0]) + 0.5, np.arange(_SIZE[1]) + 0.5)
    ndc = np.stack([cols / _SIZE[0] * 2 - 1, 1 - rows / _SIZE[1] * 2,
                    np.full_like(cols, 0.5), np.ones_like(cols)], axis=-1)
    far = ndc @ inverse.T
    rays = far[..., :3] / far[..., 3:] - camera.position
    axis, level = (2, 12.0) if on_roof else (1, 0.0)
    points = camera.position + rays * ((level - camera.position[axis]) / rays[..., axis])[..., None]
    other = 1 if on_roof else 2
    inside = (np.abs(points[..., 0] - 5.0) < 4.7) & (points[..., other] > 0.3)
    return points, inside & (points[..., other] < (9.7 if on_roof else 11.7))


@pytest.mark.parametrize("road", [(), ((0.6, 0.8), 1.6, (0.5, 1.0))], ids=["round", "stretched"])
@pytest.mark.parametrize("on_roof, front_pole", [
    (False, (3.0, -7.0, 9.0)), (False, (3.0, -14.0, 7.0)), (True, (3.0, -7.0, 9.0)),
])
def test_building_light_matches_the_cpu_render(config, camera, on_roof, front_pole, road):
    """The WGSL and numpy versions light the same wall and roof by the same amount."""
    # Arrange — a pole in front, nearer than it is tall or twice as far; one over the
    # roof, a car and a sign facing the wall
    config.buildings.reflectance = 0.8
    config.windows.styles["commercial"].lit_fraction = 0.0
    config.grade.tonemap = "clip"
    config.grade.exposure = 0.0
    lights = [
        LightSource(position=np.array(position), color=(255, 200, 120), brightness=0.8, size=0.0,
                    glow_radius=0.0, illumination_intensity=0.8, illumination=model)
        for position, model in (
            (front_pole, BeamIllumination(140.0, 0.4, 2.0, *road)),
            ((7.0, 6.0, 17.0), BeamIllumination(120.0, 1.0, 1.0, *road)),
            ((6.0, -9.0, 0.7), DirectionalConeIllumination((0.0, 1.0), 25.0, 40.0, 1.5, 0.3)),
            ((2.0, -1.0, 3.0), ConeIllumination(12.0, 1.5, 0.3)),
        )
    ]
    grid, inside = _get_face_points(camera, on_roof)
    count = int(inside.sum())
    normal = (0.0, 0.0) if on_roof else (0.0, -1.0)
    points = SurfacePoints(
        grid[inside].astype(np.float32), np.tile(np.float32(normal), (count, 1)),
        np.full(count, on_roof))
    scene = SimpleNamespace(lights=lights, config=config)

    # Act
    gpu = _render_pools(config, camera, lights) - _render_pools(config, camera, [])
    knee = config.lights.illumination
    cpu = _apply_soft_knee(
        0.8 * get_caught_light(points, scene, camera), knee.knee_start, knee.knee_max)

    # Assert — within the 8-bit image's rounding
    assert count > 300
    assert cpu.max() > 0.05
    np.testing.assert_allclose(gpu[inside], cpu, atol=0.008)


@pytest.fixture
def get_building_light(config, camera):
    """A function giving the light one 8 m pole adds at a point of the test building.

    Takes the pole's (x, y), the point, what the pole stands on (height, raised
    share) and its beam angle; returns the brightest channel, linear.
    """
    config.buildings.reflectance = 1.0
    config.windows.styles["commercial"].lit_fraction = 0.0
    dark = _render_pools(config, camera, [])

    def get_light(xy, point, pole_ground=0.0, raised=0.0, beam=140.0):
        light = LightSource(
            position=np.array([*xy, 8.0]), color=(255, 200, 120), brightness=1.0, size=0.0,
            glow_radius=0.0, illumination_intensity=1.0, illumination=BeamIllumination(beam))
        added = _render_pools(config, camera, [light], pole_ground, raised) - dark
        return added[_pixel(camera, point)].max()

    return get_light


def test_roof_below_the_poles_ground_fades_out_inside_the_pool(get_building_light):
    """The pool must not outgrow its box there, which would cut it off in a hard line."""
    # Arrange — ground 10 m above the 12 m roof; a 50 degree beam reaches 3.7 m
    arrangement = {"pole_ground": 22.0, "beam": 50.0}

    # Act
    middle = get_building_light((5.0, 5.0), (5.0, 5.0, 12.0), **arrangement)
    edge = get_building_light((5.0, 5.0), (8.6, 5.0, 12.0), **arrangement)

    # Assert
    assert middle > 0.1
    assert edge < 0.02 * middle


@pytest.mark.parametrize("deck, raised, is_lit", [(12.0, 1.0, True), (20.0, 1.0, False),
                                                  (20.0, 0.0, True)])
def test_roof_far_below_a_deck_gets_none_of_its_light(get_building_light, deck, raised, is_lit):
    """A deck's light reaches a roof level with it, not one it stands high above."""
    # Act
    added = get_building_light((5.0, 5.0), (5.0, 5.0, 12.0), deck, raised)

    # Assert
    assert (added > 0.05) if is_lit else (added == 0.0)


def test_wall_far_below_a_deck_gets_none_of_its_light(get_building_light):
    """A deck's light reaches the wall beside it, not the foot far below."""
    # Act
    beside = get_building_light((5.0, -7.0), (5.0, 0.0, 10.5), 10.0, 1.0)
    foot = get_building_light((5.0, -7.0), (5.0, 0.0, 3.0), 10.0, 1.0)

    # Assert
    assert beside > 0.05
    assert foot == 0.0


def test_lit_windows_keep_their_light_on_a_lit_wall(config, camera):
    """Light on the wall adds to its windows, glow included, and never dims them."""
    # Arrange
    style = config.windows.styles["commercial"]
    style.lit_fraction, style.brightness = 1.0, FloatRange(0.3, 0.3)
    config.windows.glow_m = 0.6
    light = _pool_light()
    light.position = np.array([5.0, -7.0, 9.0])
    config.buildings.reflectance = 0.0
    before = _render_pools(config, camera, [light])
    config.buildings.reflectance = 0.8

    # Act
    after = _render_pools(config, camera, [light])

    # Assert
    _, wall = _get_face_points(camera, on_roof=False)
    assert before[wall].max() > 0.2
    assert (after[wall] - before[wall]).max() > 0.02
    assert (after - before).min() >= 0.0


def test_building_light_shows_with_the_camera_beside_the_light(config):
    """The camera can stand inside a light's box, which must not switch it off."""
    # Arrange — 5 m up and 9 m from the wall, 2 m from the pole
    config.windows.styles["commercial"].lit_fraction = 0.0
    camera = Camera(
        position=np.array([5.0, -9.0, 5.0]), target=np.array([5.0, 0.0, 1.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=2000.0,
    )
    light = _pool_light()
    light.position = np.array([5.0, -7.0, 9.0])

    # Act
    added = _render_pools(config, camera, [light]) - _render_pools(config, camera, [])

    # Assert
    assert added[_pixel(camera, (5.0, 0.0, 1.0))].max() > 0.02


def test_hill_hides_building_behind_it(config, camera):
    """A ridge between the camera and the building hides its lit windows."""
    # Arrange — a 45 m ridge along y = -30, between the camera (y = -60) and the wall (y = 0)
    style = config.windows.styles["commercial"]
    style.lit_fraction = 1.0
    style.brightness = FloatRange(2.0, 2.0)
    heights = np.zeros((5, 5), dtype=np.float32)
    heights[2, :] = 45.0
    ridge = Terrain((-65.0, -100.0), 35.0, heights)
    open_ground = _render(config, camera, [])

    # Act
    hidden = _render(config, camera, [], terrain=ridge)

    # Assert — the wall's middle is lit on open ground and behind the ridge's dark slope
    wall = _pixel(camera, (5.0, 0.0, 6.0))
    assert open_ground[wall].sum() > 60
    assert hidden[wall].sum() < 15


def test_lamp_on_the_road_never_blinks_as_it_moves(config):
    """The ground around a lamp at road level must not hide it, wherever in a pixel it is."""
    # Arrange: a low view, where one pixel covers meters of road
    camera = Camera(
        position=np.array([0.0, -400.0, 100.0]), target=np.array([0.0, 0.0, 0.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=1.0, far=5000.0,
    )
    dark = _render(config, camera, [])

    def get_light(y):
        lamp = LightSource(
            position=np.array([30.0, y, 0.0]), color=(255, 255, 255), brightness=0.8, size=0.3,
            glow_radius=3.0, illumination_intensity=0.0, tag=LightTag("storefront"),
        )
        row, column = _pixel(camera, (30.0, y, 0.0))
        window = np.s_[row - 2:row + 3, column - 2:column + 3]
        return (_render(config, camera, [lamp])[window] - dark[window]).max()

    # Act
    light = [get_light(y) for y in np.arange(-60.0, -50.0, 0.7)]

    # Assert
    assert min(light) > 0.5 * max(light)


def _low_far_storefronts():
    """Storefront lights 1 m off the ground, 12 to 16 km north of the origin.

    Returns:
        list[LightSource]: 400 lights.
    """
    return [
        LightSource(
            position=np.array([x, y, 1.0]), color=(255, 200, 120), brightness=1.0, size=0.0,
            glow_radius=0.0, illumination_intensity=0.0, tag=LightTag("storefront"),
        )
        for x in np.linspace(-4000.0, 4000.0, 20) for y in np.linspace(12000.0, 16000.0, 20)
    ]


def test_low_far_lights_show_the_same_with_a_1m_near_plane(config):
    """Depth must keep a light 1 m up apart from ground kilometers away, whatever the near plane."""
    # Arrange
    commercial = config.lights.commercial
    commercial.storefront_brightness_min = commercial.storefront_brightness_max = 1.0
    commercial.storefront_illumination_intensity = 0.0
    commercial.storefront_glow_radius = 0.0
    config.atmosphere.falloff_distance = 1e6
    ground = Terrain.flat((-20000.0, -20000.0), 40000.0)
    images = {}

    # Act
    for near in (1.0, 500.0):
        camera = Camera(
            position=np.array([0.0, 0.0, 3000.0]), target=np.array([0.0, 14000.0, 0.0]),
            fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=near, far=20000.0,
        )
        images[near] = _render(config, camera, _low_far_storefronts(), terrain=ground)

    # Assert — the 500 m near plane is the reference: its depth is precise either way
    lit = images[500.0].max(axis=2) > 100
    assert lit.sum() > 300
    np.testing.assert_array_equal(images[1.0].max(axis=2) > 100, lit)


def _srgb_to_linear(image):
    c = image / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def test_high_quality_windows_are_smooth_with_the_same_energy(config):
    # Arrange — a big wall far enough away that windows are under a pixel
    style = config.windows.styles["commercial_highrise"]  # the 60 m test building
    style.lit_fraction = 1.0
    style.brightness = FloatRange(0.3, 0.3)
    style.color_temp_k = KelvinRange(4000.0, 4000.0)
    style.floor_grouping = False
    config.grade.tonemap = "clip"
    camera = Camera(
        position=np.array([30.0, -600.0, 30.0]), target=np.array([30.0, 0.0, 30.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=5000.0,
    )
    view = CityView(_scene(camera, [], side=60.0, height=60.0), config, "rgba8unorm", _FLAT,
                    device=_DEVICE)
    top, left = _pixel(camera, (8.0, 0.0, 52.0))
    bottom, right = _pixel(camera, (52.0, 0.0, 8.0))

    # Act
    low = _srgb_to_linear(view.render_image(camera, _SIZE, high_quality=False).astype(np.float64))
    high = _srgb_to_linear(view.render_image(camera, _SIZE, high_quality=True).astype(np.float64))

    # Assert — same light on average, without the all-or-nothing pixels
    wall = (slice(top, bottom), slice(left, right))
    low_wall = low[wall].sum(axis=2)
    high_wall = high[wall].sum(axis=2)
    assert high_wall.mean() == pytest.approx(low_wall.mean(), rel=0.3)
    assert high_wall.std() < 0.5 * low_wall.std()


def _far_streetlights():
    """225 highway streetlights in a grid around the origin, about 44 m apart.

    Returns:
        list[LightSource]: The lights; the light table re-derives their height,
        brightness and glow from the config.
    """
    offsets = (np.arange(15) - 7) * 43.7
    return [
        LightSource(
            position=np.array([x, y, 13.0]), color=(255, 200, 120), brightness=1.0,
            size=0.0, glow_radius=0.0, illumination_intensity=0.0,
            illumination=BeamIllumination(150.0), tag=LightTag("streetlight", "highway", 0),
        )
        for x in offsets for y in offsets
    ]


def _draw_live(view, camera, reference_width, shimmer_time=None):
    """Draw a _SIZE frame the way Studio's live view does and read it back.

    Args:
        view (CityView): The view to draw.
        camera (Camera): Render camera.
        reference_width (int | None): Width of the export to match, or None.
        shimmer_time (float | None): Seconds into the shimmer, or None for still lights.

    Returns:
        np.ndarray: (H, W, 3) linear image.
    """
    width, height = _SIZE
    texture = _DEVICE.create_texture(
        size=(width, height, 1), format=wgpu.TextureFormat.rgba8unorm,
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
    )
    view.draw(camera, texture.create_view(), _SIZE, True, reference_width, shimmer_time)
    # 320 px * 4 bytes is already a multiple of the 256-byte row alignment.
    data = _DEVICE.queue.read_texture(
        {"texture": texture, "origin": (0, 0, 0)},
        {"offset": 0, "bytes_per_row": width * 4, "rows_per_image": height},
        (width, height, 1),
    )
    image = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
    return _srgb_to_linear(image.astype(np.float64))


def test_draw_with_reference_width_adds_the_light_the_wide_frame_has(config):
    """Far lamps with 1 px cores, and glows too small to draw at this size, add
    several times the wide frame's light to a small frame; matched, the same."""
    # Arrange — lamps 2.9 km away: cores under a pixel at both sizes, glows
    # 2.3 px in the wide frame and 0.6 px (dropped) in the small one
    profile = config.lights.streetlights.highway[0].profile
    profile.brightness_min = profile.brightness_max = 1.0
    profile.illumination_intensity = 0.0
    profile.glow_radius = 6.0
    config.atmosphere.glow_tail_strength = 0.0
    config.windows.styles["commercial"].lit_fraction = 0.0
    config.grade.tonemap = "clip"
    camera = Camera(
        position=np.array([0.0, -2500.0, 1500.0]), target=np.array([0.0, 0.0, 0.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=1.0, far=10000.0,
    )
    wide_size = (_SIZE[0] * 4, _SIZE[1] * 4)
    dark = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)
    lit = CityView(_scene(camera, _far_streetlights()), config, "rgba8unorm", _FLAT,
                   device=_DEVICE)
    wide = (
        _srgb_to_linear(lit.render_image(camera, wide_size).astype(np.float64)).mean()
        - _srgb_to_linear(dark.render_image(camera, wide_size).astype(np.float64)).mean()
    )
    small_dark = _draw_live(dark, camera, None).mean()

    # Act
    plain = _draw_live(lit, camera, None).mean() - small_dark
    matched = _draw_live(lit, camera, wide_size[0]).mean() - small_dark

    # Assert
    assert plain > 3.0 * wide
    assert matched == pytest.approx(wide, rel=0.1)


def _get_centroid(image):
    """Brightness-weighted mean (x, y) of an image, in pixels."""
    weight = image.sum(axis=2)
    rows, cols = np.indices(weight.shape)
    return np.array([(cols * weight).sum(), (rows * weight).sum()]) / weight.sum()


@pytest.fixture
def lamp_view(config, camera):
    """One lamp with no pool on a black frame, shimmering fully from 1 m away."""
    profile = config.lights.streetlights.highway[0].profile
    profile.brightness_min = profile.brightness_max = 3.0
    profile.height_min = profile.height_max = 20.0
    profile.illumination_intensity = 0.0
    profile.glow_radius = 0.0
    config.windows.styles["commercial"].lit_fraction = 0.0
    config.grade.tonemap = "clip"
    config.heat_haze.max_distance_m = 1.0
    config.heat_haze.amplitude_px = 18.0
    return CityView(_scene(camera, [_pool_light()]), config, "rgba8unorm", _FLAT, device=_DEVICE)


def test_shimmer_moves_a_light_by_the_layered_noise(config, camera, lamp_view):
    """The shift is minus the summed layers at the light's pixel, as the CPU warp moves it."""
    # Arrange
    time_s = 0.37
    dark = _draw_live(
        CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE), camera, None)
    clip = webgpu_view_projection(camera).astype(np.float64) @ np.array([5.0, 5.0, 20.0, 1.0])
    ndc = clip[:2] / clip[3]
    resolution = _SIZE[0] / 1920.0
    pixel = np.array([(ndc[0] + 1.0) * 0.5 * _SIZE[0], (1.0 - ndc[1]) * 0.5 * _SIZE[1]])
    tiles = build_haze_tiles(config.heat_haze).astype(np.float64)
    noise = np.zeros(2)
    for tile, layer in zip(tiles, config.heat_haze.layers):
        wind = np.array([layer.wind_x_pxs, layer.wind_y_pxs]) * time_s
        # Texel centers sit at half pixels, as the GPU's linear filter reads them.
        x, y = pixel / resolution + wind - 0.5
        col, row = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - col, y - row
        for dy, dx, share in (
            (0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)), (1, 0, (1 - fx) * fy), (1, 1, fx * fy),
        ):
            noise += layer.weight * share * tile[
                (row + dy) % HAZE_TILE_PX, (col + dx) % HAZE_TILE_PX, :2]
    expected = -noise * config.heat_haze.amplitude_px * resolution

    # Act
    still = _get_centroid(_draw_live(lamp_view, camera, None) - dark)
    moved = _get_centroid(_draw_live(lamp_view, camera, None, time_s) - dark)

    # Assert
    assert np.linalg.norm(expected) > 1.0
    np.testing.assert_allclose(moved - still, expected, atol=0.15)


def test_shimmer_at_no_amplitude_is_the_still_image(config, camera, lamp_view):
    # Arrange
    config.heat_haze.amplitude_px = 0.0

    # Act
    still = _draw_live(lamp_view, camera, None)
    shimmering = _draw_live(lamp_view, camera, None, 1.0)

    # Assert
    assert still.max() > 0.5
    np.testing.assert_array_equal(shimmering, still)


def test_vaporwave_sun_stands_behind_the_building_and_off_is_untouched(config):
    # Arrange: level view north, so the horizon crosses the middle of the frame
    camera = Camera(
        position=np.array([5.0, -100.0, 6.0]), target=np.array([5.0, 0.0, 6.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=2000.0,
    )
    config.windows.styles["commercial"].lit_fraction = 0.0
    view = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)
    before = view.render_image(camera, _SIZE)

    # Act
    neon = view.render_image(camera, _SIZE, vibe=config.vibes["vaporwave"]).astype(np.int32)
    after = view.render_image(camera, _SIZE)

    # Assert
    sun = neon[_pixel(camera, (5.0, 0.0, 6.0 + 100.0 * np.tan(np.radians(6.0))))]
    building = neon[_pixel(camera, (5.0, 0.0, 6.0))]
    sky = neon[2, 2]
    assert sun[0] > 200 and sun[0] > sun[2]
    assert building.max() < 130
    assert sky[2] > sky[0] > sky[1]
    np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize(
    "phase, left, right",
    [(0.0, False, False), (0.25, False, True), (0.5, True, True), (0.75, True, False),
     (1.0, False, False)],
    ids=["new", "first_quarter", "full", "last_quarter", "new_again"],
)
def test_moon_is_lit_by_its_phase(config, phase, left, right):
    """It waxes from the right, as seen from the northern hemisphere."""
    # Arrange: a level view north, the moon above the building
    camera = Camera(
        position=np.array([5.0, -100.0, 6.0]), target=np.array([5.0, 0.0, 6.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=2000.0,
    )
    vibe = config.vibes["vaporwave"]
    vibe.is_night = True
    moon = vibe.night.moon
    moon.phase, moon.height_deg, moon.radius_deg, moon.tint = phase, 10.0, 6.0, "#FFFFFF"
    moon.surface = 0.0
    view = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)

    # Act
    image = view.render_image(camera, _SIZE, vibe=vibe)

    # Assert: 3 degrees to either side of its center
    height = 6.0 + 100.0 * np.tan(np.radians(10.0))
    side = 100.0 * np.tan(np.radians(3.0))
    lit = [
        bool(image[_pixel(camera, (5.0 + x, 0.0, height))].min() > 180) for x in (-side, side)]
    assert lit == [left, right]


@pytest.mark.parametrize("surface", [0.0, 0.5], ids=["plain", "half"])
def test_moon_surface_darkens_its_seas_the_right_way_up(config, monkeypatch, surface):
    # Arrange: a full moon in a level view north, with one sea at its upper left
    sea = np.full((64, 64), 255, dtype=np.uint8)
    sea[:32, :32] = 0
    monkeypatch.setattr(city_renderer, "load_moon_mips", lambda: [sea])
    camera = Camera(
        position=np.array([5.0, -100.0, 6.0]), target=np.array([5.0, 0.0, 6.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=2000.0,
    )
    vibe = config.vibes["vaporwave"]
    vibe.is_night = True
    moon = vibe.night.moon
    moon.height_deg, moon.radius_deg, moon.tint, moon.surface = 10.0, 6.0, "#FFFFFF", surface
    view = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)

    # Act
    image = view.render_image(camera, _SIZE, vibe=vibe)

    # Assert: 2.5 degrees left or right of its center, and above or below
    def get_level(right, up):
        height = 6.0 + 100.0 * np.tan(np.radians(10.0 + up))
        return image[_pixel(camera, (5.0 + 100.0 * np.tan(np.radians(right)), 0.0, height))].mean()

    bright = get_level(2.5, 2.5)
    assert bright > 200
    assert get_level(-2.5, 2.5) / bright == pytest.approx(1.0 - surface, abs=0.05)
    assert get_level(-2.5, -2.5) / bright == pytest.approx(1.0, abs=0.05)


def _get_line_columns(image, row, base):
    """Columns of a row at least 20 brighter (red + green + blue) than in base."""
    return np.flatnonzero((image[row].astype(int) - base[row]).sum(axis=1) > 20)


@pytest.mark.parametrize("vibe_name", [None, "vaporwave", "cyberpunk"])
def test_outline_follows_a_buildings_edges_only(config, camera, vibe_name):
    # Arrange: no windows, and no haze to blur the comparison
    config.windows.styles["commercial"].lit_fraction = 0.0
    vibe = config.vibes[vibe_name] if vibe_name else None
    config.relief.color = "#FFFFFF"
    if vibe is not None:
        vibe.lights.outline = "#FFFFFF"
    view = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)

    # Act
    images = []
    for config.relief.outline in (0.0, 1.0):
        images.append(view.render_image(camera, _SIZE, vibe=vibe))

    # Assert: at mid-height the wall gets a line at both ends, nothing between or beside
    row, left = _pixel(camera, (0.0, 0.0, 6.0))
    _, right = _pixel(camera, (10.0, 0.0, 6.0))
    columns = _get_line_columns(images[1], row, images[0])
    assert len(columns) >= 2
    assert np.all((np.abs(columns - left) <= 2) | (np.abs(columns - right) <= 2))
    assert columns.min() <= left + 2 and columns.max() >= right - 2


def test_outline_fades_out_on_a_far_building(config):
    # Arrange: the same building from 60 m and from 1.9 km
    config.relief.color = "#FFFFFF"
    changed = []
    for distance in (60.0, 1900.0):
        camera = Camera(
            position=np.array([5.0, -distance, 40.0]), target=np.array([5.0, 5.0, 5.0]),
            fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=2900.0,
        )
        view = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)

        # Act
        images = []
        for config.relief.outline in (0.0, 1.0):
            images.append(view.render_image(camera, _SIZE).astype(int))
        changed.append(int(np.abs(images[1] - images[0]).max()))

    # Assert
    assert changed[0] > 50
    assert changed[1] < changed[0] / 4


@pytest.mark.parametrize("reflectance", [0.0, 0.4])
def test_side_shading_lightens_the_wall_that_faces_the_sun(config, camera, reflectance):
    """Also with reflectance at 0, when nothing else needs the wall's angle."""
    # Arrange: the wall in view faces south
    config.windows.styles["commercial"].lit_fraction = 0.0
    config.buildings.reflectance = reflectance
    vibe = config.vibes["vaporwave"]
    vibe.is_night, vibe.day.haze.amount = False, 0.0
    view = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)
    wall = _pixel(camera, (5.0, 0.0, 6.0))

    # Act: no shading, the sun behind the building, the sun behind the viewer
    levels = []
    for config.relief.side_shading, vibe.day.sun.side_deg in ((0.0, 0.0), (1.0, 0.0), (1.0, 180.0)):
        levels.append(int(view.render_image(camera, _SIZE, vibe=vibe)[wall].astype(int).sum()))

    # Assert
    plain, away, toward = levels
    assert away < plain - 40
    assert toward > plain + 40


def test_starting_haze_shows_between_near_and_far_buildings(config):
    """It used to build up over 14 km, so a city's own buildings showed none."""
    # Arrange: a wall 2 km off
    camera = Camera(
        position=np.array([5.0, -2000.0, 20.0]), target=np.array([5.0, 0.0, 6.0]),
        fov_deg=3.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=2900.0,
    )
    config.windows.styles["commercial"].lit_fraction = 0.0
    view = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)
    wall = _pixel(camera, (5.0, 0.0, 6.0))

    for vibe in config.vibes.values():
        for vibe.is_night in (False, True):
            haze = vibe.time_of_day.haze

            # Act
            hazy = view.render_image(camera, _SIZE, vibe=vibe)[wall].astype(int)
            haze.amount = 0.0
            clear = view.render_image(camera, _SIZE, vibe=vibe)[wall].astype(int)

            # Assert
            assert np.abs(hazy - clear).sum() > 20


def test_haze_veils_a_low_moon_and_glows_around_it(config):
    # Arrange: a full white moon just over the horizon, in a level view north
    camera = Camera(
        position=np.array([5.0, -100.0, 40.0]), target=np.array([5.0, 0.0, 40.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=2900.0,
    )
    vibe = config.vibes["cyberpunk"]
    vibe.is_night = True
    moon, haze = vibe.night.moon, vibe.night.haze
    moon.height_deg, moon.radius_deg, moon.phase, moon.surface = 7.0, 6.0, 0.5, 0.0
    moon.tint, moon.glow_color, moon.glow = "#FFFFFF", "#FF0000", 1.0
    haze.amount, haze.distance_km = 1.0, 1.0
    view = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)

    # Act
    images = []
    for haze.disc_share in (0.0, 1.0):
        images.append(view.render_image(camera, _SIZE, vibe=vibe).astype(np.int32))

    # Assert: the moon's green fades, most at its foot; sky and ground beside it turn red
    def get_change(right, up, channel):
        point = [5.0 + 100.0 * np.tan(np.radians(right)), 0.0, 40.0 + 100.0 * np.tan(np.radians(up))]
        return int((images[1] - images[0])[_pixel(camera, point)][channel])

    assert get_change(0.0, 2.0, 1) < get_change(0.0, 12.0, 1) - 40 < 0
    assert get_change(15.0, 1.0, 0) > 30
    assert get_change(8.0, -4.0, 0) > 15


def test_cyberpunk_night_paints_lit_windows(config):
    # Arrange: the same view, once without neon windows
    camera = Camera(
        position=np.array([5.0, -40.0, 6.0]), target=np.array([5.0, 0.0, 6.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=2000.0,
    )
    config.windows.styles["commercial"].lit_fraction = 1.0
    config.vibes["cyberpunk"].windows.share = 1.0
    for name in ("first", "second", "third", "fourth"):
        setattr(config.vibes["cyberpunk"].windows, name, "#FF0000")
    view = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)

    # Act
    painted = view.render_image(camera, _SIZE, vibe=config.vibes["cyberpunk"]).astype(np.int32)
    config.vibes["cyberpunk"].windows.share = 0.0
    plain = view.render_image(camera, _SIZE, vibe=config.vibes["cyberpunk"]).astype(np.int32)

    # Assert: only the building changes, to red; the sky is blue
    changed = np.abs(painted - plain).max(axis=-1) > 60
    assert changed.any()
    assert (painted[changed][:, 0] > painted[changed][:, 2]).mean() > 0.9
    sky = painted[_pixel(camera, (5.0, 0.0, 6.0 + 40.0 * np.tan(np.radians(18.0))))]
    assert sky[2] > sky[0]


def test_vibe_window_and_export_show_the_same_colors(config, camera):
    """An sRGB window texture encodes on write; the export's shader does it itself."""
    # Arrange
    scene = _scene(camera, [_pool_light()])
    export = CityView(scene, config, "rgba8unorm", _FLAT, device=_DEVICE)
    window = CityView(scene, config, "rgba8unorm-srgb", _FLAT, device=_DEVICE)
    texture = _DEVICE.create_texture(
        size=(*_SIZE, 1), format="rgba8unorm-srgb",
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)

    # Act
    expected = export.render_image(camera, _SIZE, vibe=config.vibes["vaporwave"]).astype(np.int32)
    window.draw(camera, texture.create_view(), _SIZE, high_quality=True, vibe=config.vibes["vaporwave"])

    # Assert
    data = _DEVICE.queue.read_texture(
        {"texture": texture}, {"bytes_per_row": _SIZE[0] * 4, "rows_per_image": _SIZE[1]},
        (*_SIZE, 1))
    shown = np.frombuffer(data, np.uint8).reshape(_SIZE[1], _SIZE[0], 4)[..., :3]
    assert np.abs(shown.astype(np.int32) - expected).max() <= 1


def test_vibe_star_brightness_leaves_the_city_lights_alone(config, lamp_camera):
    """It used to scale every glow in front of the sky; a day without stars cut them off."""
    # Arrange: a lamp seen against the sky, first without stars in the scene
    profile = config.lights.streetlights.highway[0].profile
    profile.brightness_min = profile.brightness_max = 3.0
    config.atmosphere.glow_max_alpha = 255
    config.windows.styles["commercial"].lit_fraction = 0.0
    view = CityView(
        _scene(lamp_camera, [_pool_light()]), config, "rgba8unorm", _FLAT, device=_DEVICE)
    dark = CityView(_scene(lamp_camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)
    vibe = config.vibes["cyberpunk"]
    vibe.is_night = False
    images = []

    # Act
    for config.stars.stars_enabled in (False, True):
        view.refresh_lights()
        for vibe.day.sky.stars in (0.0, 10.0):
            images.append(view.render_image(lamp_camera, _SIZE, vibe=vibe).astype(int))

    # Assert
    unlit = dark.render_image(lamp_camera, _SIZE, vibe=vibe).astype(int)
    assert (np.abs(images[0] - unlit)[: _SIZE[1] // 2].max(axis=-1) > 30).any()
    np.testing.assert_array_equal(images[0], images[1])
    assert np.abs(images[2] - images[3]).max() > 30


@pytest.fixture
def lamp_camera() -> Camera:
    """A level view north, low enough that lamps stand against the sky."""
    return Camera(
        position=np.array([5.0, -60.0, 6.0]), target=np.array([5.0, 5.0, 6.0]), fov_deg=60.0,
        aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=2000.0,
    )


def test_vibe_roofs_keep_their_color_when_nothing_else_marks_buildings(config, camera):
    """With no light caught and no side shading, roofs used to take the walls' color."""
    # Arrange
    config.windows.styles["commercial"].lit_fraction = 0.0
    vibe = config.vibes["cyberpunk"]
    vibe.night.haze.amount = 0.0
    vibe.lights.walls, vibe.lights.roofs = "#FF0000", "#00FF00"
    view = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)
    roof, wall = _pixel(camera, (5.0, 5.0, 12.0)), _pixel(camera, (5.0, 0.0, 6.0))

    # Act / Assert
    for config.buildings.reflectance in (0.0, 0.4):
        image = view.render_image(camera, _SIZE, vibe=vibe).astype(int)
        assert image[roof][1] > 200 > 100 > image[roof][0]
        assert image[wall][0] > 200 > 100 > image[wall][1]


def test_vignette_darkens_a_vibe_as_much_as_the_normal_look(config, camera):
    """Both multiply linear light: at a corner, by 1 - strength."""
    # Arrange: bright flat ground everywhere, clipped so nothing bends the ratio
    config.grade.tonemap = "clip"
    config.zones.colors.default_ground = "#808080"
    vibe = config.vibes["vaporwave"]
    vibe.lights.shadow = "#808080"
    vibe.lights.strength, vibe.day.haze.amount = 0.0, 0.0
    config.atmosphere.vignette_radius = 0.0
    view = CityView(_scene(camera, []), config, "rgba8unorm", _FLAT, device=_DEVICE)

    for look in (None, vibe):
        # Act
        levels = []
        for config.atmosphere.vignette_strength in (0.0, 0.5):
            image = _srgb_to_linear(view.render_image(camera, _SIZE, vibe=look).astype(np.float64))
            levels.append(image[-1, 0].mean())

        # Assert
        assert levels[0] > 0.1
        assert levels[1] / levels[0] == pytest.approx(0.5, abs=0.02)
