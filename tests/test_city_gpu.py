# Radical
"""GPU city renderer behavior (skipped without a wgpu adapter)."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("wgpu")

from streets_at_night.camera.camera import Camera
from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import FloatRange, KelvinRange, SceneConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.gpu.gpu_scene import webgpu_view_projection
from streets_at_night.models.building import Building
from streets_at_night.models.illumination import BeamIllumination
from streets_at_night.models.light_source import LightSource, LightTag
from streets_at_night.models.road_segment import RoadSegment
from streets_at_night.models.road_types import RoadType
from streets_at_night.models.terrain import Terrain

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
    """Defaults with atmosphere, stars, vignette, and window glow off, and a
    commercial window style with no randomness in size or color."""
    cfg = dataclass_from_dict(SceneConfig, DEFAULTS)
    cfg.atmosphere.haze_enabled = False
    cfg.atmosphere.horizon_glow_width_px = 0
    cfg.atmosphere.vignette_strength = 0.0
    cfg.stars.stars_enabled = False
    cfg.windows.glow_m = 0.0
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


def test_pool_lights_ground_but_not_the_roof(config, camera):
    # Arrange — glow off so only the ground pool differs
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
