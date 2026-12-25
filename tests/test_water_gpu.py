# Radical
"""What water does to the picture (skipped without a wgpu adapter)."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

pytest.importorskip("wgpu")
import wgpu

from streets_at_night.camera.camera import Camera
from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import SceneConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.models.building import Building
from streets_at_night.models.illumination import BeamIllumination
from streets_at_night.models.light_source import LightSource, LightTag
from streets_at_night.models.terrain import Terrain
from streets_at_night.models.water import Water, WaterBody, WaterKind

try:
    from streets_at_night.gpu.city_view import CityView
    from streets_at_night.gpu.renderer import get_device
    from streets_at_night.gpu.water_frame import MirrorKind

    _DEVICE = get_device()
except Exception:  # noqa: BLE001 — any adapter failure means no GPU here
    _DEVICE = None

pytestmark = pytest.mark.skipif(_DEVICE is None, reason="no wgpu adapter")

_SIZE = (640, 360)
# The block and the lamp are left and right of the middle; the water is below row 200.
_LEFT = (slice(200, 360), slice(150, 300))
_RIGHT = (slice(200, 360), slice(340, 490))
_MIDDLE = (slice(200, 360), slice(220, 420))


@pytest.fixture
def config() -> SceneConfig:
    """A dark city under a black sky, with one kind of light: warm."""
    config = dataclass_from_dict(SceneConfig, DEFAULTS)
    config.atmosphere.haze_enabled = False
    config.atmosphere.horizon_glow_width_px = 0
    config.atmosphere.vignette_strength = 0.0
    config.stars.stars_enabled = False
    config.relief.outline = config.relief.side_shading = 0.0
    config.buildings.reflectance = 0.0
    config.windows.wall_glow = 0.0
    for style in config.windows.styles.values():
        style.lit_fraction = 0.9
    return config


@pytest.fixture
def lake() -> Water:
    """A lake from the camera to y = 0."""
    polygon = shapely.box(-900.0, -900.0, 900.0, 0.0)
    return Water((WaterBody(polygon, shapely.get_coordinates(polygon), WaterKind.LAKE),))


@pytest.fixture
def build_view(config, lake):
    """A function that builds a view north over the lake, at a block (left) or a lamp (right)."""

    def build(has_block: bool = False, has_lamp: bool = False, has_water: bool = True):
        """Returns a function that renders the picture as signed integers."""
        camera = Camera(
            position=np.array([0.0, -300.0, 20.0]), target=np.array([0.0, 0.0, 20.0]),
            fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=50_000.0)
        block = Building(
            footprint=np.array([[-90.0, 5.0], [-40.0, 5.0], [-40.0, 45.0], [-90.0, 45.0]]),
            height=60.0, building_kind="retail", window_seed=1, zone_class="commercial")
        lamp = LightSource(
            position=np.array([50.0, 5.0, 13.0]), color=(255, 200, 120), brightness=1.0, size=0.0,
            glow_radius=0.0, illumination_intensity=1.0, illumination=BeamIllumination(120.0),
            tag=LightTag("streetlight", "highway", 0))
        scene = SimpleNamespace(
            road_segments=[], dark_zones=[], commercial_zones=[], residential_zones=[],
            buildings=[block] * has_block, lights=[lamp] * has_lamp, car_pairs=[], camera=camera,
            traffic=None)
        view = CityView(
            scene, config, "rgba8unorm", Terrain.flat((-50_000.0, -50_000.0), 100_000.0),
            device=_DEVICE, water=lake if has_water else None)

        def draw(vibe=None, water_time: float = 0.0, mirror=MirrorKind.FULL) -> np.ndarray:
            """The picture: an export's, or the live view's with another mirror."""
            if mirror is MirrorKind.FULL:
                image = view.render_image(camera, _SIZE, vibe=vibe, water_time=water_time)
                return image.astype(int)
            target = _DEVICE.create_texture(
                size=(*_SIZE, 1), format="rgba8unorm",
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
            view.draw(camera, target.create_view(), _SIZE, water_time=water_time, mirror=mirror)
            data = _DEVICE.queue.read_texture(
                {"texture": target}, {"bytes_per_row": 4 * _SIZE[0]}, (*_SIZE, 1))
            pixels = np.frombuffer(data, dtype=np.uint8).reshape(_SIZE[1], _SIZE[0], 4)
            return pixels[:, :, :3].astype(int)

        return draw

    return build


def _get_light(image: np.ndarray, part: tuple[slice, slice]) -> float:
    """Mean brightness of a part of the picture."""
    return float(image[part].mean())


@pytest.mark.parametrize("mirror", MirrorKind)
def test_lit_building_shows_in_the_water_below_it(config, build_view, mirror):
    # Arrange
    draw = build_view(has_block=True)

    # Act
    shown = draw(mirror=mirror)
    config.water.buildings = 0.0
    hidden = draw(mirror=mirror)

    # Assert
    assert _get_light(shown - hidden, _LEFT) > 1.0
    assert _get_light(shown - hidden, _LEFT) > 5.0 * _get_light(shown - hidden, _RIGHT)
    np.testing.assert_array_equal(shown[:150], hidden[:150])


def test_other_mirrors_are_not_dimmer_than_the_full_one(config, build_view):
    """The full one loses rays to the water they start from; the flipped one can't."""
    # Arrange
    draw = build_view(has_block=True)
    light = {}

    # Act
    for kind in MirrorKind:
        config.water.buildings = 1.0
        shown = draw(mirror=kind)
        config.water.buildings = 0.0
        light[kind] = _get_light(shown - draw(mirror=kind), _LEFT)

    # Assert
    assert light[MirrorKind.FAST] == pytest.approx(light[MirrorKind.FULL], rel=0.25)
    assert light[MirrorKind.FULL] < light[MirrorKind.FLIPPED] < 4.0 * light[MirrorKind.FULL]


def test_lamp_makes_a_streak_that_steeper_ripples_stretch(config, build_view):
    # Arrange
    draw = build_view(has_lamp=True)
    rows = np.arange(_SIZE[1])
    lengths = []

    # Act: how far the streak's light spreads down the picture
    for strength in (0.2, 1.0):
        config.water.ripple_strength = strength
        config.water.lamps = 10.0
        lit = draw()
        config.water.lamps = 0.0
        streak = (lit - draw()).max(axis=-1)
        assert _get_light(streak, _RIGHT) > 5.0 * _get_light(streak, _LEFT)
        light = streak.sum(axis=1)
        middle = np.average(rows, weights=light)
        lengths.append(np.sqrt(np.average((rows - middle) ** 2, weights=light)))

    # Assert
    assert lengths[1] > 1.3 * lengths[0]


@pytest.mark.parametrize("mirror", MirrorKind)
def test_ripples_move_with_time_and_come_back_after_the_loop(config, build_view, mirror):
    # Arrange
    draw = build_view(has_block=True)

    # Act
    start, later, end = [
        draw(water_time=s, mirror=mirror) for s in (0.0, 5.0, config.water.loop_s)]

    # Assert
    np.testing.assert_array_equal(start, end)
    assert not np.array_equal(start, later)


@pytest.mark.parametrize("name, is_night", [("vaporwave", False), ("cyberpunk", True)])
def test_water_shows_the_sun_or_moon_of_a_vibe(config, build_view, name, is_night):
    # Arrange: put it straight ahead, low
    vibe = config.vibes[name]
    vibe.is_night = is_night
    orb = vibe.night.moon if is_night else vibe.day.sun
    draw = build_view()

    # Act
    with_orb = draw(vibe=vibe)
    orb.opacity = 0.0
    without = draw(vibe=vibe)

    # Assert
    assert (with_orb - without)[200:].max() > 20


@pytest.fixture
def get_glitter(config, build_view):
    """A function that measures the light the sun adds to the water."""
    vibe = config.vibes["vaporwave"]
    vibe.is_night = False
    vibe.day.sun.height_deg = 15.0  # lower, it shines in under the farthest clouds
    vibe.day.haze.amount = 0.0
    draw = build_view()

    def measure() -> float:
        """Mean light in the water below the sun."""
        vibe.day.sun.opacity = 1.0
        with_sun = draw(vibe=vibe)
        vibe.day.sun.opacity = 0.0
        return _get_light(with_sun - draw(vibe=vibe), _MIDDLE)

    return measure


def test_clouds_hide_the_sun_in_the_water(config, get_glitter):
    # Act: a clear sky, then an overcast one
    config.weather.clouds.density = 1.0
    config.weather.clouds.enabled = False
    clear = get_glitter()
    config.weather.clouds.enabled = True
    config.weather.clouds.coverage = 1.0
    overcast = get_glitter()

    # Assert
    assert clear > 5.0
    assert overcast < 0.25 * clear  # its glow still shows under the farthest clouds


def test_haze_before_the_water_dims_the_sun_in_it(config, get_glitter):
    # Arrange
    haze = config.vibes["vaporwave"].day.haze
    haze.disc_share = 0.0  # only the haze between the water and the camera

    # Act
    clear = get_glitter()
    haze.amount, haze.distance_km = 0.9, 0.05
    hazy = get_glitter()

    # Assert
    assert hazy < 0.5 * clear


def test_no_water_in_the_scene_draws_the_ground_as_before(config, build_view):
    """Water that is switched on where there is none changes nothing."""
    # Arrange
    dry = build_view(has_block=True, has_lamp=True, has_water=False)()

    # Act
    config.water.enabled = True
    still_dry = build_view(has_block=True, has_lamp=True, has_water=False)()

    # Assert
    np.testing.assert_array_equal(dry, still_dry)
