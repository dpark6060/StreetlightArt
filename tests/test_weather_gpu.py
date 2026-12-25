# Radical
"""What weather does to the picture (skipped without a wgpu adapter)."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("wgpu")

from streets_at_night.camera.camera import Camera
from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import SceneConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.models.building import Building
from streets_at_night.models.terrain import Terrain
from streets_at_night.scene.weather_motion import WeatherMotion

try:
    from streets_at_night.gpu.city_view import CityView
    from streets_at_night.gpu.renderer import get_device

    _DEVICE = get_device()
except Exception:  # noqa: BLE001 — any adapter failure means no GPU here
    _DEVICE = None

pytestmark = pytest.mark.skipif(_DEVICE is None, reason="no wgpu adapter")

_SIZE = (640, 360)
# Where a level view has sky, and where it has the block's south wall.
_SKY = (slice(0, 90), slice(0, 640))
_WALL = (slice(170, 185), slice(290, 350))


@pytest.fixture
def config() -> SceneConfig:
    """A black city under a black sky, and clear air: whatever shows is weather."""
    config = dataclass_from_dict(SceneConfig, DEFAULTS)
    config.atmosphere.haze_enabled = False
    config.atmosphere.horizon_glow_width_px = 0
    config.atmosphere.vignette_strength = 0.0
    config.stars.stars_enabled = False
    config.relief.outline = config.relief.side_shading = 0.0
    for style in config.windows.styles.values():
        style.lit_fraction = 0.0
    config.weather.rain.visibility_km = config.weather.snow.visibility_km = 1e6
    return config


def _build_camera(position, target, near=0.5) -> Camera:
    """A camera with the test pictures' shape."""
    return Camera(
        position=np.array(position), target=np.array(target), fov_deg=60.0,
        aspect_ratio=_SIZE[0] / _SIZE[1], near=near, far=50_000.0)


@pytest.fixture
def camera() -> Camera:
    """A level view north, at a block 100 m away."""
    return _build_camera([0.0, -100.0, 30.0], [0.0, 0.0, 30.0])


@pytest.fixture
def render(config, camera):
    """A function that renders the block from a camera, with a vibe or without."""
    block = Building(
        footprint=np.array([[-20.0, 0.0], [20.0, 0.0], [20.0, 40.0], [-20.0, 40.0]]), height=45.0,
        building_kind="retail", window_seed=1, zone_class="commercial")
    scene = SimpleNamespace(
        road_segments=[], dark_zones=[], commercial_zones=[], residential_zones=[],
        buildings=[block], lights=[], car_pairs=[], camera=camera, traffic=None)
    terrain = Terrain.flat((-50_000.0, -50_000.0), 100_000.0)
    view = CityView(scene, config, "rgba8unorm", terrain, device=_DEVICE)

    def draw(from_camera=camera, vibe=None, motion=None) -> np.ndarray:
        """The picture as signed integers."""
        return view.render_image(from_camera, _SIZE, vibe=vibe, motion=motion).astype(int)

    return draw


@pytest.mark.parametrize("kind", ["rain", "snow"])
def test_falling_things_show_in_front_of_a_far_wall_but_not_through_a_near_one(
    config, render, kind
):
    # Arrange: the lens almost touches the wall in the second view
    against_wall = _build_camera([0.0, -0.3, 30.0], [0.0, 10.0, 30.0], near=0.05)
    dry = [render(), render(against_wall)]
    getattr(config.weather, kind).enabled = True

    # Act
    wet = [render(), render(against_wall)]

    # Assert
    assert np.count_nonzero((wet[0] - dry[0])[_SKY].max(axis=-1) > 8) > 100
    assert np.abs(wet[1] - dry[1]).max() <= 1


@pytest.mark.parametrize("kind", ["rain", "snow"])
def test_falling_things_show_with_the_near_plane_beyond_them(config, render, kind):
    """Place files put it 100 m away; every drop is nearer than that."""
    # Arrange
    far_plane = _build_camera([0.0, -5000.0, 30.0], [0.0, 0.0, 30.0], near=100.0)
    dry = render(far_plane)
    getattr(config.weather, kind).enabled = True

    # Act
    changed = np.count_nonzero((render(far_plane) - dry).max(axis=-1) > 8)

    # Assert
    assert changed > 200


def test_rain_moves_on_with_the_motion(config, render):
    # Arrange
    config.weather.rain.enabled = True

    # Act
    still, again = render(), render()
    later = render(motion=WeatherMotion(rain=np.array([0.0, 0.0, -1.0])))

    # Assert
    assert np.array_equal(still, again)
    assert not np.array_equal(still, later)


@pytest.mark.parametrize("direction, slant", [(90.0, 1.0), (-90.0, -1.0), (0.0, 0.0)])
def test_rain_streaks_slant_the_way_it_goes(config, render, direction, slant):
    """Halfway to the right, streaks run from upper left to lower right."""
    # Arrange
    rain = config.weather.rain
    rain.enabled, rain.direction, rain.streak_ms, rain.brightness = True, direction, 60.0, 4.0

    # Act
    picture = render()[_SKY].mean(axis=-1)

    # Assert: how alike the picture is along each diagonal
    down_right = np.mean((picture[1:, 1:] - picture[:-1, :-1]) ** 2)
    down_left = np.mean((picture[1:, :-1] - picture[:-1, 1:]) ** 2)
    leaning = (down_left - down_right) / (down_left + down_right)
    assert leaning * slant > 0.2 if slant else abs(leaning) < 0.1


def test_clouds_cover_the_sky_and_not_what_stands_before_them(config, render):
    # Arrange
    config.weather.clouds.coverage = 1.0
    clear = render()
    config.weather.clouds.enabled = True

    # Act
    cloudy = render()

    # Assert
    assert (cloudy - clear)[_SKY].max() > 3
    assert np.array_equal(cloudy[_WALL], clear[_WALL])


def test_clouds_hide_the_ground_from_above_and_stars_from_below(config, render):
    # Arrange: exposed long enough to see the dark ground
    config.grade.exposure = 4.0
    config.stars.stars_enabled = True
    config.stars.brightness_min = config.stars.brightness_max = 1.0
    config.weather.clouds.coverage = config.weather.clouds.density = 1.0
    config.weather.clouds.softness = 0.0
    config.weather.clouds.moonlight = config.weather.clouds.city_glow = 0.0
    from_above = _build_camera([0.0, -10.0, 4000.0], [0.0, 0.0, 0.0])
    ground, sky = render(from_above), render()

    # Act
    config.weather.clouds.enabled = True
    covered, starless = render(from_above), render()

    # Assert: unlit clouds are black
    assert ground.max() > 2
    assert covered.max() <= 1
    assert sky[_SKY].max() > 30
    assert starless[_SKY].max() < 5


def test_flash_lights_the_wall_that_faces_it(config, render, monkeypatch):
    # Arrange: strikes a kilometer south and north of the block
    lightning = config.weather.lightning
    dark = render()[_WALL].mean()
    lightning.enabled, lightning.still_strike = True, 1
    levels = []

    # Act
    for north in (-1000.0, 1000.0):
        monkeypatch.setattr(
            "streets_at_night.scene.storm.math.sin", lambda _angle, north=north: np.sign(north))
        monkeypatch.setattr("streets_at_night.scene.storm.math.cos", lambda _angle: 0.0)
        lightning.radius_km = 1.0
        levels.append(render()[_WALL].mean())

    # Assert
    assert levels[0] > levels[1] > dark


def test_snow_lies_on_the_roof_and_not_on_walls(config, render):
    # Arrange
    above = _build_camera([0.0, -60.0, 120.0], [0.0, 0.0, 30.0])
    config.weather.snow.amount = 0.0
    bare = render(above)
    config.weather.snow.enabled, config.weather.snow.cover = True, 1.0

    # Act
    added = (render(above) - bare).max(axis=-1)

    # Assert: roof in the middle, its south wall below
    assert added[90:120, 300:340].min() > 5
    assert added[150:230, 300:340].max() <= 1


def test_weather_over_a_vibe_keeps_its_own_colors(config, render):
    """Under it, white clouds take the vibe's colors."""
    # Arrange
    vibe = config.vibes["cyberpunk"]
    clouds = config.weather.clouds
    clouds.enabled, clouds.coverage, clouds.density, clouds.color = True, 1.0, 1.0, "#FFFFFF"
    clouds.moonlight_color, clouds.moonlight, clouds.softness = "#FFFFFF", 4.0, 0.0
    clouds.city_glow = 0.0
    above = _build_camera([0.0, -10.0, 4000.0], [0.0, 0.0, 0.0])

    # Act
    under = render(above, vibe=vibe).mean(axis=(0, 1))
    config.weather.is_over_look = True
    over = render(above, vibe=vibe).mean(axis=(0, 1))

    # Assert
    assert np.ptp(over) < 0.1 * over.max()
    assert np.ptp(under) > 0.3 * under.max()
