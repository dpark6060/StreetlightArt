# Radical
"""The normal look's moon and its stars fixed in the sky."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("wgpu")

from streets_at_night.camera.camera import Camera
from streets_at_night.config.schema import StarsConfig
from streets_at_night.gpu.night_sky import (
    build_sky_stars,
    drop_hidden_screen_stars,
    drop_hidden_sky_stars,
)
from streets_at_night.models.building import Building
from streets_at_night.models.terrain import Terrain

try:
    from streets_at_night.gpu.city_view import CityView
    from streets_at_night.gpu.renderer import get_device

    _DEVICE = get_device()
except Exception:  # noqa: BLE001 — any adapter failure means no GPU here
    _DEVICE = None

needs_gpu = pytest.mark.skipif(_DEVICE is None, reason="no wgpu adapter")

_SIZE = (640, 360)


def _build_camera(heading: float = 0.0, pitch: float = 0.0) -> Camera:
    """A view from 45 m up, by default level and north."""
    heading, pitch = np.radians(heading), np.radians(pitch)
    way = np.array([
        np.sin(heading) * np.cos(pitch), np.cos(heading) * np.cos(pitch), np.sin(pitch)])
    position = np.array([0.0, 0.0, 45.0])
    return Camera(
        position=position, target=position + 1000.0 * way, fov_deg=60.0,
        aspect_ratio=_SIZE[0] / _SIZE[1], near=1.0, far=50_000.0)


@pytest.fixture
def config(default_scene_config):
    """A black sky and city, with a small full moon 5 degrees up."""
    config = default_scene_config
    config.atmosphere.haze_enabled = False
    config.atmosphere.horizon_glow_width_px = 0
    config.atmosphere.vignette_strength = 0.0
    config.relief.outline = config.relief.side_shading = 0.0
    for style in config.windows.styles.values():
        style.lit_fraction = 0.0
    config.stars.stars_enabled = False
    config.moon.enabled, config.moon.height_deg, config.moon.phase = True, 5.0, 0.5
    config.moon.glow = 0.0
    return config


@pytest.fixture
def render(config):
    """A function that renders an empty plain, or one with a tower north of the camera."""

    def draw(camera=None, tower_m=None, vibe=None) -> np.ndarray:
        """The picture as signed integers."""
        buildings = []
        if tower_m is not None:
            corners = np.array([[-60.0, 200.0], [60.0, 200.0], [60.0, 300.0], [-60.0, 300.0]])
            buildings = [Building(
                footprint=corners, height=tower_m, building_kind="retail", window_seed=1,
                zone_class="commercial")]
        scene = SimpleNamespace(
            road_segments=[], dark_zones=[], commercial_zones=[], residential_zones=[],
            buildings=buildings, lights=[], car_pairs=[], camera=_build_camera(), traffic=None)
        view = CityView(
            scene, config, "rgba8unorm", Terrain.flat((-50_000.0, -50_000.0), 100_000.0),
            device=_DEVICE)
        return view.render_image(camera or scene.camera, _SIZE, vibe=vibe).astype(int)

    return draw


def _find_middle(picture: np.ndarray) -> np.ndarray:
    """(x, y) of the middle of what shines, in pixels."""
    rows, cols = np.nonzero(picture.max(axis=-1) > 60)
    return np.array([cols.mean() + 0.5, rows.mean() + 0.5])


def _project(camera: Camera, heading: float, height: float) -> np.ndarray:
    """(x, y) pixel of a direction in the sky, in degrees."""
    heading, height = np.radians(heading), np.radians(height)
    way = np.array([
        np.sin(heading) * np.cos(height), np.cos(heading) * np.cos(height), np.sin(height)])
    focal = 0.5 * _SIZE[0] / np.tan(np.radians(0.5 * camera.fov_deg))
    right, up = way @ camera.get_right(), way @ camera.get_up()
    return np.array(_SIZE) / 2.0 + focal / (way @ camera.get_forward()) * np.array([right, -up])


@needs_gpu
@pytest.mark.parametrize("heading, pitch", [(0.0, 0.0), (12.0, 3.0), (-15.0, 8.0)])
def test_moon_stays_put_in_the_sky_as_the_view_turns(render, heading, pitch):
    # Arrange
    camera = _build_camera(heading, pitch)

    # Act
    middle = _find_middle(render(camera))

    # Assert
    np.testing.assert_allclose(middle, _project(camera, 0.0, 5.0), atol=0.7)


@needs_gpu
def test_moon_is_hidden_by_what_stands_before_it(config, render):
    # Act
    hidden = render(tower_m=120.0)
    config.moon.enabled = False
    without = render(tower_m=120.0)

    # Assert: the sky is dithered while the moon is on
    assert np.abs(hidden - without).max() <= 1


@needs_gpu
def test_moon_phase_lights_the_right_side_first(config, render):
    # Arrange
    config.moon.radius_deg, config.moon.phase = 4.0, 0.25
    x, y = np.round(_project(_build_camera(), 0.0, 5.0)).astype(int)

    # Act
    picture = render().mean(axis=-1)

    # Assert
    assert picture[y, x + 20] > 150
    assert picture[y, x - 20] < 40


@needs_gpu
def test_vibe_has_its_own_moon(config, render):
    # Arrange
    vibe = config.vibes["cyberpunk"]
    vibe.is_night = True

    # Act
    with_moon = render(vibe=vibe)
    config.moon.enabled = False

    # Assert
    np.testing.assert_array_equal(with_moon, render(vibe=vibe))


@needs_gpu
def test_real_stars_stay_put_in_the_sky_and_behind_the_tower(config, render):
    # Arrange
    config.moon.enabled = False
    stars = config.stars
    stars.stars_enabled = stars.real_sky = True
    stars.brightness_min = stars.brightness_max = 0.3
    turned = _build_camera(9.0, 4.0)
    known = build_sky_stars(stars, config.seed)[:, :3]
    headings, heights = np.degrees(np.arctan2(known[:, 0], known[:, 1])), np.degrees(
        np.arcsin(known[:, 2]))
    in_view = (np.abs(headings) < 15.0) & (heights > 6.0) & (heights < 12.0)

    # Act
    pictures = {camera: render(camera).max(axis=-1) for camera in (_build_camera(), turned)}
    covered = render(tower_m=400.0)[60:150, 280:360]

    # Assert
    assert in_view.sum() > 10
    for camera, picture in pictures.items():
        for heading, height in zip(headings[in_view], heights[in_view], strict=True):
            x, y = _project(camera, heading, height).astype(int)
            assert picture[y - 1:y + 2, x - 1:x + 2].max() > 60
    assert covered.max() < 30


@pytest.fixture
def stars() -> StarsConfig:
    """Stars from faint to bright."""
    return StarsConfig(
        stars_enabled=True, count=500, brightness_min=0.05, brightness_max=0.5, color_variation=15)


def test_build_sky_stars_few_are_bright_and_all_are_above_the_horizon(stars):

    # Act
    built = build_sky_stars(stars, 3)
    light = built[:, 4:].mean(axis=1)

    # Assert
    np.testing.assert_allclose(np.linalg.norm(built[:, :3], axis=1), 1.0, atol=1e-6)
    assert built[:, 2].min() >= 0.0
    assert np.mean(light > 10.0 * np.median(light)) < 0.05
    assert light.max() > 20.0 * np.median(light)


def test_build_sky_stars_none_when_count_is_zero(stars):
    stars.count = 0
    assert len(build_sky_stars(stars, 3)) == 0


def test_stars_behind_the_moon_are_dropped(config):
    """The dark side of the moon is nearly black, so they would shine through it."""
    # Arrange
    config.moon.radius_deg = 5.0
    camera = _build_camera()
    x, y = _project(camera, 0.0, 5.0)
    screen = np.zeros((3, 6), dtype=np.float32)
    screen[:, :2] = [(x, y), (x + 40, y), (x + 80, y)]
    heights = np.radians([5.0, 8.0, 11.0])
    sky = np.zeros((3, 7), dtype=np.float32)
    sky[:, 1], sky[:, 2] = np.cos(heights), np.sin(heights)

    # Act
    on_screen = drop_hidden_screen_stars(screen, camera, _SIZE, camera, config.moon)
    in_sky = drop_hidden_sky_stars(sky, camera, config.moon)

    # Assert
    np.testing.assert_array_equal(on_screen, screen[2:])
    np.testing.assert_array_equal(in_sky, sky[2:])
