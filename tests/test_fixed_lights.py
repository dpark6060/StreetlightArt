# Radical
"""The GPU's view of lights that stand still, against numpy: light_table.evaluate."""

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

pytest.importorskip("wgpu")
import wgpu

from streets_at_night.camera.camera import Camera
from streets_at_night.gpu.light_table import evaluate, pick_lights
from streets_at_night.models.car import CarLightPair
from streets_at_night.models.illumination import BeamIllumination
from streets_at_night.models.light_source import LightSource, LightTag
from streets_at_night.models.water import Water, WaterBody, WaterKind

try:
    from streets_at_night.gpu.city_view import CityView
    from streets_at_night.gpu.renderer import get_device

    _DEVICE = get_device()
except Exception:  # noqa: BLE001 — any adapter failure means no GPU here
    _DEVICE = None

pytestmark = pytest.mark.skipif(_DEVICE is None, reason="no wgpu adapter")

_SIZE = (640, 360)
_LAMPS = 300


@pytest.fixture
def config(default_scene_config):
    """Defaults with terrain, a haze that dims far lights a lot, and rain in the air."""
    default_scene_config.terrain.enabled = True
    default_scene_config.atmosphere.falloff_distance = 3000.0
    default_scene_config.weather.rain.enabled = True
    return default_scene_config


@pytest.fixture
def scene():
    """Streetlights all around a low camera, and nothing else."""
    rng = np.random.default_rng(3)
    lights = []
    for x, y, turn in rng.uniform((-900.0, -900.0, 0.0), (900.0, 900.0, math.tau), (_LAMPS, 3)):
        direction = (math.cos(turn), math.sin(turn))
        lights.append(LightSource(
            position=np.array([x, y, 10.0]), color=(255, 200, 120), brightness=0.8, size=0.5,
            glow_radius=5.0, illumination_intensity=1.0,
            illumination=BeamIllumination(120.0, direction=direction, offset=(1.0, 2.0)),
            tag=LightTag("streetlight", "highway", 0)))
    camera = Camera(
        position=np.array([0.0, -400.0, 450.0]), target=np.array([0.0, 100.0, 100.0]),
        fov_deg=50.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=1.0, far=5000.0)
    return SimpleNamespace(
        road_segments=[], dark_zones=[], commercial_zones=[], residential_zones=[], buildings=[],
        lights=lights, car_pairs=[], camera=camera, traffic=None)


@pytest.fixture
def lake() -> Water:
    """A lake some of the lamps stand beside."""
    polygon = shapely.box(-300.0, -300.0, 300.0, 300.0)
    return Water((WaterBody(polygon, shapely.get_coordinates(polygon), WaterKind.LAKE),))


@pytest.fixture
def target():
    """What the frames are drawn into."""
    return _DEVICE.create_texture(
        size=(*_SIZE, 1), format="rgba8unorm",
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)


def _sort(records: np.ndarray) -> np.ndarray:
    """Records in the order of their places, which no two share."""
    return records[np.lexsort(np.round(records[:, :2], 2).T)]


def _is_inside(camera: Camera, places: np.ndarray) -> np.ndarray:
    """Which places are in the picture."""
    clip = np.c_[places, np.ones(len(places))] @ (
        camera.get_projection_matrix() @ camera.get_view_matrix()).T
    return (clip[:, 3] > 0) & (np.abs(clip[:, :2] / clip[:, 3:]) < 1.0).all(axis=1)


@pytest.mark.parametrize("reference_width", [None, 7680])
def test_fixed_lights_match_numpy(scene, config, valley_terrain, lake, target, reference_width):
    # Arrange
    view = CityView(scene, config, "rgba8unorm", valley_terrain, device=_DEVICE, water=lake)
    haze_per_m = 0.0005
    pools, sprites = evaluate(
        view._table, config, scene.camera, _SIZE[0], reference_width, haze_per_m)

    # Act
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("streets_at_night.gpu.city_view.get_haze_per_m", lambda _: haze_per_m)
        view.draw(scene.camera, target.create_view(), _SIZE, False, reference_width,
                  lights_on_gpu=True)
    lights = view._renderer._fixed_lights
    found_sprites, found_pools = lights.read_lights()

    # Assert: everything in the picture is there, and is what numpy says
    for found, expected in ((found_sprites, sprites), (found_pools, pools)):
        inside = _is_inside(scene.camera, expected[:, :3])
        assert inside.sum() <= len(found) < len(expected)
        places = {tuple(place) for place in np.round(expected[:, :3], 1).tolist()}
        assert {tuple(place) for place in np.round(found[:, :3], 1).tolist()} <= places
        distance = np.linalg.norm(found[:, None, :2] - expected[None, :, :2], axis=2)
        same = expected[distance.argmin(axis=1)].copy()
        assert len(np.unique(distance.argmin(axis=1))) == len(found)
        assert inside[np.setdiff1d(np.arange(len(expected)), distance.argmin(axis=1))].sum() == 0
        if found is found_sprites:
            same[:, 3] = np.nan_to_num(same[:, 3])
        np.testing.assert_allclose(found, same, rtol=2e-3, atol=1e-4)

    # The water's lamps, wherever the camera looks
    streaks = sprites[~np.isnan(sprites[:, 3])]
    assert 0 < len(streaks) < _LAMPS
    np.testing.assert_allclose(_sort(lights.read_streaks()), _sort(streaks), rtol=2e-3, atol=1e-4)


def test_lights_on_gpu_draw_the_same_picture_with_parked_cars(
    scene, config, valley_terrain, target
):
    # Arrange
    scene.car_pairs = [
        CarLightPair(np.array([x, -50.0, 0.0]), bearing, config.lights.cars, random.Random(1))
        for x, bearing in ((-60.0, 1.5), (0.0, 4.6), (60.0, 0.2))]
    scene.lights += [light for pair in scene.car_pairs for light in pair.get_lights()]
    view = CityView(scene, config, "rgba8unorm", valley_terrain, device=_DEVICE)
    images = []

    # Act: numpy, the GPU, and numpy again
    for lights_on_gpu in (False, True, False):
        view.draw(scene.camera, target.create_view(), _SIZE, lights_on_gpu=lights_on_gpu)
        data = _DEVICE.queue.read_texture(
            {"texture": target}, {"bytes_per_row": 4 * _SIZE[0]}, (*_SIZE, 1))
        images.append(np.frombuffer(data, dtype=np.uint8).astype(int))

    # Assert
    assert np.abs(images[1] - images[0]).max() <= 2
    np.testing.assert_array_equal(images[2], images[0])


@pytest.mark.parametrize("with_cars, with_fixed, kept", [
    (True, True, 4), (True, False, 3), (False, True, 1), (False, False, 0)])
def test_pick_lights_keeps_the_asked_kinds(
    scene, config, valley_terrain, with_cars, with_fixed, kept
):
    # Arrange: one streetlight and one car, which has two lamps and a beam
    scene.car_pairs = [CarLightPair(np.zeros(3), 0.0, config.lights.cars, random.Random(1))]
    scene.lights = scene.lights[:1] + scene.car_pairs[0].get_lights()
    table = CityView(scene, config, "rgba8unorm", valley_terrain, device=_DEVICE)._table

    # Act
    part = pick_lights(table, with_cars, with_fixed)

    # Assert: also when none are left
    assert len(part) == kept
    pools, sprites = evaluate(part, config, scene.camera, _SIZE[0])
    assert len(pools) <= kept and len(sprites) <= kept
