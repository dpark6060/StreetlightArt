# Radical
"""The GPU's moving cars against numpy: get_car_poses put through light_table.evaluate."""

import dataclasses
import random
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("wgpu")
import wgpu

from streets_at_night.camera.camera import Camera
from streets_at_night.gpu.car_buffers import build_glow_match
from streets_at_night.gpu.light_table import (
    CAR_CONE,
    CAR_POINT,
    build_light_table,
    evaluate,
    set_light_ground,
)
from streets_at_night.models.road_segment import RoadSegment
from streets_at_night.models.road_types import RoadType
from streets_at_night.placement.car_placer import place_cars
from streets_at_night.rendering.render_utils import compute_focal_length
from streets_at_night.scene.bridge_decks import build_bridge_decks
from streets_at_night.scene.traffic import TRAFFIC_CLASSES, get_car_poses

try:
    from streets_at_night.gpu.city_view import CityView
    _DEVICE = wgpu.gpu.request_adapter_sync(
        power_preference="high-performance").request_device_sync()
except Exception:  # noqa: BLE001 — any adapter failure means no GPU here
    _DEVICE = None

pytestmark = pytest.mark.skipif(_DEVICE is None, reason="no wgpu adapter")

_SIZE = (1280, 720)
_PEAK, _BOX_HEIGHT = 7, 15
_CORE, _GLOW_PEAK = 8, 10


@pytest.fixture
def config(default_scene_config):
    """Defaults with busy roads, so cars cover the bridge and both directions."""
    cars = default_scene_config.lights.cars
    cars.density_highway = cars.density_residential = 60.0
    default_scene_config.terrain.enabled = True  # bridges need it
    return default_scene_config


@pytest.fixture
def scene(config, valley_bridge):
    """Cars on a bridge road and a winding one-way street, both over the valley."""
    along = np.linspace(-900.0, 900.0, 60)
    street = np.stack([along, 200.0 + 60.0 * np.sin(along / 90.0), 0.0 * along], axis=1)
    roads = [*valley_bridge, RoadSegment(street, RoadType.RESIDENTIAL, 6.0, oneway=True)]
    lights, pairs, traffic = place_cars(roads, config.lights, random.Random(4))
    camera = Camera(
        position=np.array([-300.0, -900.0, 500.0]), target=np.array([0.0, 100.0, 100.0]),
        fov_deg=50.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=1.0, far=5000.0,
    )
    return SimpleNamespace(
        road_segments=roads, dark_zones=[], commercial_zones=[], residential_zones=[],
        buildings=[], lights=lights, car_pairs=pairs, camera=camera, traffic=traffic,
    )


def _build_moved_table(scene, config, terrain, travel):
    """The light table with every car moved, and each row's end fade."""
    decks = build_bridge_decks(scene.road_segments, terrain)
    table = build_light_table(scene, config, terrain, decks)
    traffic = scene.traffic
    poses = get_car_poses(traffic, traffic.roads, travel)
    left = np.stack([-poses.direction[:, 1], poses.direction[:, 0]], axis=1)
    half = 0.5 * traffic.separation[:, None] * left
    rows = np.stack([poses.xy - half, poses.xy + half, poses.xy], axis=1).reshape(-1, 2)
    assert (table.kind.reshape(-1, 3) == [CAR_POINT, CAR_POINT, CAR_CONE]).all()

    cars, fade = config.lights.cars, np.repeat(poses.fade, 3)

    def dim(draw, lo, hi):
        """The draw that gives the faded brightness (outside 0 to 1 is fine)."""
        return (fade * (lo + (hi - lo) * draw) - lo) / (hi - lo)

    table = dataclasses.replace(
        table, xyz=np.c_[rows, np.zeros(len(rows))],
        direction=np.repeat(poses.direction, 3, axis=0), center=np.repeat(poses.xy, 3, axis=0),
        road=np.repeat(traffic.roads.piece[poses.point], 3),
        u_brightness=dim(
            table.u_brightness, cars.headlight_brightness_min, cars.headlight_brightness_max),
        u_taillight=dim(
            table.u_taillight, cars.taillight_brightness_min, cars.taillight_brightness_max),
    )
    return set_light_ground(table, terrain, decks)


def _match(found, expected):
    """For each found record, the expected one at its place (each used once)."""
    distance = np.linalg.norm(found[:, None, :3] - expected[None, :, :3], axis=2)
    nearest = distance.argmin(axis=1)
    assert len(set(nearest.tolist())) == len(found)
    return nearest


@pytest.mark.parametrize("reference_width", [None, 7680])
@pytest.mark.parametrize("travel_m", [0.0, 431.7])
def test_driven_cars_match_numpy(scene, config, valley_terrain, travel_m, reference_width):
    # Arrange
    travel = np.full(len(TRAFFIC_CLASSES), travel_m)
    table = _build_moved_table(scene, config, valley_terrain, travel)
    pools, sprites = evaluate(table, config, scene.camera, _SIZE[0], reference_width)
    reach = np.where(pools[:, 3] == 3.0, pools[:, 10], pools[:, 8])
    distance = np.linalg.norm(pools[:, :3] - scene.camera.position, axis=1)
    reach_px = reach / distance * compute_focal_length(scene.camera, _SIZE[0])
    ramp = np.clip((reach_px - 0.75) / 0.75, 0.0, 1.0)  # POOL_GONE_PX, POOL_FULL_PX
    pools[:, _PEAK] *= ramp * ramp * (3.0 - 2.0 * ramp)
    pools = pools[pools[:, _PEAK] > 0.0]
    view = CityView(scene, config, "rgba8unorm", valley_terrain, device=_DEVICE)
    target = _DEVICE.create_texture(
        size=(*_SIZE, 1), format="rgba8unorm", usage=wgpu.TextureUsage.RENDER_ATTACHMENT)

    # Act
    view.draw(
        scene.camera, target.create_view(), _SIZE, False, reference_width, None, travel)
    found_sprites, found_pools = view._renderer._cars.read_lights()

    # Assert — same records, where the GPU kept them
    assert len(found_sprites) > 50 and len(found_pools) > 20
    # A car's box is sized for the steepest slope anywhere, a parked light's for the
    # slope near it: taller than needed is fine, lower would cut light off.
    needed = pools[_match(found_pools, pools), _BOX_HEIGHT]
    assert (found_pools[:, _BOX_HEIGHT] >= needed * 0.999).all()
    pools[:, _BOX_HEIGHT] = 0.0
    found_pools = found_pools.copy()
    found_pools[:, _BOX_HEIGHT] = 0.0
    for found, expected in ((found_sprites, sprites), (found_pools, pools)):
        same = expected[_match(found, expected)]
        np.testing.assert_allclose(found[:, :3], same[:, :3], atol=0.05)
        np.testing.assert_allclose(found[:, 3:], same[:, 3:], rtol=0.02, atol=0.02)

    # Everything well inside the frame was kept
    clip = np.c_[sprites[:, :3], np.ones(len(sprites))] @ (
        scene.camera.get_projection_matrix() @ scene.camera.get_view_matrix()).T
    inside = (clip[:, 3] > 0) & (np.abs(clip[:, :2] / clip[:, 3:]) < 1.0).all(axis=1)
    kept = np.zeros(len(sprites), dtype=bool)
    kept[_match(found_sprites, sprites)] = True
    assert kept[inside].all()


def test_parked_cars_draw_the_still(scene, config, valley_terrain):
    """Cars that go back to being parked leave the image as it was."""
    # Arrange
    view = CityView(scene, config, "rgba8unorm", valley_terrain, device=_DEVICE)
    still = view.render_image(scene.camera, _SIZE)
    target = _DEVICE.create_texture(
        size=(*_SIZE, 1), format="rgba8unorm", usage=wgpu.TextureUsage.RENDER_ATTACHMENT)

    # Act
    view.draw(scene.camera, target.create_view(), _SIZE, False, None, None,
              np.full(len(TRAFFIC_CLASSES), 50.0))

    # Assert
    np.testing.assert_array_equal(view.render_image(scene.camera, _SIZE), still)


def test_build_glow_match_is_neutral_without_a_reference(config):
    # Act / Assert
    np.testing.assert_array_equal(build_glow_match(config.atmosphere, 1280, None), [1.0, 1.0])
