# Radical
"""Looping videos as rendered and as written (skipped without a wgpu adapter)."""

import random
from types import SimpleNamespace
from unittest import mock

import imageio.v2 as imageio
import numpy as np
import pytest
import shapely

pytest.importorskip("wgpu")

from streets_at_night.camera.camera import Camera
from streets_at_night.models.road_segment import RoadSegment
from streets_at_night.models.road_types import RoadType
from streets_at_night.models.terrain import Terrain
from streets_at_night.models.water import Water, WaterBody, WaterKind
from streets_at_night.placement.car_placer import place_cars
from streets_at_night.scene.weather_motion import WeatherMoment, WeatherMotion

try:
    from streets_at_night.gpu.city_view import CityView
    from streets_at_night.gpu.renderer import get_device
    from streets_at_night.gpu.video_loop import CityMoment, VideoLoop, VideoSettings, mix_pictures
    from streets_at_night.gpu.video_recorder import VideoRecorder

    _DEVICE = get_device()
except Exception:  # noqa: BLE001 — any adapter failure means no GPU here
    _DEVICE = None

pytestmark = pytest.mark.skipif(_DEVICE is None, reason="no wgpu adapter")

_SIZE = (640, 360)
_LOOP_S = 4.0
_FPS = 30


@pytest.fixture
def config(default_scene_config):
    """Busy streets by a lake. Each test switches weather on."""
    cars = default_scene_config.lights.cars
    cars.density_highway = cars.density_residential = 60.0
    default_scene_config.water.enabled = True
    default_scene_config.water.loop_s = _LOOP_S
    default_scene_config.weather.wind.speed = 8.0
    default_scene_config.weather.rain.direction = 60.0
    default_scene_config.weather.snow.direction = -100.0
    return default_scene_config


@pytest.fixture
def view(config) -> CityView:
    """Cars on three roads north of a lake."""
    along = np.linspace(-900.0, 900.0, 60)
    roads = [
        RoadSegment(np.stack([along, 0.0 * along + y, 0.0 * along], axis=1), kind, 10.0)
        for y, kind in ((50.0, RoadType.HIGHWAY), (150.0, RoadType.RESIDENTIAL),
                        (250.0, RoadType.HIGHWAY))]
    lights, pairs, traffic = place_cars(roads, config.lights, random.Random(4))
    camera = Camera(
        position=np.array([0.0, -400.0, 120.0]), target=np.array([0.0, 100.0, 0.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=1.0, far=20_000.0)
    scene = SimpleNamespace(
        road_segments=roads, dark_zones=[], commercial_zones=[], residential_zones=[],
        buildings=[], lights=lights, car_pairs=pairs, camera=camera, traffic=traffic)
    shore = shapely.box(-900.0, -900.0, 900.0, 0.0)
    lake = Water((WaterBody(shore, shapely.get_coordinates(shore), WaterKind.LAKE),))
    return CityView(
        scene, config, "rgba8unorm", Terrain.flat((-20_000.0, -20_000.0), 40_000.0),
        device=_DEVICE, water=lake)


@pytest.fixture
def build_loop(config, view):
    """A function that plans a video of the view, begun some time after it opened."""

    def build(**settings) -> VideoLoop:
        """The planned video."""
        motion, right = WeatherMotion(), view.scene.camera.get_right()
        for _ in range(50):
            motion.advance(config.weather, right, 0.41)
        start = CityMoment(3.0, 20.0, WeatherMoment(motion), None, 0.0)
        return VideoLoop(
            config, VideoSettings(fps=_FPS, **settings), start, _LOOP_S,
            view.scene.camera.target[:2], right, view.has_water)

    return build


def _render(view: CityView, moment: CityMoment) -> np.ndarray:
    """A moment's picture as signed integers."""
    return view.render_moment(view.scene.camera, _SIZE, moment).astype(int)


@pytest.mark.parametrize("weather", ["rain", "snow", "clouds"])
def test_frame_after_the_last_is_the_first(config, view, build_loop, weather):
    """Everything a video moves is back, after moving in between."""
    # Arrange
    config.weather.rain.brightness = config.weather.snow.brightness = 4.0
    getattr(config.weather, weather).enabled = True
    loop = build_loop()

    # Act
    first = _render(view, loop.get_moment(0, False, False))
    middle = _render(view, loop.get_moment(loop.frame_count // 2, False, False))
    after = _render(view, loop.get_moment(loop.frame_count, True, True))

    # Assert
    assert np.abs(middle - first).mean() > 0.1
    # Rounding may move a drop by a sliver of a pixel.
    assert np.abs(after - first).mean() < 0.01 * np.abs(middle - first).mean()


@pytest.mark.parametrize("weather", ["rain", "snow"])
def test_restarting_particles_keep_the_amount_even(config, view, build_loop, weather):
    """They go back one by one, so no frame of the loop has much fewer than another."""
    # Arrange: nothing but what falls differs from the dry picture
    loop = build_loop()
    moments = [loop.get_moment(frame, False, False) for frame in range(0, loop.frame_count, 20)]
    dry = [_render(view, moment) for moment in moments]
    part = getattr(config.weather, weather)
    part.enabled, part.amount, part.brightness, part.visibility_km = True, 1.0, 4.0, 1e6
    part.light_catch = 0.0
    if weather == "rain":
        part.wetness = 0.0
    else:
        part.cover = 0.0

    # Act
    added = [
        np.abs(_render(view, moment) - was).mean() for moment, was in zip(moments, dry, strict=True)]

    # Assert
    assert min(added) > 0.0
    assert max(added) < 1.25 * min(added)


def test_recorder_writes_a_file_whose_end_meets_its_start(config, view, build_loop, tmp_path):
    """The jump from the last frame to the first is like any other between two frames."""
    # Arrange
    config.weather.rain.enabled = config.weather.clouds.enabled = True
    loop, path = build_loop(car_fade_s=0.5, cloud_fade_s=1.0), tmp_path / "out" / "loop.mp4"
    recorder = VideoRecorder(view, loop, view.scene.camera, _SIZE, None, path, _FPS)

    # Act
    while not recorder.is_finished:
        recorder.write_frame()

    # Assert
    with imageio.get_reader(path) as reader:
        frames = [np.asarray(frame).astype(int) for frame in reader]
        assert reader.get_meta_data()["fps"] == _FPS
    assert len(frames) == loop.frame_count == recorder.total == _LOOP_S * _FPS
    assert frames[0].shape == (_SIZE[1], _SIZE[0], 3)
    steps = [np.abs(b - a).mean() for a, b in zip(frames, frames[1:], strict=False)]
    assert np.abs(frames[0] - frames[-1]).mean() <= max(steps)


def test_recorder_lossless_keeps_every_pixel(config, view, build_loop, tmp_path):
    """The file decodes to the very frames that were rendered, fades included."""
    # Arrange
    config.weather.rain.enabled = config.weather.clouds.enabled = True
    loop, path = build_loop(car_fade_s=0.5, cloud_fade_s=1.0), tmp_path / "loop.mkv"
    recorder = VideoRecorder(
        view, loop, view.scene.camera, _SIZE, None, path, _FPS, is_lossless=True)
    rendered = []

    def keep(pictures):
        """Mix as usual, and remember the frame."""
        rendered.append(mix_pictures(pictures))
        return rendered[-1]

    # Act
    with mock.patch("streets_at_night.gpu.video_recorder.mix_pictures", side_effect=keep):
        while not recorder.is_finished:
            recorder.write_frame()

    # Assert
    with imageio.get_reader(path) as reader:
        assert reader.get_meta_data()["fps"] == _FPS
        written = [np.asarray(frame) for frame in reader]
    np.testing.assert_array_equal(written, rendered)


def test_recorder_cancelled_leaves_no_file(view, build_loop, tmp_path):
    # Arrange
    path = tmp_path / "loop.mp4"
    recorder = VideoRecorder(view, build_loop(), view.scene.camera, _SIZE, None, path, _FPS)
    recorder.write_frame()

    # Act
    recorder.cancel()

    # Assert
    assert not path.exists()
