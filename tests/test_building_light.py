# Radical
"""Tests for the light building walls and roofs catch in the CPU render."""

import typing as t
from unittest import mock

import numpy as np
import pytest

from streets_at_night.camera.camera import Camera
from streets_at_night.camera.projection import project_points
from streets_at_night.models.building import Building
from streets_at_night.models.illumination import (
    BeamIllumination,
    ConeIllumination,
    DirectionalConeIllumination,
    IlluminationModel,
)
from streets_at_night.models.light_source import LightSource
from streets_at_night.rendering import building_light
from streets_at_night.rendering.building_light import (
    POLE_WALL_GAIN,
    BuildingSurfaces,
    SurfacePoints,
    get_caught_light,
)
from streets_at_night.rendering.illumination_pass import _physical_falloff, compute_pool_peak
from streets_at_night.rendering.pillow_backend import PillowBackend
from streets_at_night.rendering.raycast import build_ground_gbuffer
from streets_at_night.rendering.render_pipeline import get_export_pass_names, get_export_passes

_SIZE = (160, 120)
_SOUTH = (0.0, -1.0)
_NORTH = (0.0, 1.0)


@pytest.fixture
def camera() -> Camera:
    """Camera south of the origin, looking down at it."""
    return Camera(
        position=np.array([5.0, -60.0, 40.0]), target=np.array([5.0, 0.0, 5.0]),
        fov_deg=60.0, aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=2000.0,
    )


@pytest.fixture
def scene(default_scene_config) -> mock.MagicMock:
    """A 10 x 10 x 12 m building with its south wall on y = 0, and no lights."""
    building = Building(
        footprint=np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]),
        height=12.0, building_kind="retail", window_seed=7, zone_class="commercial",
    )
    default_scene_config.windows = None
    mock_scene = mock.MagicMock()
    mock_scene.config = default_scene_config
    mock_scene.lights = []
    mock_scene.get_lights_aabb.return_value = (-100.0, -100.0, 100.0, 100.0)
    mock_scene.get_buildings_in_rect.return_value = [building]
    return mock_scene


def _get_light(
    position: tuple[float, float, float], model: IlluminationModel | None = None
) -> LightSource:
    """A white light, by default a streetlight with a 140 degree beam.

    Args:
        position: ENU position in meters.
        model: Pool model.

    Returns:
        LightSource: The light.
    """
    return LightSource(
        position=np.array(position), color=(255, 255, 255), brightness=1.0, size=0.0,
        glow_radius=0.0, illumination_intensity=1.0,
        illumination=model or BeamIllumination(140.0),
    )


def _get_points(
    xyz: list[tuple[float, float, float]], normal: tuple[float, float] | None = None
) -> SurfacePoints:
    """Points on a wall, or on a roof when no normal is given.

    Args:
        xyz: Positions in meters.
        normal: Direction the wall faces.

    Returns:
        SurfacePoints: The points.
    """
    return SurfacePoints(
        np.array(xyz, dtype=np.float32),
        np.tile(np.array(normal or (0.0, 0.0), dtype=np.float32), (len(xyz), 1)),
        np.full(len(xyz), normal is None),
    )


def _render_light_layer(scene: mock.MagicMock, camera: Camera, no_lights: bool = False) -> np.ndarray:
    """Run the export's building pass and what follows it, up to the lights pass.

    Args:
        scene: The scene.
        camera: Render camera.
        no_lights: As ``--no-lights``.

    Returns:
        np.ndarray: (H, W, 3) linear light added.
    """
    backend = PillowBackend(*_SIZE)
    passes = zip(get_export_pass_names(no_lights), get_export_passes(no_lights=no_lights))
    for name, render_pass in passes:
        if name in ("buildings", "illumination"):
            render_pass(scene, camera, backend)
    return backend._light


def _get_pixel(camera: Camera, point: tuple[float, float, float]) -> tuple[int, int]:
    """(row, col) of a world point.

    Args:
        camera: Render camera.
        point: ENU position in meters.

    Returns:
        tuple[int, int]: Array index into a frame of _SIZE.
    """
    screen, _ = project_points(
        np.array([point]), camera.get_view_matrix(), camera.get_projection_matrix(), _SIZE)
    return int(round(screen[0, 1])), int(round(screen[0, 0]))


def test_get_caught_light_wall_only_lit_from_in_front(scene, camera):
    """A light lights the wall facing it, not one facing away at the same place."""
    # Arrange
    scene.lights = [_get_light((5.0, -6.0, 9.0))]

    # Act
    facing = get_caught_light(_get_points([(5.0, 0.0, 1.0)], _SOUTH), scene, camera)
    away = get_caught_light(_get_points([(5.0, 0.0, 1.0)], _NORTH), scene, camera)

    # Assert
    assert facing.min() > 0.05
    assert away.max() == 0.0


def test_get_caught_light_wall_fades_with_height(scene, camera):
    """The wash is strongest at the ground and gone well up the wall."""
    # Arrange
    scene.lights = [_get_light((5.0, -6.0, 9.0))]
    heights = _get_points([(5.0, 0.0, z) for z in (0.5, 3.0, 5.0, 11.0)], _SOUTH)

    # Act
    light = get_caught_light(heights, scene, camera)[:, 0]

    # Assert
    assert light[0] > light[1] > light[2] > 0.0
    assert light[3] == 0.0


@pytest.mark.parametrize("distance, ratio", [(4.0, 1.0), (8.0, 1.0), (12.0, 1.5)])
def test_get_caught_light_wall_gains_with_distance_over_pole_height(
    scene, camera, distance, ratio
):
    """Light meets a far wall more squarely than the ground; within a pole height it's flat."""
    # Arrange — an 8 m pole straight in front of the wall; the pool's own falloff there
    scene.lights = [_get_light((5.0, -distance, 8.0))]
    ground = _physical_falloff(np.array([distance]), 8.0, 8.0 * np.tan(np.radians(70.0)))[0]
    peak = compute_pool_peak(
        scene.lights[0], scene.config.atmosphere.illumination_brightness, camera.position,
        scene.config.atmosphere.falloff_distance)

    # Act
    light = get_caught_light(_get_points([(5.0, 0.0, 0.0)], _SOUTH), scene, camera)

    # Assert
    np.testing.assert_allclose(light, POLE_WALL_GAIN * ratio * ground * peak, rtol=1e-4)


def test_get_caught_light_roof_only_lit_from_above(scene, camera):
    """A light 9 m up lights a 4 m roof and not a 10 m one."""
    # Arrange
    scene.lights = [_get_light((5.0, 5.0, 9.0))]

    # Act
    light = get_caught_light(_get_points([(5.0, 5.0, 4.0), (5.0, 5.0, 10.0)]), scene, camera)

    # Assert
    assert light[0].min() > 0.05
    assert light[1].max() == 0.0


def test_get_caught_light_roof_pool_narrows_toward_the_light(scene, camera):
    """The beam is a cone: a roof halfway up it is lit over half the ground's radius."""
    # Arrange — a 90 degree beam 10 m up reaches 10 m on the ground, 5 m at half height
    scene.lights = [_get_light((0.0, 0.0, 10.0), BeamIllumination(90.0))]

    # Act
    light = get_caught_light(_get_points([(4.0, 0.0, 5.0), (6.0, 0.0, 5.0)]), scene, camera)

    # Assert
    assert light[0].min() > 0.0
    assert light[1].max() == 0.0


def test_get_caught_light_headlights_light_the_wall_they_point_at(scene, camera):
    """A car driving at a wall lights it; one driving away doesn't."""
    # Arrange
    wall = _get_points([(5.0, 0.0, 0.5)], _SOUTH)

    # Act
    light = {}
    for name, direction in (("toward", _NORTH), ("away", _SOUTH)):
        cone = DirectionalConeIllumination(direction, 25.0, 40.0, 1.5, 0.3)
        scene.lights = [_get_light((5.0, -8.0, 0.7), cone)]
        light[name] = get_caught_light(wall, scene, camera)

    # Assert
    assert light["toward"].min() > 0.05
    assert light["away"].max() == 0.0


def test_get_caught_light_ignores_signs_and_storefronts(scene, camera):
    """Their cone pools light only the ground."""
    # Arrange
    scene.lights = [_get_light((5.0, -1.0, 3.0), ConeIllumination(12.0, 1.0, 0.5))]

    # Act
    light = get_caught_light(_get_points([(5.0, 0.0, 1.0)], _SOUTH), scene, camera)

    # Assert
    assert light.max() == 0.0


def test_get_caught_light_same_in_small_chunks(scene, camera, monkeypatch):
    """Splitting the point-light pairs up doesn't lose or repeat any."""
    # Arrange — points over several grid cells, lights of two fixtures
    rng = np.random.default_rng(3)
    xyz = np.c_[rng.uniform(-40.0, 40.0, (300, 2)), rng.uniform(0.0, 6.0, 300)]
    points = _get_points([tuple(p) for p in xyz], _SOUTH)
    scene.lights = [
        _get_light((x, y, 9.0), BeamIllumination(beam))
        for x in (-30.0, 0.0, 30.0) for y in (-40.0, -10.0) for beam in (120.0, 140.0)
    ]
    whole = get_caught_light(points, scene, camera)
    monkeypatch.setattr(building_light, "_PAIRS_PER_CHUNK", 7)

    # Act
    chunked = get_caught_light(points, scene, camera)

    # Assert
    assert (whole.max(axis=1) > 0.0).sum() > 50
    np.testing.assert_allclose(chunked, whole, rtol=1e-5)


@pytest.mark.parametrize("normal", [_SOUTH, (-0.6, -0.8), (0.6, -0.8)])
def test_building_surfaces_points_lie_on_the_wall_behind_each_pixel(camera, normal):
    """Each pixel's point is on the wall's plane and projects back onto the pixel."""
    # Arrange — a 10 m wall through (5, 0), seen from the south at three angles
    along = np.array([-normal[1], normal[0]]) * 5.0
    p0, p1 = np.array([5.0, 0.0]) - along, np.array([5.0, 0.0]) + along
    corners = np.array([[*p0, 0.0], [*p1, 0.0], [*p1, 8.0], [*p0, 8.0]])
    view, projection = camera.get_view_matrix(), camera.get_projection_matrix()
    screen, _ = project_points(corners, view, projection, _SIZE)
    surfaces = BuildingSurfaces(*_SIZE)
    surfaces.add_face([tuple(p) for p in screen], corners, normal)

    # Act
    points = surfaces.get_points(build_ground_gbuffer(camera, *_SIZE), camera)

    # Assert
    rows, cols = np.nonzero(surfaces.get_mask())
    back, _ = project_points(points.xyz.astype(np.float64), view, projection, _SIZE)
    assert len(rows) > 100
    np.testing.assert_allclose((points.xyz[:, :2] - p0) @ np.array(normal), 0.0, atol=0.6)
    assert np.median(np.abs(back - np.c_[cols, rows])) < 0.05
    assert np.abs(back - np.c_[cols, rows]).max() < 1.5


def test_building_surfaces_later_face_hides_earlier_one(camera):
    """Faces come far to near, so a pixel belongs to the last face drawn on it."""
    # Arrange
    surfaces = BuildingSurfaces(*_SIZE)
    square = [(40.0, 40.0), (100.0, 40.0), (100.0, 80.0), (40.0, 80.0)]
    surfaces.add_face(square, np.array([[0.0, 50.0, 0.0], [10.0, 50.0, 9.0]]), _SOUTH)
    surfaces.add_face(square, np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 9.0]]), _SOUTH)

    # Act
    points = surfaces.get_points(build_ground_gbuffer(camera, *_SIZE), camera)

    # Assert
    assert len(points.xyz) > 0
    assert (points.xyz[:, 1] == 0.0).all()


def test_export_more_reflectance_is_brighter(scene, camera):
    """The wall's light grows with the setting; the ground's stays the same."""
    # Arrange
    scene.lights = [_get_light((5.0, -6.0, 9.0))]
    wall, ground = _get_pixel(camera, (5.0, 0.0, 1.5)), _get_pixel(camera, (5.0, -8.0, 0.0))
    layers = {}

    # Act
    for reflectance in (0.2, 0.8):
        scene.config.buildings.reflectance = reflectance
        layers[reflectance] = _render_light_layer(scene, camera)

    # Assert
    np.testing.assert_allclose(layers[0.8][wall], 4.0 * layers[0.2][wall], rtol=0.01)
    assert layers[0.2][wall].min() > 0.0
    np.testing.assert_array_equal(layers[0.8][ground], layers[0.2][ground])


def test_export_lit_buildings_hide_the_pools_behind_them(scene, camera):
    """A pool on the ground behind the building shows through it only at reflectance 0."""
    # Arrange — the roof's middle hides the ground about 24 m further north
    scene.lights = [_get_light((5.0, 30.0, 9.0))]
    roof = _get_pixel(camera, (5.0, 5.0, 12.0))

    # Act
    scene.config.buildings.reflectance = 0.0
    unlit = _render_light_layer(scene, camera)
    scene.config.buildings.reflectance = 0.4
    lit = _render_light_layer(scene, camera)

    # Assert
    assert unlit[roof].min() > 0.0
    assert lit[roof].max() == 0.0


@pytest.mark.parametrize("reflectance, no_lights", [(0.0, False), (0.4, True)])
def test_export_skips_building_light(scene, camera, reflectance, no_lights):
    """At 0 the passes run exactly as without the feature, and --no-lights stays dark."""
    # Arrange
    scene.lights = [_get_light((5.0, -6.0, 9.0))]
    scene.config.buildings.reflectance = reflectance

    # Act
    with mock.patch.object(building_light, "BuildingSurfaces", autospec=True) as mock_surfaces:
        layer = _render_light_layer(scene, camera, no_lights)

    # Assert
    mock_surfaces.assert_not_called()
    assert (layer.max() > 0.0) == (not no_lights)
