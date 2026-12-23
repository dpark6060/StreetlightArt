"""Glue: a built Scene + config -> city renderer frames (window or offscreen)."""

import typing as t

import numpy as np
import wgpu

from ..camera.camera import Camera
from ..config.schema import SceneConfig
from ..models.terrain import Terrain
from ..rendering.building_light import lights_buildings
from ..rendering.color_space import srgb255_to_linear
from ..rendering.window_table import BuildingKeys, build_window_table
from .city_buffers import CityGeometry, build_city_geometry
from .city_frame import SKY_COLOR, build_stars, get_nearest_building_m, pack_city_frame
from .city_renderer import CityRenderer
from .light_table import build_light_table, evaluate, set_light_ground
from .renderer import get_device
from .window_buffers import WINDOW_BUILDING_FLOATS, WINDOW_FLOOR_FLOATS, pack_window_table


class CityView:
    """A city scene uploaded to the GPU on its terrain, ready to render from any camera.

    Lights go through a LightTable: config edits re-evaluate it in numpy
    (``refresh_lights``), and a re-placed scene swaps it (``set_lights``).
    Windows go through a WindowTable the same way (``refresh_windows``).
    Rebuilt geometry may bring a new terrain (``set_geometry``); lights then
    stand on it. Car head/taillight facing is resolved for the scene camera.
    """

    def __init__(
        self,
        scene: t.Any,
        config: SceneConfig,
        output_format: str,
        terrain: Terrain,
        device: t.Optional[wgpu.GPUDevice] = None,
    ) -> None:
        """Upload the scene's static geometry.

        Args:
            scene: Built Scene.
            config (SceneConfig): Working config.
            output_format (str): Output texture format.
            terrain (Terrain): Ground under the scene.
            device (wgpu.GPUDevice, optional): Defaults to the shared device.
        """
        self.scene = scene
        self.config = config
        self._encode_srgb = not output_format.endswith("-srgb")
        self._renderer = CityRenderer(device or get_device(), output_format)
        geometry = build_city_geometry(scene, config, terrain)
        self._renderer.set_geometry(geometry)
        self._terrain = terrain
        self._decks = geometry.decks
        self._building_points = geometry.building_points
        self._building_keys = BuildingKeys.from_buildings(scene.buildings)
        self.refresh_windows()
        self._table = build_light_table(scene, config, scene.camera, terrain, self._decks)
        self._light_key: t.Optional[tuple] = None
        self._light_cache: t.Tuple[np.ndarray, np.ndarray, np.ndarray, float] = ()

    def refresh_lights(self) -> None:
        """Re-evaluate every light from the config on the next frame."""
        self._light_key = None

    def refresh_windows(self) -> None:
        """Re-evaluate the window table from the config and upload it."""
        if self.config.windows is None:
            self._renderer.set_windows(
                np.zeros((1, WINDOW_BUILDING_FLOATS), dtype=np.float32),
                np.zeros((1, WINDOW_FLOOR_FLOATS), dtype=np.float32),
            )
            return
        table = build_window_table(self._building_keys, self.config.windows)
        self._renderer.set_windows(*pack_window_table(table))

    def set_lights(self, placed_scene: t.Any, placement_config: SceneConfig) -> None:
        """Swap in lights from a re-placed scene (same roads and buildings).

        Args:
            placed_scene: Scene whose lights and car_pairs were re-placed.
            placement_config (SceneConfig): The config they were placed with
                (the table recovers each light's random draws against it).
        """
        self._table = build_light_table(
            placed_scene, placement_config, self.scene.camera, self._terrain, self._decks
        )
        self._light_key = None

    def draw(
        self,
        camera: Camera,
        target: wgpu.GPUTextureView,
        size: t.Tuple[int, int],
        high_quality: bool = False,
        reference_width: t.Optional[int] = None,
    ) -> None:
        """Render one frame into a texture view.

        Args:
            camera (Camera): Render camera.
            target (wgpu.GPUTextureView): Output view.
            size (tuple[int, int]): (width, height) in pixels.
            high_quality (bool): Area-integrated windows (as the CPU and
                Export render them) instead of the cheaper point test.
            reference_width (int, optional): Give light cores, glows and the
                horizon glow band the share of the frame's light they have in
                a frame this wide (the export); None sizes them in this
                frame's own pixels.
        """
        inputs = self._inputs(camera, size, high_quality, reference_width=reference_width)
        self._renderer.render(*inputs, target, size)

    def set_geometry(self, geometry: CityGeometry) -> None:
        """Upload rebuilt static geometry (call on the thread that renders).

        Lights move onto the geometry's terrain and bridge decks.

        Args:
            geometry (CityGeometry): From build_city_geometry.
        """
        self._renderer.set_geometry(geometry)
        self._terrain = geometry.terrain
        self._decks = geometry.decks
        self._building_points = geometry.building_points
        self._table = set_light_ground(self._table, geometry.terrain, geometry.decks)
        self._light_key = None

    def render_image(
        self, camera: Camera, size: t.Tuple[int, int], high_quality: bool = True
    ) -> np.ndarray:
        """Render offscreen to an 8-bit sRGB image (high quality by default).

        Args:
            camera (Camera): Render camera.
            size (tuple[int, int]): (width, height) in pixels.
            high_quality (bool): Area-integrated windows; Export uses True.

        Returns:
            np.ndarray: (H, W, 3) uint8 sRGB image.
        """
        return self._renderer.render_offscreen(
            *self._inputs(camera, size, high_quality, encode_srgb=True), size=size
        )

    def _inputs(
        self,
        camera: Camera,
        size: t.Tuple[int, int],
        high_quality: bool,
        encode_srgb: t.Optional[bool] = None,
        reference_width: t.Optional[int] = None,
    ) -> tuple:
        """Leading arguments of CityRenderer.render; lights cached per camera and reference width."""
        width, height = size
        key = (
            tuple(camera.position), tuple(camera.target), camera.fov_deg, size, reference_width,
        )
        if key != self._light_key:
            pools, sprites = evaluate(self._table, self.config, camera, width, reference_width)
            stars = build_stars(camera, width, height, self.config)
            nearest = get_nearest_building_m(camera, self._building_points)
            self._light_cache = (pools, sprites, stars, nearest)
            self._light_key = key
        pools, sprites, stars, nearest = self._light_cache
        encode = self._encode_srgb if encode_srgb is None else encode_srgb
        frame = pack_city_frame(
            camera, width, height, self.config, encode, high_quality, nearest, reference_width
        )
        return (
            frame, pools, sprites, stars, srgb255_to_linear(SKY_COLOR),
            lights_buildings(self.config),
        )
