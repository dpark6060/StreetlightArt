"""Glue: a built Scene + config -> city renderer frames (window or offscreen)."""

import typing as t

import numpy as np
import wgpu

from ..camera.camera import Camera
from ..config.schema import SceneConfig
from ..config.vibe_schema import NeonConfig
from ..models.terrain import Terrain
from ..rendering.building_light import lights_buildings
from ..rendering.color_space import srgb255_to_linear
from ..rendering.window_table import build_window_table
from ..scene.car_roads import add_decks
from .car_buffers import CarBuffers, build_glow_match, pack_car_frame, pack_traffic
from .car_renderer import CarFrameInputs
from .city_buffers import CityGeometry, build_city_geometry
from .city_frame import SKY_COLOR, build_stars, get_nearest_building_m, pack_city_frame
from .city_renderer import CityRenderer
from .haze_buffers import STILL_HAZE, build_haze_tiles, get_haze_tile_key, pack_haze
from .light_table import LightTable, build_light_table, drop_cars, evaluate, set_light_ground
from .renderer import get_device
from .vibes import pack_neon
from .window_buffers import WINDOW_BUILDING_FLOATS, WINDOW_FLOOR_FLOATS, pack_window_table


class CityView:
    """A city scene uploaded to the GPU on its terrain, ready to render from any camera.

    Lights go through a LightTable: config edits re-evaluate it in numpy
    (``refresh_lights``), and a re-placed scene swaps it (``set_lights``).
    Windows go through a WindowTable the same way (``refresh_windows``).
    Rebuilt geometry may bring a new terrain (``set_geometry``); lights then
    stand on it.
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
        self._building_keys = geometry.building_keys
        self.refresh_windows()
        self._table = build_light_table(scene, config, terrain, self._decks)
        self._traffic, self._traffic_config = scene.traffic, config
        self._cars: t.Optional[CarBuffers] = None        # packed when cars first drive
        self._parked: t.Optional[LightTable] = None      # the table without cars, ditto
        self._light_key: t.Optional[tuple] = None
        self._nearest_building_m: float = 0.0
        self._haze_tile_key: t.Optional[tuple] = None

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
            placed_scene, placement_config, self._terrain, self._decks
        )
        self._traffic, self._traffic_config = placed_scene.traffic, placement_config
        self._forget_cars()

    def _forget_cars(self) -> None:
        """Evaluate lights and pack cars again on the next frame that needs them."""
        self._cars = self._parked = self._light_key = None

    def draw(  # noqa: PLR0913 - the live view's switches, one caller (Studio)
        self,
        camera: Camera,
        target: wgpu.GPUTextureView,
        size: t.Tuple[int, int],
        high_quality: bool = False,
        reference_width: t.Optional[int] = None,
        shimmer_time: t.Optional[float] = None,
        car_travel: t.Optional[np.ndarray] = None,
        vibe: t.Optional[NeonConfig] = None,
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
            shimmer_time (float, optional): Seconds into the atmospheric
                shimmer of the lights ([heat_haze]); None holds them still.
            car_travel (np.ndarray, optional): (C,) meters each of
                TRAFFIC_CLASSES has driven; None leaves cars where they were
                placed.
            vibe (NeonConfig, optional): Recolor the frame with this vibe's
                settings; its sun stands where the config camera faces.
        """
        if self._traffic is None:
            car_travel = None
        inputs = self._inputs(
            camera, size, high_quality, reference_width=reference_width,
            shimmer_time=shimmer_time, with_cars=car_travel is None,
        )
        cars = None
        if car_travel is not None:
            cars = self._pack_cars(camera, size, reference_width, car_travel)
        self._renderer.render(
            *inputs, target, size, cars=cars, neon=self._pack_neon(vibe))

    def set_geometry(self, geometry: CityGeometry) -> None:
        """Upload rebuilt static geometry (call on the thread that renders).

        Lights move onto the geometry's terrain and bridge decks, and windows
        are picked again for its buildings.

        Args:
            geometry (CityGeometry): From build_city_geometry.
        """
        self._renderer.set_geometry(geometry)
        self._terrain = geometry.terrain
        self._decks = geometry.decks
        self._building_points = geometry.building_points
        self._building_keys = geometry.building_keys
        self.refresh_windows()
        self._table = set_light_ground(self._table, geometry.terrain, geometry.decks)
        self._forget_cars()

    def render_image(
        self, camera: Camera, size: t.Tuple[int, int], high_quality: bool = True,
        vibe: t.Optional[NeonConfig] = None,
    ) -> np.ndarray:
        """Render offscreen to an 8-bit sRGB image (high quality by default).

        Args:
            camera (Camera): Render camera.
            size (tuple[int, int]): (width, height) in pixels.
            high_quality (bool): Area-integrated windows; Export uses True.
            vibe (NeonConfig, optional): As draw().

        Returns:
            np.ndarray: (H, W, 3) uint8 sRGB image.
        """
        return self._renderer.render_offscreen(
            *self._inputs(camera, size, high_quality, encode_srgb=True), size=size,
            neon=self._pack_neon(vibe),
        )

    def _inputs(
        self,
        camera: Camera,
        size: t.Tuple[int, int],
        high_quality: bool,
        encode_srgb: t.Optional[bool] = None,
        reference_width: t.Optional[int] = None,
        shimmer_time: t.Optional[float] = None,
        with_cars: bool = True,
    ) -> tuple:
        """Leading arguments of CityRenderer.render, with its lights brought up to date.

        Lights are evaluated and uploaded only when the camera, size, reference
        width or a light setting changed since the last frame, or cars left the
        lights to drive (``with_cars`` False) or came back.
        """
        width, height = size
        key = (
            tuple(camera.position), tuple(camera.target), camera.fov_deg, size, reference_width,
            with_cars,
        )
        if key != self._light_key:
            table = self._table if with_cars else self._get_parked_table()
            pools, sprites = evaluate(table, self.config, camera, width, reference_width)
            stars = build_stars(camera, width, height, self.config)
            self._renderer.set_lights(pools, sprites, stars)
            self._nearest_building_m = get_nearest_building_m(camera, self._building_points)
            self._light_key = key
        encode = self._encode_srgb if encode_srgb is None else encode_srgb
        frame = pack_city_frame(
            camera, width, height, self.config, encode, high_quality, self._nearest_building_m,
            reference_width,
        )
        return (
            frame, self._pack_haze(width, shimmer_time), srgb255_to_linear(SKY_COLOR),
            lights_buildings(self.config),
        )

    def _pack_neon(self, vibe: t.Optional[NeonConfig]) -> t.Optional[bytes]:
        """The vibe's uniforms, or None without one."""
        return None if vibe is None else pack_neon(self.scene.camera, vibe)

    def _get_parked_table(self) -> LightTable:
        """Every light that isn't a car's."""
        if self._parked is None:
            self._parked = drop_cars(self._table)
        return self._parked

    def _pack_cars(
        self, camera: Camera, size: t.Tuple[int, int], reference_width: t.Optional[int],
        travel: np.ndarray,
    ) -> CarFrameInputs:
        """This frame's inputs to the car pass, with the cars uploaded."""
        if self._cars is None:
            roads = add_decks(self._traffic.roads, self.scene.road_segments, self._decks)
            self._cars = pack_traffic(self._traffic, roads, self._traffic_config)
            self._renderer.set_cars(self._cars)
        return CarFrameInputs(
            pack_car_frame(
                self.config, camera, size, reference_width, self._terrain,
                self._table.ground_slope),
            self._cars.get_shifts(travel),
            build_glow_match(self.config.atmosphere, size[0], reference_width),
        )

    def _pack_haze(self, width: int, shimmer_time: t.Optional[float]) -> bytes:
        """The shimmer uniforms, with the noise tiles they need uploaded."""
        haze = self.config.heat_haze
        if haze is None or shimmer_time is None:
            return STILL_HAZE
        key = get_haze_tile_key(haze)
        if key != self._haze_tile_key:
            self._renderer.set_haze_tiles(build_haze_tiles(haze))
            self._haze_tile_key = key
        return pack_haze(haze, width, shimmer_time)
