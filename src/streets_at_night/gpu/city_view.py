"""Glue: a built Scene + config -> city renderer frames (window or offscreen)."""

import dataclasses
import math
import typing as t

import numpy as np
import wgpu

from ..camera.camera import Camera
from ..config.schema import HeatHazeConfig, SceneConfig
from ..config.vibe_schema import VibeConfig
from ..models.terrain import Terrain
from ..models.water import Water
from ..rendering.color_space import srgb255_to_linear
from ..rendering.window_table import build_window_table
from ..scene.car_roads import add_decks
from ..scene.storm import pick_strike
from ..scene.weather_motion import WeatherMoment, WeatherMotion
from .car_buffers import CarBuffers, build_glow_match, pack_car_frame, pack_traffic
from .car_renderer import CarFrameInputs
from .city_buffers import CityGeometry, build_city_geometry
from .city_frame import (
    MOON_ANGLE,
    SKY_COLOR,
    build_stars,
    get_nearest_building_m,
    marks_buildings,
    pack_city_frame,
)
from .city_renderer import CityRenderer
from .fixed_lights import LightFrameInputs, build_light_frame
from .haze_buffers import STILL_HAZE, build_haze_tiles, get_haze_tile_key, pack_haze
from .light_table import (
    LightTable,
    build_fixed_lights,
    build_light_table,
    evaluate,
    get_light_output,
    pick_lights,
    set_light_ground,
    set_light_water,
)
from .night_sky import (
    SKY_STAR_FLOATS,
    build_sky_stars,
    drop_hidden_screen_stars,
    drop_hidden_sky_stars,
    pack_moon,
)
from .renderer import get_device
from .sky_glow import SkyGlow
from .vibe_uniforms import get_disc_direction, pack_vibe
from .video_loop import CityMoment
from .water_frame import MirrorKind, WaterFrame, WaterQuality, get_quality, pack_water
from .water_waves import WaveTile
from .weather_frame import WeatherFrame, build_weather_frame, get_haze_per_m, get_star_share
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
        water: t.Optional[Water] = None,
    ) -> None:
        """Upload the scene's static geometry.

        Args:
            scene: Built Scene.
            config (SceneConfig): Working config.
            output_format (str): Output texture format.
            terrain (Terrain): Ground under the scene.
            device (wgpu.GPUDevice, optional): Defaults to the shared device.
            water (Water, optional): Water that reflects.
        """
        self.scene = scene
        self.config = config
        self._encode_srgb = not output_format.endswith("-srgb")
        self._renderer = CityRenderer(device or get_device(), output_format)
        geometry = build_city_geometry(scene, config, terrain, water)
        self._renderer.set_geometry(geometry)
        self._terrain = terrain
        self._water = water
        self._has_water = geometry.water_map is not None
        self._wave_tile = WaveTile()
        self._waves: t.List[np.ndarray] = []
        self._wave_key: t.Optional[tuple] = None
        self._decks = geometry.decks
        self._building_points = geometry.building_points
        self._building_keys = geometry.building_keys
        self.refresh_windows()
        self._table = self._place_by_water(
            build_light_table(scene, config, terrain, self._decks))
        self._traffic, self._traffic_config = scene.traffic, config
        self._cars: t.Optional[CarBuffers] = None        # packed when cars first drive
        self._tables: t.Dict[t.Tuple[bool, bool], LightTable] = {}  # parts of it, see _get_table
        self._light_key: t.Optional[tuple] = None        # what the uploaded lights are for
        self._sky_star_key: t.Optional[tuple] = None     # what the uploaded sky stars are for
        self._has_fixed_lights: bool = False             # uploaded for lights_on_gpu
        self._nearest_building_m: float = 0.0
        self._haze_tile_key: t.Optional[tuple] = None
        self._sky_glow: t.Optional[SkyGlow] = None       # made when clouds first need it

    @property
    def has_cars(self) -> bool:
        """True when the scene has cars that can drive."""
        return self._traffic is not None and len(self._traffic) > 0

    @property
    def has_water(self) -> bool:
        """True when the drawn geometry has water that ripples."""
        return self._has_water

    def refresh_lights(self) -> None:
        """Re-evaluate every light from the config on the next frame."""
        self._light_key = self._sky_glow = None
        self._has_fixed_lights = False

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
        self._table = self._place_by_water(build_light_table(
            placed_scene, placement_config, self._terrain, self._decks
        ))
        self._traffic, self._traffic_config = placed_scene.traffic, placement_config
        self._forget_cars()

    def _place_by_water(self, table: LightTable) -> LightTable:
        """The table with the water each lamp shows in."""
        return set_light_water(table, self._water, self._terrain, self.scene.buildings)

    def _forget_cars(self) -> None:
        """Evaluate lights and pack cars again on the next frame that needs them."""
        self._cars = None
        self._tables = {}
        self.refresh_lights()

    def draw(  # noqa: PLR0913 - the live view's switches, one caller (Studio)
        self,
        camera: Camera,
        target: wgpu.GPUTextureView,
        size: t.Tuple[int, int],
        high_quality: bool = False,
        reference_width: t.Optional[int] = None,
        shimmer_time: t.Optional[float] = None,
        car_travel: t.Optional[np.ndarray] = None,
        vibe: t.Optional[VibeConfig] = None,
        weather: t.Optional[WeatherMoment] = None,
        water_time: float = 0.0,
        mirror: MirrorKind = MirrorKind.FULL,
        lights_on_gpu: bool = False,
        mirror_brightness: float = 1.0,
        patch_m: float = 0.0,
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
            vibe (VibeConfig, optional): Recolor the frame with this vibe's
                settings; its sun stands where the config camera faces.
            weather (WeatherMoment, optional): How far the weather that is on has
                moved; None shows it as a still picture does.
            water_time (float): Seconds the ripples on the water have moved.
            mirror (MirrorKind): How buildings are drawn in water.
            lights_on_gpu (bool): Work out how lights look from this camera on the
                GPU: the same picture but for rounding, and much faster when the
                camera moves.
            mirror_brightness (float): Brightness of buildings in water, times
                their setting.
            patch_m (float): Meters the water's calm and rough patches have
                drifted with the wind.
        """
        if self._traffic is None:
            car_travel = None
        inputs = self._inputs(
            camera, size, high_quality, reference_width=reference_width,
            shimmer_time=shimmer_time, with_cars=car_travel is None, vibe=vibe,
            lights_on_gpu=lights_on_gpu,
        )
        fixed = None
        if lights_on_gpu:
            fixed = self._see_fixed_lights(camera, size, reference_width)
        cars = None
        if car_travel is not None:
            cars = self._pack_cars(camera, size, reference_width, car_travel)
        self._renderer.render(
            *inputs, target, size, cars=cars, fixed=fixed, neon=self._pack_vibe(vibe),
            moon=self._pack_moon(vibe),
            weather=self._build_weather(camera, weather, high_quality),
            water=self._build_water(
                water_time, get_quality(mirror, high_quality), mirror_brightness, patch_m))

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
        self._water = geometry.water
        self._has_water = geometry.water_map is not None
        self._table = self._place_by_water(
            set_light_ground(self._table, geometry.terrain, geometry.decks))
        self._forget_cars()

    def render_image(
        self, camera: Camera, size: t.Tuple[int, int], high_quality: bool = True,
        vibe: t.Optional[VibeConfig] = None, motion: t.Optional[WeatherMotion] = None,
        water_time: float = 0.0, patch_m: float = 0.0,
    ) -> np.ndarray:
        """Render offscreen to an 8-bit sRGB image (high quality by default).

        Args:
            camera (Camera): Render camera.
            size (tuple[int, int]): (width, height) in pixels.
            high_quality (bool): Area-integrated windows; Export uses True.
            vibe (VibeConfig, optional): As draw().
            motion (WeatherMotion, optional): How far the weather has moved.
            water_time (float): As draw().
            patch_m (float): As draw().

        Returns:
            np.ndarray: (H, W, 3) uint8 sRGB image.
        """
        return self._renderer.render_offscreen(
            *self._inputs(camera, size, high_quality, encode_srgb=True, vibe=vibe), size=size,
            neon=self._pack_vibe(vibe), moon=self._pack_moon(vibe),
            weather=self._build_weather(camera, self.get_still_weather(motion), high_quality),
            water=self._build_water(
                water_time, get_quality(MirrorKind.FULL, high_quality), patch_m=patch_m),
        )

    def render_moment(
        self, camera: Camera, size: t.Tuple[int, int], moment: CityMoment,
        vibe: t.Optional[VibeConfig] = None,
    ) -> np.ndarray:
        """Render one frame of a video offscreen, in High quality.

        Args:
            camera (Camera): Render camera.
            size (tuple[int, int]): (width, height) in pixels.
            moment (CityMoment): Where everything that moves is.
            vibe (VibeConfig, optional): As draw().

        Returns:
            np.ndarray: (H, W, 3) uint8 sRGB image.
        """
        car_travel = moment.car_travel if self.has_cars else None
        frame, _, *rest = self._inputs(
            camera, size, high_quality=True, encode_srgb=True, with_cars=car_travel is None,
            vibe=vibe)
        cars = None
        if car_travel is not None:
            cars = self._pack_cars(camera, size, None, car_travel)
        return self._renderer.render_offscreen(
            frame, self._pack_haze(size[0], moment.shimmer_s, moment.haze), *rest, size=size,
            neon=self._pack_vibe(vibe), moon=self._pack_moon(vibe), cars=cars,
            weather=self._build_weather(camera, moment.weather, high_quality=True),
            water=self._build_water(
                moment.water_s, get_quality(MirrorKind.FULL, True), patch_m=moment.patch_m),
        )

    def get_still_weather(self, motion: t.Optional[WeatherMotion] = None) -> WeatherMoment:
        """The weather as a still picture shows it, with the strike picked for it.

        Args:
            motion (WeatherMotion, optional): How far it has moved; None is not at all.

        Returns:
            WeatherMoment: The weather.
        """
        strike = pick_strike(self.config.weather.lightning, self.scene.camera.target[:2])
        return WeatherMoment(motion or WeatherMotion(), strike)

    def _build_weather(
        self, camera: Camera, moment: t.Optional[WeatherMoment], high_quality: bool
    ) -> t.Optional[WeatherFrame]:
        """What the weather passes draw, or None in fine weather."""
        if not self.config.weather.is_on:
            return None
        if self._sky_glow is None:
            self._sky_glow = SkyGlow(*get_light_output(self._table, self.config, self.scene.camera))
        return build_weather_frame(
            self.config.weather, moment or self.get_still_weather(), camera, self._terrain,
            self.scene.camera.target[:2], self._sky_glow, high_quality)

    def _build_water(
        self, time_s: float, quality: WaterQuality, mirror_brightness: float = 1.0,
        patch_m: float = 0.0,
    ) -> t.Optional[WaterFrame]:
        """The water's ripples at a moment, or None when the geometry has no water."""
        if not self._has_water:
            return None
        water = self.config.water
        key = (time_s, water.ripple_m, water.loop_s)
        if key != self._wave_key:
            self._waves, self._wave_key = self._wave_tile.get_levels(*key), key
        uniforms = pack_water(
            water, self.config.weather.wind.from_deg, quality, mirror_brightness, patch_m)
        return WaterFrame(uniforms, self._waves, quality)

    def _inputs(
        self,
        camera: Camera,
        size: t.Tuple[int, int],
        high_quality: bool,
        encode_srgb: t.Optional[bool] = None,
        reference_width: t.Optional[int] = None,
        shimmer_time: t.Optional[float] = None,
        with_cars: bool = True,
        vibe: t.Optional[VibeConfig] = None,
        lights_on_gpu: bool = False,
    ) -> tuple:
        """Leading arguments of CityRenderer.render, with its lights brought up to date.

        Lights are evaluated and uploaded only when the camera, size, reference
        width or a light setting changed since the last frame, or cars left the
        lights to drive (``with_cars`` False) or came back. With ``lights_on_gpu``
        only parked cars are.
        """
        width, height = size
        self._update_sky_stars(vibe)
        self._update_lights(camera, size, reference_width, with_cars, lights_on_gpu, vibe)
        encode = self._encode_srgb if encode_srgb is None else encode_srgb
        light_angle, star_gain = MOON_ANGLE, 1.0
        if vibe is not None:
            east, north, _ = get_disc_direction(self.scene.camera, vibe.time_of_day.disc)
            light_angle, star_gain = math.atan2(north, east), vibe.time_of_day.sky.stars
        frame = pack_city_frame(
            camera, width, height, self.config, encode, high_quality, self._nearest_building_m,
            reference_width, vibe is not None, light_angle,
            star_gain * get_star_share(self.config.weather), self._has_water,
        )
        return (
            frame, self._pack_haze(width, shimmer_time), srgb255_to_linear(SKY_COLOR),
            marks_buildings(self.config, vibe is not None, self._has_water),
            self._get_wall_glow_reach(),
        )

    def _update_lights(
        self, camera: Camera, size: t.Tuple[int, int], reference_width: t.Optional[int],
        with_cars: bool, lights_on_gpu: bool, vibe: t.Optional[VibeConfig],
    ) -> None:
        """Evaluate and upload the lights if what they depend on has changed.

        Args:
            camera: Render camera.
            size: (width, height) in pixels.
            reference_width: As draw().
            with_cars: Include the cars, where they were placed.
            lights_on_gpu: Leave out all but the cars.
            vibe: As draw().
        """
        haze_per_m = get_haze_per_m(self.config.weather)
        has_real_sky = self._has_real_sky(vibe)
        moon = self.config.moon if self._has_moon(vibe) and not has_real_sky else None
        key = (
            tuple(camera.position), tuple(camera.target), camera.fov_deg, size, reference_width,
            with_cars, haze_per_m, lights_on_gpu, has_real_sky,
            moon and (moon.side_deg, moon.height_deg, moon.radius_deg),
        )
        if key == self._light_key:
            return
        table = self._get_table(with_cars, with_fixed=not lights_on_gpu)
        pools, sprites = evaluate(
            table, self.config, camera, size[0], reference_width, haze_per_m)
        stars = build_stars(camera, *size, self.config)
        if has_real_sky:
            stars = stars[:0]
        elif moon is not None:
            stars = drop_hidden_screen_stars(stars, camera, size, self.scene.camera, moon)
        self._renderer.set_lights(pools, sprites, stars)
        if self._has_water:
            self._renderer.set_water_lamps(sprites[~np.isnan(sprites[:, 3])])
        self._nearest_building_m = get_nearest_building_m(camera, self._building_points)
        self._light_key = key

    def _has_moon(self, vibe: t.Optional[VibeConfig]) -> bool:
        """True when the normal look's moon shows. A vibe has its own sky."""
        return vibe is None and self.config.moon.enabled

    def _has_real_sky(self, vibe: t.Optional[VibeConfig]) -> bool:
        """True when stars are fixed in the sky instead of on the screen."""
        stars = self.config.stars
        return vibe is None and stars is not None and stars.stars_enabled and stars.real_sky

    def _pack_moon(self, vibe: t.Optional[VibeConfig]) -> t.Optional[bytes]:
        """The moon's uniforms, or None without one."""
        return pack_moon(self.scene.camera, self.config.moon) if self._has_moon(vibe) else None

    def _update_sky_stars(self, vibe: t.Optional[VibeConfig]) -> None:
        """Upload the stars fixed in the sky if what they depend on has changed."""
        key = None
        moon = self.config.moon if self._has_moon(vibe) else None
        if self._has_real_sky(vibe):
            key = (
                dataclasses.astuple(self.config.stars), self.config.seed,
                moon and (moon.side_deg, moon.height_deg, moon.radius_deg))
        if key == self._sky_star_key:
            return
        self._sky_star_key = key
        if key is None:
            self._renderer.set_sky_stars(np.zeros((0, SKY_STAR_FLOATS), dtype=np.float32))
            return
        stars = build_sky_stars(self.config.stars, self.config.seed)
        if moon is not None:
            stars = drop_hidden_sky_stars(stars, self.scene.camera, moon)
        self._renderer.set_sky_stars(stars)

    def _see_fixed_lights(
        self, camera: Camera, size: t.Tuple[int, int], reference_width: t.Optional[int]
    ) -> LightFrameInputs:
        """This frame's inputs to the pass over fixed lights, with the lights uploaded."""
        if not self._has_fixed_lights:
            table = self._get_table(with_cars=False, with_fixed=True)
            self._renderer.set_fixed_lights(*build_fixed_lights(table, self.config, camera))
            self._has_fixed_lights = True
        return build_light_frame(
            self.config, camera, size, reference_width, get_haze_per_m(self.config.weather))

    def _get_wall_glow_reach(self) -> t.Optional[float]:
        """How far windows' light spreads on walls (m), or None when they cast none."""
        windows = self.config.windows
        if self.config.buildings is None or windows is None or windows.wall_glow <= 0.0:
            return None
        return windows.wall_glow_reach_m

    def _pack_vibe(self, vibe: t.Optional[VibeConfig]) -> t.Optional[bytes]:
        """The vibe's uniforms, or None without one."""
        return None if vibe is None else pack_vibe(self.scene.camera, vibe)

    def _get_table(self, with_cars: bool, with_fixed: bool) -> LightTable:
        """The lights of cars, all others, or both or none (light_table.pick_lights)."""
        if with_cars and with_fixed:
            return self._table
        key = with_cars, with_fixed
        if key not in self._tables:
            self._tables[key] = pick_lights(self._table, *key)
        return self._tables[key]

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
                self._get_hazy_config(), camera, size, reference_width, self._terrain,
                self._table.ground_slope),
            self._cars.get_shifts(travel),
            build_glow_match(self.config.atmosphere, size[0], reference_width),
        )

    def _get_hazy_config(self) -> SceneConfig:
        """The config with rain and snow in its air, for lights the GPU works out."""
        haze_per_m = get_haze_per_m(self.config.weather)
        if haze_per_m == 0.0:
            return self.config
        atmos = self.config.atmosphere
        falloff = 1.0 / (1.0 / atmos.falloff_distance + haze_per_m)
        return dataclasses.replace(
            self.config, atmosphere=dataclasses.replace(atmos, falloff_distance=falloff))

    def _pack_haze(
        self, width: int, shimmer_time: t.Optional[float],
        haze: t.Optional[HeatHazeConfig] = None,
    ) -> bytes:
        """The shimmer uniforms, with the noise tiles they need uploaded.

        Args:
            width: Output width in pixels.
            shimmer_time: Seconds into the shimmer; None holds the lights still.
            haze: Settings to use instead of the config's.
        """
        haze = haze or self.config.heat_haze
        if haze is None or shimmer_time is None:
            return STILL_HAZE
        key = get_haze_tile_key(haze)
        if key != self._haze_tile_key:
            self._renderer.set_haze_tiles(build_haze_tiles(haze))
            self._haze_tile_key = key
        return pack_haze(haze, width, shimmer_time)
