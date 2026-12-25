"""wgpu renderer for the full city.

Once per geometry: the zone triangles are rendered top-down into the zone
color map the terrain samples.

Passes per frame:
  0. Moving cars, when they drive: a compute pass (car_renderer) writes the
     sprites and pools of the cars in view, drawn along with the rest in 2 and 3.
     When windows changed, another works out the light they cast on walls
     (window_glow), which pass 1 reads.
  1. Surfaces: the terrain (painted per pixel with zone colors and roads,
     albedo alpha 1 = ground), raised roads (alpha 1 to 2 on top, -1 and down
     on the sides), then roofs and walls (alpha 0, or 3 and up while they
     catch light or have shaded sides), all depth tested (reversed depth: 1 at the near plane, 0
     at the far plane). Walls also write procedural window emission to a
     second target.
  2. Pool decals: every pooled light's box around its pool, lit only where
     the scene surface is ground or a deck top at the light's own height,
     and faintly on the sides of raised roads and on buildings
     ([buildings] reflectance).
  3. Lights: core/glow sprites (source-occlusion tested, shifted by the
     atmospheric shimmer) and stars, fixed to the screen or in the sky.
  4. Window glow: separable box blur of the window target.
  With any weather on (weather_renderer): the clouds after 2, which dim the stars in
  3; a lightning bolt in 3; rain and snow after 4.
  With water that reflects (water_renderer): pass 1 marks it (city_shore.wgsl), lamps
  and buildings are drawn in it after 4, and the composite adds the sky.
  5. Composite (city_composite.wgsl): albedo + knee(pools) + windows + lights,
     exposure, tone map, sRGB. A look plugs in before the exposure and after the
     tone map: city_plain.wgsl (horizon glow, airlight, building outlines and
     side shading, vignette, and city_night_moon.wgsl's moon if it is on) or, for a
     vibe, city_neon.wgsl. So does the weather: city_weather.wgsl, or city_clear.wgsl without any. And the water:
     city_water.wgsl, or city_dry.wgsl.
"""

import enum
import struct
import typing as t
from pathlib import Path

import numpy as np
import wgpu

from .bolts import BoltDraw
from .car_buffers import CarBuffers
from .car_renderer import CarFrameInputs, CarRenderer
from .city_buffers import ROOF_FLOATS, ZONE_FLOATS, CityGeometry, ZoneMap
from .city_frame import FRAME_BLOCK, STAR_FLOATS
from .vibe_uniforms import VIBE_BLOCK
from .water_frame import WaterFrame
from .water_renderer import WaterRenderer
from .weather_frame import WeatherFrame
from .weather_renderer import WeatherRenderer
from .window_glow import WindowGlow
from .deck_buffers import DECK_FLOATS
from .gpu_scene import SPRITE_FLOATS
from .fixed_lights import FixedLights, LightFrameInputs
from .haze_buffers import HAZE_BYTES
from .indirect_lights import IndirectLights
from .light_table import CITY_POOL_FLOATS
from .moon_map import load_moon_mips
from .night_sky import MOON_BLOCK, SKY_STAR_FLOATS
from .renderer import _ADDITIVE_BLEND, _ROW_ALIGN_BYTES

HDR_FORMAT: str = wgpu.TextureFormat.rgba16float
DEPTH_FORMAT: str = wgpu.TextureFormat.depth32float
# Depth is reversed (city_frame.get_reversed_view_projection): nearer surfaces
# have greater depth, and the clear value is the far plane (SKY_DEPTH in WGSL).
DEPTH_COMPARE: str = wgpu.CompareFunction.greater
DEPTH_CLEAR: float = 0.0
# sRGB storage keeps the dark zone colors' precision; sampling returns linear.
ZONE_MAP_FORMAT: str = wgpu.TextureFormat.rgba8unorm_srgb
WATER_MAP_FORMAT: str = wgpu.TextureFormat.r8unorm

# TerrainParams in city_terrain.wgsl: five vec4s.
TERRAIN_PARAMS_FLOATS: int = 20

_SHADER_DIR: Path = Path(__file__).parent / "shaders"

# Corners of a pool decal box's 12 triangles, counter-clockwise seen from outside.
# Bits 0, 1 and 2 of a corner are its east, north and top side (box_corner in
# city_decals.wgsl). Sharing the 8 corners saves the shader most of its runs.
_DECAL_BOX: np.ndarray = np.array([
    4, 5, 7, 4, 7, 6, 0, 2, 3, 0, 3, 1, 1, 3, 7, 1, 7, 5,
    0, 4, 6, 0, 6, 2, 2, 6, 7, 2, 7, 3, 0, 1, 5, 0, 5, 4,
], dtype=np.uint16)
_SPRITE_VERTICES: int = 6

_UNIFORM = {"type": wgpu.BufferBindingType.uniform}
_STAGES = wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT


class _Look(enum.Enum):
    """What colors a frame, by its files of the composite's shader."""

    PLAIN = ("city_moonless.wgsl", "city_plain.wgsl")
    MOON = ("city_moon_face.wgsl", "city_night_moon.wgsl", "city_plain.wgsl")
    NEON = ("city_moon_face.wgsl", "city_neon.wgsl")


def _shader(device: wgpu.GPUDevice, *names: str) -> wgpu.GPUShaderModule:
    """Compile concatenated WGSL files from shaders/."""
    return device.create_shader_module(
        code="\n".join((_SHADER_DIR / name).read_text() for name in names)
    )


def _f32x(n: int) -> str:
    return {1: "float32", 2: "float32x2", 3: "float32x3", 4: "float32x4"}[n]


def _layout(stride_floats: int, sizes: t.List[int], step: str = "vertex") -> dict:
    """A vertex buffer layout of consecutive float attributes.

    Args:
        stride_floats (int): Floats per vertex/instance.
        sizes (list[int]): Component count of each attribute, in order.
        step (str): "vertex" or "instance".

    Returns:
        dict: wgpu vertex buffer layout.
    """
    attributes, offset = [], 0
    for location, size in enumerate(sizes):
        attributes.append({"format": _f32x(size), "offset": offset * 4, "shader_location": location})
        offset += size
    return {"array_stride": stride_floats * 4, "step_mode": step, "attributes": attributes}


class CityRenderer:
    """Owns pipelines, static geometry, and render targets for the city."""

    def __init__(self, device: wgpu.GPUDevice, output_format: str) -> None:
        """Compile shaders and create pipelines.

        Args:
            device (wgpu.GPUDevice): GPU device.
            output_format (str): Final output texture format.
        """
        self._device = device
        self.output_format = output_format
        self._uniforms = device.create_buffer(
            size=FRAME_BLOCK.size, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self._haze_uniforms = device.create_buffer(
            size=HAZE_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self._neon_uniforms, self._moon_uniforms = (
            device.create_buffer(
                size=block.size, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
            for block in (VIBE_BLOCK, MOON_BLOCK)
        )
        self._size: t.Tuple[int, int] = (0, 0)
        self._targets: t.Dict[str, wgpu.GPUTexture] = {}
        self._geometry: t.Dict[str, t.Tuple[t.Optional[wgpu.GPUBuffer], int]] = {}
        self._lights: t.Dict[str, t.Tuple[t.Optional[wgpu.GPUBuffer], int]] = {}
        self._walls: t.Optional[wgpu.GPUBuffer] = None
        self._wall_records: t.Optional[np.ndarray] = None
        self._window_buildings: t.Optional[wgpu.GPUBuffer] = None
        self._window_records: t.Optional[np.ndarray] = None
        self._window_floors: t.Optional[wgpu.GPUBuffer] = None
        self._terrain_group: t.Optional[wgpu.GPUBindGroup] = None
        self._terrain_grid: t.Tuple[int, int] = (0, 0)  # (rows, cols)
        self._heights: t.Optional[wgpu.GPUTextureView] = None
        self._sky_stars: t.Tuple[t.Optional[wgpu.GPUBuffer], int] = (None, 0)
        self._moon_map: t.Optional[wgpu.GPUTextureView] = None  # made for the first moon or vibe
        self._neon_group: t.Optional[wgpu.GPUBindGroup] = None  # made for the first vibe
        self._moon_group: t.Optional[wgpu.GPUBindGroup] = None  # made for the first moon
        self._shore_group: t.Optional[wgpu.GPUBindGroup] = None  # None without water
        self._cars = CarRenderer(device)
        self._fixed_lights = FixedLights(device)
        self._window_glow = WindowGlow(device)
        self._decal_box = device.create_buffer_with_data(
            data=_DECAL_BOX, usage=wgpu.BufferUsage.INDEX)
        self._build_layouts()
        self._build_pipelines()
        self._weather = WeatherRenderer(
            device, self._depth_layout, {"format": HDR_FORMAT, "blend": _ADDITIVE_BLEND})
        self._water = WaterRenderer(
            device, (self._decal_layout, self._composite_layout), _ADDITIVE_BLEND)
        self.set_haze_tiles(np.zeros((1, 1, 1, 4), dtype=np.float16))

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def set_geometry(self, geometry: CityGeometry) -> None:
        """Upload static scene geometry and render the zone color map.

        Args:
            geometry (CityGeometry): Arrays from build_city_geometry.
        """
        self._geometry = {
            "roofs": self._upload(geometry.roofs, wgpu.BufferUsage.VERTEX),
            "walls": self._upload(geometry.wall_vertices, wgpu.BufferUsage.VERTEX),
            "decks": self._upload(geometry.deck_triangles, wgpu.BufferUsage.VERTEX),
        }
        self._walls = self._device.create_buffer_with_data(
            data=np.ascontiguousarray(geometry.walls), usage=wgpu.BufferUsage.STORAGE
        )
        self._wall_records = geometry.walls
        self._window_glow.forget()
        self._heights = self._upload_heights(geometry.terrain.heights)
        self._terrain_group = self._device.create_bind_group(
            layout=self._terrain_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": self._upload_terrain_params(geometry)}},
                {"binding": 1, "resource": self._heights},
                {"binding": 2, "resource": self._render_map(
                    geometry.zones, self._zone_map_pipeline, ZONE_MAP_FORMAT)},
                {"binding": 3, "resource": self._zone_sampler},
                *[
                    {"binding": i, "resource": {"buffer": self._storage(data)}}
                    for i, data in (
                        (4, geometry.roads), (5, geometry.road_grid.starts),
                        (6, geometry.road_grid.items),
                    )
                ],
            ],
        )
        self._terrain_grid = geometry.terrain.heights.shape
        self._shore_group = None
        if geometry.water_map is not None:
            self._shore_group = self._create_shore_group(geometry.water_map, geometry.water_color)

    def set_windows(self, buildings: np.ndarray, floors: np.ndarray) -> None:
        """Upload the packed window table (gpu/window_buffers.pack_window_table).

        Args:
            buildings (np.ndarray): (B, WINDOW_BUILDING_FLOATS) per-building records.
            floors (np.ndarray): (F, WINDOW_FLOOR_FLOATS) per-floor records.
        """
        self._window_buildings = self._device.create_buffer_with_data(
            data=np.ascontiguousarray(buildings), usage=wgpu.BufferUsage.STORAGE
        )
        self._window_floors = self._device.create_buffer_with_data(
            data=np.ascontiguousarray(floors), usage=wgpu.BufferUsage.STORAGE
        )
        self._window_records = buildings
        self._window_glow.forget()

    def set_lights(self, pools: np.ndarray, sprites: np.ndarray, stars: np.ndarray) -> None:
        """Upload the lights every following frame draws, until the next call.

        Args:
            pools (np.ndarray): (K, CITY_POOL_FLOATS) float32 pooled lights.
            sprites (np.ndarray): (S, SPRITE_FLOATS) float32 light sprites.
            stars (np.ndarray): (N, STAR_FLOATS) float32 stars.
        """
        self._lights = {
            "pools": self._upload(pools, wgpu.BufferUsage.VERTEX),
            "sprites": self._upload(sprites, wgpu.BufferUsage.VERTEX),
            "stars": self._upload(stars, wgpu.BufferUsage.VERTEX),
        }

    def set_sky_stars(self, stars: np.ndarray) -> None:
        """Upload the stars that are fixed in the sky.

        Args:
            stars (np.ndarray): (N, SKY_STAR_FLOATS) float32 (gpu/night_sky.py).
        """
        self._sky_stars = self._upload(stars, wgpu.BufferUsage.VERTEX)

    def set_fixed_lights(self, pools: np.ndarray, lamps: np.ndarray) -> None:
        """Upload the lights that render() can work out itself (FixedLights.set_lights).

        Args:
            pools (np.ndarray): (K, CITY_POOL_FLOATS) float32.
            lamps (np.ndarray): (N, SPRITE_FLOATS) float32.
        """
        self._fixed_lights.set_lights(pools, lamps)

    def set_water_lamps(self, sprites: np.ndarray) -> None:
        """Upload the lamps that show in water (WaterRenderer.set_lamps).

        Args:
            sprites (np.ndarray): (N, SPRITE_FLOATS) float32 light sprites.
        """
        self._water.set_lamps(sprites)

    def set_cars(self, buffers: CarBuffers) -> None:
        """Upload the cars that render() can drive (gpu/car_buffers.pack_traffic).

        Args:
            buffers (CarBuffers): The scene's cars.
        """
        self._cars.set_cars(buffers)

    def set_haze_tiles(self, tiles: np.ndarray) -> None:
        """Upload the shimmer's noise (gpu/haze_buffers.build_haze_tiles).

        Args:
            tiles (np.ndarray): (L, H, W, 4) float16, one tiling texture per layer.
        """
        layers, height, width, _ = tiles.shape
        texture = self._device.create_texture(
            size=(width, height, layers), format=wgpu.TextureFormat.rgba16float,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        self._device.queue.write_texture(
            {"texture": texture, "origin": (0, 0, 0)}, np.ascontiguousarray(tiles),
            {"offset": 0, "bytes_per_row": width * 8, "rows_per_image": height},
            (width, height, layers),
        )
        self._haze_group = self._device.create_bind_group(
            layout=self._haze_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": self._haze_uniforms}},
                {"binding": 1, "resource": self._haze_sampler},
                {"binding": 2, "resource": texture.create_view(
                    dimension=wgpu.TextureViewDimension.d2_array)},
            ],
        )

    def render(  # noqa: PLR0913 - one frame's inputs, called by CityView
        self,
        frame: bytes,
        haze: bytes,
        sky_linear: t.Tuple[float, float, float],
        marks_buildings: bool,
        wall_glow_reach_m: t.Optional[float],
        target: wgpu.GPUTextureView,
        size: t.Tuple[int, int],
        target_format: t.Optional[str] = None,
        cars: t.Optional[CarFrameInputs] = None,
        neon: t.Optional[bytes] = None,
        weather: t.Optional[WeatherFrame] = None,
        water: t.Optional[WaterFrame] = None,
        fixed: t.Optional[LightFrameInputs] = None,
        moon: t.Optional[bytes] = None,
    ) -> None:
        """Render one frame of the uploaded geometry, windows and lights.

        Args:
            frame (bytes): Packed city frame uniforms.
            haze (bytes): Packed shimmer uniforms (gpu/haze_buffers).
            sky_linear (tuple[float, float, float]): Linear sky color.
            marks_buildings (bool): Walls and roofs write their
                surface into the albedo's alpha (city_frame.marks_buildings).
            wall_glow_reach_m (float, optional): How far windows' light spreads
                on walls; None while its strength is 0.
            target (wgpu.GPUTextureView): Output view.
            size (tuple[int, int]): (width, height) in pixels.
            target_format (str, optional): Format of target; defaults to
                output_format.
            cars (CarFrameInputs, optional): Drive the uploaded cars and draw
                them on top of the uploaded lights.
            neon (bytes, optional): Packed settings of a vibe
                (gpu/vibe_uniforms.pack_vibe), which recolor the frame.
            weather (WeatherFrame, optional): Clouds, rain, snow and lightning.
            water (WaterFrame, optional): The water's ripples; given exactly when the
                uploaded geometry has water.
            fixed (LightFrameInputs, optional): Work out the uploaded fixed lights and
                draw them on top of the uploaded lights.
            moon (bytes, optional): Packed moon of the normal look
                (gpu/night_sky.pack_moon); not together with ``neon``.
        """
        device = self._device
        self._ensure_targets(size)
        device.queue.write_buffer(self._uniforms, 0, frame)
        device.queue.write_buffer(self._haze_uniforms, 0, haze)
        encoder = device.create_command_encoder()
        written = []  # lights that compute passes write
        if cars is not None:
            self._cars.drive(encoder, cars, self._heights, _SPRITE_VERTICES, len(_DECAL_BOX))
            written.append(self._cars)
        if fixed is not None:
            self._fixed_lights.see(encoder, fixed, _SPRITE_VERTICES, len(_DECAL_BOX))
            written.append(self._fixed_lights)
        if wall_glow_reach_m is not None:
            self._window_glow.update(
                encoder, wall_glow_reach_m, (self._wall_records, self._walls),
                (self._window_records, self._window_buildings), self._window_floors)
        self._surface_pass(encoder, sky_linear)
        self._decal_pass(encoder, marks_buildings, written)
        clouds = None
        if weather is not None:
            self._weather.begin_frame(weather.uniforms, size)
            clouds = self._weather.draw_clouds(encoder, self._get_depth_group(), weather.clouds)
        self._light_pass(
            encoder, written, clouds, None if weather is None else weather.bolt)
        self._blur_passes(encoder)
        if water is not None:
            self._water.begin_frame(water, size)
            self._water.draw_lamps(
                encoder, self._get_surface_group(), None if fixed is None else self._fixed_lights)
            self._water.draw_mirror(encoder, self._get_scene_group())
        if weather is not None:
            self._weather.draw_falls(encoder, self._get_depth_group(), weather.falls, (
                self._view("pools"), self._view("lights"), self._view("windows")))
        if neon is not None:
            device.queue.write_buffer(self._neon_uniforms, 0, neon)
            look = _Look.NEON
        elif moon is not None:
            device.queue.write_buffer(self._moon_uniforms, 0, moon)
            look = _Look.MOON
        else:
            look = _Look.PLAIN
        self._composite_pass(encoder, target, target_format or self.output_format, look,
                             weather is not None, water is not None)
        device.queue.submit([encoder.finish()])

    def render_offscreen(
        self, *args: t.Any, size: t.Tuple[int, int], neon: t.Optional[bytes] = None,
        weather: t.Optional[WeatherFrame] = None, water: t.Optional[WaterFrame] = None,
        cars: t.Optional[CarFrameInputs] = None, moon: t.Optional[bytes] = None,
    ) -> np.ndarray:
        """Render to an offscreen rgba8unorm texture and read it back.

        The frame uniforms must have encode_srgb set (rgba8unorm is linear).

        Args:
            *args: frame, haze, sky_linear, marks_buildings, wall_glow_reach_m (as
                render()).
            size (tuple[int, int]): (width, height) in pixels.
            neon (bytes, optional): As render().
            weather (WeatherFrame, optional): As render().
            water (WaterFrame, optional): As render().
            cars (CarFrameInputs, optional): As render().
            moon (bytes, optional): As render().

        Returns:
            np.ndarray: (H, W, 3) uint8 sRGB image.
        """
        width, height = size
        texture = self._device.create_texture(
            size=(width, height, 1), format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
        )
        self.render(*args, texture.create_view(), size, wgpu.TextureFormat.rgba8unorm, neon=neon,
                    weather=weather, water=water, cars=cars, moon=moon)
        row_bytes = width * 4
        padded = (row_bytes + _ROW_ALIGN_BYTES - 1) // _ROW_ALIGN_BYTES * _ROW_ALIGN_BYTES
        data = self._device.queue.read_texture(
            {"texture": texture, "origin": (0, 0, 0)},
            {"offset": 0, "bytes_per_row": padded, "rows_per_image": height},
            (width, height, 1),
        )
        rows = np.frombuffer(data, dtype=np.uint8).reshape(height, padded)
        return rows[:, :row_bytes].reshape(height, width, 4)[:, :, :3].copy()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _build_layouts(self) -> None:
        """Bind group layouts: surfaces, depth-reading passes, blur, composite."""
        d = self._device
        storage = {"type": wgpu.BufferBindingType.read_only_storage}
        # Walls, window table buildings and floors, stored window glow (first
        # cell of each wall, cells).
        self._surface_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": _STAGES, "buffer": _UNIFORM},
            *[{"binding": i, "visibility": _STAGES, "buffer": storage}
              for i in (1, 2, 3, 4, 5)],
        ])
        float_tex = {"sample_type": wgpu.TextureSampleType.unfilterable_float}
        # Group 1 of the terrain pipeline: params, heights, zone map + sampler,
        # road segments, road grid starts and items.
        self._terrain_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": _STAGES, "buffer": _UNIFORM},
            {"binding": 1, "visibility": wgpu.ShaderStage.VERTEX, "texture": float_tex},
            {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": wgpu.TextureSampleType.float}},
            {"binding": 3, "visibility": wgpu.ShaderStage.FRAGMENT,
             "sampler": {"type": wgpu.SamplerBindingType.filtering}},
            *[{"binding": i, "visibility": wgpu.ShaderStage.FRAGMENT, "buffer": storage}
              for i in (4, 5, 6)],
        ])
        self._zone_sampler = d.create_sampler(mag_filter="linear", min_filter="linear")
        # Group 2 of the terrain pipeline with water: params, water map + sampler.
        self._shore_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT, "buffer": _UNIFORM},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": wgpu.TextureSampleType.float}},
            {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT,
             "sampler": {"type": wgpu.SamplerBindingType.filtering}},
        ])
        self._depth_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": _STAGES, "buffer": _UNIFORM},
            {"binding": 1, "visibility": _STAGES,
             "texture": {"sample_type": wgpu.TextureSampleType.depth}},
        ])
        # Group 1 of the sprite pipeline: shimmer uniforms, sampler, noise tiles.
        self._haze_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.VERTEX, "buffer": _UNIFORM},
            {"binding": 1, "visibility": wgpu.ShaderStage.VERTEX,
             "sampler": {"type": wgpu.SamplerBindingType.filtering}},
            {"binding": 2, "visibility": wgpu.ShaderStage.VERTEX,
             "texture": {"sample_type": wgpu.TextureSampleType.float,
                         "view_dimension": wgpu.TextureViewDimension.d2_array}},
        ])
        self._haze_sampler = d.create_sampler(
            mag_filter="linear", min_filter="linear", address_mode_u="repeat",
            address_mode_v="repeat")
        self._decal_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": _STAGES, "buffer": _UNIFORM},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": wgpu.TextureSampleType.depth}},
            *[{"binding": i, "visibility": wgpu.ShaderStage.FRAGMENT, "texture": float_tex}
              for i in (2, 3)],
        ])
        self._uniform_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": _STAGES, "buffer": _UNIFORM},
        ])
        self._blur_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": _STAGES, "buffer": _UNIFORM},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": wgpu.TextureSampleType.unfilterable_float}},
        ])
        self._composite_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": _STAGES, "buffer": _UNIFORM},
            *[{"binding": i, "visibility": wgpu.ShaderStage.FRAGMENT, "texture": float_tex}
              for i in (1, 2, 3, 4)],
            {"binding": 5, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": wgpu.TextureSampleType.depth}},
        ])

        # Group 1 of a composite with a moon: the vibe's or the moon's settings, moon map + sampler.
        self._neon_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT, "buffer": _UNIFORM},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": wgpu.TextureSampleType.float}},
            {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT,
             "sampler": {"type": wgpu.SamplerBindingType.filtering}},
        ])
        # Holds the place of a group that is off while a later one is on.
        self._empty_layout = d.create_bind_group_layout(entries=[])
        self._empty_group = d.create_bind_group(layout=self._empty_layout, entries=[])
        # Group 1 of the stars behind clouds.
        self._cloud_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT, "texture": float_tex}])
        self._moon_sampler = d.create_sampler(
            mag_filter="linear", min_filter="linear", mipmap_filter="linear")

    def _build_pipelines(self) -> None:
        """Create every render pipeline."""
        d = self._device
        terrain = _shader(d, "city_common.wgsl", "city_terrain.wgsl")
        decks = _shader(d, "city_common.wgsl", "city_decks.wgsl")
        buildings = _shader(d, "city_common.wgsl", "city_windows.wgsl", "city_buildings.wgsl")
        decals = _shader(d, "city_common.wgsl", "pool_falloff.wgsl", "city_decals.wgsl")
        sprites = _shader(d, "city_common.wgsl", "city_haze.wgsl", "sprites.wgsl")
        post = _shader(d, "city_common.wgsl", "city_post.wgsl")

        surface_targets = [{"format": HDR_FORMAT}, {"format": HDR_FORMAT}]
        tested = {"format": DEPTH_FORMAT, "depth_write_enabled": True,
                  "depth_compare": DEPTH_COMPARE}

        self._terrain_pipeline = self._pipeline(
            [self._uniform_layout, self._terrain_layout], terrain, "vs_terrain", "fs_terrain",
            [], surface_targets, tested, topology=wgpu.PrimitiveTopology.triangle_strip)
        # A module of its own, so ground without water rounds as it always did.
        shore = _shader(d, "city_common.wgsl", "city_terrain.wgsl", "city_shore.wgsl")
        self._shore_pipeline = self._pipeline(
            [self._uniform_layout, self._terrain_layout, self._shore_layout], shore, "vs_terrain",
            "fs_terrain_water", [], surface_targets, tested,
            topology=wgpu.PrimitiveTopology.triangle_strip)
        self._deck_pipeline = self._pipeline(
            [self._uniform_layout], decks, "vs_deck", "fs_deck",
            [_layout(DECK_FLOATS, [3, 3, 4])], surface_targets, tested)
        self._zone_map_pipeline, self._water_map_pipeline = (
            self._pipeline(
                [], terrain, "vs_zone_map", "fs_zone_map", [_layout(ZONE_FLOATS, [2, 3])],
                [{"format": fmt}], None)
            for fmt in (ZONE_MAP_FORMAT, WATER_MAP_FORMAT)
        )
        self._roof_pipeline = self._pipeline(
            [self._surface_layout], buildings, "vs_roof", "fs_roof",
            [_layout(ROOF_FLOATS, [3, 3, 2])], surface_targets, tested)
        wall_layout = {
            "array_stride": 20, "step_mode": "vertex",
            "attributes": [
                {"format": "float32x3", "offset": 0, "shader_location": 0},
                {"format": "float32", "offset": 12, "shader_location": 1},
                {"format": "uint32", "offset": 16, "shader_location": 2},
            ],
        }
        self._wall_pipeline = self._pipeline(
            [self._surface_layout], buildings, "vs_wall", "fs_wall", [wall_layout],
            surface_targets, tested)

        additive = [{"format": HDR_FORMAT, "blend": _ADDITIVE_BLEND}]
        # One side of each box culled: each pixel inside is lit once. The building
        # boxes are tall enough to hold a low camera, so they draw their far side.
        # The depth test drops pixels whose surface is outside the box, before any
        # shading: in front of a near side, or beyond a far one.
        self._decal_pipeline, self._deck_decal_pipeline, self._building_decal_pipeline = (
            self._pipeline(
                [self._decal_layout], decals, f"vs_{name}", f"fs_{name}",
                [_layout(CITY_POOL_FLOATS, [4, 4, 4, 4, 1], "instance")], additive,
                {"format": DEPTH_FORMAT, "depth_write_enabled": False, "depth_compare": compare},
                cull=cull)
            for name, cull, compare in (
                ("decal", wgpu.CullMode.back, wgpu.CompareFunction.greater_equal),
                ("decal_decks", wgpu.CullMode.back, wgpu.CompareFunction.greater_equal),
                ("decal_buildings", wgpu.CullMode.front, wgpu.CompareFunction.less_equal),
            )
        )
        self._sprite_pipeline = self._pipeline(
            [self._depth_layout, self._haze_layout], sprites, "vs_sprite", "fs_sprite",
            [_layout(SPRITE_FLOATS, [4, 4, 4], "instance")], additive, None)
        self._star_pipeline = self._pipeline(
            [self._uniform_layout], post, "vs_star", "fs_star",
            [_layout(STAR_FLOATS, [3, 3], "instance")], additive, None)
        self._clouded_star_pipeline = self._pipeline(
            [self._uniform_layout, self._cloud_layout], post, "vs_star", "fs_star_clouded",
            [_layout(STAR_FLOATS, [3, 3], "instance")], additive, None)
        sky_stars = _shader(d, "city_common.wgsl", "city_sky_stars.wgsl")
        self._sky_star_pipeline, self._clouded_sky_star_pipeline = (
            self._pipeline(
                [self._depth_layout, *more], sky_stars, "vs_sky_star", fs,
                [_layout(SKY_STAR_FLOATS, [4, 3], "instance")], additive, None)
            for fs, more in (("fs_sky_star", []), ("fs_sky_star_clouded", [self._cloud_layout])))
        hdr = [{"format": HDR_FORMAT}]
        self._blur_x = self._pipeline([self._blur_layout], post, "vs_fullscreen", "fs_blur_x", [], hdr, None)
        self._blur_y = self._pipeline([self._blur_layout], post, "vs_fullscreen", "fs_blur_y", [], hdr, None)
        self._composite_pipelines: t.Dict[
            t.Tuple[str, _Look, bool, t.Tuple[str, ...]], wgpu.GPURenderPipeline] = {}

    def _composite_pipeline(
        self, fmt: str, look: "_Look", has_weather: bool, has_water: bool
    ) -> wgpu.GPURenderPipeline:
        """A composite pipeline for an output format (created on first use)."""
        water_files = self._water.composite_files if has_water else ("city_dry.wgsl",)
        weather_files = self._weather.composite_files if has_weather else ("city_clear.wgsl",)
        key = (fmt, look, has_weather, water_files)
        if key not in self._composite_pipelines:
            empty = self._empty_layout
            layouts = [
                self._composite_layout,
                empty if look is _Look.PLAIN else self._neon_layout,
                self._weather.composite_layout if has_weather else empty,
                self._water.composite_layout if has_water else empty,
            ]
            # Each look compiles on its own, so one can't change another's rounding.
            module = _shader(
                self._device, "city_common.wgsl", "pool_falloff.wgsl", "city_composite.wgsl",
                *look.value, *weather_files, *water_files)
            self._composite_pipelines[key] = self._pipeline(
                layouts, module, "vs_composite", "fs_composite", [], [{"format": fmt}], None)
        return self._composite_pipelines[key]

    def _pipeline(  # noqa: PLR0913 - one call site per pipeline, all in _build_pipelines
        self,
        group_layouts: t.List[wgpu.GPUBindGroupLayout],
        module: wgpu.GPUShaderModule,
        vs: str,
        fs: str,
        buffers: list,
        targets: list,
        depth: t.Optional[dict],
        topology: str = wgpu.PrimitiveTopology.triangle_list,
        cull: str = wgpu.CullMode.none,
    ) -> wgpu.GPURenderPipeline:
        """Create one render pipeline (counter-clockwise front faces)."""
        kwargs = {}
        if depth is not None:
            kwargs["depth_stencil"] = depth
        return self._device.create_render_pipeline(
            layout=self._device.create_pipeline_layout(bind_group_layouts=group_layouts),
            vertex={"module": module, "entry_point": vs, "buffers": buffers},
            primitive={"topology": topology, "cull_mode": cull},
            fragment={"module": module, "entry_point": fs, "targets": targets},
            **kwargs,
        )

    def _upload(self, data: np.ndarray, usage: int) -> t.Tuple[t.Optional[wgpu.GPUBuffer], int]:
        """Upload an array, or (None, 0) when empty."""
        if len(data) == 0:
            return None, 0
        buffer = self._device.create_buffer_with_data(data=np.ascontiguousarray(data), usage=usage)
        return buffer, len(data)

    def _storage(self, data: np.ndarray) -> wgpu.GPUBuffer:
        """A storage buffer holding data; an empty array becomes one zero element
        (bindings can't be empty, and the shader never reads it)."""
        if len(data) == 0:
            data = np.zeros((1, *data.shape[1:]), dtype=data.dtype)
        return self._device.create_buffer_with_data(
            data=np.ascontiguousarray(data), usage=wgpu.BufferUsage.STORAGE)

    def _upload_terrain_params(self, geometry: CityGeometry) -> wgpu.GPUBuffer:
        """The terrain shader's TerrainParams uniform for a geometry."""
        terrain, grid = geometry.terrain, geometry.road_grid
        rows, cols = terrain.heights.shape
        values = [
            *terrain.origin, terrain.spacing, float(cols),
            *geometry.zones.box,
            *geometry.ground_color, 0.0,
            *grid.origin, grid.cell_size, float(grid.cols),
            float(grid.rows), 0.0, 0.0, 0.0,
        ]
        assert len(values) == TERRAIN_PARAMS_FLOATS, len(values)
        return self._device.create_buffer_with_data(
            data=struct.pack(f"<{TERRAIN_PARAMS_FLOATS}f", *values),
            usage=wgpu.BufferUsage.UNIFORM)

    def _upload_heights(self, heights: np.ndarray) -> wgpu.GPUTextureView:
        """The terrain heights as an r32float texture (x = column, y = row)."""
        rows, cols = heights.shape
        texture = self._device.create_texture(
            size=(cols, rows, 1), format=wgpu.TextureFormat.r32float,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        self._device.queue.write_texture(
            {"texture": texture, "origin": (0, 0, 0)},
            np.ascontiguousarray(heights, dtype=np.float32),
            {"offset": 0, "bytes_per_row": cols * 4, "rows_per_image": rows},
            (cols, rows, 1),
        )
        return texture.create_view()

    def _upload_moon_map(self) -> wgpu.GPUTextureView:
        """The moon's surface map and its smaller copies as one r8unorm texture."""
        mips = load_moon_mips()
        texture = self._device.create_texture(
            size=(*mips[0].shape, 1), format=wgpu.TextureFormat.r8unorm,
            mip_level_count=len(mips),
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        for level, mip in enumerate(mips):
            width = len(mip)
            self._device.queue.write_texture(
                {"texture": texture, "mip_level": level, "origin": (0, 0, 0)},
                np.ascontiguousarray(mip),
                {"offset": 0, "bytes_per_row": width, "rows_per_image": width},
                (width, width, 1),
            )
        return texture.create_view()

    def _get_look_group(self, look: "_Look") -> wgpu.GPUBindGroup:
        """A look's own bind group of the composite. The first moon loads its map."""
        if look is _Look.PLAIN:
            return self._empty_group
        if look is _Look.MOON:
            if self._moon_group is None:
                self._moon_group = self._create_look_group(self._moon_uniforms)
            return self._moon_group
        if self._neon_group is None:
            self._neon_group = self._create_look_group(self._neon_uniforms)
        return self._neon_group

    def _create_look_group(self, uniforms: wgpu.GPUBuffer) -> wgpu.GPUBindGroup:
        """Settings of a look with a moon, and the moon map."""
        if self._moon_map is None:
            self._moon_map = self._upload_moon_map()
        return self._device.create_bind_group(
            layout=self._neon_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": uniforms}},
                {"binding": 1, "resource": self._moon_map},
                {"binding": 2, "resource": self._moon_sampler},
            ],
        )

    def _create_shore_group(self, water_map: ZoneMap, color: np.ndarray) -> wgpu.GPUBindGroup:
        """What the terrain needs to mark water: city_shore.wgsl's Shore, and the map."""
        params = self._device.create_buffer_with_data(
            data=np.array([*water_map.box, *color, 0.0], dtype=np.float32),
            usage=wgpu.BufferUsage.UNIFORM)
        view = self._render_map(water_map, self._water_map_pipeline, WATER_MAP_FORMAT)
        return self._device.create_bind_group(layout=self._shore_layout, entries=[
            {"binding": 0, "resource": {"buffer": params}},
            {"binding": 1, "resource": view},
            {"binding": 2, "resource": self._zone_sampler},
        ])

    def _render_map(
        self, zones: ZoneMap, pipeline: wgpu.GPURenderPipeline, fmt: str
    ) -> wgpu.GPUTextureView:
        """Render a map's triangles top-down into a new texture.

        Texels nothing covers stay (0, 0, 0, 0), so the terrain shows its plain
        ground color there.
        """
        width, height = zones.size
        texture = self._device.create_texture(
            size=(width, height, 1), format=fmt,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        encoder = self._device.create_command_encoder()
        render_pass = encoder.begin_render_pass(color_attachments=[{
            "view": texture.create_view(), "clear_value": (0, 0, 0, 0),
            "load_op": "clear", "store_op": "store",
        }])
        buffer, count = self._upload(zones.triangles, wgpu.BufferUsage.VERTEX)
        if count:
            render_pass.set_pipeline(pipeline)
            render_pass.set_vertex_buffer(0, buffer)
            render_pass.draw(count)
        render_pass.end()
        self._device.queue.submit([encoder.finish()])
        return texture.create_view()

    def _ensure_targets(self, size: t.Tuple[int, int]) -> None:
        """(Re)create render targets when the output size changes."""
        if size == self._size and self._targets:
            return
        width, height = size
        color = (wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING)
        make = lambda fmt: self._device.create_texture(  # noqa: E731
            size=(width, height, 1), format=fmt, usage=color)
        self._targets = {
            "albedo": make(HDR_FORMAT), "windows": make(HDR_FORMAT), "windows_tmp": make(HDR_FORMAT),
            "pools": make(HDR_FORMAT), "lights": make(HDR_FORMAT), "depth": make(DEPTH_FORMAT),
        }
        self._size = size

    def _view(self, name: str) -> wgpu.GPUTextureView:
        return self._targets[name].create_view()

    def _group(self, layout: wgpu.GPUBindGroupLayout, *resources: t.Any) -> wgpu.GPUBindGroup:
        """Bind group with the uniforms at 0 and resources at 1..n."""
        entries = [{"binding": 0, "resource": {"buffer": self._uniforms}}]
        for i, resource in enumerate(resources, start=1):
            entries.append({"binding": i, "resource": resource})
        return self._device.create_bind_group(layout=layout, entries=entries)

    # ------------------------------------------------------------------
    # Passes
    # ------------------------------------------------------------------

    def _surface_pass(self, encoder: wgpu.GPUCommandEncoder, sky: t.Tuple[float, float, float]) -> None:
        """Terrain (ground and roads), decks, roofs, walls (+ windows).

        The terrain goes first so walls hidden behind hills fail the depth test
        before their window shading runs.
        """
        render_pass = encoder.begin_render_pass(
            color_attachments=[
                # Sky alpha 0: not ground.
                {"view": self._view("albedo"), "clear_value": (*sky, 0.0),
                 "load_op": "clear", "store_op": "store"},
                {"view": self._view("windows"), "clear_value": (0, 0, 0, 0),
                 "load_op": "clear", "store_op": "store"},
            ],
            depth_stencil_attachment={
                "view": self._view("depth"), "depth_clear_value": DEPTH_CLEAR,
                "depth_load_op": "clear", "depth_store_op": "store",
            },
        )
        rows, cols = self._terrain_grid
        render_pass.set_pipeline(
            self._terrain_pipeline if self._shore_group is None else self._shore_pipeline)
        render_pass.set_bind_group(0, self._group(self._uniform_layout))
        render_pass.set_bind_group(1, self._terrain_group)
        if self._shore_group is not None:
            render_pass.set_bind_group(2, self._shore_group)
        render_pass.draw(2 * cols, rows - 1)
        decks, deck_count = self._geometry["decks"]
        if deck_count:
            render_pass.set_pipeline(self._deck_pipeline)
            render_pass.set_vertex_buffer(0, decks)
            render_pass.draw(deck_count)

        render_pass.set_bind_group(0, self._group(
            self._surface_layout, {"buffer": self._walls},
            {"buffer": self._window_buildings}, {"buffer": self._window_floors},
            {"buffer": self._window_glow.first_cells}, {"buffer": self._window_glow.cells},
        ))
        roofs, roof_count = self._geometry["roofs"]
        walls, wall_count = self._geometry["walls"]
        if roof_count:
            render_pass.set_pipeline(self._roof_pipeline)
            render_pass.set_vertex_buffer(0, roofs)
            render_pass.draw(roof_count)
        if wall_count:
            render_pass.set_pipeline(self._wall_pipeline)
            render_pass.set_vertex_buffer(0, walls)
            render_pass.draw(wall_count)
        render_pass.end()

    def _additive_pass(
        self, encoder: wgpu.GPUCommandEncoder, target: str, depth_tested: bool = False
    ) -> wgpu.GPURenderPassEncoder:
        """Start adding light into a cleared target, against the scene's depth or not."""
        depth = {"view": self._view("depth"), "depth_read_only": True} if depth_tested else None
        return encoder.begin_render_pass(color_attachments=[{
            "view": self._view(target), "clear_value": (0, 0, 0, 0),
            "load_op": "clear", "store_op": "store",
        }], depth_stencil_attachment=depth)

    def _get_decal_pipeline(self, marks_buildings: bool) -> wgpu.GPURenderPipeline:
        """The pool pipeline for what this frame lights: the plainest that does it all.

        Each has its own shader code, so what it doesn't light can't change its
        rounding.
        """
        if marks_buildings:
            return self._building_decal_pipeline
        _, deck_count = self._geometry["decks"]
        return self._deck_decal_pipeline if deck_count else self._decal_pipeline

    def _decal_pass(
        self, encoder: wgpu.GPUCommandEncoder, marks_buildings: bool,
        written: t.List[IndirectLights],
    ) -> None:
        """Pools on the ground, raised roads and buildings into the pools target."""
        render_pass = self._additive_pass(encoder, "pools", depth_tested=True)
        render_pass.set_pipeline(self._get_decal_pipeline(marks_buildings))
        render_pass.set_bind_group(0, self._get_surface_group())
        render_pass.set_index_buffer(self._decal_box, wgpu.IndexFormat.uint16)
        buffer, count = self._lights["pools"]
        if count:
            render_pass.set_vertex_buffer(0, buffer)
            render_pass.draw_indexed(len(_DECAL_BOX), count)
        for lights in written:
            lights.draw_pools(render_pass)
        render_pass.end()

    def _get_depth_group(self) -> wgpu.GPUBindGroup:
        """The frame's uniforms and the scene's depth."""
        return self._group(self._depth_layout, self._view("depth"))

    def _get_surface_group(self) -> wgpu.GPUBindGroup:
        """The frame's uniforms and the surface pass's depth, albedo and windows."""
        return self._group(
            self._decal_layout, self._view("depth"), self._view("albedo"), self._view("windows"))

    def _get_scene_group(self) -> wgpu.GPUBindGroup:
        """The frame's uniforms and everything the composite adds up."""
        return self._group(
            self._composite_layout, self._view("albedo"), self._view("pools"),
            self._view("windows"), self._view("lights"), self._view("depth"))

    def _light_pass(
        self, encoder: wgpu.GPUCommandEncoder, written: t.List[IndirectLights],
        clouds: t.Optional[wgpu.GPUTextureView], bolt: t.Optional[BoltDraw],
    ) -> None:
        """Light cores/glows, a lightning bolt, and stars into the lights target.

        Args:
            encoder: The frame's encoder.
            written: Lights that compute passes wrote.
            clouds: What the stars are behind, if there is any weather.
            bolt: A lightning bolt, if one strikes.
        """
        render_pass = self._additive_pass(encoder, "lights")
        render_pass.set_pipeline(self._sprite_pipeline)
        render_pass.set_bind_group(0, self._get_depth_group())
        render_pass.set_bind_group(1, self._haze_group)
        buffer, count = self._lights["sprites"]
        if count:
            render_pass.set_vertex_buffer(0, buffer)
            render_pass.draw(_SPRITE_VERTICES, count)
        for lights in written:
            lights.draw_sprites(render_pass)
        if bolt is not None:
            self._weather.draw_bolt(render_pass, self._get_depth_group(), bolt)
        for (buffer, count), pipeline, clouded_pipeline, group in (
            (self._lights["stars"], self._star_pipeline, self._clouded_star_pipeline,
             self._group(self._uniform_layout)),
            (self._sky_stars, self._sky_star_pipeline, self._clouded_sky_star_pipeline,
             self._get_depth_group()),
        ):
            if not count:
                continue
            render_pass.set_pipeline(pipeline if clouds is None else clouded_pipeline)
            render_pass.set_bind_group(0, group)
            if clouds is not None:
                render_pass.set_bind_group(1, self._device.create_bind_group(
                    layout=self._cloud_layout, entries=[{"binding": 0, "resource": clouds}]))
            render_pass.set_vertex_buffer(0, buffer)
            render_pass.draw(6, count)
        render_pass.end()

    def _blur_passes(self, encoder: wgpu.GPUCommandEncoder) -> None:
        """Window glow: windows -> windows_tmp (x) -> windows (y)."""
        for pipeline, src, dst in (
            (self._blur_x, "windows", "windows_tmp"), (self._blur_y, "windows_tmp", "windows"),
        ):
            render_pass = encoder.begin_render_pass(color_attachments=[{
                "view": self._view(dst), "load_op": "clear", "store_op": "store",
                "clear_value": (0, 0, 0, 0),
            }])
            render_pass.set_pipeline(pipeline)
            render_pass.set_bind_group(0, self._group(self._blur_layout, self._view(src)))
            render_pass.draw(3)
            render_pass.end()

    def _composite_pass(
        self, encoder: wgpu.GPUCommandEncoder, target: wgpu.GPUTextureView, fmt: str,
        look: "_Look", has_weather: bool, has_water: bool,
    ) -> None:
        """Grade everything into the output."""
        render_pass = encoder.begin_render_pass(color_attachments=[{
            "view": target, "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 1),
        }])
        render_pass.set_pipeline(self._composite_pipeline(fmt, look, has_weather, has_water))
        empty = self._empty_group
        render_pass.set_bind_group(0, self._get_scene_group())
        render_pass.set_bind_group(1, self._get_look_group(look))
        render_pass.set_bind_group(
            2, self._weather.create_composite_group() if has_weather else empty)
        render_pass.set_bind_group(3, self._water.create_composite_group() if has_water else empty)
        render_pass.draw(3)
        render_pass.end()
