"""wgpu renderer for the full city.

Once per geometry: the zone triangles are rendered top-down into the zone
color map the terrain samples.

Passes per frame:
  0. Moving cars, when they drive: a compute pass (car_renderer) writes the
     sprites and pools of the cars in view, drawn along with the rest in 2 and 3.
  1. Surfaces: the terrain (painted per pixel with zone colors and roads,
     albedo alpha 1 = ground), raised roads (alpha 1 to 2 on top, -1 and down
     on the sides), then roofs and walls (alpha 0, or 3 and up while they
     catch light), all depth tested (reversed depth: 1 at the near plane, 0
     at the far plane). Walls also write procedural window emission to a
     second target.
  2. Pool decals: every pooled light's box around its pool, lit only where
     the scene surface is ground or a deck top at the light's own height,
     and faintly on the sides of raised roads and on buildings
     ([buildings] reflectance).
  3. Lights: core/glow sprites (source-occlusion tested, shifted by the
     atmospheric shimmer) and stars.
  4. Window glow: separable box blur of the window target.
  5. Composite: albedo + knee(pools) + windows + lights + horizon glow +
     airlight, then vignette, exposure, tone map, sRGB. Vibes have
     their own composite (city_neon.wgsl).
"""

import struct
import typing as t
from pathlib import Path

import numpy as np
import wgpu

from .car_buffers import CarBuffers
from .car_renderer import CarFrameInputs, CarRenderer
from .city_buffers import ROOF_FLOATS, ZONE_FLOATS, CityGeometry, ZoneMap
from .city_frame import CITY_FRAME_BYTES, STAR_FLOATS
from .vibes import NEON_BYTES
from .deck_buffers import DECK_FLOATS
from .gpu_scene import SPRITE_FLOATS
from .haze_buffers import HAZE_BYTES
from .light_table import CITY_POOL_FLOATS
from .renderer import _ADDITIVE_BLEND, _ROW_ALIGN_BYTES

HDR_FORMAT: str = wgpu.TextureFormat.rgba16float
DEPTH_FORMAT: str = wgpu.TextureFormat.depth32float
# Depth is reversed (city_frame.get_reversed_view_projection): nearer surfaces
# have greater depth, and the clear value is the far plane (SKY_DEPTH in WGSL).
DEPTH_COMPARE: str = wgpu.CompareFunction.greater
DEPTH_CLEAR: float = 0.0
# sRGB storage keeps the dark zone colors' precision; sampling returns linear.
ZONE_MAP_FORMAT: str = wgpu.TextureFormat.rgba8unorm_srgb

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
            size=CITY_FRAME_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self._haze_uniforms = device.create_buffer(
            size=HAZE_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self._neon_uniforms = device.create_buffer(
            size=NEON_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self._size: t.Tuple[int, int] = (0, 0)
        self._targets: t.Dict[str, wgpu.GPUTexture] = {}
        self._geometry: t.Dict[str, t.Tuple[t.Optional[wgpu.GPUBuffer], int]] = {}
        self._lights: t.Dict[str, t.Tuple[t.Optional[wgpu.GPUBuffer], int]] = {}
        self._walls: t.Optional[wgpu.GPUBuffer] = None
        self._window_buildings: t.Optional[wgpu.GPUBuffer] = None
        self._window_floors: t.Optional[wgpu.GPUBuffer] = None
        self._terrain_group: t.Optional[wgpu.GPUBindGroup] = None
        self._terrain_grid: t.Tuple[int, int] = (0, 0)  # (rows, cols)
        self._heights: t.Optional[wgpu.GPUTextureView] = None
        self._cars = CarRenderer(device)
        self._decal_box = device.create_buffer_with_data(
            data=_DECAL_BOX, usage=wgpu.BufferUsage.INDEX)
        self._build_layouts()
        self._build_pipelines()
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
        self._heights = self._upload_heights(geometry.terrain.heights)
        self._terrain_group = self._device.create_bind_group(
            layout=self._terrain_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": self._upload_terrain_params(geometry)}},
                {"binding": 1, "resource": self._heights},
                {"binding": 2, "resource": self._render_zone_map(geometry.zones)},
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
        light_buildings: bool,
        target: wgpu.GPUTextureView,
        size: t.Tuple[int, int],
        target_format: t.Optional[str] = None,
        cars: t.Optional[CarFrameInputs] = None,
        neon: t.Optional[bytes] = None,
    ) -> None:
        """Render one frame of the uploaded geometry, windows and lights.

        Args:
            frame (bytes): Packed city frame uniforms.
            haze (bytes): Packed shimmer uniforms (gpu/haze_buffers).
            sky_linear (tuple[float, float, float]): Linear sky color.
            light_buildings (bool): Buildings catch pools (the frame's
                reflectance is above 0).
            target (wgpu.GPUTextureView): Output view.
            size (tuple[int, int]): (width, height) in pixels.
            target_format (str, optional): Format of target; defaults to
                output_format.
            cars (CarFrameInputs, optional): Drive the uploaded cars and draw
                them on top of the uploaded lights.
            neon (bytes, optional): Packed settings of a vibe
                (gpu/vibes.pack_neon), which recolor the frame.
        """
        device = self._device
        self._ensure_targets(size)
        device.queue.write_buffer(self._uniforms, 0, frame)
        device.queue.write_buffer(self._haze_uniforms, 0, haze)
        encoder = device.create_command_encoder()
        if cars is not None:
            self._cars.drive(encoder, cars, self._heights, _SPRITE_VERTICES, len(_DECAL_BOX))
        self._surface_pass(encoder, sky_linear)
        self._decal_pass(encoder, light_buildings, cars is not None)
        self._light_pass(encoder, cars is not None)
        self._blur_passes(encoder)
        if neon is not None:
            device.queue.write_buffer(self._neon_uniforms, 0, neon)
        self._composite_pass(encoder, target, target_format or self.output_format, neon is not None)
        device.queue.submit([encoder.finish()])

    def render_offscreen(
        self, *args: t.Any, size: t.Tuple[int, int], neon: t.Optional[bytes] = None
    ) -> np.ndarray:
        """Render to an offscreen rgba8unorm texture and read it back.

        The frame uniforms must have encode_srgb set (rgba8unorm is linear).

        Args:
            *args: frame, haze, sky_linear, light_buildings (as render()).
            size (tuple[int, int]): (width, height) in pixels.
            neon (bytes, optional): As render().

        Returns:
            np.ndarray: (H, W, 3) uint8 sRGB image.
        """
        width, height = size
        texture = self._device.create_texture(
            size=(width, height, 1), format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
        )
        self.render(*args, texture.create_view(), size, wgpu.TextureFormat.rgba8unorm, neon=neon)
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
        # Walls, window table buildings, window table floors.
        self._surface_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": _STAGES, "buffer": _UNIFORM},
            *[{"binding": i, "visibility": _STAGES, "buffer": storage} for i in (1, 2, 3)],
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

        # Group 1 of the neon composite.
        self._neon_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT, "buffer": _UNIFORM},
        ])

    def _build_pipelines(self) -> None:
        """Create every render pipeline."""
        d = self._device
        terrain = _shader(d, "city_common.wgsl", "city_terrain.wgsl")
        decks = _shader(d, "city_common.wgsl", "city_decks.wgsl")
        buildings = _shader(d, "city_common.wgsl", "city_buildings.wgsl")
        decals = _shader(d, "city_common.wgsl", "pool_falloff.wgsl", "city_decals.wgsl")
        sprites = _shader(d, "city_common.wgsl", "city_haze.wgsl", "sprites.wgsl")
        post = _shader(d, "city_common.wgsl", "pool_falloff.wgsl", "city_post.wgsl")

        surface_targets = [{"format": HDR_FORMAT}, {"format": HDR_FORMAT}]
        tested = {"format": DEPTH_FORMAT, "depth_write_enabled": True,
                  "depth_compare": DEPTH_COMPARE}

        self._terrain_pipeline = self._pipeline(
            [self._uniform_layout, self._terrain_layout], terrain, "vs_terrain", "fs_terrain",
            [], surface_targets, tested, topology=wgpu.PrimitiveTopology.triangle_strip)
        self._deck_pipeline = self._pipeline(
            [self._uniform_layout], decks, "vs_deck", "fs_deck",
            [_layout(DECK_FLOATS, [3, 3, 4])], surface_targets, tested)
        self._zone_map_pipeline = self._pipeline(
            [], terrain, "vs_zone_map", "fs_zone_map", [_layout(ZONE_FLOATS, [2, 3])],
            [{"format": ZONE_MAP_FORMAT}], None)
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
        hdr = [{"format": HDR_FORMAT}]
        self._blur_x = self._pipeline([self._blur_layout], post, "vs_fullscreen", "fs_blur_x", [], hdr, None)
        self._blur_y = self._pipeline([self._blur_layout], post, "vs_fullscreen", "fs_blur_y", [], hdr, None)
        self._post_module = post
        self._composite_pipelines: t.Dict[t.Tuple[str, bool], wgpu.GPURenderPipeline] = {}

    def _composite_pipeline(self, fmt: str, is_neon: bool) -> wgpu.GPURenderPipeline:
        """A composite pipeline for an output format (created on first use)."""
        key = (fmt, is_neon)
        if key not in self._composite_pipelines:
            layouts, module, entry = [self._composite_layout], self._post_module, "fs_composite"
            if is_neon:
                layouts.append(self._neon_layout)
                module = _shader(
                    self._device, "city_common.wgsl", "pool_falloff.wgsl", "city_post.wgsl",
                    "city_neon.wgsl")
                entry = "fs_neon"
            self._composite_pipelines[key] = self._pipeline(
                layouts, module, "vs_fullscreen", entry, [], [{"format": fmt}], None)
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

    def _render_zone_map(self, zones: ZoneMap) -> wgpu.GPUTextureView:
        """Render the zone triangles top-down into a new zone color map.

        Texels no zone covers stay (0, 0, 0, 0), so the terrain shows its plain
        ground color there.
        """
        width, height = zones.size
        texture = self._device.create_texture(
            size=(width, height, 1), format=ZONE_MAP_FORMAT,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        encoder = self._device.create_command_encoder()
        render_pass = encoder.begin_render_pass(color_attachments=[{
            "view": texture.create_view(), "clear_value": (0, 0, 0, 0),
            "load_op": "clear", "store_op": "store",
        }])
        buffer, count = self._upload(zones.triangles, wgpu.BufferUsage.VERTEX)
        if count:
            render_pass.set_pipeline(self._zone_map_pipeline)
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
        render_pass.set_pipeline(self._terrain_pipeline)
        render_pass.set_bind_group(0, self._group(self._uniform_layout))
        render_pass.set_bind_group(1, self._terrain_group)
        render_pass.draw(2 * cols, rows - 1)
        decks, deck_count = self._geometry["decks"]
        if deck_count:
            render_pass.set_pipeline(self._deck_pipeline)
            render_pass.set_vertex_buffer(0, decks)
            render_pass.draw(deck_count)

        render_pass.set_bind_group(0, self._group(
            self._surface_layout, {"buffer": self._walls},
            {"buffer": self._window_buildings}, {"buffer": self._window_floors},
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

    def _get_decal_pipeline(self, light_buildings: bool) -> wgpu.GPURenderPipeline:
        """The pool pipeline for what this frame lights: the plainest that does it all.

        Each has its own shader code, so what it doesn't light can't change its
        rounding.
        """
        if light_buildings:
            return self._building_decal_pipeline
        _, deck_count = self._geometry["decks"]
        return self._deck_decal_pipeline if deck_count else self._decal_pipeline

    def _decal_pass(
        self, encoder: wgpu.GPUCommandEncoder, light_buildings: bool, with_cars: bool
    ) -> None:
        """Pools on the ground, raised roads and buildings into the pools target."""
        render_pass = self._additive_pass(encoder, "pools", depth_tested=True)
        render_pass.set_pipeline(self._get_decal_pipeline(light_buildings))
        render_pass.set_bind_group(0, self._group(
            self._decal_layout, self._view("depth"), self._view("albedo"),
            self._view("windows")))
        render_pass.set_index_buffer(self._decal_box, wgpu.IndexFormat.uint16)
        buffer, count = self._lights["pools"]
        if count:
            render_pass.set_vertex_buffer(0, buffer)
            render_pass.draw_indexed(len(_DECAL_BOX), count)
        if with_cars:
            self._cars.draw_pools(render_pass)
        render_pass.end()

    def _light_pass(self, encoder: wgpu.GPUCommandEncoder, with_cars: bool) -> None:
        """Light cores/glows and stars into the lights target."""
        render_pass = self._additive_pass(encoder, "lights")
        render_pass.set_pipeline(self._sprite_pipeline)
        render_pass.set_bind_group(0, self._group(self._depth_layout, self._view("depth")))
        render_pass.set_bind_group(1, self._haze_group)
        buffer, count = self._lights["sprites"]
        if count:
            render_pass.set_vertex_buffer(0, buffer)
            render_pass.draw(_SPRITE_VERTICES, count)
        if with_cars:
            self._cars.draw_sprites(render_pass)
        buffer, count = self._lights["stars"]
        if count:
            render_pass.set_pipeline(self._star_pipeline)
            render_pass.set_bind_group(0, self._group(self._uniform_layout))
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
        is_neon: bool,
    ) -> None:
        """Grade everything into the output."""
        render_pass = encoder.begin_render_pass(color_attachments=[{
            "view": target, "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 1),
        }])
        render_pass.set_pipeline(self._composite_pipeline(fmt, is_neon))
        render_pass.set_bind_group(0, self._group(
            self._composite_layout, self._view("albedo"), self._view("pools"),
            self._view("windows"), self._view("lights"), self._view("depth"),
        ))
        if is_neon:
            render_pass.set_bind_group(1, self._device.create_bind_group(
                layout=self._neon_layout,
                entries=[{"binding": 0, "resource": {"buffer": self._neon_uniforms}}]))
        render_pass.draw(3)
        render_pass.end()
