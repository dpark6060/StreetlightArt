"""The water passes: ripples on the GPU, lamps and buildings in them.

Lamps and buildings get a texture each, which shaders/city_water.wgsl adds to the
picture along with the sky. That of the lamps is smaller than the picture.
"""

import math

import numpy as np
import wgpu

from .fixed_lights import FixedLights
from .gpu_scene import SPRITE_FLOATS
from .water_frame import MirrorKind, WaterFrame
from .water_mirrors import MIRRORS, Mirror
from .water_passes import LOADED, WaterPasses

_QUAD_VERTICES: int = 6


class WaterRenderer:
    """Owns the water's passes, its textures and its bind group in the composite."""

    def __init__(
        self, device: wgpu.GPUDevice, scene_layouts: tuple[wgpu.GPUBindGroupLayout, ...],
        additive: dict,
    ) -> None:
        """Compile the passes.

        Args:
            device: GPU device.
            scene_layouts: Layouts of bind group 0: of the lamps' passes (the frame's
                uniforms, the scene's depth, albedo) and of the mirror passes (the composite's).
            additive: Blending that adds up light.
        """
        self._passes = WaterPasses(device)
        self._wave_layout = self._passes.create_layout()
        self._streak_layout = self._passes.create_layout(LOADED)
        self.composite_layout = self._passes.create_layout(LOADED, LOADED)
        lamp_layout, mirror_layout = scene_layouts
        self._ripples = self._passes.create_pipeline(
            (lamp_layout, self._wave_layout), ("city_waves.wgsl", "city_ripples.wgsl"),
            ("vs_ripples", "fs_ripples"))
        self._streaks = self._passes.create_pipeline(
            (lamp_layout, self._streak_layout), ("city_waves.wgsl", "city_streaks.wgsl"),
            ("vs_streak", "fs_streak"), {"blend": additive}, [self._get_sprite_layout()])
        self._mirrors: dict[MirrorKind, Mirror] = {
            kind: mirror(self._passes, mirror_layout) for kind, mirror in MIRRORS.items()}
        self._mirror = self._mirrors[MirrorKind.FULL]  # the one this frame uses
        self._target_key: tuple | None = None  # what the textures were made for
        self._ripple_view: wgpu.GPUTextureView | None = None
        self._streak_view: wgpu.GPUTextureView | None = None
        self._lamps: wgpu.GPUBuffer | None = None
        self._lamp_count: int = 0

    @property
    def composite_files(self) -> tuple[str, ...]:
        """Shader files the composite needs for this frame's water."""
        return ("city_waves.wgsl", "city_water.wgsl", self._mirror.shader_file)

    def set_lamps(self, sprites: np.ndarray) -> None:
        """Upload the lamps that show in water.

        Args:
            sprites: (N, SPRITE_FLOATS) light sprites, the water's height in each one's
                fourth value.
        """
        self._lamp_count = len(sprites)
        if self._lamp_count:
            self._lamps = self._passes.device.create_buffer_with_data(
                data=np.ascontiguousarray(sprites), usage=wgpu.BufferUsage.VERTEX)

    def begin_frame(self, water: WaterFrame, size: tuple[int, int]) -> None:
        """Get ready to draw a frame.

        Args:
            water: The frame's water.
            size: (width, height) in pixels.
        """
        self._passes.update(water)
        quality = water.quality
        self._mirror = self._mirrors[quality.mirror]
        key = (size, quality.texel_px, quality.mirror)
        if key != self._target_key:
            small = (math.ceil(size[0] / quality.texel_px), math.ceil(size[1] / quality.texel_px))
            self._mirror.set_size(size, small)
            self._ripple_view = self._passes.create_target(small).create_view()
            self._streak_view = self._passes.create_target(small).create_view()
            self._target_key = key

    def draw_lamps(
        self, encoder: wgpu.GPUCommandEncoder, scene_group: wgpu.GPUBindGroup,
        fixed: FixedLights | None = None,
    ) -> None:
        """Read the ripples, and draw the lamps' streaks on them.

        Args:
            encoder: The frame's encoder, after the pass that draws the surfaces.
            scene_group: Bind group 0 of the lamps' passes.
            fixed: Lights with more lamps to draw.
        """
        self._passes.fill(
            encoder, self._ripple_view, self._ripples, scene_group,
            self._passes.create_group(self._wave_layout))
        render_pass = self._passes.begin_pass(encoder, self._streak_view)
        ripples = self._passes.create_group(self._streak_layout, self._ripple_view)
        self._passes.bind(render_pass, self._streaks, scene_group, ripples)
        if self._lamp_count:
            render_pass.set_vertex_buffer(0, self._lamps)
            render_pass.draw(_QUAD_VERTICES, self._lamp_count)
        if fixed is not None:
            fixed.draw_streaks(render_pass)
        render_pass.end()

    def draw_mirror(self, encoder: wgpu.GPUCommandEncoder, scene_group: wgpu.GPUBindGroup) -> None:
        """Draw the buildings in the water, after ``draw_lamps``.

        Args:
            encoder: The frame's encoder, after the passes that make the scene.
            scene_group: The composite's bind group 0.
        """
        self._mirror.draw(encoder, scene_group, self._ripple_view)

    def create_composite_group(self) -> wgpu.GPUBindGroup:
        """The composite's water: uniforms, ripples, and the buildings and lamps in it."""
        return self._passes.create_group(
            self.composite_layout, self._mirror.view, self._streak_view)

    @staticmethod
    def _get_sprite_layout() -> dict:
        """The vertex buffer layout of a light sprite: three vec4s an instance."""
        return {"array_stride": SPRITE_FLOATS * 4, "step_mode": "instance", "attributes": [
            {"format": "float32x4", "offset": 16 * i, "shader_location": i} for i in range(3)]}
