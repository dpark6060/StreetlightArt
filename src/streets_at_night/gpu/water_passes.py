"""What every water pass needs: the ripples on the GPU, and how to build and run a pass.

Bind group 3 of a water shader holds the uniforms, the ripples and their sampler
(shaders/city_waves.wgsl), then what the pass itself reads.
"""

from pathlib import Path

import numpy as np
import wgpu

from .water_frame import WATER_BLOCK, WaterFrame
from .water_waves import TILE

_SHADER_DIR: Path = Path(__file__).parent / "shaders"
TARGET_FORMAT: str = wgpu.TextureFormat.rgba16float

# What else a pass can read: a texture by the pixel, one between pixels, a sampler.
LOADED: dict = {"texture": {"sample_type": wgpu.TextureSampleType.unfilterable_float}}
SAMPLED: dict = {"texture": {"sample_type": wgpu.TextureSampleType.float}}
SAMPLER: dict = {"sampler": {"type": wgpu.SamplerBindingType.filtering}}

# Seen from low down a pixel covers a long, thin strip of water.
_MAX_ANISOTROPY: int = 16


def load_shader(device: wgpu.GPUDevice, *files: str) -> wgpu.GPUShaderModule:
    """Compile files from shaders/ as one module."""
    return device.create_shader_module(
        code="\n".join((_SHADER_DIR / file).read_text() for file in files))


class WaterPasses:
    """Holds the frame's water on the GPU, and builds and runs passes that read it."""

    def __init__(self, device: wgpu.GPUDevice) -> None:
        """Create the uniforms and an empty ripple texture.

        Args:
            device: GPU device.
        """
        self.device = device
        self._uniforms = device.create_buffer(
            size=WATER_BLOCK.size, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self._sampler = device.create_sampler(
            mag_filter="linear", min_filter="linear", mipmap_filter="linear",
            address_mode_u="repeat", address_mode_v="repeat", max_anisotropy=_MAX_ANISOTROPY)
        self._waves = device.create_texture(
            size=(TILE, TILE, 1), format=wgpu.TextureFormat.rgba16float,
            mip_level_count=TILE.bit_length(),
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self._empty_layout = device.create_bind_group_layout(entries=[])
        self._empty_group = device.create_bind_group(layout=self._empty_layout, entries=[])
        self._uploaded: list[np.ndarray] | None = None  # the ripples now on the GPU

    def update(self, water: WaterFrame) -> None:
        """Upload a frame's water.

        Args:
            water: The frame's water.
        """
        self.device.queue.write_buffer(self._uniforms, 0, water.uniforms)
        if water.waves is not self._uploaded:
            self._upload_waves(water.waves)

    def create_layout(self, *more: dict) -> wgpu.GPUBindGroupLayout:
        """Layout of a bind group 3.

        Args:
            *more: What the pass reads besides the ripples: LOADED, SAMPLED or SAMPLER.
        """
        both = wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT
        shared = [{"buffer": {"type": wgpu.BufferBindingType.uniform}}, SAMPLED, SAMPLER]
        return self.device.create_bind_group_layout(entries=[
            *({"binding": i, "visibility": both, **entry} for i, entry in enumerate(shared)),
            *({"binding": len(shared) + i, "visibility": wgpu.ShaderStage.FRAGMENT, **entry}
              for i, entry in enumerate(more)),
        ])

    def create_group(
        self, layout: wgpu.GPUBindGroupLayout, *more: wgpu.GPUTextureView | wgpu.GPUSampler
    ) -> wgpu.GPUBindGroup:
        """A bind group 3.

        Args:
            layout: From ``create_layout``.
            *more: What the layout has besides the ripples.
        """
        resources = [{"buffer": self._uniforms}, self._waves.create_view(), self._sampler, *more]
        return self.device.create_bind_group(layout=layout, entries=[
            {"binding": i, "resource": resource} for i, resource in enumerate(resources)])

    def create_pipeline(
        self, layouts: tuple[wgpu.GPUBindGroupLayout, wgpu.GPUBindGroupLayout],
        files: tuple[str, ...], entry_points: tuple[str, str], target: dict | None = None,
        buffers: list[dict] | None = None,
    ) -> wgpu.GPURenderPipeline:
        """One pass's pipeline.

        Args:
            layouts: Of bind groups 0 and 3.
            files: Shader files after city_common.wgsl.
            entry_points: Of the vertex and the fragment shader.
            target: What the color target has besides its format.
            buffers: Vertex buffer layouts.
        """
        module = load_shader(self.device, "city_common.wgsl", *files)
        # Groups 1 and 2 are the composite's look and weather, so the water is always 3.
        layout = self.device.create_pipeline_layout(bind_group_layouts=[
            layouts[0], self._empty_layout, self._empty_layout, layouts[1]])
        vertex, fragment = entry_points
        return self.device.create_render_pipeline(
            layout=layout,
            vertex={"module": module, "entry_point": vertex, "buffers": buffers or []},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
            fragment={"module": module, "entry_point": fragment,
                      "targets": [{"format": TARGET_FORMAT, **(target or {})}]},
        )

    def create_target(self, size: tuple[int, int], levels: int = 1) -> wgpu.GPUTexture:
        """A texture to draw into and read from.

        Args:
            size: (width, height) in texels.
            levels: Mip levels.
        """
        return self.device.create_texture(
            size=(*size, 1), format=TARGET_FORMAT, mip_level_count=levels,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING)

    @staticmethod
    def begin_pass(
        encoder: wgpu.GPUCommandEncoder, view: wgpu.GPUTextureView
    ) -> wgpu.GPURenderPassEncoder:
        """Start drawing into a cleared texture."""
        return encoder.begin_render_pass(color_attachments=[{
            "view": view, "clear_value": (0, 0, 0, 0), "load_op": "clear", "store_op": "store"}])

    def bind(
        self, render_pass: wgpu.GPURenderPassEncoder, pipeline: wgpu.GPURenderPipeline,
        scene_group: wgpu.GPUBindGroup, water_group: wgpu.GPUBindGroup,
    ) -> None:
        """Set a pass's pipeline and bind groups."""
        render_pass.set_pipeline(pipeline)
        render_pass.set_bind_group(0, scene_group)
        render_pass.set_bind_group(1, self._empty_group)
        render_pass.set_bind_group(2, self._empty_group)
        render_pass.set_bind_group(3, water_group)

    def fill(
        self, encoder: wgpu.GPUCommandEncoder, view: wgpu.GPUTextureView,
        pipeline: wgpu.GPURenderPipeline, scene_group: wgpu.GPUBindGroup,
        water_group: wgpu.GPUBindGroup,
    ) -> None:
        """Run a pass that covers its whole texture."""
        render_pass = self.begin_pass(encoder, view)
        self.bind(render_pass, pipeline, scene_group, water_group)
        render_pass.draw(3)
        render_pass.end()

    def _upload_waves(self, levels: list[np.ndarray]) -> None:
        """Write the ripples and their smaller copies."""
        for number, level in enumerate(levels):
            side = len(level)
            self.device.queue.write_texture(
                {"texture": self._waves, "mip_level": number, "origin": (0, 0, 0)},
                np.ascontiguousarray(level),
                {"offset": 0, "bytes_per_row": side * 8, "rows_per_image": side}, (side, side, 1))
        self._uploaded = levels
