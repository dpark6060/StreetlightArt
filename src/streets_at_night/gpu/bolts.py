"""Lightning bolts: glowing lines added to the lamps' light."""

import functools
from dataclasses import dataclass

import numpy as np
import wgpu

from ..scene.storm import build_bolt
from .uniform_block import UniformBlock

# ``Bolt`` in shaders/city_bolts.wgsl, which says what each member holds.
BOLT_BLOCK = UniformBlock({"light": 1})

# How wide a bolt looks: its channel is centimeters, its glare is not (m).
_WIDTH_M: float = 2.0
_BOLT_LIGHT: float = 9.0

_SEGMENT_FLOATS: int = 7
_VERTICES: int = 6


@dataclass(frozen=True)
class BoltDraw:
    """The bolt in one frame: its packed BOLT_BLOCK, and its (S, 7) float32 segments."""

    uniforms: bytes
    segments: np.ndarray


@functools.lru_cache(maxsize=4)
def _get_segments(seed: int, top: tuple[float, ...], bottom: tuple[float, ...]) -> np.ndarray:
    """A bolt's segments, kept for the frames it lasts."""
    return build_bolt(seed, np.array(top), np.array(bottom)).astype(np.float32)


def build_bolt_draw(
    seed: int, top: tuple[float, ...], bottom: tuple[float, ...], light: np.ndarray
) -> BoltDraw:
    """Pack a frame of a bolt.

    Args:
        seed: Draws its shape.
        top: Where it leaves the clouds (m).
        bottom: Where it strikes (m).
        light: (3,) linear light of the flash.

    Returns:
        What to draw.
    """
    return BoltDraw(
        BOLT_BLOCK.pack({"light": (*light * _BOLT_LIGHT, _WIDTH_M)}), _get_segments(seed, top, bottom))


class BoltRenderer:
    """Draws bolts into the texture of the lamps."""

    def __init__(self, device: wgpu.GPUDevice, module: wgpu.GPUShaderModule,
                 frame_layout: wgpu.GPUBindGroupLayout, target: dict) -> None:
        """Create the pipeline.

        Args:
            device: GPU device.
            module: Compiled city_common.wgsl and city_bolts.wgsl.
            frame_layout: Layout of bind group 0: the frame's uniforms and the scene's depth.
            target: Format and blending of the texture they are added to.
        """
        self._device = device
        self._layout = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
             "buffer": {"type": wgpu.BufferBindingType.uniform}}])
        self._pipeline = device.create_render_pipeline(
            layout=device.create_pipeline_layout(bind_group_layouts=[frame_layout, self._layout]),
            vertex={"module": module, "entry_point": "vs_bolt", "buffers": [{
                "array_stride": _SEGMENT_FLOATS * 4, "step_mode": "instance", "attributes": [
                    {"format": "float32x3", "offset": 0, "shader_location": 0},
                    {"format": "float32x3", "offset": 12, "shader_location": 1},
                    {"format": "float32", "offset": 24, "shader_location": 2}]}]},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
            fragment={"module": module, "entry_point": "fs_bolt", "targets": [target]},
        )

    def draw(
        self, render_pass: wgpu.GPURenderPassEncoder, frame_group: wgpu.GPUBindGroup, bolt: BoltDraw
    ) -> None:
        """Draw a frame's bolt.

        Args:
            render_pass: The pass that adds up lamps.
            frame_group: Bind group 0.
            bolt: The bolt.
        """
        uniforms = self._device.create_buffer_with_data(
            data=bolt.uniforms, usage=wgpu.BufferUsage.UNIFORM)
        segments = self._device.create_buffer_with_data(
            data=bolt.segments, usage=wgpu.BufferUsage.VERTEX)
        render_pass.set_pipeline(self._pipeline)
        render_pass.set_bind_group(0, frame_group)
        render_pass.set_bind_group(1, self._device.create_bind_group(
            layout=self._layout, entries=[{"binding": 0, "resource": {"buffer": uniforms}}]))
        render_pass.set_vertex_buffer(0, segments)
        render_pass.draw(_VERTICES, len(bolt.segments))
