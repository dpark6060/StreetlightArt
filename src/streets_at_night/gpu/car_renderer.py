"""The compute pass that drives cars and writes the lights of those in view.

Its output goes straight into the city renderer's sprite and pool pipelines:
two instance buffers and the indirect draws that say how much of each is used.
"""

import typing as t
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wgpu

from .car_buffers import CAR_FRAME_BYTES, CarBuffers
from .gpu_scene import SPRITE_FLOATS
from .light_table import CITY_POOL_FLOATS

_SHADER: Path = Path(__file__).parent / "shaders" / "city_cars.wgsl"
_WORKGROUP_SIZE: int = 64

# Most a car can write: two lamps; the headlight beam and two taillight pools.
_SPRITES_PER_CAR: int = 2
_POOLS_PER_CAR: int = 3

# Byte offset of the pool draw (five uint32, indexed) after the sprite draw (four).
_POOL_DRAW_OFFSET: int = 16


@dataclass(frozen=True)
class CarFrameInputs:
    """What changes from frame to frame.

    Attributes:
        frame: Packed CarFrame uniforms (car_buffers.pack_car_frame).
        shifts: (L,) float32 meters driven per lane (CarBuffers.get_shifts).
        glow_match: car_buffers.build_glow_match.
    """

    frame: bytes
    shifts: np.ndarray
    glow_match: np.ndarray


class CarRenderer:
    """Owns the cars' buffers and the pass over them."""

    def __init__(self, device: wgpu.GPUDevice) -> None:
        """Compile the pass.

        Args:
            device (wgpu.GPUDevice): GPU device.
        """
        self._device = device
        self._pipeline = device.create_compute_pipeline(
            layout="auto", compute={
                "module": device.create_shader_module(code=_SHADER.read_text()),
                "entry_point": "drive_cars",
            })
        self._frame = device.create_buffer(
            size=CAR_FRAME_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self._draws = device.create_buffer(
            size=36, usage=(wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.INDIRECT
                            | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC))
        self._count = 0
        self._static: t.List[wgpu.GPUBuffer] = []
        self._shifts: t.Optional[wgpu.GPUBuffer] = None
        self._sprites: t.Optional[wgpu.GPUBuffer] = None
        self._pools: t.Optional[wgpu.GPUBuffer] = None

    def set_cars(self, buffers: CarBuffers) -> None:
        """Upload a scene's cars.

        Args:
            buffers (CarBuffers): From car_buffers.pack_traffic.
        """
        self._count = len(buffers.cars)
        if self._count == 0:
            return
        storage = wgpu.BufferUsage.STORAGE
        self._static = [
            self._device.create_buffer_with_data(data=data, usage=storage)
            for data in (buffers.points, buffers.lanes, buffers.cars)
        ]
        self._shifts = self._device.create_buffer(
            size=4 * len(buffers.lanes), usage=storage | wgpu.BufferUsage.COPY_DST)
        output = storage | wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_SRC
        self._sprites = self._device.create_buffer(
            size=4 * SPRITE_FLOATS * _SPRITES_PER_CAR * self._count, usage=output)
        self._pools = self._device.create_buffer(
            size=4 * CITY_POOL_FLOATS * _POOLS_PER_CAR * self._count, usage=output)

    def drive(
        self, encoder: wgpu.GPUCommandEncoder, inputs: CarFrameInputs, heights: wgpu.GPUTextureView,
        sprite_vertices: int, pool_indices: int,
    ) -> None:
        """Work out this frame's car lights.

        Args:
            encoder (wgpu.GPUCommandEncoder): The frame's encoder, before the
                passes that draw the cars.
            inputs (CarFrameInputs): This frame's inputs.
            heights (wgpu.GPUTextureView): The terrain's heights.
            sprite_vertices (int): Vertices per sprite instance.
            pool_indices (int): Indices per pool instance.
        """
        if self._count == 0:
            return
        queue = self._device.queue
        queue.write_buffer(self._frame, 0, inputs.frame)
        queue.write_buffer(self._shifts, 0, inputs.shifts)
        queue.write_buffer(self._draws, 0, np.array(
            [sprite_vertices, 0, 0, 0, pool_indices, 0, 0, 0, 0], dtype=np.uint32))
        glow_match = self._device.create_buffer_with_data(
            data=inputs.glow_match, usage=wgpu.BufferUsage.STORAGE)
        resources = [{"buffer": self._frame}, heights, *(
            {"buffer": buffer} for buffer in (
                *self._static, self._shifts, glow_match, self._sprites, self._pools, self._draws)
        )]
        group = self._device.create_bind_group(
            layout=self._pipeline.get_bind_group_layout(0),
            entries=[{"binding": i, "resource": r} for i, r in enumerate(resources)])
        compute = encoder.begin_compute_pass()
        compute.set_pipeline(self._pipeline)
        compute.set_bind_group(0, group)
        compute.dispatch_workgroups((self._count + _WORKGROUP_SIZE - 1) // _WORKGROUP_SIZE)
        compute.end()

    def draw_sprites(self, render_pass: wgpu.GPURenderPassEncoder) -> None:
        """Draw the lamps with the pass's current (sprite) pipeline."""
        if self._count:
            render_pass.set_vertex_buffer(0, self._sprites)
            render_pass.draw_indirect(self._draws, 0)

    def draw_pools(self, render_pass: wgpu.GPURenderPassEncoder) -> None:
        """Draw the pools with the pass's current (decal) pipeline and index buffer."""
        if self._count:
            render_pass.set_vertex_buffer(0, self._pools)
            render_pass.draw_indexed_indirect(self._draws, _POOL_DRAW_OFFSET)

    def read_lights(self) -> t.Tuple[np.ndarray, np.ndarray]:
        """The last frame's records, read back from the GPU (for tests).

        Returns:
            tuple[np.ndarray, np.ndarray]: (S, SPRITE_FLOATS) sprites and
            (K, CITY_POOL_FLOATS) pools, in no particular order.
        """
        queue = self._device.queue
        draws = np.frombuffer(queue.read_buffer(self._draws), dtype=np.uint32)
        return tuple(
            np.frombuffer(queue.read_buffer(buffer), dtype=np.float32).reshape(-1, floats)[:count]
            for buffer, floats, count in (
                (self._sprites, SPRITE_FLOATS, int(draws[1])),
                (self._pools, CITY_POOL_FLOATS, int(draws[5])),
            )
        )
