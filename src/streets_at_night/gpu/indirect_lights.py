"""Lights that a compute pass writes: instance buffers for the city renderer's sprite and
pool pipelines, and the indirect draws that say how much of each is used."""

import typing as t

import numpy as np
import wgpu

from .gpu_scene import SPRITE_FLOATS
from .light_table import CITY_POOL_FLOATS

# The draws, one after the other: sprites (four uint32), pools (five, indexed), and what
# city_streaks.wgsl draws in water (four).
_DRAW_WORDS: int = 13
_POOL_DRAW_OFFSET: int = 16
STREAK_DRAW_OFFSET: int = 36


class IndirectLights:
    """The buffers of one such pass. A subclass fills them."""

    def __init__(self, device: wgpu.GPUDevice) -> None:
        """Create the draws; a subclass creates the rest with its lights.

        Args:
            device: GPU device.
        """
        self._device = device
        self._draws = device.create_buffer(
            size=4 * _DRAW_WORDS, usage=(
                wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.INDIRECT
                | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC))
        self._count: int = 0  # what the pass works through; nothing is drawn while it is 0
        self._sprites: t.Optional[wgpu.GPUBuffer] = None
        self._pools: t.Optional[wgpu.GPUBuffer] = None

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
            (S, SPRITE_FLOATS) sprites and (K, CITY_POOL_FLOATS) pools, in no
            particular order.
        """
        return (self._read(self._sprites, SPRITE_FLOATS, 1),
                self._read(self._pools, CITY_POOL_FLOATS, 5))

    def _read(self, buffer: wgpu.GPUBuffer, floats: int, count_word: int) -> np.ndarray:
        """The records in use in a buffer, whose number is one of the draws' words."""
        queue = self._device.queue
        count = int(np.frombuffer(queue.read_buffer(self._draws), dtype=np.uint32)[count_word])
        return np.frombuffer(queue.read_buffer(buffer), dtype=np.float32).reshape(-1, floats)[:count]

    def _create_output(self, floats: int, records: int) -> wgpu.GPUBuffer:
        """A buffer the pass writes and the renderer draws."""
        return self._device.create_buffer(
            size=4 * floats * max(records, 1),
            usage=(wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_SRC))

    def _reset_draws(self, sprite_vertices: int, pool_indices: int) -> None:
        """Set every draw to no instances, before the pass counts them."""
        self._device.queue.write_buffer(self._draws, 0, np.array(
            [sprite_vertices, 0, 0, 0, pool_indices, 0, 0, 0, 0, sprite_vertices, 0, 0, 0],
            dtype=np.uint32))
