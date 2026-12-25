"""Light that lit windows cast on the wall around them, worked out once.

A compute pass (shaders/city_window_glow.wgsl) stores one packed color per
window cell of every wall: the light of the lit windows around it. The wall
shader only blends between stored cells, so frames cost the same however far the
light reaches. It is worked out again when the buildings, their windows or the
reach change, never for a camera move or a change of strength.
"""

from pathlib import Path

import numpy as np
import wgpu

_SHADER_DIR: Path = Path(__file__).parent / "shaders"
_SHADERS: tuple[str, ...] = ("city_common.wgsl", "city_windows.wgsl", "city_window_glow.wgsl")
_WORKGROUP_SIZE: int = 64
_MAX_WORKGROUPS: int = 65535  # per dimension of one dispatch

# In order: each window's own light, spread along its row, then up its column.
_STEPS: tuple[str, ...] = ("store_windows", "spread_across", "spread_up")

# Keeps a column count that lands on a whole number from rounding below the shader's.
_COLUMN_SLACK: float = 1e-3


def get_first_cells(walls: np.ndarray, buildings: np.ndarray) -> tuple[np.ndarray, int]:
    """Where each wall's cells start in the stored glow.

    Args:
        walls: (K, WALL_FLOATS) wall records (city_buffers).
        buildings: (B, WINDOW_BUILDING_FLOATS) window records (window_buffers).

    Returns:
        (K,) uint32 first cell of each wall, and the number of cells in all.
        A wall's cells go row by row from the bottom.
    """
    building = buildings[np.ascontiguousarray(walls[:, 4]).view(np.uint32)]
    rows, pitch, margin = building[:, 2], building[:, 3], building[:, 6]
    usable = walls[:, 3] - 2.0 * margin
    has_windows = (usable > 0.0) & (rows > 0.0) & (pitch > 0.0)
    cols = np.floor(usable / np.where(has_windows, pitch, 1.0) + _COLUMN_SLACK)
    cells = np.where(has_windows, cols * rows, 0.0).astype(np.int64)
    return (np.cumsum(cells) - cells).astype(np.uint32), int(cells.sum())


class WindowGlow:
    """Owns the stored glow and the pass that works it out."""

    def __init__(self, device: wgpu.GPUDevice) -> None:
        """Compile the pass.

        Args:
            device: GPU device.
        """
        self._device = device
        module = device.create_shader_module(
            code="\n".join((_SHADER_DIR / name).read_text() for name in _SHADERS))
        storage = {"type": wgpu.BufferBindingType.read_only_storage}
        output = {"type": wgpu.BufferBindingType.storage}
        uniform = {"type": wgpu.BufferBindingType.uniform}
        visibility = wgpu.ShaderStage.COMPUTE
        self._city_layout = device.create_bind_group_layout(entries=[
            {"binding": i, "visibility": visibility, "buffer": storage} for i in (1, 2, 3)])
        self._glow_layout = device.create_bind_group_layout(entries=[
            {"binding": i, "visibility": visibility, "buffer": kind}
            for i, kind in enumerate((uniform, storage, storage, output))])
        layout = device.create_pipeline_layout(
            bind_group_layouts=[self._city_layout, self._glow_layout])
        self._pipelines = [
            device.create_compute_pipeline(
                layout=layout, compute={"module": module, "entry_point": step})
            for step in _STEPS
        ]
        self._reach_m: float | None = None  # what the stored glow was worked out for
        self.first_cells = self._create_cells(1)
        self.cells = self._create_cells(1)

    def forget(self) -> None:
        """Work the glow out again before its next use: walls or windows changed."""
        self._reach_m = None

    def update(
        self, encoder: wgpu.GPUCommandEncoder, reach_m: float,
        walls: tuple[np.ndarray, wgpu.GPUBuffer], buildings: tuple[np.ndarray, wgpu.GPUBuffer],
        floors: wgpu.GPUBuffer,
    ) -> None:
        """Work out the glow, unless the stored one still holds.

        Args:
            encoder: The frame's encoder, before the pass that draws walls.
            reach_m: How far the light spreads, in meters.
            walls: Wall records, and the buffer that holds them.
            buildings: Window records of the buildings, and their buffer.
            floors: The window floors' buffer.
        """
        if reach_m == self._reach_m:
            return
        self._reach_m = reach_m
        wall_records, wall_buffer = walls
        building_records, building_buffer = buildings
        first_cells, count = get_first_cells(wall_records, building_records)
        self.first_cells = self._device.create_buffer_with_data(
            data=first_cells, usage=wgpu.BufferUsage.STORAGE)
        self.cells, spare = self._create_cells(max(count, 1)), self._create_cells(max(count, 1))
        if count == 0:
            return
        groups_x = min(-(-len(wall_records) // _WORKGROUP_SIZE), _MAX_WORKGROUPS)
        groups_y = -(-len(wall_records) // (_WORKGROUP_SIZE * groups_x))
        settings = self._device.create_buffer_with_data(
            data=np.array([reach_m, groups_x * _WORKGROUP_SIZE, 0.0, 0.0], dtype=np.float32),
            usage=wgpu.BufferUsage.UNIFORM)
        city = self._create_group(
            self._city_layout, {1: wall_buffer, 2: building_buffer, 3: floors})
        # Each step reads what the one before wrote; the last writes self.cells.
        outputs = (self.cells, spare, self.cells)
        inputs = (spare, self.cells, spare)
        for pipeline, source, output in zip(self._pipelines, inputs, outputs):
            compute = encoder.begin_compute_pass()
            compute.set_pipeline(pipeline)
            compute.set_bind_group(0, city)
            compute.set_bind_group(1, self._create_group(
                self._glow_layout, {0: settings, 1: self.first_cells, 2: source, 3: output}))
            compute.dispatch_workgroups(groups_x, groups_y)
            compute.end()

    def _create_cells(self, count: int) -> wgpu.GPUBuffer:
        """A buffer of packed colors (one uint32 each), black until written."""
        return self._device.create_buffer(
            size=4 * count, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)

    def _create_group(
        self, layout: wgpu.GPUBindGroupLayout, buffers: dict[int, wgpu.GPUBuffer]
    ) -> wgpu.GPUBindGroup:
        """A bind group of whole buffers by binding."""
        return self._device.create_bind_group(layout=layout, entries=[
            {"binding": i, "resource": {"buffer": buffer}} for i, buffer in buffers.items()])
