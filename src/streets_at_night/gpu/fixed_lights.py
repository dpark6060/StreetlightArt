"""The compute pass that sees every light that stands still from a moving camera.

``light_table.evaluate`` does the same in numpy, for stills and exports; for a city it
takes longer than drawing the frame does.
"""

import math
import typing as t
from dataclasses import dataclass

import numpy as np
import wgpu

from ..camera.camera import Camera
from ..config.schema import SceneConfig
from ..rendering.light_pass import MIN_GLOW_RADIUS_PX
from ..rendering.render_utils import compute_focal_length
from .car_buffers import build_glow_match, get_frustum_planes, get_longest_shimmer
from .city_frame import get_reversed_view_projection
from .gpu_scene import SPRITE_FLOATS
from .indirect_lights import STREAK_DRAW_OFFSET, IndirectLights
from .light_table import CITY_POOL_FLOATS
from .uniform_block import UniformBlock
from .water_passes import load_shader

# ``LightFrame`` in shaders/city_fixed_lights.wgsl, which says what each member holds.
LIGHT_BLOCK = UniformBlock({
    "view_proj": 4, "planes": 5, "camera": 1, "view": 1, "air": 1, "sizes": 1})

_WORKGROUP_SIZE: int = 64
_ENTRY_POINTS: t.Tuple[str, str] = ("see_lamps", "see_pools")


@dataclass(frozen=True)
class LightFrameInputs:
    """What changes from frame to frame.

    Attributes:
        frame: Packed LIGHT_BLOCK.
        glow_match: car_buffers.build_glow_match.
    """

    frame: bytes
    glow_match: np.ndarray


def build_light_frame(
    config: SceneConfig, camera: Camera, size: t.Tuple[int, int],
    reference_width: t.Optional[int], haze_per_m: float,
) -> LightFrameInputs:
    """One frame's inputs.

    Args:
        config: Working config.
        camera: Render camera.
        size: (width, height) of the output in pixels.
        reference_width: As light_table.evaluate.
        haze_per_m: As light_table.evaluate.
    """
    width, height = size
    atmos = config.atmosphere
    sized_for = width if reference_width is None else reference_width
    view_proj = get_reversed_view_projection(camera)
    frame = LIGHT_BLOCK.pack({
        "view_proj": view_proj.T,        # WGSL matrices are column-major
        "planes": get_frustum_planes(view_proj),
        "camera": (*camera.position, compute_focal_length(camera, sized_for)),
        "view": (width, height, width / sized_for, get_longest_shimmer(config, width)),
        "air": (atmos.falloff_distance,
                1.0 / atmos.scatter_distance if atmos.glow_expansion_enabled else 0.0,
                atmos.min_brightness_threshold, atmos.glow_max_alpha / 255.0),
        "sizes": (haze_per_m, MIN_GLOW_RADIUS_PX, atmos.glow_cutoff_mult,
                  reference_width is not None),
    })
    return LightFrameInputs(frame, build_glow_match(atmos, width, reference_width))


class FixedLights(IndirectLights):
    """Owns the lights' buffers and the pass over them."""

    def __init__(self, device: wgpu.GPUDevice) -> None:
        """Compile the pass.

        Args:
            device: GPU device.
        """
        super().__init__(device)
        kinds = wgpu.BufferBindingType
        self._layout = device.create_bind_group_layout(entries=[
            {"binding": i, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": kind}}
            for i, kind in enumerate(
                [kinds.uniform] + 3 * [kinds.read_only_storage] + 4 * [kinds.storage])])
        layout = device.create_pipeline_layout(bind_group_layouts=[self._layout])
        module = load_shader(device, "city_light_records.wgsl", "city_fixed_lights.wgsl")
        self._pipelines = [
            device.create_compute_pipeline(
                layout=layout, compute={"module": module, "entry_point": name})
            for name in _ENTRY_POINTS]
        self._frame = device.create_buffer(
            size=LIGHT_BLOCK.size, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self._counts: t.Tuple[int, int] = (0, 0)  # lamps, pools
        self._static: t.List[wgpu.GPUBuffer] = []
        self._streaks: t.Optional[wgpu.GPUBuffer] = None

    def set_lights(self, pools: np.ndarray, lamps: np.ndarray) -> None:
        """Upload a scene's lights.

        Args:
            pools: (K, CITY_POOL_FLOATS) float32 from light_table.build_fixed_lights.
            lamps: (N, SPRITE_FLOATS) float32 from the same.
        """
        self._counts = len(lamps), len(pools)
        self._count = max(self._counts)
        # Bindings can't be empty; a zero record gives no light.
        self._static = [
            self._device.create_buffer_with_data(
                data=data if len(data) else np.zeros((1, data.shape[1]), dtype=np.float32),
                usage=wgpu.BufferUsage.STORAGE)
            for data in (lamps, pools)]
        self._sprites = self._create_output(SPRITE_FLOATS, len(lamps))
        self._streaks = self._create_output(SPRITE_FLOATS, int((lamps[:, 10] > 0.0).sum()))
        self._pools = self._create_output(CITY_POOL_FLOATS, len(pools))

    def see(
        self, encoder: wgpu.GPUCommandEncoder, inputs: LightFrameInputs, sprite_vertices: int,
        pool_indices: int,
    ) -> None:
        """Work out how the lights look this frame.

        Args:
            encoder: The frame's encoder, before the passes that draw the lights.
            inputs: This frame's inputs.
            sprite_vertices: Vertices per sprite instance.
            pool_indices: Indices per pool instance.
        """
        if self._count == 0:
            return
        self._device.queue.write_buffer(self._frame, 0, inputs.frame)
        self._reset_draws(sprite_vertices, pool_indices)
        glow_match = self._device.create_buffer_with_data(
            data=inputs.glow_match, usage=wgpu.BufferUsage.STORAGE)
        group = self._device.create_bind_group(layout=self._layout, entries=[
            {"binding": i, "resource": {"buffer": buffer}} for i, buffer in enumerate((
                self._frame, glow_match, *self._static, self._sprites, self._streaks,
                self._pools, self._draws))])
        compute = encoder.begin_compute_pass()
        compute.set_bind_group(0, group)
        for pipeline, count in zip(self._pipelines, self._counts):
            compute.set_pipeline(pipeline)
            compute.dispatch_workgroups(math.ceil(count / _WORKGROUP_SIZE))
        compute.end()

    def draw_streaks(self, render_pass: wgpu.GPURenderPassEncoder) -> None:
        """Draw the lamps that show in water with the pass's current (streak) pipeline."""
        if self._count:
            render_pass.set_vertex_buffer(0, self._streaks)
            render_pass.draw_indirect(self._draws, STREAK_DRAW_OFFSET)

    def read_streaks(self) -> np.ndarray:
        """The last frame's lamps in water, read back from the GPU (for tests)."""
        return self._read(self._streaks, SPRITE_FLOATS, 10)
