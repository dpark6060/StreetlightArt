"""The ways to draw buildings in water: every pixel for itself, or a faster one.

To add one, subclass ``Mirror``, name the shader file that reads its texture, and give
it a ``MirrorKind`` in ``MIRRORS`` and in water_frame's qualities.
"""

import math
from abc import ABC, abstractmethod

import wgpu

from .water_frame import MirrorKind
from .water_passes import LOADED, SAMPLED, SAMPLER, WaterPasses, load_shader

# Copies of the picture, each half as large as the one before.
_LEVELS: int = 6

# Of the texture city_shore_rows.wgsl writes, and the columns one workgroup covers.
_ROW_FORMAT: str = wgpu.TextureFormat.r32sint
_ROW_WORKGROUP: int = 16


class Mirror(ABC):
    """Draws buildings in the water into a texture for the composite.

    Attributes:
        shader_file: Defines ``read_mirror`` for shaders/city_water.wgsl, which knows
            how this mirror's texture is laid out.
        view: The texture, after ``set_size``.
    """

    shader_file: str

    def __init__(self, passes: WaterPasses, scene_layout: wgpu.GPUBindGroupLayout) -> None:
        """Compile the passes.

        Args:
            passes: Builds and runs them.
            scene_layout: Layout of the composite's bind group 0.
        """
        self._passes = passes
        self._scene_layout = scene_layout
        self.view: wgpu.GPUTextureView | None = None

    @abstractmethod
    def set_size(self, size: tuple[int, int], small: tuple[int, int]) -> None:
        """Create the textures.

        Args:
            size: (width, height) of the picture in pixels.
            small: (width, height) of the ripples' texture in texels.
        """

    @abstractmethod
    def draw(
        self, encoder: wgpu.GPUCommandEncoder, scene_group: wgpu.GPUBindGroup,
        ripples: wgpu.GPUTextureView,
    ) -> None:
        """Draw the buildings.

        Args:
            encoder: The frame's encoder, after the passes that make the scene.
            scene_group: The composite's bind group 0.
            ripples: The ripples of each texel (shaders/city_ripples.wgsl).
        """


class FullMirror(Mirror):
    """Every pixel sends rays of its own (shaders/city_mirror.wgsl)."""

    shader_file = "city_water_full.wgsl"

    def __init__(self, passes: WaterPasses, scene_layout: wgpu.GPUBindGroupLayout) -> None:
        super().__init__(passes, scene_layout)
        self._layout = passes.create_layout()
        self._pipeline = passes.create_pipeline(
            (scene_layout, self._layout),
            ("pool_falloff.wgsl", "city_waves.wgsl", "city_mirror.wgsl"),
            ("vs_mirror", "fs_mirror"))

    def set_size(self, size: tuple[int, int], small: tuple[int, int]) -> None:
        self.view = self._passes.create_target(size).create_view()

    def draw(
        self, encoder: wgpu.GPUCommandEncoder, scene_group: wgpu.GPUBindGroup,
        ripples: wgpu.GPUTextureView,
    ) -> None:
        self._passes.fill(
            encoder, self.view, self._pipeline, scene_group,
            self._passes.create_group(self._layout))


class FastMirror(Mirror):
    """A few rays for each texel of a smaller texture (shaders/city_mirror_fast.wgsl).

    Each ray stands for many, so it reads smaller copies of the picture, averaged over
    what those many would have met.
    """

    shader_file = "city_water_fast.wgsl"

    def __init__(self, passes: WaterPasses, scene_layout: wgpu.GPUBindGroupLayout) -> None:
        super().__init__(passes, scene_layout)
        self._copy_layout = passes.create_layout(LOADED)
        self._ray_layout = passes.create_layout(LOADED, SAMPLED, SAMPLER)
        self._seen = self._create_pipeline(self._copy_layout, "fs_seen")
        self._halve = self._create_pipeline(self._copy_layout, "fs_halve")
        self._rays = self._create_pipeline(self._ray_layout, "fs_mirror_fast")
        self._sampler = passes.device.create_sampler(
            mag_filter="linear", min_filter="linear", mipmap_filter="linear", max_anisotropy=16)
        self._copies: wgpu.GPUTextureView | None = None
        self._levels: list[wgpu.GPUTextureView] = []

    def set_size(self, size: tuple[int, int], small: tuple[int, int]) -> None:
        half = (math.ceil(size[0] / 2), math.ceil(size[1] / 2))
        count = min(_LEVELS, max(half).bit_length())
        copies = self._passes.create_target(half, count)
        self._copies = copies.create_view()
        self._levels = [
            copies.create_view(base_mip_level=level, mip_level_count=1) for level in range(count)]
        self.view = self._passes.create_target(small).create_view()

    def draw(
        self, encoder: wgpu.GPUCommandEncoder, scene_group: wgpu.GPUBindGroup,
        ripples: wgpu.GPUTextureView,
    ) -> None:
        passes = self._passes
        # The first copy reads the scene itself, and leaves its other texture alone.
        passes.fill(encoder, self._levels[0], self._seen, scene_group,
                    passes.create_group(self._copy_layout, ripples))
        for larger, smaller in zip(self._levels, self._levels[1:]):
            passes.fill(encoder, smaller, self._halve, scene_group,
                        passes.create_group(self._copy_layout, larger))
        passes.fill(encoder, self.view, self._rays, scene_group, passes.create_group(
            self._ray_layout, ripples, self._copies, self._sampler))

    def _create_pipeline(
        self, layout: wgpu.GPUBindGroupLayout, fragment: str
    ) -> wgpu.GPURenderPipeline:
        """The pipeline of one of the passes in city_mirror_fast.wgsl."""
        return self._passes.create_pipeline(
            (self._scene_layout, layout),
            ("pool_falloff.wgsl", "city_waves.wgsl", "city_mirror.wgsl", "city_mirror_fast.wgsl"),
            ("vs_mirror", fragment))


class FlippedMirror(Mirror):
    """The picture flipped about the shoreline (shaders/city_mirror_flipped.wgsl).

    Rays start at the shore instead of searching their whole way. A compute pass finds
    the shore above every texel first (shaders/city_shore_rows.wgsl).
    """

    shader_file = "city_water_full.wgsl"

    def __init__(self, passes: WaterPasses, scene_layout: wgpu.GPUBindGroupLayout) -> None:
        super().__init__(passes, scene_layout)
        device = passes.device
        self._row_layout = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE, **LOADED},
            {"binding": 1, "visibility": wgpu.ShaderStage.COMPUTE, "storage_texture": {
                "access": wgpu.StorageTextureAccess.write_only, "format": _ROW_FORMAT}},
        ])
        self._find_rows = device.create_compute_pipeline(
            layout=device.create_pipeline_layout(bind_group_layouts=[self._row_layout]),
            compute={"module": load_shader(device, "city_shore_rows.wgsl"),
                     "entry_point": "find_shore_rows"})
        self._layout = passes.create_layout(
            {"texture": {"sample_type": wgpu.TextureSampleType.sint}})
        self._pipeline = passes.create_pipeline(
            (scene_layout, self._layout),
            ("pool_falloff.wgsl", "city_waves.wgsl", "city_mirror.wgsl",
             "city_mirror_flipped.wgsl"),
            ("vs_mirror", "fs_mirror_flipped"))
        self._rows: wgpu.GPUTextureView | None = None
        self._columns: int = 0

    def set_size(self, size: tuple[int, int], small: tuple[int, int]) -> None:
        self.view = self._passes.create_target(size).create_view()
        self._columns = small[0]
        self._rows = self._passes.device.create_texture(
            size=(*small, 1), format=_ROW_FORMAT,
            usage=wgpu.TextureUsage.STORAGE_BINDING | wgpu.TextureUsage.TEXTURE_BINDING,
        ).create_view()

    def draw(
        self, encoder: wgpu.GPUCommandEncoder, scene_group: wgpu.GPUBindGroup,
        ripples: wgpu.GPUTextureView,
    ) -> None:
        compute_pass = encoder.begin_compute_pass()
        compute_pass.set_pipeline(self._find_rows)
        compute_pass.set_bind_group(0, self._passes.device.create_bind_group(
            layout=self._row_layout, entries=[
                {"binding": 0, "resource": ripples}, {"binding": 1, "resource": self._rows}]))
        compute_pass.dispatch_workgroups(math.ceil(self._columns / _ROW_WORKGROUP))
        compute_pass.end()
        self._passes.fill(
            encoder, self.view, self._pipeline, scene_group,
            self._passes.create_group(self._layout, self._rows))


# The class that draws each kind.
MIRRORS: dict[MirrorKind, type[Mirror]] = {
    MirrorKind.FULL: FullMirror,
    MirrorKind.FAST: FastMirror,
    MirrorKind.FLIPPED: FlippedMirror,
}
