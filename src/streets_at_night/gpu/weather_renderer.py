"""The weather passes: what each draws into, and what the composite reads.

The clouds and the particles each go into a texture of their own, as light and how
much it covers. shaders/city_weather.wgsl lays both over the finished picture.
"""

from pathlib import Path

import wgpu

from .bolts import BoltDraw, BoltRenderer
from .clouds import CloudDraw, CloudRenderer, get_layer_layout
from .precipitation import FallDraw, PrecipitationRenderer
from .weather_frame import WEATHER_BLOCK

_SHADER_DIR: Path = Path(__file__).parent / "shaders"
_TARGET_FORMAT: str = wgpu.TextureFormat.rgba16float

# First binding of the cloud layer in the composite's group.
_LAYER_BINDING: int = 3


class WeatherRenderer:
    """Owns the weather's passes, its two textures and its bind group in the composite.

    Attributes:
        composite_layout: Layout of that bind group.
        composite_files: The shader files that read it.
    """

    composite_files: tuple[str, ...] = ("city_cloud_layer.wgsl", "city_weather.wgsl")

    def __init__(
        self, device: wgpu.GPUDevice, depth_layout: wgpu.GPUBindGroupLayout, lamp_target: dict
    ) -> None:
        """Compile the passes.

        Args:
            device: GPU device.
            depth_layout: Layout of the bind group every pass gets first: the frame's
                uniforms and the scene's depth.
            lamp_target: Format and blending of the texture that adds up lamps.
        """
        self._device = device
        self._uniforms = device.create_buffer(
            size=WEATHER_BLOCK.size, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        fragment = wgpu.ShaderStage.FRAGMENT
        texture = {"sample_type": wgpu.TextureSampleType.unfilterable_float}
        self.composite_layout = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": fragment, "buffer": {"type": wgpu.BufferBindingType.uniform}},
            *[{"binding": i, "visibility": fragment, "texture": texture} for i in (1, 2)],
            *get_layer_layout(_LAYER_BINDING),
        ])
        self._clouds = CloudRenderer(
            device, self._compile("city_cloud_layer.wgsl", "city_clouds.wgsl"), depth_layout,
            _TARGET_FORMAT)
        self._falls = PrecipitationRenderer(
            device, self._compile("city_fall.wgsl"), depth_layout, _TARGET_FORMAT)
        self._bolts = BoltRenderer(device, self._compile("city_bolts.wgsl"), depth_layout, lamp_target)
        self._size: tuple[int, int] = (0, 0)
        self._cloud_view: wgpu.GPUTextureView | None = None
        self._fall_view: wgpu.GPUTextureView | None = None

    def begin_frame(self, uniforms: bytes, size: tuple[int, int]) -> None:
        """Get ready to draw a frame.

        Args:
            uniforms: The packed WEATHER_BLOCK.
            size: (width, height) in pixels.
        """
        self._device.queue.write_buffer(self._uniforms, 0, uniforms)
        if size != self._size:
            self._cloud_view, self._fall_view = self._create_target(size), self._create_target(size)
            self._size = size

    def draw_clouds(
        self, encoder: wgpu.GPUCommandEncoder, frame_group: wgpu.GPUBindGroup, clouds: CloudDraw | None
    ) -> wgpu.GPUTextureView:
        """Draw the clouds, or a clear sky without any.

        Returns:
            The texture they are in.
        """
        self._clouds.update(clouds)
        render_pass = self._begin_pass(encoder, self._cloud_view)
        if clouds is not None:
            self._clouds.draw(render_pass, frame_group)
        render_pass.end()
        return self._cloud_view

    def draw_bolt(
        self, render_pass: wgpu.GPURenderPassEncoder, frame_group: wgpu.GPUBindGroup, bolt: BoltDraw
    ) -> None:
        """Add a bolt to the pass that adds up lamps."""
        self._bolts.draw(render_pass, frame_group, bolt)

    def draw_falls(
        self, encoder: wgpu.GPUCommandEncoder, frame_group: wgpu.GPUBindGroup,
        falls: tuple[FallDraw, ...], scene_views: tuple[wgpu.GPUTextureView, ...],
    ) -> None:
        """Draw the rain and snow.

        Args:
            encoder: The frame's encoder, after the passes that make scene_views.
            frame_group: The frame's uniforms and the scene's depth.
            falls: What falls.
            scene_views: The scene's pools, lights and windows.
        """
        render_pass = self._begin_pass(encoder, self._fall_view)
        self._falls.draw(render_pass, frame_group, falls, (*scene_views, self._cloud_view))
        render_pass.end()

    def create_composite_group(self) -> wgpu.GPUBindGroup:
        """The composite's weather: uniforms, clouds, rain and snow, and the cloud layer."""
        return self._device.create_bind_group(layout=self.composite_layout, entries=[
            {"binding": 0, "resource": {"buffer": self._uniforms}},
            {"binding": 1, "resource": self._cloud_view},
            {"binding": 2, "resource": self._fall_view},
            *self._clouds.get_layer_entries(_LAYER_BINDING),
        ])

    def _compile(self, *names: str) -> wgpu.GPUShaderModule:
        """One pass's shader, with what every city shader shares."""
        return self._device.create_shader_module(code="\n".join(
            (_SHADER_DIR / file).read_text() for file in ("city_common.wgsl", *names)))

    def _create_target(self, size: tuple[int, int]) -> wgpu.GPUTextureView:
        """A texture the size of the frame, for light and how much it covers."""
        return self._device.create_texture(
            size=(*size, 1), format=_TARGET_FORMAT,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        ).create_view()

    @staticmethod
    def _begin_pass(
        encoder: wgpu.GPUCommandEncoder, view: wgpu.GPUTextureView
    ) -> wgpu.GPURenderPassEncoder:
        """Start drawing into a cleared texture."""
        return encoder.begin_render_pass(color_attachments=[{
            "view": view, "clear_value": (0, 0, 0, 0), "load_op": "clear", "store_op": "store"}])
