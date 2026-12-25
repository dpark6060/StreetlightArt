"""How Studio draws less: a picture kept while nothing changes, and a lighter one while
something moves."""

import time
import typing as t
from dataclasses import dataclass

import numpy as np
import wgpu

from .water_frame import MirrorKind
from .water_passes import load_shader

# Side of the smaller picture over the window's.
SMALLER_SCALE: float = 0.75

# Something counts as moving until this long after its last change.
_SETTLE_S: float = 0.25


@dataclass
class MovingQuality:
    """What Studio leaves out while something moves; session only.

    Attributes:
        is_on: Leave anything out at all.
        is_smaller: Draw at SMALLER_SCALE and enlarge, with Low view quality.
        smaller_sharpness: How much to sharpen the enlarged picture.
        lights_on_gpu: As CityView.draw.
        mirror: How buildings are drawn in water.
        flipped_brightness: Brightness of the flipped mirror's buildings. Below 1 because
            it is brighter than the full one at the shore.
    """

    is_on: bool = False
    is_smaller: bool = True
    smaller_sharpness: float = 1.0
    lights_on_gpu: bool = True
    mirror: MirrorKind = MirrorKind.FAST
    flipped_brightness: float = 0.7

    @property
    def mirror_brightness(self) -> float:
        """As CityView.draw."""
        return self.flipped_brightness if self.mirror is MirrorKind.FLIPPED else 1.0

    @property
    def sharpness(self) -> float:
        """As LivePicture.get_view."""
        return self.smaller_sharpness if self.is_smaller else 0.0

    def get_size(self, size: tuple[int, int]) -> tuple[int, int]:
        """(width, height) to draw at for a window's, in pixels."""
        if not self.is_smaller:
            return size
        return round(size[0] * SMALLER_SCALE), round(size[1] * SMALLER_SCALE)


FULL_QUALITY = MovingQuality(is_smaller=False, lights_on_gpu=False, mirror=MirrorKind.FULL)


class ChangeWatch:
    """Tells from what a picture shows whether it is moving."""

    def __init__(self) -> None:
        self._shown: t.Any = None
        self._changed_at: float = 0.0

    def is_moving(self, shown: t.Any) -> bool:
        """Has what the picture shows changed just now, or a moment ago?

        Args:
            shown: Everything the picture depends on, comparable by ==.
        """
        now = time.perf_counter()
        if shown != self._shown:
            self._shown, self._changed_at = shown, now
        return now - self._changed_at < _SETTLE_S


class LivePicture:
    """The last picture drawn, to show again or enlarged."""

    def __init__(self, device: wgpu.GPUDevice, output_format: str) -> None:
        """Compile the pass that shows it.

        Args:
            device: GPU device.
            output_format: Format of the window, and of the picture.
        """
        self._device = device
        self._format = output_format
        module = load_shader(device, "city_shown.wgsl")
        self._pipeline = device.create_render_pipeline(
            layout="auto",
            vertex={"module": module, "entry_point": "vs_shown"},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
            fragment={"module": module, "entry_point": "fs_shown",
                      "targets": [{"format": output_format}]})
        self._sampler = device.create_sampler(mag_filter="linear", min_filter="linear")
        self._sharpness = device.create_buffer(
            size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self._size: tuple[int, int] | None = None
        self._view: wgpu.GPUTextureView | None = None
        self._group: wgpu.GPUBindGroup | None = None
        self._drawn: t.Any = None

    def needs(self, drawn: t.Any) -> bool:
        """Is this another picture than the last one? Remembers it.

        Args:
            drawn: Everything the picture depends on, comparable by ==.
        """
        is_new = drawn != self._drawn
        self._drawn = drawn
        return is_new

    def get_view(self, size: tuple[int, int], sharpness: float) -> wgpu.GPUTextureView:
        """What to draw a new picture into.

        Args:
            size: Its (width, height) in pixels.
            sharpness: How much to sharpen it when it is shown; 0 leaves it as it is.
        """
        self._device.queue.write_buffer(
            self._sharpness, 0, np.array([sharpness, 0.0, 0.0, 0.0], dtype=np.float32))
        if size != self._size:
            self._view = self._device.create_texture(
                size=(*size, 1), format=self._format,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
            ).create_view()
            self._group = self._device.create_bind_group(
                layout=self._pipeline.get_bind_group_layout(0), entries=[
                    {"binding": 0, "resource": self._view},
                    {"binding": 1, "resource": self._sampler},
                    {"binding": 2, "resource": {"buffer": self._sharpness}}])
            self._size = size
        return self._view

    def show(self, target: wgpu.GPUTextureView) -> None:
        """Copy the picture over a whole target, enlarged to fill it and sharpened."""
        encoder = self._device.create_command_encoder()
        render_pass = encoder.begin_render_pass(color_attachments=[{
            "view": target, "clear_value": (0, 0, 0, 1), "load_op": "clear", "store_op": "store"}])
        render_pass.set_pipeline(self._pipeline)
        render_pass.set_bind_group(0, self._group)
        render_pass.draw(3)
        render_pass.end()
        self._device.queue.submit([encoder.finish()])
