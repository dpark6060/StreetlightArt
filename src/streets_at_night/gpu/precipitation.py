"""What falls from the sky: rain and snow as particles in a box around the camera.

``Precipitation`` holds everything falling things share. A kind (``Rain``,
``Snow``) says how many there are, how big their box is, how they are shaped, and
which entry points of shaders/city_fall.wgsl draw them. To add one, subclass it and
list it in ``PRECIPITATION``.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import wgpu

from ..camera.camera import Camera
from ..config.weather_schema import PrecipitationConfig, RainConfig, SnowConfig, WeatherConfig
from ..rendering.color_space import hex_to_linear
from ..scene.weather_motion import WeatherLoop, WeatherMotion, get_fall_way
from .uniform_block import UniformBlock

# ``Fall`` in shaders/city_fall.wgsl, which says what each member holds.
FALL_BLOCK = UniformBlock({
    "center": 1, "place": 1, "moved": 1, "velocity": 1, "shape": 1, "unlit": 1, "lit": 1,
    "restart": 1, "progress": 1,
})

# Particles' speeds are whole steps of 1 / this of the average, so after moving
# this many boxes all of them are back where they were (SPEED_STEPS in the shader).
WRAP_STEPS: int = 64

# The box reaches this share of its side ahead of the camera, which sees nothing behind it.
_AHEAD: float = 0.4

# Flutter repeats after this long; float32 would lose the motion after hours.
_FLUTTER_WRAP_S: float = 3600.0

# In a looping video a particle fades out and in over this long each, or over this
# share of a loop too short for that.
_RESTART_FADE_S: float = 0.4
_MAX_RESTART_SHARE: float = 0.1

_VERTICES: int = 6


@dataclass(frozen=True)
class FallDraw:
    """One kind of precipitation in one frame.

    Attributes:
        name: The kind's name, which picks its pipeline.
        uniforms: The packed FALL_BLOCK.
        count: Particles to draw.
    """

    name: str
    uniforms: bytes
    count: int


class Precipitation(ABC):
    """One kind of falling thing.

    Attributes:
        name: Its key under ``[weather]``, and the end of its shader entry points
            (``vs_<name>``, ``fs_<name>``).
        box_m: Side of the box its particles are drawn in.
        max_count: Particles in the box at full amount.
        speed_spread: How far a particle's speed strays from the average, as a share.
        solidity: How much a particle covers, with the light it needs to be seen.
        light_gain: How much more of the city's light it shows than its color says.
        unlit_light: Light of a particle no lamp reaches, for its color at brightness 1.
    """

    name: str
    box_m: float
    max_count: int
    speed_spread: float
    solidity: float
    light_gain: float
    unlit_light: float

    @abstractmethod
    def get_config(self, weather: WeatherConfig) -> PrecipitationConfig:
        """Its settings."""

    @abstractmethod
    def get_way(self, motion: WeatherMotion | WeatherLoop) -> np.ndarray:
        """(3,) how far an average particle has gone, or goes in one loop of a video (m)."""

    def get_shutter_s(self, config: PrecipitationConfig) -> float:
        """How long a particle smears along its way; 0 for one sharp dot."""
        return 0.0

    def get_flutter_m(self, config: PrecipitationConfig) -> float:
        """How far a particle swings from side to side."""
        return 0.0

    def build_draw(
        self, weather: WeatherConfig, motion: WeatherMotion, camera: Camera, ceiling_m: float
    ) -> FallDraw | None:
        """Pack a frame of it.

        Args:
            weather: Weather settings.
            motion: How far everything has moved.
            camera: Render camera.
            ceiling_m: Height it falls from; above that the air is empty.

        Returns:
            What to draw, or None while it is off.
        """
        config = self.get_config(weather)
        count = round(config.amount * self.max_count)
        if not config.enabled or count == 0:
            return None
        forward = camera.target - camera.position
        center = camera.position + forward / np.linalg.norm(forward) * _AHEAD * self.box_m
        # Wrapped here in float64: float32 would lose the motion after a while.
        place = center / self.box_m % 1.0
        moved = self.get_way(motion) % (WRAP_STEPS * self.box_m)
        velocity = get_fall_way(
            config, camera.get_right(), 1.0, 1.0 + weather.wind.gusts * motion.gust)
        color = np.array(hex_to_linear(config.color)) * config.brightness
        flutter_s = motion.seconds % _FLUTTER_WRAP_S
        restart = progress = (0.0,) * 4
        if motion.loop is not None:
            loop = motion.loop
            # The loop's start is wrapped, not this moment: a wrap within the loop would show.
            elapsed_s = loop.share * loop.seconds
            flutter_s = (motion.seconds - elapsed_s) % _FLUTTER_WRAP_S + elapsed_s
            restart = (*self.get_way(loop), loop.seconds)
            fade_share = min(_RESTART_FADE_S / loop.seconds, _MAX_RESTART_SHARE)
            progress = (loop.share, fade_share, 0.0, 0.0)
        return FallDraw(self.name, FALL_BLOCK.pack({
            "center": (*center, self.box_m),
            "place": (*place, 0.0),
            "moved": (*moved, 0.0),
            "velocity": (*velocity, self.get_shutter_s(config)),
            "shape": (config.size_mm / 1000.0, self.get_flutter_m(config),
                      flutter_s, self.speed_spread),
            "unlit": (*color * self.unlit_light, ceiling_m),
            "lit": (*color * config.light_catch * self.light_gain, self.solidity),
            "restart": restart,
            "progress": progress,
        }), count)


class Rain(Precipitation):
    """Streaks as long as a drop goes while the shutter is open."""

    name = "rain"
    box_m = 24.0
    max_count = 60_000
    speed_spread = 0.25
    solidity = 1.0
    light_gain = 9.0
    unlit_light = 0.08

    def get_config(self, weather: WeatherConfig) -> RainConfig:
        """The rain's settings."""
        return weather.rain

    def get_way(self, motion: WeatherMotion | WeatherLoop) -> np.ndarray:
        """(3,) how far an average drop goes (m)."""
        return motion.rain

    def get_shutter_s(self, config: RainConfig) -> float:
        """How long each drop smears."""
        return config.streak_ms / 1000.0


class Snow(Precipitation):
    """Soft flakes that swing as they come down."""

    name = "snow"
    box_m = 30.0
    max_count = 50_000
    speed_spread = 0.4
    solidity = 1.0
    light_gain = 5.0
    unlit_light = 0.12

    def get_config(self, weather: WeatherConfig) -> SnowConfig:
        """The snow's settings."""
        return weather.snow

    def get_way(self, motion: WeatherMotion | WeatherLoop) -> np.ndarray:
        """(3,) how far an average flake goes (m)."""
        return motion.snow

    def get_flutter_m(self, config: SnowConfig) -> float:
        """How far flakes swing."""
        return config.flutter_m


PRECIPITATION: tuple[Precipitation, ...] = (Rain(), Snow())


class PrecipitationRenderer:
    """Draws every kind of precipitation over each other, in front of the scene."""

    def __init__(self, device: wgpu.GPUDevice, module: wgpu.GPUShaderModule,
                 frame_layout: wgpu.GPUBindGroupLayout, target_format: str) -> None:
        """Create a pipeline per kind.

        Args:
            device: GPU device.
            module: Compiled city_common.wgsl and city_fall.wgsl.
            frame_layout: Layout of bind group 0: the frame's uniforms and the scene's depth.
            target_format: Format of the texture they are drawn into.
        """
        self._device = device
        stages = wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT
        color = {"sample_type": wgpu.TextureSampleType.unfilterable_float}
        self._layout = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": stages, "buffer": {"type": wgpu.BufferBindingType.uniform}},
            *[{"binding": i, "visibility": stages, "texture": color} for i in (1, 2, 3, 4)],
        ])
        layout = device.create_pipeline_layout(bind_group_layouts=[frame_layout, self._layout])
        over = {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"}
        self._pipelines = {
            kind.name: device.create_render_pipeline(
                layout=layout,
                vertex={"module": module, "entry_point": f"vs_{kind.name}", "buffers": []},
                primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
                fragment={"module": module, "entry_point": f"fs_{kind.name}", "targets": [
                    {"format": target_format, "blend": {"color": over, "alpha": over}}]},
            )
            for kind in PRECIPITATION
        }

    def draw(
        self, render_pass: wgpu.GPURenderPassEncoder, frame_group: wgpu.GPUBindGroup,
        draws: tuple[FallDraw, ...], scene_views: tuple[wgpu.GPUTextureView, ...],
    ) -> None:
        """Draw a frame's particles.

        Args:
            render_pass: Pass over the texture they go into.
            frame_group: Bind group 0.
            draws: What falls.
            scene_views: The scene's pools, lights, windows and clouds.
        """
        for draw in draws:
            uniforms = self._device.create_buffer_with_data(
                data=draw.uniforms, usage=wgpu.BufferUsage.UNIFORM)
            entries = [{"binding": 0, "resource": {"buffer": uniforms}}]
            entries += [
                {"binding": i, "resource": view} for i, view in enumerate(scene_views, start=1)]
            render_pass.set_pipeline(self._pipelines[draw.name])
            render_pass.set_bind_group(0, frame_group)
            render_pass.set_bind_group(
                1, self._device.create_bind_group(layout=self._layout, entries=entries))
            render_pass.draw(_VERTICES, draw.count)
