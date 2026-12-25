"""The cloud layer: its noise, its uniforms, and the pass that draws it."""

import functools
import statistics
from dataclasses import dataclass

import numpy as np
import wgpu

from ..config.weather_schema import CloudConfig
from ..rendering.color_space import hex_to_linear
from ..rendering.phase_screen import kolmogorov_screen_fft
from ..scene.storm import FlashLight
from ..scene.weather_motion import WeatherMotion
from .sky_glow import GLOW_CELLS, SkyGlow
from .uniform_block import UniformBlock

# ``Clouds`` in shaders/city_cloud_layer.wgsl, which says what each member holds.
CLOUD_BLOCK = UniformBlock({
    "slab": 1, "shape": 1, "first_tile": 1, "second_tile": 1, "tint": 1, "moonlight": 1,
    "glow_box": 1, "far_glow": 1, "flash": 1, "flash_light": 1,
})

# Side of the noise tile, in texels, and how many clouds lie side by side on it.
_TILE: int = 512
_CLOUDS_PER_TILE: float = 8.0
_NOISE_SEED: int = 7

# The second tile is this much smaller, and drifts this much faster, which changes
# the clouds' shapes as they go.
_DETAIL_SCALE: float = 0.31
_DETAIL_DRIFT: float = 1.35
_TURN: np.ndarray = np.array([[0.8660254, -0.5], [0.5, 0.8660254]])  # TURN in the shader

# Steps through the clouds: live, and for pictures that take their time.
_STEPS: int = 10
_STEPS_HIGH: int = 40

# Sight ends after this far in clouds of density 0 and 1 (m).
_SIGHT_M: tuple[float, float] = (6000.0, 150.0)
_SIGHT_DEPTH: float = 3.9  # optical depth at which nothing is seen

_MOONLIGHT: float = 0.02
# Light from beyond the map's edge.
_FAR_GLOW: tuple[float, float, float] = (0.006, 0.0045, 0.0035)

_FLASH_REACH_M: float = 1100.0
_FLASH_LIGHT: float = 2.2


@dataclass(frozen=True)
class CloudDraw:
    """The clouds in one frame.

    Attributes:
        uniforms: The packed CLOUD_BLOCK.
        glow: (GLOW_CELLS, GLOW_CELLS, 4) float16 light on their underside.
    """

    uniforms: bytes
    glow: np.ndarray


def get_base_z(config: CloudConfig, ground_z: float) -> float:
    """Height of the clouds' underside above sea level (m)."""
    return ground_z + config.base_m


def get_flash_z(config: CloudConfig, ground_z: float) -> float:
    """Height at which lightning flashes: low in the clouds, where both sides see it (m)."""
    return get_base_z(config, ground_z) + 0.35 * config.thickness_m


def build_cloud_draw(  # noqa: PLR0913 - one frame's inputs, one caller
    config: CloudConfig, motion: WeatherMotion, flash: FlashLight | None, flash_light: np.ndarray,
    ground_z: float, sky_glow: SkyGlow, high_quality: bool,
) -> CloudDraw:
    """Pack a frame of clouds.

    Args:
        config: Cloud settings.
        motion: How far they have drifted.
        flash: The lightning in them, if any.
        flash_light: (3,) its linear light in clouds.
        ground_z: Height of the city's ground above sea level (m).
        sky_glow: The city's light.
        high_quality: Take more steps, for pictures.

    Returns:
        What to draw.
    """
    tile_m = config.feature_km * 1000.0 * _CLOUDS_PER_TILE
    detail_m = tile_m * _DETAIL_SCALE
    # Clouds fill the wanted share of the sky where the noise is above this level.
    coverage = min(max(config.coverage, 1e-4), 1.0 - 1e-4)
    level = -statistics.NormalDist().inv_cdf(coverage)
    sight = _SIGHT_M[0] * (_SIGHT_M[1] / _SIGHT_M[0]) ** config.density
    place = (0.0, 0.0) if flash is None else flash.flash.place
    tint = np.array(hex_to_linear(config.color)) * (1.0 - config.darkness)
    uniforms = CLOUD_BLOCK.pack({
        "slab": (get_base_z(config, ground_z), config.thickness_m, _SIGHT_DEPTH / sight,
                 config.fade_km * 1000.0),
        "shape": (level, 0.08 + 0.9 * config.softness, config.detail,
                  _STEPS_HIGH if high_quality else _STEPS),
        # Wrapped here in float64: float32 would lose the motion after hours.
        "first_tile": (*(motion.clouds / tile_m % 1.0), 1.0 / tile_m, 0.0),
        "second_tile": (*(_TURN @ motion.clouds * _DETAIL_DRIFT / detail_m % 1.0), 1.0 / detail_m, 0.0),
        "tint": (*tint, 0.0),
        "moonlight": (*np.array(hex_to_linear(config.moonlight_color)) * _MOONLIGHT * config.moonlight, 0.0),
        "glow_box": (*sky_glow.corner, 1.0 / sky_glow.side_m, config.city_glow),
        "far_glow": (*np.array(_FAR_GLOW) * config.city_glow, 0.0),
        "flash": (*place, get_flash_z(config, ground_z), _FLASH_REACH_M),
        "flash_light": (*flash_light * _FLASH_LIGHT, 0.0),
    })
    return CloudDraw(uniforms, sky_glow.get_map(config.base_m))


@functools.lru_cache(maxsize=1)
def build_cloud_noise() -> list[np.ndarray]:
    """The tiling noise clouds are made of, and every halving of it.

    Returns:
        (S, S, 2) float16 arrays, each half the size of the one before: the noise
        (mean 0, standard deviation 1) and its square. Averaged squares tell how much
        variety a smaller copy has lost.
    """
    screen = kolmogorov_screen_fft(
        _TILE, _TILE, 1.0, _TILE / _CLOUDS_PER_TILE / np.pi, _NOISE_SEED).astype(np.float64)
    screen = (screen - screen.mean()) / screen.std()
    level = np.stack([screen, screen**2], axis=-1)
    levels = [level]
    while len(level) > 1:
        level = (level[::2, ::2] + level[1::2, ::2] + level[::2, 1::2] + level[1::2, 1::2]) / 4.0
        levels.append(level)
    return [level.astype(np.float16) for level in levels]


def get_layer_layout(first_binding: int) -> list[dict]:
    """Bind group layout entries of what shaders/city_cloud_layer.wgsl reads.

    Args:
        first_binding: Binding of the uniforms; the rest follow it.
    """
    texture = {"texture": {"sample_type": wgpu.TextureSampleType.float}}
    sampler = {"sampler": {"type": wgpu.SamplerBindingType.filtering}}
    uniforms = {"buffer": {"type": wgpu.BufferBindingType.uniform}}
    return [
        {"binding": first_binding + i, "visibility": wgpu.ShaderStage.FRAGMENT, **entry}
        for i, entry in enumerate((uniforms, texture, sampler, texture, sampler))]


class CloudRenderer:
    """Owns the clouds' uniforms, noise and light map on the GPU, and draws them."""

    def __init__(self, device: wgpu.GPUDevice, module: wgpu.GPUShaderModule,
                 frame_layout: wgpu.GPUBindGroupLayout, target_format: str) -> None:
        """Create the pipeline; the noise is uploaded for the first frame with weather.

        Args:
            device: GPU device.
            module: Compiled city_common.wgsl, city_cloud_layer.wgsl and city_clouds.wgsl.
            frame_layout: Layout of bind group 0: the frame's uniforms and the scene's depth.
            target_format: Format of the texture they are drawn into.
        """
        self._device = device
        self._uniforms = device.create_buffer(
            size=CLOUD_BLOCK.size, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self._layout = device.create_bind_group_layout(entries=get_layer_layout(0))
        self._pipeline = device.create_render_pipeline(
            layout=device.create_pipeline_layout(bind_group_layouts=[frame_layout, self._layout]),
            vertex={"module": module, "entry_point": "vs_clouds", "buffers": []},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
            fragment={"module": module, "entry_point": "fs_clouds",
                      "targets": [{"format": target_format}]},
        )
        linear = {"mag_filter": "linear", "min_filter": "linear", "mipmap_filter": "linear"}
        self._noise_sampler = device.create_sampler(
            address_mode_u="repeat", address_mode_v="repeat", **linear)
        self._glow_sampler = device.create_sampler(**linear)
        self._glow = device.create_texture(
            size=(GLOW_CELLS, GLOW_CELLS, 1), format=wgpu.TextureFormat.rgba16float,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self._uploaded: np.ndarray | None = None  # the light map now on the GPU
        self._noise: wgpu.GPUTextureView | None = None

    def update(self, clouds: CloudDraw | None) -> None:
        """Upload a frame's clouds.

        Args:
            clouds: The clouds, or None for a layer without any.
        """
        if self._noise is None:
            self._noise = self._upload_noise()
        uniforms = bytes(CLOUD_BLOCK.size) if clouds is None else clouds.uniforms
        self._device.queue.write_buffer(self._uniforms, 0, uniforms)
        if clouds is not None and clouds.glow is not self._uploaded:
            self._device.queue.write_texture(
                {"texture": self._glow, "origin": (0, 0, 0)}, clouds.glow,
                {"offset": 0, "bytes_per_row": GLOW_CELLS * 8, "rows_per_image": GLOW_CELLS},
                (GLOW_CELLS, GLOW_CELLS, 1))
            self._uploaded = clouds.glow

    def get_layer_entries(self, first_binding: int) -> list[dict]:
        """Bind group entries for ``get_layer_layout``, after ``update``."""
        resources = (
            {"buffer": self._uniforms}, self._noise, self._noise_sampler,
            self._glow.create_view(), self._glow_sampler)
        return [{"binding": first_binding + i, "resource": resource}
                for i, resource in enumerate(resources)]

    def draw(
        self, render_pass: wgpu.GPURenderPassEncoder, frame_group: wgpu.GPUBindGroup
    ) -> None:
        """Draw the clouds of the last ``update``.

        Args:
            render_pass: Pass over the texture they go into.
            frame_group: Bind group 0.
        """
        render_pass.set_pipeline(self._pipeline)
        render_pass.set_bind_group(0, frame_group)
        render_pass.set_bind_group(1, self._device.create_bind_group(
            layout=self._layout, entries=self.get_layer_entries(0)))
        render_pass.draw(3)

    def _upload_noise(self) -> wgpu.GPUTextureView:
        """The noise and its smaller copies as one rg16float texture."""
        levels = build_cloud_noise()
        texture = self._device.create_texture(
            size=(_TILE, _TILE, 1), format=wgpu.TextureFormat.rg16float, mip_level_count=len(levels),
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        for number, level in enumerate(levels):
            side = len(level)
            self._device.queue.write_texture(
                {"texture": texture, "mip_level": number, "origin": (0, 0, 0)},
                np.ascontiguousarray(level),
                {"offset": 0, "bytes_per_row": side * 4, "rows_per_image": side}, (side, side, 1))
        return texture.create_view()
