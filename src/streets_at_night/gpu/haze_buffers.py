"""The live light shimmer's inputs: noise tiles and the ``Haze`` uniform block.

The same turbulence as ``rendering.heat_haze`` ([heat_haze] settings), sampled
once per light instead of once per pixel: each layer is a tiling noise texture
its wind slides over the frame. Layout of the uniform block must match ``Haze``
in shaders/city_haze.wgsl.
"""

import dataclasses
import struct
import typing as t

import numpy as np

from ..config.schema import HeatHazeConfig, HeatHazeLayerConfig
from ..rendering.phase_screen import HAZE_REFERENCE_WIDTH_PX, kolmogorov_screen_fft

# Side of a noise tile, in texels and reference-frame pixels. Eddies are a few
# pixels wide, and layers slide apart, so the repeat doesn't show.
HAZE_TILE_PX: int = 512

# Length of Haze.layers in city_haze.wgsl.
MAX_HAZE_LAYERS: int = 8

HAZE_FLOATS: int = 8 + 4 * MAX_HAZE_LAYERS
HAZE_BYTES: int = HAZE_FLOATS * 4

# The Haze block that moves nothing.
STILL_HAZE: bytes = bytes(HAZE_BYTES)


def get_haze_tile_key(haze: HeatHazeConfig) -> tuple:
    """What build_haze_tiles depends on; equal keys give equal tiles."""
    return haze.seed, tuple((layer.L0, layer.pixel_scale_m) for layer in haze.layers)


def build_haze_tiles(haze: HeatHazeConfig) -> np.ndarray:
    """Tiling displacement noise for every layer.

    Args:
        haze (HeatHazeConfig): Heat haze settings, with 1 to MAX_HAZE_LAYERS layers.

    Returns:
        np.ndarray: (L, HAZE_TILE_PX, HAZE_TILE_PX, 4) float16; channels 0 and 1
        are the x and y displacement, each with a standard deviation of 1.

    Raises:
        ValueError: The config has no layers, or more than the shader holds.
    """
    if not 1 <= len(haze.layers) <= MAX_HAZE_LAYERS:
        raise ValueError(
            f"[heat_haze] needs 1 to {MAX_HAZE_LAYERS} layers to shimmer, got {len(haze.layers)}"
        )
    tiles = np.zeros((len(haze.layers), HAZE_TILE_PX, HAZE_TILE_PX, 4), dtype=np.float16)
    for i, layer in enumerate(haze.layers):
        for axis in range(2):
            # The seeds HazeField gives the same screens.
            tiles[i, :, :, axis] = _build_unit_screen(layer, haze.seed + 2 * i + axis)
    return tiles


def _build_unit_screen(layer: HeatHazeLayerConfig, seed: int) -> np.ndarray:
    """One tiling noise screen with a standard deviation of 1."""
    screen = kolmogorov_screen_fft(HAZE_TILE_PX, HAZE_TILE_PX, layer.pixel_scale_m, layer.L0, seed)
    return screen / screen.std()


def fit_haze_to_loop(haze: HeatHazeConfig, loop_s: float) -> HeatHazeConfig:
    """The shimmer with winds that bring every noise tile back after a loop.

    Args:
        haze (HeatHazeConfig): Heat haze settings.
        loop_s (float): How long the loop takes.

    Returns:
        HeatHazeConfig: A copy whose layers slide the nearest whole number of tiles.
    """
    tiles_per_wind = haze.speed * loop_s / HAZE_TILE_PX
    if tiles_per_wind == 0.0:
        return haze
    return dataclasses.replace(haze, layers=[
        dataclasses.replace(
            layer, wind_x_pxs=round(layer.wind_x_pxs * tiles_per_wind) / tiles_per_wind,
            wind_y_pxs=round(layer.wind_y_pxs * tiles_per_wind) / tiles_per_wind)
        for layer in haze.layers])


def pack_haze(haze: HeatHazeConfig, width: int, time_s: float) -> bytes:
    """Pack the shimmer's uniform block for one moment.

    Args:
        haze (HeatHazeConfig): Heat haze settings.
        width (int): Output width in pixels; shifts scale with it.
        time_s (float): Seconds since the shimmer started.

    Returns:
        bytes: HAZE_BYTES of little-endian float32.
    """
    resolution = width / HAZE_REFERENCE_WIDTH_PX
    drift_s = time_s * haze.speed
    values: t.List[float] = [
        haze.amplitude_px * resolution, max(haze.max_distance_m - haze.start_distance_m, 1.0),
        haze.distance_exponent, float(len(haze.layers)),
        1.0 / resolution, float(HAZE_TILE_PX), haze.start_distance_m, 0.0,
    ]
    for layer in haze.layers:
        # Wrapped here in float64: float32 would lose the motion after hours.
        values += [
            layer.wind_x_pxs * drift_s % HAZE_TILE_PX, layer.wind_y_pxs * drift_s % HAZE_TILE_PX,
            layer.weight, 0.0,
        ]
    values += [0.0] * (HAZE_FLOATS - len(values))
    return struct.pack(f"<{HAZE_FLOATS}f", *values)
