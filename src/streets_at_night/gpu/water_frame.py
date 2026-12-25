"""One frame's water, from the settings to what the water shaders read."""

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from ..config.water_schema import WaterConfig
from .uniform_block import UniformBlock
from .water_waves import RIPPLES_PER_TILE

# ``Water`` in shaders/city_waves.wgsl, which says what each member holds.
WATER_BLOCK = UniformBlock({"waves": 1, "wind": 1, "gains": 1, "drift": 1})


class MirrorKind(Enum):
    """The ways to draw buildings in water (gpu/water_mirrors), by their names in Studio."""

    FULL = "Full"
    FAST = "Fast"
    FLIPPED = "Flipped"


@dataclass(frozen=True)
class WaterQuality:
    """How much work the reflections are.

    Attributes:
        mirror: How buildings are drawn.
        rays: Rays sent to buildings, by each pixel of water or, by the fast mirror,
            each texel.
        texel_px: Pixels along a side of one texel of the smaller textures: the lamps'
            streaks, of which thousands overlap, and the fast mirror.
    """

    mirror: MirrorKind
    rays: int
    texel_px: int


# By the mirror, then whether the picture is of high quality.
_QUALITIES: dict[tuple[MirrorKind, bool], WaterQuality] = {
    (quality.mirror, is_high): quality for is_high, quality in (
        (False, WaterQuality(MirrorKind.FULL, rays=4, texel_px=3)),
        (True, WaterQuality(MirrorKind.FULL, rays=8, texel_px=2)),
        (False, WaterQuality(MirrorKind.FAST, rays=6, texel_px=3)),
        (True, WaterQuality(MirrorKind.FAST, rays=8, texel_px=2)),
        (False, WaterQuality(MirrorKind.FLIPPED, rays=4, texel_px=3)),
        (True, WaterQuality(MirrorKind.FLIPPED, rays=8, texel_px=2)),
    )
}

# Mean square slope of water at ripple strength 1: a 3 m/s breeze (Cox and Munk 1954).
_BREEZE_SLOPES: float = 0.018

# The second tile is this much smaller.
_DETAIL_SCALE: float = 0.31

# Side of the ripple tile when it is stretched over the calm and rough patches (m):
# about 500 m from one to the next.
_PATCH_TILE_M: float = 8000.0


@dataclass(frozen=True)
class WaterFrame:
    """The water in one frame.

    Attributes:
        uniforms: The packed WATER_BLOCK.
        waves: The ripples, from ``WaveTile.get_levels``.
        quality: The quality the uniforms are for.
    """

    uniforms: bytes
    waves: list[np.ndarray]
    quality: WaterQuality


def get_quality(mirror: MirrorKind, high_quality: bool) -> WaterQuality:
    """How much work the reflections are in a picture.

    Args:
        mirror: How buildings are drawn.
        high_quality: For an export or Studio's High view quality.
    """
    return _QUALITIES[mirror, high_quality]


def pack_water(
    water: WaterConfig, wind_from_deg: float, quality: WaterQuality,
    mirror_brightness: float = 1.0, patch_m: float = 0.0,
) -> bytes:
    """Pack the water's uniforms.

    Args:
        water: Water settings.
        wind_from_deg: Compass direction the wind blows from.
        quality: How much work the reflections are.
        mirror_brightness: Times the water's own strength of buildings.
        patch_m: Meters the calm and rough patches have drifted with the wind.

    Returns:
        The packed WATER_BLOCK.
    """
    tile_m = water.ripple_m * RIPPLES_PER_TILE
    # Each of the two tiles has half of it.
    steepness = water.ripple_strength * math.sqrt(_BREEZE_SLOPES / 2.0)
    toward = math.radians(wind_from_deg + 180.0)
    return WATER_BLOCK.pack({
        "waves": (1.0 / tile_m, 1.0 / (tile_m * _DETAIL_SCALE), steepness, water.patches),
        "wind": (math.sin(toward), math.cos(toward), 1.0 / _PATCH_TILE_M, quality.rays),
        "gains": (water.reflection, water.buildings * mirror_brightness, water.lamps,
                  quality.texel_px),
        "drift": (patch_m / _PATCH_TILE_M % 1.0, 0.0, 0.0, 0.0),
    })
