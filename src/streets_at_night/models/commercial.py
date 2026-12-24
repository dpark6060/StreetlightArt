"""Factory functions for commercial zone light sources."""

import random
import typing as t

import numpy as np

from .color_pool import ColorPool
from .illumination import BeamIllumination, ConeIllumination
from .light_source import LightSource, LightTag

# Core disc radii (m) per commercial light kind.
SIGN_CORE_SIZE_M: float = 0.5
PARKING_CORE_SIZE_M: float = 0.3
STOREFRONT_CORE_SIZE_M: float = 0.25
WALL_CORE_SIZE_M: float = 0.25
from ..config.schema import CommercialLightConfig


def create_sign_light(
    position: np.ndarray,
    config: CommercialLightConfig,
    rng: random.Random,
    pool: t.Optional[ColorPool] = None,
) -> LightSource:
    """Create a LightSource representing an illuminated commercial sign.

    Signs are placed along road-facing edges of commercial zone buildings.
    They are bright with a large illumination radius due to ambient spill.

    Args:
        position (np.ndarray): 3-element (x, y, z) ENU position in meters.
        config (CommercialLightConfig): Commercial light configuration providing
            color pools, brightness range, and glow/illumination radii.
        rng (random.Random): Seeded RNG for color and parameter sampling.
        pool (ColorPool, optional): Pre-built sign color pool. If None, one
            is created from config.sign_colors. Pass a shared instance when
            placing many sign lights in the same run.

    Returns:
        LightSource: Configured sign light.
    """
    pool = pool if pool is not None else ColorPool(config.sign_colors.colors, rng)
    color = pool.pick()
    brightness = rng.uniform(config.sign_brightness_min, config.sign_brightness_max)
    return LightSource(
        position=position,
        color=color,
        brightness=brightness,
        size=SIGN_CORE_SIZE_M,
        tag=LightTag("sign"),
        glow_radius=config.sign_glow_radius,
        illumination_intensity=config.sign_illumination_intensity,
        illumination=ConeIllumination(
            config.sign_illumination_radius,
            config.sign_illumination_falloff,
            config.sign_illumination_inner_fraction,
        ),
    )


def create_parking_lot_light(
    position: np.ndarray,
    config: CommercialLightConfig,
    rng: random.Random,
    pool: t.Optional[ColorPool] = None,
    color: t.Optional[t.Tuple[int, int, int]] = None,
    brightness: t.Optional[float] = None,
) -> LightSource:
    """Create a LightSource representing a parking lot pole light.

    Parking lot lights are placed in grids within commercial zone parking
    areas. They are bright with wide illumination coverage.

    Args:
        position (np.ndarray): 3-element (x, y, z) ENU position in meters.
            The z component should reflect the pole height.
        config (CommercialLightConfig): Commercial light configuration providing
            color pools, brightness range, and glow/illumination radii.
        rng (random.Random): Seeded RNG for color and parameter sampling.
        pool (ColorPool, optional): Pre-built parking color pool. If None,
            one is created from config.parking_colors. Pass a shared
            instance when placing many parking lights in the same run.
        color (tuple[int, int, int], optional): Lamp color shared by a lot.
            If None, one is picked from the pool.
        brightness (float, optional): Lamp brightness shared by a lot. If
            None, one is drawn from the configured range.

    Returns:
        LightSource: Configured parking lot light.
    """
    if color is None:
        pool = pool if pool is not None else ColorPool(config.parking_colors.colors, rng)
        color = pool.pick()
    if brightness is None:
        brightness = rng.uniform(config.parking_brightness_min, config.parking_brightness_max)
    return LightSource(
        position=position,
        color=color,
        brightness=brightness,
        size=PARKING_CORE_SIZE_M,
        tag=LightTag("parking"),
        glow_radius=config.parking_glow_radius,
        illumination_intensity=config.parking_illumination_intensity,
        illumination=BeamIllumination(
            config.parking_beam_angle_deg,
            config.parking_bulb_fraction,
            config.parking_reflector_falloff,
        ),
    )


def create_storefront_light(
    position: np.ndarray,
    config: CommercialLightConfig,
    rng: random.Random,
    pool: t.Optional[ColorPool] = None,
) -> LightSource:
    """Create a LightSource representing a storefront window or awning light.

    Storefront lights are placed along building faces in commercial zones.
    They are dimmer than signs but cast warm ambient light onto the sidewalk.

    Args:
        position (np.ndarray): 3-element (x, y, z) ENU position in meters.
        config (CommercialLightConfig): Commercial light configuration providing
            color pools, brightness range, and glow/illumination radii.
        rng (random.Random): Seeded RNG for color and parameter sampling.
        pool (ColorPool, optional): Pre-built storefront color pool. If None,
            one is created from config.storefront_colors. Pass a shared
            instance when placing many storefront lights in the same run.

    Returns:
        LightSource: Configured storefront light.
    """
    pool = pool if pool is not None else ColorPool(config.storefront_colors.colors, rng)
    color = pool.pick()
    brightness = rng.uniform(config.storefront_brightness_min, config.storefront_brightness_max)
    return LightSource(
        position=position,
        color=color,
        brightness=brightness,
        size=STOREFRONT_CORE_SIZE_M,
        tag=LightTag("storefront"),
        glow_radius=config.storefront_glow_radius,
        illumination_intensity=config.storefront_illumination_intensity,
        illumination=ConeIllumination(
            config.storefront_illumination_radius,
            config.storefront_illumination_falloff,
            config.storefront_illumination_inner_fraction,
        ),
    )


def create_wall_light(
    position: np.ndarray,
    color: t.Tuple[int, int, int],
    brightness: float,
    config: CommercialLightConfig,
) -> LightSource:
    """Create a LightSource for a fixture on the outside wall of a building.

    A building's wall lights are one kind of fixture, so the caller picks the
    color and brightness once per building.

    Args:
        position (np.ndarray): 3-element (x, y, z) ENU position in meters.
        color (tuple[int, int, int]): The building's lamp color, sRGB 0-255.
        brightness (float): The building's lamp brightness.
        config (CommercialLightConfig): Glow and ground spill settings.

    Returns:
        LightSource: Configured wall light.
    """
    return LightSource(
        position=position,
        color=color,
        brightness=brightness,
        size=WALL_CORE_SIZE_M,
        tag=LightTag("wall"),
        glow_radius=config.wall_light_glow_radius,
        illumination_intensity=config.wall_light_illumination_intensity,
        illumination=ConeIllumination(
            config.wall_light_illumination_radius,
            config.wall_light_illumination_falloff,
            config.wall_light_illumination_inner_fraction,
        ),
    )
