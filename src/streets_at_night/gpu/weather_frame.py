"""One frame's weather, from the settings to what each weather pass draws."""

from dataclasses import dataclass

import numpy as np

from ..camera.camera import Camera
from ..config.weather_schema import WeatherConfig
from ..models.terrain import Terrain
from ..rendering.color_space import hex_to_linear
from ..scene.storm import FlashLight
from ..scene.weather_motion import WeatherMoment
from .bolts import BoltDraw, build_bolt_draw
from .clouds import CloudDraw, build_cloud_draw, get_base_z, get_flash_z
from .precipitation import PRECIPITATION, FallDraw
from .sky_glow import SkyGlow
from .uniform_block import UniformBlock

# ``Weather`` in shaders/city_weather.wgsl, which says what each member holds.
WEATHER_BLOCK = UniformBlock({
    "layer": 1, "haze": 1, "wet": 1, "snow": 1, "flash": 1, "flash_light": 1,
})

# Optical depth at which nothing is seen: visibility is the distance to it.
_SIGHT_DEPTH: float = 3.9

# Light of the haze, for its color at brightness 1.
_HAZE_LIGHT: float = 0.02

# Without clouds, rain and snow fall from at least this far above the camera (m).
_OPEN_SKY_M: float = 1000.0

# How much rain and snow stars shine through (m).
_STAR_PATH_M: float = 3000.0

# Light of snow on the ground that no lamp reaches.
_SNOW_LIGHT: float = 0.022

# A flash lights the city half as much this far away (m).
_FLASH_REACH_M: float = 2500.0
_CITY_FLASH: float = 1.3


@dataclass(frozen=True)
class WeatherFrame:
    """What the weather passes draw in one frame.

    Attributes:
        uniforms: The packed WEATHER_BLOCK.
        falls: Rain and snow that are on.
        clouds: The clouds, if they are on.
        bolt: The bolt of this frame's flash, if it has one.
    """

    uniforms: bytes
    falls: tuple[FallDraw, ...]
    clouds: CloudDraw | None
    bolt: BoltDraw | None


def get_haze_per_m(weather: WeatherConfig) -> float:
    """How fast rain and snow swallow light: extinction per meter, 0 in dry air."""
    return sum(
        _SIGHT_DEPTH / (config.visibility_km * 1000.0) * min(2.0 * config.amount, 1.0)
        for config in (weather.rain, weather.snow) if config.enabled)


def get_star_share(weather: WeatherConfig) -> float:
    """How much of the stars' light rain and snow let through."""
    return float(np.exp(-get_haze_per_m(weather) * _STAR_PATH_M))


def build_weather_frame(
    weather: WeatherConfig, moment: WeatherMoment, camera: Camera, terrain: Terrain,
    city_center: np.ndarray, sky_glow: SkyGlow, high_quality: bool,
) -> WeatherFrame:
    """Work out a frame of weather.

    Args:
        weather: Weather settings, with something on.
        moment: How far it has moved, and the flash that is on.
        camera: Render camera.
        terrain: The ground, which heights are measured from and bolts strike.
        city_center: (2,) the place whose ground the clouds' height counts from (m).
        sky_glow: The city's light, for the clouds.
        high_quality: Draw clouds as finely as pictures have them.

    Returns:
        The frame's weather.
    """
    clouds, lightning = weather.clouds, weather.lightning
    ground_z = float(terrain.get_heights(city_center[None, :])[0])
    base_z = get_base_z(clouds, ground_z)
    flash = moment.lightning
    color = np.array(hex_to_linear(lightning.color)) * (0.0 if flash is None else flash.level)
    ceiling = base_z if clouds.enabled else max(base_z, camera.position[2] + _OPEN_SKY_M)
    # Seen from below, no cloud is in front of a lamp.
    behind = np.clip((camera.position[2] - base_z) / (0.3 * clouds.thickness_m), 0.0, 1.0)
    falls = (kind.build_draw(weather, moment.motion, camera, ceiling) for kind in PRECIPITATION)
    snow_color = np.array(hex_to_linear(weather.snow.color))
    place = (0.0, 0.0) if flash is None else flash.flash.place
    return WeatherFrame(
        uniforms=WEATHER_BLOCK.pack({
            "layer": (weather.is_over_look, behind, ceiling, 0.0),
            "haze": (*_get_haze_light(weather), get_haze_per_m(weather)),
            "wet": (weather.rain.wetness if weather.rain.enabled else 0.0, 0.0, 0.0, 0.0),
            "snow": (*snow_color * _SNOW_LIGHT, weather.snow.cover if weather.snow.enabled else 0.0),
            "flash": (*place, get_flash_z(clouds, ground_z), _FLASH_REACH_M),
            "flash_light": (*color * lightning.city_light * _CITY_FLASH, 0.0),
        }),
        falls=tuple(draw for draw in falls if draw is not None),
        clouds=build_cloud_draw(
            clouds, moment.motion, flash, color * lightning.cloud_light, ground_z, sky_glow,
            high_quality) if clouds.enabled else None,
        bolt=_build_bolt(flash, color, base_z, terrain),
    )


def _get_haze_light(weather: WeatherConfig) -> np.ndarray:
    """(3,) linear light of the haze: rain's and snow's color, by how thick each is."""
    parts = [
        (_SIGHT_DEPTH / config.visibility_km * config.amount, config)
        for config in (weather.rain, weather.snow) if config.enabled]
    total = sum(share for share, _ in parts)
    if total == 0.0:
        return np.zeros(3)
    return sum(
        share / total * np.array(hex_to_linear(config.color)) * config.brightness * _HAZE_LIGHT
        for share, config in parts)


def _build_bolt(
    flash: FlashLight | None, light: np.ndarray, base_z: float, terrain: Terrain
) -> BoltDraw | None:
    """The bolt of a flash that reaches the ground, from the clouds' underside."""
    if flash is None or flash.flash.bolt_seed is None or flash.level <= 0.0:
        return None
    place = flash.flash.place
    ground = float(terrain.get_heights(np.array([place]))[0])
    # It leaves the clouds a little to the side of where it strikes.
    lean = 0.12 * (base_z - ground)
    angle = flash.flash.bolt_seed % 628 / 100.0
    top = (place[0] + lean * np.cos(angle), place[1] + lean * np.sin(angle), base_z)
    return build_bolt_draw(flash.flash.bolt_seed, top, (*place, ground), light)
