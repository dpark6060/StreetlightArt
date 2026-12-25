"""Studio's settings menus: every panel, where it sits, and how it draws.

Hand-written sections (``studio_spec``) become one menu item each, nested as
``category > group > title`` (e.g. Streetlights > Highway > Pool 0). Moon, terrain,
weather, skyline and window settings are inspector panels: ``Ground > Terrain``, ``Weather``,
``Buildings > Skyline`` and ``Outlines and shading``, and under ``Buildings > Windows`` one per style in the
config. Rebuilt every frame from the working config, so panels always edit
the live objects.
"""

import functools

from imgui_bundle import imgui

from ..config.moon_schema import NightMoonConfig
from ..config.relief_schema import ReliefConfig
from ..config.schema import (
    SceneConfig,
    SkylineConfig,
    TerrainConfig,
    WindowConfig,
    WindowStyle,
)
from ..config.water_schema import WaterConfig
from ..config.weather_schema import (
    CloudConfig,
    LightningConfig,
    RainConfig,
    SnowConfig,
    WeatherConfig,
)
from .studio_controls import draw_field, revert_section
from .studio_spec import Section, build_sections
from .ui.registry import PanelEntry, entries_for_dict, inspector_entry

BUILDINGS_MENU: tuple[str, ...] = ("Buildings",)
WINDOWS_MENU: tuple[str, ...] = ("Buildings", "Windows")
GROUND_MENU: tuple[str, ...] = ("Ground",)
SCENE_MENU: tuple[str, ...] = ("Scene",)
WEATHER_MENU: tuple[str, ...] = ("Weather",)


def get_studio_entries(config: SceneConfig, vibe_on: bool = False) -> list[PanelEntry]:
    """Every settings panel Studio offers for a config, in menu order.

    Args:
        config: Working config.
        vibe_on: Gray out the settings that do nothing while a vibe is on.

    Returns:
        Section panels in ``build_sections`` order, the terrain, water and weather panels,
        then the skyline and window panels (when the config has buildings and windows).
    """
    entries = [
        *[_get_section_entry(section, vibe_on) for section in build_sections(config)],
        inspector_entry(SCENE_MENU, "Moon", _get_moon, vibe_on),
        inspector_entry(GROUND_MENU, "Terrain", _get_terrain, vibe_on),
        inspector_entry(GROUND_MENU, "Water", _get_water, vibe_on),
        inspector_entry(WEATHER_MENU, "All weather", _get_weather, vibe_on),
        inspector_entry(WEATHER_MENU, "Rain", _get_rain, vibe_on),
        inspector_entry(WEATHER_MENU, "Snow", _get_snow, vibe_on),
        inspector_entry(WEATHER_MENU, "Clouds", _get_clouds, vibe_on),
        inspector_entry(WEATHER_MENU, "Lightning", _get_lightning, vibe_on),
    ]
    if config.buildings is None or config.windows is None:
        return entries
    return [
        *entries,
        inspector_entry(BUILDINGS_MENU, "Skyline", _get_skyline, vibe_on),
        inspector_entry(BUILDINGS_MENU, "Outlines and shading", _get_relief, vibe_on),
        inspector_entry(WINDOWS_MENU, "All buildings", _get_windows, vibe_on),
        *entries_for_dict(WINDOWS_MENU, _get_window_styles, config, vibe_on),
    ]


def _get_section_entry(section: Section, vibe_on: bool) -> PanelEntry:
    """A menu entry whose panel is a hand-written section."""
    menu_path = (section.category, section.group) if section.group else (section.category,)
    return PanelEntry(
        menu_path,
        section.title,
        functools.partial(_draw_section, section, vibe_on),
        functools.partial(_revert_section, section),
    )


def _draw_section(section: Section, vibe_on: bool, config: SceneConfig) -> list[str]:
    """Draw a section's fields; the section already holds its config targets.

    Returns:
        The work tag of each field edited this frame.
    """
    if section.master:
        imgui.text_disabled("Edits here apply to every pool of this class.")
    return [field.work for field in section.fields if draw_field(section, field, vibe_on)]


def _revert_section(section: Section, config: SceneConfig, saved: SceneConfig) -> list[str]:
    """Copy a section's fields back from saved; the section already holds its config targets.

    Returns:
        The work tag of each field that changed.

    Raises:
        ValueError: saved has no section at this one's menu path.
    """
    key = (section.category, section.group, section.title)
    for candidate in build_sections(saved):
        if (candidate.category, candidate.group, candidate.title) == key:
            return revert_section(section, candidate)
    raise ValueError(f"No section {key} in the saved config")


def _get_moon(config: SceneConfig) -> NightMoonConfig:
    """The moon outside the vibes."""
    return config.moon


def _get_terrain(config: SceneConfig) -> TerrainConfig:
    """The terrain settings."""
    return config.terrain


def _get_water(config: SceneConfig) -> WaterConfig:
    """The ripples and reflections of water."""
    return config.water


def _get_weather(config: SceneConfig) -> WeatherConfig:
    """The weather, with its wind and its place over or under a vibe."""
    return config.weather


def _get_rain(config: SceneConfig) -> RainConfig:
    """The rain settings."""
    return config.weather.rain


def _get_snow(config: SceneConfig) -> SnowConfig:
    """The snow settings."""
    return config.weather.snow


def _get_clouds(config: SceneConfig) -> CloudConfig:
    """The cloud settings."""
    return config.weather.clouds


def _get_lightning(config: SceneConfig) -> LightningConfig:
    """The lightning settings."""
    return config.weather.lightning


def _get_skyline(config: SceneConfig) -> SkylineConfig:
    """The real 3D buildings' settings."""
    return config.skyline


def _get_relief(config: SceneConfig) -> ReliefConfig:
    """What sets buildings apart."""
    return config.relief


def _get_windows(config: SceneConfig) -> WindowConfig:
    """The window settings shared by every building."""
    return config.windows


def _get_window_styles(config: SceneConfig) -> dict[str, WindowStyle]:
    """The window styles, by name."""
    return config.windows.styles
