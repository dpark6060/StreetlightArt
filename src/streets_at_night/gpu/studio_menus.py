"""Studio's settings menus: every panel, where it sits, and how it draws.

Hand-written sections (``studio_spec``) become one menu item each, nested as
``category > group > title`` (e.g. Streetlights > Highway > Pool 0). Terrain,
skyline and window settings are inspector panels: ``Ground > Terrain``,
``Buildings > Skyline``, and under ``Buildings > Windows`` one per style in the
config. Rebuilt every frame from the working config, so panels always edit
the live objects.
"""

import functools

from imgui_bundle import imgui

from ..config.schema import (
    SceneConfig,
    SkylineConfig,
    TerrainConfig,
    WindowConfig,
    WindowStyle,
)
from .studio_controls import draw_field, revert_section
from .studio_spec import Section, build_sections
from .ui.registry import PanelEntry, entries_for_dict, inspector_entry

BUILDINGS_MENU: tuple[str, ...] = ("Buildings",)
WINDOWS_MENU: tuple[str, ...] = ("Buildings", "Windows")
GROUND_MENU: tuple[str, ...] = ("Ground",)


def get_studio_entries(config: SceneConfig) -> list[PanelEntry]:
    """Every settings panel Studio offers for a config, in menu order.

    Args:
        config: Working config.

    Returns:
        Section panels in ``build_sections`` order, the terrain panel, then the
        skyline and window panels (when the config has buildings and windows).
    """
    entries = [
        *[_get_section_entry(section) for section in build_sections(config)],
        inspector_entry(GROUND_MENU, "Terrain", _get_terrain),
    ]
    if config.buildings is None or config.windows is None:
        return entries
    return [
        *entries,
        inspector_entry(BUILDINGS_MENU, "Skyline", _get_skyline),
        inspector_entry(WINDOWS_MENU, "All buildings", _get_windows),
        *entries_for_dict(WINDOWS_MENU, _get_window_styles, config),
    ]


def _get_section_entry(section: Section) -> PanelEntry:
    """A menu entry whose panel is a hand-written section."""
    menu_path = (section.category, section.group) if section.group else (section.category,)
    return PanelEntry(
        menu_path,
        section.title,
        functools.partial(_draw_section, section),
        functools.partial(_revert_section, section),
    )


def _draw_section(section: Section, config: SceneConfig) -> list[str]:
    """Draw a section's fields; the section already holds its config targets.

    Returns:
        The work tag of each field edited this frame.
    """
    if section.master:
        imgui.text_disabled("Edits here apply to every pool of this class.")
    return [field.work for field in section.fields if draw_field(section, field)]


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


def _get_terrain(config: SceneConfig) -> TerrainConfig:
    """The terrain settings."""
    return config.terrain


def _get_skyline(config: SceneConfig) -> SkylineConfig:
    """The real 3D buildings' settings."""
    return config.skyline


def _get_windows(config: SceneConfig) -> WindowConfig:
    """The window settings shared by every building."""
    return config.windows


def _get_window_styles(config: SceneConfig) -> dict[str, WindowStyle]:
    """The window styles, by name."""
    return config.windows.styles
