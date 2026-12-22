# Radical
"""Tests for Studio's settings menus: every panel, its menu path, drawing and revert."""

import copy
from unittest import mock

from streets_at_night.gpu.studio_menus import WINDOWS_MENU, get_studio_entries
from streets_at_night.gpu.studio_spec import build_sections
from streets_at_night.gpu.ui.inspector import DICT_GROUPS, GROUP, NO_META, get_inspector_rows
from streets_at_night.gpu.ui.popouts import build_menu_tree


def _get_unannotated_paths(obj: object, path: str) -> list[str]:
    """List the fields under a dataclass instance, groups included, with no ui metadata.

    Args:
        obj: Dataclass instance to walk.
        path: Dotted path of obj, prefixed to each result.

    Returns:
        Dotted paths of fields the inspector would show as "no ui metadata".
    """
    missing = []
    for row in get_inspector_rows(type(obj)):
        value = getattr(obj, row.name)
        row_path = f"{path}.{row.name}"
        if row.control == NO_META:
            missing.append(row_path)
        elif row.control == GROUP:
            missing += _get_unannotated_paths(value, row_path)
        elif row.control == DICT_GROUPS:
            missing += [
                found
                for key, item in value.items()
                for found in _get_unannotated_paths(item, f"{row_path}.{key}")
            ]
    return missing


def test_get_studio_entries_one_panel_per_section_plus_inspector_panels(default_scene_config):
    """Every section, the terrain panel, and every window panel is reachable from a menu."""
    # Act
    entries = get_studio_entries(default_scene_config)

    # Assert
    section_count = len(build_sections(default_scene_config))
    window_count = 1 + len(default_scene_config.windows.styles)
    assert len(entries) == section_count + 1 + window_count
    assert len({e.path for e in entries}) == len(entries)


def test_get_studio_entries_terrain_under_ground(default_scene_config):
    # Act
    root = build_menu_tree(get_studio_entries(default_scene_config))

    # Assert
    assert [e.label for e in root.submenus["Ground"].entries] == [
        "Ground and road colors", "Terrain",
    ]


def test_get_studio_entries_top_level_menu_order(default_scene_config):
    # Act
    root = build_menu_tree(get_studio_entries(default_scene_config))

    # Assert
    assert list(root.submenus) == [
        "Streetlights", "Commercial", "Cars", "Buildings", "Ground", "Scene",
    ]
    assert root.entries == []


def test_get_studio_entries_streetlights_nest_by_road_class(default_scene_config):
    # Act
    root = build_menu_tree(get_studio_entries(default_scene_config))

    # Assert
    highway = root.submenus["Streetlights"].submenus["Highway"]
    assert [e.label for e in highway.entries][:3] == ["All pools", "Pool 0", "Pool 1"]


def test_get_studio_entries_windows_under_buildings(default_scene_config):
    # Act
    root = build_menu_tree(get_studio_entries(default_scene_config))

    # Assert
    buildings = root.submenus["Buildings"]
    windows = buildings.submenus["Windows"]
    assert [e.label for e in windows.entries] == [
        "All buildings", "Residential", "Residential highrise", "Commercial",
        "Commercial highrise",
    ]
    assert [e.label for e in buildings.entries] == ["Walls and roofs"]


def test_get_studio_entries_no_buildings_means_no_buildings_menu(default_scene_config):
    # Arrange
    default_scene_config.buildings = None

    # Act
    entries = get_studio_entries(default_scene_config)

    # Assert
    assert not any(e.menu_path[0] == "Buildings" for e in entries)
    assert not any(e.menu_path == WINDOWS_MENU for e in entries)


def test_inspector_panel_targets_have_ui_metadata_on_every_field(default_scene_config):
    """A field without ui metadata would show read-only; catch it at the schema."""
    # Arrange
    windows = default_scene_config.windows

    # Act
    missing = _get_unannotated_paths(default_scene_config.terrain, "terrain")
    missing += _get_unannotated_paths(windows, "windows") + [
        path
        for name, style in windows.styles.items()
        for path in _get_unannotated_paths(style, f"styles.{name}")
    ]

    # Assert
    assert missing == []


@mock.patch("streets_at_night.gpu.studio_menus.draw_field", autospec=True)
def test_section_panel_returns_work_of_each_edited_field(mock_draw_field, default_scene_config):
    # Arrange
    entry = next(
        e for e in get_studio_entries(default_scene_config)
        if e.path == ("Scene", "Atmosphere")
    )
    edited = {"atmosphere.haze_alpha"}
    mock_draw_field.side_effect = lambda section, field: field.attr in edited

    # Act
    works = entry.draw(default_scene_config)

    # Assert
    assert works == ["render"]
    assert mock_draw_field.call_count > 1


def test_section_panel_revert_restores_values_from_saved_config(default_scene_config):
    """The section entry finds its own section in the saved config to copy from."""
    # Arrange
    saved = copy.deepcopy(default_scene_config)
    entry = next(
        e for e in get_studio_entries(default_scene_config)
        if e.path == ("Streetlights", "Highway", "Pool 1")
    )
    pool = default_scene_config.lights.streetlights.highway[1]
    pool.profile.beam_angle_deg = 1.0

    # Act
    works = entry.revert(default_scene_config, saved)

    # Assert
    saved_beam = saved.lights.streetlights.highway[1].profile.beam_angle_deg
    assert pool.profile.beam_angle_deg == saved_beam
    assert len(works) == 1


def test_every_panel_reverts_against_unchanged_copy(default_scene_config):
    """Every panel finds its saved counterpart, and an unchanged copy needs no work."""
    # Arrange
    saved = copy.deepcopy(default_scene_config)

    # Act
    works = [
        work
        for entry in get_studio_entries(default_scene_config)
        for work in entry.revert(default_scene_config, saved)
    ]

    # Assert
    assert works == []


def test_every_panel_draws_in_real_imgui_frame(imgui_frame, default_scene_config):
    """Every settings panel, with every widget kind, runs against the real ImGui API."""
    # Arrange
    entries = get_studio_entries(default_scene_config)

    # Act
    works = [work for entry in entries for work in entry.draw(default_scene_config)]

    # Assert
    assert works == []
