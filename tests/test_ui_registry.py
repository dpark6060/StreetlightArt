# Radical
"""Tests for the panel registry: inspector entries, dict entries, paths."""

import copy
from unittest import mock

from streets_at_night.config.schema import SceneConfig
from streets_at_night.gpu.ui.registry import PanelEntry, entries_for_dict, inspector_entry


def test_panel_entry_path_is_menu_path_plus_label():
    """The path is what the popout manager remembers open panels by."""
    # Act
    entry = PanelEntry(("A", "B"), "Item", lambda config: [], lambda config, saved: [])

    # Assert
    assert entry.path == ("A", "B", "Item")


@mock.patch("streets_at_night.gpu.ui.registry.draw_inspector", autospec=True)
def test_inspector_entry_draws_inspector_over_live_target(mock_draw, default_scene_config):
    """Edits in a panel must land on the working config, not a copy."""
    # Arrange
    entry = inspector_entry(("Menu",), "Windows", lambda config: config.windows)

    # Act
    works = entry.draw(default_scene_config)

    # Assert
    mock_draw.assert_called_once_with(default_scene_config.windows, "Menu/Windows", False)
    assert works == mock_draw.return_value


def test_inspector_entry_revert_copies_target_back_from_saved_config(default_scene_config):
    """Revert edits the working config's target, reading values from the saved one."""
    # Arrange
    entry = inspector_entry(("Menu",), "Windows", lambda config: config.windows)
    saved: SceneConfig = copy.deepcopy(default_scene_config)
    default_scene_config.windows.glow_m = 9.0

    # Act
    works = entry.revert(default_scene_config, saved)

    # Assert
    assert default_scene_config.windows.glow_m == saved.windows.glow_m
    assert works == ["render"]


def test_entries_for_dict_labels_from_keys_in_key_order(default_scene_config):
    # Act
    entries = entries_for_dict(("M",), lambda c: c.windows.styles, default_scene_config)

    # Assert
    assert [e.label for e in entries] == [
        "Residential", "Residential highrise", "Commercial", "Commercial highrise",
    ]


@mock.patch("streets_at_night.gpu.ui.registry.draw_inspector", autospec=True)
def test_entries_for_dict_target_resolves_in_config_given_later(
    mock_draw, default_scene_config
):
    """Entries look their target up by key in whatever config they're drawn with."""
    # Arrange
    entries = entries_for_dict(("M",), lambda c: c.windows.styles, default_scene_config)
    replacement: SceneConfig = copy.deepcopy(default_scene_config)

    # Act
    entries[2].draw(replacement)

    # Assert
    assert mock_draw.call_args.args[0] is replacement.windows.styles["commercial"]


def test_entries_for_dict_paths_are_stable_across_rebuilds(default_scene_config):
    """Rebuilding entries every frame must not lose which panels are open."""
    # Act
    first = entries_for_dict(("A", "B"), lambda c: c.windows.styles, default_scene_config)
    again = entries_for_dict(("A", "B"), lambda c: c.windows.styles, default_scene_config)

    # Assert
    assert [e.path for e in first] == [e.path for e in again]
