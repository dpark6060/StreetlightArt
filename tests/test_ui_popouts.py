# Radical
"""Tests for the settings menus and popout panels: nesting, open/close, edits, Revert."""

import typing as t
from unittest import mock

import pytest
from imgui_bundle import imgui

from streets_at_night.gpu.ui.popouts import PopoutManager, build_menu_tree
from streets_at_night.gpu.ui.registry import PanelEntry


def _build_click(labels: set[str]) -> t.Callable[..., bool]:
    """Build a menu_item_simple stand-in that reports a click on the given labels.

    Args:
        labels: Menu item labels clicked this frame.

    Returns:
        A function with menu_item_simple's call shape.
    """

    def click(label: str, shortcut: str | None = None, selected: bool = False) -> bool:
        """Report a click on the chosen labels only."""
        return label in labels

    return click


@pytest.fixture
def mock_imgui():
    """Patch popouts' imgui: menus open, panel windows expanded, no clicks."""
    with mock.patch(
        "streets_at_night.gpu.ui.popouts.imgui", autospec=True
    ) as mock_module:
        mock_module.begin_menu.return_value = True
        mock_module.menu_item_simple.return_value = False
        mock_module.begin.return_value = (True, True)
        mock_module.button.return_value = False
        yield mock_module


@pytest.fixture
def entries() -> list[PanelEntry]:
    """Two panels in one submenu, each reporting one edit when drawn or reverted."""
    return [
        PanelEntry(
            ("Lights", "Highway"), "Pool 0",
            mock.Mock(return_value=["lights"]), mock.Mock(return_value=["placement"]),
        ),
        PanelEntry(
            ("Lights", "Highway"), "Pool 1",
            mock.Mock(return_value=["placement"]), mock.Mock(return_value=["lights"]),
        ),
    ]


def _build_entry(menu_path: tuple[str, ...], label: str) -> PanelEntry:
    """Build an entry that edits nothing.

    Args:
        menu_path: Menus leading to the item.
        label: Item label.

    Returns:
        The entry.
    """
    return PanelEntry(menu_path, label, lambda config: [], lambda config, saved: [])


def _open(manager: PopoutManager, mock_imgui, labels: set[str], entries, config) -> None:
    """Click menu items for one frame, then stop clicking.

    Args:
        manager: The popout manager.
        mock_imgui: Patched imgui.
        labels: Item labels to click.
        entries: This frame's entries.
        config: Config the panels edit.
    """
    mock_imgui.menu_item_simple.side_effect = _build_click(labels)
    manager.draw_menus(entries, config)
    mock_imgui.menu_item_simple.side_effect = None


def test_build_menu_tree_nests_entries_by_menu_path():
    """Entries sharing a path prefix share the menus; each lands at its own depth."""
    # Arrange
    top = _build_entry((), "Top")
    mid = _build_entry(("A",), "Mid")
    deep_1 = _build_entry(("A", "B"), "Deep 1")
    deep_2 = _build_entry(("A", "B"), "Deep 2")

    # Act
    root = build_menu_tree([deep_1, top, mid, deep_2])

    # Assert
    assert root.entries == [top]
    assert list(root.submenus) == ["A"]
    assert root.submenus["A"].entries == [mid]
    assert root.submenus["A"].submenus["B"].entries == [deep_1, deep_2]


def test_draw_menus_does_not_open_its_own_menu_bar(mock_imgui, entries):
    """The app owns the main menu bar so it can add File and View around the panels."""
    # Act
    PopoutManager().draw_menus(entries, None)

    # Assert
    mock_imgui.begin_main_menu_bar.assert_not_called()
    mock_imgui.begin_menu.assert_any_call("Lights")


def test_draw_windows_draws_clicked_panel_and_returns_its_edits(mock_imgui, entries):
    # Arrange
    manager = PopoutManager()
    config = object()
    _open(manager, mock_imgui, {"Pool 1"}, entries, config)

    # Act
    works = manager.draw_windows(entries, config)

    # Assert
    entries[1].draw.assert_called_once_with(config)
    entries[0].draw.assert_not_called()
    assert works == ["placement"]


def test_draw_windows_several_panels_stay_open_together(mock_imgui, entries):
    # Arrange
    manager = PopoutManager()
    _open(manager, mock_imgui, {"Pool 0", "Pool 1"}, entries, None)
    manager.draw_windows(entries, None)

    # Act
    works = manager.draw_windows(entries, None)

    # Assert
    assert works == ["lights", "placement"]


def test_draw_windows_close_button_closes_panel(mock_imgui, entries):
    """Closing a panel's window keeps it closed on the next frame."""
    # Arrange
    manager = PopoutManager()
    _open(manager, mock_imgui, {"Pool 0"}, entries, None)
    mock_imgui.begin.return_value = (True, False)
    manager.draw_windows(entries, None)
    entries[0].draw.reset_mock()

    # Act
    works = manager.draw_windows(entries, None)

    # Assert
    entries[0].draw.assert_not_called()
    assert works == []


def test_draw_menus_clicking_open_item_closes_it(mock_imgui, entries):
    """The menu item toggles: a second click closes the panel."""
    # Arrange
    manager = PopoutManager()
    _open(manager, mock_imgui, {"Pool 0"}, entries, None)
    _open(manager, mock_imgui, {"Pool 0"}, entries, None)

    # Act
    works = manager.draw_windows(entries, None)

    # Assert
    entries[0].draw.assert_not_called()
    assert works == []


def test_draw_windows_collapsed_panel_draws_nothing(mock_imgui, entries):
    """A collapsed panel window stays open but draws (and edits) nothing."""
    # Arrange
    manager = PopoutManager()
    _open(manager, mock_imgui, {"Pool 0"}, entries, None)
    mock_imgui.begin.return_value = (False, True)

    # Act
    works = manager.draw_windows(entries, None)

    # Assert
    entries[0].draw.assert_not_called()
    mock_imgui.end.assert_called_once_with()
    assert works == []


def test_draw_windows_revert_restores_config_as_panel_opened(mock_imgui, entries):
    """Revert gets a copy taken at open time, untouched by edits made since."""
    # Arrange
    manager = PopoutManager()
    config = {"brightness": 1.0}
    _open(manager, mock_imgui, {"Pool 0"}, entries, config)
    config["brightness"] = 5.0
    mock_imgui.button.return_value = True

    # Act
    works = manager.draw_windows(entries, config)

    # Assert
    entries[0].revert.assert_called_once_with(config, {"brightness": 1.0})
    assert works == ["placement", "lights"]


def test_draw_windows_reopened_panel_reverts_to_reopen_time(mock_imgui, entries):
    """Closing and reopening a panel starts its Revert point over."""
    # Arrange
    manager = PopoutManager()
    config = {"brightness": 1.0}
    _open(manager, mock_imgui, {"Pool 0"}, entries, config)
    _open(manager, mock_imgui, {"Pool 0"}, entries, config)
    config["brightness"] = 5.0
    _open(manager, mock_imgui, {"Pool 0"}, entries, config)
    mock_imgui.button.return_value = True

    # Act
    manager.draw_windows(entries, config)

    # Assert
    entries[0].revert.assert_called_once_with(config, {"brightness": 5.0})


def test_draw_windows_without_revert_click_does_not_revert(mock_imgui, entries):
    # Arrange
    manager = PopoutManager()
    _open(manager, mock_imgui, {"Pool 0"}, entries, None)

    # Act
    works = manager.draw_windows(entries, None)

    # Assert
    entries[0].revert.assert_not_called()
    assert works == ["lights"]


def test_close_all_closes_every_panel(mock_imgui, entries):
    # Arrange
    manager = PopoutManager()
    _open(manager, mock_imgui, {"Pool 0", "Pool 1"}, entries, None)

    # Act
    manager.close_all()

    # Assert
    assert manager.draw_windows(entries, None) == []


def test_open_panel_runs_in_real_imgui_frame(imgui_frame, entries):
    """A panel window runs against the real ImGui API.

    Only the menu calls are faked (a headless frame can't open a menu or click).
    """
    # Arrange
    manager = PopoutManager()
    with (
        mock.patch.object(imgui, "begin_menu", return_value=True),
        mock.patch.object(imgui, "end_menu"),
        mock.patch.object(imgui, "menu_item_simple", side_effect=_build_click({"Pool 0"})),
    ):
        manager.draw_menus(entries, None)

    # Act
    works = manager.draw_windows(entries, None)

    # Assert
    assert works == ["lights"]
