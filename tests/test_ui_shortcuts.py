# Radical
"""Tests for menu actions and their keyboard shortcuts.

Key handling runs against real Dear ImGui frames (no window or GPU), because
which key is "command" and who gets a chord while a text field is active are
ImGui's decisions.
"""

from unittest import mock

import pytest
from imgui_bundle import imgui

from streets_at_night.gpu.ui.shortcuts import (
    MenuAction,
    Shortcut,
    draw_action_menu,
    get_shortcut_actions,
)


@pytest.fixture
def save() -> MenuAction:
    """An enabled action on Cmd+S."""
    return MenuAction("Save", Shortcut(imgui.Key.s), mock.Mock())


@pytest.fixture
def save_as() -> MenuAction:
    """An enabled action on Cmd+Shift+S."""
    return MenuAction("Save As...", Shortcut(imgui.Key.s, shift=True), mock.Mock())


@pytest.fixture
def undo() -> MenuAction:
    """An enabled action on Cmd+Z, the chord a text field also uses."""
    return MenuAction("Undo", Shortcut(imgui.Key.z), mock.Mock())


@pytest.fixture
def mock_imgui():
    """Patch shortcuts' imgui: the menu is open, nothing is clicked, labels say Cmd."""
    with mock.patch(
        "streets_at_night.gpu.ui.shortcuts.imgui", autospec=True
    ) as mock_module:
        mock_module.begin_menu.return_value = True
        mock_module.menu_item_simple.return_value = False
        mock_module.get_io.return_value.config_mac_osx_behaviors = True
        mock_module.get_key_name.side_effect = imgui.get_key_name
        yield mock_module


def _run_frame(actions: list[MenuAction]) -> list[MenuAction]:
    """Run one ImGui frame that only asks which shortcuts were pressed.

    Args:
        actions: The actions to ask about.

    Returns:
        The actions whose shortcut fired this frame.
    """
    imgui.new_frame()
    pressed = get_shortcut_actions(actions)
    imgui.render()
    return pressed


def _run_typing_frame(actions: list[MenuAction], text: str, focus: bool) -> tuple[list, str]:
    """Run one frame that asks about the shortcuts, then draws a text field.

    The field comes second, as an app's panels do, so it can't win the keys
    just by being drawn first.

    Args:
        actions: The actions to ask about.
        text: The field's text going into the frame.
        focus: True to give the field keyboard focus this frame.

    Returns:
        The actions whose shortcut fired, and the field's text after the frame.
    """
    imgui.new_frame()
    pressed = get_shortcut_actions(actions)
    imgui.begin("panel")
    if focus:
        imgui.set_keyboard_focus_here()
    _, text = imgui.input_text("name", text)
    imgui.end()
    imgui.render()
    return pressed, text


def _type_in_field(actions: list[MenuAction], typed: str) -> str:
    """Focus a text field holding "abc" and type into it, replacing the selection.

    Args:
        actions: The actions asked about on every frame.
        typed: The characters to type.

    Returns:
        The field's text after typing.
    """
    _, text = _run_typing_frame(actions, "abc", focus=True)
    for _ in range(2):  # focus lands, then the field becomes the active item
        _, text = _run_typing_frame(actions, text, focus=False)
    imgui.get_io().add_input_characters_utf8(typed)
    _, text = _run_typing_frame(actions, text, focus=False)
    return text


@pytest.mark.parametrize(
    ("mac", "shift", "expected"),
    [
        (True, False, "Cmd+S"),
        (True, True, "Cmd+Shift+S"),
        (False, False, "Ctrl+S"),
        (False, True, "Ctrl+Shift+S"),
    ],
)
def test_shortcut_label_names_the_platform_command_key(imgui_context, mac, shift, expected):
    """The text beside a menu item names the key that works on this platform."""
    # Arrange
    imgui.get_io().config_mac_osx_behaviors = mac

    # Act
    label = Shortcut(imgui.Key.s, shift=shift).label

    # Assert
    assert label == expected


def test_get_shortcut_actions_cmd_key_on_mac_returns_action(press_command_key, save):
    """The backend reports Cmd as the Super key; ImGui's macOS swap makes it the command key."""
    # Arrange
    _run_frame([save])
    press_command_key(imgui.Key.s)

    # Act
    pressed = _run_frame([save])

    # Assert
    assert pressed == [save]


def test_get_shortcut_actions_ctrl_key_on_mac_returns_nothing(press_command_key, save):
    """On a Mac, Ctrl+S is not Save."""
    # Arrange
    _run_frame([save])
    io = imgui.get_io()
    for key in (imgui.Key.left_ctrl, imgui.Key.mod_ctrl, imgui.Key.s):
        io.add_key_event(key, True)

    # Act
    pressed = _run_frame([save])

    # Assert
    assert pressed == []


def test_get_shortcut_actions_ctrl_key_off_mac_returns_action(imgui_context, save):
    """Without the macOS swap the command key is Ctrl."""
    # Arrange
    io = imgui.get_io()
    io.config_mac_osx_behaviors = False
    _run_frame([save])
    for key in (imgui.Key.left_ctrl, imgui.Key.mod_ctrl, imgui.Key.s):
        io.add_key_event(key, True)

    # Act
    pressed = _run_frame([save])

    # Assert
    assert pressed == [save]


def test_get_shortcut_actions_held_keys_return_action_once(press_command_key, save):
    """Holding the keys down must not run the action again every frame."""
    # Arrange
    _run_frame([save])
    press_command_key(imgui.Key.s)
    _run_frame([save])

    # Act
    held = _run_frame([save])

    # Assert
    assert held == []


def test_get_shortcut_actions_disabled_action_ignores_its_keys(press_command_key):
    """Keys can't do what the greyed-out menu item wouldn't."""
    # Arrange
    disabled = MenuAction("Save", Shortcut(imgui.Key.s), mock.Mock(), enabled=False)
    _run_frame([disabled])
    press_command_key(imgui.Key.s)

    # Act
    pressed = _run_frame([disabled])

    # Assert
    assert pressed == []


def test_get_shortcut_actions_shift_picks_only_the_shifted_action(
    press_command_key, save, save_as
):
    """Cmd+Shift+S is Save As alone; it must not also Save."""
    # Arrange
    _run_frame([save, save_as])
    press_command_key(imgui.Key.s, shift=True)

    # Act
    pressed = _run_frame([save, save_as])

    # Assert
    assert pressed == [save_as]


def test_get_shortcut_actions_undo_keys_while_typing_stay_with_the_text_field(
    press_command_key, undo
):
    """Cmd+Z in an active text field undoes the typing and nothing else."""
    # Arrange
    typed = _type_in_field([undo], "d")
    press_command_key(imgui.Key.z)

    # Act
    pressed, text = _run_typing_frame([undo], typed, focus=False)

    # Assert
    assert typed == "d"
    assert text != "d"
    assert pressed == []


def test_get_shortcut_actions_save_keys_while_typing_return_action(press_command_key, save):
    """A text field has no use for Cmd+S, so Save still works while typing."""
    # Arrange
    typed = _type_in_field([save], "d")
    press_command_key(imgui.Key.s)

    # Act
    pressed, text = _run_typing_frame([save], typed, focus=False)

    # Assert
    assert pressed == [save]
    assert text == "d"


def test_draw_action_menu_shows_each_item_with_its_keys_and_enabled_state(mock_imgui, save):
    # Arrange
    disabled = MenuAction("Undo", Shortcut(imgui.Key.z), mock.Mock(), enabled=False)

    # Act
    draw_action_menu("File", [save, disabled])

    # Assert
    mock_imgui.begin_menu.assert_called_once_with("File")
    assert mock_imgui.menu_item_simple.call_args_list == [
        mock.call("Save", "Cmd+S", enabled=True),
        mock.call("Undo", "Cmd+Z", enabled=False),
    ]
    mock_imgui.end_menu.assert_called_once_with()


def test_draw_action_menu_returns_clicked_item_without_running_it(mock_imgui, save, save_as):
    """The caller decides when a picked action runs (Studio runs Undo after its panels)."""
    # Arrange
    mock_imgui.menu_item_simple.side_effect = [False, True]

    # Act
    picked = draw_action_menu("File", [save, save_as])

    # Assert
    assert picked == [save_as]
    save_as.run.assert_not_called()


def test_draw_action_menu_closed_menu_draws_no_items(mock_imgui, save):
    """A closed menu must not call end_menu: ImGui asserts on an unmatched end."""
    # Arrange
    mock_imgui.begin_menu.return_value = False

    # Act
    picked = draw_action_menu("File", [save])

    # Assert
    assert picked == []
    mock_imgui.menu_item_simple.assert_not_called()
    mock_imgui.end_menu.assert_not_called()


def test_draw_action_menu_sets_tooltip_only_for_items_that_have_one(mock_imgui, save):
    # Arrange
    undo = MenuAction("Undo", Shortcut(imgui.Key.z), mock.Mock(), tooltip="Take it back.")

    # Act
    draw_action_menu("Edit", [save, undo])

    # Assert
    mock_imgui.set_item_tooltip.assert_called_once_with("Take it back.")
