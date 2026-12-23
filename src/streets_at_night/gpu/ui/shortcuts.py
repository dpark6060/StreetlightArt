"""Menu items that also have a keyboard shortcut.

A ``MenuAction`` is defined once and drives both: ``draw_action_menu`` draws
it as a menu item with its keys shown beside it, and ``get_shortcut_actions``
reports it when those keys are pressed. Both honor ``enabled``, so the keys
can never do what the greyed-out item wouldn't.

Shortcuts use the platform's command key. Dear ImGui swaps Cmd and Ctrl on
macOS (``io.config_mac_osx_behaviors``), so its Ctrl modifier is Cmd there and
Ctrl everywhere else. A chord an active text field uses itself (Cmd+Z, Cmd+A,
...) stays with the field: ImGui routes it there ahead of a global shortcut.
Knows nothing about the app using it.
"""

import typing as t
from dataclasses import dataclass

from imgui_bundle import imgui


@dataclass(frozen=True)
class Shortcut:
    """A key pressed with the command key (Cmd on macOS, Ctrl elsewhere).

    Attributes:
        key: The letter or other key.
        shift: True when Shift is held too.
    """

    key: imgui.Key
    shift: bool = False

    @property
    def chord(self) -> int:
        """The Dear ImGui key chord."""
        chord = imgui.Key.mod_ctrl | self.key
        if self.shift:
            chord |= imgui.Key.mod_shift
        return chord

    @property
    def label(self) -> str:
        """The keys as shown beside the menu item, e.g. "Cmd+Shift+S"."""
        parts = ["Cmd" if imgui.get_io().config_mac_osx_behaviors else "Ctrl"]
        if self.shift:
            parts.append("Shift")
        parts.append(imgui.get_key_name(self.key))
        return "+".join(parts)


@dataclass(frozen=True)
class MenuAction:
    """One menu item and the shortcut that does the same thing.

    Attributes:
        label: Menu item text.
        shortcut: Keys that run the action.
        run: What picking the item or pressing the keys does.
        enabled: False greys the item out and turns its keys off.
        tooltip: Hover text for the item; empty for none.
    """

    label: str
    shortcut: Shortcut
    run: t.Callable[[], None]
    enabled: bool = True
    tooltip: str = ""


def draw_action_menu(title: str, actions: list[MenuAction]) -> list[MenuAction]:
    """Draw a menu of actions; call between begin/end_main_menu_bar.

    Args:
        title: The menu's name in the bar.
        actions: Its items, top to bottom.

    Returns:
        The actions picked this frame.
    """
    if not imgui.begin_menu(title):
        return []
    picked = []
    for action in actions:
        if imgui.menu_item_simple(
            action.label, action.shortcut.label, enabled=action.enabled
        ):
            picked.append(action)
        if action.tooltip:
            imgui.set_item_tooltip(action.tooltip)
    imgui.end_menu()
    return picked


def get_shortcut_actions(actions: list[MenuAction]) -> list[MenuAction]:
    """The enabled actions whose keys were pressed this frame.

    Call once every frame with every action: ImGui gives a chord to whoever
    claimed it on the frame before, so a shortcut first asked about on the
    frame its keys go down never fires.

    Args:
        actions: Every action with a shortcut, enabled or not.

    Returns:
        The actions to run.
    """
    pressed = []
    for action in actions:
        # Asked for disabled actions too: the claim must already be in place
        # on the frame an action becomes enabled.
        is_pressed = imgui.shortcut(action.shortcut.chord, imgui.InputFlags_.route_global)
        if is_pressed and action.enabled:
            pressed.append(action)
    return pressed
