"""Settings menus and their popout panel windows, remembering which are open.

``PopoutManager.draw_menus`` draws the entries as nested menus inside the app's
open main menu bar (so the app can put its own File / View menus around them).
Picking an item toggles its panel. ``draw_windows`` draws every open panel as
its own window with a close button and a Revert button; several can be open at
once, and with ImGui docking on they can be docked together. Opening a panel
keeps a copy of the config, and Revert puts the panel's values back to that
copy. Knows nothing about the app using it.
"""

import copy
from dataclasses import dataclass, field

from imgui_bundle import imgui

from ...config.schema import SceneConfig
from .registry import PanelEntry

_POPOUT_WIDTH: float = 440.0
# Width kept for labels to the right of each control.
_LABEL_WIDTH: float = 190.0
# Each popout first opens this much lower and further left than the one
# before it, so popouts opened together don't hide each other.
_CASCADE_PX: float = 28.0
_REVERT_TIP: str = "Put this panel's values back to what they were when it was opened."


@dataclass
class MenuNode:
    """One menu level: submenus by name, then the entries at this level.

    Attributes:
        submenus: Child menus in first-seen order.
        entries: Items at this level in entry order.
    """

    submenus: dict[str, "MenuNode"] = field(default_factory=dict)
    entries: list[PanelEntry] = field(default_factory=list)


def build_menu_tree(entries: list[PanelEntry]) -> MenuNode:
    """Nest entries into menus by their menu paths.

    Args:
        entries: Panel entries in menu order.

    Returns:
        The root level (the menu bar itself).
    """
    root = MenuNode()
    for entry in entries:
        node = root
        for name in entry.menu_path:
            node = node.submenus.setdefault(name, MenuNode())
        node.entries.append(entry)
    return root


class PopoutManager:
    """The settings menus and panel windows, remembering which panels are open."""

    def __init__(self) -> None:
        """Start with no panels open."""
        # PanelEntry.path of each open panel -> copy of the config when it opened.
        self._open: dict[tuple[str, ...], SceneConfig] = {}

    def draw_menus(self, entries: list[PanelEntry], config: SceneConfig) -> None:
        """Draw the entries' menus; call between begin/end_main_menu_bar.

        Args:
            entries: This frame's panel entries.
            config: Config the panels edit; a panel opened now keeps a copy.
        """
        self._draw_menu(build_menu_tree(entries), config)

    def draw_windows(self, entries: list[PanelEntry], config: SceneConfig) -> list[str]:
        """Draw every open panel, applying its edits to config.

        Args:
            entries: This frame's panel entries.
            config: Config the panels edit.

        Returns:
            The work tag of each edit made this frame.
        """
        works: list[str] = []
        open_entries = [entry for entry in entries if entry.path in self._open]
        for slot, entry in enumerate(open_entries):
            works += self._draw_popout(entry, config, slot)
        return works

    def is_open(self, entry: PanelEntry) -> bool:
        """True while an entry's panel is open."""
        return entry.path in self._open

    def close_all(self) -> None:
        """Close every open panel."""
        self._open.clear()

    def _draw_menu(self, node: MenuNode, config: SceneConfig) -> None:
        """One menu level's submenus, then its items (checked when open)."""
        for name, submenu in node.submenus.items():
            if imgui.begin_menu(name):
                self._draw_menu(submenu, config)
                imgui.end_menu()
        for entry in node.entries:
            if imgui.menu_item_simple(entry.label, selected=entry.path in self._open):
                self._toggle(entry.path, config)

    def _toggle(self, path: tuple[str, ...], config: SceneConfig) -> None:
        """Close an open panel, or open it with a copy of the config to revert to."""
        if path in self._open:
            del self._open[path]
            return
        self._open[path] = copy.deepcopy(config)

    def _draw_popout(
        self, entry: PanelEntry, config: SceneConfig, slot: int
    ) -> list[str]:
        """One entry's window; its close button closes the panel.

        Args:
            entry: The open entry.
            config: Config the panel edits.
            slot: Position among this frame's open panels, for first placement.

        Returns:
            The work tag of each edit made in the window.
        """
        title = " > ".join(entry.path)
        viewport = imgui.get_main_viewport()
        right = viewport.work_pos.x + viewport.work_size.x
        offset = 10 + slot * _CASCADE_PX
        x = right - _POPOUT_WIDTH - offset
        y = viewport.work_pos.y + offset
        imgui.set_next_window_pos((x, y), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((_POPOUT_WIDTH, 0), imgui.Cond_.first_use_ever)
        expanded, keep_open = imgui.begin(title, True)
        works: list[str] = []
        if expanded:
            works = self._draw_panel(entry, config)
        imgui.end()
        if not keep_open:
            del self._open[entry.path]
        return works

    def _draw_panel(self, entry: PanelEntry, config: SceneConfig) -> list[str]:
        """An open panel's contents: its Revert button, then the entry's rows.

        Returns:
            The work tag of each value the panel changed.
        """
        works: list[str] = []
        if imgui.button("Revert"):
            works += entry.revert(config, self._open[entry.path])
        imgui.set_item_tooltip(_REVERT_TIP)
        imgui.separator()
        imgui.push_item_width(-_LABEL_WIDTH)
        works += entry.draw(config)
        imgui.pop_item_width()
        return works
