"""Menu entries that open settings panels: where each sits, how it draws and reverts.

An entry names its menu path and label, and carries the functions that draw
the panel's contents for a config and put the panel's values back from an
earlier copy of the config (each returning the work tag of every change).
Apps build their own entry lists; this module only offers the entry type and
builders for panels drawn by the generic inspector.
"""

import functools
import typing as t
from dataclasses import dataclass

from ...config.schema import SceneConfig
from .inspector import draw_inspector, revert_inspector


@dataclass(frozen=True)
class PanelEntry:
    """One menu item that opens a settings panel.

    Attributes:
        menu_path: Nested menus leading to the item, outermost first.
        label: Item label.
        draw: Draws the panel's contents for a config and returns the work
            tag of each edit made this frame.
        revert: ``revert(config, saved)`` copies every value the panel shows
            from saved (an earlier copy of the config) back into config and
            returns the work tag of each value that changed.
    """

    menu_path: tuple[str, ...]
    label: str
    draw: t.Callable[[SceneConfig], list[str]]
    revert: t.Callable[[SceneConfig, SceneConfig], list[str]]

    @property
    def path(self) -> tuple[str, ...]:
        """Menu path plus label; identifies the entry from one frame to the next."""
        return (*self.menu_path, self.label)


def inspector_entry(
    menu_path: tuple[str, ...],
    label: str,
    get_target: t.Callable[[SceneConfig], t.Any],
    vibe_on: bool = False,
) -> PanelEntry:
    """An entry whose panel is the inspector over one config dataclass.

    Args:
        menu_path: Menus leading to the item.
        label: Item label.
        get_target: Finds the dataclass instance to edit in a config.
        vibe_on: Gray out the fields that do nothing while a vibe is on.

    Returns:
        The entry.
    """
    imgui_id = "/".join((*menu_path, label))
    return PanelEntry(
        menu_path,
        label,
        functools.partial(_draw_target, get_target, imgui_id, vibe_on),
        functools.partial(_revert_target, get_target),
    )


def entries_for_dict(
    menu_path: tuple[str, ...],
    get_dict: t.Callable[[SceneConfig], dict[str, t.Any]],
    config: SceneConfig,
    vibe_on: bool = False,
) -> list[PanelEntry]:
    """One inspector entry per key of a config dict, labeled from the key.

    Example: key ``"commercial_highrise"`` gives the label "Commercial highrise".

    Args:
        menu_path: Menu path shared by every entry.
        get_dict: Returns the dict from a config.
        config: Config whose keys become entries.
        vibe_on: Gray out the fields that do nothing while a vibe is on.

    Returns:
        Entries in the dict's key order. Each target is looked up by key in
        whatever config the entry is later drawn with.
    """
    return [
        inspector_entry(
            menu_path,
            key.replace("_", " ").capitalize(),
            functools.partial(_get_dict_item, get_dict, key),
            vibe_on,
        )
        for key in get_dict(config)
    ]


def _draw_target(
    get_target: t.Callable[[SceneConfig], t.Any], imgui_id: str, vibe_on: bool,
    config: SceneConfig,
) -> list[str]:
    """The inspector over the target found in config."""
    return draw_inspector(get_target(config), imgui_id, vibe_on)


def _revert_target(
    get_target: t.Callable[[SceneConfig], t.Any], config: SceneConfig, saved: SceneConfig
) -> list[str]:
    """The inspector's fields on the target in config, copied back from saved's target."""
    return revert_inspector(get_target(config), get_target(saved))


def _get_dict_item(
    get_dict: t.Callable[[SceneConfig], dict[str, t.Any]], key: str, config: SceneConfig
) -> t.Any:
    """The value under key in the dict that get_dict finds in config."""
    return get_dict(config)[key]
