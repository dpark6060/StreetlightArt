"""Studio panel rows: master-aware reads and writes around the shared widgets.

``draw_field`` reads a field from every target of a section, shows the shared
value (or the first value marked "mixed" when a master's pools disagree) with
the matching control from ``gpu.ui.widgets``, and on edit writes the new value
to every target. ``revert_section`` copies a section's fields back from the same
section built over an earlier copy of the config.
"""

import copy
import typing as t

from imgui_bundle import imgui

from ..config.ui_meta import UiMeta
from .studio_spec import Field, Section, get_value, set_value
from .ui.widgets import draw_widget


def draw_field(section: Section, field: Field, vibe_on: bool = False) -> bool:
    """Draw one field's control and apply edits to every target.

    Args:
        section (Section): Section owning the targets.
        field (Field): Field to draw.
        vibe_on (bool): Gray it out if it does nothing while a vibe is on.

    Returns:
        bool: True if the value changed this frame.
    """
    if not section.targets:
        return False
    values, mixed = read_values(section, field)
    widget_value = values[0]
    if field.attr_max:
        widget_value = (values[0], get_value(section.targets[0], field.attr_max))
    label = f"{field.label} (mixed)" if mixed else field.label
    meta = _get_meta(field, values, mixed)

    imgui.push_id(f"{section.title}.{field.attr}")
    changed, new = draw_widget(field.control, label, widget_value, meta, vibe_on)
    imgui.pop_id()

    if changed:
        apply_edit(section, field, new)
    return changed


def read_values(section: Section, field: Field) -> t.Tuple[t.List[t.Any], bool]:
    """Each target's value for a field, and whether they differ.

    Args:
        section (Section): Section owning the targets.
        field (Field): Field to read (the min attribute for range controls).

    Returns:
        tuple[list, bool]: (values in target order, True if not all equal).
    """
    values = [get_value(target, field.attr) for target in section.targets]
    if field.attr_max:
        pairs = [(v, get_value(target, field.attr_max)) for v, target in zip(values, section.targets)]
        return values, any(repr(p) != repr(pairs[0]) for p in pairs[1:])
    return values, any(repr(v) != repr(values[0]) for v in values[1:])


def apply_edit(section: Section, field: Field, new: t.Any) -> None:
    """Write an edited value to every target, touching only this field.

    Args:
        section (Section): Section owning the targets (a master has several).
        field (Field): The edited field.
        new: New value; a (min, max) pair for range controls.
    """
    for target in section.targets:
        if field.control in ("range", "kelvin_range"):
            set_value(target, field.attr, new[0])
            set_value(target, field.attr_max, new[1])
        else:
            set_value(target, field.attr, new)


def revert_section(section: Section, saved: Section) -> t.List[str]:
    """Copy every field of a section back from saved's targets onto its own.

    Args:
        section (Section): Section over the working config.
        saved (Section): The same section built over an earlier copy of the
            config (targets in the same order).

    Returns:
        list[str]: The work tag of each field that changed on any target.
    """
    pairs = list(zip(section.targets, saved.targets, strict=True))
    works = []
    for field in section.fields:
        attrs = [attr for attr in (field.attr, field.attr_max) if attr]
        changed = [_restore_value(target, old, attr) for target, old in pairs for attr in attrs]
        if any(changed):
            works.append(field.work)
    return works


def _restore_value(target: t.Any, saved: t.Any, attr: str) -> bool:
    """Copy one attribute back from saved onto target; True if it differed."""
    value = get_value(saved, attr)
    if get_value(target, attr) == value:
        return False
    set_value(target, attr, copy.deepcopy(value))
    return True


def _get_meta(field: Field, values: t.List[t.Any], mixed: bool) -> UiMeta:
    """The widget metadata for a field; when pools differ, the tooltip lists each."""
    tooltip = field.tooltip
    if mixed:
        per_pool = "\n".join(f"  pool {i}: {_describe(v)}" for i, v in enumerate(values))
        tooltip += (
            f"\n\nPools differ:\n{per_pool}\nEditing sets all pools to the new value."
        )
    return UiMeta(
        field.label, tooltip, field.lo, field.hi, field.work, field.unit, field.fmt,
        field.control, field.options, field.vibe_note,
    )


def _describe(value: t.Any) -> str:
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)
