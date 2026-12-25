"""Draw any config dataclass as editor rows, from each field's ``ui`` metadata.

The field's type picks the control (``get_control``) unless ``UiMeta.control``
overrides it. Edits write straight onto the object being inspected, and
``draw_inspector`` returns the work tag of every edit so the caller can redo
the right amount of work. ``revert_inspector`` puts back every field the
inspector draws from an earlier copy of the object. Nothing here knows which
app is drawing.
"""

import copy
import dataclasses
import typing as t

from imgui_bundle import imgui

from ...config.schema import FloatRange, KelvinRange
from ...config.ui_meta import HIDDEN, UiMeta
from .widgets import draw_widget

# Controls that aren't widgets: a nested dataclass, a dict of dataclasses (one
# group per key), and a field with no ui metadata (shown read-only).
GROUP = "group"
DICT_GROUPS = "dict_groups"
NO_META = "no_meta"

# Exact types only: bool is not drawn as an int, nor KelvinRange as a FloatRange.
_CONTROL_BY_TYPE: dict[type, str] = {
    float: "slider",
    int: "int",
    bool: "checkbox",
    FloatRange: "range",
    KelvinRange: "kelvin_range",
}


@dataclasses.dataclass(frozen=True)
class InspectorRow:
    """One field of a dataclass and the control that draws it.

    Attributes:
        name: Field name.
        control: Widget kind, or GROUP, DICT_GROUPS, NO_META, or HIDDEN.
        meta: The field's ui metadata; None for NO_META.
    """

    name: str
    control: str
    meta: UiMeta | None


def get_control(field_type: t.Any, meta: UiMeta | None) -> str:
    """The control for a field: the metadata's override, else one chosen from the type.

    Args:
        field_type: The field's resolved type annotation.
        meta: The field's ui metadata, or None when it has none.

    Returns:
        A widget kind (see ``widgets.CONTROLS``), GROUP, DICT_GROUPS, NO_META, or
        HIDDEN.

    Raises:
        ValueError: The type has no default control and the metadata names none.
    """
    if meta is None:
        return NO_META
    if meta.control:
        return meta.control
    if field_type in _CONTROL_BY_TYPE:
        return _CONTROL_BY_TYPE[field_type]
    if field_type is str and meta.options:
        return "combo"
    if dataclasses.is_dataclass(field_type):
        return GROUP
    if _is_dict_of_dataclasses(field_type):
        return DICT_GROUPS
    raise ValueError(
        f"No control for {meta.label!r} of type {field_type!r}; "
        "set control= in its ui() metadata"
    )


def _is_dict_of_dataclasses(field_type: t.Any) -> bool:
    """True for a ``Dict[str, SomeDataclass]`` annotation."""
    if t.get_origin(field_type) is not dict:
        return False
    return dataclasses.is_dataclass(t.get_args(field_type)[1])


def get_inspector_rows(cls: type) -> list[InspectorRow]:
    """Every field of a dataclass type, in declaration order, with its control.

    Raises:
        ValueError: A field's type has no control (see ``get_control``).
    """
    hints = t.get_type_hints(cls)
    rows = []
    for f in dataclasses.fields(cls):
        meta = f.metadata.get("ui")
        rows.append(InspectorRow(f.name, get_control(hints[f.name], meta), meta))
    return rows


def to_widget_value(value: t.Any) -> t.Any:
    """A field value as its widget takes it: a range becomes a (lo, hi) pair."""
    if isinstance(value, FloatRange):
        return (value.lo, value.hi)
    return value


def set_field_value(obj: t.Any, name: str, new: t.Any) -> None:
    """Write a widget's new value onto a field of obj.

    Ranges are frozen, so a (lo, hi) pair replaces the field with a new range of
    the field's own type (a KelvinRange stays a KelvinRange).
    """
    old = getattr(obj, name)
    if isinstance(old, FloatRange):
        new = type(old)(*new)
    setattr(obj, name, new)


def draw_inspector(obj: t.Any, imgui_id: str, vibe_on: bool = False) -> list[str]:
    """Draw every field of a dataclass instance and apply edits to it.

    Args:
        obj: Dataclass instance, edited in place.
        imgui_id: ImGui ID scope, unique among inspectors in the same window.
        vibe_on: Gray out the fields that do nothing while a vibe is on.

    Returns:
        The work tag of each field edited this frame; empty when nothing changed.
    """
    works: list[str] = []
    imgui.push_id(imgui_id)
    for row in get_inspector_rows(type(obj)):
        draw = _DRAW_BY_CONTROL.get(row.control, _draw_value)
        works += draw(obj, row, vibe_on)
    imgui.pop_id()
    return works


# ---------------------------------------------------------------------------
# Row drawers: each returns the work tags of its edits
# ---------------------------------------------------------------------------


def _draw_value(obj: t.Any, row: InspectorRow, vibe_on: bool) -> list[str]:
    """One widget row."""
    imgui.push_id(row.name)
    value = to_widget_value(getattr(obj, row.name))
    changed, new = draw_widget(row.control, row.meta.label, value, row.meta, vibe_on)
    imgui.pop_id()
    if not changed:
        return []
    set_field_value(obj, row.name, new)
    return [row.meta.work]


def _draw_hidden(obj: t.Any, row: InspectorRow, vibe_on: bool) -> list[str]:
    """Nothing: the field is edited somewhere else."""
    return []


def _draw_no_meta(obj: t.Any, row: InspectorRow, vibe_on: bool) -> list[str]:
    """The value, read-only, flagged as missing its metadata."""
    imgui.text_disabled(f"{row.name} = {getattr(obj, row.name)!r} (no ui metadata)")
    return []


def _draw_group(obj: t.Any, row: InspectorRow, vibe_on: bool) -> list[str]:
    """A nested dataclass as a collapsible group."""
    is_open = imgui.tree_node(f"{row.meta.label}###{row.name}")
    imgui.set_item_tooltip(row.meta.tooltip)
    if not is_open:
        return []
    works = draw_inspector(getattr(obj, row.name), row.name, vibe_on)
    imgui.tree_pop()
    return works


def _draw_dict_groups(obj: t.Any, row: InspectorRow, vibe_on: bool) -> list[str]:
    """A dict of dataclasses as one collapsible group per key."""
    works: list[str] = []
    imgui.separator_text(row.meta.label)
    imgui.push_id(row.name)
    for key, value in getattr(obj, row.name).items():
        if imgui.tree_node(key):
            works += draw_inspector(value, key, vibe_on)
            imgui.tree_pop()
    imgui.pop_id()
    return works


_DRAW_BY_CONTROL: dict[str, t.Callable[[t.Any, InspectorRow, bool], list[str]]] = {
    HIDDEN: _draw_hidden,
    NO_META: _draw_no_meta,
    GROUP: _draw_group,
    DICT_GROUPS: _draw_dict_groups,
}


def revert_inspector(obj: t.Any, saved: t.Any) -> list[str]:
    """Copy every field the inspector draws back from an earlier copy of obj.

    Args:
        obj: Dataclass instance, edited in place.
        saved: The same object as it was earlier (same type).

    Returns:
        The work tag of each field whose value changed.
    """
    works: list[str] = []
    for row in get_inspector_rows(type(obj)):
        revert = _REVERT_BY_CONTROL.get(row.control, _revert_value)
        works += revert(obj, saved, row)
    return works


# ---------------------------------------------------------------------------
# Row reverters: each returns the work tags of the values it changed
# ---------------------------------------------------------------------------


def _revert_value(obj: t.Any, saved: t.Any, row: InspectorRow) -> list[str]:
    """One widget row's value."""
    value = getattr(saved, row.name)
    if getattr(obj, row.name) == value:
        return []
    setattr(obj, row.name, copy.deepcopy(value))
    return [row.meta.work]


def _revert_nothing(obj: t.Any, saved: t.Any, row: InspectorRow) -> list[str]:
    """Nothing: the inspector doesn't edit this field."""
    return []


def _revert_group(obj: t.Any, saved: t.Any, row: InspectorRow) -> list[str]:
    """Every field of a nested dataclass."""
    return revert_inspector(getattr(obj, row.name), getattr(saved, row.name))


def _revert_dict_groups(obj: t.Any, saved: t.Any, row: InspectorRow) -> list[str]:
    """Every field of each dataclass in a dict, matched by key."""
    saved_values = getattr(saved, row.name)
    works: list[str] = []
    for key, value in getattr(obj, row.name).items():
        works += revert_inspector(value, saved_values[key])
    return works


_REVERT_BY_CONTROL: dict[str, t.Callable[[t.Any, t.Any, InspectorRow], list[str]]] = {
    HIDDEN: _revert_nothing,
    NO_META: _revert_nothing,
    GROUP: _revert_group,
    DICT_GROUPS: _revert_dict_groups,
}
