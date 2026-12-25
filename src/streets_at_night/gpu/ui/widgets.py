"""Dear ImGui controls for one config value, shared by every editor.

``draw_widget(control, label, value, meta)`` draws one control and its tooltip
and returns ``(changed, new value)``. Range controls take and return a
``(lo, hi)`` pair. Sliders report changes while dragging; ctrl/cmd+click a
slider to type a value (applied on Enter).

The caller pushes a unique ImGui ID per field. A control's own ID ignores the
visible label, so a label that changes between frames (e.g. "(mixed)") doesn't
drop a drag in progress.
"""

import typing as t

from imgui_bundle import imgui

from ...config.ui_meta import UiMeta
from ...utils.colors import hex_to_rgb, kelvin_to_rgb

# Width of a progress bar, in text heights.
_PROGRESS_WIDTH: float = 10.0
# Its fill: dark enough to read white text on.
_PROGRESS_COLOR = imgui.ImVec4(0.65, 0.38, 0.05, 1.0)


def draw_widget(
    control: str, label: str, value: t.Any, meta: UiMeta, vibe_on: bool = False
) -> tuple[bool, t.Any]:
    """Draw one control, with the metadata's tooltip over the whole row.

    A field that does nothing while a vibe is on (``meta.vibe_note``) is grayed
    out then, and its tooltip says where to go instead.

    Args:
        control: Control kind, a key of ``CONTROLS``.
        label: Visible label; the metadata's unit is appended.
        value: Current value; a (lo, hi) pair for range controls.
        meta: Slider range, format, combo options, unit and tooltip.
        vibe_on: A vibe draws the picture.

    Returns:
        Whether the value changed this frame, and the new value.

    Raises:
        KeyError: ``control`` is not a known control kind.
    """
    draw = CONTROLS[control]
    text = f"{label} ({meta.unit})" if meta.unit else label
    is_locked = vibe_on and bool(meta.vibe_note)
    # The group stays enabled around the grayed-out control, which has no tooltip.
    imgui.begin_group()
    imgui.begin_disabled(is_locked)
    changed, new = draw(f"{text}###{control}", value, meta)
    imgui.end_disabled()
    imgui.end_group()
    imgui.set_item_tooltip(
        f"{meta.tooltip}\n\nNo effect with a vibe on. {meta.vibe_note}" if is_locked else meta.tooltip)
    return changed, new


def draw_progress(done: int = 0, total: int = 0) -> None:
    """Draw a progress bar one text line high.

    Args:
        done: Steps finished, written on the bar with the total.
        total: Steps in all; 0 when unknown, which draws a block sliding along
            the bar instead.
    """
    size = (_PROGRESS_WIDTH * imgui.get_font_size(), imgui.get_text_line_height())
    imgui.push_style_var(imgui.StyleVar_.frame_padding, (0.0, 0.0))
    imgui.push_style_color(imgui.Col_.plot_histogram, _PROGRESS_COLOR)
    if total > 0:
        imgui.progress_bar(done / total, size, f"{done}/{total}")
    else:
        imgui.progress_bar(-imgui.get_time(), size, "")
    imgui.pop_style_color()
    imgui.pop_style_var()


# ---------------------------------------------------------------------------
# Controls: each returns (changed, new value)
# ---------------------------------------------------------------------------


def _widen(meta: UiMeta, *values: float) -> tuple[float, float]:
    """Slider range widened so a value outside the default range isn't clamped."""
    return min(meta.lo, *values), max(meta.hi, *values)


def _slider(label: str, value: float, meta: UiMeta) -> tuple[bool, float]:
    lo, hi = _widen(meta, value)
    return imgui.slider_float(label, float(value), lo, hi, meta.fmt)


def _int(label: str, value: int, meta: UiMeta) -> tuple[bool, int]:
    lo, hi = _widen(meta, value)
    return imgui.slider_int(label, int(value), int(lo), int(hi))


def _range(
    label: str, value: tuple[float, float], meta: UiMeta
) -> tuple[bool, tuple[float, float]]:
    vmin, vmax = value
    lo, hi = _widen(meta, vmin, vmax)
    changed, new_min, new_max = imgui.drag_float_range2(
        label,
        float(vmin),
        float(vmax),
        (hi - lo) / 400.0,
        lo,
        hi,
        "min " + meta.fmt,
        "max " + meta.fmt,
    )
    return changed, (new_min, new_max)


def _swatch(kelvin: float) -> None:
    r, g, b = kelvin_to_rgb(kelvin)
    imgui.same_line()
    imgui.color_button(
        f"##k{kelvin}",
        imgui.ImVec4(r / 255, g / 255, b / 255, 1.0),
        0,
        imgui.ImVec2(18, 18),
    )


def _kelvin(label: str, value: float, meta: UiMeta) -> tuple[bool, float]:
    changed, new = _slider(label, value, meta)
    _swatch(new)
    return changed, new


def _kelvin_range(
    label: str, value: tuple[float, float], meta: UiMeta
) -> tuple[bool, tuple[float, float]]:
    changed, (lo, hi) = _range(label, value, meta)
    _swatch(lo)
    _swatch(hi)
    return changed, (lo, hi)


def _to_floats(value: t.Any) -> list[float]:
    rgb = hex_to_rgb(value) if isinstance(value, str) else value
    return [c / 255.0 for c in rgb]


def _from_floats(floats: t.Sequence[float], like: t.Any) -> t.Any:
    rgb = tuple(int(round(min(max(c, 0.0), 1.0) * 255)) for c in floats[:3])
    if isinstance(like, str):
        return "#{:02X}{:02X}{:02X}".format(*rgb)
    return rgb


def _color(label: str, value: t.Any, meta: UiMeta) -> tuple[bool, t.Any]:
    changed, floats = imgui.color_edit3(label, _to_floats(value))
    return changed, _from_floats(floats, value)


def _combo(label: str, value: str, meta: UiMeta) -> tuple[bool, str]:
    changed, new = False, value
    if imgui.begin_combo(label, str(value)):
        for option in meta.options:
            if imgui.selectable(option, option == value)[0] and option != value:
                changed, new = True, option
        imgui.end_combo()
    return changed, new


def _checkbox(label: str, value: bool, meta: UiMeta) -> tuple[bool, bool]:
    return imgui.checkbox(label, bool(value))


def _palette(label: str, value: t.Any, meta: UiMeta) -> tuple[bool, t.Any]:
    """Editable list of (color, weight) rows, plus add/remove."""
    colors = [list(entry) for entry in value.colors]
    changed = False
    if imgui.tree_node(label):
        remove = None
        for i, (hex_color, weight) in enumerate(colors):
            imgui.push_id(i)
            edited, floats = imgui.color_edit3(
                "##c", _to_floats(hex_color), imgui.ColorEditFlags_.no_inputs.value
            )
            if edited:
                colors[i][0] = _from_floats(floats, hex_color)
                changed = True
            imgui.same_line()
            imgui.set_next_item_width(140)
            edited, new_weight = imgui.slider_float(
                "weight", float(weight), 0.0, 1.0, "%.2f"
            )
            if edited:
                colors[i][1] = new_weight
                changed = True
            imgui.same_line()
            if imgui.small_button("x") and len(colors) > 1:
                remove = i
            imgui.pop_id()
        if remove is not None:
            colors.pop(remove)
            changed = True
        if imgui.small_button("+ add color"):
            colors.append(["#FFFFFF", 0.1])
            changed = True
        imgui.tree_pop()
    if changed:
        new = type(value)(colors=[tuple(entry) for entry in colors])
        return True, new
    return False, value


CONTROLS: dict[str, t.Callable[[str, t.Any, UiMeta], tuple[bool, t.Any]]] = {
    "slider": _slider,
    "int": _int,
    "range": _range,
    "kelvin": _kelvin,
    "kelvin_range": _kelvin_range,
    "color": _color,
    "combo": _combo,
    "checkbox": _checkbox,
    "palette": _palette,
}
