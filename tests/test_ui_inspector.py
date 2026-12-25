# Radical
"""Tests for the reflective config inspector: control choice, edits, drawing rules, revert."""

import copy
import dataclasses
import typing as t
from unittest import mock

import pytest

from streets_at_night.config.schema import (
    FloatRange,
    KelvinRange,
    WindowConfig,
    WindowStyle,
)
from streets_at_night.config.ui_meta import HIDDEN, WINDOWS, UiMeta, ui
from streets_at_night.gpu.ui.inspector import (
    DICT_GROUPS,
    GROUP,
    NO_META,
    draw_inspector,
    get_control,
    revert_inspector,
    set_field_value,
    to_widget_value,
)

_META: UiMeta = ui("Label", "What it does.")["ui"]
_COMBO_META: UiMeta = ui("Label", "What it does.", options=("a", "b"))["ui"]
_COLOR_META: UiMeta = ui("Label", "What it does.", control="color")["ui"]
_HIDDEN_META: UiMeta = ui("Label", "What it does.", control=HIDDEN)["ui"]


@dataclasses.dataclass
class _Inner:
    """A nested config section."""

    value: float = dataclasses.field(metadata=ui("Value", "What it does."))


@dataclasses.dataclass
class _PartlyAnnotated:
    """A config section with one field missing its ui metadata."""

    scale: float = dataclasses.field(metadata=ui("Scale", "What it does."))
    count: int = 0


@dataclasses.dataclass
class _Outer:
    """A config section holding a nested section and a dict of sections."""

    inner: _Inner = dataclasses.field(metadata=ui("Inner", "What it does."))
    by_name: dict[str, _Inner] = dataclasses.field(metadata=ui("By name", "What it does."))


def _get_meta(cls: type, name: str) -> UiMeta:
    """Return the ui metadata of one dataclass field.

    Args:
        cls: Dataclass type.
        name: Field name.

    Returns:
        The field's UiMeta.
    """
    return next(f for f in dataclasses.fields(cls) if f.name == name).metadata["ui"]


def _build_widget_editing(
    target: UiMeta, new: t.Any
) -> t.Callable[..., tuple[bool, t.Any]]:
    """Build a draw_widget stand-in that edits only the row carrying target.

    Args:
        target: Metadata of the row to edit.
        new: Value that row's widget returns.

    Returns:
        A function with draw_widget's signature.
    """

    def draw(
        control: str, label: str, value: t.Any, meta: UiMeta, vibe_on: bool = False
    ) -> tuple[bool, t.Any]:
        """Report an edit for the target row, no change for every other row."""
        if meta is target:
            return True, new
        return False, value

    return draw


@pytest.fixture
def style(default_scene_config) -> WindowStyle:
    """Return the default commercial window style."""
    return default_scene_config.windows.styles["commercial"]


@pytest.mark.parametrize(
    ("field_type", "meta", "expected"),
    [
        (float, _META, "slider"),
        (int, _META, "int"),
        (bool, _META, "checkbox"),
        (FloatRange, _META, "range"),
        (KelvinRange, _META, "kelvin_range"),
        (str, _COMBO_META, "combo"),
        (str, _COLOR_META, "color"),
        (_Inner, _META, GROUP),
        (t.Dict[str, _Inner], _META, DICT_GROUPS),
        (t.Dict[str, _Inner], _HIDDEN_META, HIDDEN),
        (float, None, NO_META),
    ],
)
def test_get_control_type_and_metadata_pick_control(field_type, meta, expected):
    """The plan's type table, with the metadata's control overriding the type."""
    # Act
    control = get_control(field_type, meta)

    # Assert
    assert control == expected


@pytest.mark.parametrize("field_type", [str, t.Dict[str, float], t.List[float]])
def test_get_control_type_without_default_control_raises(field_type):
    """A field the inspector can't draw fails at the schema, not as a blank row."""
    # Act / Assert
    with pytest.raises(ValueError):
        get_control(field_type, _META)


def test_to_widget_value_range_becomes_lo_hi_pair():
    """Range widgets take plain pairs, not the frozen config type."""
    # Act
    value = to_widget_value(KelvinRange(2700.0, 5500.0))

    # Assert
    assert value == (2700.0, 5500.0)


def test_set_field_value_kelvin_pair_keeps_kelvin_range_type(style):
    """A Kelvin range edit stays a KelvinRange, so it keeps its swatches next frame."""
    # Act
    set_field_value(style, "color_temp_k", (3000.0, 4000.0))

    # Assert
    assert style.color_temp_k == KelvinRange(3000.0, 4000.0)
    assert type(style.color_temp_k) is KelvinRange


def test_set_field_value_plain_value_written_as_is(style):
    """Non-range values go straight onto the field."""
    # Act
    set_field_value(style, "lit_fraction", 0.4)

    # Assert
    assert style.lit_fraction == 0.4


def test_draw_inspector_without_input_reports_no_edits(imgui_frame, style):
    """Every window style field draws through the real ImGui API and nothing changes."""
    # Arrange
    before = dataclasses.replace(style)

    # Act
    works = draw_inspector(style, "style")

    # Assert
    assert works == []
    assert style == before


@mock.patch("streets_at_night.gpu.ui.inspector.draw_widget", autospec=True)
def test_draw_inspector_range_edit_writes_float_range_and_returns_work(
    mock_widget, imgui_frame, style
):
    """A range widget's pair lands on the config as a FloatRange, tagged with work."""
    # Arrange
    width_meta = _get_meta(WindowStyle, "width_m")
    mock_widget.side_effect = _build_widget_editing(width_meta, (1.0, 2.0))

    # Act
    works = draw_inspector(style, "style")

    # Assert
    assert style.width_m == FloatRange(1.0, 2.0)
    assert type(style.width_m) is FloatRange
    assert works == [width_meta.work]


@mock.patch("streets_at_night.gpu.ui.inspector.draw_widget", autospec=True)
def test_draw_inspector_pitch_fill_is_a_range_row_next_to_the_width(
    mock_widget, imgui_frame, style
):
    """The two widths are tuned together, so they sit together in the panel."""
    # Arrange
    fill_meta = _get_meta(WindowStyle, "pitch_fill")
    mock_widget.side_effect = _build_widget_editing(fill_meta, (0.9, 1.0))

    # Act
    works = draw_inspector(style, "style")

    # Assert
    rows = [(c.args[0], c.args[1]) for c in mock_widget.call_args_list]
    assert rows[rows.index(("range", "Window width")) + 1] == ("range", "Pitch fill")
    assert style.pitch_fill == FloatRange(0.9, 1.0)
    assert works == [WINDOWS]


@mock.patch("streets_at_night.gpu.ui.inspector.draw_widget", autospec=True)
def test_draw_inspector_hidden_field_not_drawn(
    mock_widget, imgui_frame, default_scene_config
):
    """The styles dict is edited in its own panels, so the globals panel skips it."""
    # Arrange
    windows: WindowConfig = default_scene_config.windows
    mock_widget.side_effect = _build_widget_editing(_META, None)

    # Act
    draw_inspector(windows, "windows")

    # Assert
    drawn_values = [c.args[2] for c in mock_widget.call_args_list]
    assert all(value is not windows.styles for value in drawn_values)
    assert len(drawn_values) == len(dataclasses.fields(WindowConfig)) - 1


@mock.patch("streets_at_night.gpu.ui.inspector.draw_widget", autospec=True)
def test_draw_inspector_field_without_metadata_is_read_only(mock_widget, imgui_frame):
    """A field missing ui metadata is shown but never handed to a widget to edit."""
    # Arrange
    obj = _PartlyAnnotated(scale=1.0, count=3)
    mock_widget.side_effect = _build_widget_editing(_META, None)

    # Act
    works = draw_inspector(obj, "obj")

    # Assert
    mock_widget.assert_called_once_with(
        "slider", "Scale", 1.0, _get_meta(_PartlyAnnotated, "scale"), False
    )
    assert works == []
    assert obj.count == 3


def test_revert_inspector_restores_changed_fields_with_their_work(style):
    """Only fields that differ report work, so an untouched panel's Revert redoes nothing."""
    # Arrange
    saved = copy.deepcopy(style)
    style.width_m = FloatRange(9.0, 9.5)
    style.lit_fraction = 0.9

    # Act
    works = revert_inspector(style, saved)

    # Assert
    assert style == saved
    assert sorted(works) == sorted([
        _get_meta(WindowStyle, "width_m").work,
        _get_meta(WindowStyle, "lit_fraction").work,
    ])


def test_revert_inspector_unchanged_object_reports_no_work(style):
    # Act
    works = revert_inspector(style, copy.deepcopy(style))

    # Assert
    assert works == []


def test_revert_inspector_leaves_hidden_field_alone(default_scene_config):
    """The globals panel doesn't show the styles dict, so its Revert can't undo style edits."""
    # Arrange
    windows: WindowConfig = default_scene_config.windows
    saved = copy.deepcopy(windows)
    windows.styles["commercial"].lit_fraction = 0.9

    # Act
    revert_inspector(windows, saved)

    # Assert
    assert windows.styles["commercial"].lit_fraction == 0.9


def test_revert_inspector_leaves_field_without_metadata_alone():
    """A read-only field isn't the panel's to revert."""
    # Arrange
    obj = _PartlyAnnotated(scale=1.0, count=3)
    saved = _PartlyAnnotated(scale=2.0, count=7)

    # Act
    revert_inspector(obj, saved)

    # Assert
    assert obj == _PartlyAnnotated(scale=2.0, count=3)


def test_revert_inspector_restores_nested_groups_and_dict_groups():
    """Group rows are drawn inside the panel, so Revert reaches into them."""
    # Arrange
    obj = _Outer(inner=_Inner(1.0), by_name={"a": _Inner(1.0), "b": _Inner(1.0)})
    saved = _Outer(inner=_Inner(2.0), by_name={"a": _Inner(1.0), "b": _Inner(3.0)})

    # Act
    revert_inspector(obj, saved)

    # Assert
    assert obj == saved
