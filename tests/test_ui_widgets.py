# Radical
"""Tests for the shared ImGui widgets, drawn in a headless ImGui frame (no GPU)."""

import pytest
from imgui_bundle import imgui

from streets_at_night.config.schema import ColorPoolConfig
from streets_at_night.config.ui_meta import RENDER, UiMeta
from streets_at_night.gpu.ui.widgets import draw_progress, draw_widget

_META = UiMeta("Label", "What it does.", 0.0, 10.0, RENDER, "m", "%.2f", "", ("a", "b"))


@pytest.mark.parametrize(
    ("control", "value"),
    [
        ("slider", 1.5),
        ("int", 3),
        ("range", (1.0, 2.0)),
        ("kelvin", 3000.0),
        ("kelvin_range", (2700.0, 5500.0)),
        ("color", "#0B0A09"),
        ("combo", "a"),
        ("checkbox", True),
        ("palette", ColorPoolConfig(colors=[("#FFAA00", 1.0)])),
    ],
)
def test_draw_widget_without_input_returns_value_unchanged(imgui_frame, control, value):
    """Every control runs against the real ImGui API and hands back its input value."""
    # Act
    changed, new = draw_widget(control, "Label", value, _META)

    # Assert
    assert not changed
    assert new == value


def test_draw_widget_value_above_slider_range_is_not_clamped(imgui_frame):
    """A config value past the metadata's slider range survives being drawn."""
    # Act
    changed, new = draw_widget("slider", "Label", 25.0, _META)

    # Assert
    assert not changed
    assert new == 25.0


@pytest.mark.parametrize("done, total", [(0, 0), (0, 80), (80, 80)])
def test_draw_progress_is_one_text_line_high(imgui_frame, done, total):
    """It must fit in the status bar, whether or not the total is known."""
    # Act
    draw_progress(done, total)

    # Assert
    assert imgui.get_item_rect_size().y == pytest.approx(imgui.get_text_line_height())


def test_draw_widget_unknown_control_raises(imgui_frame):
    """A typo in a control name fails loudly instead of drawing nothing."""
    # Act / Assert
    with pytest.raises(KeyError):
        draw_widget("sldier", "Label", 1.0, _META)
