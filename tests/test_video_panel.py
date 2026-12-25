# Radical
"""Tests for the Export Video window: which options a scene gets."""

import dataclasses
from unittest import mock

import pytest

from streets_at_night.gpu.video_panel import VideoPanel, VideoScene, draw_recording

_MODULE = "streets_at_night.gpu.video_panel"


@pytest.fixture
def scene() -> VideoScene:
    """A scene with everything, ready for a video."""
    return VideoScene(
        wave_period_s=20.0, has_cars=True, has_clouds=True, has_patches=True, problem="")


@pytest.fixture
def panel() -> VideoPanel:
    """The window, open."""
    panel = VideoPanel()
    panel.open(cars_move=True, clouds_move=True)
    return panel


def _draw(panel, scene, presets, clicked: str = "", values: dict | None = None):
    """Draw the window with one thing clicked and some sliders dragged.

    Returns:
        Whether a video starts, and the labels of the sliders and radio buttons drawn.
    """
    labels, values = [], values or {}

    def slide(label, value, *_):
        """Report a drag on the chosen sliders."""
        labels.append(label)
        return label in values, values.get(label, value)

    def press(label, _is_on):
        """Report a click on the chosen radio button."""
        labels.append(label)
        return label == clicked

    with mock.patch(f"{_MODULE}.imgui", autospec=True) as mock_imgui:
        mock_imgui.begin.return_value = (True, True)
        mock_imgui.begin_combo.return_value = False
        mock_imgui.slider_float.side_effect = slide
        mock_imgui.slider_int.side_effect = slide
        mock_imgui.radio_button.side_effect = press
        mock_imgui.button.side_effect = lambda label: label == clicked
        return panel.draw(scene, presets), labels


def test_draw_in_real_imgui_keeps_the_settings(imgui_frame, panel, scene, default_scene_config):
    # Arrange
    before = dataclasses.replace(panel.settings)

    # Act
    is_started = panel.draw(scene, default_scene_config.quality_presets)
    is_cancelled = draw_recording(3, 10, "loop.mp4")

    # Assert
    assert not is_started and not is_cancelled
    assert panel.settings == before and panel.is_open


def test_draw_with_everything_offers_periods_and_both_fades(panel, scene, default_scene_config):
    _, labels = _draw(panel, scene, default_scene_config.quality_presets)
    assert {"Wave periods", "Car fade (s)", "Cloud fade (s)"} <= set(labels)
    assert "Seconds" not in labels


def test_draw_without_water_cars_or_clouds_offers_only_seconds(panel, default_scene_config):
    bare = VideoScene(None, has_cars=False, has_clouds=False, has_patches=False, problem="")
    _, labels = _draw(panel, bare, default_scene_config.quality_presets)
    assert labels == ["Seconds", "30 fps", "60 fps", "MP4", "Lossless"]


def test_draw_format_starts_as_mp4_and_follows_clicks(panel, scene, default_scene_config):
    # Arrange
    presets = default_scene_config.quality_presets
    picked = [panel.settings.is_lossless]

    # Act
    for label in ("Lossless", "MP4"):
        _draw(panel, scene, presets, clicked=label)
        picked.append(panel.settings.is_lossless)

    # Assert
    assert picked == [False, True, False]


def test_draw_still_picked_hides_the_car_fade(panel, scene, default_scene_config):
    # Arrange
    presets = default_scene_config.quality_presets
    only_cars = dataclasses.replace(scene, has_clouds=False, has_patches=False)

    # Act
    _draw(panel, only_cars, presets, clicked="Still")
    _, labels = _draw(panel, only_cars, presets)

    # Assert
    assert not panel.settings.cars_move
    assert "Car fade (s)" not in labels


def test_draw_still_clouds_leave_a_fade_for_the_water(panel, scene, default_scene_config):
    panel.settings.clouds_move = False
    _, labels = _draw(panel, scene, default_scene_config.quality_presets)
    assert "Water patch fade (s)" in labels and "Cloud fade (s)" not in labels


def test_draw_dragged_controls_change_the_settings(panel, scene, default_scene_config):
    # Act
    _draw(panel, scene, default_scene_config.quality_presets, clicked="60 fps", values={
        "Wave periods": 3, "Car fade (s)": 2.5, "Cloud fade (s)": 99.0})

    # Assert: a typed fade stays within the slider
    assert (panel.settings.loops, panel.settings.fps) == (3, 60)
    assert (panel.settings.car_fade_s, panel.settings.cloud_fade_s) == (2.5, 15.0)


def test_draw_export_clicked_starts(panel, scene, default_scene_config):
    is_started, _ = _draw(panel, scene, default_scene_config.quality_presets, clicked="Export")
    assert is_started


def test_open_follows_the_view_until_closed():
    # Arrange
    panel = VideoPanel()

    # Act
    panel.open(cars_move=False, clouds_move=True)
    panel.open(cars_move=True, clouds_move=False)

    # Assert: asked for again while open, it keeps what was picked
    assert not panel.settings.cars_move and panel.settings.clouds_move
