# Radical
"""Tests for config undo: what counts as one change, restoring, and the history limit."""

import pytest

from streets_at_night.gpu.ui.history import EditHistory


def test_record_one_drag_over_several_frames_is_one_change(default_scene_config):
    """Every frame of a slider drag edits the config; undo must take back the whole drag."""
    # Arrange
    history = EditHistory(default_scene_config, 10)
    original = default_scene_config.atmosphere.haze_alpha

    # Act
    for value in (0.1, 0.2, 0.3):
        default_scene_config.atmosphere.haze_alpha = value
        history.record(["render"], editing=True)
    history.record([], editing=False)

    # Assert
    assert len(history) == 1
    history.undo()
    assert default_scene_config.atmosphere.haze_alpha == original


def test_record_change_stays_open_while_control_is_held(default_scene_config):
    """A held slider that stops moving for a frame hasn't finished its change yet."""
    # Arrange
    history = EditHistory(default_scene_config, 10)

    # Act
    history.record(["render"], editing=True)
    history.record([], editing=True)

    # Assert
    assert len(history) == 0


def test_record_frames_without_edits_add_nothing(default_scene_config):
    # Arrange
    history = EditHistory(default_scene_config, 10)

    # Act
    history.record([], editing=False)
    history.record([], editing=True)
    history.record([], editing=False)

    # Assert
    assert len(history) == 0


def test_record_click_edit_finishes_in_its_own_frame(default_scene_config):
    """A checkbox or button edits on release, with nothing held afterwards."""
    # Arrange
    history = EditHistory(default_scene_config, 10)

    # Act
    history.record(["windows"], editing=False)

    # Assert
    assert len(history) == 1


def test_undo_restores_config_in_place_and_returns_change_work(default_scene_config):
    """The app, renderer and scene hold the config object, so undo must not replace it."""
    # Arrange
    history = EditHistory(default_scene_config, 10)
    atmosphere = default_scene_config.atmosphere
    original = atmosphere.haze_alpha
    atmosphere.haze_alpha = 0.9
    history.record(["render", "lights", "render"], editing=False)

    # Act
    works = history.undo()

    # Assert
    assert default_scene_config.atmosphere.haze_alpha == original
    assert sorted(works) == ["lights", "render"]


def test_undo_twice_takes_back_two_changes_newest_first(default_scene_config):
    # Arrange
    history = EditHistory(default_scene_config, 10)
    original = default_scene_config.atmosphere.haze_alpha
    default_scene_config.atmosphere.haze_alpha = 0.5
    history.record(["render"], editing=False)
    default_scene_config.atmosphere.haze_alpha = 0.7
    history.record(["render"], editing=False)

    # Act
    history.undo()
    after_one = default_scene_config.atmosphere.haze_alpha
    history.undo()

    # Assert
    assert after_one == 0.5
    assert default_scene_config.atmosphere.haze_alpha == original
    assert len(history) == 0


def test_undo_change_after_undo_starts_from_restored_config(default_scene_config):
    """A new edit after an undo must undo back to the undone state, not the older one."""
    # Arrange
    history = EditHistory(default_scene_config, 10)
    default_scene_config.atmosphere.haze_alpha = 0.5
    history.record(["render"], editing=False)
    default_scene_config.atmosphere.haze_alpha = 0.7
    history.record(["render"], editing=False)
    history.undo()
    default_scene_config.atmosphere.haze_alpha = 0.9
    history.record(["render"], editing=False)

    # Act
    history.undo()

    # Assert
    assert default_scene_config.atmosphere.haze_alpha == 0.5


def test_record_past_limit_drops_oldest_change(default_scene_config):
    # Arrange
    history = EditHistory(default_scene_config, 2)
    for value in (0.1, 0.2, 0.3):
        default_scene_config.atmosphere.haze_alpha = value
        history.record(["render"], editing=False)

    # Act
    history.undo()
    history.undo()

    # Assert
    assert len(history) == 0
    assert default_scene_config.atmosphere.haze_alpha == 0.1


def test_undo_with_nothing_recorded_raises(default_scene_config):
    # Arrange
    history = EditHistory(default_scene_config, 10)

    # Act & Assert
    with pytest.raises(IndexError):
        history.undo()
