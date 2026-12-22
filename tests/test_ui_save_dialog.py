# Radical
"""Tests for the non-blocking Save As dialog: opening, polling, choosing, cancelling."""

from pathlib import Path
from unittest import mock

import pytest

from streets_at_night.gpu.ui.save_dialog import SaveConfigDialog


@pytest.fixture
def mock_save_file():
    """Patch the native dialog (a separate process) with one that is still showing."""
    with mock.patch(
        "streets_at_night.gpu.ui.save_dialog.pfd.save_file", autospec=True
    ) as mock_class:
        mock_class.return_value.ready.return_value = False
        yield mock_class


def test_open_starts_at_given_path_with_toml_filter(mock_save_file):
    # Arrange
    dialog = SaveConfigDialog()

    # Act
    dialog.open(Path("/configs/scene_config.toml"))

    # Assert
    mock_save_file.assert_called_once_with(
        mock.ANY, "/configs/scene_config.toml", ["TOML config", "*.toml"]
    )
    assert dialog.is_open


def test_poll_while_dialog_showing_returns_none_without_waiting(mock_save_file):
    """The frame loop polls every frame; a wait would freeze the window."""
    # Arrange
    dialog = SaveConfigDialog()
    dialog.open(Path("scene_config.toml"))

    # Act
    chosen = dialog.poll()

    # Assert
    assert chosen is None
    assert dialog.is_open
    mock_save_file.return_value.ready.assert_called_once_with(0)


def test_poll_returns_chosen_path_once(mock_save_file):
    """The caller saves on the frame the path comes back, and only that frame."""
    # Arrange
    dialog = SaveConfigDialog()
    dialog.open(Path("scene_config.toml"))
    mock_save_file.return_value.ready.return_value = True
    mock_save_file.return_value.result.return_value = "/configs/night_v3.toml"

    # Act
    first = dialog.poll()
    second = dialog.poll()

    # Assert
    assert first == Path("/configs/night_v3.toml")
    assert second is None
    assert not dialog.is_open


def test_poll_cancelled_dialog_returns_none_and_closes(mock_save_file):
    """Cancel comes back as an empty path; it must not save to the working directory."""
    # Arrange
    dialog = SaveConfigDialog()
    dialog.open(Path("scene_config.toml"))
    mock_save_file.return_value.ready.return_value = True
    mock_save_file.return_value.result.return_value = ""

    # Act
    chosen = dialog.poll()

    # Assert
    assert chosen is None
    assert not dialog.is_open


def test_poll_without_open_dialog_returns_none(mock_save_file):
    # Act
    chosen = SaveConfigDialog().poll()

    # Assert
    assert chosen is None
    mock_save_file.assert_not_called()
