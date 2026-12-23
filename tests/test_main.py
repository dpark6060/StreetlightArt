# Radical
"""Tests for streets_at_night.main CLI subcommand dispatch."""

from pathlib import Path
from unittest import mock

import pytest

from streets_at_night import main as main_module


@pytest.fixture
def patched_dispatch():
    """Patch config loading, cache resolution, and run_ui for dispatch tests.

    Yields the run_ui mock so tests can assert how the UI was launched without
    ever opening a pygame window.
    """
    with mock.patch.object(main_module, "load_config") as mock_load, mock.patch.object(
        main_module, "resolve_cache_dir", return_value=Path("cache")
    ), mock.patch("streets_at_night.ui.app.run_ui") as mock_run_ui:
        mock_load.return_value = mock.MagicMock()
        yield mock_run_ui


@mock.patch.object(main_module, "load_scene", autospec=True)
def test_cmd_render_terrain_without_gpu_refuses_before_loading(
    mock_load_scene, default_scene_config, tmp_path
):
    """The CPU renderer is always flat, so a terrain render must not silently drop the hills."""
    # Arrange
    default_scene_config.terrain.enabled = True

    # Act & Assert
    with pytest.raises(SystemExit, match="--gpu"):
        main_module.cmd_render(default_scene_config, "low", tmp_path / "out.png", tmp_path)
    mock_load_scene.assert_not_called()


@mock.patch.object(main_module, "record_haze", autospec=True)
@mock.patch.object(main_module, "build_animate_haze", autospec=True)
@mock.patch.object(main_module, "load_animate_base_frame", autospec=True)
@mock.patch.object(main_module, "load_config", autospec=True)
def test_main_animate_record_builds_haze_with_the_regions_cache_dir(
    mock_load_config, mock_load_frame, mock_build, mock_record, default_scene_config, tmp_path
):
    """--cache-dir reaches the haze, which reads terrain heights from the region's folder."""
    # Arrange
    default_scene_config.region_name = "somewhere"
    default_scene_config.heat_haze.enabled = True
    mock_load_config.return_value = default_scene_config
    image = tmp_path / "still.png"
    image.touch()
    argv = [
        "streets-at-night", "animate", "--image", str(image), "--duration", "1",
        "--record", str(tmp_path / "out.mp4"), "--cache-dir", str(tmp_path / "data"),
    ]

    # Act
    with mock.patch("sys.argv", argv):
        main_module.main()

    # Assert
    assert mock_build.call_args.args[-1] == tmp_path / "data" / "somewhere"
    mock_record.assert_called_once()


def test_main_ui_default_tab_dispatches_to_run_ui_on_verify(patched_dispatch):
    # Arrange
    argv = ["streets-at-night", "ui"]

    # Act
    with mock.patch("sys.argv", argv):
        main_module.main()

    # Assert
    patched_dispatch.assert_called_once()
    assert patched_dispatch.call_args.kwargs["initial_tab"] == "Verify"


def test_main_ui_explicit_tab_dispatches_to_run_ui_on_that_tab(patched_dispatch):
    # Arrange
    argv = ["streets-at-night", "ui", "--tab", "Render"]

    # Act
    with mock.patch("sys.argv", argv):
        main_module.main()

    # Assert
    assert patched_dispatch.call_args.kwargs["initial_tab"] == "Render"


def test_main_devmode_dispatches_to_run_ui_on_devmode_tab(patched_dispatch):
    # Arrange
    argv = ["streets-at-night", "devmode"]

    # Act
    with mock.patch("sys.argv", argv):
        main_module.main()

    # Assert
    patched_dispatch.assert_called_once()
    assert patched_dispatch.call_args.kwargs["initial_tab"] == "Devmode"


def test_main_ui_passes_none_config_path_when_file_missing(patched_dispatch):
    # Arrange — a config path that does not exist maps to None (blank UI state).
    argv = ["streets-at-night", "--config", "does_not_exist.toml", "ui"]

    # Act
    with mock.patch("sys.argv", argv):
        main_module.main()

    # Assert — second positional arg is the config path (None when missing).
    assert patched_dispatch.call_args.args[1] is None
