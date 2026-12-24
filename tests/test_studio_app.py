# Radical
"""Tests for Studio's File / Edit shortcuts and its "Match export brightness" view toggle.

The app runs against real Dear ImGui frames with its window, GPU view and file
writes replaced, so key presses go through ImGui the way they do on screen.
"""

import copy
import typing as t
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from imgui_bundle import imgui

from streets_at_night.camera.camera import Camera
from streets_at_night.config.ui_meta import GEOMETRY, LIGHTS
from streets_at_night.gpu.skyline_loader import SkylineLoader
from streets_at_night.gpu.studio_app import StudioApp
from streets_at_night.gpu.ui.popouts import PopoutManager
from streets_at_night.gpu.vibes import SONG_PATHS
from streets_at_night.models.terrain import Terrain
from streets_at_night.scene.traffic import get_speeds

_MODULE = "streets_at_night.gpu.studio_app"
# Physical size of the stand-in window.
_WINDOW = (1600, 900)


@pytest.fixture
def mock_view():
    """The GPU city view Studio draws through; Export gets a 2x2 black image from it."""
    with mock.patch(f"{_MODULE}.CityView", autospec=True) as mock_class:
        mock_class.return_value.render_image.return_value = np.zeros((2, 2, 3), dtype=np.uint8)
        yield mock_class.return_value


@pytest.fixture
def mock_write_config():
    """Patch the config writer so Save touches no file."""
    with mock.patch(f"{_MODULE}.write_config", autospec=True) as mock_function:
        yield mock_function


@pytest.fixture
def mock_save_file():
    """Patch the native Save As dialog with one that stays open."""
    with mock.patch(
        "streets_at_night.gpu.ui.save_dialog.pfd.save_file", autospec=True
    ) as mock_class:
        mock_class.return_value.ready.return_value = False
        yield mock_class


@pytest.fixture
def mock_load_terrain():
    """Patch the terrain load; the ground is flat unless a test sets another."""
    with mock.patch(f"{_MODULE}.load_terrain", autospec=True) as mock_function:
        mock_function.return_value = Terrain.flat((-5000.0, -5000.0), 10000.0)
        yield mock_function


@pytest.fixture
def mock_song():
    """Patch the song player so no test makes a sound."""
    with mock.patch(f"{_MODULE}.SongPlayer", autospec=True) as mock_class:
        mock_class.return_value.start.return_value = ""
        yield mock_class.return_value


@pytest.fixture
def build_app(
    press_command_key, default_scene_config, tmp_path, monkeypatch, mock_view,
    mock_write_config, mock_save_file, mock_load_terrain, mock_song,
) -> t.Callable[[Path | None], StudioApp]:
    """A function that builds a Studio app with no window or GPU, exporting at "low".

    The working directory is the test's temp folder, where Export writes.
    """
    monkeypatch.chdir(tmp_path)
    scene = SimpleNamespace(camera=Camera(
        position=np.array([0.0, -500.0, 300.0]), target=np.array([0.0, 0.0, 0.0]),
        fov_deg=60.0, aspect_ratio=16 / 9, near=1.0, far=5000.0,
    ))

    def build(config_path: Path | None) -> StudioApp:
        """Build the app with the given Save target."""
        with (
            mock.patch(f"{_MODULE}.RenderCanvas", autospec=True) as mock_canvas,
            mock.patch(f"{_MODULE}.ImguiRenderer", autospec=True),
            mock.patch(f"{_MODULE}.get_device", autospec=True),
        ):
            mock_canvas.return_value.get_physical_size.return_value = _WINDOW
            return StudioApp(scene, default_scene_config, config_path, "low", tmp_path)

    return build


@pytest.fixture
def app(build_app, tmp_path) -> StudioApp:
    """A Studio app whose Save target is scene.toml in the temp folder."""
    return build_app(tmp_path / "scene.toml")


def _run_frame(app: StudioApp) -> None:
    """Run one ImGui frame of the app's UI.

    Args:
        app: The app under test.
    """
    imgui.new_frame()
    app._draw_ui()
    imgui.render()


def _run_typing_frame(app: StudioApp, text: str, focus: bool) -> str:
    """Run one frame of the app's UI, then a text field in a window of its own.

    The field comes after the app has asked about its shortcuts, as its panels'
    fields do, so it can't win the keys just by being drawn first.

    Args:
        app: The app under test.
        text: The field's text going into the frame.
        focus: True to give the field keyboard focus this frame.

    Returns:
        The field's text after the frame.
    """
    imgui.new_frame()
    app._draw_ui()
    imgui.begin("panel")
    if focus:
        imgui.set_keyboard_focus_here()
    _, text = imgui.input_text("name", text)
    imgui.end()
    imgui.render()
    return text


def _edit_exposure(app: StudioApp, config, exposure: float) -> None:
    """Change the exposure the way a settings panel does: one finished, undoable edit.

    Args:
        app: The app under test.
        config: The app's working config.
        exposure: The new exposure.
    """

    def draw_windows(entries, panel_config) -> list[str]:
        """Stand in for an open panel whose control was just released."""
        panel_config.grade.exposure = exposure
        return [LIGHTS]

    with mock.patch.object(PopoutManager, "draw_windows", side_effect=draw_windows):
        _run_frame(app)


def _get_menus(app: StudioApp) -> dict[str, list[tuple[str, str, bool]]]:
    """The File and Edit menus as the app draws them this frame.

    Args:
        app: The app under test.

    Returns:
        Menu title -> (label, shortcut text, enabled) per item.
    """
    with mock.patch(f"{_MODULE}.draw_action_menu", autospec=True, return_value=[]) as mock_draw:
        _run_frame(app)
    return {
        call.args[0]: [(a.label, a.shortcut.label, a.enabled) for a in call.args[1]]
        for call in mock_draw.call_args_list
    }


def _click_view_item(app: StudioApp, label: str) -> None:
    """Draw the View menu open with one item clicked.

    Args:
        app: The app under test.
        label: The clicked item's label.
    """

    def click(
        item: str, shortcut: str | None = None, selected: bool = False, enabled: bool = True
    ) -> bool:
        """Report a click on the chosen item only, as ImGui does when it is enabled."""
        return enabled and item == label

    with mock.patch(f"{_MODULE}.imgui", autospec=True) as mock_imgui:
        mock_imgui.begin_menu.return_value = True
        mock_imgui.menu_item_simple.side_effect = click
        app._draw_view_menu([])


def _click_vibe_switch(app: StudioApp, name: str = "cyberpunk") -> None:
    """Draw a vibe's panel with its On switch clicked.

    Args:
        app: The app under test.
        name: The vibe.
    """
    with (
        mock.patch(f"{_MODULE}.imgui", autospec=True) as mock_imgui,
        mock.patch(f"{_MODULE}.draw_inspector", autospec=True, return_value=[]),
    ):
        mock_imgui.checkbox.return_value = (True, True)
        app._draw_vibe_panel(name, app._config)


def test_draw_ui_menus_show_shortcut_beside_each_file_and_edit_item(app):
    """Each shortcut is listed next to the item it runs; Undo starts greyed out."""
    # Act
    menus = _get_menus(app)

    # Assert
    assert menus == {
        "File": [
            ("Save to scene.toml", "Cmd+S", True),
            ("Save As...", "Cmd+Shift+S", True),
            ("Export (low)", "Cmd+E", True),
        ],
        "Edit": [("Undo", "Cmd+Z", False)],
    }


def test_draw_ui_cmd_s_saves_config(
    app, press_command_key, mock_write_config, default_scene_config, tmp_path
):
    # Arrange
    _run_frame(app)
    press_command_key(imgui.Key.s)

    # Act
    _run_frame(app)

    # Assert
    mock_write_config.assert_called_once_with(default_scene_config, tmp_path / "scene.toml")


def test_draw_ui_cmd_s_without_config_file_saves_nothing(
    build_app, press_command_key, mock_write_config
):
    """Save is greyed out until Save As picks a file, and so are its keys."""
    # Arrange
    app = build_app(None)
    _run_frame(app)
    press_command_key(imgui.Key.s)

    # Act
    _run_frame(app)

    # Assert
    mock_write_config.assert_not_called()


def test_draw_ui_cmd_shift_s_opens_save_as_without_saving(
    app, press_command_key, mock_save_file, mock_write_config, tmp_path
):
    # Arrange
    _run_frame(app)
    press_command_key(imgui.Key.s, shift=True)

    # Act
    _run_frame(app)

    # Assert
    mock_save_file.assert_called_once_with(
        mock.ANY, str((tmp_path / "scene.toml").resolve()), mock.ANY
    )
    mock_write_config.assert_not_called()


def test_draw_ui_cmd_shift_s_while_dialog_open_opens_no_second_dialog(
    app, press_command_key, mock_save_file
):
    """Save As is greyed out while its dialog is up; its keys must not stack dialogs."""
    # Arrange
    _run_frame(app)
    press_command_key(imgui.Key.s, shift=True)
    _run_frame(app)
    imgui.get_io().add_key_event(imgui.Key.s, False)
    _run_frame(app)
    imgui.get_io().add_key_event(imgui.Key.s, True)

    # Act
    _run_frame(app)

    # Assert
    mock_save_file.assert_called_once()


def test_draw_ui_cmd_e_exports_current_view_at_quality_preset_size(
    app, press_command_key, mock_view, default_scene_config, tmp_path
):
    # Arrange
    preset = default_scene_config.quality_presets["low"]
    _run_frame(app)
    press_command_key(imgui.Key.e)

    # Act
    _run_frame(app)

    # Assert
    mock_view.render_image.assert_called_once_with(
        mock.ANY, (preset.width, preset.height), vibe=None
    )
    assert len(list((tmp_path / "output").glob("*_studio_*.png"))) == 1


def test_draw_ui_cmd_z_undoes_last_change_and_redoes_its_work(
    app, press_command_key, mock_view, default_scene_config
):
    """Undo restores the config and re-runs the light evaluation the edit had caused."""
    # Arrange
    before = default_scene_config.grade.exposure
    _edit_exposure(app, default_scene_config, before + 1.0)
    mock_view.refresh_lights.reset_mock()
    press_command_key(imgui.Key.z)

    # Act
    _run_frame(app)

    # Assert
    assert default_scene_config.grade.exposure == before
    mock_view.refresh_lights.assert_called_once_with()


def test_draw_ui_cmd_z_with_nothing_to_undo_changes_nothing(
    app, press_command_key, mock_view, default_scene_config
):
    """Undo is greyed out with an empty history; its keys must not reach the history."""
    # Arrange
    before = copy.deepcopy(default_scene_config)
    _run_frame(app)
    press_command_key(imgui.Key.z)

    # Act
    _run_frame(app)

    # Assert
    assert default_scene_config == before
    mock_view.refresh_lights.assert_not_called()


def test_draw_ui_cmd_z_while_typing_in_text_field_keeps_app_changes(
    app, press_command_key, default_scene_config
):
    """Cmd+Z in an active text field undoes the typing only, not the last Studio change."""
    # Arrange
    edited = default_scene_config.grade.exposure + 1.0
    _edit_exposure(app, default_scene_config, edited)
    text = _run_typing_frame(app, "abc", focus=True)
    for _ in range(2):  # focus lands, then the field becomes the active item
        text = _run_typing_frame(app, text, focus=False)
    imgui.get_io().add_input_characters_utf8("d")
    typed = _run_typing_frame(app, text, focus=False)
    press_command_key(imgui.Key.z)

    # Act
    text = _run_typing_frame(app, typed, focus=False)

    # Assert
    assert typed == "d"
    assert text != "d"
    assert default_scene_config.grade.exposure == edited


def test_draw_frame_opens_at_config_camera_on_flat_ground(app, mock_view):
    # Act
    app._draw_frame()

    # Assert
    camera = mock_view.draw.call_args.args[0]
    np.testing.assert_allclose(camera.position, [0.0, -500.0, 300.0], atol=1e-6)
    np.testing.assert_allclose(camera.target, [0.0, 0.0, 0.0], atol=1e-6)


def test_draw_frame_opens_above_hill_over_config_camera(
    build_app, mock_load_terrain, mock_view, ridge_terrain
):
    """The ridge is 300 m high at the camera, which leaves it no room at 300 m."""
    # Arrange
    mock_load_terrain.return_value = ridge_terrain
    app = build_app(None)

    # Act
    app._draw_frame()

    # Assert — lifted by the near plane distance
    camera = mock_view.draw.call_args.args[0]
    np.testing.assert_allclose(camera.position, [0.0, -500.0, 301.0], atol=1e-6)


def test_finish_job_rebuilt_terrain_lifts_eye_above_new_hill(app, mock_view, ridge_terrain):
    """Turning terrain on while Studio runs raises the ground past the eye."""
    # Arrange
    job = SimpleNamespace(
        kind=GEOMETRY, error=None, result=SimpleNamespace(terrain=ridge_terrain)
    )

    # Act
    app._finish_job(job)
    app._draw_frame()

    # Assert
    mock_view.set_geometry.assert_called_once_with(job.result)
    assert mock_view.draw.call_args.args[0].position[2] == pytest.approx(301.0)


def test_draw_frame_by_default_draws_lights_sized_for_the_window(app, mock_view):
    """With the toggle off the live view is drawn as it always was."""
    # Act
    app._draw_frame()

    # Assert
    mock_view.draw.assert_called_once_with(mock.ANY, mock.ANY, _WINDOW, False, None, None, None, None)


def test_draw_frame_with_match_export_picked_draws_at_export_brightness(
    app, mock_view, default_scene_config
):
    """Picking the View item matches the live view to the export preset's width."""
    # Arrange
    _click_view_item(app, "Match export brightness")

    # Act
    app._draw_frame()

    # Assert
    export_width = default_scene_config.quality_presets["low"].width
    mock_view.draw.assert_called_once_with(
        mock.ANY, mock.ANY, _WINDOW, False, export_width, None, None, None
    )


def test_draw_frame_with_match_export_picked_twice_is_off_again(app, mock_view):
    # Arrange
    _click_view_item(app, "Match export brightness")
    _click_view_item(app, "Match export brightness")

    # Act
    app._draw_frame()

    # Assert
    mock_view.draw.assert_called_once_with(mock.ANY, mock.ANY, _WINDOW, False, None, None, None, None)


def test_match_export_toggle_is_not_a_config_change_or_an_undo_step(
    app, default_scene_config
):
    """It is view state: nothing for Save to write and nothing for Undo to take back."""
    # Arrange
    before = copy.deepcopy(default_scene_config)

    # Act
    _click_view_item(app, "Match export brightness")

    # Assert
    assert default_scene_config == before
    assert _get_menus(app)["Edit"] == [("Undo", "Cmd+Z", False)]


def test_draw_frame_with_shimmer_picked_runs_the_shimmer_clock(app, mock_view):
    # Arrange
    _click_view_item(app, "Shimmer")

    # Act
    app._draw_frame()
    app._draw_frame()

    # Assert
    first, second = [call.args[5] for call in mock_view.draw.call_args_list]
    assert 0.0 <= first < second


def test_shimmer_item_without_haze_settings_does_nothing(app, mock_view, default_scene_config):
    # Arrange
    default_scene_config.heat_haze = None
    _click_view_item(app, "Shimmer")

    # Act
    app._draw_frame()

    # Assert
    assert mock_view.draw.call_args.args[5] is None


def test_draw_frame_parks_the_cars_by_default(app, mock_view):
    # Act
    app._draw_frame()

    # Assert
    assert mock_view.draw.call_args.args[6] is None


def test_moving_cars_start_where_placed_and_drive_at_their_speeds(app, mock_view):
    # Arrange
    _click_view_item(app, "Moving cars")
    speeds = get_speeds(app._config.lights.cars)

    # Act
    with mock.patch(f"{_MODULE}.time.perf_counter", side_effect=[10.0, 10.02, 99.0]):
        app._last_drive_time = 10.0
        start, soon, stalled = [app._drive_cars() for _ in range(3)]

    # Assert: a long stall counts as a tenth of a second
    np.testing.assert_allclose(start, 0.0)
    np.testing.assert_allclose(soon, 0.02 * speeds)
    np.testing.assert_allclose(stalled, 0.12 * speeds)


def test_moving_cars_picked_twice_parks_them_again(app, mock_view):
    # Arrange
    _click_view_item(app, "Moving cars")
    _click_view_item(app, "Moving cars")

    # Act
    app._draw_frame()

    # Assert
    assert mock_view.draw.call_args.args[6] is None


def test_cyberpunk_switched_on_changes_the_view_and_export_and_plays_the_song(
    app, mock_view, mock_song
):
    # Arrange
    _click_vibe_switch(app)

    # Act
    app._draw_frame()
    app._export()

    # Assert
    assert mock_view.draw.call_args.args[7] is app._config.cyberpunk
    assert mock_view.render_image.call_args.kwargs["vibe"] is app._config.cyberpunk
    mock_song.start.assert_called_once_with(SONG_PATHS["cyberpunk"])
    mock_song.stop.assert_not_called()


def test_cyberpunk_switched_twice_is_off_and_silent(app, mock_view, mock_song):
    # Arrange
    _click_vibe_switch(app)
    _click_vibe_switch(app)

    # Act
    app._draw_frame()

    # Assert
    assert mock_view.draw.call_args.args[7] is None
    mock_song.stop.assert_called_once_with()


def test_cyberpunk_without_the_song_still_shows_and_says_why(app, mock_song):
    # Arrange
    mock_song.start.return_value = "no song at x.mp3"

    # Act
    _click_vibe_switch(app)

    # Assert
    assert app._get_vibe() is app._config.cyberpunk
    assert "no song at x.mp3" in app._status


def test_one_vibe_replaces_the_other(app, mock_song):
    # Arrange
    _click_vibe_switch(app, "vaporwave")

    # Act
    _click_vibe_switch(app, "cyberpunk")

    # Assert
    assert app._get_vibe() is app._config.cyberpunk
    assert mock_song.start.call_args_list == [
        mock.call(SONG_PATHS["vaporwave"]), mock.call(SONG_PATHS["cyberpunk"])]


def test_view_menu_vibe_opens_the_panels(app, default_scene_config):
    """Picking the items of View > Vibe opens their panels and switches nothing on."""
    # Arrange
    vibes = app._get_vibe_entries()

    # Act: the real menu code, with every menu open and every item clicked
    with mock.patch("streets_at_night.gpu.ui.popouts.imgui", autospec=True) as mock_imgui:
        mock_imgui.begin_menu.return_value = True
        mock_imgui.menu_item_simple.return_value = True
        app._popouts.draw_menus(vibes, default_scene_config)
    _run_frame(app)

    # Assert
    mock_imgui.begin_menu.assert_called_once_with("Vibe")
    assert set(app._popouts._open) == {("Vibe", "Vaporwave"), ("Vibe", "Cyberpunk")}
    assert app._get_vibe() is None


@pytest.mark.parametrize("index, name", [(0, "vaporwave"), (1, "cyberpunk")])
def test_vibe_panel_revert_puts_its_settings_back(app, default_scene_config, index, name):
    # Arrange
    saved = copy.deepcopy(default_scene_config)
    getattr(default_scene_config, name).sun.side_deg = 40.0

    # Act
    app._get_vibe_entries()[index].revert(default_scene_config, saved)

    # Assert
    assert default_scene_config == saved


def test_skyline_news_rebuilds_the_geometry_with_the_real_buildings(app, default_scene_config):
    # Arrange
    real = [object()]
    app._skyline = mock.create_autospec(SkylineLoader, instance=True, status="")
    app._skyline.follow.return_value = True
    app._skyline.get_buildings.return_value = real

    # Act
    with mock.patch(f"{_MODULE}.build_city_geometry", autospec=True) as mock_build:
        app._draw_frame()
        app._job._thread.join()

    # Assert
    assert mock_build.call_args.args[0].buildings is real
    np.testing.assert_array_equal(app._skyline.follow.call_args.args[0], app._orbit.pivot)


def test_run_stops_the_song_when_the_window_closes(app, mock_song):
    # Act
    with mock.patch(f"{_MODULE}.loop", autospec=True):
        app.run()

    # Assert
    mock_song.stop.assert_called_once_with()
