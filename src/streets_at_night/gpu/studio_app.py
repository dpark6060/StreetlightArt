"""Studio: live GPU render of the whole city with settings menus.

`streets-at-night studio` loads the city scene (from the scene cache when
possible) and renders it starting from the config camera. All settings live in
a menu bar: File (Save, Save As, Export, Export Video), Edit (Undo), one menu per settings
category whose items open settings panels (``gpu.studio_menus``, drawn by
``gpu.ui``), View, and Window. File and Edit items have keyboard shortcuts
(``gpu.ui.shortcuts``). Panels float, several can be open, and they dock
together; each has a Revert button. A status bar along the bottom shows
progress and fps. Drag to orbit, shift + drag to pan, scroll to zoom. Edits
re-render immediately; edits that move lights or change baked geometry are
redone in the background while the last frame stays on screen.
"""

import copy
import dataclasses
import functools
import random
import threading
import time
import typing as t
from pathlib import Path

import numpy as np
from imgui_bundle import imgui
from PIL import Image
from rendercanvas.glfw import RenderCanvas, loop
from wgpu.utils.imgui import ImguiRenderer

from ..camera.camera import Camera
from ..camera.coordinates import create_transformer
from ..config.paths import compute_origin
from ..config.schema import SceneConfig
from ..config.ui_meta import GEOMETRY, LIGHTS, PLACEMENT, WINDOWS
from ..config.vibe_schema import VibeConfig
from ..config.vibes import VIBES, Vibe
from ..devmode.config_writer import write_config
from ..models.water import Water
from ..placement.scene_builder import populate_lights
from ..scene.traffic import TRAFFIC_CLASSES, get_speeds
from ..scene.weather_motion import WeatherMoment
from ..scene_loader import load_ground
from .camera_panel import CameraPanel
from .city_buffers import build_city_geometry
from .city_view import CityView
from .live_picture import FULL_QUALITY, ChangeWatch, LivePicture, MovingQuality
from .live_weather import LiveWeather
from .orbit_camera import OrbitCamera
from .renderer import get_device
from .skyline_loader import SkylineLoader
from .song_player import SongPlayer
from .studio_menus import get_studio_entries
from .studio_spec import max_work
from .ui.history import EditHistory
from .ui.inspector import draw_inspector, revert_inspector
from .ui.popouts import PopoutManager
from .ui.registry import PanelEntry
from .ui.save_dialog import SaveConfigDialog
from .ui.shortcuts import MenuAction, Shortcut, draw_action_menu, get_shortcut_actions
from .ui.widgets import draw_progress
from .video_loop import CityMoment, VideoLoop, get_duration, get_wave_period
from .video_panel import VideoPanel, VideoScene, draw_recording
from .video_recorder import VideoRecorder
from .water_frame import MirrorKind

_WINDOW_SIZE: t.Tuple[int, int] = (1600, 900)

_SAVE_KEYS = Shortcut(imgui.Key.s)
_SAVE_AS_KEYS = Shortcut(imgui.Key.s, shift=True)
_EXPORT_KEYS = Shortcut(imgui.Key.e)
_VIDEO_KEYS = Shortcut(imgui.Key.e, shift=True)
_UNDO_KEYS = Shortcut(imgui.Key.z)

# Changes Edit > Undo can take back.
_UNDO_LIMIT: int = 10

# Save As starts here when Studio was opened without a config file.
_DEFAULT_SAVE_PATH: Path = Path("scene_config.toml")

# Live view quality choices; Low point-samples windows, High area-integrates them.
_VIEW_QUALITIES: t.List[str] = ["Low", "High"]

_MATCH_EXPORT_LABEL: str = "Match export brightness"
_MATCH_EXPORT_TIP: str = (
    "Show the light level the export has. Sizes set in pixels (the 1 pixel "
    "minimum lamp core, the horizon glow band) are a bigger part of this window "
    "than of the export, so the view is otherwise brighter than the export. "
    "View only: not saved, and Export is the same either way."
)

_SHIMMER_LABEL: str = "Shimmer"
_SHIMMER_TIP: str = (
    "Lights shimmer through the air, more with distance. Settings are in Scene > "
    "Shimmer. View only: not saved, and Export is always still."
)

_MOVING_CARS_LABEL: str = "Moving cars"
_MOVING_CARS_TIP: str = (
    "Cars drive along their roads. Settings are in Cars > Traffic. View only: not "
    "saved, and Export shows every car where it starts."
)

_MOVING_WEATHER_LABEL: str = "Moving weather"
_MOVING_WEATHER_TIP: str = (
    "Rain, snow and clouds move, and lightning strikes. Off holds everything still, "
    "with the strike an export shows. Settings are in Weather. View only: not saved."
)

_MOVING_WATER_LABEL: str = "Moving water"
_MOVING_WATER_TIP: str = (
    "Ripples run over the water. Settings are in Ground > Water. View only: not saved; "
    "Export shows the ripples as they are now."
)

_FASTER_LABEL: str = "Faster while moving"
_FASTER_TIP: str = (
    "Draw a lighter picture while the camera, cars, water, shimmer or weather move, or a "
    "setting changes. Full quality comes back when they stop. What it leaves out is in "
    "While moving. View only: not saved, and Export is always full quality."
)
_SMALLER_LABEL: str = "Smaller picture"
_SMALLER_TIP: str = "Draw at three quarters of the window's size, with Low view quality, and enlarge."
_SHARPNESS_LABEL: str = "Sharpness"
_SHARPNESS_TIP: str = "Sharpens the enlarged picture. 0 leaves it soft. Not saved."
_SHARPNESS_RANGE: t.Tuple[float, float] = (0.0, 2.0)
_GPU_LIGHTS_LABEL: str = "Lights on the GPU"
_GPU_LIGHTS_TIP: str = (
    "Let the graphics card work out how lights look from a moving camera. The picture is "
    "the same."
)
_MIRROR_TIPS: t.Dict[MirrorKind, str] = {
    MirrorKind.FULL: "As in the still picture.",
    MirrorKind.FAST: "Few rays that each stand for many: coarser glitter, a little dimmer.",
    MirrorKind.FLIPPED: "The picture flipped at the shore, then moved to where buildings stand: "
                        "fine glitter, with a brightness of its own.",
}
_FLIPPED_BRIGHTNESS_LABEL: str = "Flipped brightness"
_FLIPPED_BRIGHTNESS_TIP: str = (
    "How bright buildings are in the flipped water, times Ground > Water > Buildings. "
    "Not saved."
)
_FLIPPED_BRIGHTNESS_RANGE: t.Tuple[float, float] = (0.1, 1.5)

# View > Vibe: looks laid over the whole picture, one panel each.
_VIBE_MENU: t.Tuple[str, ...] = ("Vibe",)
_VIBE_TIP: str = (
    " Plays a song, and turns the other vibe off. Export draws it while it is on. "
    "Save keeps the settings below, but not this switch."
)

# Longest step the cars take in one frame: a stall doesn't make them jump.
_MAX_DRIVE_STEP_S: float = 0.1

_CAMERA_HINT: str = "drag: orbit   shift+drag: pan   scroll: zoom"

# The status bar: a fixed, undecorated strip that never takes focus or docks.
_STATUS_BAR_FLAGS: int = (
    imgui.WindowFlags_.no_decoration | imgui.WindowFlags_.no_move
    | imgui.WindowFlags_.no_saved_settings | imgui.WindowFlags_.no_focus_on_appearing
    | imgui.WindowFlags_.no_nav | imgui.WindowFlags_.no_docking
    | imgui.WindowFlags_.no_bring_to_front_on_focus
)
_BUSY_COLOR = imgui.ImVec4(1.0, 0.75, 0.3, 1.0)
_READY_COLOR = imgui.ImVec4(0.6, 0.8, 0.6, 1.0)

# Wait this long after the last placement/geometry edit before starting the
# background job, so a slider drag triggers one job, not one per frame.
_DEBOUNCE_S: float = 0.35

# Zoom limits as multiples of the config camera's clip planes: closer than a
# couple of near-plane distances clips the pivot; far/2 keeps the city in range.
_MIN_DISTANCE_NEAR_MULT: float = 2.0
_MAX_DISTANCE_FAR_MULT: float = 0.5


def run_studio(
    scene: t.Any, config: SceneConfig, config_path: t.Optional[Path], quality: str, cache_dir: Path,
) -> None:
    """Open the Studio window and run until it is closed.

    Args:
        scene: Built, placed scene for the config's city.
        config (SceneConfig): Config to tune (edited in memory until Save).
        config_path (Path | None): Save destination; None disables Save.
        quality (str): Quality preset used by Export.
        cache_dir (Path): Region cache directory (elevation tiles).
    """
    StudioApp(scene, config, config_path, quality, cache_dir).run()


class _Job:
    """One background job (re-placement or geometry rebuild)."""

    def __init__(self, kind: str, fn: t.Callable[[], t.Any]) -> None:
        self.kind = kind
        self.result: t.Any = None
        self.error: t.Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, args=(fn,), daemon=True)
        self._thread.start()

    def _run(self, fn: t.Callable[[], t.Any]) -> None:
        try:
            self.result = fn()
        except BaseException as exc:  # noqa: BLE001 — reported in the panel
            self.error = exc

    @property
    def done(self) -> bool:
        return not self._thread.is_alive()


def _revert_vibe(vibe: Vibe, config: SceneConfig, saved: SceneConfig) -> t.List[str]:
    """Copy a vibe's settings back from saved."""
    return revert_inspector(config.vibes[vibe.name], saved.vibes[vibe.name])


def _get_water_problem(config: SceneConfig, water: t.Optional[Water]) -> str:
    """Why water that is switched on isn't there, or "" when nothing is wrong."""
    if config.water.enabled and water is None:
        return "Couldn't download the water's outlines; switch Reflections off and on to retry"
    return ""


class StudioApp:
    """Window, menus and settings panels, edit routing and undo, background jobs, Save and Export."""

    def __init__(
        self, scene: t.Any, config: SceneConfig, config_path: t.Optional[Path], quality: str,
        cache_dir: Path,
    ) -> None:
        self._scene = scene
        self._config = config
        self._config_path = config_path
        self._quality = quality
        self._cache_dir = cache_dir
        self._view_quality = 0                       # index into _VIEW_QUALITIES; session only
        self._match_export = False                   # View > Match export brightness; session only
        self._shimmer = False                        # View > Shimmer; session only
        self._start_time = time.perf_counter()       # the shimmer clock's zero
        self._car_travel: t.Optional[np.ndarray] = None  # meters driven per traffic class; None = parked
        self._last_drive_time = 0.0
        self._weather_moves = True                   # View > Moving weather; session only
        self._weather = LiveWeather(config.seed, scene.camera.target[:2])
        self._water_moves = False                    # View > Moving water; session only
        self._water_time = 0.0                       # seconds the ripples have moved
        self._patch_m = 0.0                          # meters its calm patches have drifted
        self._last_water_time = 0.0
        self._vibe: t.Optional[Vibe] = None          # the View > Vibe look that is on; session only
        self._song = SongPlayer()
        self._moving_quality = MovingQuality()       # View > Faster while moving
        self._change_watch = ChangeWatch()
        self._revision = 0                           # counts changes to settings and geometry
        self._popouts = PopoutManager()
        self._history = EditHistory(config, _UNDO_LIMIT)
        self._save_dialog = SaveConfigDialog()
        self._video_panel = VideoPanel()
        self._recorder: t.Optional[VideoRecorder] = None  # the video being written
        self._pending: t.Dict[str, float] = {}       # work kind -> time of last edit
        self._job: t.Optional[_Job] = None
        self._status = "Ready"
        self._frame_times: t.List[float] = []

        device = get_device()
        self._canvas = RenderCanvas(
            size=_WINDOW_SIZE, title="Streets at Night — Studio",
            update_mode="continuous", max_fps=60,
        )
        self._context = self._canvas.get_context("wgpu")
        self._format = self._context.get_preferred_format(device.adapter)
        self._context.configure(device=device, format=self._format)
        self._picture = LivePicture(device, self._format)
        self._status = "Uploading city..."
        ground = load_ground(config, scene.camera, cache_dir)
        self._view = CityView(
            scene, config, self._format, ground.terrain, device, ground.water)
        self._status = _get_water_problem(config, ground.water) or "Ready"
        self._imgui = ImguiRenderer(device, self._canvas)
        # Settings panels dock together into tabbed groups when dragged onto each other.
        imgui.get_io().config_flags |= imgui.ConfigFlags_.docking_enable
        self._imgui.set_gui(self._draw_ui)

        cam = scene.camera
        self._orbit = OrbitCamera.from_camera(
            cam, cam.near * _MIN_DISTANCE_NEAR_MULT, cam.far * _MAX_DISTANCE_FAR_MULT
        )
        self._orbit.set_terrain(ground.terrain)
        self._camera_panel = CameraPanel(
            self._orbit, create_transformer(*compute_origin(config)), cam.far)
        self._skyline = SkylineLoader(scene, config, cache_dir)
        self._dragging = False
        self._last_pointer = (0.0, 0.0)
        self._canvas.add_event_handler(self._on_pointer, "pointer_down", "pointer_up", "pointer_move")
        self._canvas.add_event_handler(self._on_wheel, "wheel")

    def run(self) -> None:
        """Start drawing and enter the event loop."""
        self._canvas.request_draw(self._draw_frame)
        try:
            loop.run()
        finally:
            if self._recorder is not None:
                self._recorder.cancel()
            self._song.stop()
            self._weather.stop()

    # ------------------------------------------------------------------
    # Frame
    # ------------------------------------------------------------------

    def _camera(self, width: int, height: int) -> Camera:
        """The current orbit view at the given aspect ratio."""
        return self._orbit.to_camera(width / height)

    def _draw_frame(self) -> None:
        width, height = self._canvas.get_physical_size()
        if width == 0 or height == 0:
            return
        if self._recorder is not None:
            # Nothing may change the city under a video: the last picture stays up.
            self._write_video_frame(self._recorder)
        else:
            self._follow_skyline()
            self._poll_jobs()
            self._poll_save_dialog()
            self._draw_city((width, height))
        target = self._context.get_current_texture().create_view()
        self._picture.show(target)
        self._imgui.render()
        self._frame_times = [*self._frame_times[-29:], time.perf_counter()]

    def _draw_city(self, window: t.Tuple[int, int]) -> None:
        """Draw the city for a window of this size, unless the last picture still shows it."""
        reference_width = self._export_size()[0] if self._match_export else None
        shimmer_time = time.perf_counter() - self._start_time if self._shimmer else None
        camera = self._camera(*window)
        car_travel = self._drive_cars()
        self._move_water()
        weather = self._get_weather(camera)
        shown = (
            tuple(camera.position), tuple(camera.target), camera.fov_deg, window,
            self._view_quality, reference_width, shimmer_time,
            None if car_travel is None else tuple(car_travel),
            self._vibe and self._vibe.name,
            (self._water_time, self._patch_m) if self._config.water.enabled else None,
            self._get_weather_clock(), self._revision,
        )
        is_lighter = self._change_watch.is_moving(shown) and self._moving_quality.is_on
        quality = self._moving_quality if is_lighter else FULL_QUALITY
        size = quality.get_size(window)
        if not self._picture.needs((shown, dataclasses.astuple(quality))):
            return
        high_quality = _VIEW_QUALITIES[self._view_quality] == "High"
        if size != window:
            high_quality = False
            reference_width = reference_width or window[0]  # as bright as at full size
        self._view.draw(
            camera, self._picture.get_view(size, quality.sharpness), size, high_quality, reference_width,
            shimmer_time, car_travel, self._get_vibe_config(), weather, self._water_time,
            quality.mirror, quality.lights_on_gpu, quality.mirror_brightness, self._patch_m,
        )

    def _get_weather_clock(self) -> t.Optional[float]:
        """The time while weather moves in the picture, or None while it doesn't."""
        moves = self._weather_moves and self._config.weather.is_on
        return time.perf_counter() if moves else None

    def _drive_cars(self) -> t.Optional[np.ndarray]:
        """Move the cars on by the time since the last frame; None while they are parked.

        Adding up distance, instead of speed times time, keeps cars in place
        while a speed is being changed.
        """
        if self._car_travel is None:
            return None
        now = time.perf_counter()
        step = min(now - self._last_drive_time, _MAX_DRIVE_STEP_S)
        self._last_drive_time = now
        self._car_travel = self._car_travel + get_speeds(self._config.lights.cars) * step
        return self._car_travel

    def _toggle_cars(self) -> None:
        """Start the cars from where they were placed, or put them back there."""
        self._last_drive_time = time.perf_counter()
        self._car_travel = np.zeros(len(TRAFFIC_CLASSES)) if self._car_travel is None else None

    def _get_weather(self, camera: Camera) -> WeatherMoment:
        """The weather now: moved on by the time since the last frame, or held still."""
        if not self._weather_moves:
            return self._view.get_still_weather(self._weather.motion)
        moment = self._weather.advance(self._config.weather, camera)
        if self._weather.problem:
            self._status = self._weather.problem
        return moment

    def _toggle_weather(self) -> None:
        """Hold the weather still, or let it move on from there."""
        self._weather_moves = not self._weather_moves
        self._weather.stop()

    def _move_water(self) -> None:
        """Move the ripples and patches on by the time since the last frame, unless held still."""
        if not self._water_moves:
            return
        now = time.perf_counter()
        step = now - self._last_water_time
        self._last_water_time = now
        self._water_time += step * self._config.water.speed
        self._patch_m += step * self._config.water.patch_speed

    def _toggle_water(self) -> None:
        """Hold the water still, or let it move on from there."""
        self._water_moves = not self._water_moves
        self._last_water_time = time.perf_counter()

    def _get_vibe_config(self) -> t.Optional[VibeConfig]:
        """Settings of the vibe that is on, or None."""
        return None if self._vibe is None else self._config.vibes[self._vibe.name]

    def _toggle_vibe(self, vibe: Vibe) -> None:
        """Switch a vibe and its song on, in place of any other, or off."""
        if self._vibe is vibe:
            self._vibe = None
            self._song.stop()
            return
        self._vibe = vibe
        problem = self._song.start(vibe.song)
        if problem:
            self._status = f"{vibe.label}, {problem}"

    # ------------------------------------------------------------------
    # Menus, panels, status bar
    # ------------------------------------------------------------------

    def _draw_ui(self) -> None:
        """Menu bar, open settings panels, status bar; records and routes every edit.

        While a video is written there is only its progress, so nothing can be edited.
        """
        if self._recorder is not None:
            recorder = self._recorder
            if draw_recording(recorder.done, recorder.total, recorder.path.name):
                self._stop_video("Video cancelled")
            return
        entries = get_studio_entries(self._config, vibe_on=self._vibe is not None)
        view_panels = [self._camera_panel.entry, *self._get_vibe_entries()]
        file_actions, edit_actions = self._file_actions(), self._edit_actions()
        picked = get_shortcut_actions(file_actions + edit_actions)
        if imgui.begin_main_menu_bar():
            picked += draw_action_menu("File", file_actions)
            picked += draw_action_menu("Edit", edit_actions)
            self._popouts.draw_menus(entries, self._config)
            self._draw_view_menu(view_panels)
            self._draw_window_menu()
            imgui.end_main_menu_bar()
        self._camera_panel.track_open(self._popouts.is_open(self._camera_panel.entry))
        edits = self._popouts.draw_windows(entries + view_panels, self._config)
        self._history.record(edits, imgui.is_any_item_active())
        # After the panels: this frame's entries point at objects Undo replaces.
        for action in picked:
            action.run()
        self._draw_status_bar()
        self._route(edits)
        # Last: work this frame's edits asked for keeps a video from starting.
        if self._video_panel.is_open and self._video_panel.draw(
            self._get_video_scene(), self._config.quality_presets
        ):
            self._start_video()

    def _file_actions(self) -> t.List[MenuAction]:
        """The File menu's items as they stand this frame."""
        if self._config_path is None:
            save = MenuAction("Save (no config file)", _SAVE_KEYS, self._save, enabled=False)
        else:
            save = MenuAction(f"Save to {self._config_path.name}", _SAVE_KEYS, self._save)
        return [
            save,
            MenuAction(
                "Save As...", _SAVE_AS_KEYS, self._open_save_dialog,
                enabled=not self._save_dialog.is_open,
            ),
            MenuAction(f"Export ({self._quality})", _EXPORT_KEYS, self._export),
            MenuAction("Export Video...", _VIDEO_KEYS, self._open_video_panel),
        ]

    def _edit_actions(self) -> t.List[MenuAction]:
        """The Edit menu's items as they stand this frame."""
        count = len(self._history)
        tooltip = f"Take back the last change ({count} of the last {_UNDO_LIMIT} kept)."
        return [MenuAction("Undo", _UNDO_KEYS, self._undo, enabled=count > 0, tooltip=tooltip)]

    def _get_vibe_entries(self) -> t.List[PanelEntry]:
        """The panels under View > Vibe."""
        return [
            PanelEntry(
                _VIBE_MENU, vibe.label, functools.partial(self._draw_vibe_panel, vibe),
                functools.partial(_revert_vibe, vibe),
            )
            for vibe in VIBES
        ]

    def _draw_vibe_panel(self, vibe: Vibe, config: SceneConfig) -> t.List[str]:
        """The switch, then the vibe's settings; returns the work tag of each edit."""
        if imgui.checkbox("On", self._vibe is vibe)[0]:
            self._toggle_vibe(vibe)
        imgui.set_item_tooltip(vibe.description + _VIBE_TIP)
        return draw_inspector(config.vibes[vibe.name], vibe.name)

    def _draw_view_menu(self, panels: t.List[PanelEntry]) -> None:
        if not imgui.begin_menu("View"):
            return
        imgui.separator_text("View quality")
        for index, name in enumerate(_VIEW_QUALITIES):
            if imgui.menu_item_simple(name, selected=index == self._view_quality):
                self._view_quality = index
            imgui.set_item_tooltip(
                "High integrates windows over each pixel like the CPU render. "
                "Export always renders High."
            )
        imgui.separator()
        if imgui.menu_item_simple(_MATCH_EXPORT_LABEL, selected=self._match_export):
            self._match_export = not self._match_export
        imgui.set_item_tooltip(_MATCH_EXPORT_TIP)
        if imgui.menu_item_simple(
            _SHIMMER_LABEL, selected=self._shimmer, enabled=self._config.heat_haze is not None
        ):
            self._shimmer = not self._shimmer
        imgui.set_item_tooltip(_SHIMMER_TIP)
        if imgui.menu_item_simple(_MOVING_CARS_LABEL, selected=self._car_travel is not None):
            self._toggle_cars()
        imgui.set_item_tooltip(_MOVING_CARS_TIP)
        if imgui.menu_item_simple(
            _MOVING_WEATHER_LABEL, selected=self._weather_moves, enabled=self._config.weather.is_on
        ):
            self._toggle_weather()
        imgui.set_item_tooltip(_MOVING_WEATHER_TIP)
        if imgui.menu_item_simple(
            _MOVING_WATER_LABEL, selected=self._water_moves, enabled=self._config.water.enabled
        ):
            self._toggle_water()
        imgui.set_item_tooltip(_MOVING_WATER_TIP)
        imgui.separator()
        self._draw_moving_quality_items()
        imgui.separator()
        self._popouts.draw_menus(panels, self._config)
        imgui.end_menu()

    def _draw_moving_quality_items(self) -> None:
        """The switch for a lighter picture while something moves, and what it leaves out."""
        quality = self._moving_quality
        if imgui.menu_item_simple(_FASTER_LABEL, selected=quality.is_on):
            quality.is_on = not quality.is_on
        imgui.set_item_tooltip(_FASTER_TIP)
        if not imgui.begin_menu("While moving", quality.is_on):
            return
        if imgui.menu_item_simple(_SMALLER_LABEL, selected=quality.is_smaller):
            quality.is_smaller = not quality.is_smaller
        imgui.set_item_tooltip(_SMALLER_TIP)
        if quality.is_smaller:
            self._draw_moving_slider(
                "smaller_sharpness", _SHARPNESS_LABEL, _SHARPNESS_TIP, _SHARPNESS_RANGE)
        if imgui.menu_item_simple(_GPU_LIGHTS_LABEL, selected=quality.lights_on_gpu):
            quality.lights_on_gpu = not quality.lights_on_gpu
        imgui.set_item_tooltip(_GPU_LIGHTS_TIP)
        imgui.separator_text("Buildings in water")
        for kind, tooltip in _MIRROR_TIPS.items():
            if imgui.menu_item_simple(kind.value, selected=kind is quality.mirror):
                quality.mirror = kind
            imgui.set_item_tooltip(tooltip)
        if quality.mirror is MirrorKind.FLIPPED:
            self._draw_moving_slider(
                "flipped_brightness", _FLIPPED_BRIGHTNESS_LABEL, _FLIPPED_BRIGHTNESS_TIP,
                _FLIPPED_BRIGHTNESS_RANGE)
        imgui.end_menu()

    def _draw_moving_slider(
        self, name: str, label: str, tooltip: str, limits: t.Tuple[float, float]
    ) -> None:
        """A slider for a MovingQuality field; dragging it shows the lighter picture."""
        changed, value = imgui.slider_float(
            label, getattr(self._moving_quality, name), *limits, "%.2f")
        imgui.set_item_tooltip(tooltip)
        if changed:
            setattr(self._moving_quality, name, value)
            self._revision += 1

    def _draw_window_menu(self) -> None:
        if not imgui.begin_menu("Window"):
            return
        if imgui.menu_item_simple("Close all panels"):
            self._popouts.close_all()
        imgui.end_menu()

    def _draw_status_bar(self) -> None:
        """Status, progress of background work, fps and view quality along the bottom edge."""
        viewport = imgui.get_main_viewport()
        height = imgui.get_frame_height_with_spacing()
        bottom = viewport.work_pos.y + viewport.work_size.y
        imgui.set_next_window_pos((viewport.work_pos.x, bottom - height))
        imgui.set_next_window_size((viewport.work_size.x, height))
        imgui.begin("##status", None, _STATUS_BAR_FLAGS)
        busy = self._job is not None or self._pending
        imgui.text_colored(_BUSY_COLOR if busy else _READY_COLOR, self._status)
        imgui.same_line()
        if self._job is not None:
            draw_progress()
            imgui.same_line()
        loading = self._skyline.progress
        if loading is not None:
            imgui.text_colored(_BUSY_COLOR, f"  {loading.label}")
            imgui.same_line()
            draw_progress(loading.done, loading.total)
            imgui.same_line()
        elif self._skyline.error:
            imgui.text_colored(_BUSY_COLOR, f"  {self._skyline.error}")
            imgui.same_line()
        view = _VIEW_QUALITIES[self._view_quality]
        if self._match_export:
            view += ", export brightness"
        imgui.text_disabled(f"   {self._fps():.0f} fps   view: {view}   {_CAMERA_HINT}")
        imgui.end()

    def _fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        return (len(self._frame_times) - 1) / span if span > 0 else 0.0

    # ------------------------------------------------------------------
    # Edit routing and background work
    # ------------------------------------------------------------------

    def _route(self, edits: t.List[str]) -> None:
        """Send this frame's edits to the cheapest work that covers them."""
        if not edits:
            return
        self._revision += 1
        if LIGHTS in edits:
            self._view.refresh_lights()
        if WINDOWS in edits:
            self._view.refresh_windows()
        now = time.perf_counter()
        for work in (PLACEMENT, GEOMETRY):
            if work in edits:
                self._pending[work] = now
                self._status = "Waiting for you to finish dragging..."

    def _follow_skyline(self) -> None:
        """Load real buildings where the view is centered, and draw the ones that arrived."""
        if self._skyline.follow(self._orbit.pivot):
            self._pending.setdefault(GEOMETRY, 0.0)

    def _poll_jobs(self) -> None:
        """Finish a completed job, then start the next debounced one."""
        if self._job is not None and self._job.done:
            self._finish_job(self._job)
            self._job = None
        if self._job is not None or not self._pending:
            return
        now = time.perf_counter()
        ready = [w for w, at in self._pending.items() if now - at >= _DEBOUNCE_S]
        work = max_work(ready)
        if work is None:
            return
        del self._pending[work]
        snapshot = copy.deepcopy(self._config)
        if work == PLACEMENT:
            self._status = "Re-placing lights..."
            self._job = _Job(PLACEMENT, lambda: (_replace_lights(self._scene, snapshot), snapshot))
        else:
            self._status = "Rebuilding geometry..."
            self._job = _Job(GEOMETRY, lambda: self._build_geometry(snapshot))

    def _build_geometry(self, config: SceneConfig) -> t.Any:
        """Static geometry a config asks for, on its ground (runs on a job thread).

        Terrain and water come from the cache after the first download, so a
        color edit doesn't wait on them.
        """
        ground = load_ground(config, self._scene.camera, self._cache_dir)
        scene = copy.copy(self._scene)
        scene.buildings = self._skyline.get_buildings(config)
        return build_city_geometry(scene, config, ground.terrain, ground.water)

    def _finish_job(self, job: _Job) -> None:
        if job.error is not None:
            self._status = f"Failed: {job.error}"
            return
        problem = ""
        self._revision += 1
        if job.kind == PLACEMENT:
            self._view.set_lights(*job.result)
        else:
            self._view.set_geometry(job.result)
            self._orbit.set_terrain(job.result.terrain)
            problem = _get_water_problem(self._config, job.result.water)
        self._status = (problem or "Ready") if not self._pending else self._status

    def _undo(self) -> None:
        """Take back the newest change and redo the work it caused."""
        self._route(self._history.undo())
        self._status = f"Undid a change ({len(self._history)} left to undo)"

    # ------------------------------------------------------------------
    # Save / Export
    # ------------------------------------------------------------------

    def _save(self) -> None:
        write_config(self._config, self._config_path)
        self._status = f"Saved {self._config_path.name} {time.strftime('%H:%M:%S')}"

    def _open_save_dialog(self) -> None:
        """Show Save As, starting at the current config file."""
        self._save_dialog.open((self._config_path or _DEFAULT_SAVE_PATH).resolve())

    def _poll_save_dialog(self) -> None:
        """Save to the path picked in Save As, which becomes the Save target."""
        path = self._save_dialog.poll()
        if path is None:
            return
        self._config_path = path
        self._save()

    def _export_size(self) -> t.Tuple[int, int]:
        """(width, height) in pixels of the quality preset Export renders at."""
        preset = self._config.quality_presets[self._quality]
        return preset.width, preset.height

    def _export(self) -> None:
        size = self._export_size()
        image = self._view.render_image(
            self._camera(*size), size, vibe=self._get_vibe_config(), motion=self._weather.motion,
            water_time=self._water_time, patch_m=self._patch_m)
        out = self._get_output_path("studio", "png")
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(out)
        self._status = f"Exported {out}"

    def _get_output_path(self, kind: str, extension: str) -> Path:
        """Where an export made now goes."""
        region = self._config.region_name or "city"
        return Path("output") / f"{region}_{kind}_{time.strftime('%Y%m%d_%H%M%S')}.{extension}"

    # ------------------------------------------------------------------
    # Video
    # ------------------------------------------------------------------

    def _open_video_panel(self) -> None:
        """Show the video's options, with cars and clouds moving if they do in the view."""
        self._video_panel.open(self._car_travel is not None, self._weather_moves)

    def _get_video_scene(self) -> VideoScene:
        """What the scene has for a video, and what keeps one from starting."""
        water, has_water = self._config.water, self._view.has_water
        is_busy = self._job is not None or self._pending or self._skyline.progress is not None
        return VideoScene(
            wave_period_s=get_wave_period(water) if has_water else None,
            has_cars=self._view.has_cars,
            has_clouds=self._config.weather.clouds.enabled,
            has_patches=has_water and water.patches > 0.0 and water.patch_speed > 0.0,
            problem="The city is still being built" if is_busy else "",
        )

    def _start_video(self) -> None:
        """Start writing a video of the view as it is now."""
        settings, scene = self._video_panel.settings, self._get_video_scene()
        preset = self._config.quality_presets[settings.preset]
        size = preset.width, preset.height
        start = CityMoment(
            self._water_time, self._patch_m, self._view.get_still_weather(self._weather.motion),
            self._car_travel, 0.0 if self._shimmer else None)
        camera = self._camera(*size)
        video = VideoLoop(
            self._config, settings, start, get_duration(settings, scene.wave_period_s),
            self._scene.camera.target[:2], camera.get_right(), self._view.has_water)
        try:
            self._recorder = VideoRecorder(
                self._view, video, camera, size, self._get_vibe_config(),
                self._get_output_path("loop", "mkv" if settings.is_lossless else "mp4"),
                settings.fps, settings.is_lossless)
        except Exception as error:  # noqa: BLE001 - shown in the status bar
            self._status = f"Video failed: {error}"
            return
        self._weather.stop()
        self._dragging = False

    def _write_video_frame(self, recorder: VideoRecorder) -> None:
        """Write the next frame, and go back to the live view after the last."""
        try:
            recorder.write_frame()
        except Exception as error:  # noqa: BLE001 - shown in the status bar
            self._stop_video(f"Video failed: {error}")
            return
        if recorder.is_finished:
            self._recorder = None
            self._resume_view(f"Exported {recorder.path}")

    def _stop_video(self, status: str) -> None:
        """Give up the video being written."""
        recorder, self._recorder = self._recorder, None
        try:
            recorder.cancel()
        except Exception as error:  # noqa: BLE001 - shown in the status bar
            status += f" ({error})"
        self._resume_view(status)

    def _resume_view(self, status: str) -> None:
        """Let the live view go on from where it was before a video."""
        self._last_water_time = time.perf_counter()
        self._video_panel.is_open = False
        self._revision += 1
        self._status = status

    # ------------------------------------------------------------------
    # Input (imgui handlers run first and stop events it wants)
    # ------------------------------------------------------------------

    def _on_pointer(self, event: dict) -> None:
        """Orbit on drag, pan on shift + drag; the camera rests while a video is written."""
        if self._recorder is not None:
            return
        xy = (event["x"], event["y"])
        if event["event_type"] == "pointer_down" and event["button"] == 1:
            self._dragging = True
        elif event["event_type"] == "pointer_up":
            self._dragging = False
        elif self._dragging:
            dx, dy = xy[0] - self._last_pointer[0], xy[1] - self._last_pointer[1]
            if "Shift" in event["modifiers"]:
                self._orbit.pan(dx, dy, int(self._canvas.get_logical_size()[0]))
            else:
                self._orbit.rotate(dx, dy)
        self._last_pointer = xy

    def _on_wheel(self, event: dict) -> None:
        """Zoom toward the pivot on scroll up, unless a video is being written."""
        if self._recorder is not None:
            return
        self._orbit.zoom(-event["dy"] / 100.0)


def _replace_lights(scene: t.Any, config: SceneConfig) -> t.Any:
    """Re-place every light on a shallow copy of the scene (thread-safe).

    Roads, zones, and buildings are shared read-only; the copy gets fresh
    light lists so the live scene is untouched until the swap.

    Args:
        scene: The live scene.
        config (SceneConfig): Config snapshot to place with.

    Returns:
        The re-placed scene copy.
    """
    placed = copy.copy(scene)
    placed.lights = []
    placed.car_pairs = []
    placed.traffic = None
    placed._light_index = None
    placed._lights_aabb = None
    populate_lights(placed, config, random.Random(config.seed))
    return placed
