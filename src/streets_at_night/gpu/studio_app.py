"""Studio: live GPU render of the whole city with settings menus.

`streets-at-night studio` loads the city scene (from the scene cache when
possible) and renders it starting from the config camera. All settings live in
a menu bar: File (Save, Save As, Export), Edit (Undo), one menu per settings
category whose items open settings panels (``gpu.studio_menus``, drawn by
``gpu.ui``), View, and Window. File and Edit items have keyboard shortcuts
(``gpu.ui.shortcuts``). Panels float, several can be open, and they dock
together; each has a Revert button. A status bar along the bottom shows
progress and fps. Drag to orbit, shift + drag to pan, scroll to zoom. Edits
re-render immediately; edits that move lights or change baked geometry are
redone in the background while the last frame stays on screen.
"""

import copy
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
from ..config.vibe_schema import NeonConfig
from ..devmode.config_writer import write_config
from ..placement.scene_builder import populate_lights
from ..scene.traffic import TRAFFIC_CLASSES, get_speeds
from ..scene_loader import load_terrain
from .camera_panel import CameraPanel
from .city_buffers import build_city_geometry
from .city_view import CityView
from .orbit_camera import OrbitCamera
from .renderer import get_device
from .skyline_loader import SkylineLoader
from .studio_menus import get_studio_entries
from .studio_spec import max_work
from .ui.history import EditHistory
from .ui.inspector import draw_inspector, revert_inspector
from .ui.popouts import PopoutManager
from .ui.registry import PanelEntry
from .ui.save_dialog import SaveConfigDialog
from .ui.shortcuts import MenuAction, Shortcut, draw_action_menu, get_shortcut_actions
from .vibes import SONG_PATHS, SongPlayer

_WINDOW_SIZE: t.Tuple[int, int] = (1600, 900)

_SAVE_KEYS = Shortcut(imgui.Key.s)
_SAVE_AS_KEYS = Shortcut(imgui.Key.s, shift=True)
_EXPORT_KEYS = Shortcut(imgui.Key.e)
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

# View > Vibe: looks laid over the whole picture, one panel each.
_VIBE_MENU: t.Tuple[str, ...] = ("Vibe",)
# Each vibe's name in SceneConfig and what it looks like.
_VIBES: t.Dict[str, str] = {
    "vaporwave": "Pink and indigo, with a huge sun on the horizon.",
    "cyberpunk": "Navy blocks, cyan and orange streets, and neon windows.",
}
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


def _revert_vibe(name: str, config: SceneConfig, saved: SceneConfig) -> t.List[str]:
    """Copy a vibe's settings back from saved."""
    return revert_inspector(getattr(config, name), getattr(saved, name))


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
        self._vibe = ""                              # name of the View > Vibe look that is on; session only
        self._song = SongPlayer()
        self._popouts = PopoutManager()
        self._history = EditHistory(config, _UNDO_LIMIT)
        self._save_dialog = SaveConfigDialog()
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
        self._status = "Uploading city..."
        terrain = load_terrain(config, scene.camera, cache_dir)
        self._view = CityView(scene, config, self._format, terrain, device)
        self._status = "Ready"
        self._imgui = ImguiRenderer(device, self._canvas)
        # Settings panels dock together into tabbed groups when dragged onto each other.
        imgui.get_io().config_flags |= imgui.ConfigFlags_.docking_enable
        self._imgui.set_gui(self._draw_ui)

        cam = scene.camera
        self._orbit = OrbitCamera.from_camera(
            cam, cam.near * _MIN_DISTANCE_NEAR_MULT, cam.far * _MAX_DISTANCE_FAR_MULT
        )
        self._orbit.set_terrain(terrain)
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
            self._song.stop()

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
        self._follow_skyline()
        self._poll_jobs()
        self._poll_save_dialog()
        target = self._context.get_current_texture().create_view()
        high_quality = _VIEW_QUALITIES[self._view_quality] == "High"
        reference_width = self._export_size()[0] if self._match_export else None
        shimmer_time = time.perf_counter() - self._start_time if self._shimmer else None
        self._view.draw(
            self._camera(width, height), target, (width, height), high_quality, reference_width,
            shimmer_time, self._drive_cars(), self._get_vibe(),
        )
        self._imgui.render()
        self._frame_times = [*self._frame_times[-29:], time.perf_counter()]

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

    def _get_vibe(self) -> t.Optional[NeonConfig]:
        """Settings of the vibe that is on, or None."""
        return getattr(self._config, self._vibe) if self._vibe else None

    def _toggle_vibe(self, name: str) -> None:
        """Switch a vibe and its song on, in place of any other, or off."""
        if self._vibe == name:
            self._vibe = ""
            self._song.stop()
            return
        self._vibe = name
        problem = self._song.start(SONG_PATHS[name])
        if problem:
            self._status = f"{name.capitalize()}, {problem}"

    # ------------------------------------------------------------------
    # Menus, panels, status bar
    # ------------------------------------------------------------------

    def _draw_ui(self) -> None:
        """Menu bar, open settings panels, status bar; records and routes every edit."""
        entries = get_studio_entries(self._config)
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
                _VIBE_MENU, name.capitalize(), functools.partial(self._draw_vibe_panel, name),
                functools.partial(_revert_vibe, name),
            )
            for name in _VIBES
        ]

    def _draw_vibe_panel(self, name: str, config: SceneConfig) -> t.List[str]:
        """The switch, then the vibe's settings; returns the work tag of each edit."""
        if imgui.checkbox("On", self._vibe == name)[0]:
            self._toggle_vibe(name)
        imgui.set_item_tooltip(_VIBES[name] + _VIBE_TIP)
        # The first group, the sun, starts unfolded.
        imgui.set_next_item_open(True, imgui.Cond_.appearing)
        return draw_inspector(getattr(config, name), name)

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
        imgui.separator()
        self._popouts.draw_menus(panels, self._config)
        imgui.end_menu()

    def _draw_window_menu(self) -> None:
        if not imgui.begin_menu("Window"):
            return
        if imgui.menu_item_simple("Close all panels"):
            self._popouts.close_all()
        imgui.end_menu()

    def _draw_status_bar(self) -> None:
        """Status, fps and view quality in a strip along the bottom edge."""
        viewport = imgui.get_main_viewport()
        height = imgui.get_frame_height_with_spacing()
        bottom = viewport.work_pos.y + viewport.work_size.y
        imgui.set_next_window_pos((viewport.work_pos.x, bottom - height))
        imgui.set_next_window_size((viewport.work_size.x, height))
        imgui.begin("##status", None, _STATUS_BAR_FLAGS)
        busy = self._job is not None or self._pending
        imgui.text_colored(_BUSY_COLOR if busy else _READY_COLOR, self._status)
        imgui.same_line()
        if self._skyline.status:
            imgui.text_colored(_BUSY_COLOR, f"  {self._skyline.status}")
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
        """Static geometry a config asks for, on its terrain (runs on a job thread).

        Terrain comes from the cache after the first download, so a color edit
        doesn't wait on it.
        """
        terrain = load_terrain(config, self._scene.camera, self._cache_dir)
        scene = copy.copy(self._scene)
        scene.buildings = self._skyline.get_buildings(config)
        return build_city_geometry(scene, config, terrain)

    def _finish_job(self, job: _Job) -> None:
        if job.error is not None:
            self._status = f"Failed: {job.error}"
            return
        if job.kind == PLACEMENT:
            self._view.set_lights(*job.result)
        else:
            self._view.set_geometry(job.result)
            self._orbit.set_terrain(job.result.terrain)
        self._status = "Ready" if not self._pending else self._status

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
        image = self._view.render_image(self._camera(*size), size, vibe=self._get_vibe())
        region = self._config.region_name or "city"
        out = Path("output") / f"{region}_studio_{time.strftime('%Y%m%d_%H%M%S')}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(out)
        self._status = f"Exported {out}"

    # ------------------------------------------------------------------
    # Input (imgui handlers run first and stop events it wants)
    # ------------------------------------------------------------------

    def _on_pointer(self, event: dict) -> None:
        """Orbit on drag, pan on shift + drag."""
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
        """Zoom toward the pivot on scroll up."""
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
