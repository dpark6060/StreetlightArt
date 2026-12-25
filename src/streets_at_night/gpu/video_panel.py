"""Studio's File > Export Video window: the video's options, then its progress."""

from dataclasses import dataclass

from imgui_bundle import imgui

from ..config.schema import QualityPreset
from .ui.widgets import draw_progress
from .video_loop import MAX_FADE_SHARE, VideoSettings, get_duration

_TITLE: str = "Export Video"
_WIDTH: float = 440.0
_CONTROL_WIDTH: float = 210.0
_MAX_LOOPS: int = 10
_SECONDS_RANGE: tuple[float, float] = (2.0, 120.0)
_MIN_FADE_S: float = 0.1
_MAX_FADE_S: float = 15.0
_FRAME_RATES: tuple[int, ...] = (30, 60)
_FADE_TIP: str = (
    " The last frames fade into where they would have been before the start, so the video "
    "loops without a jump."
)


@dataclass(frozen=True)
class VideoScene:
    """What the scene has for a video.

    Attributes:
        wave_period_s: Seconds after which the waves repeat; None without waves.
        has_cars: There are cars.
        has_clouds: Clouds are on.
        has_patches: Calm patches drift over the water.
        problem: Why no video can be started now, or "".
    """

    wave_period_s: float | None
    has_cars: bool
    has_clouds: bool
    has_patches: bool
    problem: str


class VideoPanel:
    """The window and the settings picked in it, kept until Studio closes."""

    def __init__(self) -> None:
        """Start closed, with the default settings."""
        self.settings = VideoSettings()
        self.is_open = False

    def open(self, cars_move: bool, clouds_move: bool) -> None:
        """Open the window.

        Args:
            cars_move: Cars drive in the view.
            clouds_move: Clouds drift in the view.
        """
        if self.is_open:
            return
        self.is_open = True
        self.settings.cars_move = cars_move
        self.settings.clouds_move = clouds_move

    def draw(self, scene: VideoScene, presets: dict[str, QualityPreset]) -> bool:
        """Draw the options.

        Args:
            scene: What the scene has.
            presets: The quality presets, for their sizes.

        Returns:
            True when Export was clicked.
        """
        center = imgui.get_main_viewport().get_center()
        imgui.set_next_window_pos(center, imgui.Cond_.appearing, (0.5, 0.5))
        imgui.set_next_window_size((_WIDTH, 0.0), imgui.Cond_.appearing)
        expanded, self.is_open = imgui.begin(_TITLE, True)
        is_started = False
        if expanded:
            imgui.push_item_width(_CONTROL_WIDTH)
            self._draw_length(scene)
            self._draw_motion(scene)
            self._draw_picture(presets)
            imgui.pop_item_width()
            imgui.separator()
            imgui.begin_disabled(bool(scene.problem))
            is_started = imgui.button("Export")
            imgui.end_disabled()
            if scene.problem:
                imgui.same_line()
                imgui.text_disabled(scene.problem)
        imgui.end()
        return is_started

    def _draw_length(self, scene: VideoScene) -> None:
        """Whole wave periods, or seconds where there are no waves."""
        settings = self.settings
        imgui.separator_text("Length")
        if scene.wave_period_s is None:
            changed, seconds = imgui.slider_float(
                "Seconds", settings.seconds, *_SECONDS_RANGE, "%.1f")
            imgui.set_item_tooltip("No water moves here, so any length loops.")
            if changed:
                settings.seconds = min(max(seconds, _SECONDS_RANGE[0]), _SECONDS_RANGE[1])
            return
        changed, loops = imgui.slider_int("Wave periods", settings.loops, 1, _MAX_LOOPS)
        imgui.set_item_tooltip(
            "How often the waves repeat before the video does. One period is Ground > Water > "
            "Loop divided by its Speed.")
        if changed:
            settings.loops = min(max(loops, 1), _MAX_LOOPS)
        total = get_duration(settings, scene.wave_period_s)
        imgui.text_disabled(f"{settings.loops} x {scene.wave_period_s:.1f} s = {total:.1f} s")

    def _draw_motion(self, scene: VideoScene) -> None:
        """Moving or still, and the fades, for what the scene has."""
        settings = self.settings
        longest = min(get_duration(settings, scene.wave_period_s) * MAX_FADE_SHARE, _MAX_FADE_S)
        if scene.has_cars:
            imgui.separator_text("Cars")
            settings.cars_move = _draw_moving("cars", settings.cars_move)
            if settings.cars_move:
                settings.car_fade_s = _draw_fade("Car fade (s)", settings.car_fade_s, longest)
        if scene.has_clouds:
            imgui.separator_text("Clouds")
            settings.clouds_move = _draw_moving("clouds", settings.clouds_move)
        clouds_fade = scene.has_clouds and settings.clouds_move
        if clouds_fade or scene.has_patches:
            if not scene.has_clouds:
                imgui.separator_text("Calm patches on the water")
            label = "Cloud fade (s)" if clouds_fade else "Water patch fade (s)"
            settings.cloud_fade_s = _draw_fade(label, settings.cloud_fade_s, longest)

    def _draw_picture(self, presets: dict[str, QualityPreset]) -> None:
        """Size, frame rate and file format."""
        settings = self.settings
        if settings.preset not in presets:
            settings.preset = next(iter(presets))
        imgui.separator_text("Picture")
        if imgui.begin_combo("Size", _describe(settings.preset, presets)):
            for name in presets:
                if imgui.selectable(_describe(name, presets), name == settings.preset)[0]:
                    settings.preset = name
            imgui.end_combo()
        for index, fps in enumerate(_FRAME_RATES):
            if index > 0:
                imgui.same_line()
            if imgui.radio_button(f"{fps} fps", settings.fps == fps):
                settings.fps = fps
        if imgui.radio_button("MP4", not settings.is_lossless):
            settings.is_lossless = False
        imgui.set_item_tooltip("Plays anywhere. Fine detail such as rain loses a little.")
        imgui.same_line()
        if imgui.radio_button("Lossless", settings.is_lossless):
            settings.is_lossless = True
        imgui.set_item_tooltip(
            "Every pixel exactly as rendered, in a much bigger .mkv file (FFV1). VLC plays it; "
            "QuickTime doesn't.")


def draw_recording(done: int, total: int, name: str) -> bool:
    """Draw the progress of a video being written, over a dimmed window.

    Args:
        done: Frames written.
        total: Frames in all.
        name: The file's name.

    Returns:
        True when Cancel was clicked.
    """
    viewport = imgui.get_main_viewport()
    imgui.get_background_draw_list().add_rect_filled(
        viewport.pos, (viewport.pos.x + viewport.size.x, viewport.pos.y + viewport.size.y),
        imgui.get_color_u32((0.0, 0.0, 0.0, 0.5)))
    imgui.set_next_window_pos(viewport.get_center(), imgui.Cond_.always, (0.5, 0.5))
    flags = (
        imgui.WindowFlags_.no_collapse | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_saved_settings | imgui.WindowFlags_.always_auto_resize
        | imgui.WindowFlags_.no_docking)
    imgui.begin("Exporting video", None, flags)
    imgui.text(name)
    draw_progress(done, total)
    is_cancelled = imgui.button("Cancel")
    imgui.end()
    return is_cancelled


def _describe(name: str, presets: dict[str, QualityPreset]) -> str:
    """A preset's name and size."""
    return f"{name} ({presets[name].width} x {presets[name].height})"


def _draw_moving(what: str, is_moving: bool) -> bool:
    """Moving or Still; returns the choice."""
    imgui.push_id(what)
    if imgui.radio_button("Moving", is_moving):
        is_moving = True
    imgui.same_line()
    if imgui.radio_button("Still", not is_moving):
        is_moving = False
    imgui.pop_id()
    return is_moving


def _draw_fade(label: str, seconds: float, longest_s: float) -> float:
    """A fade's length; returns the new one. A longer video gives a cut one back."""
    shown = min(seconds, longest_s)
    changed, new = imgui.slider_float(label, shown, _MIN_FADE_S, longest_s, "%.1f")
    imgui.set_item_tooltip("How long the fade takes." + _FADE_TIP)
    return min(max(new, _MIN_FADE_S), longest_s) if changed else seconds
