"""Writes a looping video of the city to a file, one frame per call."""

import typing as t
from pathlib import Path

import imageio.v2 as imageio

from ..camera.camera import Camera
from ..config.vibe_schema import VibeConfig
from ..rendering.animate_service import open_video_writer
from .city_view import CityView
from .video_loop import VideoLoop, mix_pictures


class VideoRecorder:
    """A video being written. One frame per ``write_frame`` keeps the window alive."""

    def __init__(  # noqa: PLR0913 - one video's inputs, one caller (Studio)
        self, view: CityView, loop: VideoLoop, camera: Camera, size: tuple[int, int],
        vibe: VibeConfig | None, path: Path, fps: int, is_lossless: bool = False,
    ) -> None:
        """Open the file.

        Args:
            view: The city. Its settings, lights and geometry must stay as they are.
            loop: The frames.
            camera: Where they are seen from.
            size: (width, height) in pixels, both even.
            vibe: The vibe they are drawn with, if any.
            path: The file: .mkv if lossless, else .mp4.
            fps: Frames a second.
            is_lossless: Keep every pixel exactly.
        """
        self._view = view
        self._loop = loop
        self._camera = camera
        self._size = size
        self._vibe = vibe
        self.path = path
        self.done = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        open_writer = _open_lossless_writer if is_lossless else open_video_writer
        self._writer = open_writer(path, fps)

    @property
    def total(self) -> int:
        """Frames in the whole video."""
        return self._loop.frame_count

    @property
    def is_finished(self) -> bool:
        """True once every frame is written and the file is closed."""
        return self.done == self.total

    def write_frame(self) -> None:
        """Draw and write the next frame; the last one closes the file."""
        self._writer.append_data(mix_pictures([
            (share, self._view.render_moment(self._camera, self._size, moment, self._vibe))
            for share, moment in self._loop.get_pictures(self.done)]))
        if self.done + 1 == self.total:
            self._writer.close()
        self.done += 1

    def cancel(self) -> None:
        """Stop, and delete the unfinished file."""
        try:
            self._writer.close()
        finally:
            self.path.unlink(missing_ok=True)


def _open_lossless_writer(path: Path, fps: int) -> t.Any:
    """Open an FFV1 writer. It stores RGB, since video's usual YUV rounds colors.

    Slices let ffmpeg encode one frame on several cores.
    """
    return imageio.get_writer(
        str(path), fps=fps, codec="ffv1", pixelformat="bgr0", macro_block_size=1,
        ffmpeg_params=["-level", "3", "-g", "1", "-slices", "16", "-slicecrc", "1"])
