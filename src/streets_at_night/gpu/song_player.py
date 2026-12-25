"""Plays a vibe's song in a loop."""

from pathlib import Path

_FADE_OUT_MS: int = 600


class SongPlayer:
    """Loops a song through pygame's mixer; no file or no sound device means silence."""

    def __init__(self) -> None:
        """Nothing plays until ``start``."""
        self._is_playing = False

    def start(self, path: Path) -> str:
        """Play a song from its start, over and over, in place of the one playing.

        Args:
            path: The song.

        Returns:
            Why it stays silent, or "" when it plays.
        """
        self.stop()
        if not path.is_file():
            return f"no song at {path}"
        import pygame  # noqa: PLC0415 - only vibes need sound

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            pygame.mixer.music.load(path)
            pygame.mixer.music.play(loops=-1)
        except pygame.error as exc:
            return f"can't play the song: {exc}"
        self._is_playing = True
        return ""

    def stop(self) -> None:
        """Fade the song out in the background."""
        if self._is_playing:
            import pygame  # noqa: PLC0415 - as in start

            pygame.mixer.music.fadeout(_FADE_OUT_MS)
            self._is_playing = False
