"""Plays thunder, as late after its flash as sound takes to arrive.

The sounds are written by tools/write_thunder.py. They play beside a vibe's song.
"""

import random
from dataclasses import dataclass
from pathlib import Path

from ..config.weather_schema import LightningConfig

_SOUND_DIR: Path = Path(__file__).parents[3] / "assets" / "sounds"
_SPEED_OF_SOUND: float = 343.0  # m/s
_VARIANTS: int = 2

# Farthest distance each kind of thunder is for (m), the last one's without end.
_KINDS: tuple[tuple[float, str], ...] = (
    (1500.0, "near"), (5000.0, "middle"), (float("inf"), "far"))

# Thunder loses half its loudness at this distance (m), and isn't heard past the second.
_HALF_LOUD_M: float = 3000.0
_HEARD_M: float = 25_000.0


@dataclass(frozen=True)
class _Clap:
    """Thunder on its way."""

    due_s: float
    distance_m: float
    pan: float


class ThunderPlayer:
    """Queues a clap per flash; no files or no sound device means silence."""

    def __init__(self) -> None:
        """Nothing is loaded until the first clap."""
        self._seconds = 0.0
        self._claps: list[_Clap] = []
        self._sounds: dict = {}  # file name -> loaded sound
        self.problem = ""

    def add_flash(self, distance_m: float, pan: float) -> None:
        """Queue the thunder of a flash that is on now.

        Args:
            distance_m: From the listener.
            pan: Where it is heard: -1 left, 1 right.
        """
        if distance_m < _HEARD_M:
            due = self._seconds + distance_m / _SPEED_OF_SOUND
            self._claps.append(_Clap(due, distance_m, pan))

    def advance(self, config: LightningConfig, seconds: float) -> None:
        """Let time pass, and play what has arrived.

        Args:
            config: Lightning settings, for the volume.
            seconds: Time since the last call.
        """
        self._seconds += seconds
        due = [clap for clap in self._claps if clap.due_s <= self._seconds]
        self._claps = [clap for clap in self._claps if clap.due_s > self._seconds]
        if not config.enabled or config.thunder == 0.0:
            return
        for clap in due:
            self._play(clap, config.thunder)

    def stop(self) -> None:
        """Silence the thunder and forget what is on its way."""
        self._claps = []
        for sound in self._sounds.values():
            sound.stop()

    def _play(self, clap: _Clap, volume: float) -> None:
        """Play one clap; ``problem`` says why it stays silent."""
        import pygame  # noqa: PLC0415 - only thunder and vibes need sound

        kind = next(name for limit, name in _KINDS if clap.distance_m < limit)
        name = f"thunder_{kind}_{random.randint(1, _VARIANTS)}.ogg"
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            if name not in self._sounds:
                self._sounds[name] = pygame.mixer.Sound(_SOUND_DIR / name)
            channel = self._sounds[name].play()
        except (pygame.error, FileNotFoundError) as exc:
            self.problem = f"no thunder: {exc}"
            return
        self.problem = ""
        if channel is not None:  # None while every channel is busy
            loud = volume * _HALF_LOUD_M / (_HALF_LOUD_M + clap.distance_m)
            channel.set_volume(loud * min(1.0, 1.0 - clap.pan), loud * min(1.0, 1.0 + clap.pan))
