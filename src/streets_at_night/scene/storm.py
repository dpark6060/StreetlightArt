"""Lightning: when it flashes and where, how bright it is, and the shape of a bolt.

The live view's ``Storm`` draws flashes at random as time passes. A still picture
shows one flash picked by number (``pick_strike``), and a looping video a
``StormLoop``, whose flashes are drawn ahead. At most ``MAX_PULSES`` pulses to a flash and ``MIN_DARK_S`` of dark between flashes keep any one second at three
flashes or fewer, the limit of WCAG 2.3.1.
"""

import math
import random
from dataclasses import dataclass

import numpy as np

from ..config.weather_schema import LightningConfig

MAX_PULSES: int = 3
MIN_DARK_S: float = 1.0

# A pulse is gone to a third after this long. Real ones are far shorter than a frame.
_PULSE_FADE_S: float = 0.07
# Dark or dim time between the pulses of a flash.
_PULSE_GAP_S: tuple[float, float] = (0.06, 0.16)
# A flash without flicker rises and falls over these.
_SWELL_RISE_S: float = 0.12
_SWELL_FADE_S: float = 0.35
# After this many fade times a flash is over.
_FADES: float = 5.0

# Each half of a bolt strays from the straight line by this share of its length.
_BOLT_STRAY: float = 0.13
_BOLT_HALVINGS: int = 6
_BRANCH_CHANCE: float = 0.16
# A branch runs this share of the way its trunk still has to go.
_BRANCH_LENGTH: float = 0.45


@dataclass(frozen=True)
class Flash:
    """One lightning flash.

    Attributes:
        place: (2,) east and north, m.
        pulses: When each pulse starts after the first (s), and its strength.
        rise_s: How long a pulse takes to reach its strength.
        fade_s: How long it takes to fall to about a third.
        bolt_seed: Draws the bolt to the ground; None for a flash inside the clouds.
    """

    place: tuple[float, float]
    pulses: tuple[tuple[float, float], ...]
    rise_s: float
    fade_s: float
    bolt_seed: int | None

    @property
    def duration_s(self) -> float:
        """From its start until it is dark again."""
        return self.pulses[-1][0] + self.rise_s + _FADES * self.fade_s

    def get_level(self, start_s: float, end_s: float) -> float:
        """Mean brightness between two times after its start.

        A mean, because a pulse can be shorter than a frame: read at one instant,
        the same flash would look different at every frame rate.
        """
        if end_s <= start_s:
            return 0.0
        light = sum(
            strength * (self._sum_pulse(end_s - at) - self._sum_pulse(start_s - at))
            for at, strength in self.pulses)
        return light / (end_s - start_s)

    def _sum_pulse(self, seconds: float) -> float:
        """Light a pulse of strength 1 has given this long after it started."""
        if seconds <= 0.0:
            return 0.0
        risen = min(seconds, self.rise_s)
        light = risen**2 / (2.0 * self.rise_s) if self.rise_s > 0.0 else 0.0
        faded = max(seconds - self.rise_s, 0.0)
        return light + self.fade_s * (1.0 - math.exp(-faded / self.fade_s))


@dataclass(frozen=True)
class FlashLight:
    """A flash as one frame shows it."""

    flash: Flash
    level: float


def _draw_flash(rng: random.Random, config: LightningConfig, center: np.ndarray) -> Flash:
    """A random flash within the storm. Always takes the same number of draws."""
    angle = rng.uniform(0.0, math.tau)
    distance = config.radius_km * 1000.0 * math.sqrt(rng.random())
    count = rng.randint(1, MAX_PULSES)
    gaps = [rng.uniform(*_PULSE_GAP_S) for _ in range(MAX_PULSES)]
    strengths = [1.0] + [rng.uniform(0.3, 0.6) for _ in range(MAX_PULSES - 1)]
    has_bolt = rng.random() < config.bolt_share
    bolt_seed = rng.getrandbits(32)
    pulses = tuple((sum(gaps[:i]), strengths[i]) for i in range(count))
    return Flash(
        place=(float(center[0]) + distance * math.cos(angle),
               float(center[1]) + distance * math.sin(angle)),
        pulses=((0.0, 1.0),) if config.is_smooth else pulses,
        rise_s=_SWELL_RISE_S if config.is_smooth else 0.0,
        fade_s=_SWELL_FADE_S if config.is_smooth else _PULSE_FADE_S,
        bolt_seed=bolt_seed if has_bolt else None,
    )


def pick_strike(config: LightningConfig, center: np.ndarray) -> FlashLight | None:
    """The flash a still picture shows, or None when it shows none.

    Args:
        config: Lightning settings; ``still_strike`` picks the flash.
        center: (2,) middle of the storm, m.

    Returns:
        The flash at the brightness a camera left open through all of it records.
    """
    if not config.enabled or config.still_strike == 0:
        return None
    return FlashLight(_draw_flash(random.Random(config.still_strike), config, center), 1.0)


class Storm:
    """The live view's lightning. One flash at a time."""

    def __init__(self, seed: int, center: np.ndarray) -> None:
        """Start in the dark.

        Args:
            seed: Repeats the same storm for the same steps of time.
            center: (2,) its middle, m.
        """
        self._rng = random.Random(seed)
        self._center = center
        self._flash: Flash | None = None
        self._age_s = 0.0
        self._dark_s = 0.0
        self._wait = self._rng.expovariate(1.0)  # in mean waits, so a new frequency acts at once
        self.light: FlashLight | None = None

    def advance(self, config: LightningConfig, seconds: float) -> Flash | None:
        """Let time pass; ``light`` then holds what the frame shows.

        Args:
            config: Lightning settings.
            seconds: Time since the last call.

        Returns:
            The flash that began in this step, or None.
        """
        if not config.enabled:
            self._flash = self.light = None
            return None
        if self._flash is not None:
            self._continue_flash(self._flash, seconds)
            return None
        self.light = None
        self._dark_s += seconds
        if self._dark_s < MIN_DARK_S:
            return None
        self._wait -= seconds / max(60.0 / config.per_minute - MIN_DARK_S, 1e-3)
        if self._wait > 0.0:
            return None
        self._flash = _draw_flash(self._rng, config, self._center)
        self._wait = self._rng.expovariate(1.0)
        self._age_s = 0.0
        self._continue_flash(self._flash, seconds)
        return self._flash

    def _continue_flash(self, flash: Flash, seconds: float) -> None:
        """Move the flash on, and end it when it is dark."""
        start, self._age_s = self._age_s, self._age_s + seconds
        self.light = FlashLight(flash, flash.get_level(start, self._age_s))
        if self._age_s >= flash.duration_s:
            self._flash, self._dark_s = None, 0.0


class StormLoop:
    """The lightning of a looping video: flashes that all begin and end within it."""

    def __init__(
        self, config: LightningConfig, seed: int, center: np.ndarray, loop_s: float
    ) -> None:
        """Draw the flashes: at least one, if the loop has room for it.

        Args:
            config: Lightning settings.
            seed: Repeats the same storm.
            center: (2,) its middle, m.
            loop_s: How long the loop takes.
        """
        self._flashes: list[tuple[float, Flash]] = []  # when each begins, in order
        if not config.enabled:
            return
        rng = random.Random(seed)
        mean_wait = max(60.0 / config.per_minute - MIN_DARK_S, 1e-3)
        begin = MIN_DARK_S + rng.expovariate(1.0) * mean_wait
        while begin < loop_s:
            flash = _draw_flash(rng, config, center)
            if begin + flash.duration_s <= loop_s:
                self._flashes.append((begin, flash))
            begin += flash.duration_s + MIN_DARK_S + rng.expovariate(1.0) * mean_wait
        if not self._flashes:
            flash = _draw_flash(rng, config, center)
            spare = loop_s - flash.duration_s - MIN_DARK_S
            if spare >= 0.0:
                self._flashes.append((MIN_DARK_S + rng.uniform(0.0, spare), flash))

    def get_light(self, start_s: float, end_s: float) -> FlashLight | None:
        """The flash a frame shows, or None in the dark.

        Args:
            start_s: Seconds into the loop at which the frame before was drawn.
            end_s: Seconds into the loop at which this one is.
        """
        for begin, flash in self._flashes:
            if begin < end_s and start_s < begin + flash.duration_s:
                return FlashLight(flash, flash.get_level(start_s - begin, end_s - begin))
        return None


def build_bolt(seed: int, top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """A jagged path from a cloud to the ground, with branches.

    Args:
        seed: Draws the shape.
        top: (3,) where it starts, m.
        bottom: (3,) where it strikes, m.

    Returns:
        (S, 7) segments: start and end points, and brightness (1 for the trunk).
    """
    rng = np.random.default_rng(seed)
    trunk = _build_path(rng, top, bottom)
    parts = [_to_segments(trunk, 1.0)]
    for index in np.flatnonzero(rng.random(len(trunk) - 1) < _BRANCH_CHANCE):
        start = trunk[index]
        reach = (bottom - start) * _BRANCH_LENGTH * rng.uniform(0.4, 1.0)
        side = rng.normal(size=3) * np.linalg.norm(reach) * 0.35 * np.array([1.0, 1.0, 0.0])
        parts.append(_to_segments(_build_path(rng, start, start + reach + side), rng.uniform(0.15, 0.4)))
    return np.concatenate(parts)


def _build_path(rng: np.random.Generator, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """(P, 3) points between two ends: each half's middle pushed aside, over and over."""
    path = np.array([start, end], dtype=np.float64)
    stray = _BOLT_STRAY * np.linalg.norm(end - start)
    for _ in range(_BOLT_HALVINGS):
        middles = (path[:-1] + path[1:]) / 2.0 + rng.normal(size=(len(path) - 1, 3)) * stray * 0.5
        path = np.insert(path, np.arange(1, len(path)), middles, axis=0)
        stray /= 2.0
    return path


def _to_segments(path: np.ndarray, brightness: float) -> np.ndarray:
    """(P - 1, 7) segments along a path, thinning out toward its end."""
    fade = np.linspace(1.0, 0.6, len(path) - 1)
    return np.c_[path[:-1], path[1:], brightness * fade]
