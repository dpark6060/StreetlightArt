"""Ripples as a tile of slopes that repeats in space and in time.

A sum of waves with random phases, worked out with an FFT (Tessendorf, Simulating
Ocean Water). Every wave's frequency is rounded so that it turns a whole number of
times in a loop, so the ripples are back where they started without a cut. Slopes
are enough: at a city's scale no ripple's height can be seen.
"""

import numpy as np

# Side of the tile, in texels, and how many typical ripples lie side by side on it.
TILE: int = 256
RIPPLES_PER_TILE: float = 16.0

_SEED: int = 11
_GRAVITY: float = 9.81

# Ripples this much shorter than a typical one are left out (the texels hold 8).
_SHORTEST: float = 6.0

# Share of ripples that run in any direction, instead of with the wind.
_ANY_DIRECTION: float = 0.1


class WaveTile:
    """The ripples' random part: how strong each wave is, and where it starts."""

    def __init__(self) -> None:
        """Pick the waves. The tile's x axis points where the wind blows to."""
        counts = np.fft.fftfreq(TILE, 1.0 / TILE)  # waves across the tile
        x, y = counts[None, :], counts[:, None]
        number = np.hypot(x, y)
        number[0, 0] = 1.0
        # 1 for a typical ripple, 2 for one half as long.
        self._shortness = number / RIPPLES_PER_TILE
        power = np.exp(-1.0 / self._shortness**2) * self._shortness**-3.5
        power[self._shortness > _SHORTEST] = 0.0
        # The first half of each wave below runs against its direction.
        with_wind = (0.5 - 0.5 * x / number) ** 2
        power *= _ANY_DIRECTION + (1.0 - _ANY_DIRECTION) * with_wind
        power[0, 0] = 0.0
        rng = np.random.default_rng(_SEED)
        noise = rng.standard_normal((TILE, TILE)) + 1j * rng.standard_normal((TILE, TILE))
        start = noise * np.sqrt(power)
        mirrored = np.roll(start[::-1, ::-1], 1, axis=(0, 1)).conj()
        scale = TILE**2 / np.sqrt((np.abs(start) ** 2 + np.abs(mirrored) ** 2).sum())
        # Both slopes come out of one transform: east as its real part, north as the other.
        to_slopes = (1j * x - y) / number * scale
        self._start, self._mirrored = start * to_slopes, mirrored * to_slopes
        self._patches = np.fft.ifft2(self._start + self._mirrored).real

    def get_levels(self, time_s: float, ripple_m: float, loop_s: float) -> list[np.ndarray]:
        """The tile at a moment, and every halving of it.

        Args:
            time_s: Seconds into the loop.
            ripple_m: Length of a typical ripple, which sets how fast they run.
            loop_s: Seconds after which they repeat.

        Returns:
            (S, S, 4) float16 arrays, each half the size of the one before: slopes along
            and across the wind, the square of both, and the slopes along the wind at time
            0, which never change: the calm and rough patches. Squares average to 1 over
            the tile; in a smaller copy they tell how much of the slopes it has lost.
        """
        turns = np.sqrt(_GRAVITY * 2.0 * np.pi * self._shortness / ripple_m) * loop_s / (2.0 * np.pi)
        whole_turns = np.maximum(np.round(turns), 1.0)  # long ripples would stand still at 0
        spin = np.exp(2j * np.pi * whole_turns * (time_s / loop_s % 1.0))
        slopes = np.fft.ifft2(self._start * spin + self._mirrored * spin.conj())
        level = np.zeros((TILE, TILE, 4), dtype=np.float32)
        level[..., 0], level[..., 1] = slopes.real, slopes.imag
        level[..., 2] = level[..., 0] ** 2 + level[..., 1] ** 2
        level[..., 3] = self._patches
        levels = [level]
        while len(level) > 1:
            level = (level[::2, ::2] + level[1::2, ::2] + level[::2, 1::2] + level[1::2, 1::2]) / 4.0
            levels.append(level)
        return [level.astype(np.float16) for level in levels]
