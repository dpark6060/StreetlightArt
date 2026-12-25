"""The city's light as it arrives at the underside of the clouds.

Every lamp's light goes into a top-down grid, which is then blurred the way light
spreads on its way up: the higher the clouds, the wider and dimmer.
"""

import functools

import numpy as np

# Cells along each side of the map.
GLOW_CELLS: int = 256

# The map reaches this share of the city's width past it on every side, so the glow
# has room to fade out.
_MARGIN: float = 0.3

# Light at the underside for one unit of lamp output per square meter of ground. A
# look setting: a city core under low clouds comes out as bright as a dim street.
_GLOW_GAIN: float = 170.0


class SkyGlow:
    """The light of one city's lamps, ready to be read at any height."""

    def __init__(self, places: np.ndarray, output: np.ndarray) -> None:
        """Sort the lamps into the grid.

        Args:
            places: (N, 2) east and north of each lamp, m.
            output: (N, 3) linear light each gives.
        """
        low, high = (places.min(axis=0), places.max(axis=0)) if len(places) else (
            np.zeros(2), np.ones(2))
        self.side_m = float(max((high - low).max(), 1000.0)) * (1.0 + 2.0 * _MARGIN)
        self.corner = (low + high) / 2.0 - self.side_m / 2.0
        cells = np.clip(((places - self.corner) / self.side_m * GLOW_CELLS).astype(int), 0, GLOW_CELLS - 1)
        index = cells[:, 1] * GLOW_CELLS + cells[:, 0]
        grid = np.stack([
            np.bincount(index, output[:, i], GLOW_CELLS**2) for i in range(3)
        ]).reshape(3, GLOW_CELLS, GLOW_CELLS)
        # Twice as wide as the map, so light doesn't wrap around its edges.
        self._spectrum = np.fft.rfft2(grid, s=(2 * GLOW_CELLS, 2 * GLOW_CELLS))
        self.get_map = functools.lru_cache(maxsize=1)(self._build_map)

    def _build_map(self, height_m: float) -> np.ndarray:
        """The light at a height above the city.

        Args:
            height_m: Height of the clouds' underside.

        Returns:
            (GLOW_CELLS, GLOW_CELLS, 4) float16 linear light; rows run north.
        """
        cell = self.side_m / GLOW_CELLS
        steps = np.fft.fftfreq(2 * GLOW_CELLS, 1.0 / (2 * GLOW_CELLS)) * cell
        apart = steps[None, :] ** 2 + steps[:, None] ** 2
        # A level patch above a level one that shines evenly all around. Its share of
        # the light sums to 1 over the sky; a floor on the height keeps it from
        # falling between the grid's cells.
        height = max(height_m, cell)
        spread = height**2 / (np.pi * (apart + height**2) ** 2)
        light = np.fft.irfft2(self._spectrum * np.fft.rfft2(spread), s=apart.shape)
        out = np.zeros((GLOW_CELLS, GLOW_CELLS, 4), dtype=np.float16)
        out[:, :, :3] = np.moveaxis(light[:, :GLOW_CELLS, :GLOW_CELLS], 0, -1).clip(0.0) * _GLOW_GAIN
        return out
