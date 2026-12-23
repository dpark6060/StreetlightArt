"""Ground height on a regular ENU grid, interpolated exactly as the GPU draws it.

Each grid cell is two triangles split along the diagonal from its (col + 1, row)
corner to its (col, row + 1) corner. ``get_heights`` interpolates on those same
triangles, so anything placed with it sits on the drawn surface rather than a
smoother or rougher version of it.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Terrain:
    """Ground heights on a square-celled grid.

    Attributes:
        origin: ENU (x, y) of grid point (row 0, col 0), in meters.
        spacing: Distance between neighboring grid points, in meters.
        heights: (rows, cols) heights in meters above sea level; row r lies at
            y = origin_y + r * spacing and column c at x = origin_x + c * spacing.
    """

    origin: tuple[float, float]
    spacing: float
    heights: np.ndarray

    @classmethod
    def flat(cls, origin: tuple[float, float], size: float) -> "Terrain":
        """Flat ground at 0 m over a size x size square starting at origin."""
        return cls(origin, size, np.zeros((2, 2), dtype=np.float32))

    @property
    def is_flat(self) -> bool:
        """True when every grid point has the same height (terrain off)."""
        return bool(self.heights.min() == self.heights.max())

    @property
    def max_height(self) -> float:
        """Highest grid height in meters."""
        return float(self.heights.max())

    @property
    def max_slope(self) -> float:
        """Steepest triangle on the grid, as rise over run."""
        h = self.heights.astype(np.float64)
        lower = np.hypot(h[:-1, 1:] - h[:-1, :-1], h[1:, :-1] - h[:-1, :-1])
        upper = np.hypot(h[1:, 1:] - h[1:, :-1], h[1:, 1:] - h[:-1, 1:])
        return float(max(lower.max(), upper.max()) / self.spacing)

    def get_heights(self, xy: np.ndarray) -> np.ndarray:
        """Ground height under each point; points off the grid take the nearest edge.

        Args:
            xy: (N, 2) ENU points in meters.

        Returns:
            (N,) heights in meters.
        """
        h = self.heights
        rows, cols = h.shape
        gx = np.clip((xy[:, 0] - self.origin[0]) / self.spacing, 0.0, cols - 1.0)
        gy = np.clip((xy[:, 1] - self.origin[1]) / self.spacing, 0.0, rows - 1.0)
        col = np.minimum(gx.astype(np.int64), cols - 2)
        row = np.minimum(gy.astype(np.int64), rows - 2)
        u = gx - col
        v = gy - row
        # Converted after indexing: the grid is far bigger than most queries.
        h00 = h[row, col].astype(np.float64)
        h10 = h[row, col + 1].astype(np.float64)
        h01 = h[row + 1, col].astype(np.float64)
        h11 = h[row + 1, col + 1].astype(np.float64)
        lower = h00 + u * (h10 - h00) + v * (h01 - h00)
        upper = h11 + (1.0 - u) * (h01 - h11) + (1.0 - v) * (h10 - h11)
        return np.where(u + v <= 1.0, lower, upper)
