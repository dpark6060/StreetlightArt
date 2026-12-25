# Radical
"""The ground made level under water."""

import numpy as np
import pytest
import shapely

from streets_at_night.models.terrain import Terrain
from streets_at_night.models.water import Water, WaterBody, WaterKind, level_terrain


@pytest.fixture
def slope() -> Terrain:
    """Ground that rises 1 m per 10 m to the east, from 100 m, on a 10 m grid."""
    heights = np.tile(100.0 + np.arange(11.0), (11, 1)).astype(np.float32)
    return Terrain(origin=(0.0, 0.0), spacing=10.0, heights=heights)


def _build_body(kind: WaterKind) -> WaterBody:
    """A square from (15, 15) to (75, 75), whose corners are its shore."""
    polygon = shapely.box(15.0, 15.0, 75.0, 75.0)
    return WaterBody(polygon, shapely.get_coordinates(polygon)[:4], kind)


@pytest.mark.parametrize("kind, lowest, highest", [
    (WaterKind.SEA, 0.0, 0.0), (WaterKind.LAKE, 101.5, 107.5),
])
def test_level_terrain_makes_seas_and_lakes_flat(slope, kind, lowest, highest):
    # Act
    leveled = level_terrain(slope, Water((_build_body(kind),)))

    # Assert: one height inside, everything outside as it was
    inside = leveled.heights[2:8, 2:8]
    assert np.ptp(inside) == 0.0
    assert lowest <= inside[0, 0] <= highest
    outside = np.ones((11, 11), dtype=bool)
    outside[2:8, 2:8] = False
    np.testing.assert_array_equal(leveled.heights[outside], slope.heights[outside])


def test_level_terrain_leaves_rivers_on_their_slope(slope):
    # Act
    leveled = level_terrain(slope, Water((_build_body(WaterKind.RIVER),)))

    # Assert
    np.testing.assert_array_equal(leveled.heights, slope.heights)


def test_level_terrain_flat_ground_stays_as_it_is():
    # Arrange
    flat = Terrain.flat((0.0, 0.0), 100.0)

    # Act & Assert
    assert level_terrain(flat, Water((_build_body(WaterKind.SEA),))) is flat
