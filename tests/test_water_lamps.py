# Radical
"""Which lamps show in the water."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from streets_at_night.gpu.water_lamps import SHORE_REACH_M, find_water_heights
from streets_at_night.models.terrain import Terrain
from streets_at_night.models.water import Water, WaterBody, WaterKind


@pytest.fixture
def lake() -> Water:
    """A lake east of x = 0, 1 km wide."""
    polygon = shapely.box(0.0, -500.0, 1000.0, 500.0)
    return Water((WaterBody(polygon, shapely.get_coordinates(polygon), WaterKind.LAKE),))


@pytest.fixture
def terrain() -> Terrain:
    """Level ground 12 m above the sea."""
    return Terrain(origin=(-2000.0, -2000.0), spacing=4000.0,
                   heights=np.full((2, 2), 12.0, dtype=np.float32))


def test_find_water_heights_lamps_by_and_over_the_water_show(lake, terrain):
    # Arrange: on the shore, on a bridge over it, and too far away
    xy = np.array([[-50.0, 0.0], [300.0, 0.0], [-SHORE_REACH_M - 1.0, 0.0]])

    # Act
    heights = find_water_heights(xy, lake, terrain, [])

    # Assert
    np.testing.assert_allclose(heights, [12.0, 12.0, np.nan])


def test_find_water_heights_a_building_in_between_hides_a_lamp(lake, terrain):
    # Arrange: one lamp behind a building, one on its wall by the water, one beside it
    building = SimpleNamespace(footprint=np.array(
        [[-60.0, -10.0], [-30.0, -10.0], [-30.0, 10.0], [-60.0, 10.0]]))
    xy = np.array([[-80.0, 0.0], [-30.0, 0.0], [-80.0, 40.0]])

    # Act
    heights = find_water_heights(xy, lake, terrain, [building])

    # Assert
    np.testing.assert_allclose(heights, [np.nan, 12.0, 12.0])


def test_find_water_heights_without_water_or_lamps(lake, terrain):
    # Act & Assert
    assert np.isnan(find_water_heights(np.zeros((3, 2)), Water(()), terrain, [])).all()
    assert len(find_water_heights(np.zeros((0, 2)), lake, terrain, [])) == 0
