# Radical
"""Tests for streets_at_night.data.lidar_loader (no network)."""

from unittest import mock

import numpy as np
import pytest

from streets_at_night.data import lidar_loader
from streets_at_night.data.lidar_loader import (
    LidarTile,
    build_heights,
    get_survey_year,
    get_tiles,
    iter_tiles,
    load_lidar_tile,
)

_SIZE = 64


@pytest.fixture
def points() -> np.ndarray:
    """One point per pixel: ground at 100 m, and a 30 m building without ground under it."""
    col, row = np.meshgrid(np.arange(_SIZE) + 0.5, np.arange(_SIZE) + 0.5)
    z = np.full(col.shape, 100.0)
    kind = np.full(col.shape, 2.0)
    z[16:48, 16:48], kind[16:48, 16:48] = 130.0, 1.0
    return np.stack([col, row, z, kind], axis=-1).reshape(-1, 4)


def test_build_heights_measures_a_roof_above_the_ground_around_it(points):
    # Act
    heights = build_heights(points, _SIZE)

    # Assert
    assert heights.shape == (_SIZE, _SIZE)
    np.testing.assert_allclose(heights[20:44, 20:44], 30.0)
    np.testing.assert_allclose(heights[:12, :], 0.0)


def test_build_heights_ignores_noise_and_a_single_bird(points):
    # Arrange
    noise = [[5.5, 5.5, 900.0, 7.0]]
    bird = [[30.5, 30.5, 400.0, 1.0]]

    # Act
    heights = build_heights(np.concatenate([points, noise, bird]), _SIZE)

    # Assert
    assert heights.max() == pytest.approx(30.0)


def test_build_heights_without_ground_is_empty(points):
    # Act / Assert
    assert build_heights(points[points[:, 3] != 2.0], _SIZE).size == 0


@pytest.mark.parametrize(
    "name, year",
    [("NY_FEMAR2_Central_3_2018", 2018), ("USGS_LPC_CA_LosAngeles_2016_LAS_2018", 2016),
     ("IL_4County_Cook_2017", 2017), ("WA_KingCounty_B21", 2021), ("ARRA-GA", 0)],
)
def test_get_survey_year_reads_the_name(name, year):
    # Act / Assert
    assert get_survey_year(name) == year


def test_lidar_tile_sample_covers_its_tile_and_nothing_else():
    # Arrange: a tile raster numbered by row
    lat, lon = np.array([43.156]), np.array([-77.608])
    x, y = get_tiles(lat, lon)[0]
    origin = (x * 512 - lidar_loader.MARGIN_PX, y * 512 - lidar_loader.MARGIN_PX)
    side = 512 + 2 * lidar_loader.MARGIN_PX
    tile = LidarTile(origin, np.tile(np.arange(side, dtype=np.float32)[:, None], (1, side)))

    # Act
    inside = tile.sample(lat, lon)[0]
    outside = tile.sample(lat + 1.0, lon)[0]

    # Assert
    assert lidar_loader.MARGIN_PX <= inside < side - lidar_loader.MARGIN_PX
    assert np.isnan(outside)


def test_load_lidar_tile_without_a_survey_is_none_and_remembered(tmp_path):
    # Arrange
    (tmp_path / "skyline" / "lidar").mkdir(parents=True)

    # Act
    with mock.patch.object(
        lidar_loader, "_find_survey", autospec=True, return_value=None
    ) as mock_find:
        results = [load_lidar_tile((1, 2), tmp_path) for _ in range(2)]

    # Assert
    assert results == [None, None]
    mock_find.assert_called_once()


def test_iter_tiles_groups_points_by_tile():
    # Act
    groups = dict(iter_tiles(np.array([[5, 6], [1, 2], [5, 6]])))

    # Assert
    assert groups[(5, 6)].tolist() == [0, 2]
    assert groups[(1, 2)].tolist() == [1]
