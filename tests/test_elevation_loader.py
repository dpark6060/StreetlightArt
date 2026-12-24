# Radical
"""Tests for streets_at_night.data.elevation_loader: tile math, decoding, caching."""

import io
from unittest import mock

import numpy as np
import pytest
from PIL import Image

from streets_at_night.camera.coordinates import create_transformer
from streets_at_night.data.elevation_loader import (
    decode_terrarium,
    get_world_pixels,
    get_zoom,
    load_elevation_grid,
    repair,
    sample_bilinear,
)


def _encode_terrarium(height_m: float) -> bytes:
    """Build a 256 px Terrarium PNG whose every pixel encodes one height.

    Args:
        height_m: Height to encode, in meters.

    Returns:
        PNG file bytes.
    """
    value = height_m + 32768.0
    red, rest = divmod(value, 256.0)
    green = int(rest)
    blue = int(round((rest - green) * 256.0))
    rgb = np.empty((256, 256, 3), dtype=np.uint8)
    rgb[...] = (int(red), green, blue)
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, format="PNG")
    return out.getvalue()


@pytest.fixture
def mock_urlopen():
    """Patch the tile download (network) to serve a flat 345.5 m tile."""
    with mock.patch(
        "streets_at_night.data.elevation_loader.urllib.request.urlopen", autospec=True
    ) as urlopen:
        response = urlopen.return_value.__enter__.return_value
        response.read.return_value = _encode_terrarium(345.5)
        yield urlopen


@pytest.fixture
def grid():
    """A 5 x 5 grid, 50 m apart, around downtown San Bernardino, and its transformer."""
    xs = np.linspace(-100.0, 100.0, 5)
    return xs, xs.copy(), create_transformer(34.11, -117.30)


def test_decode_terrarium_reads_red_green_blue_as_meters():
    # Arrange — R*256 + G + B/256 - 32768 = 128*256 + 89 + 128/256 - 32768 = 89.5
    rgb = np.array([[[128, 89, 128]]], dtype=np.uint8)

    # Act
    height = decode_terrarium(rgb)

    # Assert
    assert height[0, 0] == pytest.approx(89.5)


def test_get_world_pixels_places_san_bernardino_in_its_tile():
    """34.11 N, 117.30 W is in zoom 11 tile (356, 817), the one fetched by hand."""
    # Act
    px, py = get_world_pixels(np.array([34.11]), np.array([-117.30]), 11)

    # Assert
    assert (int(px[0]) // 256, int(py[0]) // 256) == (356, 817)


@pytest.mark.parametrize(
    ("spacing_m", "lat", "expected"),
    [(58.6, 34.11, 11), (31.7, 34.11, 12), (1.0, 0.0, 15), (1e7, 0.0, 0)],
)
def test_get_zoom_picks_pixels_closest_to_spacing(spacing_m, lat, expected):
    # Act & Assert
    assert get_zoom(spacing_m, lat) == expected


def test_sample_bilinear_interpolates_between_pixel_centers():
    # Arrange
    image = np.array([[0.0, 10.0], [20.0, 30.0]], dtype=np.float32)

    # Act — pixel centers are at +0.5; (1.0, 1.0) is the middle of all four
    samples = sample_bilinear(image, np.array([0.5, 1.0, 1.5]), np.array([0.5, 1.0, 1.5]))

    # Assert
    np.testing.assert_allclose(samples, [0.0, 15.0, 30.0])


def test_repair_fills_stray_pixels_and_keeps_the_sea_floor():
    # Arrange: land at 12 m with a single hole and a clump of four, beside a sea floor
    # falling evenly to 300 m deep
    heights = np.full((40, 60), 12.0, dtype=np.float32)
    heights[:, 30:] = -10.0 * np.arange(30)
    broken = heights.copy()
    broken[5, 5] = -8809.0
    broken[20:22, 10:12] = -911.0

    # Act
    filled = repair(broken, 50.0)

    # Assert
    np.testing.assert_array_equal(filled, heights)
    assert broken[5, 5] == -8809.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_repair_removes_a_thin_streak_and_its_ends(sign):
    # Arrange: a row like Seattle's, on nearly flat ground
    ground = 300.0 + np.tile(np.arange(40, dtype=np.float32), (30, 1))
    broken = ground.copy()
    broken[12, 10:19] += sign * np.array([20, 220, 400, 300, 240, 370, 5, 330, 75])

    # Act
    filled = repair(broken, 50.0)

    # Assert
    np.testing.assert_allclose(filled, ground, atol=6.0)


def test_repair_leaves_steep_mountains_alone():
    """A sharp ridge with 45 degree sides, and a canyon as steep beside it."""
    # Arrange
    across = np.abs(np.arange(60) - 30.0)
    slope = np.where(across < 15, 15 - across, 0.0) - np.where(across > 25, across - 25, 0.0)
    ground = np.tile(1500.0 + 50.0 * slope, (40, 1)).astype(np.float32)

    # Act & Assert
    np.testing.assert_array_equal(repair(ground, 50.0), ground)


def test_load_elevation_grid_says_what_it_repaired(mock_urlopen, grid, tmp_path, caplog):
    # Arrange: tiles with a wall of bad ground too wide to repair, and stray holes
    xs, ys, transformer = grid
    heights = np.full((256, 256), 100.0)
    heights[:, ::40] = -9000.0
    heights[100:200, 100:200] = 5000.0
    value = heights + 32768.0
    rgb = np.stack([value // 256, value % 256, np.zeros_like(value)], axis=2).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, format="PNG")
    mock_urlopen.return_value.__enter__.return_value.read.return_value = out.getvalue()
    wide = np.linspace(-20000.0, 20000.0, 401)

    # Act
    load_elevation_grid(wide, wide, transformer, tmp_path)

    # Assert
    assert "repaired" in caplog.text
    assert "still look wrong" in caplog.text


def test_load_elevation_grid_returns_tile_heights_on_the_grid(mock_urlopen, grid, tmp_path):
    # Arrange
    xs, ys, transformer = grid

    # Act
    heights = load_elevation_grid(xs, ys, transformer, tmp_path)

    # Assert
    assert heights.shape == (5, 5)
    np.testing.assert_allclose(heights, 345.5)
    request = mock_urlopen.call_args.args[0]
    assert request.full_url.startswith("https://s3.amazonaws.com/elevation-tiles-prod/terrarium/")
    assert request.get_header("User-agent") == "streets-at-night"


def test_load_elevation_grid_second_load_downloads_nothing(mock_urlopen, grid, tmp_path):
    """Tiles and the resampled grid are cached, so a place downloads once."""
    # Arrange
    xs, ys, transformer = grid
    first = load_elevation_grid(xs, ys, transformer, tmp_path)
    mock_urlopen.reset_mock()

    # Act
    second = load_elevation_grid(xs, ys, transformer, tmp_path)

    # Assert
    mock_urlopen.assert_not_called()
    np.testing.assert_array_equal(second, first)
    assert list((tmp_path / "terrain" / "terrarium").rglob("*.png"))


def test_load_elevation_grid_reuses_cached_tiles_for_a_new_grid(mock_urlopen, grid, tmp_path):
    """A different grid over the same area resamples without downloading again."""
    # Arrange
    xs, ys, transformer = grid
    load_elevation_grid(xs, ys, transformer, tmp_path)
    mock_urlopen.reset_mock()

    # Act
    load_elevation_grid(xs[:3], ys[:3], transformer, tmp_path)

    # Assert
    mock_urlopen.assert_not_called()
