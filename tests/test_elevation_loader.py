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
