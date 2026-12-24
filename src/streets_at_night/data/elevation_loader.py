"""Download and cache ground elevation from public Terrarium tiles.

Source: the AWS Open Data "Terrain Tiles" set, 256 px Web Mercator PNG tiles at
``https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png``. No
API key. Each pixel encodes meters above sea level as
``R * 256 + G + B / 256 - 32768``; in the US the data is USGS 3DEP (about 10 m),
resampled to each zoom's pixel size.

Tiles are cached as downloaded under ``<cache_dir>/terrain/terrarium/``, and each
resampled grid under ``<cache_dir>/terrain/``, so a place downloads once.
"""

import hashlib
import io
import logging
import math
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from ..camera.coordinates import CoordinateTransformer

log = logging.getLogger(__name__)

TILE_URL: str = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
_TILE_PX: int = 256
_MAX_ZOOM: int = 15
_EQUATOR_M: float = 40075016.686
# Generic client name; the request carries nothing about the user.
_USER_AGENT: str = "streets-at-night"
_TIMEOUT_S: float = 30.0
# Bump when the resampling changes, so cached grids are rebuilt.
_GRID_VERSION: int = 3
# The tiles hold bad pixels, and nothing marks them. Some are holes up to 14 km
# deep, single or in small clumps: below sea level by this much, and as far again
# below the middle height of the pixels around them. A real sea floor is smooth
# enough to pass.
_HOLE_DEPTH_M: float = 50.0
# Others are streaks one or two pixels thin, up or down. A pixel is part of one
# when it leaves the ground beside it by at least _MIN_SPIKE_M, and either by more
# than this many times its own width (a 63 degree slope on both sides, which no
# mountain in the tested cities has) or by this many times the relief around it.
_MIN_SPIKE_M: float = 50.0
_SPIKE_SLOPE: float = 2.0
_SPIKE_RELIEF: float = 4.0
# Bad pixels take the middle height of a window this wide. An average would only
# smear a 10 km spike over its neighbors.
_WINDOW_PX: int = 9
_PIXELS_AT_ONCE: int = 50_000
# Ground above sea level steeper than this is reported: it is probably still bad.
_ODD_SLOPE: float = 3.0


def load_elevation_grid(
    xs: np.ndarray, ys: np.ndarray, transformer: CoordinateTransformer, cache_dir: Path
) -> np.ndarray:
    """Ground height at every point of a regular ENU grid, from cache or the tiles.

    Args:
        xs: (cols,) ENU x of the grid columns, evenly spaced, in meters.
        ys: (rows,) ENU y of the grid rows, same spacing as xs.
        transformer: ENU <-> WGS84 converter for the place.
        cache_dir: Region cache directory.

    Returns:
        (rows, cols) float32 meters above sea level.

    Raises:
        urllib.error.URLError: A tile could not be downloaded.
    """
    grid_path = cache_dir / "terrain" / f"grid_{_get_grid_key(xs, ys, transformer)}.npy"
    if grid_path.exists():
        return np.load(grid_path)
    east, north = np.meshgrid(xs, ys)
    lats, lons = transformer.enu_to_wgs84_batch(east, north)
    zoom = get_zoom(float(xs[1] - xs[0]), float(np.mean(lats)))
    px, py = get_world_pixels(lats, lons, zoom)
    tile_x0 = int(px.min()) // _TILE_PX
    tile_y0 = int(py.min()) // _TILE_PX
    mosaic = _get_mosaic(
        range(tile_x0, int(px.max()) // _TILE_PX + 1),
        range(tile_y0, int(py.max()) // _TILE_PX + 1),
        zoom, cache_dir,
    )
    pixel_m = _EQUATOR_M * math.cos(math.radians(float(np.mean(lats)))) / _TILE_PX / 2**zoom
    repaired = repair(mosaic, pixel_m)
    heights = sample_bilinear(repaired, px - tile_x0 * _TILE_PX, py - tile_y0 * _TILE_PX)
    count = int((repaired != mosaic).sum())
    if count:
        log.warning("Elevation: repaired %d bad points in the downloaded data.", count)
    _report_odd_ground(heights, float(xs[1] - xs[0]), lats, lons)
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(grid_path, heights)
    return heights


def get_zoom(spacing_m: float, lat: float) -> int:
    """The tile zoom whose pixels are closest in size to the grid spacing."""
    pixel_m_at_zoom_0 = _EQUATOR_M * math.cos(math.radians(lat)) / _TILE_PX
    return int(min(max(round(math.log2(pixel_m_at_zoom_0 / spacing_m)), 0), _MAX_ZOOM))


def get_world_pixels(
    lats: np.ndarray, lons: np.ndarray, zoom: int
) -> tuple[np.ndarray, np.ndarray]:
    """Web Mercator pixel coordinates of lat/lon points across the whole world at a zoom.

    Pixel (0, 0) is the north-west corner of tile (0, 0); tile (x, y) covers
    pixels [x * 256, (x + 1) * 256) and [y * 256, (y + 1) * 256).
    """
    world_px = _TILE_PX * 2**zoom
    px = (np.asarray(lons) + 180.0) / 360.0 * world_px
    mercator = np.arcsinh(np.tan(np.radians(lats)))
    py = (1.0 - mercator / math.pi) / 2.0 * world_px
    return px, py


def decode_terrarium(rgb: np.ndarray) -> np.ndarray:
    """Heights in meters from a Terrarium tile's (H, W, 3) uint8 pixels."""
    rgb = rgb.astype(np.float32)
    return rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0


def repair(heights: np.ndarray, pixel_m: float) -> np.ndarray:
    """Replace bad pixels with the middle height of the pixels around them.

    Args:
        heights: (H, W) meters above sea level.
        pixel_m: Width of a pixel in meters.

    Returns:
        A (H, W) copy without holes, spikes and thin pits.
    """
    deep = np.nonzero(heights < -_HOLE_DEPTH_M)
    middle, _ = _get_surroundings(heights, deep)
    is_hole = heights[deep] < middle - _HOLE_DEPTH_M
    filled = heights.copy()
    filled[deep] = np.where(is_hole, middle, heights[deep])

    # What sticks out of the ground, or into it, by less than three pixels' width.
    off = np.maximum(
        filled - _spread(_spread(filled, np.minimum), np.maximum),
        _spread(_spread(filled, np.maximum), np.minimum) - filled)
    odd = np.nonzero(off > _MIN_SPIKE_M)
    middle, relief = _get_surroundings(filled, odd)
    is_bad = (off[odd] > _SPIKE_SLOPE * pixel_m) | (off[odd] > _SPIKE_RELIEF * relief)
    bad = np.zeros(heights.shape, dtype=bool)
    bad[odd] = is_bad
    # The faint ends of a streak go with it.
    ends = _spread(_spread(bad, np.maximum), np.maximum) & (off > _MIN_SPIKE_M / 4.0)
    at = np.nonzero(bad | ends)
    filled[at] = _get_surroundings(filled, at)[0]
    return filled


def _spread(values: np.ndarray, pick: np.ufunc) -> np.ndarray:
    """The smallest or largest (``pick``) of each pixel and its eight neighbors."""
    for axis in (0, 1):
        lines = np.moveaxis(values, axis, 0)
        out = lines.copy()
        pick(out[1:], lines[:-1], out=out[1:])
        pick(out[:-1], lines[1:], out=out[:-1])
        values = np.moveaxis(out, 0, axis)
    return values


def _get_surroundings(
    heights: np.ndarray, at: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Middle height and relief (between the quartiles) of the window around pixels.

    Args:
        heights: (H, W) meters.
        at: Rows and columns of N pixels.

    Returns:
        ((N,) middle heights, (N,) reliefs) in meters.
    """
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(heights, _WINDOW_PX // 2, mode="edge"), (_WINDOW_PX, _WINDOW_PX))
    quartiles = np.zeros((3, len(at[0])), dtype=heights.dtype)
    for start in range(0, len(at[0]), _PIXELS_AT_ONCE):
        run = slice(start, start + _PIXELS_AT_ONCE)
        quartiles[:, run] = np.percentile(windows[at[0][run], at[1][run]], (25, 50, 75), axis=(1, 2))
    return quartiles[1], quartiles[2] - quartiles[0]


def _report_odd_ground(
    heights: np.ndarray, spacing: float, lats: np.ndarray, lons: np.ndarray
) -> None:
    """Warn about ground too steep to be real. Cliffs under the sea are left out."""
    low, high = _spread(heights, np.minimum), _spread(heights, np.maximum)
    rise = np.where(low > 0.0, high - low, 0.0)
    count = int((rise > 2.0 * _ODD_SLOPE * spacing).sum())
    if count:
        worst = np.unravel_index(rise.argmax(), rise.shape)
        log.warning(
            "Elevation: %d points still look wrong, the worst at %.4f, %.4f.",
            count, lats[worst], lons[worst])


def sample_bilinear(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear samples of image at pixel coordinates (pixel centers at +0.5).

    Args:
        image: (H, W) values.
        x: Column coordinates, any shape.
        y: Row coordinates, same shape as x.

    Returns:
        float32 samples, same shape as x; points past the edge take the edge value.
    """
    rows, cols = image.shape
    fx = np.clip(x - 0.5, 0.0, cols - 1.0)
    fy = np.clip(y - 0.5, 0.0, rows - 1.0)
    x0 = np.minimum(fx.astype(np.int64), cols - 2)
    y0 = np.minimum(fy.astype(np.int64), rows - 2)
    tx = fx - x0
    ty = fy - y0
    top = image[y0, x0] * (1.0 - tx) + image[y0, x0 + 1] * tx
    bottom = image[y0 + 1, x0] * (1.0 - tx) + image[y0 + 1, x0 + 1] * tx
    return (top * (1.0 - ty) + bottom * ty).astype(np.float32)


def _get_mosaic(tile_xs: range, tile_ys: range, zoom: int, cache_dir: Path) -> np.ndarray:
    """The tiles in tile_xs x tile_ys stitched into one height image, rows north first."""
    rows = [
        np.concatenate([_get_tile(zoom, x, y, cache_dir) for x in tile_xs], axis=1)
        for y in tile_ys
    ]
    return np.concatenate(rows, axis=0)


def _get_tile(zoom: int, x: int, y: int, cache_dir: Path) -> np.ndarray:
    """One tile's heights, downloading it the first time."""
    path = cache_dir / "terrain" / "terrarium" / str(zoom) / str(x) / f"{y}.png"
    if not path.exists():
        request = urllib.request.Request(
            TILE_URL.format(z=zoom, x=x, y=y), headers={"User-Agent": _USER_AGENT}
        )
        with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response:
            data = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    with Image.open(io.BytesIO(path.read_bytes())) as image:
        return decode_terrarium(np.asarray(image.convert("RGB")))


def _get_grid_key(xs: np.ndarray, ys: np.ndarray, transformer: CoordinateTransformer) -> str:
    """A short hash naming one grid: its origin, extent and point count."""
    parts = (
        _GRID_VERSION, transformer.origin_lat, transformer.origin_lon,
        float(xs[0]), float(xs[-1]), len(xs), float(ys[0]), float(ys[-1]), len(ys),
    )
    return hashlib.sha1(repr(parts).encode()).hexdigest()[:16]
