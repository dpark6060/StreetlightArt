"""Turn a picture of the full moon into the surface map Studio's vibes draw.

The picture is a square-pixel image of the whole disc on a transparent
background. The map keeps only its brightness, with the shading across the disc
evened out, as the phase slider does the shading. Run from the project root:

    uv run python tools/write_moon_map.py <picture.png>
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from streets_at_night.gpu.moon_map import MOON_MAP_PATH

SIZE = 2048  # pixels across the map, which the disc fills
EDGE = 0.975  # the picture's outline starts here, as a share of the radius
SHADING_WIDTH = 0.3  # blur that finds the shading, as a share of the radius
SHADING_REMOVED = 0.65  # 1 would also flatten the biggest seas


def cut_out_disc(picture: Image.Image) -> np.ndarray:
    """The disc's brightness on a SIZE square it fills, 0 to 1.

    Past EDGE the brightness there runs on outward, so no outline or
    background bleeds into the rim.
    """
    alpha = np.asarray(picture.getchannel("A")) > 128
    rows, cols = np.flatnonzero(alpha.any(axis=1)), np.flatnonzero(alpha.any(axis=0))
    disc = picture.convert("L").crop((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1))
    gray = np.asarray(disc.resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=float) / 255.0
    axis = (np.arange(SIZE) + 0.5) / SIZE * 2.0 - 1.0
    x, y = np.meshgrid(axis, axis)
    inward = np.minimum(1.0, EDGE / np.maximum(np.hypot(x, y), 1e-6))
    row, col = (((v * inward + 1.0) / 2.0 * SIZE).astype(int) for v in (y, x))
    return gray[row, col]


def even_out(gray: np.ndarray) -> np.ndarray:
    """Remove most of the shading across the disc, and spread the rest over 0 to 1."""
    blur = ImageFilter.GaussianBlur(SHADING_WIDTH * SIZE / 2.0)
    shading = Image.fromarray(np.round(gray * 255.0).astype(np.uint8)).filter(blur)
    flat = gray - SHADING_REMOVED * np.asarray(shading) / 255.0
    low, high = np.percentile(flat, (1.0, 99.0))
    return np.clip((flat - low) / (high - low), 0.0, 1.0)


def main() -> int:
    """Write the map."""
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    surface = even_out(cut_out_disc(Image.open(sys.argv[1]).convert("RGBA")))
    MOON_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(surface * 255.0).astype(np.uint8)).save(MOON_MAP_PATH)
    print(f"{MOON_MAP_PATH}: {MOON_MAP_PATH.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
