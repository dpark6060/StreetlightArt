"""The moon's surface map: how bright each part of its near side is."""

from pathlib import Path

import numpy as np
from PIL import Image

# Written by tools/write_moon_map.py. Git ignores it: the picture's license
# doesn't allow passing it on.
MOON_MAP_PATH: Path = Path(__file__).parents[3] / "assets" / "images" / "moon_map.png"


def load_moon_mips(path: Path = MOON_MAP_PATH) -> list[np.ndarray]:
    """Load the map at full size and every halving of it, down to one pixel.

    Args:
        path: A square grayscale image that the disc fills, a power of two wide.

    Returns:
        (S, S) uint8 arrays, 255 brightest, each half the size of the one before.
        Without the file, one white pixel: a plain moon.
    """
    if not path.exists():
        return [np.full((1, 1), 255, dtype=np.uint8)]
    with Image.open(path) as file:
        image = file.convert("L")
    halvings = image.width.bit_length()
    return [np.asarray(image.reduce(2**level)) for level in range(halvings)]
