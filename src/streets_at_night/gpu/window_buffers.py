"""Window table -> the two storage buffers the wall shader reads.

Layout must match ``WindowBuilding`` and ``window_floors`` in
shaders/city_buildings.wgsl.
"""

import numpy as np

from ..rendering.window_table import WindowTable

# Floats per building record: four vec4s.
WINDOW_BUILDING_FLOATS: int = 16
# Floats per floor record: Kelvin, lit probability.
WINDOW_FLOOR_FLOATS: int = 2


def pack_window_table(table: WindowTable) -> tuple[np.ndarray, np.ndarray]:
    """Pack a window table into per-building and per-floor float32 arrays.

    Both arrays have at least one row, since WebGPU storage buffers can't be
    empty.

    Args:
        table (WindowTable): Table over the scene's buildings, in the same
            order as the wall records' building indices.

    Returns:
        tuple[np.ndarray, np.ndarray]: (B, WINDOW_BUILDING_FLOATS) and
        (F, WINDOW_FLOOR_FLOATS) float32 arrays.
    """
    count = len(table.seed)
    buildings = np.zeros((max(count, 1), WINDOW_BUILDING_FLOATS), dtype=np.float32)
    columns = [
        table.floor_height, table.row_base, table.rows.astype(np.float32), table.pitch,
        table.width, table.height, table.side_margin, table.jitter_k,
        table.brightness_lo, table.brightness_hi, table.saturation, table.lit_fraction,
        table.mean_kelvin,
    ]
    for i, values in enumerate(columns):
        buildings[:count, i] = values
    buildings[:count, 13] = table.floor_start.astype(np.uint32).view(np.float32)
    buildings[:count, 14] = table.seed.astype(np.uint32).view(np.float32)

    floor_count = len(table.floor_kelvin)
    floors = np.zeros((max(floor_count, 1), WINDOW_FLOOR_FLOATS), dtype=np.float32)
    floors[:floor_count, 0] = table.floor_kelvin
    floors[:floor_count, 1] = table.floor_lit_p
    return buildings, floors
