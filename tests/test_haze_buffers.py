# Radical
"""Tests for the live shimmer's noise tiles and uniform block (no GPU)."""

import copy
import struct

import numpy as np
import pytest

from streets_at_night.config.schema import HeatHazeConfig
from streets_at_night.gpu.haze_buffers import (
    HAZE_BYTES,
    HAZE_FLOATS,
    HAZE_TILE_PX,
    MAX_HAZE_LAYERS,
    build_haze_tiles,
    get_haze_tile_key,
    pack_haze,
)


@pytest.fixture
def haze(default_scene_config) -> HeatHazeConfig:
    """The default heat haze settings (three layers)."""
    return default_scene_config.heat_haze


def _unpack(block: bytes) -> np.ndarray:
    """A packed Haze block as (vec4 index, component)."""
    return np.array(struct.unpack(f"<{HAZE_FLOATS}f", block)).reshape(-1, 4)


def test_build_haze_tiles_unit_strength_and_seamless(haze):
    # Act
    tiles = build_haze_tiles(haze).astype(np.float64)

    # Assert — the step across the wrap is no bigger than steps inside the tile
    assert tiles.shape == (len(haze.layers), HAZE_TILE_PX, HAZE_TILE_PX, 4)
    np.testing.assert_allclose(tiles[..., :2].std(axis=(1, 2)), 1.0, atol=1e-2)
    inside = np.abs(np.diff(tiles[..., :2], axis=2)).mean()
    across = np.abs(tiles[:, :, 0, :2] - tiles[:, :, -1, :2]).mean()
    assert across == pytest.approx(inside, rel=0.1)


@pytest.mark.parametrize("count", [0, MAX_HAZE_LAYERS + 1])
def test_build_haze_tiles_layer_count_the_shader_cannot_hold_raises(haze, count):
    # Arrange
    haze.layers = [haze.layers[0]] * count

    # Act / Assert
    with pytest.raises(ValueError, match="layers"):
        build_haze_tiles(haze)


def test_get_haze_tile_key_changes_only_with_the_noise(haze):
    # Arrange
    live = copy.deepcopy(haze)
    live.amplitude_px = 3.0
    live.layers[0].weight = 0.1
    live.layers[0].wind_y_pxs = 5.0
    grain = copy.deepcopy(haze)
    grain.layers[0].L0 *= 2.0

    # Act / Assert
    assert get_haze_tile_key(live) == get_haze_tile_key(haze)
    assert get_haze_tile_key(grain) != get_haze_tile_key(haze)


def test_pack_haze_scales_the_shift_with_the_output_width(haze):
    # Act
    hd, uhd = _unpack(pack_haze(haze, 1920, 0.0)), _unpack(pack_haze(haze, 3840, 0.0))

    # Assert
    assert len(pack_haze(haze, 1920, 0.0)) == HAZE_BYTES
    assert hd[0, 0] == pytest.approx(haze.amplitude_px)
    assert uhd[0, 0] == pytest.approx(2.0 * haze.amplitude_px)
    assert (hd[1, 0], uhd[1, 0]) == (1.0, 0.5)


def test_pack_haze_after_hours_still_moves_smoothly(haze):
    """The wind offset is wrapped, so a long session keeps sub-pixel motion."""
    # Arrange
    late, step = 36_000.0, 1.0 / 60.0

    # Act
    before = _unpack(pack_haze(haze, 1920, late))[2]
    after = _unpack(pack_haze(haze, 1920, late + step))[2]

    # Assert
    assert 0.0 <= before[1] < HAZE_TILE_PX
    moved = (after[1] - before[1]) % HAZE_TILE_PX
    assert moved == pytest.approx(haze.layers[0].wind_y_pxs * step, abs=1e-3)


def test_pack_haze_speed_scales_the_drift(haze):
    # Arrange
    haze.speed = 2.0

    # Act
    fast = _unpack(pack_haze(haze, 1920, 1.0))[2]
    haze.speed = 1.0

    # Assert
    np.testing.assert_allclose(fast[:2], _unpack(pack_haze(haze, 1920, 2.0))[2, :2])


def test_pack_haze_start_past_full_distance_never_divides_by_zero(haze):
    # Arrange
    haze.start_distance_m = haze.max_distance_m + 500.0

    # Act
    block = _unpack(pack_haze(haze, 1920, 0.0))

    # Assert
    assert block[0, 1] == 1.0
    assert block[1, 2] == haze.start_distance_m
