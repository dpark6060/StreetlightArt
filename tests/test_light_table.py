# Radical
"""Tests for streets_at_night.gpu.light_table: the vectorized path must equal
the per-LightSource packers (gpu_scene.pack_pool_lights / pack_sprites)."""

import copy

import numpy as np
import pytest

from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import SceneConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.devmode.synthetic_scene import build_synthetic_scene
from streets_at_night.gpu.gpu_scene import pack_pool_lights, pack_sprites
from streets_at_night.gpu.light_table import (
    CAR_CONE,
    CAR_POINT,
    DECAL_GROUND_MARGIN_M,
    PARKING,
    SIGN,
    STOREFRONT,
    STREETLIGHT,
    build_light_table,
    evaluate,
    set_light_ground,
)
from streets_at_night.models.terrain import Terrain

_WIDTH = 896
# Columns of a pool record the per-light packer doesn't fill: the decal box.
_DECAL_BOX = slice(14, 16)


@pytest.fixture(scope="module")
def placed():
    """A synthetic scene (every light kind), its config, and its camera."""
    config = dataclass_from_dict(SceneConfig, DEFAULTS)
    scene = build_synthetic_scene(config)
    for pair in scene.car_pairs:
        pair.resolve_facing(scene.camera.get_forward())
    return scene, config


@pytest.fixture(scope="module")
def flat() -> Terrain:
    """Flat ground at 0 m, far wider than the synthetic scene."""
    return Terrain.flat((-1e5, -1e5), 2e5)


@pytest.fixture(scope="module")
def raised() -> Terrain:
    """Ground 250 m above sea level under the scene; one corner far away rises so the
    steepest triangle has slope 0.5 (equal rise along x and y, 0.5 / sqrt(2) each)."""
    heights = np.full((3, 3), 250.0, dtype=np.float32)
    heights[2, 2] = 250.0 + 0.5 * 1e5 / np.sqrt(2.0)
    return Terrain((-1e5, -1e5), 1e5, heights)


def _sorted(records: np.ndarray) -> np.ndarray:
    return records[np.lexsort(records[:, ::-1].T)]


def _without_decal_box(pools: np.ndarray) -> np.ndarray:
    """Pool records with the decal box columns zeroed, as the per-light packer leaves them.

    Args:
        pools: (K, POOL_LIGHT_FLOATS) records.

    Returns:
        A copy with columns 14 and 15 set to 0.
    """
    out = pools.copy()
    out[:, _DECAL_BOX] = 0.0
    return out


def test_build_light_table_covers_every_kind(placed, flat):
    # Arrange
    scene, config = placed

    # Act
    table = build_light_table(scene, config, scene.camera, flat)

    # Assert
    kinds = set(table.kind.tolist())
    assert {STREETLIGHT, PARKING, SIGN, STOREFRONT, CAR_POINT, CAR_CONE} <= kinds
    assert len(table) == len(scene.lights)


def test_evaluate_pools_match_per_light_packer(placed, flat):
    # Arrange
    scene, config = placed
    table = build_light_table(scene, config, scene.camera, flat)

    # Act
    pools, _ = evaluate(table, config, scene.camera, _WIDTH)

    # Assert
    expected = pack_pool_lights(scene.lights, scene.camera, config)
    np.testing.assert_allclose(
        _sorted(_without_decal_box(pools)), _sorted(expected), rtol=1e-5, atol=1e-6
    )


def test_evaluate_flat_ground_decal_box_is_margin_tall_at_zero(placed, flat):
    # Arrange
    scene, config = placed
    table = build_light_table(scene, config, scene.camera, flat)

    # Act
    pools, _ = evaluate(table, config, scene.camera, _WIDTH)

    # Assert
    np.testing.assert_allclose(pools[:, 14], 0.0)
    np.testing.assert_allclose(pools[:, 15], DECAL_GROUND_MARGIN_M)


def test_evaluate_terrain_lifts_lights_but_not_their_height_above_ground(placed, flat, raised):
    """Positions gain the ground height; pole heights (pool shape, peak) don't change."""
    # Arrange
    scene, config = placed
    on_flat = build_light_table(scene, config, scene.camera, flat)
    on_raised = set_light_ground(on_flat, raised)

    # Act
    flat_pools, flat_sprites = evaluate(on_flat, config, scene.camera, _WIDTH)
    pools, sprites = evaluate(on_raised, config, scene.camera, _WIDTH)

    # Assert
    np.testing.assert_allclose(pools[:, 2], flat_pools[:, 2] + 250.0, rtol=1e-6)
    np.testing.assert_allclose(sprites[:, 2], flat_sprites[:, 2] + 250.0, rtol=1e-6)
    np.testing.assert_array_equal(pools[:, 8:12], flat_pools[:, 8:12])
    np.testing.assert_allclose(pools[:, 14], 250.0)


def test_evaluate_decal_box_grows_with_reach_times_slope(placed, raised):
    """The box must still contain the ground at a pool's edge on the steepest slope."""
    # Arrange
    scene, config = placed
    table = build_light_table(scene, config, scene.camera, raised)

    # Act
    pools, _ = evaluate(table, config, scene.camera, _WIDTH)

    # Assert — physical/cone pools reach a.x, directional cones a.z
    reach = np.where(pools[:, 3] == 3.0, pools[:, 10], pools[:, 8])
    np.testing.assert_allclose(pools[:, 15], DECAL_GROUND_MARGIN_M + 0.5 * reach, rtol=1e-5)


def test_evaluate_sprites_match_per_light_packer(placed, flat):
    # Arrange
    scene, config = placed
    table = build_light_table(scene, config, scene.camera, flat)

    # Act
    _, sprites = evaluate(table, config, scene.camera, _WIDTH)

    # Assert
    expected = pack_sprites(scene.lights, scene.camera, _WIDTH, config)
    np.testing.assert_allclose(_sorted(sprites), _sorted(expected), rtol=1e-5, atol=1e-6)


def test_evaluate_brightness_edit_changes_only_that_pool(placed, flat):
    # Arrange — raise one pool's brightness range
    scene, config = placed
    table = build_light_table(scene, config, scene.camera, flat)
    key, pool = table.groups[0]
    edited = copy.deepcopy(config)
    getattr(edited.lights.streetlights, key)[pool].profile.brightness_max *= 3.0
    group = 0
    in_pool = (table.kind == STREETLIGHT) & (table.group == group)

    # Act
    before, _ = evaluate(table, config, scene.camera, _WIDTH)
    after, _ = evaluate(table, edited, scene.camera, _WIDTH)

    # Assert — pool records are in table order for pooled lights
    pooled = in_pool[_pooled_mask(table, config)]
    assert np.all(after[pooled, 7] >= before[pooled, 7])
    assert np.any(after[pooled, 7] > before[pooled, 7])
    np.testing.assert_array_equal(after[~pooled], before[~pooled])


def test_evaluate_height_edit_moves_pole_tops_and_rescales_pool(placed, flat):
    # Arrange
    scene, config = placed
    table = build_light_table(scene, config, scene.camera, flat)
    key, pool = table.groups[0]
    edited = copy.deepcopy(config)
    profile = getattr(edited.lights.streetlights, key)[pool].profile
    profile.height_min, profile.height_max = 20.0, 20.0
    group = 0
    pooled = ((table.kind == STREETLIGHT) & (table.group == group))[_pooled_mask(table, config)]

    # Act
    pools, _ = evaluate(table, edited, scene.camera, _WIDTH)

    # Assert
    np.testing.assert_allclose(pools[pooled, 2], 20.0)
    np.testing.assert_allclose(pools[pooled, 11], 20.0)


def _pooled_mask(table, config):
    """Which table rows produce a pool record (for indexing pool output)."""
    from streets_at_night.gpu.light_table import _attributes

    return _attributes(table, config).model != 0
