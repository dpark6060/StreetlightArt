# Radical
"""Tests for streets_at_night.gpu.light_table: the vectorized path must equal
the per-LightSource packers (gpu_scene.pack_pool_lights / pack_sprites)."""

import copy
import random
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import SceneConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.devmode.synthetic_scene import build_synthetic_scene
from streets_at_night.gpu import light_table
from streets_at_night.gpu.gpu_scene import POOL_LIGHT_FLOATS, pack_pool_lights, pack_sprites
from streets_at_night.gpu.light_table import (
    CAR_CONE,
    CAR_POINT,
    DECAL_GROUND_MARGIN_M,
    PARKING,
    SIGN,
    STOREFRONT,
    STREETLIGHT,
    WALL,
    build_light_table,
    evaluate,
    set_light_ground,
    set_light_water,
)
from streets_at_night.models.car import CarLightPair
from streets_at_night.models.commercial import create_wall_light
from streets_at_night.models.illumination import BeamIllumination
from streets_at_night.models.light_source import LightSource, LightTag
from streets_at_night.models.road_types import RoadType
from streets_at_night.models.streetlight import StreetLight, config_to_fixture_profile
from streets_at_night.models.terrain import Terrain
from streets_at_night.models.water import Water, WaterBody, WaterKind
from streets_at_night.scene.bridge_decks import BridgeDecks, build_bridge_decks

_WIDTH = 896
# A frame four times as wide, standing in for the export the live view matches.
_REFERENCE_WIDTH = 4 * _WIDTH
# Grid points per pixel when a glow is summed by brute force.
_GLOW_SAMPLES_PER_PX = 8
# Columns of a pool record the per-light packer doesn't fill: the decal box.
_DECAL_BOX = slice(14, 16)
_NO_DECKS = BridgeDecks({})


@pytest.fixture(scope="module")
def placed():
    """A synthetic scene (every light kind), its config, and its camera."""
    config = dataclass_from_dict(SceneConfig, DEFAULTS)
    scene = build_synthetic_scene(config)
    for pair in scene.car_pairs:
        pair.resolve_facing(scene.camera.position)
    commercial = config.lights.commercial
    scene.add_lights([
        create_wall_light(np.array([x, -900.0, 2.5]), (255, 233, 196), brightness, commercial)
        for x, brightness in ((100.0, 0.5), (120.0, 0.65), (140.0, 0.8))
    ])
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
    """Pool records as the per-light packer writes them: no decal box, no raised share.

    Args:
        pools: (K, CITY_POOL_FLOATS) records.

    Returns:
        (K, POOL_LIGHT_FLOATS) copy with columns 14 and 15 set to 0.
    """
    out = pools[:, :POOL_LIGHT_FLOATS].copy()
    out[:, _DECAL_BOX] = 0.0
    return out


def test_build_light_table_covers_every_kind(placed, flat):
    # Arrange
    scene, config = placed

    # Act
    table = build_light_table(scene, config, flat, _NO_DECKS)

    # Assert
    kinds = set(table.kind.tolist())
    assert {STREETLIGHT, PARKING, SIGN, STOREFRONT, CAR_POINT, CAR_CONE, WALL} <= kinds
    assert len(table) == len(scene.lights)


def test_evaluate_pools_match_per_light_packer(placed, flat):
    # Arrange
    scene, config = placed
    table = build_light_table(scene, config, flat, _NO_DECKS)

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
    table = build_light_table(scene, config, flat, _NO_DECKS)

    # Act
    pools, _ = evaluate(table, config, scene.camera, _WIDTH)

    # Assert
    np.testing.assert_allclose(pools[:, 14], 0.0)
    np.testing.assert_allclose(pools[:, 15], DECAL_GROUND_MARGIN_M)


def test_evaluate_terrain_lifts_lights_but_not_their_height_above_ground(placed, flat, raised):
    """Positions gain the ground height; pole heights (pool shape, peak) don't change."""
    # Arrange
    scene, config = placed
    on_flat = build_light_table(scene, config, flat, _NO_DECKS)
    on_raised = set_light_ground(on_flat, raised, _NO_DECKS)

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
    table = build_light_table(scene, config, raised, _NO_DECKS)

    # Act
    pools, _ = evaluate(table, config, scene.camera, _WIDTH)

    # Assert — physical/cone pools reach a.x, directional cones a.z; the box stands on
    # the ground at the pole, so the pool's offset from it adds to the reach
    aim = table.aim[_pooled_mask(table, config, scene.camera)]
    reach = np.where(pools[:, 3] == 3.0, pools[:, 10], pools[:, 8]) + np.hypot(*aim.T)
    np.testing.assert_allclose(pools[:, 15], DECAL_GROUND_MARGIN_M + 0.5 * reach, rtol=1e-5)


def test_evaluate_decal_box_ignores_a_cliff_far_away(placed):
    """One steep spot elsewhere must not make every box tall: that costs the GPU 10x."""
    # Arrange: flat ground, but for one 10 km peak 90 km from the lights
    scene, config = placed
    heights = np.zeros((401, 401), dtype=np.float32)
    heights[20, 20] = 10000.0
    cliff = Terrain((-1e5, -1e5), 500.0, heights)

    # Act
    table = build_light_table(scene, config, cliff, _NO_DECKS)
    pools, _ = evaluate(table, config, scene.camera, _WIDTH)

    # Assert
    assert table.ground_slope > 10.0
    np.testing.assert_allclose(pools[:, 15], DECAL_GROUND_MARGIN_M)


def test_evaluate_a_pool_wider_than_the_slope_lookup_uses_the_steepest_slope(
    placed, raised, monkeypatch
):
    # Arrange
    scene, config = placed
    monkeypatch.setattr(light_table, "SLOPE_RADIUS_M", 0.0)
    table = build_light_table(scene, config, raised, _NO_DECKS)
    table.nearby_slope[:] = 0.0

    # Act
    pools, _ = evaluate(table, config, scene.camera, _WIDTH)

    # Assert
    assert (pools[:, 15] > DECAL_GROUND_MARGIN_M).all()


@pytest.mark.parametrize("reference_width", [None, _REFERENCE_WIDTH])
def test_evaluate_in_runs_equals_evaluating_all_at_once(
    placed, raised, monkeypatch, reference_width
):
    # Arrange
    scene, config = placed
    whole = build_light_table(scene, config, raised, _NO_DECKS)
    expected = evaluate(whole, config, scene.camera, _WIDTH, reference_width)
    monkeypatch.setattr(light_table, "_LIGHTS_PER_RUN", 37)
    cut = build_light_table(scene, config, raised, _NO_DECKS)

    # Act
    result = evaluate(cut, config, scene.camera, _WIDTH, reference_width)

    # Assert
    assert len(cut.runs) > 5
    np.testing.assert_array_equal(result[0], expected[0])
    np.testing.assert_allclose(result[1], expected[1], rtol=1e-4)


def _streetlight(road: int) -> LightSource:
    """A highway streetlight at the middle of the valley, belonging to a road (-1: none)."""
    return LightSource(
        position=np.array([0.0, 0.0, 13.0]), color=(255, 200, 120), brightness=1.0, size=0.0,
        glow_radius=0.0, illumination_intensity=1.0, illumination=BeamIllumination(150.0),
        tag=LightTag("streetlight", "highway", 0, road=road),
    )


def test_streetlight_on_a_bridge_stands_on_the_deck(placed, valley_bridge, valley_terrain):
    """Of two lights at one spot, the bridge's own is up on the deck and the other isn't."""
    # Arrange — deck at 100 m over a valley floor at 70 m
    synthetic, config = placed
    scene = SimpleNamespace(lights=[_streetlight(0), _streetlight(-1)], car_pairs=[])
    decks = build_bridge_decks(valley_bridge, valley_terrain)

    # Act
    table = build_light_table(scene, config, valley_terrain, decks)
    pools, _ = evaluate(table, config, synthetic.camera, _WIDTH)

    # Assert
    np.testing.assert_allclose(table.ground_z, [100.0, 70.0], atol=1.0)
    np.testing.assert_allclose(table.lift, [30.0, 0.0], atol=2.0)  # 8 m samples
    np.testing.assert_allclose(pools[:, 14], table.ground_z, rtol=1e-6)
    np.testing.assert_allclose(pools[:, 16], [1.0, 0.0])
    np.testing.assert_allclose(pools[:, 2] - pools[:, 14], pools[0, 11], rtol=1e-4)


def test_car_on_a_bridge_drives_on_the_deck(placed, valley_bridge, valley_terrain):
    """Every light of a car follows the road the car is on."""
    # Arrange — a synthetic car moved to the middle of the bridge
    synthetic, config = placed
    pair = copy.deepcopy(next(p for p in synthetic.car_pairs if isinstance(p, CarLightPair)))
    lights = pair.get_lights()
    middle = np.mean([light.position[:2] for light in lights[:2]], axis=0)
    for light in lights:
        light.position = light.position - np.array([*middle, 0.0])
    pair.road = 0
    scene = SimpleNamespace(lights=lights, car_pairs=[pair])
    decks = build_bridge_decks(valley_bridge, valley_terrain)

    # Act
    table = build_light_table(scene, config, valley_terrain, decks)

    # Assert
    assert len(table) == len(lights)
    np.testing.assert_allclose(table.ground_z, 100.0, atol=1.0)


def test_evaluate_sprites_match_per_light_packer(placed, flat):
    # Arrange
    scene, config = placed
    table = build_light_table(scene, config, flat, _NO_DECKS)

    # Act
    _, sprites = evaluate(table, config, scene.camera, _WIDTH)

    # Assert
    expected = pack_sprites(scene.lights, scene.camera, _WIDTH, config)
    np.testing.assert_allclose(_sorted(sprites), _sorted(expected), rtol=1e-5, atol=1e-6)


def test_evaluate_sprites_say_which_water_a_lamp_shows_in(placed, flat):
    """Cars show in none, and nothing else about a sprite changes."""
    # Arrange: water everywhere
    scene, config = placed
    polygon = shapely.box(-1e4, -1e4, 1e4, 1e4)
    water = Water((WaterBody(polygon, np.zeros((0, 2)), WaterKind.SEA),))
    dry = build_light_table(scene, config, flat, _NO_DECKS)

    # Act
    wet = set_light_water(dry, water, flat, [])
    _, dry_sprites = evaluate(dry, config, scene.camera, _WIDTH)
    _, wet_sprites = evaluate(wet, config, scene.camera, _WIDTH)

    # Assert
    is_car = (wet.kind == CAR_POINT) | (wet.kind == CAR_CONE)
    np.testing.assert_array_equal(np.isnan(wet.water_z), is_car)
    np.testing.assert_array_equal(dry_sprites[:, 3], 0.0)
    assert set(np.unique(wet_sprites[~np.isnan(wet_sprites[:, 3]), 3])) == {0.0}
    np.testing.assert_array_equal(
        np.delete(wet_sprites, 3, axis=1), np.delete(dry_sprites, 3, axis=1))
    assert set_light_water(wet, None, flat, []).water_z is None


def test_evaluate_brightness_edit_changes_only_that_pool(placed, flat):
    # Arrange — raise one pool's brightness range
    scene, config = placed
    table = build_light_table(scene, config, flat, _NO_DECKS)
    key, pool = table.groups[0]
    edited = copy.deepcopy(config)
    getattr(edited.lights.streetlights, key)[pool].profile.brightness_max *= 3.0
    group = 0
    in_pool = (table.kind == STREETLIGHT) & (table.group == group)

    # Act
    before, _ = evaluate(table, config, scene.camera, _WIDTH)
    after, _ = evaluate(table, edited, scene.camera, _WIDTH)

    # Assert — pool records are in table order for pooled lights
    pooled = in_pool[_pooled_mask(table, config, scene.camera)]
    assert np.all(after[pooled, 7] >= before[pooled, 7])
    assert np.any(after[pooled, 7] > before[pooled, 7])
    np.testing.assert_array_equal(after[~pooled], before[~pooled])


def test_evaluate_height_edit_moves_pole_tops_and_rescales_pool(placed, flat):
    # Arrange
    scene, config = placed
    table = build_light_table(scene, config, flat, _NO_DECKS)
    key, pool = table.groups[0]
    edited = copy.deepcopy(config)
    profile = getattr(edited.lights.streetlights, key)[pool].profile
    profile.height_min, profile.height_max = 20.0, 20.0
    group = 0
    pooled = ((table.kind == STREETLIGHT) & (table.group == group))[_pooled_mask(table, config, scene.camera)]

    # Act
    pools, _ = evaluate(table, edited, scene.camera, _WIDTH)

    # Assert
    np.testing.assert_allclose(pools[pooled, 2], 20.0)
    np.testing.assert_allclose(pools[pooled, 11], 20.0)


def test_evaluate_matches_packer_for_stretched_and_intersection_poles(placed, flat):
    """A road light and an intersection light as the placer makes them, against the table."""
    # Arrange
    synthetic, config = placed
    config = copy.deepcopy(config)
    cfg = config.lights.streetlights.highway[0].profile
    cfg.road_stretch, cfg.intersection_boost = 1.6, 2.0
    profile = config_to_fixture_profile(
        cfg, random.Random(1), config.lights.streetlights.color_temp_shift_k)
    profile.pool_index = 0
    lights = [
        StreetLight.create_from_profile(
            profile, np.array([x, 0.0, profile.height]), RoadType.HIGHWAY, direction, (1.0, -3.0))
        for x, direction in ((0.0, (0.6, 0.8)), (80.0, None))
    ]
    table = build_light_table(SimpleNamespace(lights=lights, car_pairs=[]), config, flat, _NO_DECKS)

    # Act
    pools, _ = evaluate(table, config, synthetic.camera, _WIDTH)

    # Assert
    expected = pack_pool_lights(lights, synthetic.camera, config)
    np.testing.assert_allclose(_without_decal_box(pools), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.hypot(pools[:, 12], pools[:, 13]), [1.6, 0.0], rtol=1e-6)


def _sum_glow_light(glow_px: float, atmos) -> float:
    """fs_sprite's glow for one sprite, summed over its square on a fine grid.

    Args:
        glow_px: Glow radius in pixels.
        atmos: Atmosphere config with the glow shape.

    Returns:
        Light per unit of glow peak, in px^2.
    """
    sigma = max(glow_px / 2.0 * atmos.glow_falloff_steepness, 0.5)
    knee = max(glow_px * 0.5, 1.0)
    margin = np.floor(glow_px * atmos.glow_cutoff_mult) + 2.0
    step = 1.0 / _GLOW_SAMPLES_PER_PX
    offsets = np.arange(-margin + step / 2.0, margin, step)
    distance = np.hypot(*np.meshgrid(offsets, offsets))
    gaussian = np.exp(-distance ** 2 / (2.0 * sigma ** 2))
    tail = 1.0 / (1.0 + (distance / knee) ** atmos.glow_wing_exponent)
    strength = atmos.glow_tail_strength
    return float(((1.0 - strength) * gaussian + strength * tail).sum() * step ** 2)


def test_evaluate_reference_width_equal_to_width_changes_nothing(placed, flat):
    """Matching a frame to itself is a no-op, so the match adds no light of its own."""
    # Arrange
    scene, config = placed
    table = build_light_table(scene, config, flat, _NO_DECKS)
    _, plain = evaluate(table, config, scene.camera, _WIDTH)

    # Act
    _, matched = evaluate(table, config, scene.camera, _WIDTH, reference_width=_WIDTH)

    # Assert
    np.testing.assert_allclose(matched, plain, rtol=1e-5)


def test_evaluate_reference_width_dims_one_pixel_cores_by_pixel_area(placed, flat):
    """A core at the 1 px floor in both frames covers 16x the share of a frame a
    quarter as wide, so it is drawn 16x dimmer there."""
    # Arrange
    scene, config = placed
    table = build_light_table(scene, config, flat, _NO_DECKS)
    _, reference = evaluate(table, config, scene.camera, _REFERENCE_WIDTH)
    floored = reference[:, 7] == 1.0

    # Act
    _, matched = evaluate(
        table, config, scene.camera, _WIDTH, reference_width=_REFERENCE_WIDTH
    )

    # Assert
    assert floored.sum() > 1000
    np.testing.assert_array_equal(matched[floored, 7], 1.0)
    np.testing.assert_allclose(matched[floored, 8], reference[floored, 8] / 16.0, rtol=1e-5)


def test_evaluate_reference_width_keeps_glows_too_small_for_this_frame(placed, flat):
    """A glow the reference frame draws is drawn here even under the 2 px cutoff
    that drops it otherwise; losing it would leave this frame darker."""
    # Arrange
    scene, config = placed
    table = build_light_table(scene, config, flat, _NO_DECKS)
    _, plain = evaluate(table, config, scene.camera, _WIDTH)
    _, reference = evaluate(table, config, scene.camera, _REFERENCE_WIDTH)
    dropped = (plain[:, 9] == 0.0) & (reference[:, 9] > 0.0)

    # Act
    _, matched = evaluate(
        table, config, scene.camera, _WIDTH, reference_width=_REFERENCE_WIDTH
    )

    # Assert
    assert dropped.sum() > 1000
    np.testing.assert_allclose(matched[dropped, 9], reference[dropped, 9] / 4.0, rtol=1e-5)
    np.testing.assert_array_equal(matched[:, 9] > 0.0, reference[:, 9] > 0.0)


@pytest.mark.parametrize("quantile", [0.0, 0.5])
def test_evaluate_reference_width_glow_keeps_its_share_of_the_frame(placed, flat, quantile):
    """A glow adds the same light to a frame 1/4 as wide as 1/16 of what it adds to
    the reference frame, summed pixel by pixel through the shader's own floors."""
    # Arrange — the smallest glow the reference frame draws, and a middling one
    scene, config = placed
    atmos = config.atmosphere
    table = build_light_table(scene, config, flat, _NO_DECKS)
    _, reference = evaluate(table, config, scene.camera, _REFERENCE_WIDTH)
    glowing = np.flatnonzero(reference[:, 9] > 0.0)
    target_px = np.quantile(reference[glowing, 9], quantile)
    row = glowing[np.argmin(np.abs(reference[glowing, 9] - target_px))]

    # Act
    _, matched = evaluate(
        table, config, scene.camera, _WIDTH, reference_width=_REFERENCE_WIDTH
    )

    # Assert
    reference_light = reference[row, 10] * _sum_glow_light(reference[row, 9], atmos)
    matched_light = matched[row, 10] * _sum_glow_light(matched[row, 9], atmos)
    assert matched_light == pytest.approx(reference_light / 16.0, rel=0.02)


def _pooled_mask(table, config, camera):
    """Which table rows produce a pool record (for indexing pool output)."""
    from streets_at_night.gpu.light_table import _attributes

    return _attributes(table, config, camera).model != 0
