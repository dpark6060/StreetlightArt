# Radical
"""The water settings as the shaders' uniforms."""

import numpy as np
import pytest

from streets_at_night.config.water_schema import WaterConfig
from streets_at_night.gpu.water_frame import WATER_BLOCK, MirrorKind, get_quality, pack_water

_QUALITY = get_quality(MirrorKind.FULL, high_quality=False)


@pytest.mark.parametrize("mirror", MirrorKind)
def test_get_quality_keeps_the_mirror_and_sends_more_rays_for_high(mirror):
    # Act
    low, high = [get_quality(mirror, high_quality) for high_quality in (False, True)]

    # Assert
    assert low.mirror is high.mirror is mirror
    assert low.rays < high.rays


def test_pack_water_ripples_run_away_from_the_wind():
    # Act: a west wind
    values = WATER_BLOCK.unpack(pack_water(WaterConfig(), 270.0, _QUALITY))

    # Assert: east
    np.testing.assert_allclose(values["wind"][:2], [1.0, 0.0], atol=1e-6)


def test_pack_water_mirror_brightness_dims_only_buildings():
    # Act
    base, dimmed = [
        WATER_BLOCK.unpack(pack_water(WaterConfig(), 0.0, _QUALITY, brightness))
        for brightness in (1.0, 0.5)]

    # Assert
    np.testing.assert_allclose(dimmed["gains"] / base["gains"], [1.0, 0.5, 1.0, 1.0])


def test_pack_water_patches_drift_and_come_around():
    # Act: a quarter of their tile, and once more around it
    drifts = [
        WATER_BLOCK.unpack(pack_water(WaterConfig(), 0.0, _QUALITY, patch_m=patch_m))["drift"][0]
        for patch_m in (0.0, 2000.0, 10000.0)]

    # Assert
    np.testing.assert_allclose(drifts, [0.0, 0.25, 0.25])


def test_pack_water_steepness_and_size_follow_their_settings():
    # Act
    base, more = [
        WATER_BLOCK.unpack(pack_water(config, 0.0, _QUALITY))
        for config in (WaterConfig(ripple_strength=1.0, ripple_m=2.0),
                       WaterConfig(ripple_strength=2.0, ripple_m=4.0))]

    # Assert: twice as steep, and half as many tiles per meter
    np.testing.assert_allclose(more["waves"][:3] / base["waves"][:3], [0.5, 0.5, 2.0], rtol=1e-5)
