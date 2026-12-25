# Radical
"""Tests for lightning: when it flashes, how bright, and the shape of a bolt."""

import numpy as np
import pytest

from streets_at_night.config.weather_schema import LightningConfig
from streets_at_night.scene.storm import (
    MAX_PULSES,
    MIN_DARK_S,
    Flash,
    Storm,
    StormLoop,
    build_bolt,
    pick_strike,
)

_CENTER = np.array([1000.0, -500.0])
_STEP_S = 1.0 / 60.0


@pytest.fixture
def config() -> LightningConfig:
    """Lightning switched on."""
    return LightningConfig(enabled=True)


def _run(storm: Storm, config: LightningConfig, seconds: float) -> tuple[list[float], np.ndarray]:
    """Run a storm; when flashes began, and the brightness of every frame."""
    starts, levels = [], []
    for frame in range(int(seconds / _STEP_S)):
        if storm.advance(config, _STEP_S) is not None:
            starts.append(frame * _STEP_S)
        levels.append(0.0 if storm.light is None else storm.light.level)
    return starts, np.array(levels)


@pytest.mark.parametrize("per_minute", [3.0, 10.0])
def test_storm_flashes_as_often_as_asked(config, per_minute):
    # Arrange
    config.per_minute = per_minute

    # Act: long enough for about 300 flashes
    minutes = 300.0 / per_minute
    starts, _ = _run(Storm(1, _CENTER), config, minutes * 60.0)

    # Assert: a flash itself takes time too, so a little under
    assert len(starts) / minutes == pytest.approx(per_minute, rel=0.2)


def test_storm_never_flashes_more_than_three_times_a_second(config):
    """The limit of WCAG 2.3.1, at the highest frequency there is."""
    # Arrange
    config.per_minute = 30.0

    # Act
    starts, _ = _run(Storm(2, _CENTER), config, 600.0)

    # Assert
    assert MAX_PULSES <= 3
    assert min(np.diff(starts)) > MIN_DARK_S


def test_storm_switched_off_goes_dark_at_once(config):
    # Arrange
    storm = Storm(1, _CENTER)
    while storm.advance(config, _STEP_S) is None:
        pass

    # Act
    config.enabled = False
    storm.advance(config, _STEP_S)

    # Assert
    assert storm.light is None


def test_flash_gives_the_same_light_at_any_frame_rate():
    """A pulse is shorter than a slow frame."""
    # Arrange
    flash = Flash((0.0, 0.0), ((0.0, 1.0), (0.1, 0.5)), 0.0, 0.07, None)

    # Act: light added up over a second at 10 and 240 frames a second
    totals = [
        sum(flash.get_level(i / rate, (i + 1) / rate) / rate for i in range(rate))
        for rate in (10, 240)
    ]

    # Assert
    assert totals[0] == pytest.approx(totals[1])
    assert totals[0] == pytest.approx(1.5 * 0.07, rel=1e-3)


def test_smooth_flash_rises_and_fades_once(config):
    # Arrange
    config.is_smooth = True
    flash = pick_strike(LightningConfig(enabled=True, is_smooth=True, still_strike=4), _CENTER).flash

    # Act
    levels = np.array([flash.get_level(i * 0.02, (i + 1) * 0.02) for i in range(60)])

    # Assert: up to one peak, then down
    peak = levels.argmax()
    assert peak > 2
    assert np.all(np.diff(levels[: peak + 1]) > 0)
    assert np.all(np.diff(levels[peak:]) < 0)


def test_pick_strike_is_the_same_every_time_within_the_storm(config):
    # Arrange
    config.still_strike = 7

    # Act
    strike, again = pick_strike(config, _CENTER), pick_strike(config, _CENTER)

    # Assert
    assert strike == again
    assert np.linalg.norm(np.array(strike.flash.place) - _CENTER) <= config.radius_km * 1000.0


def test_pick_strike_zero_or_off_is_none(config):
    assert pick_strike(config, _CENTER) is None
    assert pick_strike(LightningConfig(still_strike=3), _CENTER) is None


def _run_loop(loop: StormLoop, seconds: float) -> np.ndarray:
    """The brightness of every frame of a loop, and of the one after it."""
    lights = [
        loop.get_light((frame - 1) * _STEP_S, frame * _STEP_S)
        for frame in range(round(seconds / _STEP_S) + 1)]
    return np.array([0.0 if light is None else light.level for light in lights])


@pytest.mark.parametrize("is_smooth", [False, True], ids=["flicker", "smooth"])
@pytest.mark.parametrize("seed", range(20))
def test_storm_loop_is_dark_where_its_ends_meet(config, seed, is_smooth):
    """No flash is cut off, and the one after the seam keeps its distance."""
    # Arrange
    config.per_minute, config.is_smooth = 30.0, is_smooth

    # Act
    levels = _run_loop(StormLoop(config, seed, _CENTER, 20.0), 20.0)

    # Assert
    assert levels.max() > 0.1
    assert not levels[: int(MIN_DARK_S / _STEP_S)].any()
    assert levels[-1] < 0.02


@pytest.mark.parametrize("seed", range(20))
def test_storm_loop_flashes_at_least_once(config, seed):
    """Lightning that is on shows, however rare it is."""
    config.per_minute = 0.5
    assert _run_loop(StormLoop(config, seed, _CENTER, 4.0), 4.0).max() > 0.1


def test_storm_loop_off_or_too_short_stays_dark(config):
    assert not _run_loop(StormLoop(config, 1, _CENTER, 1.0), 1.0).any()
    config.enabled = False
    assert not _run_loop(StormLoop(config, 1, _CENTER, 20.0), 20.0).any()


def test_build_bolt_runs_from_the_cloud_to_the_ground():
    # Arrange
    top, bottom = np.array([0.0, 0.0, 1500.0]), np.array([100.0, 50.0, 20.0])

    # Act
    bolt = build_bolt(5, top, bottom)

    # Assert: the trunk is the first 64 segments, joined end to end; branches are dimmer
    trunk, branches = bolt[:64], bolt[64:]
    np.testing.assert_allclose(trunk[0, :3], top)
    np.testing.assert_allclose(trunk[-1, 3:6], bottom)
    np.testing.assert_allclose(trunk[1:, :3], trunk[:-1, 3:6])
    assert len(branches) > 0
    assert branches[:, 6].max() < trunk[:, 6].min()
