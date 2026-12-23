# Radical
"""Tests for streets_at_night.scene.bridge_decks: the heights of raised roads."""

import numpy as np
import pytest

from streets_at_night.models.road_segment import BridgeSpan, RoadSegment
from streets_at_night.models.road_types import RoadType
from streets_at_night.models.terrain import Terrain
from streets_at_night.scene import bridge_decks
from streets_at_night.scene.bridge_decks import (
    CLEARANCE_M,
    MAX_GRADE,
    build_bridge_decks,
    get_raised_share,
)


@pytest.fixture
def flat() -> Terrain:
    """Flat ground at 0 m."""
    return Terrain.flat((-5000.0, -5000.0), 10000.0)


def _road(points, *spans) -> RoadSegment:
    """A 10 m wide road through 2D points with the given bridge spans."""
    return RoadSegment(
        geometry=np.array([[x, y, 0.0] for x, y in points]), road_type=RoadType.HIGHWAY,
        width=10.0, bridge_spans=tuple(spans),
    )


def _cross_road(x: float, *spans) -> RoadSegment:
    """A north-south road at x, 2 km long, with points 50 m either side of y = 0."""
    return _road([(x, -1000.0), (x, -50.0), (x, 50.0), (x, 1000.0)], *spans)


def _get_height(decks, road: int, distance: float, ground: float = 0.0) -> float:
    """Height of a road at a distance along it; ground when it isn't raised."""
    profile = decks.profiles.get(road)
    return ground if profile is None else float(np.interp(distance, profile.distance, profile.z))


def test_build_bridge_decks_without_bridges_raises_nothing(flat):
    """Roads read from data without bridge tags stay on the ground."""
    # Act
    decks = build_bridge_decks([_cross_road(0.0)], flat)

    # Assert
    assert decks.profiles == {}


def test_build_bridge_decks_spans_a_valley_in_a_straight_line(valley_bridge, valley_terrain):
    """The deck runs level from rim to rim, meeting the ground at both ends."""
    # Act
    profile = build_bridge_decks(valley_bridge, valley_terrain).profiles[0]

    # Assert — the plain is at 100 m and the valley floor at 70 m
    on_deck = (profile.distance >= 900.0) & (profile.distance <= 1100.0)
    assert np.ptp(profile.z[on_deck]) < 1.0
    assert profile.lift[on_deck].max() == pytest.approx(30.0, abs=2.0)  # 8 m samples
    assert profile.lift[[0, -1]].tolist() == [0.0, 0.0]


def test_build_bridge_decks_has_no_steps_along_a_road(valley_bridge, valley_terrain):
    """Height never changes faster than the steepest climb, ends included."""
    # Act
    profile = build_bridge_decks(valley_bridge, valley_terrain).profiles[0]

    # Assert
    grade = np.abs(np.diff(profile.z)) / np.diff(profile.distance)
    assert grade.max() <= MAX_GRADE + 1e-3


def test_build_bridge_decks_clears_the_road_below(flat):
    """An overpass rises to the clearance and its approaches carry it back down."""
    # Arrange
    overpass = _road([(-1000, 0), (-50, 0), (50, 0), (1000, 0)], BridgeSpan(1, 2, 1))

    # Act
    decks = build_bridge_decks([overpass, _cross_road(0.0)], flat)

    # Assert
    assert 1 not in decks.profiles
    assert _get_height(decks, 0, 1000.0) >= CLEARANCE_M - 1e-2
    assert _get_height(decks, 0, 940.0) > 1.0  # still coming down, off the bridge
    assert _get_height(decks, 0, 500.0) == pytest.approx(0.0, abs=0.01)


def test_build_bridge_decks_stacks_by_layer(flat):
    """A layer 2 bridge clears the layer 1 bridge it crosses, not just the ground."""
    # Arrange — a road on the ground, a bridge over it, a bridge over both
    ground = _road([(-1000, 0), (1000, 0)])
    middle = _cross_road(0.0, BridgeSpan(1, 2, 1))
    top = _road([(-1000, -1000), (-40, -40), (40, 40), (1000, 1000)], BridgeSpan(1, 2, 2))

    # Act
    decks = build_bridge_decks([ground, middle, top], flat)

    # Assert
    middle_z = _get_height(decks, 1, 1000.0)
    top_z = _get_height(decks, 2, 1000.0 * np.sqrt(2.0))
    assert middle_z >= CLEARANCE_M - 1e-2
    assert top_z >= middle_z + CLEARANCE_M - 1e-2


def test_build_bridge_decks_split_bridge_is_one_deck(valley_terrain, valley_bridge):
    """A bridge cut into two segments mid-valley has the heights of an uncut one."""
    # Arrange
    west = _road([(-1000, 0), (-100, 0), (0, 0)], BridgeSpan(1, 2, 1))
    east = _road([(0, 0), (100, 0), (1000, 0)], BridgeSpan(0, 1, 1))

    # Act
    whole = build_bridge_decks(valley_bridge, valley_terrain)
    split = build_bridge_decks([west, east], valley_terrain)

    # Assert
    assert split.profiles[0].z[-1] == split.profiles[1].z[0]
    middle = _get_height(whole, 0, 1000.0)
    assert split.profiles[0].z[-1] == pytest.approx(middle, abs=0.5)


def test_build_bridge_decks_ramp_leaves_a_deck_at_its_height(flat):
    """A ramp joined to a bridge in the air starts at the deck and comes down."""
    # Arrange
    west = _road([(-1000, 0), (-50, 0), (20, 0)], BridgeSpan(1, 2, 1))
    east = _road([(20, 0), (60, 0), (1000, 0)], BridgeSpan(0, 1, 1))
    ramp = _road([(20, 0), (400, -400)])

    # Act
    decks = build_bridge_decks([west, east, ramp, _cross_road(0.0)], flat)

    # Assert
    assert decks.profiles[2].z[0] == decks.profiles[0].z[-1] > 4.0
    assert decks.profiles[2].z[-1] == pytest.approx(0.0, abs=0.01)


def test_build_bridge_decks_loop_under_its_own_bridge_climbs_steeper(flat):
    """A loop too short for the normal climb still clears itself at a sane height."""
    # Arrange — 100 m of loop between over and under: 6.5% for the full clearance
    over_part = _road([(-300, 0), (-10, 0), (10, 0), (30, 0)], BridgeSpan(1, 2, 1))
    loop = _road([(30, 0), (30, 20), (0, 20), (0, -300)])

    # Act
    decks = build_bridge_decks([over_part, loop], flat)

    # Assert — over at x = 0 (300 m along), under at y = 0 (70 m along)
    over, under = _get_height(decks, 0, 300.0), _get_height(decks, 1, 70.0)
    assert over - under >= CLEARANCE_M - 0.1
    assert over < 4.0 * CLEARANCE_M


def test_build_bridge_decks_road_clears_itself(flat):
    """A loop ramp mapped as one road still passes over its own lower part."""
    # Arrange — out over x = 0, round a 600 m loop, and back under the bridge
    loop = _road(
        [(-300, 0), (-50, 0), (50, 0), (200, 0), (200, 200), (0, 200), (0, -600)],
        BridgeSpan(1, 2, 1),
    )

    # Act
    decks = build_bridge_decks([loop], flat)

    # Assert — over at 300 m along, under at 300 + 200 + 200 + 200 + 200 m
    assert _get_height(decks, 0, 300.0) >= CLEARANCE_M - 1e-2
    assert _get_height(decks, 0, 1100.0) == pytest.approx(0.0, abs=0.01)


@pytest.fixture
def hillside_loop():
    """A 60 m bridge straight down a 26% slope, closed by a 180 m ground road.

    The bridge drops more than 6% of the whole loop's length, so a solver that
    keeps an approach's lift on the way back up gains height on every lap.

    Returns:
        tuple[list[RoadSegment], Terrain]: The roads and the slope.
    """
    heights = np.array([[-1300.0, -1300.0], [1300.0, 1300.0]], dtype=np.float32)
    bridge = _road([(0, 60), (0, 0)], BridgeSpan(0, 1, 1))
    road = _road([(0, 0), (60, 0), (60, 60), (0, 60)])
    return [bridge, road], Terrain((-5000.0, -5000.0), 10000.0, heights)


def test_build_bridge_decks_loop_on_a_hillside_settles(hillside_loop, caplog):
    """The loop stops rising by itself, no higher than the top of the hill."""
    # Act
    decks = build_bridge_decks(*hillside_loop)

    # Assert — the hilltop end of the bridge is at 15.6 m
    assert decks.profiles
    assert max(profile.z.max() for profile in decks.profiles.values()) < 17.0
    assert caplog.records == []


def test_build_bridge_decks_gives_up_with_flat_bridges_and_a_warning(
    hillside_loop, monkeypatch, caplog
):
    """If heights ever failed to settle, bridges stay down instead of hanging the render."""
    # Arrange
    monkeypatch.setattr(bridge_decks, "_MAX_STEPS_PER_SAMPLE", 0)

    # Act
    decks = build_bridge_decks(*hillside_loop)

    # Assert
    assert decks.profiles == {}
    assert "did not settle" in caplog.text


def test_get_surface_reads_height_beside_the_road(valley_bridge, valley_terrain):
    """A pole at the deck's edge gets the deck's height, not the valley floor's."""
    # Arrange
    profile = build_bridge_decks(valley_bridge, valley_terrain).profiles[0]

    # Act
    z, lift = profile.get_surface(np.array([[0.0, 6.0], [-1000.0, 0.0]]))

    # Assert
    np.testing.assert_allclose(z, [100.0, 100.0], atol=1.0)
    np.testing.assert_allclose(lift, [30.0, 0.0], atol=2.0)  # 8 m samples


def test_get_raised_share_runs_from_ground_to_deck():
    """Low approaches share the ground's light; high decks don't."""
    # Act
    share = get_raised_share(np.array([0.0, 1.0, 2.5, 10.0]))

    # Assert
    np.testing.assert_allclose(share, [0.0, 0.0, 0.5, 1.0])
