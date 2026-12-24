# Radical
"""Tests for streets_at_night.placement.streetlight_placer module."""

import random
from unittest import mock

import numpy as np
import pytest

from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import StreetLightConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.models.light_source import LightSource
from streets_at_night.models.road_segment import RoadSegment
from streets_at_night.models.road_types import RoadType
from streets_at_night.models.streetlight import FixtureProfile
from streets_at_night.placement.streetlight_placer import (
    _compute_arc_lengths,
    _compute_light_position,
    _get_sample_distances,
    _get_sides_for_step,
    _perpendicular_2d,
    place_streetlights,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def rng() -> random.Random:
    """Return a seeded RNG."""
    return random.Random(42)


@pytest.fixture
def sample_profile() -> FixtureProfile:
    """Return a FixtureProfile with well-known values for testing."""
    return FixtureProfile(
        fixture_color=(255, 160, 64),
        height=9.0,
        brightness=0.8,
        glow_radius=18.0,
        beam_angle_deg=147.0,
        illumination_intensity=0.75,
        spacing=50.0,
        side="both",
    )


@pytest.fixture
def straight_segment(sample_profile) -> RoadSegment:
    """Return a 200m straight road segment along the X axis."""
    geometry = np.array([
        [0.0, 0.0, 0.0],
        [200.0, 0.0, 0.0],
    ])
    seg = RoadSegment(geometry=geometry, road_type=RoadType.MAJOR_ROAD, width=8.0)
    seg.fixture_profile = sample_profile
    return seg


@pytest.fixture
def short_segment() -> RoadSegment:
    """Return a 10m segment — too short to fit a 50m-spaced light."""
    geometry = np.array([
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
    ])
    seg = RoadSegment(geometry=geometry, road_type=RoadType.MAJOR_ROAD, width=8.0)
    seg.fixture_profile = FixtureProfile(
        fixture_color=(255, 160, 64),
        height=9.0,
        brightness=0.8,
        glow_radius=18.0,
        beam_angle_deg=147.0,
        illumination_intensity=0.75,
        spacing=50.0,
        side="both",
    )
    return seg


# ---------------------------------------------------------------------------
# place_streetlights — integration contract
# ---------------------------------------------------------------------------


@mock.patch("streets_at_night.placement.streetlight_placer.create_fixture_pool")
def test_place_streetlights_assigns_fixture_profile_to_each_segment(
    mock_pool_factory, sample_profile, rng
):
    # Arrange
    mock_pool = mock.MagicMock()
    mock_pool.pick.return_value = sample_profile
    mock_pool_factory.return_value = mock_pool

    geometry = np.array([[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]])
    segments = [
        RoadSegment(geometry=geometry, road_type=RoadType.MAJOR_ROAD, width=8.0),
        RoadSegment(geometry=geometry, road_type=RoadType.RESIDENTIAL, width=4.0),
    ]
    config = mock.MagicMock()

    # Act
    place_streetlights(segments, config, rng)

    # Assert — each segment got a fixture_profile assigned
    for seg in segments:
        assert seg.fixture_profile is sample_profile


@mock.patch("streets_at_night.placement.streetlight_placer.create_fixture_pool")
def test_place_streetlights_skips_segments_with_none_profile(
    mock_pool_factory, rng
):
    # Arrange
    mock_pool = mock.MagicMock()
    mock_pool.pick.return_value = None
    mock_pool_factory.return_value = mock_pool

    geometry = np.array([[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]])
    segment = RoadSegment(geometry=geometry, road_type=RoadType.RESIDENTIAL, width=4.0)
    config = mock.MagicMock()

    # Act
    lights = place_streetlights([segment], config, rng)

    # Assert — no lights produced for dark segment
    assert lights == []
    assert segment.fixture_profile is None


@mock.patch("streets_at_night.placement.streetlight_placer.create_fixture_pool", autospec=True)
def test_place_streetlights_tags_each_light_with_its_road(
    mock_pool_factory, sample_profile, light_config, rng
):
    """The road's index lets the GPU renderer stand a light on its bridge."""
    # Arrange — two roads far enough apart that no light is dropped as a duplicate
    mock_pool_factory.return_value.pick.return_value = sample_profile
    segments = [
        RoadSegment(geometry=np.array([[0.0, y, 0.0], [200.0, y, 0.0]]),
                    road_type=RoadType.MAJOR_ROAD, width=8.0)
        for y in (0.0, 500.0)
    ]

    # Act
    lights = place_streetlights(segments, light_config, rng)

    # Assert
    assert {light.tag.road for light in lights} == {0, 1}
    assert all(light.tag.road == (light.position[1] > 250.0) for light in lights)


@mock.patch("streets_at_night.placement.streetlight_placer.create_fixture_pool")
def test_place_streetlights_returns_light_sources(
    mock_pool_factory, sample_profile, straight_segment, rng
):
    # Arrange
    mock_pool = mock.MagicMock()
    mock_pool.pick.return_value = sample_profile
    mock_pool_factory.return_value = mock_pool
    config = mock.MagicMock()
    straight_segment.fixture_profile = sample_profile

    # Act
    lights = place_streetlights([straight_segment], config, rng)

    # Assert
    assert len(lights) > 0
    assert all(isinstance(l, LightSource) for l in lights)


@mock.patch("streets_at_night.placement.streetlight_placer.create_fixture_pool")
def test_place_streetlights_both_sides_produces_even_count(
    mock_pool_factory, rng
):
    # Arrange — "both" side produces exactly two lights per spacing step
    profile = FixtureProfile(
        fixture_color=(255, 160, 64),
        height=9.0,
        brightness=0.8,
        glow_radius=18.0,
        beam_angle_deg=147.0,
        illumination_intensity=0.75,
        spacing=50.0,
        side="both",
    )
    mock_pool = mock.MagicMock()
    mock_pool.pick.return_value = profile
    mock_pool_factory.return_value = mock_pool

    geometry = np.array([[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]])
    segment = RoadSegment(geometry=geometry, road_type=RoadType.MAJOR_ROAD, width=8.0)
    config = mock.MagicMock()

    # Act
    lights = place_streetlights([segment], config, rng)

    # Assert — "both" side produces a paired (even) count of lights
    assert len(lights) % 2 == 0


@mock.patch("streets_at_night.placement.streetlight_placer.create_fixture_pool")
def test_place_streetlights_same_seed_reproducible(mock_pool_factory, sample_profile):
    # Arrange
    mock_pool = mock.MagicMock()
    mock_pool.pick.return_value = sample_profile
    mock_pool_factory.return_value = mock_pool

    geometry = np.array([[0.0, 0.0, 0.0], [300.0, 0.0, 0.0]])
    config = mock.MagicMock()

    def make_segment():
        return RoadSegment(geometry=geometry, road_type=RoadType.MAJOR_ROAD, width=8.0)

    # Act
    lights_a = place_streetlights([make_segment()], config, random.Random(7))
    lights_b = place_streetlights([make_segment()], config, random.Random(7))

    # Assert
    assert len(lights_a) == len(lights_b)
    for la, lb in zip(lights_a, lights_b):
        np.testing.assert_array_equal(la.position, lb.position)


@mock.patch("streets_at_night.placement.streetlight_placer.create_fixture_pool")
def test_place_streetlights_short_segment_produces_no_lights(
    mock_pool_factory, short_segment, rng
):
    # Arrange
    mock_pool = mock.MagicMock()
    mock_pool.pick.return_value = short_segment.fixture_profile
    mock_pool_factory.return_value = mock_pool
    config = mock.MagicMock()

    # Act
    lights = place_streetlights([short_segment], config, rng)

    # Assert
    assert lights == []


@mock.patch("streets_at_night.placement.streetlight_placer.create_fixture_pool")
def test_place_streetlights_empty_segments_returns_empty_list(mock_pool_factory, rng):
    # Arrange
    mock_pool = mock.MagicMock()
    mock_pool.pick.return_value = None
    mock_pool_factory.return_value = mock_pool
    config = mock.MagicMock()

    # Act
    lights = place_streetlights([], config, rng)

    # Assert — no lights produced for empty segment list
    assert lights == []


def _distinct_profiles(n: int) -> list:
    """Return n FixtureProfiles distinguishable by brightness."""
    return [
        FixtureProfile(
            fixture_color=(255, 160, 64), height=9.0, brightness=0.1 * (i + 1),
            glow_radius=18.0, beam_angle_deg=147.0, illumination_intensity=0.75,
            spacing=50.0, side="both",
        )
        for i in range(n)
    ]


@mock.patch("streets_at_night.placement.streetlight_placer.create_fixture_pool")
def test_place_streetlights_same_road_key_shares_one_profile(mock_pool_factory, rng):
    # Arrange
    mock_pool = mock.MagicMock()
    mock_pool.pick.side_effect = _distinct_profiles(2)
    mock_pool_factory.return_value = mock_pool
    geometry = np.array([[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]])
    segments = [
        RoadSegment(geometry=geometry, road_type=RoadType.HIGHWAY, width=12.0, oneway=True, road_key="I 215")
        for _ in range(2)
    ]

    # Act
    place_streetlights(segments, mock.MagicMock(), rng)

    # Assert
    assert segments[0].fixture_profile is segments[1].fixture_profile


@mock.patch("streets_at_night.placement.streetlight_placer.create_fixture_pool")
def test_place_streetlights_same_key_different_road_type_picks_separately(mock_pool_factory, rng):
    # Arrange
    mock_pool = mock.MagicMock()
    mock_pool.pick.side_effect = _distinct_profiles(2)
    mock_pool_factory.return_value = mock_pool
    geometry = np.array([[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]])
    segments = [
        RoadSegment(geometry=geometry, road_type=RoadType.HIGHWAY, width=12.0, road_key="I 215"),
        RoadSegment(geometry=geometry, road_type=RoadType.HIGHWAY_RAMP, width=7.0, road_key="I 215"),
    ]

    # Act
    place_streetlights(segments, mock.MagicMock(), rng)

    # Assert
    assert segments[0].fixture_profile is not segments[1].fixture_profile


@mock.patch("streets_at_night.placement.streetlight_placer.create_fixture_pool")
def test_place_streetlights_unkeyed_segments_pick_separately(mock_pool_factory, rng):
    # Arrange
    mock_pool = mock.MagicMock()
    mock_pool.pick.side_effect = _distinct_profiles(2)
    mock_pool_factory.return_value = mock_pool
    geometry = np.array([[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]])
    segments = [
        RoadSegment(geometry=geometry, road_type=RoadType.HIGHWAY, width=12.0) for _ in range(2)
    ]

    # Act
    place_streetlights(segments, mock.MagicMock(), rng)

    # Assert
    assert segments[0].fixture_profile is not segments[1].fixture_profile


def test_place_streetlights_residential_pool_can_produce_none_profile():
    # Arrange — use the real residential pool, which has 25% None weight
    # Run enough iterations to statistically guarantee we see None
    from streets_at_night.models.streetlight import create_fixture_pool

    rng = random.Random(0)
    streetlight_config = dataclass_from_dict(StreetLightConfig, DEFAULTS["lights"]["streetlights"])
    pool = create_fixture_pool(RoadType.RESIDENTIAL, streetlight_config, rng)

    # Act — draw many picks and collect results
    picks = [pool.pick() for _ in range(200)]

    # Assert — at least one None profile must appear (25% weight → nearly certain in 200 draws)
    assert any(p is None for p in picks)


def test_place_streetlights_highway_pool_never_produces_none_profile():
    # Arrange — highway pool has no None entry
    from streets_at_night.models.streetlight import create_fixture_pool

    rng = random.Random(99)
    streetlight_config = dataclass_from_dict(StreetLightConfig, DEFAULTS["lights"]["streetlights"])
    pool = create_fixture_pool(RoadType.HIGHWAY, streetlight_config, rng)

    # Act — draw many picks
    picks = [pool.pick() for _ in range(100)]

    # Assert — highway segments must always have a fixture profile
    assert all(p is not None for p in picks)


# ---------------------------------------------------------------------------
# _get_sides_for_step
# ---------------------------------------------------------------------------


def test_get_sides_for_step_both_returns_two_sides():
    # Act
    sides = _get_sides_for_step("both", 0, 1)

    # Assert
    assert len(sides) == 2
    assert 1 in sides
    assert -1 in sides


def test_get_sides_for_step_one_returns_side_choice_positive():
    # Act
    sides = _get_sides_for_step("one", 0, 1)

    # Assert
    assert sides == [1]


def test_get_sides_for_step_one_returns_side_choice_negative():
    # Act
    sides = _get_sides_for_step("one", 0, -1)

    # Assert
    assert sides == [-1]


def test_get_sides_for_step_alternating_flips_between_steps():
    # Act
    side_even = _get_sides_for_step("alternating", 0, 1)
    side_odd = _get_sides_for_step("alternating", 1, 1)

    # Assert — must be different sides
    assert side_even != side_odd


# ---------------------------------------------------------------------------
# _compute_light_position
# ---------------------------------------------------------------------------


def test_compute_light_position_z_equals_pole_height():
    # Arrange
    point = np.array([0.0, 0.0, 0.0])
    tangent = np.array([1.0, 0.0, 0.0])

    # Act
    pos = _compute_light_position(point, tangent, 1, road_width=8.0, pole_height=9.0)

    # Assert
    assert pos[2] == pytest.approx(9.0)


def test_compute_light_position_offset_perpendicular_to_tangent():
    # Arrange — tangent along X axis; CCW perpendicular is +Y
    point = np.array([0.0, 0.0, 0.0])
    tangent = np.array([1.0, 0.0, 0.0])

    # Act — side_sign=+1 offsets in the perpendicular direction
    pos = _compute_light_position(point, tangent, 1, road_width=8.0, pole_height=0.0)

    # Assert — offset equals half road width
    expected_offset = 4.0
    assert abs(pos[1]) == pytest.approx(expected_offset)
    assert pos[0] == pytest.approx(0.0)


def test_compute_light_position_negative_side_offsets_opposite():
    # Arrange
    point = np.array([0.0, 0.0, 0.0])
    tangent = np.array([1.0, 0.0, 0.0])

    # Act
    pos_left = _compute_light_position(point, tangent, 1, road_width=8.0, pole_height=0.0)
    pos_right = _compute_light_position(point, tangent, -1, road_width=8.0, pole_height=0.0)

    # Assert — symmetric about centerline
    assert pos_left[1] == pytest.approx(-pos_right[1])


# ---------------------------------------------------------------------------
# _perpendicular_2d
# ---------------------------------------------------------------------------


def test_perpendicular_2d_returns_unit_vector():
    # Arrange
    tangent = np.array([3.0, 4.0, 0.0])

    # Act
    perp = _perpendicular_2d(tangent)

    # Assert
    assert np.linalg.norm(perp) == pytest.approx(1.0, abs=1e-9)


def test_perpendicular_2d_is_orthogonal_to_tangent():
    # Arrange
    tangent = np.array([1.0, 0.0, 0.0])

    # Act
    perp = _perpendicular_2d(tangent)

    # Assert
    assert abs(np.dot(tangent, perp)) < 1e-9


def test_perpendicular_2d_degenerate_tangent_returns_fallback():
    # Arrange — near-zero vector
    tangent = np.array([0.0, 0.0, 0.0])

    # Act
    perp = _perpendicular_2d(tangent)

    # Assert — fallback must be a valid unit vector
    assert np.linalg.norm(perp) == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# _compute_arc_lengths
# ---------------------------------------------------------------------------


def test_compute_arc_lengths_starts_at_zero():
    # Arrange
    geometry = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])

    # Act
    cum, _ = _compute_arc_lengths(geometry)

    # Assert
    assert cum[0] == pytest.approx(0.0)


def test_compute_arc_lengths_total_equals_segment_length():
    # Arrange
    geometry = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])

    # Act
    cum, seg_lens = _compute_arc_lengths(geometry)

    # Assert
    assert cum[-1] == pytest.approx(100.0)
    assert seg_lens[0] == pytest.approx(100.0)


def test_compute_arc_lengths_multi_segment_sums_correctly():
    # Arrange — two 50m segments
    geometry = np.array([
        [0.0, 0.0, 0.0],
        [50.0, 0.0, 0.0],
        [50.0, 50.0, 0.0],
    ])

    # Act
    cum, seg_lens = _compute_arc_lengths(geometry)

    # Assert
    assert cum[-1] == pytest.approx(100.0)
    assert len(seg_lens) == 2


# ---------------------------------------------------------------------------
# _get_sample_distances
# ---------------------------------------------------------------------------


def test_get_sample_distances_empty_when_total_less_than_half_spacing():
    # _get_sample_distances starts at spacing/2; if total_length < spacing/2
    # there are no valid sample points.
    # Act
    distances = _get_sample_distances(total_length=10.0, spacing=50.0)

    # Assert
    assert distances == []


def test_get_sample_distances_starts_at_half_spacing():
    # Act
    distances = _get_sample_distances(total_length=200.0, spacing=50.0)

    # Assert — first sample is at spacing/2
    assert distances[0] == pytest.approx(25.0)


def test_get_sample_distances_spaced_evenly():
    # Act
    distances = _get_sample_distances(total_length=300.0, spacing=50.0)

    # Assert — consecutive distances differ by spacing
    for i in range(1, len(distances)):
        assert distances[i] - distances[i - 1] == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# One-way highways and dedupe
# ---------------------------------------------------------------------------


from streets_at_night.placement.streetlight_placer import (  # noqa: E402
    _dedupe_streetlights,
    place_lights_on_segment,
)


def _segment(road_type, width, oneway, profile, y=0.0, length=200.0) -> RoadSegment:
    seg = RoadSegment(
        geometry=np.array([[0.0, y, 0.0], [length, y, 0.0]]),
        road_type=road_type, width=width, oneway=oneway,
    )
    seg.fixture_profile = profile
    return seg


def test_place_lights_on_segment_oneway_highway_lights_right_edge_only(sample_profile, rng):
    # Arrange — eastbound carriageway: right-hand edge is south (y < 0)
    seg = _segment(RoadType.HIGHWAY, 12.0, True, sample_profile)

    # Act
    lights = place_lights_on_segment(seg, rng)

    # Assert
    assert lights
    assert all(l.position[1] == pytest.approx(-6.0) for l in lights)


def test_place_lights_on_segment_two_way_highway_lights_both_edges(sample_profile, rng):
    # Arrange
    seg = _segment(RoadType.HIGHWAY, 12.0, False, sample_profile)

    # Act
    lights = place_lights_on_segment(seg, rng)

    # Assert
    assert {round(float(l.position[1]), 6) for l in lights} == {-6.0, 6.0}


def test_place_lights_on_segment_oneway_non_highway_keeps_profile_sides(sample_profile, rng):
    # Arrange
    seg = _segment(RoadType.MAJOR_ROAD, 8.0, True, sample_profile)

    # Act
    lights = place_lights_on_segment(seg, rng)

    # Assert
    assert {round(float(l.position[1]), 6) for l in lights} == {-4.0, 4.0}


def test_dedupe_streetlights_drops_overlapping_pole(sample_profile, rng):
    # Arrange — the same road mapped twice, 1 m apart
    a = _segment(RoadType.MAJOR_ROAD, 8.0, False, sample_profile)
    b = _segment(RoadType.MAJOR_ROAD, 8.0, False, sample_profile, y=1.0)
    placed = [(l, a) for l in place_lights_on_segment(a, rng)]
    placed += [(l, b) for l in place_lights_on_segment(b, rng)]

    # Act
    kept = _dedupe_streetlights(placed)

    # Assert
    assert len(kept) == len(placed) // 2


def test_dedupe_streetlights_keeps_opposite_edges_of_one_road(sample_profile, rng):
    # Arrange
    seg = _segment(RoadType.RESIDENTIAL, 4.0, False, sample_profile)
    placed = [(l, seg) for l in place_lights_on_segment(seg, rng)]

    # Act
    kept = _dedupe_streetlights(placed)

    # Assert
    assert len(kept) == len(placed)


def test_dedupe_streetlights_highway_pole_wins_over_ramp_side_street(sample_profile, rng):
    # Arrange — a service-road light 2 m from a highway light, listed first
    highway = _segment(RoadType.HIGHWAY, 12.0, True, sample_profile)
    service = _segment(RoadType.SERVICE, 3.0, True, sample_profile)
    hw_light = place_lights_on_segment(highway, rng)[0]
    near = LightSource(
        position=hw_light.position + np.array([2.0, 0.0, 0.0]), color=(1, 2, 3),
        brightness=1.0, size=0.3, glow_radius=1.0, illumination_intensity=0.5,
    )

    # Act
    kept = _dedupe_streetlights([(near, service), (hw_light, highway)])

    # Assert
    assert kept == [hw_light]


def _light_at(x, y, z=10.0) -> LightSource:
    return LightSource(
        position=np.array([x, y, z]), color=(1, 2, 3), brightness=1.0,
        size=0.3, glow_radius=1.0, illumination_intensity=0.5,
    )


def test_place_lights_on_segment_oneway_ramp_lights_right_edge_only(sample_profile, rng):
    # Arrange
    seg = _segment(RoadType.HIGHWAY_RAMP, 7.0, True, sample_profile)

    # Act
    lights = place_lights_on_segment(seg, rng)

    # Assert
    assert lights
    assert all(l.position[1] == pytest.approx(-3.5) for l in lights)


def test_dedupe_streetlights_ramp_beside_mainline_keeps_its_light(sample_profile):
    # Arrange — a ramp running 15 m beside the mainline keeps its own pole
    highway = _segment(RoadType.HIGHWAY, 12.0, True, sample_profile)
    ramp = _segment(RoadType.HIGHWAY_RAMP, 7.0, True, sample_profile, y=15.0)
    hw_light, ramp_light = _light_at(0.0, -6.0), _light_at(0.0, 9.0)

    # Act
    kept = _dedupe_streetlights([(ramp_light, ramp), (hw_light, highway)])

    # Assert
    assert kept == [hw_light, ramp_light]


def test_dedupe_streetlights_ramp_keeps_light_once_it_diverges(sample_profile):
    # Arrange — 30 m from the mainline pole
    highway = _segment(RoadType.HIGHWAY, 12.0, True, sample_profile)
    ramp = _segment(RoadType.HIGHWAY_RAMP, 7.0, True, sample_profile, y=30.0)
    hw_light, ramp_light = _light_at(0.0, -6.0), _light_at(0.0, 24.0)

    # Act
    kept = _dedupe_streetlights([(hw_light, highway), (ramp_light, ramp)])

    # Assert
    assert kept == [hw_light, ramp_light]


def test_dedupe_streetlights_ramp_keeps_its_own_closely_spaced_lights(sample_profile):
    # Arrange — two lights on the same ramp 15 m apart (short spacing)
    ramp = _segment(RoadType.HIGHWAY_RAMP, 7.0, True, sample_profile)
    a, b = _light_at(0.0, -3.5), _light_at(15.0, -3.5)

    # Act
    kept = _dedupe_streetlights([(a, ramp), (b, ramp)])

    # Assert
    assert kept == [a, b]


def test_dedupe_streetlights_side_street_near_ramp_uses_width_rule(sample_profile):
    # Arrange — a residential light 10 m from a ramp light is not a ramp pair
    ramp = _segment(RoadType.HIGHWAY_RAMP, 7.0, True, sample_profile)
    street = _segment(RoadType.RESIDENTIAL, 4.0, False, sample_profile, y=10.0)
    ramp_light, street_light = _light_at(0.0, -3.5), _light_at(0.0, 6.5)

    # Act
    kept = _dedupe_streetlights([(ramp_light, ramp), (street_light, street)])

    # Assert
    assert kept == [ramp_light, street_light]


# ---------------------------------------------------------------------------
# Pools along the road, and poles at intersections
# ---------------------------------------------------------------------------


def _place_with(segments, profile, rng):
    """place_streetlights with every road given the same profile."""
    with mock.patch(
        "streets_at_night.placement.streetlight_placer.create_fixture_pool"
    ) as factory:
        factory.return_value.pick.return_value = profile
        return place_streetlights(segments, mock.MagicMock(), rng)


def _street(points, road_type=RoadType.RESIDENTIAL, key=None) -> RoadSegment:
    """An 8 m wide road through (x, y) points."""
    geometry = np.array([[x, y, 0.0] for x, y in points])
    return RoadSegment(geometry=geometry, road_type=road_type, width=8.0, road_key=key)


def _pool_center(light):
    return light.position[:2] + np.array(light.illumination.offset)


def test_place_lights_on_segment_pool_lies_on_the_road(sample_profile, rng):
    """Pools stretch along the road and are centered on it, whichever side the pole is on."""
    # Arrange
    sample_profile.road_stretch = 1.5
    seg = _segment(RoadType.MAJOR_ROAD, 8.0, False, sample_profile)

    # Act
    lights = place_lights_on_segment(seg, rng)

    # Assert
    assert {round(float(l.position[1])) for l in lights} == {-4, 4}
    for light in lights:
        assert light.illumination.direction == pytest.approx((1.0, 0.0))
        assert light.illumination.stretch == 1.5
        assert _pool_center(light)[1] == pytest.approx(0.0)


@pytest.fixture
def crossing():
    """Two named 200 m streets, each in two pieces, crossing at the origin."""
    return [
        _street([(-100, 0), (0, 0)], key="A"), _street([(0, 0), (100, 0)], key="A"),
        _street([(0, -100), (0, 0)], key="B"), _street([(0, 0), (0, 100)], key="B"),
    ]


def test_at_intersections_lights_a_crossing_once_and_divides_each_block(
    crossing, sample_profile, rng
):
    # Arrange
    sample_profile.at_intersections = True
    sample_profile.intersection_boost = 2.0

    # Act
    lights = _place_with(crossing, sample_profile, rng)

    # Assert — one round, brighter pool on the crossing; one light halfway along each block
    corner = [l for l in lights if l.illumination.direction is None]
    middle = [l for l in lights if l.illumination.direction is not None]
    assert len(corner) == 1
    np.testing.assert_allclose(_pool_center(corner[0]), (0.0, 0.0), atol=1e-9)
    assert corner[0].illumination_intensity == pytest.approx(1.5)
    centers = {tuple(int(v) for v in np.round(_pool_center(l))) for l in middle}
    assert centers == {(-50, 0), (50, 0), (0, -50), (0, 50)}
    assert all(l.illumination_intensity == 0.75 for l in middle)


def test_at_intersections_ignores_driveways(sample_profile, rng):
    """A driveway splits the road's geometry, but isn't an intersection."""
    # Arrange
    sample_profile.at_intersections = True
    roads = [
        _street([(0, 0), (30, 0)], key="A"), _street([(30, 0), (150, 0)], key="A"),
        _street([(30, 0), (30, 20)], RoadType.SERVICE),
    ]

    # Act
    lights = _place_with(roads, sample_profile, rng)

    # Assert — 150 m in three 50 m steps
    assert sorted(round(float(_pool_center(l)[0])) for l in lights) == [50, 100]


def test_at_intersections_tags_the_piece_each_light_is_on(crossing, sample_profile, rng):
    # Arrange
    sample_profile.at_intersections = True

    # Act
    lights = _place_with(crossing, sample_profile, rng)

    # Assert
    on = {tuple(int(v) for v in np.round(_pool_center(l))): l.tag.road for l in lights}
    assert [on[xy] for xy in ((-50, 0), (50, 0), (0, -50), (0, 50))] == [0, 1, 2, 3]
