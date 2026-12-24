# Radical
"""Tests for streets_at_night.scene.car_roads: map pieces joined into whole roads."""

import numpy as np
import pytest

from streets_at_night.models.road_segment import RoadSegment
from streets_at_night.models.road_types import RoadType
from streets_at_night.scene.bridge_decks import BridgeDecks, build_bridge_decks
from streets_at_night.scene.car_roads import add_decks, build_car_roads


def _piece(*points, key="A", oneway=False, road_type=RoadType.MAJOR_ROAD) -> RoadSegment:
    """A road piece through 2D points."""
    geometry = np.array([[x, y, 0.0] for x, y in points])
    return RoadSegment(geometry, road_type, 8.0, oneway=oneway, road_key=key)


def _get_points(roads, index) -> list:
    """One road's points as (x, y) tuples."""
    return [tuple(p) for p in roads.xy[roads.starts[index]:roads.starts[index + 1]].tolist()]


def test_two_way_pieces_drawn_in_opposite_directions_join():
    # Arrange — the second piece is drawn toward the first
    segments = [_piece((0, 0), (100, 0)), _piece((250, 0), (100, 0))]

    # Act
    roads = build_car_roads(segments)

    # Assert
    assert len(roads) == 1
    assert _get_points(roads, 0) == [(0, 0), (100, 0), (250, 0)]
    np.testing.assert_allclose(roads.distance, [0, 100, 250])
    np.testing.assert_array_equal(roads.piece, [0, 1, 1])


def test_road_starting_in_the_middle_of_the_list_is_one_road():
    # Arrange — the middle piece comes first
    segments = [_piece((100, 0), (200, 0)), _piece((0, 0), (100, 0)), _piece((200, 0), (300, 0))]

    # Act
    roads = build_car_roads(segments)

    # Assert
    assert len(roads) == 1
    np.testing.assert_allclose(roads.lengths, [300])


def test_oneway_pieces_join_only_end_to_start():
    # Arrange — two that follow each other, and two pointing at each other
    following = [_piece((100, 0), (200, 0), oneway=True), _piece((0, 0), (100, 0), oneway=True)]
    opposed = [_piece((0, 0), (100, 0), oneway=True), _piece((200, 0), (100, 0), oneway=True)]

    # Act / Assert
    assert _get_points(build_car_roads(following), 0) == [(0, 0), (100, 0), (200, 0)]
    assert len(build_car_roads(opposed)) == 2


@pytest.mark.parametrize("other", [
    _piece((100, 0), (200, 0), key="B"),
    _piece((100, 0), (200, 0), road_type=RoadType.COLLECTOR),
    _piece((100, 0), (200, 0), oneway=True),
])
def test_different_roads_do_not_join(other):
    # Act / Assert
    assert len(build_car_roads([_piece((0, 0), (100, 0)), other])) == 2


def test_unnamed_pieces_and_forks_do_not_join():
    # Arrange
    unnamed = [_piece((0, 0), (100, 0), key=None), _piece((100, 0), (200, 0), key=None)]
    fork = [_piece((0, 0), (100, 0)), _piece((100, 0), (200, 0)), _piece((100, 0), (100, 90))]

    # Act / Assert
    assert len(build_car_roads(unnamed)) == 2
    assert len(build_car_roads(fork)) == 3


def test_ring_is_one_closed_road():
    # Arrange
    ring = [_piece((0, 0), (100, 0), (100, 100)), _piece((100, 100), (0, 100), (0, 0))]

    # Act
    roads = build_car_roads(ring)

    # Assert
    assert roads.is_closed.tolist() == [True]
    np.testing.assert_allclose(roads.lengths, [400])


def test_piece_without_length_is_left_out():
    # Act / Assert
    assert len(build_car_roads([_piece((5, 5), (5, 5))])) == 0
    assert len(build_car_roads([])) == 0


@pytest.mark.parametrize("flipped", [False, True])
def test_add_decks_lifts_a_bridge_and_keeps_the_road(valley_bridge, valley_terrain, flipped):
    # Arrange — a piece before the bridge; flipped, the road runs the bridge backward
    bridge = valley_bridge[0]
    bridge.road_key = "A"
    before = _piece((1000, 0), (2000, 0)) if flipped else _piece((-2000, 0), (-1000, 0))
    before.road_type = bridge.road_type
    before.geometry = before.geometry[::-1] if flipped else before.geometry
    segments = [before, bridge]
    decks = build_bridge_decks(segments, valley_terrain)
    roads = build_car_roads(segments)

    # Act
    raised = add_decks(roads, segments, decks)

    # Assert — 30 m over the valley floor in the middle, on the ground far away
    assert len(raised) == 1
    np.testing.assert_allclose(raised.lengths, roads.lengths)
    assert (np.diff(raised.distance) > 0).all()
    np.testing.assert_allclose(np.abs(np.diff(raised.xy[:, 0])), np.diff(raised.distance), atol=1e-6)
    middle = np.argmin(np.abs(raised.xy[:, 0]))
    assert raised.lift[middle] == pytest.approx(30.0, abs=2.0)
    assert raised.z[middle] == pytest.approx(100.0, abs=1.0)
    assert raised.lift[0] == 0.0


def test_add_decks_without_bridges_returns_the_same_roads():
    # Arrange
    roads = build_car_roads([_piece((0, 0), (100, 0))])

    # Act / Assert
    assert add_decks(roads, [], BridgeDecks({})) is roads
