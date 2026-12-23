# Radical
"""Tests for streets_at_night.gpu.deck_buffers (no GPU needed)."""

import numpy as np
import pytest

from streets_at_night.gpu.deck_buffers import (
    DECK_FLOATS,
    DECK_SIDE,
    DECK_THICKNESS_M,
    DECK_UNDERSIDE,
    PAINT_MAX_LIFT_M,
    build_deck_triangles,
    get_painted_edges,
)
from streets_at_night.scene.bridge_decks import build_bridge_decks

_COLOR = (0.1, 0.2, 0.3)


@pytest.fixture
def profile(valley_bridge, valley_terrain):
    """Heights of the road over the valley."""
    return build_bridge_decks(valley_bridge, valley_terrain).profiles[0]


def test_build_deck_triangles_top_is_at_the_profile_height(profile, valley_terrain):
    """Over the valley the top is at the rims' height and counts as a deck."""
    # Act
    triangles = build_deck_triangles(profile, _COLOR, valley_terrain)

    # Assert
    assert triangles.shape[1] == DECK_FLOATS and len(triangles) % 3 == 0
    middle = np.abs(triangles[:, 0]) < 40.0
    top = triangles[middle & (triangles[:, 9] >= 1.0)]
    np.testing.assert_allclose(top[:, 2], 100.0, atol=1.0)
    np.testing.assert_allclose(top[:, 9], 2.0)
    np.testing.assert_allclose(top[:, 5], 5.0)
    np.testing.assert_allclose(triangles[:, 6:9], [_COLOR] * len(triangles), rtol=1e-6)


def test_build_deck_triangles_bridge_is_open_underneath(profile, valley_terrain):
    """A bridge's sides stop at its thickness, so the valley shows below it."""
    # Act
    triangles = build_deck_triangles(profile, _COLOR, valley_terrain)

    # Assert
    middle = triangles[np.abs(triangles[:, 0]) < 40.0]
    top = middle[middle[:, 9] >= 1.0, 2]
    assert middle[:, 2].min() == pytest.approx(top.min() - DECK_THICKNESS_M, abs=0.01)


def test_build_deck_triangles_sides_carry_the_distance_below_the_top(profile, valley_terrain):
    """Sides count down from DECK_SIDE, so they never look like a building (0) or the ground."""
    # Act
    triangles = build_deck_triangles(profile, _COLOR, valley_terrain)

    # Assert — over the valley: the top edge, then the bottom one a deck's thickness down
    middle = triangles[np.abs(triangles[:, 0]) < 40.0]
    sides = middle[middle[:, 9] < DECK_UNDERSIDE]
    top_z = middle[middle[:, 9] >= 1.0, 2].max()
    np.testing.assert_allclose(sides[:, 9], DECK_SIDE - (top_z - sides[:, 2]), atol=0.01)
    assert (middle[:, 9] == DECK_UNDERSIDE).any()


def test_get_painted_edges_leaves_the_bridge_out(profile):
    """Paint and deck meet, and nothing is painted on the valley floor."""
    # Act
    starts, ends = get_painted_edges(profile)

    # Assert — the road's outer ends are painted, its raised part isn't
    assert starts[:, 0].min() == -1000.0 and ends[:, 0].max() == 1000.0
    raised = profile.xy[profile.lift > PAINT_MAX_LIFT_M, 0]
    for x in raised:
        assert not np.any((starts[:, 0] < x) & (ends[:, 0] > x))
