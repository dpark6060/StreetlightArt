# Radical
"""Tests for streets_at_night.placement.roof_tiers."""

import numpy as np
import pytest
from shapely.geometry import Polygon

from streets_at_night.placement.roof_tiers import build_tiers, extrude

_FOOTPRINT = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]])


def _get_volume(mesh: np.ndarray) -> float:
    """Volume under a mesh's roofs down to z = 0, counting overlapping tiers twice."""
    cross = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])[:, 2] / 2.0
    return float(np.sum(cross * mesh[..., 2].mean(axis=1)))


def test_extrude_faces_outward_with_a_hole():
    # Arrange: a 10 m square with a 4 m courtyard
    ring = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(3, 3), (7, 3), (7, 7), (3, 7)]])

    # Act
    mesh = extrude(ring, 5.0)

    # Assert: a closed surface facing outward has its own volume by the divergence theorem;
    # the missing floor lies at z = 0 and adds nothing to the z part
    assert _get_volume(mesh) == pytest.approx((100.0 - 16.0) * 5.0)
    normals = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])
    middles = mesh.mean(axis=1)
    outer_south = (middles[:, 1] < 0.01) & (np.abs(normals[:, 2]) < 1e-9)
    assert np.all(normals[outer_south][:, 1] < 0.0)
    inner_south = (np.abs(middles[:, 1] - 3.0) < 0.01) & (np.abs(normals[:, 2]) < 1e-9)
    assert np.all(normals[inner_south][:, 1] > 0.0)


@pytest.mark.parametrize("angle", [0.0, 0.5], ids=["straight", "turned"])
def test_build_tiers_tower_on_podium(angle):
    """A 60 m tower over the west half of a 10 m podium keeps its outline."""
    # Arrange
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])

    def get_heights(points):
        local = points @ turn  # back into the unturned building
        return np.where(local[:, 0] < 20.0, 60.0, 10.0)

    # Act
    mesh = build_tiers(_FOOTPRINT @ turn.T, get_heights)

    # Assert
    local = mesh.copy()
    local[..., :2] = mesh[..., :2] @ turn
    assert sorted({round(float(z), 3) for z in np.unique(local[..., 2])}) == [0.0, 10.0, 60.0]
    top = local[local[..., 2] > 59.0]
    np.testing.assert_allclose(top.min(axis=0)[:2], [0.0, 0.0], atol=0.5)
    np.testing.assert_allclose(top.max(axis=0)[:2], [20.0, 30.0], atol=1.0)


def test_build_tiers_flat_roof_is_the_footprint():
    # Act
    mesh = build_tiers(_FOOTPRINT, lambda points: np.full(len(points), 12.0))

    # Assert
    assert _get_volume(mesh) == pytest.approx(40.0 * 30.0 * 12.0)


@pytest.mark.parametrize("height", [np.nan, 0.5], ids=["unmeasured", "nothing_there"])
def test_build_tiers_without_a_roof_is_none(height):
    # Act / Assert
    assert build_tiers(_FOOTPRINT, lambda points: np.full(len(points), height)) is None
